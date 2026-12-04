// Compute UAVs of a depth/stencil resource's planes (the material classification stores stencil and depth through
// them): Vulkan cannot store to a depth/stencil image, so they store to colour plane images that stand in for it.
// A plane must start out holding the image's aspect (filled on a compute queue), and what is stored to it must reach
// the image before it is used as a depth/stencil target again (on a queue with graphics). D32_SFLOAT_S8_UINT and
// D16_UNORM_S8_UINT (native on RADV, a D32 substitute on NVIDIA) targets. Runs on the default GPU and on AMD
// (AME_VK_DEVICE=AMD); skips (77) without a usable Vulkan device. Also copies to and from a depth/stencil image
// whose plane holds stores, on a graphics and on a compute queue.

#include "common/config.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <bit>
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
    constexpr size_t kGuestBlock = 64 * 1024;
    constexpr uint32_t kWidth = 64;
    constexpr uint32_t kHeight = 32;
    constexpr size_t kTexels = size_t{kWidth} * kHeight;
    constexpr uint32_t kCommandListCompute = 2;

    struct AlignedFree
    {
        void operator()(void* p) const noexcept { std::free(p); }
    };

    int fail(const char* what)
    {
        std::fprintf(stderr, "[FAIL] %s\n", what);
        return 1;
    }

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
            bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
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
            std::memset(mapped, 0, size);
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

    void memoryBarrier(VkCommandBuffer cb)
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

    void readBack(VkCommandBuffer cb, VkImage image, VkImageAspectFlags aspect, VkBuffer buffer)
    {
        memoryBarrier(cb);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {aspect, 0, 0, 1};
        copy.imageExtent = {kWidth, kHeight, 1};
        vkCmdCopyImageToBuffer(cb, image, VK_IMAGE_LAYOUT_GENERAL, buffer, 1, &copy);
    }

    // Records `record` into a command buffer of `q`, submits it and waits for it.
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

    bool allEqual(const uint8_t* data, size_t texel_bytes, const void* want)
    {
        for (size_t i = 0; i < kTexels; ++i)
        {
            if (std::memcmp(data + i * texel_bytes, want, texel_bytes) != 0)
            {
                return false;
            }
        }
        return true;
    }

    // One depth/stencil target of `format` at `va`: 0 when its planes round-trip, kSkip without such a target.
    int roundTrip(VkBackend& vk, VkImageCache& images, uint64_t va, VkFormat format)
    {
        VkImageDesc target{};
        target.va = va;
        target.format = format;
        target.width = kWidth;
        target.height = kHeight;
        target.texel_bytes = 8;
        target.writable = true;
        VkGuestImage* ds = images.acquire(target, ImageRole::target);
        if (!ds || ds->aspects != (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))
        {
            std::printf("[SKIP] no depth/stencil target of format %d\n", static_cast<int>(format));
            return kSkip;
        }
        // D16 has an R16_UNORM depth plane; D32 (and the D32 substitute for D16 without D16_UNORM_S8_UINT) R32_SFLOAT.
        const bool d16 = ds->desc.format == VK_FORMAT_D16_UNORM_S8_UINT;
        const size_t depth_bytes = d16 ? 2 : 4;
        VkGuestImage* stencil = nullptr;
        VkGuestImage* depth = nullptr;
        {
            std::lock_guard il(images.mutex());
            stencil = images.plane(*ds, kPlaneStencil);
            depth = images.plane(*ds, kPlaneDepth);
            if (!stencil || !depth || stencil->plane_of != ds || images.plane(*ds, kPlaneStencil) != stencil ||
                depth->desc.format != (d16 ? VK_FORMAT_R16_UNORM : VK_FORMAT_R32_SFLOAT))
            {
                return fail("plane images of the depth/stencil target");
            }
            // What the UAV descriptors get: views that can be stored to (a depth/stencil image has none).
            if (images.view(*stencil, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8_UINT, VK_IMAGE_ASPECT_COLOR_BIT, {}, 0, 1, 0,
                            1, VK_IMAGE_USAGE_STORAGE_BIT) == VK_NULL_HANDLE ||
                images.view(*depth, VK_IMAGE_VIEW_TYPE_2D, d16 ? VK_FORMAT_R16_UNORM : VK_FORMAT_R32_UINT,
                            VK_IMAGE_ASPECT_COLOR_BIT, {}, 0, 1, 0, 1, VK_IMAGE_USAGE_STORAGE_BIT) == VK_NULL_HANDLE)
            {
                return fail("storage views of the planes");
            }
            // Descriptor tables and the bindless heap both view the planes of an image that can be stored to.
            if (&images.planeFor(*ds, true, true) != stencil || &images.planeFor(*ds, false, false) != depth)
            {
                return fail("planeFor: descriptors of a depth/stencil image with planes");
            }
        }
        HostBuffer stencil_back;
        HostBuffer depth_back;
        HostBuffer image_depth_back;
        if (!stencil_back.create(vk, kTexels) || !depth_back.create(vk, kTexels * 4) ||
            !image_depth_back.create(vk, kTexels * 4))
        {
            return fail("readback buffers");
        }

        // The title clears the target (a graphics queue).
        VkQueueState& gfx = vk.universalQueue();
        constexpr float kClearDepth = 0.25f;
        constexpr uint8_t kClearStencil = 7;
        bool ok = run(vk, gfx, [&](VkCommandBuffer cb, std::vector<std::function<void()>>& after) {
            std::lock_guard il(images.mutex());
            images.prepare(cb, *ds, false);
            images.resolvePlanes(cb, *ds, after);
            memoryBarrier(cb);
            const VkClearDepthStencilValue value{kClearDepth, kClearStencil};
            const VkImageSubresourceRange range{ds->aspects, 0, 1, 0, 1};
            vkCmdClearDepthStencilImage(cb, ds->image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
            readBack(cb, ds->image, VK_IMAGE_ASPECT_DEPTH_BIT, image_depth_back.buffer);
            images.aspectsWritten(*ds, {}, nullptr);
            ds->loaded = ds->gpu_written = true;
        });
        if (!ok)
        {
            return fail("clear submission");
        }

        // A compute queue fills the planes from the target, and a dispatch stores to both: stencil 65, and depth the
        // material classification's 5 * 0x37800080 (unorm 5 on D16).
        constexpr uint8_t kStored = 65;
        const float stored_depth = 5.0f * std::bit_cast<float>(0x37800080u);
        bool prepared = false;
        VkQueueState& compute = vk.acquireQueue(kCommandListCompute);
        ok = run(vk, compute, [&](VkCommandBuffer cb, std::vector<std::function<void()>>& after) {
            std::lock_guard il(images.mutex());
            if (!images.needsPrepare(*stencil, false) || !images.needsPrepare(*depth, true))
            {
                return;
            }
            const std::pair<VkGuestImage*, bool> items[] = {{stencil, false}, {depth, true}};
            images.prepareBatch(cb, items, &after);
            prepared = !images.needsPrepare(*stencil, false) && !images.needsPrepare(*depth, false);
            readBack(cb, stencil->image, VK_IMAGE_ASPECT_COLOR_BIT, stencil_back.buffer);
            readBack(cb, depth->image, VK_IMAGE_ASPECT_COLOR_BIT, depth_back.buffer);
            memoryBarrier(cb);
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkClearColorValue value{};
            value.uint32[0] = kStored;
            vkCmdClearColorImage(cb, stencil->image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
            value.float32[0] = stored_depth;
            vkCmdClearColorImage(cb, depth->image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
            images.stored(*stencil);
            images.stored(*depth);
        });
        if (!ok || !prepared)
        {
            return fail("compute submission (plane preparation)");
        }
        // The planes held the target's bits.
        if (!allEqual(stencil_back.mapped, 1, &kClearStencil) ||
            !allEqual(depth_back.mapped, depth_bytes, image_depth_back.mapped))
        {
            std::fprintf(stderr, "[FAIL] planes filled from the target: stencil %u, expected %u; depth bits %s\n",
                         stencil_back.mapped[0], kClearStencil,
                         std::memcmp(depth_back.mapped, image_depth_back.mapped, depth_bytes) != 0 ? "differ" : "match");
            return 1;
        }
        if (ds->planes_newer != ((1u << kPlaneStencil) | (1u << kPlaneDepth)))
        {
            return fail("stores mark the planes newer");
        }

        // The target is bound again (a graphics queue): the stores reach it.
        ok = run(vk, gfx, [&](VkCommandBuffer cb, std::vector<std::function<void()>>& after) {
            std::lock_guard il(images.mutex());
            images.resolvePlanes(cb, *ds, after);
            readBack(cb, ds->image, VK_IMAGE_ASPECT_STENCIL_BIT, stencil_back.buffer);
            readBack(cb, ds->image, VK_IMAGE_ASPECT_DEPTH_BIT, image_depth_back.buffer);
            readBack(cb, depth->image, VK_IMAGE_ASPECT_COLOR_BIT, depth_back.buffer);
        });
        if (!ok)
        {
            return fail("graphics submission (resolve)");
        }
        // The plane's and the target's depth bits: unorm 5 on D16 (the bits the console's store leaves), the float
        // itself on D32.
        const uint32_t want_depth = d16 ? 5u : std::bit_cast<uint32_t>(stored_depth);
        if (!allEqual(stencil_back.mapped, 1, &kStored) ||
            !allEqual(image_depth_back.mapped, depth_bytes, &want_depth) ||
            !allEqual(depth_back.mapped, depth_bytes, &want_depth))
        {
            uint32_t image_bits = 0;
            uint32_t plane_bits = 0;
            std::memcpy(&image_bits, image_depth_back.mapped, depth_bytes);
            std::memcpy(&plane_bits, depth_back.mapped, depth_bytes);
            std::fprintf(stderr, "[FAIL] target after resolve: stencil %u depth 0x%x (plane 0x%x), expected %u 0x%x\n",
                         stencil_back.mapped[0], image_bits, plane_bits, kStored, want_depth);
            return 1;
        }
        {
            std::lock_guard il(images.mutex());
            // The planes still hold the target's aspects: descriptors viewing them stay valid without a copy...
            if (ds->planes_newer != 0 || images.needsPrepare(*stencil, false) || images.needsPrepare(*depth, false))
            {
                return fail("planes after resolve hold the target");
            }
            // ...until a depth/stencil write, after which they are filled from the target again.
            images.aspectsWritten(*ds, {}, nullptr);
            if (!images.needsPrepare(*stencil, false) || !images.needsPrepare(*depth, false))
            {
                return fail("planes after a depth/stencil write");
            }
        }
        std::printf("[PASS] vk_depth_planes format %d with an %s depth plane\n", static_cast<int>(ds->desc.format),
                    d16 ? "R16_UNORM" : "R32_SFLOAT");
        return 0;
    }

    // Depth texels of a kWidth x kHeight float readback: `inner` inside the region [0, kRegionW) x [0, kRegionH),
    // `outer` elsewhere.
    constexpr uint32_t kRegionW = 16;
    constexpr uint32_t kRegionH = 8;
    bool depthIs(const uint8_t* data, float inner, float outer)
    {
        for (uint32_t y = 0; y < kHeight; ++y)
        {
            for (uint32_t x = 0; x < kWidth; ++x)
            {
                float v = 0.0f;
                std::memcpy(&v, data + (size_t{y} * kWidth + x) * 4, 4);
                if (v != (x < kRegionW && y < kRegionH ? inner : outer))
                {
                    std::fprintf(stderr, "[FAIL] depth at (%u, %u) is %f\n", x, y, static_cast<double>(v));
                    return false;
                }
            }
        }
        return true;
    }

    // CopyTextureRegion with a depth/stencil endpoint whose depth plane holds stores (VkImageCache::copyThrough):
    // a copy reads the newest data and a copy into the image is not undone by the next copy-back, on a queue with
    // graphics and on a compute queue.
    int copies(VkBackend& vk, VkImageCache& images, uint64_t va)
    {
        VkImageDesc target{};
        target.va = va;
        target.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
        target.width = kWidth;
        target.height = kHeight;
        target.texel_bytes = 8;
        target.writable = true;
        VkGuestImage* ds = images.acquire(target, ImageRole::target);
        VkGuestImage* depth = nullptr;
        if (ds)
        {
            std::lock_guard il(images.mutex());
            depth = images.plane(*ds, kPlaneDepth);
        }
        if (!ds || !depth)
        {
            return fail("copies: depth/stencil target and its depth plane");
        }
        HostBuffer back;
        HostBuffer upload;
        if (!back.create(vk, kTexels * 4) || !upload.create(vk, kTexels * 4))
        {
            return fail("copies: buffers");
        }
        VkQueueState& gfx = vk.universalQueue();
        VkQueueState& compute = vk.acquireQueue(kCommandListCompute);
        const VkImageSubresourceRange colour{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        // Cleared to 0.25 (a graphics queue), then a dispatch stores `value` to the depth plane (a compute queue).
        bool ok = run(vk, gfx, [&](VkCommandBuffer cb, std::vector<std::function<void()>>& after) {
            std::lock_guard il(images.mutex());
            images.prepare(cb, *ds, false);
            images.resolvePlanes(cb, *ds, after);
            memoryBarrier(cb);
            const VkClearDepthStencilValue value{0.25f, 0};
            const VkImageSubresourceRange range{ds->aspects, 0, 1, 0, 1};
            vkCmdClearDepthStencilImage(cb, ds->image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
            images.aspectsWritten(*ds, {}, nullptr);
            ds->loaded = ds->gpu_written = true;
        });
        auto store = [&](float value) {
            return run(vk, compute, [&](VkCommandBuffer cb, std::vector<std::function<void()>>& after) {
                std::lock_guard il(images.mutex());
                const std::pair<VkGuestImage*, bool> items[] = {{depth, false}};
                images.prepareBatch(cb, items, &after);
                memoryBarrier(cb);
                VkClearColorValue v{};
                v.float32[0] = value;
                vkCmdClearColorImage(cb, depth->image, VK_IMAGE_LAYOUT_GENERAL, &v, 1, &colour);
                images.stored(*depth);
            });
        };
        // A CopyTextureRegion of the depth aspect, from the target to `back` or from `upload` (a kRegionW x
        // kRegionH box) to the target.
        auto copy = [&](VkQueueState& q, bool write) {
            return run(vk, q, [&](VkCommandBuffer cb, std::vector<std::function<void()>>& after) {
                std::lock_guard il(images.mutex());
                VkGuestImage& img =
                    images.copyThrough(cb, *ds, VK_IMAGE_ASPECT_DEPTH_BIT, &q == &gfx, write, false, after, {});
                VkBufferImageCopy c{};
                c.imageSubresource = {&img == ds ? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT)
                                                 : VkImageAspectFlags(VK_IMAGE_ASPECT_COLOR_BIT),
                                      0, 0, 1};
                memoryBarrier(cb);
                if (write)
                {
                    c.bufferRowLength = kWidth;
                    c.imageExtent = {kRegionW, kRegionH, 1};
                    vkCmdCopyBufferToImage(cb, upload.buffer, img.image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
                    images.copied(img, {}, &after);
                }
                else
                {
                    c.imageExtent = {kWidth, kHeight, 1};
                    vkCmdCopyImageToBuffer(cb, img.image, VK_IMAGE_LAYOUT_GENERAL, back.buffer, 1, &c);
                }
            });
        };
        // The target's depth after a copy-back (a graphics queue).
        auto resolved = [&]() {
            return run(vk, gfx, [&](VkCommandBuffer cb, std::vector<std::function<void()>>& after) {
                std::lock_guard il(images.mutex());
                images.resolvePlanes(cb, *ds, after);
                readBack(cb, ds->image, VK_IMAGE_ASPECT_DEPTH_BIT, back.buffer);
            });
        };
        auto fill_upload = [&](float value) {
            for (size_t i = 0; i < kTexels; ++i)
            {
                std::memcpy(upload.mapped + i * 4, &value, 4);
            }
        };

        // Reads of a newer plane: through it on a compute queue, after the copy-back with graphics.
        ok = ok && store(0.75f) && copy(compute, false);
        if (!ok || !depthIs(back.mapped, 0.75f, 0.75f))
        {
            return fail("copies: a compute-queue copy from the target reads the stored depth");
        }
        ok = copy(gfx, false);
        if (!ok || !depthIs(back.mapped, 0.75f, 0.75f) || ds->planes_newer != 0)
        {
            return fail("copies: a graphics-queue copy from the target reads the stored depth");
        }

        // A partial copy into the target with graphics: the stores reach it first and the copy is kept.
        fill_upload(0.125f);
        ok = store(0.5f) && copy(gfx, true);
        {
            std::lock_guard il(images.mutex());
            if (!ok || ds->planes_newer != 0 || !images.needsPrepare(*depth, false))
            {
                return fail("copies: planes after a graphics-queue copy into the target");
            }
        }
        // The plane, filled from the target again, holds the copy too.
        ok = run(vk, compute, [&](VkCommandBuffer cb, std::vector<std::function<void()>>& after) {
            std::lock_guard il(images.mutex());
            const std::pair<VkGuestImage*, bool> items[] = {{depth, false}};
            images.prepareBatch(cb, items, &after);
            readBack(cb, depth->image, VK_IMAGE_ASPECT_COLOR_BIT, back.buffer);
        });
        if (!ok || !depthIs(back.mapped, 0.125f, 0.5f))
        {
            return fail("copies: the depth plane after a graphics-queue copy into the target");
        }
        ok = resolved();
        if (!ok || !depthIs(back.mapped, 0.125f, 0.5f))
        {
            return fail("copies: the target after a graphics-queue copy into it");
        }

        // A partial copy into the target on a compute queue goes to the plane, and reaches the target with the
        // stores at the next copy-back.
        fill_upload(0.0625f);
        ok = store(1.0f) && copy(compute, true) && resolved();
        if (!ok || !depthIs(back.mapped, 0.0625f, 1.0f))
        {
            return fail("copies: the target after a compute-queue copy into it");
        }
        std::printf("[PASS] vk_depth_planes copies through the planes\n");
        return 0;
    }
} // namespace

int main()
{
    std::string err;
    VkConfig config{};
    config.preferred_device = ame::config().vk.device;
    auto vk = VkBackend::create(config, &err);
    if (!vk)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", err.c_str());
        return kSkip;
    }
    VkImageCache images(*vk);
    std::unique_ptr<uint8_t[], AlignedFree> guest(static_cast<uint8_t*>(std::aligned_alloc(kGuestBlock, 3 * kGuestBlock)));
    std::memset(guest.get(), 0, 3 * kGuestBlock);

    const uint64_t va = reinterpret_cast<uint64_t>(guest.get());
    const int d32 = roundTrip(*vk, images, va, VK_FORMAT_D32_SFLOAT_S8_UINT);
    if (d32 != 0)
    {
        return d32;
    }
    // Native on RADV; NVIDIA substitutes D32_SFLOAT_S8_UINT.
    const int d16 = roundTrip(*vk, images, va + kGuestBlock, VK_FORMAT_D16_UNORM_S8_UINT);
    if (d16 != 0 && d16 != kSkip)
    {
        return d16;
    }
    if (const int c = copies(*vk, images, va + 2 * kGuestBlock); c != 0)
    {
        return c;
    }
    vk->waitIdle();
    std::printf("[PASS] vk_depth_planes (%s)\n", vk->deviceName().c_str());
    return 0;
}
