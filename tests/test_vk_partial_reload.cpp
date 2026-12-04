// An image written only by a writer that reports its bytes (DirectStorage, XMem copies) uploads again only the
// levels those bytes touch; any other write still uploads the whole image. A three-level R8 image lives in a section
// mapped twice, like xmem's texture pages: the image at the first view, writes the tracker cannot see made through
// the second. After a reported write into level 1, level 1 holds the new bytes and level 0 keeps what was uploaded
// before (its unseen change is not copied); a reported write into level 0 then brings it in. Before those, a CPU
// store through the first view uploads every level. The image is packed linear, then tiled in 4 KiB blocks and
// detiled on the CPU and on the GPU. Needs uffd_wp write tracking. Runs on the default GPU and on AMD
// (AME_VK_DEVICE=AMD); skips (77) without a usable Vulkan device.

#include "common/config.hpp"
#include "platform/host_vm.hpp"
#include "platform/host_write_tracker.hpp"
#include "xbox/d3d12/texture_layout.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace
{
    using namespace ame;
    using namespace ame::xbox::d3d12;

    constexpr int kSkip = 77;
    constexpr int kNotApplicable = -1; // a scenario that does not apply to a variant
    constexpr uint32_t kWidth = 256;
    constexpr uint32_t kHeight = 128;
    constexpr uint32_t kMips = 3;
    constexpr uint64_t kPage64K = 64 * 1024;

    // Level sizes and their packed offsets: the readback layout, and VkImageCache's for a layout-less linear image.
    constexpr std::array<uint64_t, kMips> kLevelBytes{kWidth * kHeight, (kWidth / 2) * (kHeight / 2),
                                                      (kWidth / 4) * (kHeight / 4)};
    constexpr std::array<uint64_t, kMips> kLevelOffset{0, kLevelBytes[0], kLevelBytes[0] + kLevelBytes[1]};
    constexpr uint64_t kBytes = kLevelOffset[2] + kLevelBytes[2];

    // 4 KiB blocks of 64x64 R8 elements, Morton order inside a block.
    constexpr uint32_t kBlockBits = 12;
    constexpr uint32_t kBlockSide = 64;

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
            const uint32_t pitch = std::max(kWidth >> m, kBlockSide);
            const uint32_t rows = std::max(kHeight >> m, kBlockSide);
            lm.offset = offset;
            lm.size = uint64_t{pitch} * rows;
            lm.slice_2d_bytes = lm.size;
            lm.pitch_bytes = pitch;
            lm.pitch_elements = pitch;
            lm.padded_height_elements = rows;
            lm.swizzle_mode = 5; // 4KB_S
            lm.swizzle = &pattern;
            offset += lm.size;
        }
        l.size = offset;
        l.array_slice_bytes = offset;
        return l;
    }

    // Where each level's texels live in guest memory: packed linear (no layout) or through a tiled layout.
    struct Shape
    {
        const TextureLayout* layout{nullptr};

        uint64_t bytes() const { return layout ? layout->size : kBytes; }
        uint64_t levelStart(uint32_t m) const { return layout ? layout->blockBase(m) : kLevelOffset[m]; }
        uint64_t levelBytes(uint32_t m) const { return layout ? layout->mip_levels[m].size : kLevelBytes[m]; }
        uint64_t at(uint32_t m, uint32_t x, uint32_t y) const
        {
            return layout ? layout->elementOffset(m, x, y, 0) : kLevelOffset[m] + uint64_t{y} * (kWidth >> m) + x;
        }
    };

    int fail(const char* variant, const char* what)
    {
        std::fprintf(stderr, "[FAIL] %s: %s\n", variant, what);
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

    void fill(uint8_t* level, uint64_t bytes, uint32_t mip, uint8_t seed)
    {
        for (uint64_t i = 0; i < bytes; ++i)
        {
            level[i] = static_cast<uint8_t>(seed + i * 7 + mip * 31);
        }
    }

    // Prepares the image as a translation would and reads every level back into `back`; with `clear`, the GPU
    // clears every level to that value in between, as a draw or clear the title recorded would. The prepare skips
    // `overwritten_levels` as VkImageCache::prepare() does for a write that covers them whole.
    bool uploadAndRead(VkBackend& vk, VkImageCache& images, VkGuestImage& img, HostBuffer& back, bool cpu_detile,
                       std::optional<uint8_t> clear = std::nullopt, uint32_t overwritten_levels = 0)
    {
        images.nextSubmission();
        VkQueueState& q = vk.universalQueue();
        uint64_t submitted = 0;
        {
            std::lock_guard lock(q.submit_mutex);
            VkCommandBuffer cb = vk.beginCommands(q);
            if (cb == VK_NULL_HANDLE)
            {
                return false;
            }
            std::vector<std::function<void()>> before;
            std::vector<std::function<void()>> after;
            VkImageCache::PrepareSplit split{};
            split.allow_cpu_detile = cpu_detile;
            split.before_submission = &before;
            const std::pair<VkGuestImage*, bool> item{&img, true};
            {
                std::lock_guard il(images.mutex());
                img.overwritten_levels = overwritten_levels;
                images.prepareBatch(cb, std::span(&item, 1), &after, &split);
                img.overwritten_levels = 0;
            }
            for (const auto& fn : before)
            {
                fn();
            }
            if (clear)
            {
                VkMemoryBarrier2 ub{};
                ub.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                ub.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                ub.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
                ub.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                ub.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                VkDependencyInfo udi{};
                udi.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                udi.memoryBarrierCount = 1;
                udi.pMemoryBarriers = &ub;
                vkCmdPipelineBarrier2(cb, &udi); // the upload's writes before the clear's
                VkClearColorValue value{};
                value.float32[0] = static_cast<float>(*clear) / 255.0f;
                const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, kMips, 0, 1};
                vkCmdClearColorImage(cb, img.image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
                images.gpuWrote(img);
            }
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
            std::array<VkBufferImageCopy, kMips> copies{};
            for (uint32_t m = 0; m < kMips; ++m)
            {
                copies[m].bufferOffset = kLevelOffset[m];
                copies[m].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
                copies[m].imageExtent = {kWidth >> m, kHeight >> m, 1};
            }
            vkCmdCopyImageToBuffer(cb, img.image, VK_IMAGE_LAYOUT_GENERAL, back.buffer, kMips, copies.data());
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

    // Whether level `mip` read back equals that level of a snapshot of guest memory.
    bool levelEquals(const HostBuffer& back, const Shape& shape, const std::vector<uint8_t>& guest, uint32_t mip)
    {
        const uint32_t w = kWidth >> mip;
        const uint32_t h = kHeight >> mip;
        for (uint32_t y = 0; y < h; ++y)
        {
            for (uint32_t x = 0; x < w; ++x)
            {
                if (back.mapped[kLevelOffset[mip] + uint64_t{y} * w + x] != guest[shape.at(mip, x, y)])
                {
                    return false;
                }
            }
        }
        return true;
    }

    struct Variant
    {
        const char* name;
        const TextureLayout* layout;
        bool cpu_detile;
    };

    VkImageDesc imageDesc(uint64_t va, const TextureLayout* layout)
    {
        VkImageDesc desc{};
        desc.va = va;
        desc.type = VK_IMAGE_TYPE_2D;
        desc.format = VK_FORMAT_R8_UNORM;
        desc.width = kWidth;
        desc.height = kHeight;
        desc.mips = kMips;
        desc.texel_bytes = 1;
        desc.layout = layout;
        return desc;
    }

    // One image at `va`, seen at `image_view` and written unseen at `other_view`: 0 pass, kSkip, or 1 failure.
    int runVariant(VkBackend& vk, const Variant& variant, uint64_t va, uint8_t* image_view, uint8_t* other_view)
    {
        auto& tracker = platform::WriteTracker::instance();
        const Shape shape{variant.layout};
        const char* name = variant.name;
        VkImageCache images(vk);
        for (uint32_t m = 0; m < kMips; ++m)
        {
            fill(image_view + shape.levelStart(m), shape.levelBytes(m), m, 1);
        }
        VkGuestImage* img = images.acquire(imageDesc(va, variant.layout), ImageRole::sampled);
        HostBuffer back;
        if (!img || !back.create(vk, kBytes))
        {
            return fail(name, "image / readback buffer");
        }
        int result = 0;
        auto check = [&]() -> bool {
            if (!uploadAndRead(vk, images, *img, back, variant.cpu_detile))
            {
                result = fail(name, "submission");
                return false;
            }
            return true;
        };
        auto snapshot = [&] { return std::vector<uint8_t>(image_view, image_view + shape.bytes()); };
        // First upload, which watches the image.
        std::vector<uint8_t> uploaded = snapshot();
        if (!check() || img->watch == 0)
        {
            vk.waitIdle();
            if (result == 0 && img->watch == 0)
            {
                std::printf("[SKIP] %s: the image is fingerprinted, not watched, on %s\n", name,
                            vk.deviceName().c_str());
                return kSkip;
            }
            return result;
        }
        for (uint32_t m = 0; m < kMips; ++m)
        {
            if (!levelEquals(back, shape, uploaded, m))
            {
                return fail(name, "first upload differs from guest memory");
            }
        }

        // A store the tracker only sees by page uploads every level: level 2 changed unseen first.
        fill(other_view + shape.levelStart(2), shape.levelBytes(2), 2, 90);
        image_view[shape.at(0, 5, 0)] ^= 0xFF;
        if (!check())
        {
            return result;
        }
        std::vector<uint8_t> now = snapshot();
        for (uint32_t m = 0; m < kMips; ++m)
        {
            if (!levelEquals(back, shape, now, m))
            {
                return fail(name, "a CPU store did not upload every level");
            }
        }
        uploaded = now;

        // Level 0 changes where nobody reports it, level 1 by a reported write.
        fill(other_view + shape.levelStart(0), shape.levelBytes(0), 0, 50);
        fill(other_view + shape.levelStart(1), shape.levelBytes(1), 1, 60);
        const platform::WriteRange level1{va + shape.levelStart(1), shape.levelBytes(1)};
        tracker.noteProducerWrites(std::span(&level1, 1));
        if (!check())
        {
            return result;
        }
        now = snapshot();
        if (!levelEquals(back, shape, now, 1) || !levelEquals(back, shape, uploaded, 0) ||
            !levelEquals(back, shape, uploaded, 2))
        {
            return fail(name, "a reported write into level 1 did not upload exactly level 1");
        }

        // A reported write into the first bytes of level 0 brings the whole level in.
        const platform::WriteRange level0{va + shape.levelStart(0) + 64, 256};
        tracker.noteProducerWrites(std::span(&level0, 1));
        if (!check())
        {
            return result;
        }
        if (!levelEquals(back, shape, now, 0) || !levelEquals(back, shape, now, 1) ||
            !levelEquals(back, shape, uploaded, 2))
        {
            return fail(name, "a reported write into level 0 did not upload level 0");
        }
        vk.waitIdle();
        return 0;
    }

    // The section both views show (main): the remap scenario maps another part of it under the image.
    platform::VmSectionHandle g_section = platform::kInvalidVmSection;
    constexpr uint64_t kRemapPage = 4096;
    constexpr uint64_t kRemapSource = 1ull << 20; // a section offset no image covers

    // A remap of a page under an image, reported as xmem reports one: the image stays (same id, a new mapping
    // generation), and its next use reloads only the level over that page, which shows the new page's bytes; a
    // write the tracker did not see elsewhere is not copied. CPU-staged uploads only: the GPU reads guest memory
    // through 64 KiB page imports (VkBackend::setPageSource) and a 4 KiB remap cannot be shown to it.
    int runRemapped(VkBackend& vk, const Variant& variant, uint64_t va, uint8_t* image_view, uint8_t* other_view)
    {
        if (!variant.cpu_detile)
        {
            return kNotApplicable;
        }
        const Shape shape{variant.layout};
        const char* name = variant.name;
        VkImageCache images(vk);
        for (uint32_t m = 0; m < kMips; ++m)
        {
            fill(image_view + shape.levelStart(m), shape.levelBytes(m), m, 5);
        }
        VkGuestImage* img = images.acquire(imageDesc(va, variant.layout), ImageRole::sampled);
        HostBuffer back;
        if (!img || !back.create(vk, kBytes))
        {
            return fail(name, "image / readback buffer");
        }
        int result = 0;
        auto check = [&]() -> bool {
            if (!uploadAndRead(vk, images, *img, back, variant.cpu_detile))
            {
                result = fail(name, "submission");
                return false;
            }
            return true;
        };
        auto snapshot = [&] { return std::vector<uint8_t>(image_view, image_view + shape.bytes()); };
        const std::vector<uint8_t> uploaded = snapshot();
        if (!check())
        {
            return result;
        }
        const uint64_t id = img->id;

        // Level 1 starts on a page in both shapes; levels 0 and 2 change where nobody reports it.
        const uint64_t page_offset = shape.levelStart(1);
        if (page_offset % kRemapPage != 0 || page_offset + kRemapPage > shape.levelStart(1) + shape.levelBytes(1))
        {
            return fail(name, "level 1 does not hold a whole page");
        }
        fill(other_view + shape.levelStart(0), shape.levelBytes(0), 0, 80);
        fill(other_view + shape.levelStart(2), shape.levelBytes(2), 2, 81);
        fill(other_view + kRemapSource, kRemapPage, 1, 99);
        auto* page = image_view + page_offset;
        if (!platform::vmMapView(g_section, kRemapSource, kRemapPage, page, platform::VmPlacement::replace,
                                 platform::VmProt::read | platform::VmProt::write))
        {
            return fail(name, "remap");
        }
        platform::WriteTracker::instance().registerRegion(va + page_offset, kRemapPage);
        images.mappingChanged(va + page_offset, kRemapPage);
        const bool checked = check();
        const std::vector<uint8_t> now = snapshot();
        // The page as it was, for the next scenario.
        platform::vmMapView(g_section, page_offset, kRemapPage, page, platform::VmPlacement::replace,
                            platform::VmProt::read | platform::VmProt::write);
        platform::WriteTracker::instance().registerRegion(va + page_offset, kRemapPage);
        if (!checked)
        {
            return result;
        }
        if (images.findById(va, id) != img || img->mapping_generation != 1)
        {
            return fail(name, "the remap did not keep the image with a new mapping generation");
        }
        if (!levelEquals(back, shape, now, 1) || !levelEquals(back, shape, uploaded, 0) ||
            !levelEquals(back, shape, uploaded, 2))
        {
            return fail(name, "a remap did not reload exactly the level over the page");
        }
        vk.waitIdle();
        return 0;
    }

    // A write that overwrites a level whole skips loading it; the other levels still come from guest memory.
    int runOverwritten(VkBackend& vk, const Variant& variant, uint64_t va, uint8_t* image_view, uint8_t*)
    {
        const Shape shape{variant.layout};
        const char* name = variant.name;
        VkImageCache images(vk);
        for (uint32_t m = 0; m < kMips; ++m)
        {
            fill(image_view + shape.levelStart(m), shape.levelBytes(m), m, 123);
        }
        const std::vector<uint8_t> guest(image_view, image_view + shape.bytes());
        VkGuestImage* img = images.acquire(imageDesc(va, variant.layout), ImageRole::sampled);
        HostBuffer back;
        if (!img || !back.create(vk, kBytes))
        {
            return fail(name, "image / readback buffer");
        }
        if (!uploadAndRead(vk, images, *img, back, variant.cpu_detile, std::nullopt, 1u << 1))
        {
            return fail(name, "submission");
        }
        if (!img->loaded || !levelEquals(back, shape, guest, 0) || !levelEquals(back, shape, guest, 2))
        {
            return fail(name, "the levels a write does not overwrite were not loaded");
        }
        if (levelEquals(back, shape, guest, 1))
        {
            return fail(name, "the level a write overwrites whole was loaded");
        }
        vk.waitIdle();
        return 0;
    }

    // Whether every texel of level `mip` read back is `value`.
    bool levelIs(const HostBuffer& back, uint32_t mip, uint8_t value)
    {
        const uint8_t* level = back.mapped + kLevelOffset[mip];
        return std::all_of(level, level + kLevelBytes[mip], [value](uint8_t b) { return b == value; });
    }

    // An image the GPU wrote: CPU stores and reported writes older than the GPU's write never replace its contents,
    // a newer reported write replaces only the levels it touches, and one into every level makes it a CPU-written
    // image again, watched by page.
    int runGpuWritten(VkBackend& vk, const Variant& variant, uint64_t va, uint8_t* image_view, uint8_t* other_view)
    {
        auto& tracker = platform::WriteTracker::instance();
        const Shape shape{variant.layout};
        const char* name = variant.name;
        VkImageCache images(vk);
        for (uint32_t m = 0; m < kMips; ++m)
        {
            fill(image_view + shape.levelStart(m), shape.levelBytes(m), m, 3);
        }
        VkGuestImage* img = images.acquire(imageDesc(va, variant.layout), ImageRole::sampled);
        HostBuffer back;
        if (!img || !back.create(vk, kBytes))
        {
            return fail(name, "image / readback buffer");
        }
        int result = 0;
        auto check = [&](std::optional<uint8_t> clear = std::nullopt) -> bool {
            if (!uploadAndRead(vk, images, *img, back, variant.cpu_detile, clear))
            {
                result = fail(name, "submission");
                return false;
            }
            return true;
        };
        auto snapshot = [&] { return std::vector<uint8_t>(image_view, image_view + shape.bytes()); };
        constexpr uint8_t kGpu = 0xA5;
        // Uploaded, then cleared by the GPU in the same submission.
        if (!check(kGpu))
        {
            return result;
        }
        if (!img->gpu_written)
        {
            return fail(name, "the clear did not make the image GPU-written");
        }
        for (uint32_t m = 0; m < kMips; ++m)
        {
            if (!levelIs(back, m, kGpu))
            {
                return fail(name, "the GPU clear is not in the image");
            }
        }

        // CPU stores the tracker sees by page, and through the other view: no scan, no reload.
        image_view[shape.at(0, 3, 3)] ^= 0xFF;
        fill(other_view + shape.levelStart(2), shape.levelBytes(2), 2, 70);
        if (!check())
        {
            return result;
        }
        if (!img->reported_watch)
        {
            return fail(name, "the GPU-written image is still watched by page");
        }
        for (uint32_t m = 0; m < kMips; ++m)
        {
            if (!levelIs(back, m, kGpu))
            {
                return fail(name, "a CPU store replaced what the GPU wrote");
            }
        }

        // A reported write before the GPU's: the GPU's bytes stay.
        const platform::WriteRange level2{va + shape.levelStart(2), shape.levelBytes(2)};
        tracker.noteProducerWrites(std::span(&level2, 1));
        images.gpuWrote(*img); // a GPU write recorded after it, its bytes as they are
        if (!check())
        {
            return result;
        }
        if (!levelIs(back, 2, kGpu))
        {
            return fail(name, "a reported write older than the GPU's replaced it");
        }

        // A newer reported write into level 1: only level 1 comes from guest memory.
        fill(other_view + shape.levelStart(1), shape.levelBytes(1), 1, 40);
        const platform::WriteRange level1{va + shape.levelStart(1), shape.levelBytes(1)};
        tracker.noteProducerWrites(std::span(&level1, 1));
        if (!check())
        {
            return result;
        }
        std::vector<uint8_t> now = snapshot();
        if (!levelEquals(back, shape, now, 1) || !levelIs(back, 0, kGpu) || !levelIs(back, 2, kGpu) ||
            !img->gpu_written)
        {
            return fail(name, "a newer reported write did not replace exactly its level");
        }

        // A newer reported write into every level: all of it comes from guest memory, watched by page from then on.
        const platform::WriteRange all{va, shape.bytes()};
        tracker.noteProducerWrites(std::span(&all, 1));
        tracker.dropProducerRange(va, shape.bytes());
        if (!check())
        {
            return result;
        }
        now = snapshot();
        for (uint32_t m = 0; m < kMips; ++m)
        {
            if (!levelEquals(back, shape, now, m))
            {
                return fail(name, "a reported write into every level did not reload it");
            }
        }
        if (img->gpu_written || img->reported_watch || img->watch == 0)
        {
            return fail(name, "an image reloaded whole from guest memory is still GPU-written");
        }
        image_view[shape.at(0, 9, 1)] ^= 0x5A;
        if (!check())
        {
            return result;
        }
        now = snapshot();
        if (!levelEquals(back, shape, now, 0))
        {
            return fail(name, "a CPU store into the CPU-written image again was not uploaded");
        }
        vk.waitIdle();
        return 0;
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
    // A zero-copy UMA image reads guest memory itself; the staged upload is the one under test.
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

    // One import slab of section: the backend imports physical pages a slab at a time.
    const uint64_t section_bytes = vk->backingSlabBytes();
    const platform::VmSectionHandle section = platform::vmSectionCreate(section_bytes);
    g_section = section;
    // Both the view and the section offsets of its pages are 64 KiB aligned, as xmem's are.
    void* placeholder = platform::vmReservePlaceholder(section_bytes, kPage64K);
    auto* view1 = static_cast<uint8_t*>(platform::vmMapView(section, 0, section_bytes, placeholder,
                                                            platform::VmPlacement::replace,
                                                            platform::VmProt::read | platform::VmProt::write));
    auto* view2 = static_cast<uint8_t*>(platform::vmMapView(section, 0, section_bytes, nullptr,
                                                            platform::VmPlacement::anywhere,
                                                            platform::VmProt::read | platform::VmProt::write));
    if (section == platform::kInvalidVmSection || !view1 || !view2)
    {
        return fail("setup", "section views");
    }
    const uint64_t va = reinterpret_cast<uint64_t>(view1);
    tracker.registerRegion(va, section_bytes);
    // Section pages, as xmem's physical pages are: RADV imports them as dma-bufs, so the image stays watched.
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

    const SwizzlePattern pattern = mortonPattern();
    const TextureLayout tiled = tiledLayout(pattern);
    const Variant variants[] = {
        {"linear", nullptr, true},
        {"tiled, CPU detile", &tiled, true},
        {"tiled, GPU detile", &tiled, false},
    };
    using Scenario = int (*)(VkBackend&, const Variant&, uint64_t, uint8_t*, uint8_t*);
    const std::pair<const char*, Scenario> scenarios[] = {
        {"CPU-written", runVariant},
        {"GPU-written", runGpuWritten},
        {"remapped", runRemapped},
        {"overwritten level", runOverwritten},
    };
    int result = 0;
    for (const auto& [scenario, run] : scenarios)
    {
        for (const Variant& v : variants)
        {
            const int r = run(*vk, v, va, view1, view2);
            tracker.dropProducerRange(va, section_bytes);
            if (r == kNotApplicable)
            {
                continue;
            }
            if (r == kSkip)
            {
                return kSkip;
            }
            if (r != 0)
            {
                result = r;
                break;
            }
            std::printf("[PASS] vk_partial_reload %s, %s (%s)\n", scenario, v.name, vk->deviceName().c_str());
        }
    }
    platform::vmUnmapView(view2, section_bytes);
    platform::vmReleasePlaceholder(placeholder, section_bytes);
    platform::vmSectionClose(section);
    return result;
}
