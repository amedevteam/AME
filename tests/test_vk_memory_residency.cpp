// Vulkan VRAM residency, memory priority, pageable device-local memory, and host-memory overflow fallback test.
// Runs on the default GPU, on AMD (AME_VK_DEVICE=AMD), and under validation (AME_VK_VALIDATION=1); skips (77)
// without a usable Vulkan device.

#include "common/config.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace
{
    using namespace ame::xbox::d3d12;

    constexpr int kSkip = 77;
    constexpr size_t kGuestBlock = 64 * 1024;

    struct AlignedFree
    {
        void operator()(void* p) const noexcept { std::free(p); }
    };

    int fail(const char* what)
    {
        std::fprintf(stderr, "[FAIL] %s\n", what);
        return 1;
    }

    bool hasNonDeviceLocalType(const VkBackend& vk, uint32_t type_bits)
    {
        return vk.findMemoryType(type_bits, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).has_value();
    }
} // namespace

int main()
{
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

    const VkMemoryBudget budget = vk->queryMemoryBudget(true);
    std::printf("[INFO] device=%s budget_ext=%d priority_ext=%d pageable_ext=%d device_size=%lluMiB "
                "device_budget=%lluMiB device_usage=%lluMiB host_size=%lluMiB\n",
                vk->deviceName().c_str(), vk->memoryBudget() ? 1 : 0, vk->memoryPriority() ? 1 : 0,
                vk->pageableDeviceLocalMemory() ? 1 : 0, static_cast<unsigned long long>(budget.device_size >> 20),
                static_cast<unsigned long long>(budget.device_budget >> 20),
                static_cast<unsigned long long>(budget.device_usage >> 20),
                static_cast<unsigned long long>(budget.host_size >> 20));

    if (vk->pageableDeviceLocalMemory() && (!vk->memoryPriority() || !vk->vkSetDeviceMemoryPriorityEXT))
    {
        return fail("pageableDeviceLocalMemory requires memoryPriority and vkSetDeviceMemoryPriorityEXT");
    }

    VkDevice dev = vk->device();

    // 1. Priority-tagged device-local BDA buffer + dynamic priority adjustment.
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = 64 * 1024;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        VkBuffer buf = VK_NULL_HANDLE;
        if (vkCreateBuffer(dev, &bci, nullptr, &buf) != VK_SUCCESS)
        {
            return fail("vkCreateBuffer (device-local priority buffer)");
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, buf, &req);
        VkMemoryAllocateFlagsInfo flags{};
        flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocRequest alloc_req{};
        alloc_req.requirements = req;
        alloc_req.preferred_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        alloc_req.priority = memory_priority::kTarget;
        alloc_req.allow_host_overflow = true;
        alloc_req.next = &flags;
        const VkMemoryAllocation alloc = vk->allocateMemory(alloc_req);
        if (alloc.memory == VK_NULL_HANDLE)
        {
            vkDestroyBuffer(dev, buf, nullptr);
            return fail("allocateMemory (device-local priority buffer)");
        }
        if (vkBindBufferMemory(dev, buf, alloc.memory, 0) != VK_SUCCESS)
        {
            vkDestroyBuffer(dev, buf, nullptr);
            vkFreeMemory(dev, alloc.memory, nullptr);
            return fail("vkBindBufferMemory (device-local priority buffer)");
        }
        vk->setMemoryPriority(alloc.memory, memory_priority::kCold);
        vk->setMemoryPriority(alloc.memory, memory_priority::kTarget);
        VkBufferDeviceAddressInfo bda{};
        bda.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bda.buffer = buf;
        if (vkGetBufferDeviceAddress(dev, &bda) == 0)
        {
            vkDestroyBuffer(dev, buf, nullptr);
            vkFreeMemory(dev, alloc.memory, nullptr);
            return fail("vkGetBufferDeviceAddress returned 0");
        }
        vkDestroyBuffer(dev, buf, nullptr);
        vkFreeMemory(dev, alloc.memory, nullptr);
    }

    // 2. Host-memory overflow path under a zero device-local budget cap:
    //    - Low-priority staging BDA buffer overflows to non-DEVICE_LOCAL host memory and works on GPU.
    //    - Sampled optimal-tiling shadow image overflows to non-DEVICE_LOCAL host memory, accepts GPU upload via
    //      VkImageCache::prepare(), and reads back exact pixel data.
    //    - Render-target shadow image still prefers DEVICE_LOCAL even under tight budget.
    {
        vk->setDeviceBudgetCap(0);
        const uint64_t overflow_before = vk->overflowAllocations();

        // 2a. Staging buffer overflow.
        VkBufferCreateInfo sbci{};
        sbci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        sbci.size = 64 * 1024;
        sbci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        VkBuffer staging_buf = VK_NULL_HANDLE;
        if (vkCreateBuffer(dev, &sbci, nullptr, &staging_buf) != VK_SUCCESS)
        {
            return fail("vkCreateBuffer (overflow staging)");
        }
        VkMemoryRequirements sreq{};
        vkGetBufferMemoryRequirements(dev, staging_buf, &sreq);
        VkMemoryAllocateFlagsInfo sflags{};
        sflags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        sflags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocRequest salloc_req{};
        salloc_req.requirements = sreq;
        salloc_req.preferred_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        salloc_req.priority = memory_priority::kStaging;
        salloc_req.allow_host_overflow = true;
        salloc_req.next = &sflags;
        const VkMemoryAllocation salloc = vk->allocateMemory(salloc_req);
        if (salloc.memory == VK_NULL_HANDLE || vkBindBufferMemory(dev, staging_buf, salloc.memory, 0) != VK_SUCCESS)
        {
            vkDestroyBuffer(dev, staging_buf, nullptr);
            if (salloc.memory != VK_NULL_HANDLE)
            {
                vkFreeMemory(dev, salloc.memory, nullptr);
            }
            return fail("allocateMemory/bind (overflow staging)");
        }
        if (hasNonDeviceLocalType(*vk, sreq.memoryTypeBits))
        {
            if (salloc.device_local || !salloc.overflowed)
            {
                vkDestroyBuffer(dev, staging_buf, nullptr);
                vkFreeMemory(dev, salloc.memory, nullptr);
                return fail("expected low-priority staging buffer to overflow to host memory under 0 budget");
            }
        }
        vkDestroyBuffer(dev, staging_buf, nullptr);
        vkFreeMemory(dev, salloc.memory, nullptr);

        // 2b. Sampled shadow image overflow + GPU upload + GPU readback verification.
        VkImageCache images(*vk);
        constexpr uint32_t kDim = 64;
        constexpr uint32_t kImageBytes = kDim * kDim * 4;
        std::unique_ptr<uint32_t[], AlignedFree> guest(static_cast<uint32_t*>(std::aligned_alloc(kGuestBlock, kGuestBlock)));
        std::memset(guest.get(), 0, kGuestBlock);
        for (uint32_t i = 0; i < kDim * kDim; ++i)
        {
            guest[i] = 0xFF000000u | ((i & 0xFFu) << 16) | (((i >> 6) & 0xFFu) << 8) | ((i * 7u) & 0xFFu);
        }
        VkImageDesc sampled_desc{};
        sampled_desc.va = reinterpret_cast<uint64_t>(guest.get());
        sampled_desc.type = VK_IMAGE_TYPE_2D;
        sampled_desc.format = VK_FORMAT_R8G8B8A8_UNORM;
        sampled_desc.width = kDim;
        sampled_desc.height = kDim;
        sampled_desc.texel_bytes = 4;
        VkGuestImage* sampled_img = images.acquire(sampled_desc, ImageRole::sampled);
        if (!sampled_img || sampled_img->memory == VK_NULL_HANDLE)
        {
            return fail("VkImageCache::acquire (overflow sampled image)");
        }
        VkMemoryRequirements ireq{};
        vkGetImageMemoryRequirements(dev, sampled_img->image, &ireq);
        if (hasNonDeviceLocalType(*vk, ireq.memoryTypeBits))
        {
            if (sampled_img->device_local)
            {
                return fail("expected sampled image to overflow to host memory under 0 budget");
            }
            if (vk->overflowAllocations() <= overflow_before)
            {
                return fail("expected overflowAllocations counter to increase");
            }
        }

        // Verify GPU can actually copy into the host-overflow optimal image and read back identical texels.
        if (vk->resolve(sampled_desc.va, kImageBytes).has_value())
        {
            VkBufferCreateInfo rbci{};
            rbci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            rbci.size = kImageBytes;
            rbci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            VkBuffer rb_buf = VK_NULL_HANDLE;
            if (vkCreateBuffer(dev, &rbci, nullptr, &rb_buf) != VK_SUCCESS)
            {
                return fail("vkCreateBuffer (readback)");
            }
            VkMemoryRequirements rbreq{};
            vkGetBufferMemoryRequirements(dev, rb_buf, &rbreq);
            VkMemoryAllocRequest rballoc_req{};
            rballoc_req.requirements = rbreq;
            rballoc_req.required_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            rballoc_req.preferred_flags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            rballoc_req.avoid_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            rballoc_req.priority = memory_priority::kStaging;
            const VkMemoryAllocation rballoc = vk->allocateMemory(rballoc_req);
            void* mapped = nullptr;
            if (rballoc.memory == VK_NULL_HANDLE || vkBindBufferMemory(dev, rb_buf, rballoc.memory, 0) != VK_SUCCESS ||
                vkMapMemory(dev, rballoc.memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
            {
                vkDestroyBuffer(dev, rb_buf, nullptr);
                if (rballoc.memory != VK_NULL_HANDLE)
                {
                    vkFreeMemory(dev, rballoc.memory, nullptr);
                }
                return fail("allocate/bind/map readback buffer");
            }
            std::memset(mapped, 0, kImageBytes);

            VkQueueState& q = vk->universalQueue();
            uint64_t submitted = 0;
            {
                std::lock_guard lock(q.submit_mutex);
                VkCommandBuffer cb = vk->beginCommands(q);
                if (cb == VK_NULL_HANDLE)
                {
                    return fail("beginCommands");
                }
                std::vector<std::function<void()>> after;
                images.prepare(cb, *sampled_img, true, &after);
                VkMemoryBarrier2 mb{};
                mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                mb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                VkDependencyInfo di{};
                di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                di.memoryBarrierCount = 1;
                di.pMemoryBarriers = &mb;
                vkCmdPipelineBarrier2(cb, &di);

                VkBufferImageCopy copy{};
                copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                copy.imageExtent = {kDim, kDim, 1};
                vkCmdCopyImageToBuffer(cb, sampled_img->image, VK_IMAGE_LAYOUT_GENERAL, rb_buf, 1, &copy);
                vkEndCommandBuffer(cb);
                submitted = vk->submit(q, std::span(&cb, 1), {}, {}, [&, cb, after = std::move(after)]() {
                    for (const auto& fn : after)
                    {
                        fn();
                    }
                    vk->freeCommands(q, cb);
                });
            }
            if (!submitted || !vk->waitValue(q, submitted, 5'000'000'000ull))
            {
                vkDestroyBuffer(dev, rb_buf, nullptr);
                vkFreeMemory(dev, rballoc.memory, nullptr);
                return fail("GPU upload/readback on overflow image timed out");
            }
            const auto* got = static_cast<const uint32_t*>(mapped);
            for (uint32_t i = 0; i < kDim * kDim; ++i)
            {
                if (got[i] != guest[i])
                {
                    std::fprintf(stderr, "[FAIL] overflow image pixel %u mismatch: got 0x%08X expected 0x%08X\n", i,
                                 got[i], guest[i]);
                    vkDestroyBuffer(dev, rb_buf, nullptr);
                    vkFreeMemory(dev, rballoc.memory, nullptr);
                    return 1;
                }
            }
            vkDestroyBuffer(dev, rb_buf, nullptr);
            vkFreeMemory(dev, rballoc.memory, nullptr);
        }

        // 2c. Render target still takes DEVICE_LOCAL even when budget cap is 0 (until real OOM).
        VkImageDesc target_desc = sampled_desc;
        target_desc.va += 0x100000;
        VkGuestImage* target_img = images.acquire(target_desc, ImageRole::target);
        if (!target_img || target_img->memory == VK_NULL_HANDLE)
        {
            return fail("VkImageCache::acquire (target image under 0 budget)");
        }
        VkMemoryRequirements treq{};
        vkGetImageMemoryRequirements(dev, target_img->image, &treq);
        if (vk->findMemoryType(treq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).has_value() &&
            !target_img->device_local)
        {
            return fail("expected render target to stay device-local under soft budget cap");
        }

        vk->setDeviceBudgetCap(std::nullopt);
        vk->waitIdle();
    }

    // 3. Cold-image demotion and priority restoration / target promotion in VkImageCache.
    {
        VkImageCache images(*vk);
        VkImageDesc desc{};
        desc.va = 0x200000000ull;
        desc.type = VK_IMAGE_TYPE_2D;
        desc.format = VK_FORMAT_R8G8B8A8_UNORM;
        desc.width = 64;
        desc.height = 64;
        desc.texel_bytes = 4;

        VkGuestImage* img = images.acquire(desc, ImageRole::sampled);
        if (!img || img->memory == VK_NULL_HANDLE)
        {
            return fail("VkImageCache::acquire (residency lifecycle)");
        }
        if (img->role != ImageRole::sampled)
        {
            return fail("expected initial role == sampled");
        }
        if (img->device_local && img->memory_priority != memory_priority::kSampled)
        {
            return fail("expected initial sampled priority == kSampled");
        }

        // Advance frames without touching the image so it becomes cold and demotes when pageable is supported.
        for (int i = 0; i < 95; ++i)
        {
            images.nextFrame();
        }
        if (vk->pageableDeviceLocalMemory() && img->device_local && img->memory_priority != memory_priority::kCold)
        {
            return fail("expected cold sampled image to demote to kCold priority");
        }

        // Touching it as sampled restores kSampled priority.
        if (images.acquire(desc, ImageRole::sampled) != img)
        {
            return fail("expected cache hit on re-acquire");
        }
        if (img->device_local && img->memory_priority != memory_priority::kSampled)
        {
            return fail("expected re-acquired sampled image to restore kSampled priority");
        }

        // Binding it as a render target promotes role and priority to kTarget.
        if (images.acquire(desc, ImageRole::target) != img)
        {
            return fail("expected cache hit on target promotion");
        }
        if (img->role != ImageRole::target)
        {
            return fail("expected role promotion to target");
        }
        if (img->device_local && img->memory_priority != memory_priority::kTarget)
        {
            return fail("expected target priority promotion to kTarget");
        }
    }

    // 4. VkImageCache slab suballocation: many small optimal sampled images pack into shared slabs, free back to 0
    //    slabs when forgotten/reaped, and under budget-driven host overflow take free space device-local slabs
    //    already hold before spilling to host memory.
    {
        VkImageCache images(*vk);
        std::vector<VkGuestImage*> created;
        created.reserve(100);
        for (uint32_t i = 0; i < 100; ++i)
        {
            VkImageDesc desc{};
            desc.va = 0x300000000ull + uint64_t{i} * 0x10000ull;
            desc.type = VK_IMAGE_TYPE_2D;
            desc.format = VK_FORMAT_R8G8B8A8_UNORM;
            desc.width = 64;
            desc.height = 64;
            desc.texel_bytes = 4;
            VkGuestImage* img = images.acquire(desc, ImageRole::sampled);
            if (!img || img->memory == VK_NULL_HANDLE)
            {
                return fail("VkImageCache::acquire (slab suballocation)");
            }
            created.push_back(img);
        }
        if (images.slabCount() == 0 || images.slabCount() > 2)
        {
            return fail("expected 100 small sampled images to pack into 1-2 shared slabs");
        }
        if (created[0]->memory != created[1]->memory || created[0]->memory_offset == created[1]->memory_offset)
        {
            return fail("expected consecutive small sampled images to share a slab VkDeviceMemory at distinct offsets");
        }
        // Under a 0-byte device-local cap, a new sampled image takes free space of a device-local slab (VRAM held
        // already), of its size class or another; one larger than the free space any holds spills to host memory.
        VkMemoryRequirements slab_ireq{};
        vkGetImageMemoryRequirements(vk->device(), created[0]->image, &slab_ireq);
        if (hasNonDeviceLocalType(*vk, slab_ireq.memoryTypeBits) && created[0]->device_local)
        {
            vk->setDeviceBudgetCap(0);
            const uint64_t overflow_before = vk->overflowAllocations();
            VkImageDesc desc{};
            desc.va = 0x310000000ull;
            desc.type = VK_IMAGE_TYPE_2D;
            desc.format = VK_FORMAT_R8G8B8A8_UNORM;
            desc.width = 64;
            desc.height = 64;
            desc.texel_bytes = 4;
            VkGuestImage* held = images.acquire(desc, ImageRole::sampled);
            desc.va = 0x314000000ull;
            desc.width = 512;
            desc.height = 512;
            VkGuestImage* other_class = images.acquire(desc, ImageRole::sampled);
            desc.va = 0x318000000ull;
            desc.width = 2048;
            desc.height = 2048;
            VkGuestImage* spilled = images.acquire(desc, ImageRole::sampled);
            vk->setDeviceBudgetCap(std::nullopt);
            if (!held || !held->device_local || held->memory != created[0]->memory)
            {
                return fail("expected a sampled image under 0 budget cap to take free space of a device-local slab");
            }
            if (!other_class || !other_class->device_local || other_class->memory != created[0]->memory)
            {
                return fail("expected a sampled image under 0 budget cap to take free space of another size class's "
                            "device-local slab");
            }
            if (!spilled || spilled->device_local || vk->overflowAllocations() <= overflow_before)
            {
                return fail("expected sampled slab allocation to spill to host memory under 0 budget cap");
            }
        }
        images.forget(0x300000000ull, 0x20000000ull);
        vk->waitIdle();
        // Trigger reapLocked() now that queues are idle so all retired images return their slab ranges.
        images.forget(0x380000000ull, 0x1000ull);
        // Empty device-local slabs stay for the next images (allocating again stalls near the budget); host ones go.
        const size_t kept = images.slabCount();
        if (kept > 2)
        {
            return fail("expected only the empty device-local image slabs to stay once their images are reaped");
        }
        if (kept != 0)
        {
            VkImageDesc desc{};
            desc.va = 0x390000000ull;
            desc.type = VK_IMAGE_TYPE_2D;
            desc.format = VK_FORMAT_R8G8B8A8_UNORM;
            desc.width = 64;
            desc.height = 64;
            desc.texel_bytes = 4;
            VkGuestImage* reuse = images.acquire(desc, ImageRole::sampled);
            if (!reuse || !reuse->slab || images.slabCount() != kept)
            {
                return fail("expected a new small image to be carved from a kept empty slab");
            }
        }
    }

    // 5. Machine-tier compile admission heuristic.
    {
        constexpr uint64_t kGiB = 1ull << 30;
        if (classifyMachineTier(16 * kGiB, 8) != MachineTier::low ||
            classifyMachineTier(32 * kGiB, 4) != MachineTier::low ||
            classifyMachineTier(24 * kGiB, 12) != MachineTier::standard ||
            classifyMachineTier(32 * kGiB, 16) != MachineTier::standard ||
            classifyMachineTier(64 * kGiB, 24) != MachineTier::high ||
            classifyMachineTier(96 * kGiB, 32) != MachineTier::workstation)
        {
            return fail("unexpected classifyMachineTier result");
        }
        const CompilePolicy nv_low = chooseCompilePolicy(true, 16 * kGiB, 8);
        const CompilePolicy nv_std = chooseCompilePolicy(true, 32 * kGiB, 16);
        const CompilePolicy nv_ws = chooseCompilePolicy(true, 96 * kGiB, 32);
        if (nv_low.tier != MachineTier::low || nv_std.tier != MachineTier::standard ||
            nv_ws.tier != MachineTier::workstation)
        {
            return fail("chooseCompilePolicy tier mismatch");
        }
        if (!(nv_low.budget < nv_std.budget && nv_std.budget < nv_ws.budget) ||
            !(nv_low.max_jobs < nv_std.max_jobs && nv_std.max_jobs < nv_ws.max_jobs))
        {
            return fail("expected compile budget and max_jobs to scale across machine tiers");
        }
        if (nv_ws.max_words == 0 || nv_low.exclusive_bytes != nv_low.budget / 2)
        {
            return fail("expected NVIDIA max_words guard and exclusive threshold to stay active");
        }
        const CompilePolicy forced = chooseCompilePolicy(false, 96 * kGiB, 32, MachineTier::low);
        if (forced.tier != MachineTier::low || forced.max_words != 0)
        {
            return fail("expected tier override and RADV policy");
        }
    }

    // 6. Virtual-texture partial-mip uploads, mappingChanged reload (R4), prepareBatch, and overlap forget (R6).
    {
        constexpr uint32_t kDim = 64;
        constexpr uint64_t kMip0Bytes = kDim * kDim * 4;             // 16384
        constexpr uint64_t kMip1Bytes = (kDim / 2) * (kDim / 2) * 4; // 4096
        constexpr uint64_t kTotalBytes = kMip0Bytes + kMip1Bytes;
        constexpr uint64_t kBufBytes = 65536;
        void* raw_guest = nullptr;
        if (posix_memalign(&raw_guest, 65536, kBufBytes) != 0 || !raw_guest)
        {
            return fail("posix_memalign (partial mip guest)");
        }
        std::unique_ptr<void, decltype(&std::free)> guest_guard(raw_guest, &std::free);
        auto* guest = static_cast<uint32_t*>(raw_guest);
        std::memset(guest, 0, kBufBytes);
        for (uint32_t i = 0; i < kMip0Bytes / 4; ++i)
        {
            guest[i] = 0xAA000000u | i;
        }
        for (uint32_t i = 0; i < kMip1Bytes / 4; ++i)
        {
            guest[kMip0Bytes / 4 + i] = 0xBB000000u | i;
        }
        const uint64_t base_va = reinterpret_cast<uint64_t>(raw_guest);

        int phase = 0; // 0 = unmapped, 1 = mip1 only (partial), 2 = full
        VkImageCache images(*vk);
        images.setMappingQuery([&](uint64_t va, uint64_t size) {
            if (phase == 0)
            {
                return VkImageCache::RangeMapping::unmapped;
            }
            if (phase == 1)
            {
                if (va >= base_va + kMip0Bytes && va + size <= base_va + kTotalBytes)
                {
                    return VkImageCache::RangeMapping::full;
                }
                if (va + size > base_va + kMip0Bytes && va < base_va + kTotalBytes)
                {
                    return VkImageCache::RangeMapping::partial;
                }
                return VkImageCache::RangeMapping::unmapped;
            }
            return VkImageCache::RangeMapping::full;
        });

        VkImageDesc desc{};
        desc.va = base_va;
        desc.type = VK_IMAGE_TYPE_2D;
        desc.format = VK_FORMAT_R8G8B8A8_UNORM;
        desc.width = kDim;
        desc.height = kDim;
        desc.mips = 2;
        desc.texel_bytes = 4;
        VkGuestImage* img = images.acquire(desc, ImageRole::sampled);
        if (!img)
        {
            return fail("VkImageCache::acquire (partial mip image)");
        }

        auto run_batch = [&]() -> bool {
            VkQueueState& q = vk->universalQueue();
            uint64_t val = 0;
            {
                std::lock_guard lock(q.submit_mutex);
                VkCommandBuffer cb = vk->beginCommands(q);
                if (cb == VK_NULL_HANDLE)
                {
                    return false;
                }
                std::vector<std::function<void()>> after;
                const std::pair<VkGuestImage*, bool> item{img, true};
                images.prepareBatch(cb, std::span{&item, 1}, &after);
                vkEndCommandBuffer(cb);
                val = vk->submit(q, std::span(&cb, 1), {}, {}, [vk = vk.get(), &q, cb, after = std::move(after)]() {
                    for (const auto& fn : after)
                    {
                        fn();
                    }
                    vk->freeCommands(q, cb);
                });
            }
            return val != 0 && vk->waitValue(q, val, 5'000'000'000ull);
        };

        auto read_mip = [&](uint32_t mip, uint32_t extent, std::vector<uint32_t>& out) -> bool {
            const VkDeviceSize bytes = VkDeviceSize(extent) * extent * 4;
            out.assign(extent * extent, 0u);
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = bytes;
            bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VkBuffer rb = VK_NULL_HANDLE;
            if (vkCreateBuffer(dev, &bci, nullptr, &rb) != VK_SUCCESS)
            {
                return false;
            }
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(dev, rb, &req);
            VkMemoryAllocRequest areq{};
            areq.requirements = req;
            areq.required_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            const VkMemoryAllocation alloc = vk->allocateMemory(areq);
            void* mapped = nullptr;
            if (alloc.memory == VK_NULL_HANDLE || vkBindBufferMemory(dev, rb, alloc.memory, 0) != VK_SUCCESS ||
                vkMapMemory(dev, alloc.memory, 0, bytes, 0, &mapped) != VK_SUCCESS)
            {
                vkDestroyBuffer(dev, rb, nullptr);
                if (alloc.memory != VK_NULL_HANDLE)
                {
                    vkFreeMemory(dev, alloc.memory, nullptr);
                }
                return false;
            }
            VkQueueState& q = vk->universalQueue();
            uint64_t val = 0;
            {
                std::lock_guard lock(q.submit_mutex);
                VkCommandBuffer cb = vk->beginCommands(q);
                VkBufferImageCopy copy{};
                copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1};
                copy.imageExtent = {extent, extent, 1};
                vkCmdCopyImageToBuffer(cb, img->image, VK_IMAGE_LAYOUT_GENERAL, rb, 1, &copy);
                vkEndCommandBuffer(cb);
                val = vk->submit(q, std::span(&cb, 1), {}, {}, [vk = vk.get(), &q, cb]() { vk->freeCommands(q, cb); });
            }
            const bool ok = val != 0 && vk->waitValue(q, val, 5'000'000'000ull);
            if (ok)
            {
                std::memcpy(out.data(), mapped, bytes);
            }
            vkDestroyBuffer(dev, rb, nullptr);
            vkFreeMemory(dev, alloc.memory, nullptr);
            return ok;
        };

        // Phase 0: unmapped — prepareBatch succeeds without uploading.
        if (!run_batch() || img->upload_bytes != 0)
        {
            return fail("expected unmapped virtual image to skip upload cleanly");
        }

        // Phase 1: mip 1 mapped -> mappingChanged must trigger reload even though img had no watch (R4).
        phase = 1;
        images.mappingChanged(base_va + kMip0Bytes, kMip1Bytes);
        if (!images.needsPrepare(*img, true))
        {
            return fail("expected mappingChanged to mark previously unmapped image dirty (R4)");
        }
        if (!run_batch())
        {
            return fail("prepareBatch failed on partial-mip virtual image");
        }
        std::vector<uint32_t> mip1_got;
        if (!read_mip(1, kDim / 2, mip1_got) || mip1_got[0] != 0xBB000000u ||
            mip1_got[kMip1Bytes / 4 - 1] != (0xBB000000u | (kMip1Bytes / 4 - 1)))
        {
            return fail("partial-mip upload did not copy resident mip 1");
        }

        // Phase 2: mip 0 arrives -> mappingChanged reloads full image.
        phase = 2;
        images.mappingChanged(base_va, kMip0Bytes);
        if (!images.needsPrepare(*img, true))
        {
            return fail("expected mappingChanged to mark partially-mapped image dirty when mip 0 arrives");
        }
        if (!run_batch())
        {
            return fail("prepareBatch failed after full-mip mapping");
        }
        std::vector<uint32_t> mip0_got;
        if (!read_mip(0, kDim, mip0_got) || mip0_got[0] != 0xAA000000u ||
            mip0_got[kMip0Bytes / 4 - 1] != (0xAA000000u | (kMip0Bytes / 4 - 1)))
        {
            return fail("full-mip upload after mappingChanged did not copy mip 0");
        }

        // R6: forgetting a sub-range starting INSIDE the image must still drop it.
        images.forget(base_va + 4096, 4096);
        if (images.find(base_va, kDim, kDim) != nullptr)
        {
            return fail("expected VkImageCache::forget to match images starting below va (R6)");
        }
        vk->forget(base_va, kBufBytes);
        vk->waitIdle();
    }

    std::printf("[PASS] vk_memory_residency (%s, overflow_allocs=%llu, overflow_bytes=%llu)\n",
                vk->deviceName().c_str(), static_cast<unsigned long long>(vk->overflowAllocations()),
                static_cast<unsigned long long>(vk->overflowBytes()));
    return 0;
}
