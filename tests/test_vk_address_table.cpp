// Raw 64-bit global addresses on the Vulkan backend: a translated program with raw VGPR addresses reads and
// writes imported host memory through the guest address table. An address outside guest memory must be
// rejected. Skips (77) without Vulkan.

#include "common/mem_stats.hpp"
#include "shader/compiler.hpp"
#include "shader/resource_tracker.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#endif

namespace
{
    using namespace ame;

    constexpr int kSkip = 77;
    constexpr size_t kBlock = 64 * 1024;

    struct AlignedFree
    {
        void operator()(void* p) const noexcept { std::free(p); }
    };

    // s[0:1] = source VA, s[2:3] = destination VA (root constants); lane i: dst[i] = src[i] + src[32 + i] + *0x1000
    // (outside every import: reads 0), dst[64 + i] = fmax(dst[64 + i], src[32 + i]) returning the old value into
    // dst[96 + i].
    const std::vector<uint32_t> kCode = {
        0xD5760A01u, 0x00010900u, // v_mad_u64_u32 v[1:2], s10, v0, 4, s[0:1]
        0xD5760A03u, 0x00090900u, // v_mad_u64_u32 v[3:4], s10, v0, 4, s[2:3]
        0xDC308000u, 0x057D0001u, // global_load_dword v5, v[1:2], off
        0xDC308080u, 0x067D0001u, // global_load_dword v6, v[1:2], off offset:128
        0x7E0E02FFu, 0x00001000u, // v_mov_b32 v7, 0x1000
        0x7E100280u,              // v_mov_b32 v8, 0
        0xDC308000u, 0x097D0007u, // global_load_dword v9, v[7:8], off
        0xBF8C3F70u,              // s_waitcnt vmcnt(0)
        0xD76D000Au, 0x04260D05u, // v_add3_u32 v10, v5, v6, v9
        0xDC708000u, 0x007D0A03u, // global_store_dword v[3:4], v10, off
        0xDD018100u, 0x0B7D0603u, // global_atomic_fmax v11, v[3:4], v6, off offset:256 glc
        0xBF8C3F70u,              // s_waitcnt vmcnt(0)
        0xDC708180u, 0x007D0B03u, // global_store_dword v[3:4], v11, off offset:384
        0xBF810000u,              // s_endpgm
    };

    int fail(const char* what)
    {
        std::fprintf(stderr, "[FAIL] %s\n", what);
        return 1;
    }
} // namespace

int main()
{
    std::string err;
    xbox::d3d12::VkConfig config{};
    if (const char* device = std::getenv("AME_VK_DEVICE"))
    {
        config.preferred_device = device;
    }
    auto vk = xbox::d3d12::VkBackend::create(config, &err);
    if (!vk)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", err.c_str());
        return kSkip;
    }
    if (!vk->supportsSubgroupSize(32))
    {
        std::printf("[SKIP] %s cannot run wave32 programs\n", vk->deviceName().c_str());
        return kSkip;
    }

    shader::NativeProgram program{};
    program.stage = shader::HwStage::cs;
    program.wave32 = true;
    program.threadgroup_size = {32, 1, 1};
    program.compute_pgm_rsrc2 = (4u << 1) | (1u << 7); // 4 user SGPRs, TGID_X_EN
    shader::RootLayoutEntry constants{};
    constants.root_type = shader::root_entry::constants;
    constants.user_sgprs = 4;
    program.root_layout = {constants};
    program.code = kCode;
    auto compiled = shader::compileXboxProgram(program, &err, vk->shaderFeatures());
    if (!compiled)
    {
        std::fprintf(stderr, "[FAIL] translation: %s\n", err.c_str());
        return 1;
    }
    if (compiled->address_table_binding != 0)
    {
        return fail("the program's only binding should be the address table at 0");
    }

    // Guest memory: the source and destination blocks, imported on first use as the runtime does.
    std::unique_ptr<uint32_t[], AlignedFree> src(static_cast<uint32_t*>(std::aligned_alloc(kBlock, kBlock)));
    std::unique_ptr<uint32_t[], AlignedFree> dst(static_cast<uint32_t*>(std::aligned_alloc(kBlock, kBlock)));
    std::memset(src.get(), 0, kBlock);
    std::memset(dst.get(), 0, kBlock);
    for (uint32_t i = 0; i < 32; ++i)
    {
        src[i] = 0x01000000u * i + 7u;
        src[32 + i] = std::bit_cast<uint32_t>(0.5f * static_cast<float>(i) - 4.0f);
    }
    const uint64_t src_va = reinterpret_cast<uint64_t>(src.get());
    const uint64_t dst_va = reinterpret_cast<uint64_t>(dst.get());
    if (!vk->resolve(src_va, kBlock) || !vk->resolve(dst_va, kBlock))
    {
        std::printf("[SKIP] %s cannot import host memory\n", vk->deviceName().c_str());
        return kSkip;
    }
    VkDeviceSize table_bytes = 0;
    const auto table = vk->addressTable(&table_bytes);
    if (!table)
    {
        return fail("address_table");
    }

    VkDevice dev = vk->device();
    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo sl{};
    sl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    sl.bindingCount = 1;
    sl.pBindings = &binding;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(dev, &sl, nullptr, &set_layout);
    const VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
    VkPipelineLayoutCreateInfo pl{};
    pl.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &set_layout;
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &pc;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    vkCreatePipelineLayout(dev, &pl, nullptr, &layout);

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup{};
    subgroup.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    subgroup.requiredSubgroupSize = 32;
    VkShaderCreateInfoEXT si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
    si.pNext = &subgroup;
    si.flags = VK_SHADER_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
    si.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    si.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
    si.codeSize = compiled->words.size() * sizeof(uint32_t);
    si.pCode = compiled->words.data();
    si.pName = "main";
    si.setLayoutCount = 1;
    si.pSetLayouts = &set_layout;
    si.pushConstantRangeCount = 1;
    si.pPushConstantRanges = &pc;
    VkShaderEXT shader = VK_NULL_HANDLE;
    if (vk->createShader(si, compiled->dispatch_blocks, &shader) != VK_SUCCESS)
    {
        return fail("vkCreateShadersEXT");
    }

    // The table descriptor, as command_execute's writeAddressTable writes it.
    VkDeviceSize set_size = 0;
    VkDeviceSize binding_offset = 0;
    vk->vkGetDescriptorSetLayoutSizeEXT(dev, set_layout, &set_size);
    vk->vkGetDescriptorSetLayoutBindingOffsetEXT(dev, set_layout, 0, &binding_offset);
    xbox::d3d12::VkDescriptorArena* arena = vk->acquireArena(set_size);
    if (!arena)
    {
        return fail("acquire_arena");
    }
    VkDescriptorAddressInfoEXT addr{};
    addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
    addr.address = table->address;
    addr.range = table_bytes;
    VkDescriptorGetInfoEXT gi{};
    gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
    gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    gi.data.pStorageBuffer = &addr;
    vk->vkGetDescriptorEXT(dev, &gi, vk->descriptorSizes().storage_buffer, arena->mapped + binding_offset);

    auto& queue = vk->universalQueue();
    {
        std::lock_guard lock(queue.submit_mutex);
        VkCommandBuffer cb = vk->beginCommands(queue);
        VkDescriptorBufferBindingInfoEXT bind{};
        bind.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
        bind.address = arena->address;
        bind.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT | VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
        vk->vkCmdBindDescriptorBuffersEXT(cb, 1, &bind);
        const uint32_t buffer_index = 0;
        const VkDeviceSize set_offset = 0;
        vk->vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &buffer_index,
                                               &set_offset);
        const uint64_t vas[2] = {src_va, dst_va};
        vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(vas), vas);
        const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
        vk->vkCmdBindShadersEXT(cb, 1, &stage, &shader);
        vkCmdDispatch(cb, 1, 1, 1);
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0,
                             nullptr, 0, nullptr);
        vkEndCommandBuffer(cb);
        vk->submit(queue, {&cb, 1}, {}, {}, {});
    }
    if (!vk->waitSubmitted(queue, 5'000'000'000ull))
    {
        return fail("the dispatch did not complete");
    }

    int failures = 0;
    for (uint32_t i = 0; i < 32; ++i)
    {
        const float b = std::bit_cast<float>(src[32 + i]);
        const uint32_t want[3] = {src[i] + src[32 + i], b > 0.0f ? src[32 + i] : 0u, 0u};
        const uint32_t got[3] = {dst[i], dst[64 + i], dst[96 + i]};
        for (uint32_t k = 0; k < 3; ++k)
        {
            if (got[k] != want[k] && failures++ < 8)
            {
                std::fprintf(stderr, "[FAIL] lane %u value %u: 0x%08X, expected 0x%08X\n", i, k, got[k], want[k]);
            }
        }
    }
    vk->releaseArena(arena);
    // Regression: opening a second command buffer before submitting the first (cut()) must keep queueMarks() covering
    // the still-open command buffer instead of dropping `recording` to 0.
    {
        std::lock_guard lock(queue.submit_mutex);
        VkCommandBuffer cb1 = vk->beginCommands(queue);
        VkCommandBuffer cb2 = vk->beginCommands(queue);
        vkEndCommandBuffer(cb1);
        const uint64_t v1 = vk->submit(queue, {&cb1, 1}, {}, {}, [&vk, &queue, cb1] { vk->freeCommands(queue, cb1); });
        const auto marks = vk->queueMarks();
        if (queue.index >= marks.size() || marks[queue.index] != v1 + 1)
        {
            vkEndCommandBuffer(cb2);
            vk->submit(queue, {&cb2, 1}, {}, {}, [&vk, &queue, cb2] { vk->freeCommands(queue, cb2); });
            return fail("queueMarks() did not cover an already-opened command buffer after submit()");
        }
        vkEndCommandBuffer(cb2);
        vk->submit(queue, {&cb2, 1}, {}, {}, [&vk, &queue, cb2] { vk->freeCommands(queue, cb2); });
    }
    // Regression: a failed import of a range crossing into an unmapped page must not poison smaller valid subranges
    // inside the mapped prefix (writeRootDescriptor probes 64 KiB, then tail-of-page, then 4 bytes), and brand-new
    // imports must not bump importRetireGeneration() while forget() must.
#if !defined(_WIN32)
    {
        void* region = ::mmap(nullptr, kBlock * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (region == MAP_FAILED)
        {
            return fail("mmap for failed-range regression test failed");
        }
        auto* bytes = static_cast<uint8_t*>(region);
        bytes[0] = 0x5Au;
        if (::munmap(bytes + kBlock, kBlock) != 0)
        {
            ::munmap(region, kBlock * 2);
            return fail("munmap trailing page failed");
        }
        const uint64_t base = reinterpret_cast<uint64_t>(region);
        const uint64_t probe_va = base + 0x5CE0u;
        const uint64_t retire_before = vk->importRetireGeneration();
        if (vk->resolve(probe_va, kBlock).has_value())
        {
            ::munmap(region, kBlock);
            return fail("resolve() unexpectedly succeeded across an unmapped trailing page");
        }
        const auto tail = vk->resolve(probe_va, kBlock - 0x5CE0u);
        if (!tail.has_value())
        {
            ::munmap(region, kBlock);
            return fail("failed large probe poisoned a smaller mapped subrange");
        }
        if (vk->importRetireGeneration() != retire_before)
        {
            ::munmap(region, kBlock);
            return fail("brand-new import bumped importRetireGeneration()");
        }
        const auto looked = vk->lookupImportedAddress(probe_va, 4);
        if (!looked.has_value() || *looked != tail->address)
        {
            ::munmap(region, kBlock);
            return fail("lookupImportedAddress() did not match resolved device address");
        }
        vk->forget(base, kBlock);
        if (vk->importRetireGeneration() == retire_before)
        {
            ::munmap(region, kBlock);
            return fail("forget() did not bump importRetireGeneration()");
        }
        if (vk->lookupImportedAddress(probe_va, 4).has_value())
        {
            ::munmap(region, kBlock);
            return fail("lookupImportedAddress() returned an address after forget()");
        }
        vk->waitIdle();
        ::munmap(region, kBlock);
    }
    // Regression: reapRetiredLocked() must honor virtual_queues_ marks from queueMarks() so an import retired during
    // a multi-piece (cut()) submission or parked virtual queue is not destroyed while that virtual queue still holds
    // its GPU device address.
    {
        auto vq_mark = vk->registerVirtualQueue();
        const uint64_t seq = vq_mark->issue();
        auto buf = std::unique_ptr<uint8_t[], AlignedFree>(static_cast<uint8_t*>(std::aligned_alloc(kBlock, kBlock)));
        std::memset(buf.get(), 0x3C, kBlock);
        const uint64_t va = reinterpret_cast<uint64_t>(buf.get());
        auto r = vk->resolve(va, kBlock);
        if (!r.has_value())
        {
            vq_mark->complete(seq);
            return fail("resolve() failed for virtual-queue retire regression test");
        }
        const VkDeviceAddress addr_before = r->address;
        const int64_t retired_before = mem_stats::get(mem_stats::Category::vk_retired).bytes.load();
        vk->forget(va, kBlock);
        // Trigger reapRetiredLocked() while the virtual queue mark is still open: physical queues are idle, so only
        // the virtual queue mark keeps the retired import alive.
        for (int i = 0; i < 260; ++i)
        {
            (void)vk->resolve(src_va, 64);
        }
        if (mem_stats::get(mem_stats::Category::vk_retired).bytes.load() <= retired_before)
        {
            vq_mark->complete(seq);
            return fail("reapRetiredLocked() destroyed a retired import while a virtual queue mark was still open");
        }
        // Complete the virtual queue mark and verify a subsequent reap destroys the retired import cleanly.
        vq_mark->complete(seq);
        for (int i = 0; i < 260; ++i)
        {
            (void)vk->resolve(src_va, 64);
        }
        if (mem_stats::get(mem_stats::Category::vk_retired).bytes.load() > retired_before)
        {
            return fail("reapRetiredLocked() failed to reap a retired import after virtual queue mark completed");
        }
        (void)addr_before;
    }
    // Regression: enclosing/overlapping imports must subsume inner imports, coalesce partial overlaps, and keep
    // liveImportCount()/liveImportBytes() bounded without duplicate BOs over the same guest memory.
    {
        constexpr size_t kSpan = 8 * kBlock;
        auto pool = std::unique_ptr<uint8_t[], AlignedFree>(static_cast<uint8_t*>(std::aligned_alloc(kBlock, kSpan)));
        std::memset(pool.get(), 0x7E, kSpan);
        const uint64_t base = reinterpret_cast<uint64_t>(pool.get());
        const size_t count0 = vk->liveImportCount();
        const uint64_t bytes0 = vk->liveImportBytes();

        // Import inner block first, then enclosing [0, 4*kBlock): inner block must be subsumed and retired.
        if (!vk->resolve(base + 2 * kBlock, kBlock).has_value())
        {
            return fail("resolve() failed for inner import regression test");
        }
        if (vk->liveImportCount() != count0 + 1)
        {
            return fail("expected 1 live import after inner resolve");
        }
        const auto enc = vk->resolve(base, 4 * kBlock);
        if (!enc.has_value())
        {
            return fail("resolve() failed for enclosing import regression test");
        }
        if (vk->liveImportCount() != count0 + 1 || vk->liveImportBytes() != bytes0 + 4 * kBlock)
        {
            return fail("enclosing import failed to subsume and retire inner import");
        }
        const auto tail_probe = vk->lookupImportedAddress(base + 3 * kBlock, kBlock);
        if (!tail_probe.has_value() || *tail_probe != enc->address + 3 * kBlock ||
            vk->importedTailAt(base + 3 * kBlock) != kBlock)
        {
            return fail("lookupImportedAddress()/importedTailAt() missed enclosing import");
        }

        // Partial overlap [3*kBlock, 7*kBlock) must coalesce with [0, 4*kBlock) into a single [0, 7*kBlock) import.
        const auto coal = vk->resolve(base + 3 * kBlock, 4 * kBlock);
        if (!coal.has_value())
        {
            return fail("resolve() failed for partially overlapping import coalescing test");
        }
        if (vk->liveImportCount() != count0 + 1 || vk->liveImportBytes() != bytes0 + 7 * kBlock)
        {
            return fail("partially overlapping import did not coalesce into a single union import");
        }
        if (!vk->lookupImportedAddress(base + 5 * kBlock, kBlock).has_value() ||
            vk->importedTailAt(base + kBlock) != 6 * kBlock)
        {
            return fail("coalesced import lookup/tail mismatch");
        }
        vk->forget(base, kSpan);
        if (vk->liveImportCount() != count0 || vk->liveImportBytes() != bytes0)
        {
            return fail("forget() did not clear coalesced import");
        }
        vk->waitIdle();
    }
#endif
    vk->waitIdle();
    vk->vkDestroyShaderEXT(dev, shader, nullptr);
    vkDestroyPipelineLayout(dev, layout, nullptr);
    vkDestroyDescriptorSetLayout(dev, set_layout, nullptr);
    if (failures)
    {
        return 1;
    }
    std::printf("[PASS] raw global addresses through the guest address table on %s\n", vk->deviceName().c_str());
    return 0;
}
