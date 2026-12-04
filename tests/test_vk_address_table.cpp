// Raw 64-bit global addresses on the Vulkan backend: a translated program with raw VGPR addresses reads and
// writes imported host memory through the guest address table, multi-dword accesses across two table entries
// included. An address outside guest memory must be rejected. Skips (77) without Vulkan.

#include "common/config.hpp"
#include "common/mem_stats.hpp"
#include "platform/host_vm.hpp"
#include "shader/compiler.hpp"
#include "shader/resource_tracker.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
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

    // s[0:1] = source VA, s[2:3] = destination VA (root constants); lane i: dst[i] = src[i] + src[32 + i] + *0x20000
    // (outside every import: reads 0; above the null page, so AME_ADDRESS_MISSES=1 reports it), dst[64 + i] =
    // fmax(dst[64 + i], src[32 + i]) returning the old value into dst[96 + i].
    const std::vector<uint32_t> kCode = {
        0xD5760A01u, 0x00010900u, // v_mad_u64_u32 v[1:2], s10, v0, 4, s[0:1]
        0xD5760A03u, 0x00090900u, // v_mad_u64_u32 v[3:4], s10, v0, 4, s[2:3]
        0xDC308000u, 0x057D0001u, // global_load_dword v5, v[1:2], off
        0xDC308080u, 0x067D0001u, // global_load_dword v6, v[1:2], off offset:128
        0x7E0E02FFu, 0x00020000u, // v_mov_b32 v7, 0x20000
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

    // s[0:1] = a VA 8 bytes below the end of one table entry whose successor in the guest is elsewhere on the
    // device, s[2:3] = destination VA (root constants): dst[0..3] = global_load_dwordx4 and dst[4..7] =
    // s_load_dwordx4 of it, then global_store_dwordx4 of 0x5A000000 + k 4 bytes further on.
    const std::vector<uint32_t> kStraddleCode = {
        0x7E0A0200u,              // v_mov_b32 v5, s0
        0x7E0C0201u,              // v_mov_b32 v6, s1
        0x7E0E0202u,              // v_mov_b32 v7, s2
        0x7E100203u,              // v_mov_b32 v8, s3
        0xF4080100u, 0xFA000000u, // s_load_dwordx4 s[4:7], s[0:1], 0x0
        0xDC388000u, 0x017D0005u, // global_load_dwordx4 v[1:4], v[5:6], off
        0xBF8C0070u,              // s_waitcnt vmcnt(0) lgkmcnt(0)
        0xDC788000u, 0x007D0107u, // global_store_dwordx4 v[7:8], v[1:4], off
        0x7E120204u,              // v_mov_b32 v9, s4
        0x7E140205u,              // v_mov_b32 v10, s5
        0x7E160206u,              // v_mov_b32 v11, s6
        0x7E180207u,              // v_mov_b32 v12, s7
        0xDC788010u, 0x007D0907u, // global_store_dwordx4 v[7:8], v[9:12], off offset:16
        0x7E1A02FFu, 0x5A000000u, // v_mov_b32 v13, 0x5a000000
        0x7E1C02FFu, 0x5A000001u, // v_mov_b32 v14, 0x5a000001
        0x7E1E02FFu, 0x5A000002u, // v_mov_b32 v15, 0x5a000002
        0x7E2002FFu, 0x5A000003u, // v_mov_b32 v16, 0x5a000003
        0xDC788004u, 0x007D0D05u, // global_store_dwordx4 v[5:6], v[13:16], off offset:4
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
    config.preferred_device = ame::config().vk.device;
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
    VkDeviceSize set_size = 0;
    VkDeviceSize binding_offset = 0;
    vk->vkGetDescriptorSetLayoutSizeEXT(dev, set_layout, &set_size);
    vk->vkGetDescriptorSetLayoutBindingOffsetEXT(dev, set_layout, 0, &binding_offset);
    xbox::d3d12::VkDescriptorArena* arena = vk->acquireArena(set_size);
    if (!arena)
    {
        return fail("acquire_arena");
    }
    auto& queue = vk->universalQueue();

    // Translates `code` (one wave32 group, s[0:3] the two VAs as root constants) and runs it once over the current
    // address table; false (reported) when it could not. `tir`: whether it went through TIR.
    auto run = [&](const std::vector<uint32_t>& code, const uint64_t (&vas)[2], bool* tir) -> bool {
        shader::NativeProgram program{};
        program.stage = shader::HwStage::cs;
        program.wave32 = true;
        program.threadgroup_size = {32, 1, 1};
        program.compute_pgm_rsrc2 = (4u << 1) | (1u << 7); // 4 user SGPRs, TGID_X_EN
        shader::RootLayoutEntry constants{};
        constants.root_type = shader::root_entry::constants;
        constants.user_sgprs = 4;
        program.root_layout = {constants};
        program.code = code;
        auto compiled = shader::compileXboxProgram(program, &err, vk->shaderFeatures());
        if (!compiled)
        {
            std::fprintf(stderr, "[FAIL] translation: %s\n", err.c_str());
            return false;
        }
        if (compiled->address_table_binding != 0)
        {
            fail("the program's only binding should be the address table at 0");
            return false;
        }
        if (tir != nullptr)
        {
            *tir = compiled->tir;
            if (!compiled->tir && !compiled->tir_decline.empty())
            {
                std::printf("  (TIR declined: %s)\n", compiled->tir_decline.c_str());
            }
        }
        VkDeviceSize table_bytes = 0;
        const auto table = vk->addressTable(&table_bytes);
        if (!table)
        {
            fail("address_table");
            return false;
        }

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
            fail("vkCreateShadersEXT");
            return false;
        }

        // The table descriptor, as command_execute's writeAddressTable writes it.
        VkDescriptorAddressInfoEXT addr{};
        addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
        addr.address = table->address;
        addr.range = table_bytes;
        VkDescriptorGetInfoEXT gi{};
        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        gi.data.pStorageBuffer = &addr;
        vk->vkGetDescriptorEXT(dev, &gi, vk->descriptorSizes().storage_buffer, arena->mapped + binding_offset);

        {
            std::lock_guard lock(queue.submit_mutex);
            VkCommandBuffer cb = vk->beginCommands(queue);
            VkDescriptorBufferBindingInfoEXT bind{};
            bind.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
            bind.address = arena->address;
            bind.usage =
                VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT | VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
            vk->vkCmdBindDescriptorBuffersEXT(cb, 1, &bind);
            const uint32_t buffer_index = 0;
            const VkDeviceSize set_offset = 0;
            vk->vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &buffer_index,
                                                   &set_offset);
            vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(vas), vas);
            const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
            vk->vkCmdBindShadersEXT(cb, 1, &stage, &shader);
            vkCmdDispatch(cb, 1, 1, 1);
            VkMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier,
                                 0, nullptr, 0, nullptr);
            vkEndCommandBuffer(cb);
            vk->submit(queue, {&cb, 1}, {}, {}, {});
        }
        const bool done = vk->waitSubmitted(queue, 5'000'000'000ull);
        vk->waitIdle();
        vk->vkDestroyShaderEXT(dev, shader, nullptr);
        if (!done)
        {
            fail("the dispatch did not complete");
        }
        return done;
    };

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
    if (!run(kCode, {src_va, dst_va}, nullptr))
    {
        return 1;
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

    // Multi-dword accesses across the end of one table entry into the next, elsewhere on the device (two imports
    // of adjacent guest blocks here; physical pages are entries of their own the same way): each dword reaches
    // its own entry.
    {
        constexpr size_t kWords = kBlock / 4;
        std::unique_ptr<uint32_t[], AlignedFree> pair(static_cast<uint32_t*>(std::aligned_alloc(kBlock, 2 * kBlock)));
        for (size_t i = 0; i < 2 * kWords; ++i)
        {
            pair[i] = 0xA0000000u + static_cast<uint32_t>(i);
        }
        std::memset(dst.get(), 0, kBlock);
        const uint64_t pair_va = reinterpret_cast<uint64_t>(pair.get());
        // The upper block first: imported in order, the two would often follow each other on the device.
        const auto hi = vk->resolve(pair_va + kBlock, kBlock);
        const auto lo = vk->resolve(pair_va, kBlock);
        if (!lo || !hi)
        {
            return fail("resolve() of the straddled blocks");
        }
        if (hi->address == lo->address + kBlock || vk->lookupImportedAddress(pair_va + kBlock - 8, 16))
        {
            return fail("the straddled blocks should be two imports apart on the device");
        }
        bool tir = false;
        if (!run(kStraddleCode, {pair_va + kBlock - 8, dst_va}, &tir))
        {
            return 1;
        }
        if (ame::config().shader.ir_cs && !tir)
        {
            return fail("AME_SHADER_IR_CS: the straddle program should go through TIR");
        }
        for (uint32_t k = 0; k < 4; ++k)
        {
            const uint32_t want = 0xA0000000u + static_cast<uint32_t>(kWords - 2 + k);
            if (dst[k] != want || dst[4 + k] != want)
            {
                std::fprintf(stderr, "[FAIL] straddled dword %u: global 0x%08X, s_load 0x%08X, expected 0x%08X\n", k,
                             dst[k], dst[4 + k], want);
                ++failures;
            }
            const uint32_t stored = pair[kWords - 1 + k];
            if (stored != 0x5A000000u + k)
            {
                std::fprintf(stderr, "[FAIL] straddled store dword %u: 0x%08X, expected 0x%08X\n", k, stored,
                             0x5A000000u + k);
                ++failures;
            }
        }
        // Without the upper entry, the dwords past the boundary read 0 and drop their stores; the others still go.
        vk->forget(pair_va + kBlock, kBlock);
        vk->waitIdle();
        for (size_t i = 0; i < 2 * kWords; ++i)
        {
            pair[i] = 0xA0000000u + static_cast<uint32_t>(i);
        }
        std::memset(dst.get(), 0, kBlock);
        if (!run(kStraddleCode, {pair_va + kBlock - 8, dst_va}, nullptr))
        {
            return 1;
        }
        for (uint32_t k = 0; k < 4; ++k)
        {
            const uint32_t want = k < 2u ? 0xA0000000u + static_cast<uint32_t>(kWords - 2 + k) : 0u;
            if (dst[k] != want || dst[4 + k] != want)
            {
                std::fprintf(stderr, "[FAIL] half-mapped dword %u: global 0x%08X, s_load 0x%08X, expected 0x%08X\n",
                             k, dst[k], dst[4 + k], want);
                ++failures;
            }
            const uint32_t stored = pair[kWords - 1 + k];
            const uint32_t want_stored = k == 0u ? 0x5A000000u : 0xA0000000u + static_cast<uint32_t>(kWords - 1 + k);
            if (stored != want_stored)
            {
                std::fprintf(stderr, "[FAIL] half-mapped store dword %u: 0x%08X, expected 0x%08X\n", k, stored,
                             want_stored);
                ++failures;
            }
        }
        vk->forget(pair_va, kBlock);
        vk->waitIdle();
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
    // Host-pointer imports are only attempted over memory the drivers can pin for writing: inaccessible and read-only
    // pages fail, and amdgpu userptr takes only anonymous memory.
#if !defined(_WIN32)
    {
        auto* pages = static_cast<uint8_t*>(
            ::mmap(nullptr, 3 * kBlock, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        auto* shared =
            static_cast<uint8_t*>(::mmap(nullptr, kBlock, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
        if (pages == MAP_FAILED || shared == MAP_FAILED || ::mprotect(pages + kBlock, 4096, PROT_NONE) != 0 ||
            ::mprotect(pages + 2 * kBlock, kBlock, PROT_READ) != 0)
        {
            return fail("mmap for the importable-range checks failed");
        }
        const uint64_t at = reinterpret_cast<uint64_t>(pages);
        const uint64_t at_shared = reinterpret_cast<uint64_t>(shared);
        const bool ok = platform::vmRangeWritable(at, kBlock, true) &&
                        !platform::vmRangeWritable(at, kBlock + 1, false) &&
                        platform::vmRangeWritable(at + kBlock + 4096, kBlock - 4096, false) &&
                        !platform::vmRangeWritable(at + 2 * kBlock, kBlock, false) &&
                        platform::vmRangeWritable(at_shared, kBlock, false) &&
                        !platform::vmRangeWritable(at_shared, kBlock, true) && !platform::vmRangeWritable(at, 0, false);
        ::munmap(pages, 3 * kBlock);
        ::munmap(shared, kBlock);
        if (!ok)
        {
            return fail("vmRangeWritable() misjudged private, inaccessible, read-only or shared pages");
        }
    }
#endif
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
        // Refused before the driver sees it: NVIDIA logs every pin it fails in the kernel log.
        if (platform::vmRangeWritable(probe_va, kBlock, false) || !platform::vmRangeWritable(base, kBlock, true))
        {
            ::munmap(region, kBlock);
            return fail("vmRangeWritable() misjudged a mapping followed by an unmapped page");
        }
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
    // Regression: cut() opens the next command buffer before it submits the current one, so an import retired while
    // both are open must outlive the second submission, not only the first.
    {
        auto buf = std::unique_ptr<uint8_t[], AlignedFree>(static_cast<uint8_t*>(std::aligned_alloc(kBlock, kBlock)));
        std::memset(buf.get(), 0x5A, kBlock);
        const uint64_t va = reinterpret_cast<uint64_t>(buf.get());
        xbox::d3d12::VkQueueState& q = vk->universalQueue();
        std::unique_lock qlock(q.submit_mutex);
        VkCommandBuffer first = vk->beginCommands(q);
        VkCommandBuffer second = vk->beginCommands(q);
        if (first == VK_NULL_HANDLE || second == VK_NULL_HANDLE || !vk->resolve(va, kBlock).has_value())
        {
            return fail("could not set up the two-open-command-buffer retire test");
        }
        const int64_t retired_before = mem_stats::get(mem_stats::Category::vk_retired).bytes.load();
        vk->forget(va, kBlock);
        auto submit = [&](VkCommandBuffer cb) {
            vkEndCommandBuffer(cb);
            vk->submit(q, std::span(&cb, 1), {}, {}, [&vk, &q, cb] { vk->freeCommands(q, cb); });
        };
        auto reap = [&] {
            for (int i = 0; i < 260; ++i)
            {
                (void)vk->resolve(src_va, 64);
            }
        };
        submit(first);
        qlock.unlock();
        vk->waitSubmitted(q, UINT64_MAX);
        reap();
        if (mem_stats::get(mem_stats::Category::vk_retired).bytes.load() <= retired_before)
        {
            qlock.lock();
            submit(second);
            return fail("an import retired while two command buffers were open was destroyed after the first");
        }
        qlock.lock();
        submit(second);
        qlock.unlock();
        vk->waitSubmitted(q, UINT64_MAX);
        reap();
        if (mem_stats::get(mem_stats::Category::vk_retired).bytes.load() > retired_before)
        {
            return fail("the import retired while two command buffers were open was not reaped after both");
        }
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
    // cover() imports committed memory in the windows a descriptor resolve uses, so it shares the import a resolve
    // made, and covering again allocates nothing.
    {
        constexpr uint64_t kWindow = 8ull << 20;
        auto pool = std::unique_ptr<uint8_t[], AlignedFree>(
            static_cast<uint8_t*>(std::aligned_alloc(kWindow, 3 * kWindow)));
        std::memset(pool.get(), 0x11, 3 * kWindow);
        const uint64_t base = reinterpret_cast<uint64_t>(pool.get());
        vk->setRegionSource([base](uint64_t va, xbox::d3d12::VkGuestRegion& out) {
            if (va < base || va >= base + 3 * kWindow)
            {
                return false;
            }
            out = {base, 3 * kWindow, false};
            return true;
        });
        const auto mid = vk->resolve(base + kWindow + 0x1234, 64);
        const uint64_t allocs0 = xbox::d3d12::VkBackend::importCounters().allocations;
        const auto missed = vk->cover(base, 3 * kWindow);
        const uint64_t allocs1 = xbox::d3d12::VkBackend::importCounters().allocations;
        const auto mid_after = vk->lookupImportedAddress(base + kWindow + 0x1234, 64);
        bool whole = true;
        for (uint64_t w = 0; w < 3; ++w)
        {
            whole &= vk->lookupImportedAddress(base + w * kWindow, kWindow).has_value();
        }
        (void)vk->cover(base, 3 * kWindow);
        const uint64_t allocs2 = xbox::d3d12::VkBackend::importCounters().allocations;
        vk->setRegionSource({});
        vk->forget(base, 3 * kWindow);
        vk->waitIdle();
        if (!mid || !missed.empty() || !whole)
        {
            return fail("cover() left committed memory uncovered");
        }
        if (!mid_after || *mid_after != mid->address || allocs1 - allocs0 != 2)
        {
            return fail("cover() replaced the window import a resolve made instead of sharing it");
        }
        if (allocs2 != allocs1)
        {
            return fail("covering covered memory again imported it again");
        }
    }
    // cover() turns physical pages into address-table entries straight into their backing slab: one per run that is
    // contiguous there, none for unmapped pages, and a remap rewrites only the pages it changed, with no import.
    {
        const uint64_t slab = vk->backingSlabBytes();
        auto backing = std::unique_ptr<uint8_t[], AlignedFree>(static_cast<uint8_t*>(std::aligned_alloc(slab, slab)));
        std::memset(backing.get(), 0x22, slab);
        const uint64_t host = reinterpret_cast<uint64_t>(backing.get());
        constexpr uint64_t guest = 0x7A0000000000ull; // never dereferenced: only the page source names it
        std::vector<int64_t> page_of = {0, 1, 2, 10, -1}; // backing page per guest page, -1 unmapped
        vk->setPageSource([&](uint64_t va, size_t pages, xbox::d3d12::VkHostPage* out) {
            bool all = true;
            for (size_t i = 0; i < pages; ++i)
            {
                const uint64_t index = (va - guest) / kBlock + i;
                const int64_t p = va >= guest && index < page_of.size() ? page_of[index] : -1;
                out[i] = p < 0 ? xbox::d3d12::VkHostPage{0, -1, 0}
                               : xbox::d3d12::VkHostPage{host + uint64_t(p) * kBlock, -1, uint64_t(p) * kBlock};
                all &= p >= 0;
            }
            return all;
        });
        auto covers = [&](uint64_t page, uint64_t pages) {
            (void)vk->addressTable();
            return vk->addressTableCovers(guest + page * kBlock, pages * kBlock);
        };
        const uint64_t allocs0 = xbox::d3d12::VkBackend::importCounters().allocations;
        const size_t imports0 = vk->liveImportCount();
        const auto missed = vk->cover(guest, page_of.size() * kBlock);
        const bool first = missed.empty() && covers(0, 3) && covers(3, 1) && !covers(2, 2) && !covers(4, 1);
        page_of[1] = 20;
        (void)vk->cover(guest + kBlock, kBlock);
        const bool remapped = covers(0, 1) && covers(1, 1) && !covers(0, 2) && !covers(1, 2) && covers(3, 1);
        page_of[3] = -1;
        (void)vk->cover(guest + 3 * kBlock, kBlock);
        const bool unmapped = !covers(3, 1) && covers(2, 1);
        const uint64_t allocs = xbox::d3d12::VkBackend::importCounters().allocations - allocs0;
        const size_t imports = vk->liveImportCount();
        page_of.assign(page_of.size(), -1);
        (void)vk->cover(guest, page_of.size() * kBlock);
        vk->setPageSource({});
        if (!first || !remapped || !unmapped)
        {
            return fail("cover() of physical pages did not follow the runs of their backing slab");
        }
        if (allocs > 1 || imports != imports0)
        {
            return fail("cover() of physical pages made imports beyond the backing slab");
        }
    }
    // A rebuilt address table reuses a replaced one once the GPU is past it, instead of allocating each time.
    {
        auto buf = std::unique_ptr<uint8_t[], AlignedFree>(static_cast<uint8_t*>(std::aligned_alloc(kBlock, kBlock)));
        std::memset(buf.get(), 0x33, kBlock);
        const uint64_t va = reinterpret_cast<uint64_t>(buf.get());
        std::vector<VkBuffer> tables;
        for (int i = 0; i < 40; ++i)
        {
            if (i % 2 == 0)
            {
                (void)vk->resolve(va, kBlock);
            }
            else
            {
                vk->forget(va, kBlock);
            }
            vk->waitIdle();
            const auto table = vk->addressTable();
            if (table && std::find(tables.begin(), tables.end(), table->buffer) == tables.end())
            {
                tables.push_back(table->buffer);
            }
        }
        if (tables.size() > 4)
        {
            std::fprintf(stderr, "[FAIL] 40 table rebuilds made %zu table buffers\n", tables.size());
            return 1;
        }
    }
    vk->waitIdle();
    vkDestroyPipelineLayout(dev, layout, nullptr);
    vkDestroyDescriptorSetLayout(dev, set_layout, nullptr);
    if (failures)
    {
        return 1;
    }
    std::printf("[PASS] raw global addresses through the guest address table on %s\n", vk->deviceName().c_str());
    return 0;
}
