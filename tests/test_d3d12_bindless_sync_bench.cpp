// Bindless resource heap sync cost with many slots: one shader-visible heap holding 24576 distinct buffer V#s and
// 8192 entries of 256 textures (32 entries each, interned). Times, per sync:
// - the first sync (every slot made),
// - syncs with nothing changed, each a new translation (its first sync of the heap scans it again),
// - syncs with nothing changed within one translation (the hot path: one per draw or dispatch that reads the heap),
// - syncs with 64 entries the guest wrote again,
// - syncs after 16 textures were retired (guest memory freed) and their slots made again.
// Prints the numbers; fails only when a sync returns no pool. Skips (77) without a usable Vulkan device.

#include "check.hpp"
#include "nt/memory_space.hpp"
#include "xbox/d3d12/bindless_heap.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"
#include "xbox/hle_modules.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace
{
    namespace d3d = ame::xbox::d3d12;
    namespace slots = ame::xbox::d3d12::slots;

    constexpr int kSkip = 77;
    constexpr uint32_t kCommandListCompute = 2;
    constexpr uint32_t kBufferEntries = 24576;
    constexpr uint32_t kTextures = 256;
    constexpr uint32_t kEntriesPerTexture = 32;
    constexpr uint32_t kHeapSlots = kBufferEntries + kTextures * kEntriesPerTexture;
    constexpr uint32_t kViewBytes = 256;
    constexpr uint32_t kIdleSyncs = 5000;
    constexpr uint32_t kDirtySyncs = 500;
    constexpr uint32_t kDirtyEntries = 64;
    constexpr uint32_t kRetireSyncs = 20;
    constexpr uint32_t kRetiredTextures = 16;

    template <class I>
    ame::xbox::Guid iidOf()
    {
        ame::xbox::Guid g{};
        std::memcpy(&g, I::kIid, 16);
        return g;
    }

    template <class Fn>
    Fn vtableFn(void* obj, uint32_t slot)
    {
        auto** vtbl = *reinterpret_cast<void***>(obj);
        return reinterpret_cast<Fn>(vtbl[slot]);
    }

    using Hr = ame::xbox::Hresult;
    using Guid = ame::xbox::Guid;
    using FnCreateHeap = Hr(AME_WINABI*)(void*, const d3d::DescriptorHeapDesc*, const Guid*, void**);
    using FnIncrement = uint32_t(AME_WINABI*)(void*, uint32_t);
    using FnCreateCommitted = Hr(AME_WINABI*)(void*, const d3d::HeapProperties*, uint32_t, const d3d::ResourceDesc*,
                                              uint32_t, const void*, const Guid*, void**);
    using FnCreateSrv = void(AME_WINABI*)(void*, void*, const d3d::ShaderResourceViewDesc*, d3d::CpuDescriptorHandle);
    using FnCopySimple =
        void(AME_WINABI*)(void*, uint32_t, d3d::CpuDescriptorHandle, d3d::CpuDescriptorHandle, uint32_t);
    using FnHeapCpu = d3d::CpuDescriptorHandle(AME_WINABI*)(void*);
    using FnGpuVa = uint64_t(AME_WINABI*)(void*);

    using Clock = std::chrono::steady_clock;
    double usSince(Clock::time_point t)
    {
        return std::chrono::duration<double, std::micro>(Clock::now() - t).count();
    }

    bool run(d3d::Device* dev)
    {
        const auto iid_h = iidOf<slots::ID3D12DescriptorHeap>();
        const auto iid_r = iidOf<slots::ID3D12Resource>();
        void* heap = nullptr;
        const d3d::DescriptorHeapDesc hd{d3d::kDescriptorHeapTypeCbvSrvUav, kHeapSlots, 1u /* SHADER_VISIBLE */, 0u};
        REQUIRE(vtableFn<FnCreateHeap>(dev, slots::ID3D12Device::CreateDescriptorHeap)(dev, &hd, &iid_h, &heap) ==
                ame::xbox::kHrOk);
        const uint32_t inc = vtableFn<FnIncrement>(dev, slots::ID3D12Device::GetDescriptorHandleIncrementSize)(
            dev, d3d::kDescriptorHeapTypeCbvSrvUav);
        const d3d::CpuDescriptorHandle cpu =
            vtableFn<FnHeapCpu>(heap, slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart)(heap);
        const uint64_t heap_va = cpu.ptr;

        // Buffer V#s: distinct views of one buffer, twice as many as the entries (the dirty syncs switch sets).
        void* buf = nullptr;
        {
            d3d::HeapProperties hp{1u, 0, 0, 1, 1};
            d3d::ResourceDesc rd{};
            rd.dimension = d3d::kResourceDimensionBuffer;
            rd.width = uint64_t{kBufferEntries} * 2u * kViewBytes;
            rd.height = 1;
            rd.depth_or_array_size = 1;
            rd.mip_levels = 1;
            rd.sample = {1, 0};
            rd.layout = 1;
            REQUIRE(vtableFn<FnCreateCommitted>(dev, slots::ID3D12Device::CreateCommittedResource)(
                        dev, &hp, 0, &rd, 0, nullptr, &iid_r, &buf) == ame::xbox::kHrOk);
        }
        const uint64_t buf_va = vtableFn<FnGpuVa>(buf, slots::ID3D12Resource::GetGPUVirtualAddress)(buf);
        std::vector<uint32_t> staged(inc / 4u, 0u);
        auto put_buffer = [&](uint32_t entry, uint32_t view) {
            std::fill(staged.begin(), staged.end(), 0u);
            d3d::encodeBufferDescriptor(staged.data(), buf_va + uint64_t{view} * kViewBytes, kViewBytes, 0u, 0u, true);
            vtableFn<FnCopySimple>(dev, slots::ID3D12Device::CopyDescriptorsSimple)(
                dev, 1, d3d::CpuDescriptorHandle{cpu.ptr + uint64_t{entry} * inc},
                d3d::CpuDescriptorHandle{reinterpret_cast<uint64_t>(staged.data())}, 0u);
        };
        for (uint32_t e = 0; e < kBufferEntries; ++e)
        {
            put_buffer(e, e);
        }

        std::vector<d3d::ResourceObj*> textures;
        for (uint32_t i = 0; i < kTextures; ++i)
        {
            d3d::HeapProperties hp{1u, 0, 0, 1, 1};
            d3d::ResourceDesc rd{};
            rd.dimension = d3d::kResourceDimensionTexture2D;
            rd.width = 64;
            rd.height = 64;
            rd.depth_or_array_size = 1;
            rd.mip_levels = 1;
            rd.format = 28u; // R8G8B8A8_UNORM
            rd.sample = {1, 0};
            void* res = nullptr;
            REQUIRE(vtableFn<FnCreateCommitted>(dev, slots::ID3D12Device::CreateCommittedResource)(
                        dev, &hp, 0, &rd, 0, nullptr, &iid_r, &res) == ame::xbox::kHrOk);
            textures.push_back(static_cast<d3d::ResourceObj*>(res));
            for (uint32_t k = 0; k < kEntriesPerTexture; ++k)
            {
                const uint32_t entry = kBufferEntries + i * kEntriesPerTexture + k;
                vtableFn<FnCreateSrv>(dev, slots::ID3D12Device::CreateShaderResourceView)(
                    dev, res, nullptr, d3d::CpuDescriptorHandle{cpu.ptr + uint64_t{entry} * inc});
            }
        }

        // One sync, as a translation makes it before recording work that reads the heap: with `token`, another of
        // that translation's, else the first of a new one. The images it hands out are prepared afterwards, as the
        // translation would before the work (untimed). Returns the sync's time.
        bool ok = true;
        d3d::VkBackend& vk = *dev->vk;
        d3d::VkQueueState& queue = vk.acquireQueue(kCommandListCompute);
        auto sync = [&](uint64_t token = 0) {
            std::vector<std::pair<d3d::VkGuestImage*, bool>> pending;
            std::vector<d3d::VkGuestImage*> uav;
            std::vector<std::function<void()>> completions;
            d3d::BindlessHeapSystem::SyncResult sr{};
            double us = 0.0;
            {
                std::lock_guard il(dev->images->mutex());
                const auto t0 = Clock::now();
                sr = dev->bindless->syncResourceHeap(heap_va, token != 0 ? token : dev->bindless->nextSyncToken(),
                                                     false, pending, uav, completions);
                us = usSince(t0);
            }
            uint64_t submitted = 0;
            {
                std::lock_guard ql(queue.submit_mutex);
                VkCommandBuffer cb = vk.beginCommands(queue);
                if (cb != VK_NULL_HANDLE)
                {
                    if (!pending.empty())
                    {
                        std::lock_guard il(dev->images->mutex());
                        dev->images->prepareBatch(cb, pending, &completions);
                    }
                    vkEndCommandBuffer(cb);
                    submitted = vk.submit(queue, std::span(&cb, 1), {}, {},
                                          [&vk, &queue, cb, after = std::move(completions)]() {
                                              for (const auto& fn : after)
                                              {
                                                  fn();
                                              }
                                              vk.freeCommands(queue, cb);
                                          });
                }
            }
            ok = ok && submitted != 0 && vk.waitValue(queue, submitted, 5'000'000'000ull);
            {
                std::lock_guard ql(queue.submit_mutex);
                vk.collect(queue);
            }
            ok = ok && sr.pool_address != 0;
            return us;
        };

        const double first_us = sync();

        double idle_total = 0.0;
        for (uint32_t i = 0; i < kIdleSyncs; ++i)
        {
            idle_total += sync();
        }
        const double idle_us = idle_total / kIdleSyncs;

        const uint64_t translation = dev->bindless->nextSyncToken();
        sync(translation);
        double same_total = 0.0;
        for (uint32_t i = 0; i < kIdleSyncs; ++i)
        {
            same_total += sync(translation);
        }
        const double same_us = same_total / kIdleSyncs;

        double dirty_total = 0.0;
        for (uint32_t i = 0; i < kDirtySyncs; ++i)
        {
            for (uint32_t k = 0; k < kDirtyEntries; ++k)
            {
                const uint32_t entry = (i * kDirtyEntries + k) % kBufferEntries;
                put_buffer(entry, (i & 1u) ? entry : entry + kBufferEntries);
            }
            dirty_total += sync();
        }
        const double dirty_us = dirty_total / kDirtySyncs;

        double retire_total = 0.0;
        for (uint32_t i = 0; i < kRetireSyncs; ++i)
        {
            {
                std::lock_guard il(dev->images->mutex());
                for (uint32_t k = 0; k < kRetiredTextures; ++k)
                {
                    const d3d::ResourceObj* tex = textures[(i * kRetiredTextures + k) % kTextures];
                    dev->images->forget(tex->va, tex->size);
                }
            }
            retire_total += sync();
        }
        const double retire_us = retire_total / kRetireSyncs;

        std::printf("  %u heap entries (%u buffer V#s, %u textures x %u entries)\n", kHeapSlots, kBufferEntries,
                    kTextures, kEntriesPerTexture);
        std::printf("  first sync                              %10.1f us\n", first_us);
        std::printf("  sync, nothing changed, new translation  %10.2f us (mean of %u)\n", idle_us, kIdleSyncs);
        std::printf("  sync, nothing changed, same translation %10.2f us (mean of %u)\n", same_us, kIdleSyncs);
        std::printf("  sync, %u entries written again          %10.2f us (mean of %u)\n", kDirtyEntries, dirty_us,
                    kDirtySyncs);
        std::printf("  sync, %u textures retired               %10.1f us (mean of %u)\n", kRetiredTextures, retire_us,
                    kRetireSyncs);
        CHECK(ok);
        return true;
    }
} // namespace

int main()
{
    ame::nt::MemorySpace mem;
    ame::xbox::HleEnvironment env{};
    env.memory = &mem;
    ame::xbox::hleConfigure(std::move(env));

    d3d::XboxCreateDeviceParameters dev_params{};
    dev_params.version = 1u;
    const auto iid_dev = iidOf<slots::ID3D12Device11>();
    void* raw_dev = nullptr;
    if (d3d::d3d12XboxCreateDevice(nullptr, &dev_params, &iid_dev, &raw_dev) != ame::xbox::kHrOk || !raw_dev ||
        !static_cast<d3d::Device*>(raw_dev)->vk || !static_cast<d3d::Device*>(raw_dev)->bindless)
    {
        std::printf("[SKIP] no usable Vulkan device\n");
        ame::xbox::hleShutdown();
        return kSkip;
    }
    std::printf("%s\n", static_cast<d3d::Device*>(raw_dev)->vk->deviceName().c_str());
    run(static_cast<d3d::Device*>(raw_dev));

    ame::xbox::hleShutdown();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] test_d3d12_bindless_sync_bench: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] d3d12_bindless_sync_bench\n");
    return 0;
}
