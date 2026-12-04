// AME_DESCRIPTOR_AUDIT on a streamed texture: a block-compressed, mipmapped texture behind a shader-visible heap entry
// is replaced (guest memory freed: VkImageCache::forget) round after round while work that read the heap is in
// flight, the way the title streams textures. Each round a copy of the slot's sampled descriptor is also kept in a
// descriptor arena, as a holder outside the pool that outlives the view would. Once the work is done and the retired
// images are destroyed:
// - no descriptor of the bindless pool, as the GPU reads it, names a destroyed view (auditResourcePool);
// - no writer wrote a destroyed view's descriptor while the textures were replaced;
// - no view outlived its image;
// - the audit finds, by identity, every arena entry written (vkGetDescriptorEXT) with a view destroyed since
//   (VkBackend::auditArenas), and a write of a copy of the pool's bytes is reported;
// - bytes equal to a destroyed view's descriptor that were not written as an image descriptor are not: on NVIDIA an
//   image descriptor is a small integer that a storage buffer descriptor's range or a typed buffer record count
//   equals often (trace12/13: thousands of such hits, all at the range dword of 16-byte descriptors).
// A replaced image whose descriptor bytes some live view has again (RADV can place the new image at the old
// address) is not stale by bytes; at least one round must leave a stale copy. Skips (77) without a usable Vulkan
// device.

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
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace
{
    namespace d3d = ame::xbox::d3d12;
    namespace slots = ame::xbox::d3d12::slots;

    constexpr int kSkip = 77;
    constexpr uint32_t kHeapSlots = 16;
    constexpr uint32_t kEntry = 3;
    constexpr uint32_t kRounds = 8;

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
    using FnHeapCpu = d3d::CpuDescriptorHandle(AME_WINABI*)(void*);

    // A submission on the universal queue that waits for a timeline the test signals: work in flight.
    struct InFlight
    {
        d3d::VkBackend& vk;
        VkSemaphore gate{VK_NULL_HANDLE};
        uint64_t value{0};

        explicit InFlight(d3d::VkBackend& backend) : vk(backend)
        {
            gate = vk.createTimeline(0);
            d3d::VkQueueState& q = vk.universalQueue();
            std::lock_guard lock(q.submit_mutex);
            VkCommandBuffer cmd = vk.beginCommands(q);
            vkEndCommandBuffer(cmd);
            const std::pair<VkSemaphore, uint64_t> wait{gate, 1u};
            d3d::VkBackend& b = vk;
            value = vk.submit(q, {&cmd, 1}, {&wait, 1}, {}, [&b, &q, cmd] { b.freeCommands(q, cmd); });
        }
        InFlight(const InFlight&) = delete;
        InFlight& operator=(const InFlight&) = delete;
        ~InFlight()
        {
            VkSemaphoreSignalInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
            si.semaphore = gate;
            si.value = 1u;
            vkSignalSemaphore(vk.device(), &si);
            vk.waitValue(vk.universalQueue(), value, 5'000'000'000ull);
            vkDestroySemaphore(vk.device(), gate, nullptr);
        }
    };

    bool run(d3d::Device* dev)
    {
        d3d::DescriptorAudit* audit = dev->vk->descriptorAudit();
        REQUIRE(audit != nullptr);
        const size_t size = audit->sampledSize();
        REQUIRE(size != 0);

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

        d3d::HeapProperties hp{1u, 0, 0, 1, 1};
        d3d::ResourceDesc rd{};
        rd.dimension = d3d::kResourceDimensionTexture2D;
        rd.width = 256;
        rd.height = 256;
        rd.depth_or_array_size = 1;
        rd.mip_levels = 9; // down to the 1x1 mip tail
        rd.format = 71u;   // BC1_UNORM
        rd.sample = {1, 0};
        void* res = nullptr;
        REQUIRE(vtableFn<FnCreateCommitted>(dev, slots::ID3D12Device::CreateCommittedResource)(
                    dev, &hp, 0, &rd, 0, nullptr, &iid_r, &res) == ame::xbox::kHrOk);
        auto* tex = static_cast<d3d::ResourceObj*>(res);
        REQUIRE(tex && tex->va != 0);
        vtableFn<FnCreateSrv>(dev, slots::ID3D12Device::CreateShaderResourceView)(
            dev, tex, nullptr, d3d::CpuDescriptorHandle{cpu.ptr + uint64_t{kEntry} * inc});

        auto sync = [&]() {
            std::vector<std::pair<d3d::VkGuestImage*, bool>> pending;
            std::vector<d3d::VkGuestImage*> uav;
            std::vector<std::function<void()>> completions;
            d3d::BindlessHeapSystem::SyncResult sr{};
            {
                std::lock_guard il(dev->images->mutex());
                sr = dev->bindless->syncResourceHeap(heap_va, dev->bindless->nextSyncToken(), false, pending, uav,
                                                     completions);
            }
            for (auto& c : completions)
            {
                c();
            }
            return sr.pool_address;
        };

        // Where the copies are kept: a descriptor arena in use, as a translation's would be.
        // The first half holds descriptors of the slot's image as a translation writes them, the second the pool's
        // bytes as plain data.
        d3d::VkDescriptorArena* arena = dev->vk->acquireArena(size * kRounds * 2u);
        REQUIRE(arena && arena->mapped);
        arena->used = size * kRounds * 2u;
        std::memset(arena->mapped, 0, static_cast<size_t>(arena->size));

        REQUIRE(sync() != 0);
        std::vector<uint64_t> image_ids;
        std::vector<std::vector<uint8_t>> copies;
        for (uint32_t round = 0; round < kRounds; ++round)
        {
            const auto slot = dev->bindless->entrySlot(heap_va, kEntry);
            REQUIRE(slot.pool_slot != 0 && slot.image_id != 0);
            std::vector<uint8_t> bytes = dev->bindless->sampledDescriptor(slot.pool_slot);
            REQUIRE(bytes.size() == size);
            {
                // As a translation writes a descriptor table entry: a view of the image, its descriptor fetched.
                std::lock_guard il(dev->images->mutex());
                d3d::VkGuestImage* img = dev->images->findById(tex->va, slot.image_id);
                REQUIRE(img != nullptr);
                const VkImageView view = dev->images->view(
                    *img, VK_IMAGE_VIEW_TYPE_2D, img->desc.format, VK_IMAGE_ASPECT_COLOR_BIT, VkComponentMapping{}, 0u,
                    img->desc.mips, 0u, 1u);
                REQUIRE(view != VK_NULL_HANDLE);
                VkDescriptorImageInfo di{};
                di.imageView = view;
                di.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                VkDescriptorGetInfoEXT gi{};
                gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                gi.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
                gi.data.pSampledImage = &di;
                dev->vk->vkGetDescriptorEXT(dev->vk->device(), &gi, size, arena->mapped + size_t(round) * size);
            }
            std::memcpy(arena->mapped + size_t(kRounds + round) * size, bytes.data(), size);
            image_ids.push_back(slot.image_id);
            copies.push_back(std::move(bytes));
            InFlight work(*dev->vk);
            REQUIRE(work.value != 0);
            {
                std::lock_guard il(dev->images->mutex());
                dev->images->forget(tex->va, tex->size);
            }
            dev->images->nextFrame();
            REQUIRE(sync() != 0);
            sync();
        }
        // The work is done: the retired slots are free, and the images they held go.
        sync();
        sync();
        auto alive = [&](uint64_t id) {
            std::lock_guard il(dev->images->mutex());
            dev->images->forget(1u, 1u); // reaps retired images whose marks passed
            return dev->images->retiredAliveLocked(id);
        };
        dev->images->nextFrame();
        dev->images->nextFrame();
        // Views go on the image cache's memory thread: wait until the count has held for 200 ms.
        size_t stale_copies = 0;
        size_t last_count = SIZE_MAX;
        int steady = 0;
        for (int i = 0; i < 500; ++i)
        {
            last_count = std::exchange(stale_copies, 0u);
            for (const auto& b : copies)
            {
                d3d::DescriptorAudit::StaleHit hit{};
                stale_copies += audit->stale(b.data(), b.size(), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, hit) ? 1u : 0u;
            }
            bool any_alive = false;
            for (const uint64_t id : image_ids)
            {
                any_alive = any_alive || alive(id);
            }
            steady = !any_alive && stale_copies != 0 && stale_copies == last_count ? steady + 1 : 0;
            if (steady == 20)
            {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        for (const uint64_t id : image_ids)
        {
            CHECK(!alive(id));
        }
        const size_t pool_stale = dev->bindless->auditResourcePool();
        const size_t arena_stale = dev->vk->auditArenas();
        const uint64_t writes_before = audit->staleWrites();
        std::printf("  %u replaced images: %zu copies stale, %zu found in the arena, %zu in the pool, %llu stale "
                    "writes, %llu views outlived their image\n",
                    kRounds, stale_copies, arena_stale, pool_stale, static_cast<unsigned long long>(writes_before),
                    static_cast<unsigned long long>(audit->leakedViews()));
        CHECK(stale_copies != 0);
        CHECK(arena_stale == kRounds);
        // Each was reported as its view went, from the arena, and none from the pool's shadow.
        CHECK(audit->heldAtDestroy() == kRounds);
        CHECK(pool_stale == 0);
        CHECK(writes_before == 0);
        CHECK(audit->leakedViews() == 0);
        // A writer putting such bytes into descriptor memory is reported.
        for (const auto& b : copies)
        {
            audit->checkWrite("test", VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, b.data(), b.size());
        }
        CHECK(audit->staleWrites() == writes_before + stale_copies);
        dev->vk->releaseArena(arena);
        return true;
    }
} // namespace

int main()
{
    setenv("AME_DESCRIPTOR_AUDIT", "1", 1);
    setenv("AME_VK_ADDRESS_REPORT", "1", 0);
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
        std::fprintf(stderr, "[FAIL] test_d3d12_descriptor_audit: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] d3d12_descriptor_audit: replacing a streamed texture leaves no destroyed view in the pool; "
                "copies kept elsewhere are found\n");
    return 0;
}
