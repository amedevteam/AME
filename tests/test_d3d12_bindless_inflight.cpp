// A bindless heap entry holds the SRV of a texture whose image the cache lets go of while work that read the heap may
// still run (guest memory freed: VkImageCache::forget), and the next sync makes a new image of the same texture.
// Descriptor buffers may not change while a submission reads them: the pool slot an earlier sync led the entry to
// must keep its bytes, and the entry must lead to a new slot that views the new image. On NVIDIA a descriptor is a
// texture header index the driver hands to the next view it creates, so a rewrite in place let pending work read a
// header that named an image destroyed minutes before (trace5: PS_DeferredTextured through pool slot 24299).
// Work in flight is a submission waiting for a timeline the test signals. Three rounds; each checks the descriptor
// bytes directly:
// - the slot the last sync led the entry to still holds the retired image's view, byte for byte, and retires;
// - the entry (mirror and indirection) leads to another slot, which views a live view of the new image;
// - an untouched entry leads to the same slot, with the same bytes.
// Then the work completes: the retired slots are free once a sync reaps them, with null descriptors.
// Where an image descriptor is a texture header index (NVIDIA), work already running keeps the headers it cached
// before a view was made, so a view made after it started reads as the destroyed view whose index it got (rt5: the
// device lost reading memory of an image destroyed 76 s before, through slots just written for new images). There
// the indirection keeps leading the work in flight to the slot it led to when the work was submitted, whose view
// and image stay alive, until the work is done; the mirror leads to the new slot, which the indirection leads to
// from the first sync after.
// Retiring slots wait for submitted work only (trace8: 70959 of 131071 slots retiring during loading, slots
// detached for want of free ones, every wait for them timed out), so with none in flight:
// - work parked on a CPU queue, a command buffer still recording (the caller's own translation) and queues that
//   submit nothing do not keep a retired slot: the next sync frees it, over many syncs;
// - a mapping change that marks every buffer slot stale moves them all once, none detached; they are free again
//   once the work in flight when they moved is done.
// A texture the title frees under an active slot: its image is not destroyed while the slot (or the slot it moved to)
// may be read by work in flight.
// A heap with more entries than the pool has slots, written while work is in flight and again: no indirection word
// leads past the pool, entries left null get slots once some are free, and every slot it held is free once the work
// is done and the heap is gone.
// Skips (77) without a usable Vulkan device.

#include "check.hpp"
#include "nt/memory_space.hpp"
#include "xbox/d3d12/bindless_heap.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"
#include "xbox/hle_modules.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace
{
    namespace d3d = ame::xbox::d3d12;
    namespace slots = ame::xbox::d3d12::slots;
    using SlotState = d3d::BindlessHeapSystem::SlotState;

    constexpr int kSkip = 77;
    constexpr uint32_t kHeapSlots = 64;
    constexpr uint32_t kRetiredEntry = 5;
    constexpr uint32_t kUntouchedEntry = 9;
    constexpr uint32_t kRounds = 3;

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
    using FnCopySimple =
        void(AME_WINABI*)(void*, uint32_t, d3d::CpuDescriptorHandle, d3d::CpuDescriptorHandle, uint32_t);
    using FnGpuVa = uint64_t(AME_WINABI*)(void*);
    using FnRelease = uint32_t(AME_WINABI*)(void*);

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
        void finish()
        {
            if (gate == VK_NULL_HANDLE)
            {
                return;
            }
            VkSemaphoreSignalInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
            si.semaphore = gate;
            si.value = 1u;
            vkSignalSemaphore(vk.device(), &si);
            vk.waitValue(vk.universalQueue(), value, 5'000'000'000ull);
            vkDestroySemaphore(vk.device(), std::exchange(gate, VK_NULL_HANDLE), nullptr);
        }
        ~InFlight() { finish(); }
    };

    std::vector<uint8_t> sampledDescriptor(d3d::VkBackend& vk, VkImageView view)
    {
        std::vector<uint8_t> out(vk.descriptorSizes().sampled_image);
        VkDescriptorImageInfo di{};
        di.imageView = view;
        di.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkDescriptorGetInfoEXT gi{};
        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        gi.data.pSampledImage = &di;
        vk.vkGetDescriptorEXT(vk.device(), &gi, out.size(), out.data());
        return out;
    }

    // Whether `bytes` are the sampled descriptor of one of the live views of image `id` at `va`. Caller holds the
    // image cache lock.
    bool viewsLiveImage(d3d::Device& dev, uint64_t va, uint64_t id, const std::vector<uint8_t>& bytes)
    {
        d3d::VkGuestImage* img = dev.images->findById(va, id);
        if (!img || bytes.empty())
        {
            return false;
        }
        for (const auto& [key, view] : img->views)
        {
            if (sampledDescriptor(*dev.vk, view) == bytes)
            {
                return true;
            }
        }
        return false;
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

        auto create_tex = [&]() -> d3d::ResourceObj* {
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
            if (vtableFn<FnCreateCommitted>(dev, slots::ID3D12Device::CreateCommittedResource)(
                    dev, &hp, 0, &rd, 0, nullptr, &iid_r, &res) != ame::xbox::kHrOk)
            {
                return nullptr;
            }
            return static_cast<d3d::ResourceObj*>(res);
        };
        d3d::ResourceObj* retired_tex = create_tex();
        d3d::ResourceObj* untouched_tex = create_tex();
        REQUIRE(retired_tex && untouched_tex && retired_tex->va != 0 && untouched_tex->va != 0);
        for (const auto& [tex, entry] :
             {std::pair{retired_tex, kRetiredEntry}, std::pair{untouched_tex, kUntouchedEntry}})
        {
            vtableFn<FnCreateSrv>(dev, slots::ID3D12Device::CreateShaderResourceView)(
                dev, tex, nullptr, d3d::CpuDescriptorHandle{cpu.ptr + uint64_t{entry} * inc});
        }

        // One sync, as a translation makes it before recording work that reads the heap.
        auto sync_heap = [&](uint64_t va) {
            std::vector<std::pair<d3d::VkGuestImage*, bool>> pending;
            std::vector<d3d::VkGuestImage*> uav;
            std::vector<std::function<void()>> completions;
            d3d::BindlessHeapSystem::SyncResult sr{};
            {
                std::lock_guard il(dev->images->mutex());
                sr = dev->bindless->syncResourceHeap(va, dev->bindless->nextSyncToken(), false, pending, uav,
                                                     completions);
            }
            for (auto& c : completions)
            {
                c();
            }
            return sr.pool_address;
        };
        auto sync = [&]() { return sync_heap(heap_va); };

        // Work that reads the heap stays in flight until the end of the rounds.
        auto in_flight = std::make_unique<InFlight>(*dev->vk);
        REQUIRE(in_flight->value != 0);

        REQUIRE(sync() != 0);
        // Pool slot 0 is null.
        const std::vector<uint8_t> null_bytes = dev->bindless->sampledDescriptor(0);
        const auto untouched = dev->bindless->entrySlot(heap_va, kUntouchedEntry);
        REQUIRE(untouched.pool_slot != 0 && untouched.image_id != 0 && untouched.indirection == untouched.pool_slot);
        const std::vector<uint8_t> untouched_bytes = dev->bindless->sampledDescriptor(untouched.pool_slot);
        d3d::BindlessHeapSystem::EntrySlot slot = dev->bindless->entrySlot(heap_va, kRetiredEntry);
        REQUIRE(slot.pool_slot != 0 && slot.image_id != 0 && slot.indirection == slot.pool_slot);
        std::vector<uint8_t> bytes = dev->bindless->sampledDescriptor(slot.pool_slot);
        {
            std::lock_guard il(dev->images->mutex());
            CHECK(viewsLiveImage(*dev, untouched_tex->va, untouched.image_id, untouched_bytes));
            CHECK(viewsLiveImage(*dev, retired_tex->va, slot.image_id, bytes));
        }
        CHECK(bytes != null_bytes);

        const bool deferred = dev->bindless->defersMovedImageSlots();
        std::printf("  moved image slots published %s\n",
                    deferred ? "once the work submitted before them is done (indexed image descriptors)" : "at once");
        // The slot the work in flight was submitted to read through the entry.
        const d3d::BindlessHeapSystem::EntrySlot submitted = slot;
        const std::vector<uint8_t> submitted_bytes = bytes;
        std::vector<std::pair<uint32_t, std::vector<uint8_t>>> retired;
        for (uint32_t round = 1; round <= kRounds; ++round)
        {
            {
                // Guest memory freed (VkImageCache::forget, ImageRetireCause::forgotten), the texture's pages still
                // mapped: the image leaves the cache, and the slot's next sync makes it again.
                std::lock_guard il(dev->images->mutex());
                dev->images->forget(retired_tex->va, retired_tex->size);
            }
            REQUIRE(sync() != 0);
            const d3d::BindlessHeapSystem::EntrySlot next = dev->bindless->entrySlot(heap_va, kRetiredEntry);
            CHECK(next.image_id != 0 && next.image_id != slot.image_id);
            if (deferred)
            {
                if (next.indirection != submitted.pool_slot ||
                    dev->bindless->sampledDescriptor(submitted.pool_slot) != submitted_bytes)
                {
                    std::fprintf(stderr,
                                 "[FAIL] round %u: work in flight is led to pool slot %u (submitted with %u), whose "
                                 "view of image %llu was made after it\n",
                                 round, next.indirection, submitted.pool_slot,
                                 static_cast<unsigned long long>(next.image_id));
                    ++g_failures;
                }
                std::lock_guard il(dev->images->mutex());
                CHECK(dev->images->retiredAliveLocked(submitted.image_id));
            }
            else
            {
                CHECK(next.indirection == next.pool_slot);
            }
            // The slot the last sync led the entry to, which work in flight may still read.
            const std::vector<uint8_t> kept = dev->bindless->sampledDescriptor(slot.pool_slot);
            if (next.pool_slot == slot.pool_slot || kept != bytes)
            {
                std::fprintf(stderr,
                             "[FAIL] round %u: pool slot %u, which work in flight may still read, was written again "
                             "(image %llu -> %llu; the entry leads to pool slot %u)\n",
                             round, slot.pool_slot, static_cast<unsigned long long>(slot.image_id),
                             static_cast<unsigned long long>(next.image_id), next.pool_slot);
                ++g_failures;
            }
            // Deferred, the indirection still leads to the first one; the others wait for the next to be published.
            if (!deferred)
            {
                CHECK(dev->bindless->resourceSlotState(slot.pool_slot) == SlotState::retiring);
            }
            else if (slot.pool_slot == submitted.pool_slot)
            {
                CHECK(dev->bindless->resourceSlotState(slot.pool_slot) == SlotState::live);
            }
            const std::vector<uint8_t> now = dev->bindless->sampledDescriptor(next.pool_slot);
            {
                std::lock_guard il(dev->images->mutex());
                if (!viewsLiveImage(*dev, retired_tex->va, next.image_id, now))
                {
                    std::fprintf(stderr, "[FAIL] round %u: pool slot %u does not view image %llu\n", round,
                                 next.pool_slot, static_cast<unsigned long long>(next.image_id));
                    ++g_failures;
                }
            }
            const auto still = dev->bindless->entrySlot(heap_va, kUntouchedEntry);
            CHECK(still.pool_slot == untouched.pool_slot && still.indirection == untouched.pool_slot);
            CHECK(dev->bindless->sampledDescriptor(untouched.pool_slot) == untouched_bytes);
            std::printf("  round %u: image %llu -> %llu, pool slot %u -> %u\n", round,
                        static_cast<unsigned long long>(slot.image_id), static_cast<unsigned long long>(next.image_id),
                        slot.pool_slot, next.pool_slot);
            retired.emplace_back(slot.pool_slot, bytes);
            slot = next;
            bytes = now;
        }

        // Still in flight: the retired slots keep their bytes through another sync.
        sync();
        for (const auto& [p, b] : retired)
        {
            CHECK(deferred || dev->bindless->resourceSlotState(p) == SlotState::retiring);
            CHECK(dev->bindless->sampledDescriptor(p) == b);
        }
        if (deferred)
        {
            CHECK(dev->bindless->entrySlot(heap_va, kRetiredEntry).indirection == submitted.pool_slot);
        }
        // Done: the next sync frees them, null (deferred: it leads the entry to the last slot, and they retire then).
        in_flight.reset();
        sync();
        CHECK(dev->bindless->entrySlot(heap_va, kRetiredEntry).indirection == slot.pool_slot);
        if (deferred)
        {
            sync();
        }
        for (const auto& [p, b] : retired)
        {
            if (dev->bindless->resourceSlotState(p) != SlotState::free)
            {
                std::fprintf(stderr, "[FAIL] retired pool slot %u is not free once the work was done\n", p);
                ++g_failures;
            }
            CHECK(dev->bindless->sampledDescriptor(p) == null_bytes);
        }
        CHECK(dev->bindless->resourceSlotState(slot.pool_slot) == SlotState::live);
        CHECK(dev->bindless->resourcePoolStats().retiring == 0u);

        // Nothing submitted in flight; work parked on a CPU queue (a virtual queue mark left open) and a command
        // buffer still recording on the universal queue, as while a translation syncs. Neither can read a slot the
        // indirection no longer leads to: each retired slot is free by the next sync.
        {
            const auto parked = dev->vk->registerVirtualQueue();
            const uint64_t parked_work = parked->issue();
            d3d::VkQueueState& q = dev->vk->universalQueue();
            VkCommandBuffer recording = VK_NULL_HANDLE;
            {
                std::lock_guard lock(q.submit_mutex);
                recording = dev->vk->beginCommands(q);
            }
            const uint64_t detached_before = dev->bindless->resourcePoolStats().detached;
            constexpr uint32_t kSyncs = 32;
            uint32_t held = 0;
            for (uint32_t i = 0; i < kSyncs; ++i)
            {
                {
                    std::lock_guard il(dev->images->mutex());
                    dev->images->forget(retired_tex->va, retired_tex->size);
                }
                REQUIRE(sync() != 0);
                const auto next = dev->bindless->entrySlot(heap_va, kRetiredEntry);
                CHECK(next.pool_slot != 0 && next.indirection == next.pool_slot);
                sync();
                if (dev->bindless->resourceSlotState(slot.pool_slot) != SlotState::free)
                {
                    ++held;
                }
                slot = next;
            }
            if (held != 0u)
            {
                std::fprintf(stderr,
                             "[FAIL] %u of %u retired slots were kept with nothing submitted in flight (parked CPU "
                             "work, a command buffer recording)\n",
                             held, kSyncs);
                ++g_failures;
            }
            const auto stats = dev->bindless->resourcePoolStats();
            std::printf("  parked and recording work, %u syncs retiring a slot each: %zu retiring after, %llu "
                        "detached\n",
                        kSyncs, stats.retiring, static_cast<unsigned long long>(stats.detached - detached_before));
            CHECK(stats.retiring == 0u);
            CHECK(stats.detached == detached_before);
            {
                std::lock_guard lock(q.submit_mutex);
                dev->vk->discardCommands(q, recording);
            }
            parked->complete(parked_work);
        }

        // A mapping change over a buffer that every entry of a heap views (each its own V#, so each its own slot)
        // marks them all stale while work is in flight: they all move once, none is detached, and once the work is
        // done they are free again.
        {
            constexpr uint32_t kBufferEntries = 4096;
            constexpr uint32_t kViewBytes = 256;
            void* big_heap = nullptr;
            const d3d::DescriptorHeapDesc bhd{d3d::kDescriptorHeapTypeCbvSrvUav, kBufferEntries, 1u, 0u};
            const auto create_heap = vtableFn<FnCreateHeap>(dev, slots::ID3D12Device::CreateDescriptorHeap);
            REQUIRE(create_heap(dev, &bhd, &iid_h, &big_heap) == ame::xbox::kHrOk);
            const d3d::CpuDescriptorHandle bcpu =
                vtableFn<FnHeapCpu>(big_heap, slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart)(
                    big_heap);
            void* buf = nullptr;
            {
                d3d::HeapProperties hp{1u, 0, 0, 1, 1};
                d3d::ResourceDesc rd{};
                rd.dimension = d3d::kResourceDimensionBuffer;
                rd.width = uint64_t{kBufferEntries} * kViewBytes;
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
            for (uint32_t e = 0; e < kBufferEntries; ++e)
            {
                std::fill(staged.begin(), staged.end(), 0u);
                d3d::encodeBufferDescriptor(staged.data(), buf_va + uint64_t{e} * kViewBytes, kViewBytes, 0u, 0u,
                                            true);
                vtableFn<FnCopySimple>(dev, slots::ID3D12Device::CopyDescriptorsSimple)(
                    dev, 1, d3d::CpuDescriptorHandle{bcpu.ptr + uint64_t{e} * inc},
                    d3d::CpuDescriptorHandle{reinterpret_cast<uint64_t>(staged.data())}, 0u);
            }
            REQUIRE(sync_heap(bcpu.ptr) != 0);
            std::vector<uint32_t> before(kBufferEntries);
            for (uint32_t e = 0; e < kBufferEntries; ++e)
            {
                before[e] = dev->bindless->entrySlot(bcpu.ptr, e).pool_slot;
                CHECK(before[e] != 0u);
            }
            const auto stats0 = dev->bindless->resourcePoolStats();
            CHECK(stats0.retiring == 0u);
            {
                InFlight work(*dev->vk);
                REQUIRE(work.value != 0);
                dev->bindless->onMappingChanged(buf_va, uint64_t{kBufferEntries} * kViewBytes);
                REQUIRE(sync_heap(bcpu.ptr) != 0);
                uint32_t moved_entries = 0;
                for (uint32_t e = 0; e < kBufferEntries; ++e)
                {
                    const auto now = dev->bindless->entrySlot(bcpu.ptr, e);
                    CHECK(now.pool_slot != 0u && now.indirection == now.pool_slot);
                    moved_entries += now.pool_slot != before[e] ? 1u : 0u;
                }
                // More syncs with nothing new submitted: the slots stay retiring, nothing moves again.
                for (int i = 0; i < 8; ++i)
                {
                    sync_heap(bcpu.ptr);
                }
                const auto stats1 = dev->bindless->resourcePoolStats();
                std::printf("  mapping change over %u buffer slots with work in flight: %u entries moved, %llu slots "
                            "moved, %zu retiring, %llu detached\n",
                            kBufferEntries, moved_entries, static_cast<unsigned long long>(stats1.moved - stats0.moved),
                            stats1.retiring, static_cast<unsigned long long>(stats1.detached - stats0.detached));
                CHECK(moved_entries == kBufferEntries);
                CHECK(stats1.moved - stats0.moved == kBufferEntries);
                CHECK(stats1.retiring == kBufferEntries);
                CHECK(stats1.detached == stats0.detached);
                CHECK(dev->bindless->resourceSlotState(before[0]) == SlotState::retiring);
            }
            sync_heap(bcpu.ptr);
            const auto stats2 = dev->bindless->resourcePoolStats();
            std::printf("  work done: %zu retiring, %zu free (%zu before the mapping change)\n", stats2.retiring,
                        stats2.free, stats0.free);
            CHECK(stats2.retiring == 0u);
            CHECK(stats2.free == stats0.free);
            CHECK(dev->bindless->resourceSlotState(before[0]) == SlotState::free);
        }

        // One sync that writes again every entry of a heap holding three quarters of the free slots, each with a V#
        // no slot holds (a title loading a new set): with nothing in flight, the slots released early in the sync
        // serve the keys made later in it. None of the entries leads to null, none is detached.
        {
            const auto stats0 = dev->bindless->resourcePoolStats();
            const uint32_t entries = static_cast<uint32_t>(stats0.free * 3u / 4u);
            constexpr uint32_t kViewBytes = 256;
            void* load_heap = nullptr;
            const d3d::DescriptorHeapDesc lhd{d3d::kDescriptorHeapTypeCbvSrvUav, entries, 1u, 0u};
            const auto create_heap = vtableFn<FnCreateHeap>(dev, slots::ID3D12Device::CreateDescriptorHeap);
            REQUIRE(create_heap(dev, &lhd, &iid_h, &load_heap) == ame::xbox::kHrOk);
            const uint64_t lva =
                vtableFn<FnHeapCpu>(load_heap, slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart)(
                    load_heap)
                    .ptr;
            void* buf = nullptr;
            {
                d3d::HeapProperties hp{1u, 0, 0, 1, 1};
                d3d::ResourceDesc rd{};
                rd.dimension = d3d::kResourceDimensionBuffer;
                rd.width = uint64_t{entries} * 2u * kViewBytes;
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
            auto put_all = [&](uint32_t set) {
                for (uint32_t e = 0; e < entries; ++e)
                {
                    std::fill(staged.begin(), staged.end(), 0u);
                    d3d::encodeBufferDescriptor(staged.data(),
                                                buf_va + (uint64_t{set} * entries + e) * kViewBytes, kViewBytes, 0u,
                                                0u, true);
                    vtableFn<FnCopySimple>(dev, slots::ID3D12Device::CopyDescriptorsSimple)(
                        dev, 1, d3d::CpuDescriptorHandle{lva + uint64_t{e} * inc},
                        d3d::CpuDescriptorHandle{reinterpret_cast<uint64_t>(staged.data())}, 0u);
                }
            };
            auto null_entries = [&] {
                uint32_t n = 0;
                for (uint32_t e = 0; e < entries; ++e)
                {
                    const auto es = dev->bindless->entrySlot(lva, e);
                    n += es.pool_slot == 0u || es.indirection != es.pool_slot ? 1u : 0u;
                }
                return n;
            };
            put_all(0);
            REQUIRE(sync_heap(lva) != 0);
            CHECK(null_entries() == 0u);
            put_all(1);
            REQUIRE(sync_heap(lva) != 0);
            const uint32_t nulls = null_entries();
            sync_heap(lva);
            const auto stats1 = dev->bindless->resourcePoolStats();
            std::printf("  one sync writing %u entries again (%zu slots free before): %u lead to null, %llu detached, "
                        "%zu retiring after\n",
                        entries, stats0.free, nulls, static_cast<unsigned long long>(stats1.detached - stats0.detached),
                        stats1.retiring);
            CHECK(nulls == 0u);
            CHECK(stats1.detached == stats0.detached);
            CHECK(stats1.retiring == 0u);
        }

        // The title frees the memory of a texture an active, published slot views; the image leaves the cache and
        // the work submitted by then completes, but work submitted since may read the slot until a sync moves it,
        // and until the moved slot's own marks pass. The image (and the views its descriptors name; on NVIDIA a
        // texture header index the driver hands to the next view) stays alive until then, as eviction keeps it.
        {
            constexpr uint32_t kHeldEntry = 12;
            d3d::ResourceObj* held_tex = create_tex();
            REQUIRE(held_tex && held_tex->va != 0);
            vtableFn<FnCreateSrv>(dev, slots::ID3D12Device::CreateShaderResourceView)(
                dev, held_tex, nullptr, d3d::CpuDescriptorHandle{cpu.ptr + uint64_t{kHeldEntry} * inc});
            REQUIRE(sync() != 0);
            sync();
            const auto before = dev->bindless->entrySlot(heap_va, kHeldEntry);
            REQUIRE(before.pool_slot != 0u && before.image_id != 0u);
            auto alive = [&](uint64_t id) {
                std::lock_guard il(dev->images->mutex());
                dev->images->forget(1u, 1u); // reaps retired images whose marks passed
                return dev->images->retiredAliveLocked(id);
            };
            {
                std::lock_guard il(dev->images->mutex());
                dev->images->forget(held_tex->va, held_tex->size);
            }
            // The next frame gives it the marks of the work submitted so far: none is in flight, they pass.
            dev->images->nextFrame();
            bool kept_unsynced = false;
            bool kept_retiring = false;
            {
                InFlight work(*dev->vk);
                REQUIRE(work.value != 0);
                kept_unsynced = alive(before.image_id);
                REQUIRE(sync() != 0);
                const auto moved = dev->bindless->entrySlot(heap_va, kHeldEntry);
                CHECK(moved.pool_slot != 0u && moved.pool_slot != before.pool_slot &&
                      moved.image_id != before.image_id);
                CHECK(dev->bindless->resourceSlotState(before.pool_slot) ==
                      (dev->bindless->defersMovedImageSlots() ? SlotState::live : SlotState::retiring));
                dev->images->nextFrame();
                kept_retiring = alive(before.image_id);
            }
            sync();
            sync();
            const bool kept_after = alive(before.image_id);
            std::printf("  texture freed by the title under an active slot: image %llu %s before the slot moved, %s "
                        "while it retired, %s once the work was done\n",
                        static_cast<unsigned long long>(before.image_id), kept_unsynced ? "kept" : "destroyed",
                        kept_retiring ? "kept" : "destroyed", kept_after ? "kept" : "destroyed");
            CHECK(kept_unsynced);
            CHECK(kept_retiring);
            CHECK(!kept_after);
        }

        // The title writes another texture's SRV over an entry that work in flight reads (a streaming swap). Where an
        // image descriptor is a texture header index (NVIDIA), work submitted before a view was made keeps the header
        // its index named before, typically that of a view destroyed long ago whose image memory is gone (rt8: device
        // lost reading the freed depth plane of a shadow atlas image, whose views' indices ten slots just written for
        // streamed textures had got). There the work in flight keeps the indirection it was handed, which leads the
        // entry to the old slot until the work is done, and work recorded after reads a copy that leads to the new
        // one; a command buffer that was recording when the copy was made may hold the old indirection too, so the
        // old slot stays until that is submitted and done. Elsewhere the indirection is written in place.
        {
            constexpr uint32_t kSwapEntry = 14;
            d3d::ResourceObj* first_tex = create_tex();
            d3d::ResourceObj* second_tex = create_tex();
            REQUIRE(first_tex && second_tex && first_tex->va != 0 && second_tex->va != 0);
            const auto put_srv = [&](d3d::ResourceObj* tex) {
                vtableFn<FnCreateSrv>(dev, slots::ID3D12Device::CreateShaderResourceView)(
                    dev, tex, nullptr, d3d::CpuDescriptorHandle{cpu.ptr + uint64_t{kSwapEntry} * inc});
            };
            const auto sync_indir = [&]() {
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
                return sr.indir_address;
            };
            put_srv(first_tex);
            REQUIRE(sync_indir() != 0);
            const VkDeviceAddress handed = sync_indir();
            const auto old_slot = dev->bindless->entrySlot(heap_va, kSwapEntry);
            REQUIRE(old_slot.pool_slot != 0u && old_slot.image_id != 0u && old_slot.indirection == old_slot.pool_slot);
            const std::vector<uint8_t> old_bytes = dev->bindless->sampledDescriptor(old_slot.pool_slot);
            const uint64_t freezes_before = dev->bindless->indirectionFreezes();
            const bool indexed = dev->bindless->defersMovedImageSlots();

            auto work = std::make_unique<InFlight>(*dev->vk);
            REQUIRE(work->value != 0);
            // A translation that synced before the swap and is still recording.
            d3d::VkQueueState& q = dev->vk->universalQueue();
            VkCommandBuffer recording = VK_NULL_HANDLE;
            {
                std::lock_guard lock(q.submit_mutex);
                recording = dev->vk->beginCommands(q);
            }
            put_srv(second_tex);
            const VkDeviceAddress after = sync_indir();
            REQUIRE(after != 0);
            const auto new_slot = dev->bindless->entrySlot(heap_va, kSwapEntry);
            CHECK(new_slot.pool_slot != 0u && new_slot.pool_slot != old_slot.pool_slot &&
                  new_slot.image_id != 0u && new_slot.image_id != old_slot.image_id);
            CHECK(dev->bindless->indirectionWord(after, kSwapEntry) == new_slot.pool_slot);
            CHECK(dev->bindless->indirectionWord(after, kUntouchedEntry) == untouched.pool_slot);
            const uint32_t in_flight_word = dev->bindless->indirectionWord(handed, kSwapEntry);
            if (indexed)
            {
                if (after == handed || in_flight_word != old_slot.pool_slot)
                {
                    std::fprintf(stderr,
                                 "[FAIL] work in flight is led to pool slot %u (submitted with %u), whose view of "
                                 "image %llu was made after it\n",
                                 in_flight_word, old_slot.pool_slot, static_cast<unsigned long long>(new_slot.image_id));
                    ++g_failures;
                }
                CHECK(dev->bindless->indirectionWord(handed, kUntouchedEntry) == untouched.pool_slot);
                CHECK(dev->bindless->indirectionFreezes() == freezes_before + 1u);
            }
            else
            {
                CHECK(after == handed && in_flight_word == new_slot.pool_slot);
            }
            // Written again while the copy has not been handed out: no other copy.
            put_srv(first_tex);
            put_srv(second_tex);
            CHECK(sync_indir() == after);
            CHECK(dev->bindless->entrySlot(heap_va, kSwapEntry).pool_slot == new_slot.pool_slot);
            CHECK(dev->bindless->sampledDescriptor(old_slot.pool_slot) == old_bytes);

            work.reset();
            sync();
            sync();
            const SlotState with_recording = dev->bindless->resourceSlotState(old_slot.pool_slot);
            if (indexed)
            {
                CHECK(with_recording == SlotState::retiring);
                CHECK(dev->bindless->indirectionWord(handed, kSwapEntry) == old_slot.pool_slot);
                CHECK(dev->bindless->sampledDescriptor(old_slot.pool_slot) == old_bytes);
            }
            {
                std::lock_guard lock(q.submit_mutex);
                dev->vk->discardCommands(q, recording);
            }
            // A submission after the one the recording command buffer would have been.
            InFlight(*dev->vk).finish();
            sync();
            sync();
            const SlotState done = dev->bindless->resourceSlotState(old_slot.pool_slot);
            std::printf("  SRV written over an entry work in flight reads: %s; old slot %u %s while a command buffer "
                        "that may hold it recorded, %s once it was done\n",
                        after != handed ? "the work keeps a frozen indirection leading to the old slot"
                                        : "the indirection is written in place",
                        old_slot.pool_slot, with_recording == SlotState::free ? "free" : "kept",
                        done == SlotState::free ? "free" : "kept");
            CHECK(done == SlotState::free);
            if (indexed)
            {
                CHECK(dev->bindless->indirectionWord(handed, kSwapEntry) == UINT32_MAX);
            }
        }

        // A heap with more entries than the pool has slots, each its own V#, written while work is in flight, then
        // written again (every slot it holds must move, and none is free): no indirection word may lead past the pool
        // (shaders index the pool with it as is), entries the pool has no slot for lead to null until slots are free,
        // and once the work is done and the heap is gone, every slot it held is free again.
        {
            const auto stats0 = dev->bindless->resourcePoolStats();
            const uint32_t pool = stats0.slots;
            const uint32_t entries = pool + 1024u;
            constexpr uint32_t kViewBytes = 256;
            void* over_heap = nullptr;
            const d3d::DescriptorHeapDesc ohd{d3d::kDescriptorHeapTypeCbvSrvUav, entries, 1u, 0u};
            REQUIRE(vtableFn<FnCreateHeap>(dev, slots::ID3D12Device::CreateDescriptorHeap)(dev, &ohd, &iid_h,
                                                                                            &over_heap) ==
                    ame::xbox::kHrOk);
            const uint64_t ova =
                vtableFn<FnHeapCpu>(over_heap, slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart)(
                    over_heap)
                    .ptr;
            void* buf = nullptr;
            {
                d3d::HeapProperties hp{1u, 0, 0, 1, 1};
                d3d::ResourceDesc rd{};
                rd.dimension = d3d::kResourceDimensionBuffer;
                rd.width = uint64_t{entries} * 2u * kViewBytes;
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
            auto put_all = [&](uint32_t set) {
                for (uint32_t e = 0; e < entries; ++e)
                {
                    std::fill(staged.begin(), staged.end(), 0u);
                    d3d::encodeBufferDescriptor(staged.data(),
                                                buf_va + (uint64_t{set} * entries + e) * kViewBytes, kViewBytes, 0u,
                                                0u, true);
                    vtableFn<FnCopySimple>(dev, slots::ID3D12Device::CopyDescriptorsSimple)(
                        dev, 1, d3d::CpuDescriptorHandle{ova + uint64_t{e} * inc},
                        d3d::CpuDescriptorHandle{reinterpret_cast<uint64_t>(staged.data())}, 0u);
                }
            };
            // Entries leading to a slot; every word past the pool, or disagreeing with the mirror, fails.
            auto check_words = [&](const char* when) {
                uint32_t live = 0;
                uint32_t past = 0;
                uint32_t mismatched = 0;
                for (uint32_t e = 0; e < entries; ++e)
                {
                    const auto es = dev->bindless->entrySlot(ova, e);
                    past += es.indirection >= pool || es.pool_slot >= pool ? 1u : 0u;
                    mismatched += es.indirection != es.pool_slot ? 1u : 0u;
                    live += es.indirection != 0u ? 1u : 0u;
                }
                std::printf("  %s: %u of %u entries lead to a slot of %u, %u past the pool, %u not yet published\n",
                            when, live, entries, pool, past, mismatched);
                CHECK(past == 0u);
                return live;
            };
            {
                InFlight work(*dev->vk);
                REQUIRE(work.value != 0);
                put_all(0);
                REQUIRE(sync_heap(ova) != 0);
                const uint32_t first = check_words("pool filled past capacity, work in flight");
                CHECK(first == stats0.free);
                // The texture an active slot views is let go of while the pool is full: the slot cannot move, so its
                // entry leads to null, and it retires with its bytes (and the image they view held) as they were.
                const auto held = dev->bindless->entrySlot(heap_va, kRetiredEntry);
                REQUIRE(held.pool_slot != 0u && held.image_id != 0u);
                const std::vector<uint8_t> held_bytes = dev->bindless->sampledDescriptor(held.pool_slot);
                {
                    std::lock_guard il(dev->images->mutex());
                    dev->images->forget(retired_tex->va, retired_tex->size);
                }
                REQUIRE(sync() != 0);
                const auto detached = dev->bindless->entrySlot(heap_va, kRetiredEntry);
                std::printf("  texture let go of with the pool full: entry leads to pool slot %u (was %u), which is "
                            "%s\n",
                            detached.indirection, held.pool_slot,
                            dev->bindless->resourceSlotState(held.pool_slot) == SlotState::retiring ? "retiring"
                                                                                                     : "not retiring");
                CHECK(detached.pool_slot == 0u && detached.indirection == 0u);
                CHECK(dev->bindless->resourceSlotState(held.pool_slot) == SlotState::retiring);
                CHECK(dev->bindless->sampledDescriptor(held.pool_slot) == held_bytes);
                put_all(1);
                REQUIRE(sync_heap(ova) != 0);
                check_words("written again with work in flight");
                sync_heap(ova);
                check_words("synced again");
            }
            // Entries left null for want of a slot get one once slots are free, though nothing wrote them again:
            // the detached entry first (its slot came free), with the texture's new image.
            sync();
            {
                const auto back = dev->bindless->entrySlot(heap_va, kRetiredEntry);
                std::printf("  work done: the detached entry leads to pool slot %u (image %llu, was %llu)\n",
                            back.indirection, static_cast<unsigned long long>(back.image_id),
                            static_cast<unsigned long long>(slot.image_id));
                CHECK(back.pool_slot != 0u && back.indirection == back.pool_slot && back.image_id != 0u);
            }
            sync_heap(ova);
            sync_heap(ova);
            CHECK(check_words("work done, nothing written") == stats0.free);
            // Every entry written again once more: as many lead to slots.
            put_all(0);
            REQUIRE(sync_heap(ova) != 0);
            sync_heap(ova);
            CHECK(check_words("written again, work done") == stats0.free);
            vtableFn<FnRelease>(over_heap, slots::ID3D12DescriptorHeap::Release)(over_heap);
            sync();
            const auto stats1 = dev->bindless->resourcePoolStats();
            std::printf("  heap released: %zu free, %zu retiring (%zu free before)\n", stats1.free, stats1.retiring,
                        stats0.free);
            CHECK(stats1.free == stats0.free);
            CHECK(stats1.retiring == 0u);
        }
        return true;
    }
} // namespace

int main()
{
    // A pool this size keeps the sections that fill it (heaps of three quarters of the free slots, more than all of
    // them) small; the default is sized from the device's limits.
    setenv("AME_BINDLESS_POOL_SLOTS", "32768", 0);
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
        std::fprintf(stderr, "[FAIL] test_d3d12_bindless_inflight: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] d3d12_bindless_inflight: slots work may read keep their bytes until it is done; entries "
                "lead to new slots that view the new image\n");
    return 0;
}
