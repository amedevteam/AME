// VkImageCache's lock under several queues' translations, as in a world frame: <threads> threads (default 5, the
// RTX 4070 run rt5 had five queues translating) each run translations of draws that take the lock, sync a shader-
// visible heap of textures and buffers, upload what the sync hands out and look up a render target and a texture,
// while a title thread between frames writes heap entries again (half of them views not made before), rewrites
// texture memory (uploads again) and retires textures (made again by the next syncs). Prints the time per frame,
// and AME_GPU_PROFILE's lock and bindless sync parts (waits, holds by site, sync phases). Fails only when a sync
// returns no pool. Skips (77) without a usable Vulkan device.
// AME_LOCK_BENCH_THREADS, AME_LOCK_BENCH_FRAMES and AME_LOCK_BENCH_TEXTURES override the shape.

#include "check.hpp"
#include "nt/memory_space.hpp"
#include "xbox/d3d12/bindless_heap.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/d3d12/gpu_profile.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"
#include "xbox/hle_modules.hpp"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace
{
    namespace d3d = ame::xbox::d3d12;
    namespace slots = ame::xbox::d3d12::slots;

    constexpr int kSkip = 77;
    constexpr uint32_t kCommandListDirect = 0;
    constexpr uint32_t kCommandListCompute = 2;
    constexpr uint32_t kBufferEntries = 8192;
    constexpr uint32_t kEntriesPerTexture = 4;
    constexpr uint32_t kViewBytes = 256;
    constexpr uint32_t kTranslationsPerFrame = 6; // per thread
    constexpr uint32_t kDrawsPerTranslation = 80;
    constexpr uint32_t kRewrittenEntries = 600; // per frame
    constexpr uint32_t kWrittenTextures = 60;   // per frame
    constexpr uint32_t kRetiredTextures = 30;   // per frame
    constexpr uint32_t kTargets = 8;

    uint32_t envOr(const char* name, uint32_t fallback)
    {
        const char* v = std::getenv(name);
        return v && *v ? static_cast<uint32_t>(std::strtoul(v, nullptr, 10)) : fallback;
    }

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
    double msSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

    bool run(d3d::Device* dev, uint32_t threads, uint32_t frames, uint32_t texture_count)
    {
        const auto iid_h = iidOf<slots::ID3D12DescriptorHeap>();
        const auto iid_r = iidOf<slots::ID3D12Resource>();
        const uint32_t heap_slots = kBufferEntries + texture_count * kEntriesPerTexture;
        void* heap = nullptr;
        const d3d::DescriptorHeapDesc hd{d3d::kDescriptorHeapTypeCbvSrvUav, heap_slots, 1u /* SHADER_VISIBLE */, 0u};
        REQUIRE(vtableFn<FnCreateHeap>(dev, slots::ID3D12Device::CreateDescriptorHeap)(dev, &hd, &iid_h, &heap) ==
                ame::xbox::kHrOk);
        const uint32_t inc = vtableFn<FnIncrement>(dev, slots::ID3D12Device::GetDescriptorHandleIncrementSize)(
            dev, d3d::kDescriptorHeapTypeCbvSrvUav);
        const d3d::CpuDescriptorHandle cpu =
            vtableFn<FnHeapCpu>(heap, slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart)(heap);
        const uint64_t heap_va = cpu.ptr;
        auto entry_handle = [&](uint32_t entry) { return d3d::CpuDescriptorHandle{cpu.ptr + uint64_t{entry} * inc}; };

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
        {
            std::vector<uint32_t> staged(inc / 4u, 0u);
            for (uint32_t e = 0; e < kBufferEntries; ++e)
            {
                std::fill(staged.begin(), staged.end(), 0u);
                d3d::encodeBufferDescriptor(staged.data(), buf_va + uint64_t{e} * kViewBytes, kViewBytes, 0u, 0u,
                                            true);
                vtableFn<FnCopySimple>(dev, slots::ID3D12Device::CopyDescriptorsSimple)(
                    dev, 1, entry_handle(e), d3d::CpuDescriptorHandle{reinterpret_cast<uint64_t>(staged.data())}, 0u);
            }
        }

        // Textures of 64-256 texels a side with their mips; each entry views all mips, or (rewritten) all but the
        // first, a view not made before.
        std::vector<d3d::ResourceObj*> textures;
        auto make_texture = [&](uint32_t side, uint32_t mips) {
            d3d::HeapProperties hp{1u, 0, 0, 1, 1};
            d3d::ResourceDesc rd{};
            rd.dimension = d3d::kResourceDimensionTexture2D;
            rd.width = side;
            rd.height = side;
            rd.depth_or_array_size = 1;
            rd.mip_levels = static_cast<uint16_t>(mips);
            rd.format = 28u; // R8G8B8A8_UNORM
            rd.sample = {1, 0};
            void* res = nullptr;
            CHECK(vtableFn<FnCreateCommitted>(dev, slots::ID3D12Device::CreateCommittedResource)(
                      dev, &hp, 0, &rd, 0, nullptr, &iid_r, &res) == ame::xbox::kHrOk);
            return static_cast<d3d::ResourceObj*>(res);
        };
        auto put_srv = [&](uint32_t texture, uint32_t entry, bool skip_first_mip) {
            d3d::ShaderResourceViewDesc sd{};
            sd.format = 28u;
            sd.view_dimension = 4u; // TEXTURE2D
            sd.shader_4_component_mapping = 0x1688u;
            sd.raw[0] = skip_first_mip ? 1u : 0u; // MostDetailedMip
            sd.raw[1] = skip_first_mip ? 2u : 3u; // MipLevels
            vtableFn<FnCreateSrv>(dev, slots::ID3D12Device::CreateShaderResourceView)(dev, textures[texture], &sd,
                                                                                      entry_handle(entry));
        };
        for (uint32_t i = 0; i < texture_count; ++i)
        {
            textures.push_back(make_texture(64u << (i % 3u), 3u));
            for (uint32_t k = 0; k < kEntriesPerTexture; ++k)
            {
                put_srv(i, kBufferEntries + i * kEntriesPerTexture + k, false);
            }
        }
        std::vector<d3d::ResourceObj*> targets;
        for (uint32_t i = 0; i < kTargets; ++i)
        {
            targets.push_back(make_texture(512, 1));
        }
        REQUIRE(std::find(textures.begin(), textures.end(), nullptr) == textures.end() &&
                std::find(targets.begin(), targets.end(), nullptr) == targets.end());

        d3d::VkBackend& vk = *dev->vk;
        // The first thread on the graphics queue, the others on the compute queues (two may share one, whose
        // translations then take turns, as the title's do).
        std::vector<d3d::VkQueueState*> queues;
        for (uint32_t t = 0; t < threads; ++t)
        {
            queues.push_back(&vk.acquireQueue(t == 0 ? kCommandListDirect : kCommandListCompute));
        }
        std::atomic<bool> ok{true};
        std::atomic<uint64_t> draws{0};

        // A translation: harvest before the lock, then draws that each take the lock for their sync, uploads and
        // image lookups, recorded into one command buffer submitted at the end.
        auto translate = [&](uint32_t thread, uint32_t index) {
            dev->images->nextSubmission(0);
            dev->images->harvestForTranslation();
            d3d::VkQueueState& queue = *queues[thread];
            std::lock_guard ql(queue.submit_mutex);
            VkCommandBuffer cb = vk.beginCommands(queue);
            if (cb == VK_NULL_HANDLE)
            {
                ok = false;
                return;
            }
            const uint64_t token = dev->bindless->nextSyncToken();
            std::vector<std::function<void()>> completions;
            for (uint32_t d = 0; d < kDrawsPerTranslation; ++d)
            {
                std::vector<std::pair<d3d::VkGuestImage*, bool>> pending;
                std::vector<d3d::VkGuestImage*> uav;
                const d3d::ImageLockSite site(d3d::GpuProfileCpu::image_held_draw);
                std::lock_guard il(dev->images->mutex());
                const auto sr =
                    dev->bindless->syncResourceHeap(heap_va, token, false, pending, uav, completions, nullptr, {});
                if (sr.pool_address == 0)
                {
                    ok = false;
                }
                if (!pending.empty())
                {
                    dev->images->prepareBatch(cb, pending, &completions);
                }
                const d3d::ResourceObj* rt = targets[(thread + d) % kTargets];
                const d3d::ResourceObj* tex = textures[(thread * 7919u + index * 131u + d * 17u) % texture_count];
                d3d::VkImageDesc want = dev->imageDescFromResource(rt->va, rt->desc, nullptr, false);
                dev->images->acquire(want, d3d::ImageRole::target);
                want = dev->imageDescFromResource(tex->va, tex->desc, nullptr, false);
                if (d3d::VkGuestImage* img = dev->images->acquire(want); img && dev->images->needsPrepare(*img, true))
                {
                    dev->images->prepare(cb, *img, true, &completions);
                }
                draws.fetch_add(1, std::memory_order_relaxed);
            }
            vkEndCommandBuffer(cb);
            const uint64_t submitted = vk.submit(queue, std::span(&cb, 1), {}, {},
                                                 [&vk, &queue, cb, after = std::move(completions)]() {
                                                     for (const auto& fn : after)
                                                     {
                                                         fn();
                                                     }
                                                     vk.freeCommands(queue, cb);
                                                 });
            if (submitted == 0)
            {
                ok = false;
            }
            vk.collect(queue);
        };

        auto drain = [&] {
            for (d3d::VkQueueState* q : queues)
            {
                std::lock_guard ql(q->submit_mutex);
                vk.waitValue(*q, q->last_submitted.load(), 10'000'000'000ull);
                vk.collect(*q);
            }
        };
        // Warm up: every slot, image and view made once.
        translate(0, 0);
        drain();
        // The warm-up fills a report window of its own: the next covers the timed frames alone.
        for (uint32_t f = 0; f < frames; ++f)
        {
            d3d::gpuProfilePresent({});
        }

        std::barrier frame_start(static_cast<std::ptrdiff_t>(threads + 1));
        std::barrier frame_end(static_cast<std::ptrdiff_t>(threads + 1));
        std::vector<std::thread> workers;
        for (uint32_t t = 0; t < threads; ++t)
        {
            workers.emplace_back([&, t] {
                for (uint32_t f = 0; f < frames; ++f)
                {
                    frame_start.arrive_and_wait();
                    for (uint32_t i = 0; i < kTranslationsPerFrame; ++i)
                    {
                        translate(t, f * kTranslationsPerFrame + i);
                    }
                    frame_end.arrive_and_wait();
                }
            });
        }

        std::vector<double> frame_ms;
        uint32_t rewrite_cursor = 0;
        uint32_t write_cursor = 0;
        uint32_t retire_cursor = 0;
        const auto t_all = Clock::now();
        for (uint32_t f = 0; f < frames; ++f)
        {
            const auto t_frame = Clock::now();
            // The title's writes for this frame, made before the queues translate it.
            for (uint32_t k = 0; k < kRewrittenEntries; ++k)
            {
                const uint32_t slot = (rewrite_cursor++ * 7u) % (texture_count * kEntriesPerTexture);
                put_srv(slot / kEntriesPerTexture, kBufferEntries + slot, (f + k) % 2u != 0u);
            }
            for (uint32_t k = 0; k < kWrittenTextures; ++k)
            {
                const d3d::ResourceObj* tex = textures[(write_cursor++ * 13u) % texture_count];
                std::memset(reinterpret_cast<void*>(tex->va), static_cast<int>(f & 0xFFu), 4096);
            }
            {
                std::lock_guard il(dev->images->mutex());
                for (uint32_t k = 0; k < kRetiredTextures; ++k)
                {
                    const d3d::ResourceObj* tex = textures[(retire_cursor++ * 29u) % texture_count];
                    dev->images->forget(tex->va, tex->size);
                }
            }
            frame_start.arrive_and_wait();
            frame_end.arrive_and_wait();
            dev->images->nextFrame();
            d3d::gpuProfilePresent({});
            frame_ms.push_back(msSince(t_frame));
        }
        const double all_ms = msSince(t_all);
        for (std::thread& w : workers)
        {
            w.join();
        }
        drain();
        std::sort(frame_ms.begin(), frame_ms.end());
        std::printf("  %u threads x %u translations x %u draws per frame, %u frames; heap of %u entries (%u buffer "
                    "V#s, %u textures x %u entries); per frame %u entries written, %u textures written, %u retired\n",
                    threads, kTranslationsPerFrame, kDrawsPerTranslation, frames, heap_slots, kBufferEntries,
                    texture_count, kEntriesPerTexture, kRewrittenEntries, kWrittenTextures, kRetiredTextures);
        std::printf("  frame %.2f ms mean, %.2f ms median, %.2f ms max; %.0f draws/s\n", all_ms / frames,
                    frame_ms[frame_ms.size() / 2], frame_ms.back(),
                    static_cast<double>(draws.load()) / (all_ms / 1000.0));
        CHECK(ok.load());
        return true;
    }
} // namespace

int main()
{
    const uint32_t threads = envOr("AME_LOCK_BENCH_THREADS", 5);
    const uint32_t frames = envOr("AME_LOCK_BENCH_FRAMES", 40);
    const uint32_t texture_count = envOr("AME_LOCK_BENCH_TEXTURES", 3000);
    // A report every <frames> presents: the warm-up, then the timed frames.
    setenv("AME_GPU_PROFILE", std::to_string(frames).c_str(), 1);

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
    run(static_cast<d3d::Device*>(raw_dev), threads, frames, texture_count);

    ame::xbox::hleShutdown();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] test_d3d12_image_lock_bench: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] d3d12_image_lock_bench\n");
    return 0;
}
