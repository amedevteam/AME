// d3d12_xs device and the objects it creates; guest memory is the source of truth (UMA).

#include "common/config.hpp"
#include "common/hash.hpp"
#include "shader/build_id.hpp"
#include "shader/compiler.hpp"
#include "shader/dxbc.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/frame_dump.hpp"
#include "xbox/d3d12/gpu_profile.hpp"
#include "xbox/d3d12/memory_wait.hpp"
#include "xbox/d3d12/overlay.hpp"
#include "xbox/d3d12/renderdoc.hpp"
#include "xbox/d3d12/aftermath.hpp"
#include "xbox/d3d12/shader_dump.hpp"
#include "xbox/d3d12/texture_layout.hpp"
#include "xbox/hle_modules.hpp"

#include "nt/memory_space.hpp"

#include "platform/host_window.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <thread>

namespace ame::xbox::d3d12
{
    // Result of translating one compute DXBC program (shared by all compute PSOs using the same bytecode or program).
    struct TranslatedCompute
    {
        shader::NativeProgram program{};
        shader::CompiledCompute compiled{};
        uint64_t spirv_hash{0};
        Md5Digest program_key{}; // the compute_program_translations key
        std::vector<uint8_t> bytecode{}; // kept for AME_SHADER_DUMP only
    };

    namespace
    {
        constexpr uint64_t kAllocGranularity = 64 * 1024;

        constexpr uint64_t alignUp(uint64_t v, uint64_t a) noexcept
        {
            return (v + a - 1) / a * a;
        }

        template <class T>
        void logOnce(std::atomic<bool>& flag, const char* fmt, T arg)
        {
            if (!flag.exchange(true))
            {
                AME_LOG_WARN("d3d12_xs", fmt, arg);
            }
        }

        std::mutex g_device_mutex;
        Device* g_device = nullptr;

        const uint64_t* deviceTable();

        // For VkBackend's coarse imports: the MEM_64K_PAGES reservation around `va`, else the run of committed,
        // accessible, non-image pages of one allocation containing it.
        bool guestRegionOf(uint64_t va, VkGuestRegion& out)
        {
            uint64_t base = 0;
            uint64_t size = 0;
            if (xmemPlaceholderRegion(va, base, size))
            {
                out = {base, size, true};
                return true;
            }
            nt::MemorySpace* mem = environment().memory;
            nt::MemoryBasicInformation mbi{};
            // Host-pointer imports of read-only runs fail (the code of modules the loader maps, e.g. ntdll's at
            // 0x180001000), and coverage passes would retry them forever.
            auto usable = [](const nt::MemoryBasicInformation& m) {
                const uint32_t p = m.protect & 0xFF;
                const bool writable = p == nt::kPageReadWrite || p == nt::kPageWriteCopy ||
                                      p == nt::kPageExecuteReadWrite || p == nt::kPageExecuteWriteCopy;
                return m.state == nt::kMemCommit && m.type != nt::kMemImage && writable &&
                       (m.protect & nt::kPageGuard) == 0;
            };
            if (!mem || mem->query(va, mbi) != nt::kStatusSuccess || !usable(mbi))
            {
                return false;
            }
            uint64_t start = mbi.base_address;
            const uint64_t end = mbi.base_address + mbi.region_size;
            // A query describes the run from the queried page onwards, so the start is found by walking the
            // allocation's runs up to `va` (few: the title commits whole blocks).
            uint64_t p = mbi.allocation_base;
            for (int i = 0; i < 64 && p < mbi.base_address; ++i)
            {
                nt::MemoryBasicInformation run{};
                if (mem->query(p, run) != nt::kStatusSuccess || run.region_size == 0)
                {
                    break;
                }
                if (run.base_address + run.region_size > mbi.base_address)
                {
                    start = usable(run) ? run.base_address : mbi.base_address;
                    break;
                }
                p = run.base_address + run.region_size;
            }
            out = {start, end - start, false};
            return true;
        }
    } // namespace

    bool traceCalls() noexcept
    {
        return ame::config().debug.d3d12_trace == D3d12TraceMode::all;
    }

    bool traceCallsArmed() noexcept
    {
        return ame::config().debug.d3d12_trace == D3d12TraceMode::snap &&
               passDumps().armed.load(std::memory_order_relaxed);
    }

    uint32_t objectAddRef(uint32_t& count) noexcept
    {
        return std::atomic_ref<uint32_t>(count).fetch_add(1) + 1;
    }

    uint32_t objectRelease(uint32_t& count) noexcept
    {
        return std::atomic_ref<uint32_t>(count).fetch_sub(1) - 1;
    }

    namespace
    {
        // XALLOC_ATTRIBUTES for D3D GPU memory (xgs12_pc_xs.dll N5): eXALLOCAllocatorId_D3D (128),
        // ObjectType 4 / MemoryType 1 for resources & shader-visible heaps, ObjectType 6 / MemoryType 3 for
        // non-shader-visible descriptor heaps. Resource allocations of 2 MiB and more use 2 MiB pages: GTA 6
        // hooks exactly those (PageSize 2) to carve its presentable render targets out of a fixed 64 MiB block.
        uint64_t d3dAllocAttributes(uint64_t bytes, bool low_4gb, uint32_t object_type, uint32_t memory_type) noexcept
        {
            const bool large = object_type == 4u && bytes >= (2ull << 20) && !low_4gb;
            const uint64_t page_size = large ? 2 : 1;
            const uint64_t alignment_log = large ? 21 : 16;
            return uint64_t(object_type & 0x3FFFu) | (page_size << 14) | (128ull << 16) | (alignment_log << 24) |
                   (uint64_t(memory_type & 0xFu) << 29) | (uint64_t(low_4gb) << 33);
        }
    } // namespace

    void Device::drainDeferredGuestFrees(bool force) noexcept
    {
        std::vector<DeferredGuestFree> ready;
        {
            std::lock_guard lock(deferred_free_mutex);
            if (deferred_guest_frees.empty())
            {
                return;
            }
            if (force || !vk)
            {
                ready.swap(deferred_guest_frees);
            }
            else
            {
                auto it = deferred_guest_frees.begin();
                while (it != deferred_guest_frees.end())
                {
                    if (vk->marksPassed(it->marks))
                    {
                        ready.push_back(std::move(*it));
                        it = deferred_guest_frees.erase(it);
                    }
                    else
                    {
                        ++it;
                    }
                }
            }
        }
        for (const DeferredGuestFree& f : ready)
        {
            xmemFree(f.ptr, f.attrs);
        }
    }

    void* guestAlloc(uint64_t size, bool low_4gb, uint32_t object_type, uint32_t memory_type) noexcept
    {
        if (g_device)
        {
            g_device->drainDeferredGuestFrees();
        }
        // Through XMemAlloc: titles hook D3D allocations to hand out memory they reserved themselves (GTA 6 does
        // this for descriptor heaps and checks that the heap starts at its address).
        const uint64_t bytes = alignUp(std::max<uint64_t>(size, 1), kAllocGranularity);
        return xmemAlloc(bytes, d3dAllocAttributes(bytes, low_4gb, object_type, memory_type));
    }

    void guestFree(void* p, uint64_t size, bool low_4gb, uint32_t object_type, uint32_t memory_type) noexcept
    {
        if (!p)
        {
            return;
        }
        const uint64_t bytes = alignUp(std::max<uint64_t>(size, 1), kAllocGranularity);
        const uint64_t attrs = d3dAllocAttributes(bytes, low_4gb, object_type, memory_type);
        if (g_device && g_device->bindless)
        {
            g_device->bindless->onResourceDestroyed(reinterpret_cast<uint64_t>(p), bytes);
        }
        if (g_device && g_device->vk)
        {
            g_device->vk->forget(reinterpret_cast<uint64_t>(p), bytes);
            // Defer the host XMemFree until in-flight GPU submissions pass current queue marks so userptr BOs
            // never lose their GPUVM PTEs mid-frame (drained on guest threads because XMemFree invokes guest hooks).
            std::vector<uint64_t> marks = g_device->vk->queueMarks();
            if (!g_device->vk->marksPassed(marks))
            {
                {
                    std::lock_guard lock(g_device->deferred_free_mutex);
                    g_device->deferred_guest_frees.push_back({std::move(marks), p, attrs});
                }
                g_device->drainDeferredGuestFrees();
                return;
            }
            g_device->drainDeferredGuestFrees();
        }
        xmemFree(p, attrs);
    }

    void deviceGetDevice(Device* dev, const Guid* iid, void** out) noexcept
    {
        if (out)
        {
            *out = nullptr;
            if (dev)
            {
                objQueryInterface(dev, iid, out);
            }
        }
    }

    // Word1: BASE_ADDRESS_HI[15:0] STRIDE[29:16]. Word2: NUM_RECORDS. Word3: DST_SEL_XYZW[11:0] FORMAT[18:12]
    // RESOURCE_LEVEL[24] OOB_SELECT[29:28]. OOB_SELECT 3 (raw) counts NUM_RECORDS in bytes.
    BufferDescriptor decodeBufferDescriptor(const uint32_t* d) noexcept
    {
        BufferDescriptor out{};
        out.va = d[0] | (static_cast<uint64_t>(d[1] & 0xFFFFu) << 32);
        out.stride = (d[1] >> 16) & 0x3FFFu;
        out.format = (d[3] >> 12) & 0x7Fu;
        const uint32_t oob = (d[3] >> 28) & 3u;
        out.bytes = (out.stride == 0 || oob == 3) ? d[2] : static_cast<uint64_t>(d[2]) * out.stride;
        return out;
    }

    uint32_t boundNumRecords(const uint32_t* d, uint64_t bytes) noexcept
    {
        const uint32_t stride = (d[1] >> 16) & 0x3FFFu;
        const bool raw = stride == 0u || ((d[3] >> 28) & 3u) == 3u;
        return static_cast<uint32_t>(std::min<uint64_t>(d[2], raw ? bytes : bytes / stride));
    }

    void encodeBufferDescriptor(uint32_t* d, uint64_t va, uint32_t num_records, uint32_t stride, uint32_t format,
                                  bool raw) noexcept
    {
        constexpr uint32_t kDstSelXyzw = 4u | (5u << 3) | (6u << 6) | (7u << 9);
        const uint32_t oob = (raw || stride == 0u) ? 3u : 1u;
        d[0] = static_cast<uint32_t>(va);
        d[1] = static_cast<uint32_t>(va >> 32) & 0xFFFFu;
        d[1] |= (stride & 0x3FFFu) << 16;
        d[2] = num_records;
        d[3] = kDstSelXyzw | ((format & 0x7Fu) << 12) | (1u << 24) | (oob << 28);
    }

    VkFormat vkFormatFromGfx10(uint32_t fmt) noexcept
    {
        // GFX10_FORMAT values (Mesa src/amd/registers/gfx10-rsrc.json).
        switch (fmt)
        {
        case 1: return VK_FORMAT_R8_UNORM;
        case 2: return VK_FORMAT_R8_SNORM;
        case 5: return VK_FORMAT_R8_UINT;
        case 6: return VK_FORMAT_R8_SINT;
        case 7: return VK_FORMAT_R16_UNORM;
        case 8: return VK_FORMAT_R16_SNORM;
        case 11: return VK_FORMAT_R16_UINT;
        case 12: return VK_FORMAT_R16_SINT;
        case 13: return VK_FORMAT_R16_SFLOAT;
        case 14: return VK_FORMAT_R8G8_UNORM;
        case 15: return VK_FORMAT_R8G8_SNORM;
        case 18: return VK_FORMAT_R8G8_UINT;
        case 19: return VK_FORMAT_R8G8_SINT;
        case 20: return VK_FORMAT_R32_UINT;
        case 21: return VK_FORMAT_R32_SINT;
        case 22: return VK_FORMAT_R32_SFLOAT;
        case 23: return VK_FORMAT_R16G16_UNORM;
        case 24: return VK_FORMAT_R16G16_SNORM;
        case 27: return VK_FORMAT_R16G16_UINT;
        case 28: return VK_FORMAT_R16G16_SINT;
        case 29: return VK_FORMAT_R16G16_SFLOAT;
        case 36: return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        case 50: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        case 54: return VK_FORMAT_A2B10G10R10_UINT_PACK32;
        case 56: return VK_FORMAT_R8G8B8A8_UNORM;
        case 57: return VK_FORMAT_R8G8B8A8_SNORM;
        case 60: return VK_FORMAT_R8G8B8A8_UINT;
        case 61: return VK_FORMAT_R8G8B8A8_SINT;
        case 62: return VK_FORMAT_R32G32_UINT;
        case 63: return VK_FORMAT_R32G32_SINT;
        case 64: return VK_FORMAT_R32G32_SFLOAT;
        case 65: return VK_FORMAT_R16G16B16A16_UNORM;
        case 66: return VK_FORMAT_R16G16B16A16_SNORM;
        case 69: return VK_FORMAT_R16G16B16A16_UINT;
        case 70: return VK_FORMAT_R16G16B16A16_SINT;
        case 71: return VK_FORMAT_R16G16B16A16_SFLOAT;
        case 72: return VK_FORMAT_R32G32B32_UINT;
        case 73: return VK_FORMAT_R32G32B32_SINT;
        case 74: return VK_FORMAT_R32G32B32_SFLOAT;
        case 75: return VK_FORMAT_R32G32B32A32_UINT;
        case 76: return VK_FORMAT_R32G32B32A32_SINT;
        case 77: return VK_FORMAT_R32G32B32A32_SFLOAT;
        default: return VK_FORMAT_UNDEFINED;
        }
    }

    uint32_t gfx10FormatFromDxgi(uint32_t dxgi) noexcept
    {
        switch (dxgi)
        {
        case 2: return 77;  // R32G32B32A32_FLOAT
        case 3: return 75;  // _UINT
        case 4: return 76;  // _SINT
        case 6: return 74;  // R32G32B32_FLOAT
        case 7: return 72;
        case 8: return 73;
        case 10: return 71; // R16G16B16A16_FLOAT
        case 11: return 65;
        case 12: return 69;
        case 13: return 66;
        case 14: return 70;
        case 16: return 64; // R32G32_FLOAT
        case 17: return 62;
        case 18: return 63;
        case 24: return 50; // R10G10B10A2_UNORM
        case 25: return 54;
        case 26: return 36; // R11G11B10_FLOAT
        case 28: return 56; // R8G8B8A8_UNORM
        case 30: return 60;
        case 31: return 57;
        case 32: return 61;
        case 34: return 29; // R16G16_FLOAT
        case 35: return 23;
        case 36: return 27;
        case 37: return 24;
        case 38: return 28;
        case 41: return 22; // R32_FLOAT
        case 42: return 20;
        case 43: return 21;
        case 49: return 14; // R8G8_UNORM
        case 50: return 18;
        case 51: return 15;
        case 52: return 19;
        case 54: return 13; // R16_FLOAT
        case 56: return 7;
        case 57: return 11;
        case 58: return 8;
        case 59: return 12;
        case 61: return 1;  // R8_UNORM
        case 62: return 5;
        case 63: return 2;
        case 64: return 6;
        default: return 0;
        }
    }

    uint32_t dxgiFormatBytes(uint32_t dxgi) noexcept
    {
        if (dxgi >= 1 && dxgi <= 4) return 16;
        if (dxgi >= 5 && dxgi <= 8) return 12;
        if (dxgi >= 9 && dxgi <= 22) return 8;
        if (dxgi >= 23 && dxgi <= 47) return 4;
        if (dxgi >= 48 && dxgi <= 59) return 2;
        if (dxgi >= 60 && dxgi <= 65) return 1;
        if (dxgi >= 70 && dxgi <= 84) return (dxgi <= 72 || (dxgi >= 79 && dxgi <= 81)) ? 8 : 16; // BC blocks
        if (dxgi >= 87 && dxgi <= 93) return 4;
        if (dxgi >= 94 && dxgi <= 99) return 16; // BC6H/BC7
        if (dxgi == 85 || dxgi == 86 || dxgi == 115) return 2;
        if (dxgi >= 118 && dxgi <= 120) return 2; // D16_UNORM_S8_UINT / R16_UNORM_X8_TYPELESS / X16_TYPELESS_G8_UINT
        return 4;
    }

    VkDescriptorType vkDescriptorType(shader::ResourceKind k) noexcept
    {
        switch (k)
        {
        case shader::ResourceKind::storage_image: return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        case shader::ResourceKind::sampled_image: return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        case shader::ResourceKind::sampler: return VK_DESCRIPTOR_TYPE_SAMPLER;
        case shader::ResourceKind::uniform_texel_buffer: return VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
        case shader::ResourceKind::storage_texel_buffer: return VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        default: return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
    }

    uint64_t* Device::allocateFenceSlot()
    {
        constexpr uint32_t kSlotsPerPage = kAllocGranularity / sizeof(uint64_t);
        {
            std::lock_guard lock(mutex);
            if (!fence_pages.empty() && fence_slots_used < kSlotsPerPage)
            {
                return fence_pages.back() + fence_slots_used++;
            }
        }
        // guestAlloc runs the title's XMem hooks, so the new page is allocated outside dev.mutex.
        auto* page = static_cast<uint64_t*>(guestAlloc(kAllocGranularity, true));
        if (!page)
        {
            return nullptr;
        }
        uint64_t* slot = nullptr;
        {
            std::lock_guard lock(mutex);
            if (!fence_pages.empty() && fence_slots_used < kSlotsPerPage)
            {
                // Another thread added a page meanwhile: use its slots and give ours back.
                slot = fence_pages.back() + fence_slots_used++;
            }
            else
            {
                fence_pages.push_back(page);
                fence_slots_used = 1;
                return page;
            }
        }
        guestFree(page, kAllocGranularity, true);
        return slot;
    }

    std::unique_ptr<Device::SpillChunk> Device::acquireSpillChunk(uint64_t min_bytes)
    {
        const uint64_t need = alignUp(std::max<uint64_t>(min_bytes, kAllocGranularity), kAllocGranularity);
        {
            std::lock_guard lock(spill_mutex);
            for (auto it = spill_free.begin(); it != spill_free.end(); ++it)
            {
                if ((*it)->size >= need)
                {
                    auto chunk = std::move(*it);
                    spill_free.erase(it);
                    chunk->used = 0;
                    return chunk;
                }
            }
        }
        // Allocate via xmemAllocDefault outside dev.mutex / spill_mutex: Translation::dispatch() can run on a
        // host command-queue executor thread with no guest TEB, so spill chunks must never invoke title XMem hooks
        // (R12). Prefer low_4gb so the spill VA fits within the 40-bit mask emitted by title compute shaders.
        bool low_4gb = true;
        uint64_t attrs = d3dAllocAttributes(need, true, 4u, 1u);
        auto* base = static_cast<uint8_t*>(xmemAllocDefault(need, attrs));
        if (!base)
        {
            low_4gb = false;
            attrs = d3dAllocAttributes(need, false, 4u, 1u);
            base = static_cast<uint8_t*>(xmemAllocDefault(need, attrs));
        }
        if (!base)
        {
            return nullptr;
        }
        std::memset(base, 0, need);
        {
            std::lock_guard lock(mutex);
            buffers[reinterpret_cast<uint64_t>(base)] = {need, false};
            ++memory_generation;
        }
        auto chunk = std::make_unique<SpillChunk>();
        chunk->base = base;
        chunk->size = need;
        chunk->used = 0;
        chunk->low_4gb = low_4gb;
        return chunk;
    }

    void Device::releaseSpillChunks(std::vector<std::unique_ptr<SpillChunk>> chunks)
    {
        constexpr size_t kMaxFreeSpillChunks = 64u;
        for (auto& c : chunks)
        {
            if (c && c->used != 0)
            {
                std::memset(c->base, 0, c->used);
                c->used = 0;
            }
        }
        std::vector<std::unique_ptr<SpillChunk>> excess;
        {
            std::lock_guard lock(spill_mutex);
            for (auto& c : chunks)
            {
                if (!c)
                {
                    continue;
                }
                if (spill_free.size() < kMaxFreeSpillChunks)
                {
                    spill_free.push_back(std::move(c));
                }
                else
                {
                    excess.push_back(std::move(c));
                }
            }
        }
        for (const auto& c : excess)
        {
            const uint64_t va = reinterpret_cast<uint64_t>(c->base);
            const uint64_t size = c->size;
            const uint64_t attrs = d3dAllocAttributes(size, c->low_4gb, 4u, 1u);
            void* ptr = c->base;
            {
                std::lock_guard lock(mutex);
                buffers.erase(va);
                ++memory_generation;
            }
            if (vk)
            {
                vk->forget(va, size);
                vk->retireAfterQueues([ptr, attrs]() { xmemFreeDefault(ptr, attrs); });
            }
            else
            {
                xmemFreeDefault(ptr, attrs);
            }
        }
    }

    bool Device::isKnownTexture(uint64_t va)
    {
        if (!va)
        {
            return false;
        }
        std::lock_guard lock(mutex);
        return textures.find(va) != textures.end();
    }

    bool Device::isGpuAddressMapped(uint64_t va, uint64_t size)
    {
        if (va < 0x10000u || size == 0u || va > UINT64_MAX - size)
        {
            return false;
        }
        if (xmemRangeMapped(va, size))
        {
            return true;
        }
        const uint64_t end = va + size;
        std::lock_guard lock(mutex);
        if (auto it = buffers.upper_bound(va); it != buffers.begin())
        {
            --it;
            if (end <= it->first + it->second.size)
            {
                return true;
            }
        }
        for (const auto& [base, len] : descriptor_heaps)
        {
            if (va >= base && end <= base + len)
            {
                return true;
            }
        }
        return false;
    }

    uint64_t Device::mappedPrefix(uint64_t va, uint64_t size)
    {
        if (isGpuAddressMapped(va, size))
        {
            return size;
        }
        // Mapped spans are page-granular: search the page-aligned end of the mapped prefix.
        constexpr uint64_t kPage = 4096u;
        const uint64_t first_end = std::min(size, kPage - (va & (kPage - 1u)));
        if (!isGpuAddressMapped(va, first_end))
        {
            return 0u;
        }
        uint64_t lo = 0u; // pages past the first known mapped
        uint64_t hi = (size - first_end) / kPage; // pages past the first possibly mapped
        while (lo < hi)
        {
            const uint64_t mid = lo + (hi - lo + 1u) / 2u;
            if (isGpuAddressMapped(va, first_end + mid * kPage))
            {
                lo = mid;
            }
            else
            {
                hi = mid - 1u;
            }
        }
        return first_end + lo * kPage;
    }

    uint64_t Device::bufferTailAt(uint64_t va)
    {
        uint64_t base = 0;
        uint64_t size = 0;
        return bufferRangeAt(va, base, size) ? base + size - va : 0u;
    }

    bool Device::bufferRangeAt(uint64_t va, uint64_t& base, uint64_t& size)
    {
        if (!va)
        {
            return false;
        }
        std::lock_guard lock(mutex);
        if (auto it = buffers.upper_bound(va); it != buffers.begin())
        {
            --it;
            if (va < it->first + it->second.size)
            {
                base = it->first;
                size = it->second.size;
                return true;
            }
        }
        return false;
    }

    uint64_t Device::memoryGeneration() noexcept
    {
        return memory_generation.load(std::memory_order_acquire);
    }

    uint64_t Device::bufferSubrangesOverlapping(uint64_t va, uint64_t size,
                                                std::vector<std::pair<uint64_t, uint64_t>>& out)
    {
        out.clear();
        if (!va || !size)
        {
            std::lock_guard lock(mutex);
            return memory_generation;
        }
        const uint64_t end = va > UINT64_MAX - size ? UINT64_MAX : va + size;
        std::lock_guard lock(mutex);
        for (const auto& [b_va, r] : buffers)
        {
            if (b_va >= end)
            {
                break;
            }
            const uint64_t b_end = b_va > UINT64_MAX - r.size ? UINT64_MAX : b_va + r.size;
            if (b_end <= va)
            {
                continue;
            }
            const uint64_t lo = std::max(va, b_va);
            const uint64_t hi = std::min(end, b_end);
            if (!out.empty() && lo <= out.back().second)
            {
                out.back().second = std::max(out.back().second, hi);
            }
            else
            {
                out.emplace_back(lo, hi);
            }
        }
        return memory_generation;
    }

    VkImageDesc Device::imageDescFromResource(uint64_t va, const ResourceDesc& r, const TextureDescriptor* t,
                                              bool use_cached_layout_only)
    {
        VkImageDesc d{};
        d.va = va;
        const DxgiFormatInfo& f = dxgiFormat(r.format);
        const bool depth = (r.flags & kResourceFlagAllowDepthStencil) != 0;
        d.format = depth ? depthFormatFor(r.format) : f.vk;
        if ((d.format == VK_FORMAT_UNDEFINED || !use_cached_layout_only) && t)
        {
            d.format = textureViewFormat(*t);
        }
        if (d.format == VK_FORMAT_UNDEFINED)
        {
            d.format = f.vk;
        }
        d.type = r.dimension == kResourceDimensionTexture3D   ? VK_IMAGE_TYPE_3D
                 : r.dimension == kResourceDimensionTexture1D ? VK_IMAGE_TYPE_1D
                                                              : VK_IMAGE_TYPE_2D;
        d.width = static_cast<uint32_t>(std::max<uint64_t>(1, r.width));
        d.height = d.type == VK_IMAGE_TYPE_1D ? 1u : std::max(1u, r.height);
        d.depth = d.type == VK_IMAGE_TYPE_3D ? std::max<uint32_t>(1, r.depth_or_array_size) : 1u;
        d.layers = d.type == VK_IMAGE_TYPE_3D ? 1u : std::max<uint32_t>(1, r.depth_or_array_size);
        d.samples = static_cast<VkSampleCountFlagBits>(std::clamp<uint32_t>(r.sample.count, 1, 16));
        const uint32_t max_m = maxMipLevels(d.width, d.height, d.depth);
        d.mips = d.samples != VK_SAMPLE_COUNT_1_BIT ? 1u : std::clamp<uint32_t>(r.mip_levels, 1u, max_m);
        d.block_compressed = (f.flags & kFormatBlockCompressed) != 0;
        const bool valid_tsharp_layout = !t || isValidSwizzleMode(t->sw_mode);
        d.layout = use_cached_layout_only ? findTextureLayout(r)
                                          : (r.format && valid_tsharp_layout ? textureLayoutOf(r) : nullptr);
        d.texel_bytes = f.bytes ? f.bytes : (d.layout && d.layout->bytes_per_element ? d.layout->bytes_per_element : 4u);
        d.tsharp_sw_mode = t ? t->sw_mode : 0u;
        d.resource_format = r.format;
        d.resource_layout = r.layout;
        d.writable = (r.flags & (kResourceFlagAllowRenderTarget | kResourceFlagAllowUnorderedAccess)) != 0;
        return d;
    }

    VkImageDesc Device::lookupTextureForBindless(uint64_t va, const TextureDescriptor& t, bool& known_out,
                                                 bool& allow_uav_out)
    {
        ResourceDesc r{};
        known_out = false;
        allow_uav_out = false;
        {
            std::lock_guard lock(mutex);
            if (auto it = textures.find(va); it != textures.end())
            {
                r = it->second;
                known_out = true;
                allow_uav_out = (r.flags & kResourceFlagAllowUnorderedAccess) != 0;
            }
        }
        if (!known_out)
        {
            r = tsharpResourceDesc(t);
        }
        return imageDescFromResource(va, r, &t, known_out);
    }

    VkImageDesc Device::imageDescAt(uint64_t va, const TextureDescriptor* t)
    {
        ResourceDesc r{};
        bool known = false;
        {
            std::lock_guard lock(mutex);
            if (auto it = textures.find(va); it != textures.end())
            {
                r = it->second;
                known = true;
            }
        }
        if (!known && t)
        {
            // A T# the title built itself (or one over memory no resource describes): its own shape, laid out by
            // XG in the T#'s swizzle mode.
            r = tsharpResourceDesc(*t);
        }
        else if (!known)
        {
            VkImageDesc d{};
            d.va = va;
            return d;
        }
        return imageDescFromResource(va, r, t, known);
    }

    bool Device::lookupSamplerBorderColor(uint64_t descriptor_addr, uint32_t border_index, std::array<float, 4>& out)
    {
        if (!descriptor_addr)
        {
            return false;
        }
        uint64_t entry_va = 0;
        {
            std::lock_guard lock(mutex);
            for (const SamplerHeapInfo& sh : sampler_heaps)
            {
                const uint64_t end = sh.base + uint64_t(sh.count) * kSamplerDescriptorBytes;
                if (descriptor_addr >= sh.base && descriptor_addr < end && border_index < sh.count)
                {
                    entry_va = sh.border_table + uint64_t(border_index) * 16u;
                    break;
                }
            }
        }
        if (!entry_va)
        {
            return false;
        }
        std::memcpy(out.data(), reinterpret_cast<const void*>(entry_va), sizeof(out));
        return true;
    }

    void Device::writeSamplerBorderColor(uint64_t descriptor_addr, const float color[4], uint32_t* dwords)
    {
        if (!descriptor_addr || !color || !dwords)
        {
            return;
        }
        // Built-in border colors (transparent black, opaque black, opaque white) do not need a table slot.
        const bool is_builtin =
            (color[0] == 0.0f && color[1] == 0.0f && color[2] == 0.0f && (color[3] == 0.0f || color[3] == 1.0f)) ||
            (color[0] == 1.0f && color[1] == 1.0f && color[2] == 1.0f && color[3] == 1.0f);
        if (is_builtin)
        {
            return;
        }
        uint64_t entry_va = 0;
        uint32_t slot = 0;
        {
            std::lock_guard lock(mutex);
            for (const SamplerHeapInfo& sh : sampler_heaps)
            {
                const uint64_t end = sh.base + uint64_t(sh.count) * kSamplerDescriptorBytes;
                if (descriptor_addr >= sh.base && descriptor_addr < end)
                {
                    slot = static_cast<uint32_t>((descriptor_addr - sh.base) / kSamplerDescriptorBytes);
                    if (slot < sh.count)
                    {
                        entry_va = sh.border_table + uint64_t(slot) * 16u;
                    }
                    break;
                }
            }
        }
        if (!entry_va)
        {
            return;
        }
        std::memcpy(reinterpret_cast<void*>(entry_va), color, 16u);
        dwords[3] = (3u << 30) | (slot & 0xFFFu);
    }

    void Device::copySamplerBorderColor(uint64_t dst_addr, uint64_t src_addr)
    {
        if (!dst_addr || !src_addr)
        {
            return;
        }
        auto* dst_w = reinterpret_cast<uint32_t*>(dst_addr);
        if ((dst_w[3] >> 30) != 3u)
        {
            return;
        }
        std::array<float, 4> color{};
        if (lookupSamplerBorderColor(src_addr, dst_w[3] & 0xFFFu, color))
        {
            writeSamplerBorderColor(dst_addr, color.data(), dst_w);
        }
    }

    DescriptorHeapObj::~DescriptorHeapObj()
    {
        if (dev)
        {
            if (dev->bindless)
            {
                dev->bindless->unregisterHeap(*this);
            }
            std::lock_guard lock(dev->mutex);
            std::erase_if(dev->descriptor_heaps,
                          [&](const auto& r) { return r.first == reinterpret_cast<uint64_t>(base); });
            std::erase_if(dev->sampler_heaps,
                          [&](const auto& s) { return s.base == reinterpret_cast<uint64_t>(base); });
            ++dev->memory_generation;
        }
        const bool visible = (desc.flags & kDescriptorHeapFlagShaderVisible) != 0;
        guestFree(base, bytes, visible, visible ? 4u : 6u, visible ? 1u : 3u);
    }

    HeapObj::~HeapObj()
    {
        if (dev && dev->images && base && desc.size_in_bytes > 0)
        {
            std::lock_guard il(dev->images->mutex());
            dev->images->forget(reinterpret_cast<uint64_t>(base), desc.size_in_bytes);
        }
        guestFree(base, desc.size_in_bytes);
    }

    ResourceObj::~ResourceObj()
    {
        if (dev && desc.dimension == kResourceDimensionBuffer && va)
        {
            std::lock_guard lock(dev->mutex);
            if (auto it = dev->buffers.find(va); it != dev->buffers.end() && it->second.size == std::max<uint64_t>(size, 1))
            {
                dev->buffers.erase(it);
                ++dev->memory_generation;
            }
        }
        if (dev && desc.dimension != kResourceDimensionBuffer && va)
        {
            // Erase from `textures` BEFORE invalidating bindless slots so a concurrent draw cannot re-acquire
            // the dying resource's ResourceDesc (R7).
            {
                std::lock_guard lock(dev->mutex);
                if (auto it = dev->textures.find(va);
                    it != dev->textures.end() && std::memcmp(&it->second, &desc, sizeof(desc)) == 0)
                {
                    dev->textures.erase(it);
                }
            }
        }
        if (dev && dev->bindless && va)
        {
            dev->bindless->onResourceDestroyed(va, std::max<uint64_t>(size, 1));
        }
        if (dev && desc.dimension != kResourceDimensionBuffer && va)
        {
            // Not under dev->mutex: command execution takes the image cache lock first and the device lock inside
            // it (descriptor table checks), so holding both here the other way round deadlocked the render thread
            // against a thread releasing textures (the story-load stall).
            if (dev->images)
            {
                std::lock_guard il(dev->images->mutex());
                dev->images->forget(va, std::max<uint64_t>(size, 1));
            }
        }
        if (owns_memory)
        {
            guestFree(reinterpret_cast<void*>(va), size);
        }
        else if (heap)
        {
            objRelease(heap);
        }
        else if (dev && dev->vk)
        {
            // CreatePlacedResourceX: the title owns the memory and it stays allocated, so only imports made for
            // this resource alone go; shared windows and page-following views stay.
            dev->vk->forget(va, size, VkBackend::Forget::contained);
        }
    }

    void prioritizePipelineCompiles(Device& dev, const PipelineStateObj& pso)
    {
        if (pso.compute_shader)
        {
            dev.vk->prioritizeCompile(pso.compute_shader->async);
        }
        if (pso.graphics)
        {
            for (const auto& sh : pso.graphics->shaders)
            {
                dev.vk->prioritizeCompile(sh->async);
            }
            for (const auto& sh : {pso.graphics->rect_vs, pso.graphics->rect_gs})
            {
                if (sh)
                {
                    dev.vk->prioritizeCompile(sh->async);
                }
            }
        }
    }

    ComputeShaderObject::~ComputeShaderObject()
    {
        if (async)
        {
            bool dropped = false;
            shader = async->take(&dropped);
            if (dropped)
            {
                psoCompileEnd(false); // the job that would have reported it never runs
            }
        }
        if (vk && shader != VK_NULL_HANDLE)
        {
            // W5: never call vkDeviceWaitIdle in Release; retire once all current/recording queue marks pass.
            VkBackend* backend = vk;
            VkShaderEXT sh = shader;
            backend->retireAfterQueues([backend, sh] { backend->destroyShader(sh); });
        }
    }

    PipelineStateObj::~PipelineStateObj()
    {
        // Shader objects may still be in use by submitted work (ComputeShaderObject waits); the layouts are
        // shared and live as long as the device.
        compute_shader.reset();
        if (root_signature)
        {
            objRelease(root_signature);
        }
    }

    const uint64_t* pipelineStateTable() noexcept
    {
        static const FunctionTable<slots::ID3D12PipelineState> table = [] {
            FunctionTable<slots::ID3D12PipelineState> t;
            addObjectMethods<PipelineStateObj>(t);
            return t;
        }();
        return reinterpret_cast<const uint64_t*>(table.address());
    }

    QueryHeapObj::~QueryHeapObj()
    {
        if (dev && dev->vk && (pool != VK_NULL_HANDLE || results != VK_NULL_HANDLE))
        {
            // W5: defer destruction until in-flight queues pass current marks instead of blocking in Release.
            VkBackend* backend = dev->vk.get();
            backend->retireAfterQueues([backend, qp = pool, buffer = results, memory = results_memory] {
                vkDestroyQueryPool(backend->device(), qp, nullptr);
                vkDestroyBuffer(backend->device(), buffer, nullptr);
                backend->freeMemory(memory);
            });
        }
    }

    void CommandAllocatorObj::reclaimRetiredBlocksLocked()
    {
        if (!dev || !dev->vk || retired_blocks.empty())
        {
            return;
        }

        std::erase_if(retired_blocks, [&](RetiredBlockSet& rs) {
            if (!dev->vk->marksPassed(rs.marks))
            {
                return false;
            }
            free_blocks.insert(free_blocks.end(), rs.blocks.begin(), rs.blocks.end());
            return true;
        });
    }

    void* CommandAllocatorObj::allocate(uint64_t size, uint64_t alignment)
    {
        // Blocks start on a 64 KiB allocation boundary, so offsets aligned here are aligned addresses.
        alignment = std::max<uint64_t>(alignment, 16);
        if ((alignment & (alignment - 1)) != 0 || alignment > kAllocGranularity)
        {
            return nullptr;
        }

        size = std::max<uint64_t>(size, 1);

        {
            std::lock_guard lock(arena_mutex);

            for (; current < blocks.size(); ++current, used = 0)
            {
                const uint64_t at = alignUp(used, alignment);
                if (at + size <= blocks[current].size)
                {
                    used = at + size;
                    return blocks[current].base + at;
                }
            }

            // Reclaim any retired block sets whose GPU queue marks have passed before allocating fresh guest blocks.
            reclaimRetiredBlocksLocked();

            for (auto it = free_blocks.begin(); it != free_blocks.end(); ++it)
            {
                if (it->size >= size)
                {
                    const Block b = *it;
                    free_blocks.erase(it);
                    blocks.push_back(b);
                    current = blocks.size() - 1;
                    used = size;
                    return b.base;
                }
            }
        }

        // Allocate outside arena_mutex: guestAlloc() invokes guest XMem hooks and drains deferred frees.
        constexpr uint64_t kBlockBytes = 1ull << 20;
        const uint64_t bytes = alignUp(std::max(size, kBlockBytes), kAllocGranularity);
        auto* base = static_cast<uint8_t*>(guestAlloc(bytes));
        if (!base)
        {
            return nullptr;
        }

        std::lock_guard lock(arena_mutex);
        blocks.push_back({base, bytes});
        current = blocks.size() - 1;
        used = size;
        return base;
    }

    void CommandAllocatorObj::resetArena()
    {
        std::lock_guard lock(arena_mutex);

        if (dev && dev->vk && !blocks.empty())
        {
            std::vector<uint64_t> marks = dev->vk->queueMarks();
            if (!dev->vk->marksPassed(marks))
            {
                // Keep active AllocateFromCommandAllocatorX blocks untouched until in-flight GPU work finishes.
                retired_blocks.push_back({std::move(marks), std::move(blocks)});
            }
            else
            {
                free_blocks.insert(free_blocks.end(), blocks.begin(), blocks.end());
            }
            blocks.clear();
            reclaimRetiredBlocksLocked();
        }

        current = 0;
        used = 0;
    }

    CommandAllocatorObj::~CommandAllocatorObj()
    {
        for (const Block& b : blocks)
        {
            guestFree(b.base, b.size);
        }
        for (const Block& b : free_blocks)
        {
            guestFree(b.base, b.size);
        }
        for (const RetiredBlockSet& rs : retired_blocks)
        {
            for (const Block& b : rs.blocks)
            {
                guestFree(b.base, b.size);
            }
        }
    }

    namespace
    {
        void AME_WINABI dheap_get_desc(DescriptorHeapObj* self, DescriptorHeapDesc* out)
        {
            if (out)
            {
                *out = self->desc;
            }
        }

        CpuDescriptorHandle AME_WINABI dheap_cpu_start(DescriptorHeapObj* self)
        {
            return {reinterpret_cast<uint64_t>(self->base)};
        }

        GpuDescriptorHandle AME_WINABI dheap_gpu_start(DescriptorHeapObj* self)
        {
            const bool visible = (self->desc.flags & kDescriptorHeapFlagShaderVisible) != 0;
            return {visible ? reinterpret_cast<uint64_t>(self->base) : 0};
        }

        uint64_t AME_WINABI dheap_get_sampler_border_color_table_x(DescriptorHeapObj* self)
        {
            // xgs12_pc_xs.dll D3d12DescriptorHeap_GetSamplerBorderColorTableX (0x18005d280): returns table VA >> 8.
            if (self->desc.type == kDescriptorHeapTypeSampler && self->base && self->border_table_offset)
            {
                return (reinterpret_cast<uint64_t>(self->base) + self->border_table_offset) >> 8;
            }
            return 0;
        }

        const uint64_t* descriptorHeapTable()
        {
            static const FunctionTable<slots::ID3D12DescriptorHeap> table = [] {
                FunctionTable<slots::ID3D12DescriptorHeap> t;
                addObjectMethods<DescriptorHeapObj>(t);
                t.impl<slots::ID3D12DescriptorHeap::GetDesc, &dheap_get_desc>();
                t.impl<slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart, &dheap_cpu_start>();
                t.impl<slots::ID3D12DescriptorHeap::GetGPUDescriptorHandleForHeapStart, &dheap_gpu_start>();
                t.impl<slots::ID3D12DescriptorHeap::GetSamplerBorderColorTableX,
                       &dheap_get_sampler_border_color_table_x>();
                return t;
            }();
            return reinterpret_cast<const uint64_t*>(table.address());
        }

        void AME_WINABI heap_get_desc(HeapObj* self, HeapDesc* out)
        {
            if (out)
            {
                *out = self->desc;
            }
        }

        const uint64_t* heapTable()
        {
            static const FunctionTable<slots::ID3D12Heap1> table = [] {
                FunctionTable<slots::ID3D12Heap1> t;
                addObjectMethods<HeapObj>(t);
                t.impl<slots::ID3D12Heap::GetDesc, &heap_get_desc>();
                return t;
            }();
            return reinterpret_cast<const uint64_t*>(table.address());
        }

        Hresult AME_WINABI resource_map(ResourceObj* self, uint32_t subresource, const Range* /*read*/, void** out)
        {
            // UMA: every heap type is CPU-addressable at the resource's VA.
            if (subresource != 0 && self->desc.dimension == kResourceDimensionBuffer)
            {
                return kHrInvalidArg;
            }
            if (out)
            {
                *out = reinterpret_cast<void*>(self->va);
            }
            return kHrOk;
        }

        void AME_WINABI resource_unmap(ResourceObj* /*self*/, uint32_t /*subresource*/, const Range* /*written*/)
        {
        }

        void AME_WINABI resource_get_desc(ResourceObj* self, ResourceDesc* out)
        {
            if (out)
            {
                *out = self->desc;
            }
        }

        GpuVa AME_WINABI resource_get_gpu_va(ResourceObj* self)
        {
            return self->va;
        }

        Hresult AME_WINABI resource_get_heap_properties(ResourceObj* self, HeapProperties* props, uint32_t* flags)
        {
            if (props)
            {
                *props = self->heap_props;
            }
            if (flags)
            {
                *flags = self->heap_flags;
            }
            return kHrOk;
        }

        ResourceDesc AME_WINABI resource_get_placement_desc(ResourceObj* self)
        {
            return self->desc;
        }

        const uint64_t* resourceTableImpl()
        {
            static const FunctionTable<slots::ID3D12Resource2> table = [] {
                FunctionTable<slots::ID3D12Resource2> t;
                addObjectMethods<ResourceObj>(t);
                t.impl<slots::ID3D12Resource::Map, &resource_map>();
                t.impl<slots::ID3D12Resource::Unmap, &resource_unmap>();
                t.impl<slots::ID3D12Resource::GetDesc, &resource_get_desc>();
                t.impl<slots::ID3D12Resource::GetGPUVirtualAddress, &resource_get_gpu_va>();
                t.impl<slots::ID3D12Resource::GetHeapProperties, &resource_get_heap_properties>();
                t.impl<slots::ID3D12Resource::GetPlacementDescX, &resource_get_placement_desc>();
                return t;
            }();
            return reinterpret_cast<const uint64_t*>(table.address());
        }

        const uint64_t* rootSignatureTable()
        {
            static const FunctionTable<slots::ID3D12RootSignature> table = [] {
                FunctionTable<slots::ID3D12RootSignature> t;
                addObjectMethods<RootSignatureObj>(t);
                return t;
            }();
            return reinterpret_cast<const uint64_t*>(table.address());
        }

        Hresult AME_WINABI allocator_reset(CommandAllocatorObj* self)
        {
            // Lists own their recorded commands; only AllocateFromCommandAllocatorX memory is recycled.
            self->resetArena();
            return kHrOk;
        }

        void AME_WINABI allocator_set_callback_x(CommandAllocatorObj* /*self*/, void* /*callback*/, uint64_t /*ctx*/)
        {
            // The callback reports command-buffer segment allocations; recorded lists live in host memory.
        }

        const uint64_t* allocatorTable()
        {
            static const FunctionTable<slots::ID3D12CommandAllocator> table = [] {
                FunctionTable<slots::ID3D12CommandAllocator> t;
                addObjectMethods<CommandAllocatorObj>(t);
                t.impl<slots::ID3D12CommandAllocator::Reset, &allocator_reset>();
                t.stub<slots::ID3D12CommandAllocator::SetAllocatorCallbackX, &allocator_set_callback_x>();
                return t;
            }();
            return reinterpret_cast<const uint64_t*>(table.address());
        }

        const uint64_t* commandSignatureTable()
        {
            static const FunctionTable<slots::ID3D12CommandSignature> table = [] {
                FunctionTable<slots::ID3D12CommandSignature> t;
                addObjectMethods<CommandSignatureObj>(t);
                return t;
            }();
            return reinterpret_cast<const uint64_t*>(table.address());
        }

        const uint64_t* queryHeapTable()
        {
            static const FunctionTable<slots::ID3D12QueryHeap> table = [] {
                FunctionTable<slots::ID3D12QueryHeap> t;
                addObjectMethods<QueryHeapObj>(t);
                return t;
            }();
            return reinterpret_cast<const uint64_t*>(table.address());
        }

        // Waits for SetEventOnCompletion events on a guest-capable thread, because the event is signalled
        // through kernelbase!SetEvent.
        struct FenceWaiter
        {
            struct Pending
            {
                FenceObj* fence;
                uint64_t value;
                uint64_t event;
            };
            std::mutex mutex;
            std::condition_variable cv;
            std::vector<Pending> items;
            bool started{false};
            bool stop{false};
            bool exited{false};
        };

        FenceWaiter& waiter()
        {
            static FenceWaiter w;
            return w;
        }

        using SetEventFn = int32_t(AME_WINABI*)(uint64_t handle);

        SetEventFn guestSetEvent()
        {
            static const SetEventFn fn = [] {
                const auto& env = environment();
                const uint64_t addr = env.resolve_guest_export ? env.resolve_guest_export("kernelbase.dll", "SetEvent") : 0;
                return reinterpret_cast<SetEventFn>(addr);
            }();
            return fn;
        }

        void signalGuestEvent(uint64_t handle)
        {
            if (SetEventFn fn = guestSetEvent())
            {
                callGuest(fn, handle);
                return;
            }
            static std::atomic<bool> logged{false};
            logOnce(logged, "SetEventOnCompletion: no kernelbase!SetEvent to signal event %p",
                     reinterpret_cast<void*>(handle));
        }

        uint64_t completedValue(FenceObj& f)
        {
            // D3D12 reports every fence as complete at UINT64_MAX once the device is removed; titles check for it.
            if (f.dev->vk->deviceLost())
            {
                return UINT64_MAX;
            }
            return f.value_mirror ? std::atomic_ref<uint64_t>(*f.value_mirror).load(std::memory_order_acquire) : 0u;
        }

        uint64_t AME_WINABI fenceWaiterMainImpl(void* /*arg*/)
        {
            auto& w = waiter();
            std::unique_lock lock(w.mutex);
            while (!w.stop)
            {
                if (w.items.empty())
                {
                    w.cv.wait(lock);
                    continue;
                }
                VkBackend* vk = w.items.front().fence->dev->vk.get();
                std::vector<FenceWaiter::Pending> ready;
                for (auto it = w.items.begin(); it != w.items.end();)
                {
                    if (completedValue(*it->fence) >= it->value)
                    {
                        ready.push_back(*it);
                        it = w.items.erase(it);
                    }
                    else
                    {
                        ++it;
                    }
                }
                lock.unlock();
                for (const auto& p : ready)
                {
                    signalGuestEvent(p.event);
                    objRelease(p.fence);
                }
                if (ready.empty())
                {
                    waitAnyCompletionOrNotify(vk, 250);
                }
                lock.lock();
            }
            w.exited = true;
            w.cv.notify_all();
            return 0;
        }

        // Started through start_guest_thread, so it enters with syscall interception armed.
        uint64_t AME_WINABI fenceWaiterMain(void* arg)
        {
            platform::SudAllowScope host{};
            return fenceWaiterMainImpl(arg);
        }

        uint64_t AME_WINABI fence_get_completed_value(FenceObj* self)
        {
            return completedValue(*self);
        }

        Hresult AME_WINABI fence_signal(FenceObj* self, uint64_t value)
        {
            // xgs12_pc_xs.dll CFence::Signal writes the fence word unconditionally (Q10 / Step 6).
            std::atomic_ref<uint64_t>(*self->value_mirror).store(value, std::memory_order_release);
            notifyMemoryWaiters();
            waiter().cv.notify_all();
            return kHrOk;
        }

        Hresult AME_WINABI fence_set_event_on_completion(FenceObj* self, uint64_t value, uint64_t event)
        {
            if (completedValue(*self) >= value)
            {
                if (event)
                {
                    signalGuestEvent(event);
                }
                return kHrOk;
            }
            if (!event)
            {
                // Documented: a null event blocks until the fence word reaches `value` (woken via WAIT_ANY / ledger).
                waitForMemoryCondition(*self->dev->vk, {.va = reinterpret_cast<uint64_t>(self->value_mirror),
                                                        .bytes = 8,
                                                        .func = 7, // >=
                                                        .reference = value,
                                                        .mask = ~uint64_t{0}});
                return kHrOk;
            }
            auto& w = waiter();
            std::lock_guard lock(w.mutex);
            if (!w.started)
            {
                const auto& env = environment();
                if (!env.start_guest_thread || !env.start_guest_thread(&fenceWaiterMain, nullptr))
                {
                    AME_LOG_WARN("d3d12_xs", "SetEventOnCompletion: cannot start a guest waiter thread");
                    return kHrFail;
                }
                w.started = true;
            }
            objectAddRef(self->refCount());
            w.items.push_back({self, value, event});
            w.cv.notify_all();
            return kHrOk;
        }

        uint32_t AME_WINABI fence_get_creation_flags(FenceObj* self)
        {
            return self->flags;
        }

        GpuVa AME_WINABI fence_get_gpu_address_x(FenceObj* self)
        {
            return reinterpret_cast<uint64_t>(self->value_mirror);
        }

        const uint64_t* fenceTable()
        {
            static const FunctionTable<slots::ID3D12Fence1> table = [] {
                FunctionTable<slots::ID3D12Fence1> t;
                addObjectMethods<FenceObj>(t);
                t.impl<slots::ID3D12Fence::GetCompletedValue, &fence_get_completed_value>();
                t.impl<slots::ID3D12Fence::SetEventOnCompletion, &fence_set_event_on_completion>();
                t.impl<slots::ID3D12Fence::Signal, &fence_signal>();
                t.impl<slots::ID3D12Fence1::GetCreationFlags, &fence_get_creation_flags>();
                t.impl<slots::ID3D12Fence1::GetGpuAddressX, &fence_get_gpu_address_x>();
                return t;
            }();
            return reinterpret_cast<const uint64_t*>(table.address());
        }

        uint32_t AME_WINABI dev_get_node_count(Device* /*self*/)
        {
            return 1;
        }

        Hresult createQueue(Device* self, uint32_t type, const CommandQueueDesc& desc, const Guid* riid, void** out)
        {
            if (type != kCommandListTypeDirect && type != kCommandListTypeCompute && type != kCommandListTypeCopy)
            {
                AME_LOG_WARN("d3d12_xs", "CreateCommandQueue: unsupported queue type %u", type);
                return kHrNotImpl;
            }
            auto* q = new CommandQueueObj();
            initObject(*q, self, reinterpret_cast<uint64_t>(commandQueueTable()));
            q->g.type = type;
            q->desc = desc;
            q->queue = &self->vk->acquireQueue(type);
            q->vq_id = allocateVirtualQueueId();
            q->vq_timeline = self->vk->createTimeline(0);
            q->vq_mark = self->vk->registerVirtualQueue();
            if (q->vq_timeline == VK_NULL_HANDLE)
            {
                delete q;
                return kHrOutOfMemory;
            }
            return returnObject(q, riid, out);
        }

        Hresult AME_WINABI dev_create_command_queue(Device* self, const CommandQueueDesc* desc, const Guid* riid,
                                                    void** out)
        {
            if (!desc)
            {
                return kHrInvalidArg;
            }
            return createQueue(self, desc->type, *desc, riid, out);
        }

        Hresult AME_WINABI dev_create_command_queue_x(Device* self, const XboxCommandQueueDesc* desc,
                                                      const Guid* riid, void** out)
        {
            if (!desc)
            {
                return kHrInvalidArg;
            }
            CommandQueueDesc d{};
            d.type = desc->type;
            d.flags = desc->flags;
            return createQueue(self, desc->type, d, riid, out);
        }

        Hresult AME_WINABI dev_create_command_allocator(Device* self, uint32_t type, const Guid* riid, void** out)
        {
            auto* a = new CommandAllocatorObj();
            initObject(*a, self, reinterpret_cast<uint64_t>(allocatorTable()));
            a->type = type;
            return returnObject(a, riid, out);
        }

        Hresult createCommandList(Device* self, uint32_t type, CommandAllocatorObj* allocator,
                                    PipelineStateObj* pso, const Guid* riid, void** out)
        {
            auto* l = new CommandListObj();
            initObject(*l, self, reinterpret_cast<uint64_t>(commandListTable()));
            l->allocator = allocator;
            // Null put-buffer limits: every inline command-list API takes its out-of-line path.
            l->g.type = type;
            if (pso)
            {
                objectAddRef(pso->refCount());
                l->stream->referenced_psos.push_back(pso);
                l->stream->commands.push_back(
                    {.op = RecordedCommand::Kind::set_pipeline, .a = reinterpret_cast<uint64_t>(pso)});
                prioritizePipelineCompiles(*self, *pso);
            }
            return returnObject(l, riid, out);
        }

        Hresult AME_WINABI dev_create_command_list(Device* self, uint32_t /*node_mask*/, uint32_t type,
                                                   CommandAllocatorObj* allocator, PipelineStateObj* pso,
                                                   const Guid* riid, void** out)
        {
            return createCommandList(self, type, allocator, pso, riid, out);
        }

        Hresult AME_WINABI dev_create_command_list_x(Device* self, const XboxCommandListDesc* desc,
                                                     CommandAllocatorObj* allocator, PipelineStateObj* pso,
                                                     const Guid* riid, void** out)
        {
            if (!desc)
            {
                return kHrInvalidArg;
            }
            return createCommandList(self, desc->type, allocator, pso, riid, out);
        }

        uint32_t incrementSize(uint32_t type) noexcept
        {
            switch (type)
            {
            case kDescriptorHeapTypeCbvSrvUav: return kSrvUavCbvDescriptorBytes;
            case kDescriptorHeapTypeSampler:
            case kDescriptorHeapTypeXboxSamplerUnbounded: return kSamplerDescriptorBytes;
            case kDescriptorHeapTypeRtv: return kRtvDescriptorBytes;
            case kDescriptorHeapTypeDsv: return kDsvDescriptorBytes;
            default: return 0;
            }
        }

        uint32_t AME_WINABI dev_get_descriptor_handle_increment_size(Device* /*self*/, uint32_t type)
        {
            return incrementSize(type);
        }

        Hresult AME_WINABI dev_create_descriptor_heap(Device* self, const DescriptorHeapDesc* desc, const Guid* riid,
                                                      void** out)
        {
            if (!desc || incrementSize(desc->type) == 0 || desc->num_descriptors == 0)
            {
                return kHrInvalidArg;
            }
            auto* h = new DescriptorHeapObj();
            initObject(*h, self, reinterpret_cast<uint64_t>(descriptorHeapTable()));
            h->desc = *desc;
            h->increment = incrementSize(desc->type);
            const uint64_t desc_bytes = uint64_t(h->increment) * desc->num_descriptors;
            if (desc->type == kDescriptorHeapTypeSampler)
            {
                // xgs12_pc_xs.dll CDescriptorHeap::CalculateAllocationSize (0x1800b22c0): reserve space for the
                // 256-byte-aligned border color table (N x float4) after the descriptors (N3).
                h->border_table_offset = alignUp(desc_bytes + 16u, 256u);
                h->bytes = h->border_table_offset + desc_bytes;
            }
            else
            {
                h->bytes = desc_bytes;
            }
            // Shader-visible tables are referenced by 32-bit user SGPRs on the console, so keep them below 4 GiB.
            // xgs12_pc_xs.dll tags shader-visible heaps 4/1 and non-shader-visible heaps 6/3 (N5).
            const bool visible = (desc->flags & kDescriptorHeapFlagShaderVisible) != 0;
            h->base = static_cast<uint8_t*>(guestAlloc(h->bytes, visible, visible ? 4u : 6u, visible ? 1u : 3u));
            if (!h->base)
            {
                delete h;
                return kHrOutOfMemory;
            }
            {
                std::lock_guard lock(self->mutex);
                const uint64_t base_va = reinterpret_cast<uint64_t>(h->base);
                self->descriptor_heaps.emplace_back(base_va, desc_bytes);
                if (desc->type == kDescriptorHeapTypeSampler)
                {
                    self->sampler_heaps.push_back({base_va, desc->num_descriptors, base_va + h->border_table_offset});
                }
                ++self->memory_generation;
            }
            if (self->bindless)
            {
                self->bindless->registerHeap(*h);
            }
            if (desc->flags & kDescriptorHeapFlagShaderVisible)
            {
                AME_LOG_DEBUG("d3d12_xs", "CreateDescriptorHeap(shader-visible): type=%u num=%u base=0x%llX bytes=%llu",
                              desc->type, desc->num_descriptors,
                              static_cast<unsigned long long>(reinterpret_cast<uint64_t>(h->base)),
                              static_cast<unsigned long long>(h->bytes));
            }
            return returnObject(h, riid, out);
        }

        Hresult AME_WINABI dev_create_root_signature(Device* self, uint32_t /*node_mask*/, const void* blob, size_t size,
                                                     const Guid* riid, void** out)
        {
            auto* rs = new RootSignatureObj();
            initObject(*rs, self, reinterpret_cast<uint64_t>(rootSignatureTable()));
            std::string err;
            if (!blob || !parseRootSignature(static_cast<const uint8_t*>(blob), size, rs->layout, &err))
            {
                AME_LOG_WARN("d3d12_xs", "CreateRootSignature: %s", err.c_str());
                delete rs;
                return kHrInvalidArg;
            }
            return returnObject(rs, riid, out);
        }

        uint32_t* descriptorPtr(CpuDescriptorHandle h) noexcept
        {
            return reinterpret_cast<uint32_t*>(h.ptr);
        }

        void writeBufferView(uint32_t* dst, uint64_t base_va, uint64_t first, uint32_t num, uint32_t stride,
                               uint32_t format, uint32_t flags)
        {
            std::memset(dst, 0, kSrvUavCbvDescriptorBytes);
            if (flags & kBufferViewFlagRaw)
            {
                encodeBufferDescriptor(dst, base_va + first * 4, num * 4u, 0, 0, true);
            }
            else if (stride)
            {
                encodeBufferDescriptor(dst, base_va + first * stride, num, stride, 0, false);
            }
            else
            {
                const uint32_t bytes = dxgiFormatBytes(format);
                encodeBufferDescriptor(dst, base_va + first * bytes, num, bytes, gfx10FormatFromDxgi(format), false);
            }
        }

        // T# for a texture view, encoded as the console runtime would (DEPTH = last slice of the view, or depth - 1
        // for 3D; BASE_LEVEL / LAST_LEVEL bound the view's mips).
        TextureDescriptor textureView(uint64_t va, const ResourceDesc& r, uint32_t view_format, uint32_t type,
                                        uint32_t first_mip, uint32_t mips, uint32_t first_slice, uint32_t slices,
                                        uint32_t mapping)
        {
            const DxgiFormatInfo& f = dxgiFormat(view_format ? view_format : r.format);
            TextureDescriptor t{};
            t.va = va;
            t.format = f.gfx10;
            // The console runtime puts the resource's swizzle mode in the T#. GTA 6 builds T#s for its UI textures
            // by patching the address, size and format of one it got from CreateShaderResourceView, so the mode it
            // inherits there is the only description of the memory they cover (view creation runs on the title's
            // thread, where XG can be called).
            if (const TextureLayout* l = textureLayoutOf(r); l && l->mips)
            {
                t.sw_mode = l->mip_levels[0].swizzle_mode;
            }
            t.width = static_cast<uint32_t>(std::max<uint64_t>(1, r.width));
            t.height = std::max(1u, r.height);
            t.type = type;
            const uint32_t total_mips = std::max<uint32_t>(1, r.mip_levels);
            t.max_mip = total_mips - 1;
            t.base_level = std::min(first_mip, total_mips - 1);
            const uint32_t count = mips == 0xFFFFFFFFu || mips == 0 ? total_mips - t.base_level : mips;
            t.last_level = std::min(t.base_level + count - 1, total_mips - 1);
            if (type == kImgType3D)
            {
                t.depth = std::max<uint32_t>(1, r.depth_or_array_size) - 1;
            }
            else
            {
                const uint32_t total = std::max<uint32_t>(1, r.depth_or_array_size);
                t.base_array = std::min(first_slice, total - 1);
                const uint32_t n = slices == 0xFFFFFFFFu || slices == 0 ? total - t.base_array : slices;
                t.depth = std::min(t.base_array + n, total) - 1;
            }
            // D3D12_SHADER_COMPONENT_MAPPING: 3 bits per output, 0-3 = a memory component, 4 = 0, 5 = 1.
            for (uint32_t i = 0; i < 4; ++i)
            {
                const uint32_t m = (mapping >> (3 * i)) & 7u;
                t.dst_sel[i] = m < 4 ? f.dst_sel[m] : static_cast<uint8_t>(m == 4 ? 0 : 1);
            }
            return t;
        }

        constexpr uint32_t kDefaultComponentMapping = 0x1688; // D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING

        uint32_t defaultImageType(const ResourceDesc& r) noexcept
        {
            const bool array = r.depth_or_array_size > 1;
            if (r.dimension == kResourceDimensionTexture3D)
            {
                return kImgType3D;
            }
            if (r.dimension == kResourceDimensionTexture1D)
            {
                return array ? kImgType1DArray : kImgType1D;
            }
            if (r.sample.count > 1)
            {
                return array ? kImgType2DMsaaArray : kImgType2DMsaa;
            }
            return array ? kImgType2DArray : kImgType2D;
        }

        void writeTextureSrv(uint32_t* d, uint64_t va, const ResourceDesc& r, const ShaderResourceViewDesc* v)
        {
            const uint32_t dim = v ? v->view_dimension : 0;
            const uint32_t* w = v ? v->raw : nullptr;
            uint32_t type = defaultImageType(r);
            uint32_t mip = 0, mips = 0xFFFFFFFFu, slice = 0, slices = 0xFFFFFFFFu;
            switch (dim)
            {
            case kSrvDimensionTexture1D: type = kImgType1D; mip = w[0]; mips = w[1]; slices = 1; break;
            case kSrvDimensionTexture1DArray: type = kImgType1DArray; mip = w[0]; mips = w[1]; slice = w[2]; slices = w[3]; break;
            case kSrvDimensionTexture2D: type = kImgType2D; mip = w[0]; mips = w[1]; slices = 1; break;
            case kSrvDimensionTexture2DArray: type = kImgType2DArray; mip = w[0]; mips = w[1]; slice = w[2]; slices = w[3]; break;
            case kSrvDimensionTexture2DMs: type = kImgType2DMsaa; slices = 1; break;
            case kSrvDimensionTexture2DMsArray: type = kImgType2DMsaaArray; slice = w[0]; slices = w[1]; break;
            case kSrvDimensionTexture3D: type = kImgType3D; mip = w[0]; mips = w[1]; break;
            case kSrvDimensionTextureCube: type = kImgTypeCube; mip = w[0]; mips = w[1]; slices = 6; break;
            case kSrvDimensionTextureCubeArray:
                type = kImgTypeCube;
                mip = w[0];
                mips = w[1];
                slice = w[2];
                slices = w[3] == 0xFFFFFFFFu ? w[3] : w[3] * 6;
                break;
            default: break;
            }
            const TextureDescriptor t = textureView(va, r, v ? v->format : 0, type, mip, mips, slice, slices,
                                                      v ? v->shader_4_component_mapping : kDefaultComponentMapping);
            encodeTextureDescriptor(d, t);
        }

        void writeTextureUav(uint32_t* d, uint64_t va, const ResourceDesc& r, uint32_t format, uint32_t dim,
                               const uint32_t* w)
        {
            uint32_t type = defaultImageType(r);
            uint32_t mip = 0, slice = 0, slices = 0xFFFFFFFFu;
            switch (dim)
            {
            case kUavDimensionTexture1D: type = kImgType1D; mip = w[0]; slices = 1; break;
            case kUavDimensionTexture1DArray: type = kImgType1DArray; mip = w[0]; slice = w[1]; slices = w[2]; break;
            case kUavDimensionTexture2D: type = kImgType2D; mip = w[0]; slices = 1; break;
            case kUavDimensionTexture2DArray: type = kImgType2DArray; mip = w[0]; slice = w[1]; slices = w[2]; break;
            case kUavDimensionTexture3D: type = kImgType3D; mip = w[0]; break;
            default: break;
            }
            encodeTextureDescriptor(d, textureView(va, r, format, type, mip, 1, slice, slices, kDefaultComponentMapping));
        }

        void writeTargetView(uint32_t* d, const ResourceObj* res, uint32_t format, uint32_t mip, uint32_t first,
                               uint32_t slices, bool depth)
        {
            TargetViewDescriptor v{};
            if (res)
            {
                v.magic = kTargetViewMagic;
                v.format = format ? format : res->desc.format;
                v.va = res->va;
                v.resource = res->desc;
                v.mip = mip;
                v.first_slice = first;
                v.slices = std::max(1u, slices);
                v.depth_stencil = depth ? 1u : 0u;
            }
            std::memcpy(d, &v, sizeof(v));
        }

        void AME_WINABI dev_create_render_target_view(Device* /*self*/, ResourceObj* res,
                                                      const RenderTargetViewDesc* desc, CpuDescriptorHandle dst)
        {
            uint32_t* d = descriptorPtr(dst);
            if (!d)
            {
                return;
            }
            uint32_t mip = 0, first = 0, slices = 1;
            if (desc)
            {
                const uint32_t* w = desc->words;
                switch (desc->view_dimension)
                {
                case kRtvDimensionTexture1D:
                case kRtvDimensionTexture2D: mip = w[0]; break;
                case kRtvDimensionTexture1DArray:
                case kRtvDimensionTexture2DArray:
                case kRtvDimensionTexture3D: mip = w[0]; first = w[1]; slices = w[2]; break;
                case kRtvDimensionTexture2DMsArray: first = w[0]; slices = w[1]; break;
                default: break;
                }
            }
            writeTargetView(d, res, desc ? desc->format : 0, mip, first, slices, false);
        }

        void AME_WINABI dev_create_depth_stencil_view(Device* /*self*/, ResourceObj* res,
                                                      const DepthStencilViewDesc* desc, CpuDescriptorHandle dst)
        {
            uint32_t* d = descriptorPtr(dst);
            if (!d)
            {
                return;
            }
            uint32_t mip = 0, first = 0, slices = 1;
            if (desc)
            {
                const uint32_t* w = desc->words;
                switch (desc->view_dimension)
                {
                case kDsvDimensionTexture1D:
                case kDsvDimensionTexture2D: mip = w[0]; break;
                case kDsvDimensionTexture1DArray:
                case kDsvDimensionTexture2DArray: mip = w[0]; first = w[1]; slices = w[2]; break;
                case kDsvDimensionTexture2DMsArray: first = w[0]; slices = w[1]; break;
                default: break;
                }
            }
            writeTargetView(d, res, desc ? desc->format : 0, mip, first, slices, true);
        }

        void AME_WINABI dev_create_sampler(Device* self, const SamplerDesc* desc, CpuDescriptorHandle dst)
        {
            if (auto* d = descriptorPtr(dst); d && desc)
            {
                uint32_t local[4]{};
                encodeSamplerDescriptor(local, *desc);
                self->writeSamplerBorderColor(dst.ptr, desc->border_color, local);
                std::memcpy(d, local, sizeof(local));
                if (self->bindless)
                {
                    self->bindless->markDirty(dst.ptr, 1u);
                }
            }
        }

        void AME_WINABI dev_create_sampler_x(Device* self, const XboxSamplerDesc* desc, CpuDescriptorHandle dst)
        {
            if (auto* d = descriptorPtr(dst); d && desc)
            {
                uint32_t local[4]{};
                encodeXboxSamplerDescriptor(local, *desc);
                self->writeSamplerBorderColor(dst.ptr, desc->border_color, local);
                std::memcpy(d, local, sizeof(local));
                if (self->bindless)
                {
                    self->bindless->markDirty(dst.ptr, 1u);
                }
            }
        }

        void AME_WINABI dev_create_constant_buffer_view(Device* self, const ConstantBufferViewDesc* desc,
                                                        CpuDescriptorHandle dst)
        {
            // Same encoding as the header's inline CreateConstantBufferView.
            auto* q = reinterpret_cast<uint64_t*>(dst.ptr);
            if (!q)
            {
                return;
            }
            if (desc)
            {
                q[0] = desc->buffer_location + kCbvNativeStride;
                q[1] = ((uint64_t(desc->size_in_bytes) + 15) >> 4) + kCbvNativeFormat;
            }
            else
            {
                q[0] = self->g.null_constant_buffer_address + kCbvNativeStride;
                q[1] = 1 + kCbvNativeFormat;
            }
            if (self->bindless)
            {
                self->bindless->markDirty(dst.ptr, 1u);
            }
        }

        void AME_WINABI dev_create_shader_resource_view(Device* self, ResourceObj* res,
                                                        const ShaderResourceViewDesc* desc, CpuDescriptorHandle dst)
        {
            uint32_t* d = descriptorPtr(dst);
            if (!d)
            {
                return;
            }
            uint32_t local[8]{};
            if (desc && desc->view_dimension == kSrvDimensionRaytracingAccelerationStructure)
            {
                // xgs12_pc_xs.dll D3d12Device_CreateShaderResourceView: RTAS SRVs have pResource == nullptr and
                // encode Location (at offset 16) as a 16-byte BVH descriptor with word3 = 0x14000 (FORMAT=20, TYPE=0).
                if (desc->format == 0)
                {
                    const uint64_t loc = desc->buffer.first_element;
                    local[0] = static_cast<uint32_t>(loc);
                    local[1] = static_cast<uint32_t>((loc >> 32) & 0xFFFFu);
                    local[2] = 0u;
                    local[3] = 0x14000u;
                }
            }
            else if (res)
            {
                if (res->desc.dimension == kResourceDimensionBuffer)
                {
                    if (desc && desc->view_dimension == kSrvDimensionBuffer)
                    {
                        writeBufferView(local, res->va, desc->buffer.first_element, desc->buffer.num_elements,
                                        desc->buffer.structure_byte_stride, desc->format, desc->buffer.flags);
                    }
                    else
                    {
                        encodeBufferDescriptor(local, res->va, static_cast<uint32_t>(res->size), 0, 0, true);
                    }
                }
                else
                {
                    writeTextureSrv(local, res->va, res->desc, desc);
                }
            }
            std::memcpy(d, local, kSrvUavCbvDescriptorBytes);
            if (self->bindless)
            {
                self->bindless->markDirty(dst.ptr, 1u);
            }
        }

        void AME_WINABI dev_create_unordered_access_view(Device* self, ResourceObj* res, ResourceObj* counter,
                                                         const UnorderedAccessViewDesc* desc,
                                                         CpuDescriptorHandle dst)
        {
            uint32_t* d = descriptorPtr(dst);
            if (!d)
            {
                return;
            }
            uint32_t local[8]{};
            if (res)
            {
                if (counter)
                {
                    static std::atomic<bool> logged{false};
                    logOnce(logged, "CreateUnorderedAccessView: UAV counters are ignored (%p)",
                            static_cast<void*>(counter));
                }
                if (res->desc.dimension == kResourceDimensionBuffer)
                {
                    if (desc && desc->view_dimension == kUavDimensionBuffer)
                    {
                        writeBufferView(local, res->va, desc->buffer.first_element, desc->buffer.num_elements,
                                        desc->buffer.structure_byte_stride, desc->format, desc->buffer.flags);
                    }
                    else
                    {
                        encodeBufferDescriptor(local, res->va, static_cast<uint32_t>(res->size), 0, 0, true);
                    }
                }
                else
                {
                    writeTextureUav(local, res->va, res->desc, desc ? desc->format : 0, desc ? desc->view_dimension : 0,
                                    desc ? desc->raw : nullptr);
                }
            }
            std::memcpy(d, local, kSrvUavCbvDescriptorBytes);
            if (self->bindless)
            {
                self->bindless->markDirty(dst.ptr, 1u, res != nullptr);
            }
        }

        void AME_WINABI dev_create_placed_raw_srv_x(Device* self, const ResourceDesc* rdesc,
                                                    const XboxShaderResourceViewDesc* desc, CpuDescriptorHandle dst)
        {
            uint32_t* d = descriptorPtr(dst);
            if (!d)
            {
                return;
            }
            uint32_t local[8]{};
            if (desc && desc->resource_location != 0)
            {
                if ((rdesc && rdesc->dimension == kResourceDimensionBuffer) ||
                    desc->view_dimension == kSrvDimensionBuffer)
                {
                    writeBufferView(local, desc->resource_location, desc->buffer.first_element,
                                    desc->buffer.num_elements, desc->buffer.structure_byte_stride, desc->format,
                                    desc->buffer.flags);
                }
                else if (rdesc)
                {
                    ShaderResourceViewDesc view{};
                    view.format = desc->format;
                    view.view_dimension = desc->view_dimension;
                    view.shader_4_component_mapping = desc->shader_4_component_mapping;
                    std::copy(std::begin(desc->raw), std::end(desc->raw), view.raw);
                    writeTextureSrv(local, desc->resource_location, *rdesc, &view);
                }
            }
            std::memcpy(d, local, kSrvUavCbvDescriptorBytes);
            if (self->bindless)
            {
                self->bindless->markDirty(dst.ptr, 1u);
            }
        }

        void AME_WINABI dev_create_placed_raw_uav_x(Device* self, const ResourceDesc* rdesc,
                                                    const XboxUnorderedAccessViewDesc* desc,
                                                    CpuDescriptorHandle dst)
        {
            uint32_t* d = descriptorPtr(dst);
            if (!d)
            {
                return;
            }
            uint32_t local[8]{};
            if (desc && desc->resource_location != 0)
            {
                if ((rdesc && rdesc->dimension == kResourceDimensionBuffer) ||
                    desc->view_dimension == kUavDimensionBuffer)
                {
                    writeBufferView(local, desc->resource_location, desc->buffer.first_element,
                                    desc->buffer.num_elements, desc->buffer.structure_byte_stride, desc->format,
                                    desc->buffer.flags);
                }
                else if (rdesc)
                {
                    writeTextureUav(local, desc->resource_location, *rdesc, desc->format, desc->view_dimension,
                                    desc->raw);
                }
            }
            std::memcpy(d, local, kSrvUavCbvDescriptorBytes);
            if (self->bindless)
            {
                self->bindless->markDirty(dst.ptr, 1u, desc != nullptr && desc->resource_location != 0);
            }
        }

        void AME_WINABI dev_copy_descriptors_simple(Device* self, uint32_t count, CpuDescriptorHandle dst,
                                                    CpuDescriptorHandle src, uint32_t type)
        {
            if (count && dst.ptr && src.ptr)
            {
                const uint32_t inc = incrementSize(type);
                std::memmove(reinterpret_cast<void*>(dst.ptr), reinterpret_cast<const void*>(src.ptr),
                             size_t(count) * inc);
                if (type == kDescriptorHeapTypeSampler)
                {
                    for (uint32_t i = 0; i < count; ++i)
                    {
                        self->copySamplerBorderColor(dst.ptr + uint64_t(i) * inc, src.ptr + uint64_t(i) * inc);
                    }
                }
                if (self->bindless)
                {
                    self->bindless->noteCopy(dst.ptr, src.ptr, count, inc);
                }
            }
        }

        void AME_WINABI dev_copy_descriptors(Device* self, uint32_t num_dst, const CpuDescriptorHandle* dst_starts,
                                             const uint32_t* dst_sizes, uint32_t num_src,
                                             const CpuDescriptorHandle* src_starts, const uint32_t* src_sizes,
                                             uint32_t type)
        {
            const uint32_t inc = incrementSize(type);
            uint32_t di = 0;
            uint32_t doff = 0;
            for (uint32_t si = 0; si < num_src && di < num_dst; ++si)
            {
                const uint32_t scount = src_sizes ? src_sizes[si] : 1;
                for (uint32_t s = 0; s < scount && di < num_dst; ++s)
                {
                    const uint64_t d_addr = dst_starts[di].ptr + uint64_t(doff) * inc;
                    const uint64_t s_addr = src_starts[si].ptr + uint64_t(s) * inc;
                    std::memmove(reinterpret_cast<void*>(d_addr), reinterpret_cast<const void*>(s_addr), inc);
                    if (type == kDescriptorHeapTypeSampler)
                    {
                        self->copySamplerBorderColor(d_addr, s_addr);
                    }
                    if (self->bindless)
                    {
                        self->bindless->noteCopy(d_addr, s_addr, 1u, inc);
                    }
                    if (++doff >= (dst_sizes ? dst_sizes[di] : 1))
                    {
                        ++di;
                        doff = 0;
                    }
                }
            }
        }

        // D3D12's array rule: each resource at its own alignment after the previous one, the largest alignment
        // overall ("C++ structure" layout, GetResourceAllocationInfo2 remarks).
        // xgs12_pc_xs.dll returns {0, 0} on failure (R10).
        template <class Desc>
        ResourceAllocationInfo allocationInfo(uint32_t count, const Desc* descs, ResourceAllocationInfo1* per)
        {
            if (count == 0 || !descs)
            {
                return {0, 0};
            }
            ResourceAllocationInfo info{0, 0};
            for (uint32_t i = 0; i < count; ++i)
            {
                ResourceDesc d{};
                if constexpr (std::is_same_v<Desc, ResourceDesc1>)
                {
                    d = descs[i].base();
                }
                else
                {
                    d = descs[i];
                }
                if (d.dimension < kResourceDimensionBuffer || d.dimension > kResourceDimensionTexture3D || d.width == 0 ||
                    (d.dimension != kResourceDimensionBuffer && (d.height == 0 || d.depth_or_array_size == 0)))
                {
                    return {0, 0};
                }
                const ResourceFootprintInfo r = resourceAllocation(d);
                info.alignment = std::max(info.alignment, r.alignment);
                const uint64_t offset = alignUp(info.size_in_bytes, r.alignment);
                if (per)
                {
                    per[i] = {offset, r.alignment, r.size};
                }
                info.size_in_bytes = offset + r.size;
            }
            return info;
        }

        ResourceAllocationInfo AME_WINABI dev_get_resource_allocation_info(Device* /*self*/, uint32_t /*mask*/,
                                                                             uint32_t count, const ResourceDesc* descs)
        {
            return allocationInfo(count, descs, nullptr);
        }

        ResourceAllocationInfo AME_WINABI dev_get_resource_allocation_info1(Device* /*self*/, uint32_t /*mask*/,
                                                                              uint32_t count, const ResourceDesc* descs,
                                                                              ResourceAllocationInfo1* per_resource)
        {
            return allocationInfo(count, descs, per_resource);
        }

        ResourceAllocationInfo AME_WINABI dev_get_resource_allocation_info2(Device* /*self*/, uint32_t /*mask*/,
                                                                              uint32_t count, const ResourceDesc1* descs,
                                                                              ResourceAllocationInfo1* per_resource)
        {
            return allocationInfo(count, descs, per_resource);
        }

        void AME_WINABI dev_get_copyable_footprints(Device* /*self*/, const ResourceDesc* desc, uint32_t first,
                                                    uint32_t count, uint64_t base_offset,
                                                    PlacedSubresourceFootprint* layouts, uint32_t* num_rows,
                                                    uint64_t* row_sizes, uint64_t* total_bytes)
        {
            if (desc)
            {
                copyableFootprints(*desc, first, count, base_offset, layouts, num_rows, row_sizes, total_bytes);
            }
        }

        void AME_WINABI dev_get_copyable_footprints1(Device* self, const ResourceDesc1* desc, uint32_t first,
                                                     uint32_t count, uint64_t base_offset,
                                                     PlacedSubresourceFootprint* layouts, uint32_t* num_rows,
                                                     uint64_t* row_sizes, uint64_t* total_bytes)
        {
            const ResourceDesc base = desc ? desc->base() : ResourceDesc{};
            dev_get_copyable_footprints(self, desc ? &base : nullptr, first, count, base_offset, layouts, num_rows,
                                        row_sizes, total_bytes);
        }

        HeapProperties AME_WINABI dev_get_custom_heap_properties(Device* /*self*/, uint32_t /*node_mask*/, uint32_t type)
        {
            // UMA: every heap is write-back CPU memory in the L0 (system) pool.
            HeapProperties p{};
            p.type = 4; // D3D12_HEAP_TYPE_CUSTOM
            p.cpu_page_property = type == 1 ? 1u : 3u; // NOT_AVAILABLE for DEFAULT, WRITE_BACK otherwise
            p.memory_pool_preference = 1;              // D3D12_MEMORY_POOL_L0
            p.creation_node_mask = 1;
            p.visible_node_mask = 1;
            return p;
        }

        ResourceObj* newResource(Device* self, const ResourceDesc& desc)
        {
            auto* r = new ResourceObj();
            initObject(*r, self, reinterpret_cast<uint64_t>(resourceTable()));
            r->desc = desc;
            // Buffers keep their exact width (views and copies are bounded by it); textures take the console size.
            if (desc.dimension == kResourceDimensionBuffer)
            {
                r->size = desc.width;
            }
            else
            {
                const ResourceFootprintInfo placement = resourceAllocation(desc);
                r->size = placement.layout ? placement.layout->size : placement.size;
            }
            AME_LOG_DEBUG("d3d12_xs", "resource: dim %u %llux%ux%u mips %u format %u layout 0x%X flags 0x%X -> 0x%llX bytes",
                          desc.dimension, static_cast<unsigned long long>(desc.width), desc.height,
                          desc.depth_or_array_size, desc.mip_levels, desc.format, desc.layout, desc.flags,
                          static_cast<unsigned long long>(r->size));
            return r;
        }

        void registerResource(Device* self, const ResourceObj* r)
        {
            if (!r->va)
            {
                return;
            }
            std::lock_guard lock(self->mutex);
            if (r->desc.dimension != kResourceDimensionBuffer)
            {
                self->textures[r->va] = r->desc;
            }
            else
            {
                self->buffers[r->va] = {std::max<uint64_t>(r->size, 1), false};
                ++self->memory_generation;
            }
        }

        Hresult AME_WINABI dev_create_committed_resource(Device* self, const HeapProperties* props, uint32_t heap_flags,
                                                         const ResourceDesc* desc, uint32_t /*state*/,
                                                         const void* /*clear*/, const Guid* riid, void** out)
        {
            if (!desc)
            {
                return kHrInvalidArg;
            }
            ResourceObj* r = newResource(self, *desc);
            r->heap_props = props ? *props : HeapProperties{};
            r->heap_flags = heap_flags;
            void* mem = guestAlloc(r->size);
            if (!mem)
            {
                delete r;
                return kHrOutOfMemory;
            }
            r->va = reinterpret_cast<uint64_t>(mem);
            r->owns_memory = true;
            registerResource(self, r);
            return returnObject(r, riid, out);
        }

        Hresult AME_WINABI dev_create_committed_resource1(Device* self, const HeapProperties* props, uint32_t heap_flags,
                                                          const ResourceDesc* desc, uint32_t state, const void* clear,
                                                          const void* /*session*/, const Guid* riid, void** out)
        {
            return dev_create_committed_resource(self, props, heap_flags, desc, state, clear, riid, out);
        }

        Hresult AME_WINABI dev_create_committed_resource2(Device* self, const HeapProperties* props, uint32_t heap_flags,
                                                          const ResourceDesc1* desc, uint32_t state, const void* clear,
                                                          const void* /*session*/, const Guid* riid, void** out)
        {
            const ResourceDesc base = desc ? desc->base() : ResourceDesc{};
            return dev_create_committed_resource(self, props, heap_flags, desc ? &base : nullptr, state, clear, riid,
                                                 out);
        }

        Hresult AME_WINABI dev_create_committed_resource3(Device* self, const HeapProperties* props, uint32_t heap_flags,
                                                          const ResourceDesc1* desc, uint32_t /*layout*/,
                                                          const void* clear, const void* /*session*/,
                                                          uint32_t /*num_castable*/, const uint32_t* /*castable*/,
                                                          const Guid* riid, void** out)
        {
            const ResourceDesc base = desc ? desc->base() : ResourceDesc{};
            return dev_create_committed_resource(self, props, heap_flags, desc ? &base : nullptr, 0, clear, riid,
                                                 out);
        }

        Hresult AME_WINABI dev_create_heap(Device* self, const HeapDesc* desc, const Guid* riid, void** out)
        {
            if (!desc || desc->size_in_bytes == 0)
            {
                return kHrInvalidArg;
            }
            auto* h = new HeapObj();
            initObject(*h, self, reinterpret_cast<uint64_t>(heapTable()));
            h->desc = *desc;
            h->base = static_cast<uint8_t*>(guestAlloc(desc->size_in_bytes));
            if (!h->base)
            {
                delete h;
                return kHrOutOfMemory;
            }
            return returnObject(h, riid, out);
        }

        Hresult AME_WINABI dev_create_placed_resource(Device* self, HeapObj* heap, uint64_t offset,
                                                      const ResourceDesc* desc, uint32_t /*state*/,
                                                      const void* /*clear*/, const Guid* riid, void** out)
        {
            if (!heap || !desc)
            {
                return kHrInvalidArg;
            }
            ResourceObj* r = newResource(self, *desc);
            if (offset + r->size > heap->desc.size_in_bytes)
            {
                AME_LOG_WARN("d3d12_xs", "CreatePlacedResource: 0x%llX bytes at +0x%llX exceed the heap",
                             static_cast<unsigned long long>(r->size), static_cast<unsigned long long>(offset));
                delete r;
                return kHrInvalidArg;
            }
            r->va = reinterpret_cast<uint64_t>(heap->base) + offset;
            r->heap_props = heap->desc.properties;
            r->heap_flags = heap->desc.flags;
            objectAddRef(heap->refCount());
            r->heap = heap;
            registerResource(self, r);
            return returnObject(r, riid, out);
        }

        Hresult AME_WINABI dev_create_placed_resource_x(Device* self, GpuVa location, const ResourceDesc* desc,
                                                        uint32_t /*state*/, const void* /*clear*/, const Guid* riid,
                                                        void** out)
        {
            if (!desc || !location)
            {
                return kHrInvalidArg;
            }
            ResourceObj* r = newResource(self, *desc);
            r->va = location; // title memory (XMem): the GPU VA is the CPU VA
            r->heap_props.type = 1;
            registerResource(self, r);
            return returnObject(r, riid, out);
        }

        Hresult AME_WINABI dev_create_placed_resource_x1(Device* self, GpuVa location, const ResourceDesc1* desc,
                                                         uint32_t /*layout*/, const void* clear, const Guid* riid,
                                                         void** out)
        {
            const ResourceDesc base = desc ? desc->base() : ResourceDesc{};
            return dev_create_placed_resource_x(self, location, desc ? &base : nullptr, 0, clear, riid, out);
        }

        Hresult AME_WINABI dev_create_fence(Device* self, uint64_t initial, uint32_t flags, const Guid* riid, void** out)
        {
            auto* f = new FenceObj();
            initObject(*f, self, reinterpret_cast<uint64_t>(fenceTable()));
            f->flags = flags;
            f->value_mirror = self->allocateFenceSlot();
            if (!f->value_mirror)
            {
                delete f;
                return kHrOutOfMemory;
            }
            std::atomic_ref<uint64_t>(*f->value_mirror).store(initial, std::memory_order_release);
            return returnObject(f, riid, out);
        }

        Hresult AME_WINABI dev_ok(Device* /*self*/)
        {
            return kHrOk;
        }

        Hresult AME_WINABI dev_make_resident(Device* /*self*/, uint32_t /*count*/, void* const* /*objects*/)
        {
            return kHrOk; // UMA: everything is resident
        }

        uint64_t AME_WINABI dev_set_driver_hint_x(Device* /*self*/, uint64_t /*feature*/, uint64_t /*value*/)
        {
            return 0;
        }

        void AME_WINABI dev_void_noop(Device* /*self*/)
        {
        }

        // The checks CCommandSignature::Initialize reports as errors (which fail the call with E_INVALIDARG).
        bool validCommandSignature(const CommandSignatureDesc& desc, const RootSignatureObj* root)
        {
            if (desc.num_argument_descs == 0 || desc.num_argument_descs > 15u || !desc.argument_descs ||
                (desc.byte_stride & 3u) != 0u || desc.byte_stride > 256u)
            {
                return false;
            }
            uint64_t min_stride = 0;
            for (uint32_t i = 0; i < desc.num_argument_descs; ++i)
            {
                const IndirectArgumentDesc& a = desc.argument_descs[i];
                switch (a.type)
                {
                case kIndirectArgumentDraw:
                case kIndirectArgumentDrawIndexed:
                case kIndirectArgumentDispatch:
                case kIndirectArgumentIndexBufferView:
                case kIndirectArgumentDispatchRays:
                case kIndirectArgumentDispatchMesh:
                case kIndirectArgumentXboxPrimitiveTopology:
                case kIndirectArgumentXboxPipelineState:
                case kIndirectArgumentXboxDispatchX:
                case kIndirectArgumentXboxDpbbBreakBatch:
                case kIndirectArgumentXboxDispatchMeshX:
                case kIndirectArgumentXboxFlushPipelineX:
                case kIndirectArgumentXboxComputeShaderLaunchParametersX: break;
                case kIndirectArgumentVertexBufferView:
                    if (a.words[0] >= 32u)
                    {
                        return false;
                    }
                    break;
                case kIndirectArgumentConstant:
                case kIndirectArgumentConstantBufferView:
                case kIndirectArgumentShaderResourceView:
                case kIndirectArgumentUnorderedAccessView:
                case kIndirectArgumentXboxDescriptorTable:
                    if (!root || a.words[0] >= root->layout.parameters.size())
                    {
                        return false;
                    }
                    if (a.type == kIndirectArgumentConstant &&
                        (a.words[2] == 0u || a.words[2] >= 16u || a.words[1] >= 16u))
                    {
                        return false;
                    }
                    break;
                case kIndirectArgumentXboxPadding:
                    if (a.words[0] == 0u || (a.words[0] & 3u) != 0u || a.words[0] > 64u)
                    {
                        return false;
                    }
                    break;
                case kIndirectArgumentXboxDispatchSingle:
                    if (desc.num_argument_descs != 1u || (a.words[0] & 0xFFFF7103u) != 0u)
                    {
                        return false;
                    }
                    break;
                default: return false;
                }
                min_stride += indirectArgumentSize(a);
            }
            return desc.byte_stride >= min_stride;
        }

        Hresult AME_WINABI dev_create_command_signature(Device* self, const CommandSignatureDesc* desc,
                                                        void* root_sig, const Guid* riid, void** out)
        {
            if (!desc || !validCommandSignature(*desc, guestCast<RootSignatureObj>(root_sig)))
            {
                return kHrInvalidArg;
            }
            auto* s = new CommandSignatureObj();
            initObject(*s, self, reinterpret_cast<uint64_t>(commandSignatureTable()));
            s->byte_stride = desc->byte_stride;
            s->arguments.assign(desc->argument_descs, desc->argument_descs + desc->num_argument_descs);
            std::string types;
            for (const IndirectArgumentDesc& a : s->arguments)
            {
                types += (types.empty() ? "" : ",") + std::to_string(a.type);
            }
            AME_LOG_DEBUG("d3d12_xs", "CreateCommandSignature %p: stride %u, argument types %s", static_cast<void*>(s),
                          s->byte_stride, types.c_str());
            return returnObject(s, riid, out);
        }

        // QueryHeapObj::results: host-visible so the slots start at 0 without a GPU fill (8 or 88 bytes a query).
        bool createQueryResults(VkBackend& vk, QueryHeapObj& q)
        {
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = uint64_t{std::max(1u, q.desc.count)} * queryResultBytes(q.desc.type);
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            if (vkCreateBuffer(vk.device(), &bci, nullptr, &q.results) != VK_SUCCESS)
            {
                q.results = VK_NULL_HANDLE;
                return false;
            }
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(vk.device(), q.results, &req);
            VkMemoryAllocateFlagsInfo flags{};
            flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
            flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            VkMemoryAllocRequest alloc_req{};
            alloc_req.requirements = req;
            alloc_req.required_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            alloc_req.priority = memory_priority::kCritical;
            alloc_req.next = &flags;
            q.results_memory = vk.allocateMemory(alloc_req).memory;
            void* mapped = nullptr;
            if (q.results_memory == VK_NULL_HANDLE ||
                vkBindBufferMemory(vk.device(), q.results, q.results_memory, 0) != VK_SUCCESS ||
                vkMapMemory(vk.device(), q.results_memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
            {
                vkDestroyBuffer(vk.device(), q.results, nullptr);
                vk.freeMemory(q.results_memory);
                q.results = VK_NULL_HANDLE;
                q.results_memory = VK_NULL_HANDLE;
                return false;
            }
            std::memset(mapped, 0, bci.size);
            vkUnmapMemory(vk.device(), q.results_memory);
            VkBufferDeviceAddressInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
            ai.buffer = q.results;
            q.results_address = vkGetBufferDeviceAddress(vk.device(), &ai);
            return true;
        }

        Hresult AME_WINABI dev_create_query_heap(Device* self, const QueryHeapDesc* desc, const Guid* riid, void** out)
        {
            if (!desc)
            {
                return kHrInvalidArg;
            }
            auto* q = new QueryHeapObj();
            initObject(*q, self, reinterpret_cast<uint64_t>(queryHeapTable()));
            q->desc = *desc;
            VkQueryPoolCreateInfo qi{};
            qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qi.queryCount = std::max(1u, desc->count);
            switch (desc->type)
            {
            case kQueryHeapTypeOcclusion:
            case kQueryHeapTypeXboxOcclusionNoSync:
            case kQueryHeapTypePipelineStatistics:
                if (!createQueryResults(*self->vk, *q))
                {
                    AME_LOG_WARN("d3d12_xs", "CreateQueryHeap: no memory for %u query results", desc->count);
                }
                return returnObject(q, riid, out);
            case kQueryHeapTypeTimestamp:
            case kQueryHeapTypeCopyQueueTimestamp:
            case kQueryHeapTypeXboxTimestampNoSync:
                qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
                q->written.assign(desc->count, 0u);
                break;
            default:
                AME_LOG_WARN("d3d12_xs", "CreateQueryHeap: query heap type %u is not supported", desc->type);
                return returnObject(q, riid, out);
            }
            if (vkCreateQueryPool(self->vk->device(), &qi, nullptr, &q->pool) != VK_SUCCESS)
            {
                q->pool = VK_NULL_HANDLE;
            }
            return returnObject(q, riid, out);
        }

        void AME_WINABI dev_get_gpu_hardware_configuration_x(Device* /*self*/, GpuHardwareConfiguration* out)
        {
            if (!out)
            {
                return;
            }
            // Public console specs: Series S 1.565 GHz / 20 CUs, Series X 1.825 GHz / 52 CUs.
            const bool series_x = environment().console == ConsoleModel::series_x;
            out->gpu_frequency = series_x ? 1'825'000'000ull : 1'565'000'000ull;
            out->hardware_version = series_x ? kHardwareVersionScarlettAnaconda : kHardwareVersionScarlettLockhart;
        }

        // The translation of compute program `cs` (shared by every PSO with the same program and features), with
        // the image bindings in `classes` declared with integer types (shader::applyImageClasses).
        std::shared_ptr<const TranslatedCompute> translateComputeProgram(Device& dev, const shader::NativeProgram& cs,
                                                                         std::span<const uint8_t> bytecode_span,
                                                                         const shader::ImageClasses& classes)
        {
            const shader::TargetFeatures features = dev.vk->shaderFeatures();
            Md5 h = TranslationCache::keyBase("compute", features);
            TranslationCache::hashProgram(h, cs);
            if (!classes.empty())
            {
                h.updateValue(classes);
            }
            const Md5Digest prog_key = h.finish();

            return dev.compute_program_translations.getOrCreate(
                prog_key, [&]() -> std::shared_ptr<const TranslatedCompute> {
                    noteUniqueTranslation();
                    std::string compile_err;
                    const size_t code_bytes = cs.code.size() * sizeof(uint32_t);
                    auto compiled = dev.translation_store.getOrTranslate<shader::CompiledCompute>(
                        prog_key,
                        [&] {
                            auto fresh = shader::compileXboxCompute(cs, &compile_err, features, classes);
                            const shader::RtCoverage& rt = fresh ? fresh->spirv.rt : shader::RtCoverage{};
                            // Unlifted walks over native structures miss everywhere (docs/native_raytracing.md,
                            // "Mixing"). Cached translations do not keep the coverage, so only fresh ones log.
                            if (features.rt_native && rt.traversals != 0u && rt.lifted == 0u)
                            {
                                AME_LOG_WARN("d3d12_xs",
                                             "CS %016llx: %u ray traversals not lifted (%s); its rays miss native "
                                             "acceleration structures",
                                             static_cast<unsigned long long>(shader::programCodeHash(cs.code)),
                                             rt.traversals, rt.lift_decline.c_str());
                            }
                            return fresh;
                        },
                        code_bytes);
                    if (!compiled)
                    {
                        AME_LOG_WARN("d3d12_xs",
                                     "CreateComputePipelineState: shader translation failed (CS %016llx): %s",
                                     static_cast<unsigned long long>(shader::programCodeHash(cs.code)),
                                     compile_err.c_str());
                        shaderDumpRecord(cs, bytecode_span, {},
                                           compile_err.empty() ? "translation failed" : compile_err);
                        return nullptr;
                    }

                    auto out = std::make_shared<TranslatedCompute>();
                    out->program = cs;
                    out->program_key = prog_key;
                    out->compiled = std::move(*compiled);
                    out->spirv_hash = fnv1a(out->compiled.spirv.words.data(),
                                            out->compiled.spirv.words.size() * sizeof(uint32_t));
                    if (shaderDumpEnabled())
                    {
                        out->bytecode.assign(bytecode_span.begin(), bytecode_span.end());
                        shaderDumpRecord(out->program, bytecode_span, out->compiled.spirv.words, {});
                    }
                    return out;
                });
        }

        std::shared_ptr<const TranslatedCompute> translateCompute(Device& dev, const uint8_t* bytecode, size_t size)
        {
            const uint64_t bc_key = fnv1a(bytecode, size);
            return dev.compute_translations.getOrCreate(bc_key, [&]() -> std::shared_ptr<const TranslatedCompute> {
                std::string err;
                const std::span<const uint8_t> bytecode_span(bytecode, size);
                auto container = shader::DxbcContainer::parse(bytecode_span, &err);
                auto programs = container ? shader::extractXboxPrograms(*container, &err) : std::nullopt;
                const shader::NativeProgram* cs = nullptr;
                if (programs)
                {
                    for (const auto& p : *programs)
                    {
                        if (p.stage == shader::HwStage::cs)
                        {
                            cs = &p;
                            break;
                        }
                    }
                }
                if (!cs)
                {
                    AME_LOG_WARN("d3d12_xs", "CreateComputePipelineState: no native CS program (%s)", err.c_str());
                    return nullptr;
                }

                return translateComputeProgram(dev, *cs, bytecode_span, {});
            });
        }

        // The shader object of translation `tc` for compute PSO `pso`'s layout, shared by the PSOs (and variants)
        // with the same SPIR-V and bindings; its driver compile runs on the backend's pool.
        std::shared_ptr<ComputeShaderObject> computeShaderObject(Device& dev, const PipelineStateObj& pso,
                                                                 std::shared_ptr<const TranslatedCompute> tc)
        {
            VkBackend& vk = *dev.vk;
            const shader::CompiledSpirv* spirv = &tc->compiled.spirv;
            const bool any_bindless = pso.has_bindless_resources || pso.has_bindless_samplers;
            const uint32_t pipeline_set_count = any_bindless ? kComputeSets : 1u;
            const std::array<VkDescriptorSetLayout, kComputeSets> pipeline_sets = {
                pso.set_layout, pso.has_bindless_resources ? dev.bindless_res_set_layout : dev.empty_set_layout,
                pso.has_bindless_samplers ? dev.bindless_smp_set_layout : dev.empty_set_layout};
            const uint8_t bindless_flags =
                (pso.has_bindless_resources ? 1u : 0u) | (pso.has_bindless_samplers ? 2u : 0u);
            VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, kComputePushDwords * 4};

            // Translated code maps wave lane i to subgroup invocation i.
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{};
            sg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
            sg.requiredSubgroupSize = pso.wave_size;
            VkShaderCreateInfoEXT si{};
            si.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
            si.pNext = &sg;
            // Full subgroups need the X dimension to be a multiple of the wave; smaller groups run one partial
            // wave, as on the hardware.
            if (spirv->local_size[0] % pso.wave_size == 0)
            {
                si.flags = VK_SHADER_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
            }
            si.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            si.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
            si.codeSize = spirv->words.size() * sizeof(uint32_t);
            si.pCode = spirv->words.data();
            si.pName = "main";
            si.setLayoutCount = pipeline_set_count;
            si.pSetLayouts = pipeline_sets.data();
            si.pushConstantRangeCount = 1;
            si.pPushConstantRanges = &pc;

            // Identically defined set layouts are interchangeable, so the binding definitions stand in for the layout.
            uint64_t shader_key = tc->spirv_hash;
            shader_key = fnv1a(&si.flags, sizeof(si.flags), shader_key);
            shader_key = fnv1a(&pso.wave_size, sizeof(pso.wave_size), shader_key);
            shader_key = fnv1a(&bindless_flags, sizeof(bindless_flags), shader_key);
            for (const auto& b : pso.plan.bindings)
            {
                if (!b.is_array)
                {
                    const uint32_t def[3] = {b.binding, static_cast<uint32_t>(vkDescriptorType(b.kind)), 1u};
                    shader_key = fnv1a(def, sizeof(def), shader_key);
                }
            }

            {
                std::unique_lock lock(dev.shader_mutex);
                for (;;)
                {
                    if (auto it = dev.compute_shaders.find(shader_key); it != dev.compute_shaders.end())
                    {
                        if (auto shared = it->second.lock())
                        {
                            return shared;
                        }
                    }
                    if (dev.compute_shaders_in_flight.insert(shader_key).second)
                    {
                        break;
                    }
                    dev.compute_shaders_cv.wait(lock);
                }
            }

            struct ComputeInFlightGuard
            {
                Device& dev;
                uint64_t key;
                bool done{false};
                ~ComputeInFlightGuard()
                {
                    if (!done)
                    {
                        std::lock_guard lock(dev.shader_mutex);
                        dev.compute_shaders_in_flight.erase(key);
                        dev.compute_shaders_cv.notify_all();
                    }
                }
            } in_flight_guard{dev, shader_key};

            noteUniqueShaderObject();
            auto object = std::make_shared<ComputeShaderObject>();
            object->vk = &vk;
            // The driver compile runs on the backend's pool; the first dispatch that binds the shader waits for it.
            psoCompileBegin();
            object->async = vk.compileAsync(
                // The translation is shared and cached; holding it costs nothing, a copy of its SPIR-V per queued
                // compile added up to gigabytes.
                [&vk, si, tc, sets = pipeline_sets, pc, required = sg, blocks = spirv->dispatch_blocks,
                 code_hash = pso.code_hash]() mutable {
                    const auto& code = tc->compiled.spirv.words;
                    const auto& program = tc->program;
                    const auto& bytecode = tc->bytecode;
                    si.pNext = &required;
                    si.pCode = code.data();
                    si.pSetLayouts = sets.data();
                    si.pPushConstantRanges = &pc;
                    aftermathNoteShader(code, code_hash, si.stage);
                    VkShaderEXT shader = VK_NULL_HANDLE;
                    const auto started = std::chrono::steady_clock::now();
                    const VkResult r = vk.createShader(si, blocks, &shader);
                    logSlowCompile(code_hash, code.size(), started);
                    if (r != VK_SUCCESS)
                    {
                        AME_LOG_WARN("d3d12_xs", "CreateComputePipelineState: vkCreateShadersEXT failed (%d) (CS %016llx)",
                                     r, static_cast<unsigned long long>(code_hash));
                        shaderDumpRecord(program, bytecode, code, "vkCreateShadersEXT failed (" + std::to_string(r) + ")");
                        shader = VK_NULL_HANDLE;
                    }
                    psoCompileEnd(r != VK_SUCCESS);
                    return shader;
                });
            {
                std::lock_guard lock(dev.shader_mutex);
                dev.compute_shaders[shader_key] = object;
                dev.compute_shaders_in_flight.erase(shader_key);
                in_flight_guard.done = true;
            }
            dev.compute_shaders_cv.notify_all();
            return object;
        }

        // Builds the Vulkan side of a compute PSO. A program that does not translate yet still yields a PSO
        // (logged) whose dispatches are skipped, so titles keep booting.
        void buildComputePipeline(Device& dev, PipelineStateObj& pso, const uint8_t* bytecode, size_t size)
        {
            auto tc = translateCompute(dev, bytecode, size);
            if (!tc)
            {
                return;
            }
            pso.program = tc->program;
            pso.code_hash = shader::programCodeHash(pso.program.code);
            gpuProfileNoteProgram(pso.code_hash, tc->compiled.spirv);
            pso.wave_size = tc->program.wave32 ? 32 : 64;
            if (tc->program.wave32)
            {
                pso.g.packet[4] |= kComputePsoWave32Flag;
            }
            const shader::CompiledSpirv* spirv = &tc->compiled.spirv;
            pso.plan = tc->compiled.plan;

            VkBackend& vk = *dev.vk;
            // Without 64-wide subgroups wave64 programs come out dual-banked for 32-wide ones.
            pso.wave_size = spirv->subgroup_size;
            if (!vk.supportsSubgroupSize(pso.wave_size))
            {
                AME_LOG_WARN("d3d12_xs", "CreateComputePipelineState: %s cannot run wave%u code",
                             vk.deviceName().c_str(), pso.wave_size);
                return;
            }

            pso.has_bindless_resources = pso.plan.hasBindlessResources();
            pso.has_bindless_samplers = pso.plan.hasBindlessSamplers();
            pso.has_bindless_storage_images =
                std::any_of(pso.plan.bindings.begin(), pso.plan.bindings.end(), [](const auto& b) {
                    return b.is_array && b.kind == shader::ResourceKind::storage_image;
                });
            const bool any_bindless = pso.has_bindless_resources || pso.has_bindless_samplers;

            std::vector<VkDescriptorSetLayoutBinding> bindings;
            // Compute layouts differ from graphics ones in their stage flags, so they get their own key space.
            uint64_t layout_key = fnv1a("compute", 7);
            for (const auto& b : pso.plan.bindings)
            {
                if (b.is_array)
                {
                    pso.binding_counts.push_back(0u);
                    continue;
                }
                VkDescriptorSetLayoutBinding lb{};
                lb.binding = b.binding;
                lb.descriptorType = vkDescriptorType(b.kind);
                lb.descriptorCount = 1u;
                lb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                bindings.push_back(lb);
                pso.binding_counts.push_back(1u);
                const uint32_t def[3] = {lb.binding, static_cast<uint32_t>(lb.descriptorType), lb.descriptorCount};
                layout_key = fnv1a(def, sizeof(def), layout_key);
            }
            const uint8_t bindless_flags =
                (pso.has_bindless_resources ? 1u : 0u) | (pso.has_bindless_samplers ? 2u : 0u);
            if (any_bindless)
            {
                layout_key = fnv1a(&bindless_flags, sizeof(bindless_flags), layout_key);
            }
            const VkDescriptorSetLayout res_heap_layout =
                pso.has_bindless_resources ? dev.bindless_res_set_layout : VK_NULL_HANDLE;
            const VkDescriptorSetLayout smp_heap_layout =
                pso.has_bindless_samplers ? dev.bindless_smp_set_layout : VK_NULL_HANDLE;
            // User SGPR values (root tables, constants) plus DispatchX thread-dimension bounds; see command_execute.cpp.
            VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, kComputePushDwords * 4};
            std::array<VkDescriptorSetLayout, kComputeSets> pipeline_sets{};
            const uint32_t pipeline_set_count = any_bindless ? kComputeSets : 1u;
            {
                std::lock_guard lock(dev.shader_mutex);
                if (any_bindless && dev.empty_set_layout == VK_NULL_HANDLE)
                {
                    VkDescriptorSetLayoutCreateInfo edl{};
                    edl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
                    edl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
                    vkCreateDescriptorSetLayout(vk.device(), &edl, nullptr, &dev.empty_set_layout);
                }
                if (auto it = dev.set_layouts.find(layout_key); it != dev.set_layouts.end())
                {
                    pso.set_layout = it->second;
                    pso.pipeline_layout = dev.pipeline_layouts.at(layout_key);
                }
                else
                {
                    VkDescriptorSetLayoutCreateInfo dl{};
                    dl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
                    dl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
                    dl.bindingCount = static_cast<uint32_t>(bindings.size());
                    dl.pBindings = bindings.data();
                    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
                    if (vkCreateDescriptorSetLayout(vk.device(), &dl, nullptr, &set_layout) != VK_SUCCESS)
                    {
                        AME_LOG_WARN("d3d12_xs", "CreateComputePipelineState: descriptor set layout creation failed");
                        return;
                    }
                    pipeline_sets = {set_layout,
                                     pso.has_bindless_resources ? res_heap_layout : dev.empty_set_layout,
                                     pso.has_bindless_samplers ? smp_heap_layout : dev.empty_set_layout};
                    VkPipelineLayoutCreateInfo pl{};
                    pl.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
                    pl.setLayoutCount = pipeline_set_count;
                    pl.pSetLayouts = pipeline_sets.data();
                    pl.pushConstantRangeCount = 1;
                    pl.pPushConstantRanges = &pc;
                    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
                    if (vkCreatePipelineLayout(vk.device(), &pl, nullptr, &pipeline_layout) != VK_SUCCESS)
                    {
                        vkDestroyDescriptorSetLayout(vk.device(), set_layout, nullptr);
                        return;
                    }
                    dev.set_layouts.emplace(layout_key, set_layout);
                    dev.pipeline_layouts.emplace(layout_key, pipeline_layout);
                    pso.set_layout = set_layout;
                    pso.pipeline_layout = pipeline_layout;
                }
                pipeline_sets = {pso.set_layout,
                                 pso.has_bindless_resources ? res_heap_layout : dev.empty_set_layout,
                                 pso.has_bindless_samplers ? smp_heap_layout : dev.empty_set_layout};
            }
            vk.vkGetDescriptorSetLayoutSizeEXT(vk.device(), pso.set_layout, &pso.set_layout_size);
            for (const auto& b : pso.plan.bindings)
            {
                VkDeviceSize off = 0;
                if (!b.is_array)
                {
                    vk.vkGetDescriptorSetLayoutBindingOffsetEXT(vk.device(), pso.set_layout, b.binding, &off);
                }
                pso.binding_offsets.push_back(off);
            }

            pso.translation = tc;
            pso.class_bindings = shader::imageClassBindings(pso.plan);
            pso.compute_shader = computeShaderObject(dev, pso, tc);
            if (pso.class_bindings != 0u)
            {
                for (const shader::ImageClasses& classes : knownImageVariants(dev, tc->program_key))
                {
                    computeShaderVariant(dev, pso, classes, false);
                }
            }
        }

        Md5Digest imageVariantIndexKey(const Md5Digest& program_key)
        {
            Md5 h;
            h.update("image variants").update(program_key.data(), program_key.size());
            return h.finish();
        }

        // The entry of `program_key` in dev.image_variants, loaded from the translation store on first use.
        std::vector<shader::ImageClasses>& imageVariantEntry(Device& dev, const Md5Digest& program_key,
                                                             std::unique_lock<std::mutex>& lock)
        {
            if (auto it = dev.image_variants.find(program_key); it != dev.image_variants.end())
            {
                return it->second;
            }
            std::vector<shader::ImageClasses> loaded;
            lock.unlock();
            if (dev.translation_store.enabled())
            {
                if (const auto payload = dev.translation_store.load(imageVariantIndexKey(program_key));
                    payload && payload->size() % sizeof(shader::ImageClasses) == 0u)
                {
                    loaded.resize(payload->size() / sizeof(shader::ImageClasses));
                    std::memcpy(loaded.data(), payload->data(), payload->size());
                }
            }
            lock.lock();
            return dev.image_variants.try_emplace(program_key, std::move(loaded)).first->second;
        }

    } // namespace

    std::vector<shader::ImageClasses> knownImageVariants(Device& dev, const Md5Digest& program_key)
    {
        std::unique_lock lock(dev.image_variant_mutex);
        return imageVariantEntry(dev, program_key, lock);
    }

    void noteImageVariant(Device& dev, const Md5Digest& program_key, const shader::ImageClasses& classes)
    {
        std::unique_lock lock(dev.image_variant_mutex);
        std::vector<shader::ImageClasses>& known = imageVariantEntry(dev, program_key, lock);
        if (std::find(known.begin(), known.end(), classes) != known.end())
        {
            return;
        }
        known.push_back(classes);
        if (dev.translation_store.enabled())
        {
            const auto* bytes = reinterpret_cast<const uint8_t*>(known.data());
            dev.translation_store.store(imageVariantIndexKey(program_key),
                                        std::span(bytes, known.size() * sizeof(shader::ImageClasses)));
        }
    }

    std::shared_ptr<ShaderVariant> computeShaderVariant(Device& dev, PipelineStateObj& pso,
                                                        const shader::ImageClasses& classes, bool urgent)
    {
        std::shared_ptr<ShaderVariant> v;
        {
            std::lock_guard lock(pso.variant_mutex);
            std::shared_ptr<ShaderVariant>& slot = pso.variants[classes];
            if (slot)
            {
                return slot;
            }
            slot = v = std::make_shared<ShaderVariant>();
            // The job keeps the PSO (and so `v`, in its variants) alive.
            objectAddRef(pso.refCount());
            variantCompileBegin();
            v->build = dev.vk->compileAsync([&dev, p = &pso, raw = v.get(), base = pso.translation, classes,
                                             urgent]() -> VkShaderEXT {
                std::shared_ptr<ComputeShaderObject> made;
                if (base)
                {
                    if (auto tc = translateComputeProgram(dev, base->program, base->bytecode, classes))
                    {
                        made = computeShaderObject(dev, *p, std::move(tc));
                    }
                }
                const VkShaderEXT shader = !made ? VK_NULL_HANDLE : made->async ? made->async->wait(urgent) : made->shader;
                if (shader == VK_NULL_HANDLE)
                {
                    AME_LOG_WARN("d3d12_xs", "CS %016llx: variant for image classes (u32 %llx, i32 %llx, f32 %llx) "
                                             "failed; its dispatches are skipped",
                                 static_cast<unsigned long long>(p->code_hash),
                                 static_cast<unsigned long long>(classes.u32),
                                 static_cast<unsigned long long>(classes.i32),
                                 static_cast<unsigned long long>(classes.f32));
                }
                raw->compute = std::move(made);
                variantCompileEnd(shader == VK_NULL_HANDLE);
                objRelease(p);
                return shader;
            });
        }
        const CompileCounts pending = variantCompileCounts();
        AME_LOG_INFO("d3d12_xs", "CS %016llx: variant for image classes (u32 %llx, i32 %llx, f32 %llx) %s; %llu "
                                 "variant compiles pending",
                     static_cast<unsigned long long>(pso.code_hash), static_cast<unsigned long long>(classes.u32),
                     static_cast<unsigned long long>(classes.i32), static_cast<unsigned long long>(classes.f32),
                     urgent ? "needed by a dispatch" : "started at PSO creation (needed in an earlier run)",
                     static_cast<unsigned long long>(pending.requested - pending.finished));
        if (urgent)
        {
            dev.vk->prioritizeCompile(v->build);
            if (pso.translation)
            {
                noteImageVariant(dev, pso.translation->program_key, classes);
            }
        }
        return v;
    }

    namespace
    {
        Hresult AME_WINABI devCreateComputePipelineState(Device* self, const ComputePipelineStateDesc* desc,
                                                             const Guid* riid, void** out)
        {
            if (!desc)
            {
                return kHrInvalidArg;
            }
            return createComputePso(self, *desc, riid, out);
        }

        Hresult AME_WINABI dev_create_compute_pipeline_state_x(Device* self, const ComputePipelineStateDesc* desc,
                                                               uint32_t /*num_ext*/, const void* /*ext*/,
                                                               const Guid* riid, void** out)
        {
            // The extended descs only carry shader limits (D3D12XBOX_COMPUTE_SHADER_LIMITS_DESC).
            return devCreateComputePipelineState(self, desc, riid, out);
        }

        // DeserializeGraphics/ComputePipelineStateX carry console GPU instructions and register packets from the
        // title's offline .d3d12PipelineCache, and CreateDerivedGraphicsPipelineStateX derives from such a PSO. GTA 6
        // skips a cache entry (or re-creates the PSO from its stream) on any failure HRESULT except the four DXGI
        // device-lost codes, so its PSOs are rebuilt from DXBC bytecode instead.
        Hresult AME_WINABI dev_no_serialized_pso(Device* /*self*/, const void* /*desc*/, const Guid* /*riid*/, void** out)
        {
            if (out)
            {
                *out = nullptr;
            }
            return kHrNotImpl;
        }

        Hresult AME_WINABI dev_no_derived_pso(Device* /*self*/, void* /*src*/, uint32_t /*count*/, const void* /*descs*/,
                                              const Guid* /*riid*/, void** out)
        {
            if (out)
            {
                *out = nullptr;
            }
            return kHrNotImpl;
        }

        Hresult AME_WINABI dev_get_device_removed_reason(Device* self)
        {
            return self->vk->deviceLost() ? kHrDeviceHung : kHrOk;
        }

        const uint64_t* deviceTable()
        {
            static const FunctionTable<slots::ID3D12Device11> table = [] {
                FunctionTable<slots::ID3D12Device11> t;
                addObjectMethods<Device>(t);
                t.impl<slots::ID3D12Device::GetNodeCount, &dev_get_node_count>();
                t.impl<slots::ID3D12Device::CreateCommandQueue, &dev_create_command_queue>();
                t.impl<slots::ID3D12Device::CreateCommandAllocator, &dev_create_command_allocator>();
                t.impl<slots::ID3D12Device::CreateComputePipelineState, &devCreateComputePipelineState>();
                t.impl<slots::ID3D12Device::CreateCommandList, &dev_create_command_list>();
                t.impl<slots::ID3D12Device::CreateDescriptorHeap, &dev_create_descriptor_heap>();
                t.impl<slots::ID3D12Device::GetDescriptorHandleIncrementSize, &dev_get_descriptor_handle_increment_size>();
                t.impl<slots::ID3D12Device::CreateRootSignature, &dev_create_root_signature>();
                t.impl<slots::ID3D12Device::CreateConstantBufferView, &dev_create_constant_buffer_view>();
                t.impl<slots::ID3D12Device::CreateShaderResourceView, &dev_create_shader_resource_view>();
                t.impl<slots::ID3D12Device::CreateUnorderedAccessView, &dev_create_unordered_access_view>();
                t.impl<slots::ID3D12Device::CreateRenderTargetView, &dev_create_render_target_view>();
                t.impl<slots::ID3D12Device::CreateDepthStencilView, &dev_create_depth_stencil_view>();
                t.impl<slots::ID3D12Device::CreateSampler, &dev_create_sampler>();
                t.impl<slots::ID3D12Device::CreateGraphicsPipelineState, &devCreateGraphicsPipelineState>();
                t.impl<slots::ID3D12Device::CreateGraphicsPipelineStateX, &devCreateGraphicsPipelineStateX>();
                t.impl<slots::ID3D12Device2::CreatePipelineState, &devCreatePipelineState>();
                t.stub<slots::ID3D12Device::CreateDerivedGraphicsPipelineStateX, &dev_no_derived_pso>();
                t.stub<slots::ID3D12Device::DeserializeGraphicsPipelineStateX, &dev_no_serialized_pso>();
                t.stub<slots::ID3D12Device::DeserializeComputePipelineStateX, &dev_no_serialized_pso>();
                t.impl<slots::ID3D12Device::CopyDescriptors, &dev_copy_descriptors>();
                t.impl<slots::ID3D12Device::CopyDescriptorsSimple, &dev_copy_descriptors_simple>();
                t.impl<slots::ID3D12Device::GetResourceAllocationInfo, &dev_get_resource_allocation_info>();
                t.impl<slots::ID3D12Device::GetCopyableFootprints, &dev_get_copyable_footprints>();
                t.impl<slots::ID3D12Device4::GetResourceAllocationInfo1, &dev_get_resource_allocation_info1>();
                t.impl<slots::ID3D12Device::GetCustomHeapProperties, &dev_get_custom_heap_properties>();
                t.impl<slots::ID3D12Device::CreateCommittedResource, &dev_create_committed_resource>();
                // D3D12XBOX_RESOURCE_DESC starts with D3D12_RESOURCE_DESC followed by D3D12XBOX_DCC_OPTIONS.
                t.impl<slots::ID3D12Device::CreateCommittedResourceX, &dev_create_committed_resource>();
                t.impl<slots::ID3D12Device4::CreateCommittedResource1, &dev_create_committed_resource1>();
                t.impl<slots::ID3D12Device8::CreateCommittedResource2, &dev_create_committed_resource2>();
                t.impl<slots::ID3D12Device::CreateHeap, &dev_create_heap>();
                t.impl<slots::ID3D12Device::CreatePlacedResource, &dev_create_placed_resource>();
                t.stub<slots::ID3D12Device::MakeResident, &dev_make_resident>();
                t.stub<slots::ID3D12Device::Evict, &dev_make_resident>();
                t.impl<slots::ID3D12Device::CreateFence, &dev_create_fence>();
                t.impl<slots::ID3D12Device::CreateQueryHeap, &dev_create_query_heap>();
                t.impl<slots::ID3D12Device::GetDeviceRemovedReason, &dev_get_device_removed_reason>();
                t.stub<slots::ID3D12Device::SetStablePowerState, &dev_ok>();
                t.impl<slots::ID3D12Device::CreateCommandSignature, &dev_create_command_signature>();
                t.impl<slots::ID3D12Device::CreatePlacedResourceX, &dev_create_placed_resource_x>();
                t.impl<slots::ID3D12Device::CreateCommandQueueX, &dev_create_command_queue_x>();
                t.stub<slots::ID3D12Device::SetDriverHintX, &dev_set_driver_hint_x>();
                t.stub<slots::ID3D12Device::SetHangCallbacksX, &dev_void_noop>();
                t.stub<slots::ID3D12Device::SetDebugFlagsX, &dev_void_noop>();
                t.impl<slots::ID3D12Device::CreateSamplerX, &dev_create_sampler_x>();
                t.impl<slots::ID3D12Device::CreateComputePipelineStateX, &dev_create_compute_pipeline_state_x>();
                t.impl<slots::ID3D12Device::GetGpuHardwareConfigurationX, &dev_get_gpu_hardware_configuration_x>();
                t.impl<slots::ID3D12Device::CreatePlacedRawShaderResourceViewX, &dev_create_placed_raw_srv_x>();
                t.impl<slots::ID3D12Device::CreatePlacedRawUnorderedAccessViewX, &dev_create_placed_raw_uav_x>();
                t.impl<slots::ID3D12Device8::GetResourceAllocationInfo2, &dev_get_resource_allocation_info2>();
                t.impl<slots::ID3D12Device8::GetCopyableFootprints1, &dev_get_copyable_footprints1>();
                t.stub<slots::ID3D12Device::SetGpuMemoryPriorityX, &dev_ok>();
                t.impl<slots::ID3D12Device::CreateCommandListX, &dev_create_command_list_x>();
                t.impl<slots::ID3D12Device::RegisterPagePoolX, &devRegisterPagePoolX>();
                t.impl<slots::ID3D12Device8::RegisterPagePool2X, &devRegisterPagePool2X>();
                t.impl<slots::ID3D12Device::UnregisterPagePoolX, &devUnregisterPagePoolX>();
                t.impl<slots::ID3D12Device::SetFrameIntervalX, &devSetFrameIntervalX>();
                t.stub<slots::ID3D12Device::ScheduleFrameEventX, &devScheduleFrameEventX>();
                t.impl<slots::ID3D12Device::WaitFrameEventX, &devWaitFrameEventX>();
                t.impl<slots::ID3D12Device::GetFrameStatisticsX, &devGetFrameStatisticsX>();
                t.impl<slots::ID3D12Device10::CreateCommittedResource3, &dev_create_committed_resource3>();
                t.impl<slots::ID3D12Device11::CreatePlacedResourceX1, &dev_create_placed_resource_x1>();
                return t;
            }();
            return reinterpret_cast<const uint64_t*>(table.address());
        }

        VkConfig configFromEnvironment(bool capture_tool)
        {
            VkConfig cfg{};
            if (capture_tool)
            {
                // RenderDoc delimits frames by presents on the device it captures, and the window may be served by
                // another GPU (relay). Present every frame to a headless surface on the render device instead; the
                // window stays black while a capture tool is loaded.
                cfg.instance_extensions = {VK_KHR_SURFACE_EXTENSION_NAME, VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME};
                cfg.offscreen_surface = true;
                cfg.capture_replay = true;
                cfg.create_surface = [](VkInstance instance) {
                    auto create = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(
                        vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT"));
                    VkHeadlessSurfaceCreateInfoEXT ci{};
                    ci.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;
                    VkSurfaceKHR surface = VK_NULL_HANDLE;
                    if (!create || create(instance, &ci, nullptr, &surface) != VK_SUCCESS)
                    {
                        AME_LOG_WARN("d3d12_xs", "headless surface creation failed%s", "");
                        return VkSurfaceKHR{VK_NULL_HANDLE};
                    }
                    return surface;
                };
                cfg.destroy_surface = [](VkInstance instance, VkSurfaceKHR surface) {
                    vkDestroySurfaceKHR(instance, surface, nullptr);
                };
            }
            cfg.preferred_device = ame::config().vk.device;
            cfg.validation = ame::config().vk.validation;
            // The title's one window (user32 HLE) is the host window; without one, d3d12_xs runs headless.
            if (platform::HostWindow* win = capture_tool ? nullptr : environment().window)
            {
                cfg.instance_extensions = win->vulkanInstanceExtensions();
                if (!cfg.instance_extensions.empty())
                {
                    cfg.create_surface = [win](VkInstance instance) {
                        std::string err;
                        const uint64_t surface = win->createVulkanSurface(instance, &err);
                        if (surface == 0)
                        {
                            AME_LOG_WARN("d3d12_xs", "window surface creation failed: %s", err.c_str());
                        }
                        return reinterpret_cast<VkSurfaceKHR>(surface);
                    };
                    cfg.destroy_surface = [win](VkInstance instance, VkSurfaceKHR surface) {
                        win->destroyVulkanSurface(instance, reinterpret_cast<uint64_t>(surface));
                    };
                }
            }
            return cfg;
        }
    } // namespace

    Hresult createComputePso(Device* self, const ComputePipelineStateDesc& desc, const Guid* riid, void** out)
    {
        if (!desc.cs.bytecode || desc.cs.length == 0)
        {
            return kHrInvalidArg;
        }
        auto* pso = new PipelineStateObj();
        initObject(*pso, self, reinterpret_cast<uint64_t>(pipelineStateTable()));
        if (desc.root_signature)
        {
            pso->root_signature = guestCast<RootSignatureObj>(reinterpret_cast<void*>(desc.root_signature));
            objectAddRef(pso->root_signature->refCount());
        }
        psoCompileBegin();
        buildComputePipeline(*self, *pso, reinterpret_cast<const uint8_t*>(desc.cs.bytecode), desc.cs.length);
        psoCompileEnd(!pso->compute_shader);
        return returnObject(pso, riid, out);
    }

    const uint64_t* resourceTable() noexcept
    {
        return resourceTableImpl();
    }

    Hresult AME_WINABI d3d12XboxCreateDevice(void* /*adapter*/, const XboxCreateDeviceParameters* params,
                                                const Guid* riid, void** out_device)
    {
        std::lock_guard lock(g_device_mutex);
        if (g_device)
        {
            // The console has one device per process; later calls get the same object.
            if (!out_device)
            {
                return kHrFalse;
            }
            return objQueryInterface(g_device, riid, out_device);
        }
        if (out_device)
        {
            *out_device = nullptr;
        }
        std::string err;
        const bool capture_tool = renderdocLoad(); // before the Vulkan instance, so its layer hooks it
        auto vk = VkBackend::create(configFromEnvironment(capture_tool), &err);
        if (!vk)
        {
            AME_LOG_ERROR("d3d12_xs", "D3D12XboxCreateDevice: %s", err.c_str());
            return kHrDeviceRemoved;
        }
        auto* dev = new Device();
        initObject(*dev, dev, reinterpret_cast<uint64_t>(deviceTable()));
        dev->vk = std::move(vk);
        if (!dev->vk->shaderCacheDir().empty())
        {
            dev->translation_store.open(dev->vk->shaderCacheDir() / "translations", shader::translatorBuildId());
        }
        dev->images = std::make_unique<VkImageCache>(*dev->vk);
        dev->bindless = std::make_unique<BindlessHeapSystem>(*dev);
        {
            VkDescriptorSetLayoutCreateInfo empty_dl{};
            empty_dl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            empty_dl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
            vkCreateDescriptorSetLayout(dev->vk->device(), &empty_dl, nullptr, &dev->empty_set_layout);
            dev->bindless_res_set_layout = dev->bindless->resourceSetLayout();
            dev->bindless_smp_set_layout = dev->bindless->samplerSetLayout();
        }
        dev->vk->setPageSource([](uint64_t va, size_t pages, VkHostPage* out) {
            std::vector<XmemPageView> views(pages);
            const bool all = xmemPageViews(va, pages, views.data());
            for (size_t i = 0; i < pages; ++i)
            {
                out[i] = VkHostPage{views[i].host, views[i].section, views[i].offset};
            }
            return all;
        });
        dev->vk->setRegionSource([](uint64_t va, VkGuestRegion& out) { return guestRegionOf(va, out); });
        dev->vk->setBackingPinHook([](uint64_t host, uint64_t size) { xmemPinBacking(host, size); });
        dev->vk->setHostImportHook([dev](uint64_t va, uint64_t size) {
            if (dev->images)
            {
                dev->images->onHostPointerImported(va, size);
            }
            if (dev->bindless)
            {
                dev->bindless->onHostPointerImported(va, size);
            }
        });
        dev->vk->setLostHook([dev] {
            reportLostSubmissions(*dev->vk);
            // Fence values the GPU would have written (GetGPUAddressX mirrors) read as complete too. On a thread of
            // its own: the loss is noticed under a queue's submit lock, which may be taken with the device lock held.
            std::thread([dev] {
                std::lock_guard lock(dev->mutex);
                for (uint64_t* page : dev->fence_pages)
                {
                    std::fill_n(page, kAllocGranularity / sizeof(uint64_t), UINT64_MAX);
                }
            }).detach();
        });
        dev->images->setAliasSource([](uint64_t va, uint64_t size, std::vector<platform::WriteRange>& out) {
            std::vector<XmemRange> aliases;
            xmemPageAliases(va, size, aliases);
            for (const XmemRange& a : aliases)
            {
                out.push_back({a.va, a.size});
            }
        });
        dev->images->setMappingQuery([](uint64_t va, uint64_t size) {
            switch (xmemRangeMappingState(va, size))
            {
            case XmemMappingState::unmapped: return VkImageCache::RangeMapping::unmapped;
            case XmemMappingState::partial: return VkImageCache::RangeMapping::partial;
            case XmemMappingState::full: return VkImageCache::RangeMapping::full;
            }
            return VkImageCache::RangeMapping::unmapped;
        });
        dev->vk->setGuestDescriber([](uint64_t va) {
            std::string what = xmemDescribe(va);
            if (g_device)
            {
                what += g_device->raw_cells.contains(va) ? ", cell noted" : ", cell not noted";
            }
            return what;
        });
        dev->vk->setRetireHook([dev](uint64_t va, uint64_t size) { dev->raw_cells.changed(va, size); });
        xmemSetGpuAllocHook([](uint64_t va, uint64_t size) {
            if (g_device)
            {
                g_device->raw_cells.note(va, size);
            }
        });
        for (const XmemRange& r : xmemGpuAllocations())
        {
            dev->raw_cells.note(r.va, r.size);
        }
        xmemSetMappingChangeHook([](const XmemRange* ranges, size_t count) {
            if (g_device)
            {
                for (size_t i = 0; i < count; ++i)
                {
                    g_device->raw_cells.changed(ranges[i].va, ranges[i].size);
                }
            }
            if (g_device && g_device->bindless)
            {
                for (size_t i = 0; i < count; ++i)
                {
                    g_device->bindless->onMappingChanged(ranges[i].va, ranges[i].size);
                }
            }
            if (g_device && g_device->vk)
            {
                std::vector<std::pair<uint64_t, uint64_t>> changed(count);
                for (size_t i = 0; i < count; ++i)
                {
                    changed[i] = {ranges[i].va, ranges[i].size};
                }
                g_device->vk->remapped(changed);
            }
            if (g_device && g_device->images)
            {
                for (size_t i = 0; i < count; ++i)
                {
                    g_device->images->mappingChanged(ranges[i].va, ranges[i].size);
                }
            }
        });
        xmemSetPageReleaseHook([](uint64_t host) {
            if (g_device && g_device->vk)
            {
                g_device->vk->releaseHostPage(host);
            }
        });
        // Out-of-line descriptor paths keep CBV/copy writes observable; the inline ones are equivalent.
        dev->g.out_of_line_flags = kOutOfLineFlagsCommon;
        dev->null_cb = guestAlloc(kAllocGranularity);
        dev->g.null_constant_buffer_address = reinterpret_cast<uint64_t>(dev->null_cb);
        AME_LOG_INFO("d3d12_xs", "D3D12XboxCreateDevice(version %u, flags 0x%X) on %s (%s)", params ? params->version : 0,
                     params ? params->create_device_flags : 0, dev->vk->deviceName().c_str(),
                     environment().console == ConsoleModel::series_x ? "Series X" : "Series S");
        if (riid && !iidInChain<Device::Iface>(*riid))
        {
            AME_LOG_WARN("d3d12_xs", "D3D12XboxCreateDevice: unknown IID %s", formatGuid(*riid).c_str());
        }
        g_device = dev;
        presentAttach(*dev);
        if (!out_device)
        {
            return kHrFalse;
        }
        // The global keeps one reference; the caller gets another.
        objectAddRef(dev->refCount());
        *out_device = dev;
        return kHrOk;
    }

    Hresult AME_WINABI d3d12ConfigureVirtualMemoryX(XboxVirtualMemoryConfiguration* config)
    {
        if (!config)
        {
            return kHrInvalidArg;
        }
        // Graphics VAs are title VAs, auto-assigned below the end of the GPU page tables. 4 MiB of page tables
        // (1024 pages of 512 eight-byte PTEs, each PTE a 64 KiB page) cover 32 GiB, less 1/256 of the pages for
        // the directories: the default 5 pages end at the documented 159.375 GiB. Clamped to 1..33 pages, and to
        // the 1 TiB graphics memory may occupy.
        uint32_t pages = config->page_table_memory_4mb_page_count;
        pages = pages == 0 ? 5u : std::clamp(pages, 1u, 33u);
        const uint64_t table_pages = uint64_t{pages} * 1024;
        const uint64_t end = std::min<uint64_t>((table_pages - table_pages / 256) << 25, 1ull << 40);
        config->minimum_valid_graphics_address = 2ull << 30;
        config->maximum_valid_graphics_address = end;
        xmemSetGraphicsAddressEnd(end);
        return kHrOk;
    }

    void d3d12Shutdown() noexcept
    {
        {
            auto& w = waiter();
            std::unique_lock lock(w.mutex);
            w.stop = true;
            w.cv.notify_all();
            if (w.started)
            {
                w.cv.wait_for(lock, std::chrono::seconds(2), [&] { return w.exited; });
            }
            for (auto& p : w.items)
            {
                objRelease(p.fence);
            }
            w.items.clear();
        }
        std::lock_guard lock(g_device_mutex);
        if (g_device)
        {
            g_device->vk->waitIdle();
            // Child objects the title still holds point into the backend; keep the device alive with them
            // and only release the backend's GPU work here.
            g_device = nullptr;
        }
    }
} // namespace ame::xbox::d3d12
