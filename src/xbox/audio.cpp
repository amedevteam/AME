// Console audio: AcpHal.dll (SHAPE XMA contexts decoded on an audio-frame clock thread), xapu.dll and chad.dll.

#include "xbox/hle_com.hpp"
#include "xbox/hle_modules.hpp"
#include "xbox/shape_xma.hpp"
#include "xbox/xapu_opus.hpp"

#include "common/byte_writer.hpp"
#include "platform/host_vm.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>

namespace ame::xbox
{
    namespace
    {
        using ApuAddress = uint32_t;

        constexpr Hresult makeError(uint32_t facility, uint32_t code)
        {
            return static_cast<Hresult>(0x80000000u | (facility << 16) | code);
        }

        // apu.h
        constexpr uint32_t kFacilityApu = 0xACA;
        constexpr Hresult kHrApuHeapAlreadyAllocated = makeError(kFacilityApu, 0x001);
        constexpr uint32_t kApuAllocCached = 0x1;
        constexpr uint32_t kApuAllocNonCached = 0x2;

        // acphal.h
        constexpr uint32_t kFacilityAcp = 0xAC8;
        constexpr Hresult kHrAcpAlreadyAllocated = makeError(kFacilityAcp, 0x001);
        constexpr Hresult kHrAcpNotAllocated = makeError(kFacilityAcp, 0x002);
        constexpr Hresult kHrAcpAlreadyConnected = makeError(kFacilityAcp, 0x009);
        constexpr Hresult kHrAcpNotConnected = makeError(kFacilityAcp, 0x00a);
        constexpr Hresult kHrAcpStillConnected = makeError(kFacilityAcp, 0x010);

        constexpr uint32_t kAcpMaxXmaContexts = 512;
        constexpr uint32_t kAcpMaxPcmContexts = 3584;
        constexpr uint32_t kAcpMaxSrcContexts = 4096;
        constexpr uint32_t kAcpMaxEqCompContexts = 4096;
        constexpr uint32_t kAcpMaxFiltVolContexts = 4096;
        constexpr uint32_t kAcpMaxDmaContexts = 4096;

        // C_ASSERTed context sizes from the shape*context.h headers.
        constexpr uint32_t kSrcContextSize = 32;
        constexpr uint32_t kEqCompContextSize = 160;
        constexpr uint32_t kFiltVolContextSize = 32;
        constexpr uint32_t kDmaContextSize = 16;
        constexpr uint32_t kXmaContextSize = 64;
        constexpr uint32_t kPcmContextSize = 32;

        // apucreateheap.md: without ApuCreateHeap the first APU/ACP call creates a 64 MB cached heap and a ~1 MB
        // non-cached one, which acphalallocateshapecontexts.md says fits the maximum of every context type.
        constexpr uint32_t kDefaultCachedHeap = 64u * 1024 * 1024;
        constexpr uint32_t kMaxShapeContextBytes =
            kAcpMaxSrcContexts * kSrcContextSize + kAcpMaxEqCompContexts * kEqCompContextSize +
            kAcpMaxFiltVolContexts * kFiltVolContextSize + kAcpMaxDmaContexts * kDmaContextSize +
            kAcpMaxXmaContexts * kXmaContextSize + kAcpMaxPcmContexts * kPcmContextSize;
        constexpr uint32_t kDefaultNonCachedHeap = (kMaxShapeContextBytes + 0x1FFFFu) & ~0xFFFFu;
        // APU addresses start above zero so a null APU address stays distinguishable.
        constexpr ApuAddress kApuBase = 0x00100000;
        constexpr uint64_t kApuPageSize = 64 * 1024;

        struct ApuHeap
        {
            uint8_t* base{nullptr};
            uint32_t size{0};
            uint32_t cached_size{0};
            std::map<uint32_t, uint32_t> free_by_offset{}; // offset -> size
            std::map<uint32_t, uint32_t> used{};           // offset -> size
        };

        struct ApuState
        {
            std::mutex mutex{};
            ApuHeap heap{};
        };

        ApuState& apu()
        {
            static ApuState st{};
            return st;
        }

        bool createHeapLocked(ApuHeap& heap, uint32_t cached, uint32_t non_cached)
        {
            if (heap.base)
            {
                return false;
            }
            // Each part rounds up to whole 64 KiB pages. The docs do not state it, but GTA 6 depends on it: its
            // non-cached size fits its 2,240,000-byte allocation, not also its 350 XMA contexts.
            const uint32_t cached_size = static_cast<uint32_t>(alignUp(cached, kApuPageSize));
            const auto total = static_cast<uint32_t>(alignUp(uint64_t{cached_size} + non_cached, kApuPageSize));
            void* mem = platform::vmReserveAligned(total, kPageSize);
            if (!mem || !platform::vmCommit(mem, total, platform::VmProt::read | platform::VmProt::write))
            {
                return false;
            }
            heap.base = static_cast<uint8_t*>(mem);
            heap.size = total;
            heap.cached_size = cached_size;
            // Cached and non-cached parts are separate free ranges so each allocation class stays in its part.
            if (heap.cached_size)
            {
                heap.free_by_offset[0] = heap.cached_size;
            }
            if (total > heap.cached_size)
            {
                heap.free_by_offset[heap.cached_size] = total - heap.cached_size;
            }
            return true;
        }

        bool ensureHeapLocked(ApuHeap& heap)
        {
            return heap.base || createHeapLocked(heap, kDefaultCachedHeap, kDefaultNonCachedHeap);
        }

        ApuAddress apuAddressOfLocked(const ApuHeap& heap, const void* ptr)
        {
            return kApuBase + static_cast<ApuAddress>(static_cast<const uint8_t*>(ptr) - heap.base);
        }

        void* heapAllocLocked(ApuHeap& heap, uint32_t size, uint32_t alignment, bool non_cached)
        {
            if (!ensureHeapLocked(heap))
            {
                return nullptr;
            }
            for (auto it = heap.free_by_offset.begin(); it != heap.free_by_offset.end(); ++it)
            {
                const bool in_non_cached = it->first >= heap.cached_size;
                if (in_non_cached != non_cached)
                {
                    continue;
                }
                // Alignment applies to the APU address (apuisvirtualaddressvalid.md checks it there).
                const uint32_t apu_start = static_cast<uint32_t>(alignUp(uint64_t{kApuBase} + it->first, alignment));
                const uint32_t start = apu_start - kApuBase;
                const uint32_t end = it->first + it->second;
                if (start > end || end - start < size)
                {
                    continue;
                }
                const uint32_t free_off = it->first;
                heap.free_by_offset.erase(it);
                if (start > free_off)
                {
                    heap.free_by_offset[free_off] = start - free_off;
                }
                if (end > start + size)
                {
                    heap.free_by_offset[start + size] = end - (start + size);
                }
                heap.used[start] = size;
                std::memset(heap.base + start, 0, size);
                return heap.base + start;
            }
            return nullptr;
        }

        bool heapOwnsLocked(const ApuHeap& heap, const void* ptr, uint32_t& offset)
        {
            const auto* p = static_cast<const uint8_t*>(ptr);
            if (!heap.base || p < heap.base || p >= heap.base + heap.size)
            {
                return false;
            }
            // Any address inside a live allocation is valid, not just its start.
            const auto off = static_cast<uint32_t>(p - heap.base);
            auto it = heap.used.upper_bound(off);
            if (it == heap.used.begin())
            {
                return false;
            }
            --it;
            if (off >= it->first + it->second)
            {
                return false;
            }
            offset = off;
            return true;
        }

        void heapFreeLocked(ApuHeap& heap, const void* ptr)
        {
            if (!heap.base || ptr < heap.base || ptr >= heap.base + heap.size)
            {
                return;
            }
            const auto off = static_cast<uint32_t>(static_cast<const uint8_t*>(ptr) - heap.base);
            auto it = heap.used.find(off);
            if (it == heap.used.end())
            {
                return;
            }
            uint32_t start = off;
            uint32_t size = it->second;
            heap.used.erase(it);
            // Coalesce with neighbours inside the same (cached / non-cached) part.
            auto next = heap.free_by_offset.lower_bound(start);
            if (next != heap.free_by_offset.end() && next->first == start + size &&
                (next->first >= heap.cached_size) == (start >= heap.cached_size))
            {
                size += next->second;
                heap.free_by_offset.erase(next);
            }
            auto prev = heap.free_by_offset.lower_bound(start);
            if (prev != heap.free_by_offset.begin())
            {
                --prev;
                if (prev->first + prev->second == start &&
                    (prev->first >= heap.cached_size) == (start >= heap.cached_size))
                {
                    start = prev->first;
                    size += prev->second;
                    heap.free_by_offset.erase(prev);
                }
            }
            heap.free_by_offset[start] = size;
        }

        Hresult AME_WINABI hle_apu_create_heap(uint32_t cached_size, uint32_t non_cached_size)
        {
            if (cached_size == 0)
            {
                return kHrInvalidArg;
            }
            auto& st = apu();
            std::lock_guard lock(st.mutex);
            if (st.heap.base)
            {
                return kHrApuHeapAlreadyAllocated;
            }
            const uint32_t non_cached = non_cached_size ? non_cached_size : kDefaultNonCachedHeap;
            return createHeapLocked(st.heap, cached_size, non_cached) ? kHrOk : kHrOutOfMemory;
        }

        Hresult AME_WINABI hle_apu_alloc(void** virtual_address, ApuAddress* physical_address, uint32_t size,
                                         uint32_t alignment, uint32_t flags)
        {
            if (virtual_address)
            {
                *virtual_address = nullptr;
            }
            if (physical_address)
            {
                *physical_address = 0;
            }
            const bool bad_alignment = alignment < 4 || (alignment & (alignment - 1)) != 0;
            if (!virtual_address || size == 0 || bad_alignment ||
                (flags != kApuAllocCached && flags != kApuAllocNonCached))
            {
                return kHrInvalidArg;
            }
            auto& st = apu();
            std::lock_guard lock(st.mutex);
            void* ptr = heapAllocLocked(st.heap, size, alignment, flags == kApuAllocNonCached);
            if (!ptr)
            {
                return kHrOutOfMemory;
            }
            *virtual_address = ptr;
            if (physical_address)
            {
                *physical_address = apuAddressOfLocked(st.heap, ptr);
            }
            return kHrOk;
        }

        void AME_WINABI hle_apu_free(void* virtual_address)
        {
            auto& st = apu();
            std::lock_guard lock(st.mutex);
            heapFreeLocked(st.heap, virtual_address);
        }

        ApuAddress AME_WINABI hle_apu_map_virtual_address(const void* virtual_address)
        {
            auto& st = apu();
            std::lock_guard lock(st.mutex);
            uint32_t off = 0;
            return heapOwnsLocked(st.heap, virtual_address, off) ? kApuBase + off : 0;
        }

        void* mapApuAddressLocked(const ApuHeap& heap, ApuAddress address)
        {
            if (!heap.base || address < kApuBase || address - kApuBase >= heap.size)
            {
                return nullptr;
            }
            uint32_t off = 0;
            void* ptr = heap.base + (address - kApuBase);
            return heapOwnsLocked(heap, ptr, off) ? ptr : nullptr;
        }

        void* AME_WINABI hle_apu_map_apu_address(ApuAddress address)
        {
            auto& st = apu();
            std::lock_guard lock(st.mutex);
            return mapApuAddressLocked(st.heap, address);
        }

        bool AME_WINABI hle_apu_is_virtual_address_valid(const void* virtual_address, uint32_t alignment)
        {
            auto& st = apu();
            std::lock_guard lock(st.mutex);
            uint32_t off = 0;
            if (!heapOwnsLocked(st.heap, virtual_address, off))
            {
                return false;
            }
            return alignment == 0 || ((kApuBase + off) % alignment) == 0;
        }

#pragma pack(push, 1)
        // SHAPE_CONTEXTS (acphal.h is pack(1); every member lands on its natural alignment anyway).
        struct ShapeContexts
        {
            uint32_t num_src_contexts;
            uint32_t num_eq_comp_contexts;
            uint32_t num_filt_vol_contexts;
            uint32_t num_dma_contexts;
            uint32_t num_xma_contexts;
            uint32_t num_pcm_contexts;
            void* src_context_array;
            void* eq_comp_context_array;
            void* filt_vol_context_array;
            void* dma_context_array;
            void* xma_context_array;
            void* pcm_context_array;
            ApuAddress apu_src_context_array;
            ApuAddress apu_eq_comp_context_array;
            ApuAddress apu_filt_vol_context_array;
            ApuAddress apu_dma_context_array;
            ApuAddress apu_xma_context_array;
            ApuAddress apu_pcm_context_array;
        };
        static_assert(sizeof(ShapeContexts) == 96);
        static_assert(offsetof(ShapeContexts, src_context_array) == 24);
        static_assert(offsetof(ShapeContexts, apu_src_context_array) == 72);

        // ACP_MESSAGE_COMMAND_COMPLETED
        struct AcpMessageCommandCompleted
        {
            uint32_t command_type;
            uint64_t command_id;
            uint32_t audio_frame;
        };
        static_assert(sizeof(AcpMessageCommandCompleted) == 16);

        // ACP_MESSAGE: the union's largest member is the command-completed message.
        struct AcpMessage
        {
            uint32_t type;
            uint32_t dropped_message_count;
            uint32_t usec;
            union
            {
                AcpMessageCommandCompleted command_completed;
                uint8_t data[16];
            };
        };
        static_assert(sizeof(AcpMessage) == 28);
        static_assert(offsetof(AcpMessage, command_completed) == 12);

        // ACP_COMMAND_MESSAGE
        struct AcpCommandMessage
        {
            uint32_t message;
        };
        static_assert(sizeof(AcpCommandMessage) == 4);
#pragma pack(pop)

        // ACP_COMMAND_ENABLE_OR_DISABLE_XMA_CONTEXTS
        struct AcpCommandXmaContexts
        {
            uint32_t context[shape::kXmaMaxContexts / 32];
        };
        static_assert(sizeof(AcpCommandXmaContexts) == 64);

        // ACP_COMMAND_UPDATE_XMA_CONTEXT
        struct AcpCommandUpdateXmaContext
        {
            uint32_t context_index;
            uint32_t update_mask;
            ApuAddress context_data;
        };
        static_assert(sizeof(AcpCommandUpdateXmaContext) == 12);

        // ACP_COMMAND_INCREMENT_XMA_WRITE_BUFFER_OFFSET_READ
        struct AcpCommandIncrement
        {
            uint32_t context_index;
            uint32_t increment;
        };
        static_assert(sizeof(AcpCommandIncrement) == 8);

        // ACP_COMMAND_UPDATE_XMA_READ_BUFFER
        struct AcpCommandUpdateXmaReadBuffer
        {
            uint32_t context_index;
            uint32_t buffer_index;
            uint32_t buffer_size;
            uint32_t change_size;
            uint32_t change_address;
            ApuAddress buffer_address;
        };
        static_assert(sizeof(AcpCommandUpdateXmaReadBuffer) == 24);

        // ACP_COMMAND_UPDATE_CONTEXTS
        struct AcpCommandUpdateContexts
        {
            uint32_t entry_count;
            ApuAddress entries;
            uint32_t index_count;
            ApuAddress indices;
        };
        static_assert(sizeof(AcpCommandUpdateContexts) == 16);

        // ACP_COMMAND_UPDATE_ALL_CONTEXTS: counts, entry arrays, index counts, index arrays, each in the order
        // SRC, EQ/Comp, Filt/Vol, DMA read, DMA write, PCM, XMA.
        struct AcpCommandUpdateAllContexts
        {
            uint32_t entry_count[7];
            ApuAddress entries[7];
            uint32_t index_count[7];
            ApuAddress indices[7];
        };
        static_assert(sizeof(AcpCommandUpdateAllContexts) == 112);
        constexpr size_t kUpdateAllXma = 6;

        // ACP_COMMAND_TYPE
        constexpr uint32_t kAcpCommandRegisterMessage = 2;
        constexpr uint32_t kAcpCommandUnregisterMessage = 3;
        constexpr uint32_t kAcpCommandEnableXmaContext = 5;
        constexpr uint32_t kAcpCommandEnableXmaContexts = 6;
        constexpr uint32_t kAcpCommandDisableXmaContext = 7;
        constexpr uint32_t kAcpCommandDisableXmaContexts = 8;
        constexpr uint32_t kAcpCommandUpdateXmaContext = 14;
        constexpr uint32_t kAcpCommandIncrementXmaWriteBufferOffsetRead = 18;
        constexpr uint32_t kAcpCommandUpdateXmaReadBuffer = 19;
        constexpr uint32_t kAcpCommandUpdateAllContexts = 20;
        constexpr uint32_t kAcpCommandUpdateXmaContexts = 27;
        constexpr uint32_t kAcpCommandTypeCount = 27; // ACP_COMMAND_TYPE_UPDATE_XMA_CONTEXTS
        // ACP_MESSAGE_TYPE
        constexpr uint32_t kAcpMessageCommandCompleted = 0x10;
        constexpr uint32_t kAcpMessageDisconnected = 0x80;
        constexpr uint32_t kAcpMessageMask = 0xFF;

        bool audioTrace()
        {
            static const bool on = [] {
                const char* v = std::getenv("AME_AUDIO_TRACE");
                return v && *v && *v != '0';
            }();
            return on;
        }

        std::string hexBytes(const void* data, size_t n)
        {
            std::string out;
            const auto* b = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < n; ++i)
            {
                char buf[4];
                std::snprintf(buf, sizeof(buf), "%02x%s", b[i], (i & 3) == 3 ? " " : "");
                out += buf;
            }
            return out;
        }

        // ACP_COMMAND_* payload sizes by ACP_COMMAND_TYPE (acphal.h).
        constexpr std::array<uint8_t, 28> kAcpCommandDataSize = {0,  16, 4,  4,  0,  4,  64, 4,  64, 12, 12, 12, 12, 12,
                                                                12, 8,  8,  8,  8,  24, 112, 16, 16, 16, 16, 16, 16, 16};

        // 128 samples at 48 kHz.
        constexpr std::chrono::nanoseconds kAudioFramePeriod{2666667};

        struct AcpState
        {
            std::mutex mutex{};
            std::vector<void*> context_arrays{};
            ShapeContexts contexts{};
            bool allocated{false};
            uint32_t connected_clients{0};
            std::shared_ptr<shape::XmaEngine> xma{};
            std::atomic<uint32_t> audio_frame{0};
            std::atomic<bool> clock_running{false};
        };

        AcpState& acp()
        {
            static AcpState st{};
            return st;
        }

        uint8_t* mapApuRange(ApuAddress address, uint32_t size)
        {
            auto& st = apu();
            std::lock_guard lock(st.mutex);
            auto* p = static_cast<uint8_t*>(mapApuAddressLocked(st.heap, address));
            return p && size > 0 && mapApuAddressLocked(st.heap, address + size - 1) ? p : nullptr;
        }

        // The ACP audio frame: every 2.67 ms the XMA block decodes into the enabled contexts' output rings.
        // A host thread, since it never calls back into guest code.
        uint64_t AME_WINABI audioClockMain(void* /*arg*/)
        {
            auto& a = acp();
            auto next = std::chrono::steady_clock::now();
            while (a.clock_running.load(std::memory_order_acquire))
            {
                std::shared_ptr<shape::XmaEngine> xma;
                {
                    std::lock_guard lock(a.mutex);
                    xma = a.xma;
                }
                if (xma)
                {
                    std::lock_guard lock(xma->mutex());
                    xma->processFrame();
                }
                a.audio_frame.fetch_add(1, std::memory_order_release);
                next += kAudioFramePeriod;
                const auto now = std::chrono::steady_clock::now();
                if (now - next > std::chrono::milliseconds(50))
                {
                    next = now; // fell far behind (a stalled host): resynchronise instead of bursting
                }
                std::this_thread::sleep_until(next);
            }
            return 0;
        }

        void startAudioClockLocked(AcpState& a)
        {
            if (!a.clock_running.exchange(true))
            {
                std::thread(entryFn<&audioClockMain>(), nullptr).detach();
            }
        }

        Hresult AME_WINABI hleAcphalAllocateShapeContexts(ShapeContexts* contexts)
        {
            if (!contexts)
            {
                return kHrInvalidArg;
            }
            ShapeContexts out = *contexts;
            // acphalallocateshapecontexts.md: the SRC count must equal XMA + PCM when either is in use.
            const bool src_mismatch = (out.num_src_contexts != 0 || out.num_pcm_contexts != 0) &&
                                      uint64_t{out.num_src_contexts} != uint64_t{out.num_xma_contexts} + out.num_pcm_contexts;
            if (src_mismatch || out.num_src_contexts > kAcpMaxSrcContexts || out.num_eq_comp_contexts > kAcpMaxEqCompContexts ||
                out.num_filt_vol_contexts > kAcpMaxFiltVolContexts || out.num_dma_contexts > kAcpMaxDmaContexts ||
                out.num_xma_contexts > kAcpMaxXmaContexts || out.num_pcm_contexts > kAcpMaxPcmContexts)
            {
                return kHrInvalidArg;
            }
            auto& a = acp();
            std::lock_guard acp_lock(a.mutex);
            if (a.allocated)
            {
                return kHrAcpAlreadyAllocated;
            }
            auto& st = apu();
            std::lock_guard apu_lock(st.mutex);
            auto alloc = [&](uint32_t count, uint32_t elem, void*& va, ApuAddress& pa) {
                va = nullptr;
                pa = 0;
                if (count == 0)
                {
                    return true;
                }
                va = heapAllocLocked(st.heap, count * elem, 128, true);
                if (!va)
                {
                    return false;
                }
                pa = apuAddressOfLocked(st.heap, va);
                a.context_arrays.push_back(va);
                return true;
            };
            const bool ok = alloc(out.num_src_contexts, kSrcContextSize, out.src_context_array, out.apu_src_context_array) &&
                            alloc(out.num_eq_comp_contexts, kEqCompContextSize, out.eq_comp_context_array,
                                  out.apu_eq_comp_context_array) &&
                            alloc(out.num_filt_vol_contexts, kFiltVolContextSize, out.filt_vol_context_array,
                                  out.apu_filt_vol_context_array) &&
                            alloc(out.num_dma_contexts, kDmaContextSize, out.dma_context_array, out.apu_dma_context_array) &&
                            alloc(out.num_xma_contexts, kXmaContextSize, out.xma_context_array, out.apu_xma_context_array) &&
                            alloc(out.num_pcm_contexts, kPcmContextSize, out.pcm_context_array, out.apu_pcm_context_array);
            if (!ok)
            {
                for (void* p : a.context_arrays)
                {
                    heapFreeLocked(st.heap, p);
                }
                a.context_arrays.clear();
                return kHrOutOfMemory;
            }
            a.allocated = true;
            a.contexts = out;
            if (out.num_xma_contexts != 0)
            {
                a.xma = std::make_shared<shape::XmaEngine>(static_cast<shape::XmaContext*>(out.xma_context_array),
                                                            out.num_xma_contexts, &mapApuRange);
                startAudioClockLocked(a);
            }
            if (audioTrace())
            {
                AME_LOG_INFO("audio", "AcpHalAllocateShapeContexts: src %u eqcomp %u filtvol %u dma %u xma %u pcm %u",
                             out.num_src_contexts, out.num_eq_comp_contexts, out.num_filt_vol_contexts,
                             out.num_dma_contexts, out.num_xma_contexts, out.num_pcm_contexts);
            }
            (void)copyStructOut(contexts, sizeof(*contexts), out);
            return kHrOk;
        }

        Hresult AME_WINABI hle_acphal_release_shape_contexts()
        {
            auto& a = acp();
            std::lock_guard acp_lock(a.mutex);
            if (!a.allocated)
            {
                return kHrAcpNotAllocated;
            }
            if (a.connected_clients != 0)
            {
                return kHrAcpStillConnected;
            }
            if (a.xma)
            {
                std::lock_guard xma_lock(a.xma->mutex());
                a.xma->disableAll();
            }
            auto& st = apu();
            std::lock_guard apu_lock(st.mutex);
            for (void* p : a.context_arrays)
            {
                heapFreeLocked(st.heap, p);
            }
            a.context_arrays.clear();
            a.allocated = false;
            a.xma.reset();
            return kHrOk;
        }

        // IAcpHal (DECLARE_INTERFACE without a base): Connect, Disconnect, SubmitCommand, PopMessage,
        // GetNumMessages, Release. Each AcpHalCreate returns a new client.
        struct AcpClient
        {
            HleObject object{};
            std::mutex mutex{};
            bool connected{false};
            uint32_t message_capacity{0};
            uint32_t registered{0};
            uint32_t dropped{0};
            std::deque<AcpMessage> messages{};
        };

        AcpClient* asClient(HleObject* self)
        {
            return reinterpret_cast<AcpClient*>(self);
        }
        static_assert(offsetof(AcpClient, object) == 0);

        uint32_t nowUsec()
        {
            using namespace std::chrono;
            return static_cast<uint32_t>(duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
        }

        void postMessageLocked(AcpClient& c, AcpMessage m)
        {
            if ((c.registered & m.type) == 0)
            {
                return;
            }
            if (c.messages.size() >= c.message_capacity)
            {
                ++c.dropped;
                return;
            }
            m.dropped_message_count = std::exchange(c.dropped, 0);
            m.usec = nowUsec();
            c.messages.push_back(m);
        }

        Hresult AME_WINABI acp_connect(HleObject* self, uint32_t num_commands, uint32_t num_messages)
        {
            if (num_commands == 0)
            {
                return kHrInvalidArg;
            }
            auto& c = *asClient(self);
            std::lock_guard lock(c.mutex);
            if (c.connected)
            {
                return kHrAcpAlreadyConnected;
            }
            {
                // The command and message queues live in the cached APU heap, so connecting creates the default heap.
                auto& st = apu();
                std::lock_guard apu_lock(st.mutex);
                if (!ensureHeapLocked(st.heap))
                {
                    return kHrOutOfMemory;
                }
            }
            c.connected = true;
            c.message_capacity = num_messages;
            c.registered = 0;
            c.dropped = 0;
            c.messages.clear();
            std::lock_guard acp_lock(acp().mutex);
            ++acp().connected_clients;
            return kHrOk;
        }

        Hresult AME_WINABI acp_disconnect(HleObject* self)
        {
            auto& c = *asClient(self);
            std::lock_guard lock(c.mutex);
            if (!c.connected)
            {
                return kHrAcpNotConnected;
            }
            c.connected = false;
            // iacphal_disconnect: a registered DISCONNECTED message is the last one the ACP sends.
            AcpMessage m{};
            m.type = kAcpMessageDisconnected;
            postMessageLocked(c, m);
            std::lock_guard acp_lock(acp().mutex);
            --acp().connected_clients;
            return kHrOk;
        }

        template <typename T>
        bool readCommand(const void* data, T& out)
        {
            if (!data)
            {
                return false;
            }
            std::memcpy(&out, data, sizeof(T));
            return true;
        }

        // ACP_COMMAND_UPDATE_CONTEXTS over XMA entries: direct (entries[0..n)) or indirect (entries[indices[i]]).
        void updateXmaEntries(shape::XmaEngine& xma, uint32_t entry_count, ApuAddress entries,
                                uint32_t index_count, ApuAddress indices)
        {
            const auto* e = mapApuRange(entries, entry_count * uint32_t{sizeof(shape::XmaUpdateEntry)});
            if (!e || entry_count == 0)
            {
                return;
            }
            auto apply = [&](uint32_t i) {
                if (i < entry_count)
                {
                    shape::XmaUpdateEntry entry{};
                    std::memcpy(&entry, e + size_t{i} * sizeof(entry), sizeof(entry));
                    xma.update(entry);
                }
            };
            if (index_count == 0)
            {
                for (uint32_t i = 0; i < entry_count; ++i)
                {
                    apply(i);
                }
                return;
            }
            const auto* idx = mapApuRange(indices, index_count * 2);
            for (uint32_t i = 0; idx && i < index_count; ++i)
            {
                uint16_t v;
                std::memcpy(&v, idx + 2 * i, 2);
                apply(v);
            }
        }

        // The XMA commands take effect when submitted; the clock thread decodes on the next audio frame.
        Hresult executeXmaCommand(uint32_t command, const void* data)
        {
            std::shared_ptr<shape::XmaEngine> xma;
            {
                std::lock_guard lock(acp().mutex);
                xma = acp().xma;
            }
            if (!xma)
            {
                return kHrOk;
            }
            std::lock_guard lock(xma->mutex());
            switch (command)
            {
            case kAcpCommandEnableXmaContext:
            case kAcpCommandDisableXmaContext: {
                uint32_t index = 0;
                if (!readCommand(data, index))
                {
                    return kHrInvalidArg;
                }
                xma->setEnabled(index, command == kAcpCommandEnableXmaContext);
                break;
            }
            case kAcpCommandEnableXmaContexts:
            case kAcpCommandDisableXmaContexts: {
                AcpCommandXmaContexts cmd{};
                if (!readCommand(data, cmd))
                {
                    return kHrInvalidArg;
                }
                for (uint32_t i = 0; i < xma->count(); ++i)
                {
                    if (cmd.context[i >> 5] & (1u << (i & 31)))
                    {
                        xma->setEnabled(i, command == kAcpCommandEnableXmaContexts);
                    }
                }
                break;
            }
            case kAcpCommandUpdateXmaContext: {
                AcpCommandUpdateXmaContext cmd{};
                if (!readCommand(data, cmd))
                {
                    return kHrInvalidArg;
                }
                if (const auto* src = mapApuRange(cmd.context_data, sizeof(shape::XmaContext)))
                {
                    shape::XmaContext from{};
                    std::memcpy(&from, src, sizeof(from));
                    xma->update(cmd.context_index, cmd.update_mask, from);
                }
                break;
            }
            case kAcpCommandIncrementXmaWriteBufferOffsetRead: {
                AcpCommandIncrement cmd{};
                if (!readCommand(data, cmd))
                {
                    return kHrInvalidArg;
                }
                xma->incrementOutputRead(cmd.context_index, cmd.increment);
                break;
            }
            case kAcpCommandUpdateXmaReadBuffer: {
                AcpCommandUpdateXmaReadBuffer cmd{};
                if (!readCommand(data, cmd))
                {
                    return kHrInvalidArg;
                }
                xma->updateReadBuffer(cmd.context_index, cmd.buffer_index, cmd.buffer_size, cmd.change_size != 0,
                                        cmd.change_address != 0, cmd.buffer_address);
                break;
            }
            case kAcpCommandUpdateAllContexts: {
                AcpCommandUpdateAllContexts cmd{};
                if (!readCommand(data, cmd))
                {
                    return kHrInvalidArg;
                }
                updateXmaEntries(*xma, cmd.entry_count[kUpdateAllXma], cmd.entries[kUpdateAllXma],
                                   cmd.index_count[kUpdateAllXma], cmd.indices[kUpdateAllXma]);
                break;
            }
            case kAcpCommandUpdateXmaContexts: {
                AcpCommandUpdateContexts cmd{};
                if (!readCommand(data, cmd))
                {
                    return kHrInvalidArg;
                }
                updateXmaEntries(*xma, cmd.entry_count, cmd.entries, cmd.index_count, cmd.indices);
                break;
            }
            default: break;
            }
            return kHrOk;
        }

        // There is no ACP behind this, so every command completes inside the call: the notification word is set
        // and a command-completed message is posted for non-zero command ids.
        Hresult AME_WINABI acp_submit_command(HleObject* self, uint32_t command, uint64_t command_id,
                                              uint32_t audio_frame, const void* data, ApuAddress notification)
        {
            if (command == 0 || command > kAcpCommandTypeCount)
            {
                return kHrInvalidArg;
            }
            auto& c = *asClient(self);
            std::lock_guard lock(c.mutex);
            if (!c.connected)
            {
                return kHrAcpNotConnected;
            }
            if (audioTrace())
            {
                static std::array<std::atomic<uint32_t>, 28> counts{};
                const uint32_t n = counts[command].fetch_add(1);
                if (n < 8 || (n & (n - 1)) == 0)
                {
                    AME_LOG_INFO("audio", "ACP command %u #%u id %llu frame %u notify %#x: %s", command, n,
                                 static_cast<unsigned long long>(command_id), audio_frame, notification,
                                 data ? hexBytes(data, kAcpCommandDataSize[command]).c_str() : "-");
                    // ENABLE_XMA_CONTEXT / UPDATE_XMA_CONTEXT: the context as the title wrote it.
                    const auto* xma = static_cast<const uint8_t*>(acp().contexts.xma_context_array);
                    uint32_t index = 0;
                    if ((command == 5 || command == 14) && data && xma &&
                        (std::memcpy(&index, data, 4), index < acp().contexts.num_xma_contexts))
                    {
                        AME_LOG_INFO("audio", "  XMA context %u: %s", index, hexBytes(xma + index * kXmaContextSize, kXmaContextSize).c_str());
                    }
                }
            }
            if (const Hresult hr = executeXmaCommand(command, data); hrFailed(hr))
            {
                return hr;
            }
            if (command == kAcpCommandRegisterMessage || command == kAcpCommandUnregisterMessage)
            {
                if (!data)
                {
                    return kHrInvalidArg;
                }
                AcpCommandMessage msg{};
                std::memcpy(&msg, data, sizeof(msg));
                if (command == kAcpCommandRegisterMessage)
                {
                    c.registered |= msg.message & kAcpMessageMask;
                }
                else
                {
                    c.registered &= ~msg.message;
                }
            }
            if (notification != 0)
            {
                auto& st = apu();
                std::lock_guard apu_lock(st.mutex);
                if (auto* word = static_cast<uint32_t*>(mapApuAddressLocked(st.heap, notification)))
                {
                    __atomic_store_n(word, 1u, __ATOMIC_RELEASE);
                }
            }
            if (command_id != 0)
            {
                AcpMessage m{};
                m.type = kAcpMessageCommandCompleted;
                m.command_completed = AcpMessageCommandCompleted{command, command_id, acp().audio_frame.load(std::memory_order_acquire)};
                postMessageLocked(c, m);
            }
            return kHrOk;
        }

        bool AME_WINABI acp_pop_message(HleObject* self, AcpMessage* message)
        {
            auto& c = *asClient(self);
            std::lock_guard lock(c.mutex);
            if (!message || c.messages.empty())
            {
                return false;
            }
            std::memcpy(message, &c.messages.front(), sizeof(AcpMessage));
            c.messages.pop_front();
            return true;
        }

        uint32_t AME_WINABI acp_get_num_messages(HleObject* self)
        {
            auto& c = *asClient(self);
            std::lock_guard lock(c.mutex);
            return static_cast<uint32_t>(c.messages.size());
        }

        void AME_WINABI acp_release(HleObject* self)
        {
            auto* c = asClient(self);
            {
                std::lock_guard lock(c->mutex);
                if (c->connected)
                {
                    std::lock_guard acp_lock(acp().mutex);
                    --acp().connected_clients;
                }
            }
            delete c;
        }

        Hresult AME_WINABI hle_acphal_create(void** acp_out)
        {
            if (!acp_out)
            {
                return kHrInvalidArg;
            }
            static const std::array<uint64_t, 6> table = {
                entryAddr<&acp_connect>(),     entryAddr<&acp_disconnect>(),       entryAddr<&acp_submit_command>(),
                entryAddr<&acp_pop_message>(), entryAddr<&acp_get_num_messages>(), entryAddr<&acp_release>(),
            };
            auto* c = new AcpClient();
            c->object = HleObject{table.data(), "IAcpHal"};
            *acp_out = &c->object;
            return kHrOk;
        }

        constexpr Hresult kHrXapuQueueFull = makeError(kFacilityAcp, 0x1000);
        constexpr Hresult kHrXapuPendingResults = makeError(kFacilityAcp, 0x1001);
        constexpr Hresult kHrXapuInvalidCommand = makeError(kFacilityAcp, 0x1002);
        constexpr Hresult kHrXapuInvalidStreamIndex = makeError(kFacilityAcp, 0x1003);
        constexpr Hresult kHrXapuAlreadyActive = makeError(kFacilityAcp, 0x1005);

        enum class XapuProcessType : uint32_t
        {
            none,
            decodeOpus,
            decode_convert_opus,
            convert_pcm,
        };

        enum class XapuCommandType : uint32_t
        {
            none,
            activate,
            deactivate,
            process,
            notify,
            reset,
        };

        constexpr uint32_t kXapuConnectEnableResultReadyEvent = 8;

#pragma pack(push, 1)
        // XApuConnectInputParameters
        struct XapuConnectInput
        {
            XapuProcessType process_type;
            uint32_t max_stream_count;
            uint32_t max_queued_commands_per_stream;
            uint32_t base_data_length;
            uint32_t max_frame_count_per_output;
            uint32_t options;
        };
        static_assert(sizeof(XapuConnectInput) == 24);

        // XApuConnectOutputParameters
        struct XapuConnectOutput
        {
            void* base_data;
            void* result_ready_event;
        };
        static_assert(sizeof(XapuConnectOutput) == 16);

        // XApuCommandId: every command starts with it and its result echoes it.
        struct XapuCommandId
        {
            XapuCommandType type;
            uint32_t stream_index;
            uint32_t sequence;
            uint32_t options;
            void* context;
        };
        static_assert(sizeof(XapuCommandId) == 24);

        // XApuDecodeConvertActivateCommand
        struct XapuActivateCommand
        {
            XapuCommandId id;
            uint32_t channel_count;
            uint32_t initialize_data_length;
            void* initialize_data;
            float start_pitch;
            uint32_t processing_buffer_length;
            void* processing_buffer;
        };
        static_assert(sizeof(XapuActivateCommand) == 56);
        static_assert(offsetof(XapuActivateCommand, processing_buffer) == 48);

        // XApuDecodeConvertCommand
        struct XapuDecodeConvertCommand
        {
            XapuCommandId id;
            float pitch_ramp_rate;
            float target_pitch;
            uint32_t first_frame_index;
            uint32_t frame_count;
            uint32_t input_data_length;
            void* input_data;
            uint32_t max_output_data_length;
            void* output_data;
        };
        static_assert(sizeof(XapuDecodeConvertCommand) == 64);
        static_assert(offsetof(XapuDecodeConvertCommand, input_data) == 44);
        static_assert(offsetof(XapuDecodeConvertCommand, output_data) == 56);

        // XApuResult
        struct XapuResult
        {
            XapuCommandId id;
            uint32_t state;
            uint64_t state_data;
            uint64_t total_execution_time;
            Hresult error_code;
            uint32_t output_frame_count;
            uint32_t output_data_length;
            void* output_data;
            float current_pitch;
            uint32_t input_data_length;
            void* input_data;
        };
        static_assert(sizeof(XapuResult) == 80);
        static_assert(offsetof(XapuResult, error_code) == 44);
        static_assert(offsetof(XapuResult, input_data) == 72);
#pragma pack(pop)

        // XApuConnectOptions / XApuCommandOptions
        constexpr uint32_t kXapuConnectDeinterleavedOutput = 4;
        constexpr Hresult kHrXapuBufferTooSmall = makeError(kFacilityAcp, 0x1006);
        constexpr Hresult kHrXapuBadOpusPacket = makeError(kFacilityAcp, 0x1008);

        struct XapuStream
        {
            bool active{false};
            uint32_t queued{0}; // results not yet dequeued
            std::unique_ptr<xapu::OpusStream> opus{};
        };

        struct XapuConnection
        {
            XapuConnectInput params{};
            std::vector<uint8_t> memory{};
            std::mutex mutex{};
            std::vector<XapuStream> streams{};
            std::deque<XapuResult> results{};
            uint32_t total_commands{0};
            uint32_t total_results{0};
        };

        // XApuProcessType::DecodeOpus: one packet to float frames, after dropping firstFrameIndex frames and keeping
        // at most frameCount (0xFFFFFFFF: all).
        void decodeOpus(xapu::OpusStream& opus, const XapuDecodeConvertCommand& cmd, bool deinterleave, XapuResult& r)
        {
            const uint32_t channels = opus.channels();
            thread_local std::vector<float> pcm;
            pcm.resize(size_t{xapu::kOpusMaxFramesPerPacket} * channels);
            const int32_t n = cmd.input_data ? opus.decode({static_cast<const uint8_t*>(cmd.input_data), cmd.input_data_length}, pcm)
                                             : -1;
            if (n < 0)
            {
                r.error_code = kHrXapuBadOpusPacket;
                return;
            }
            const uint32_t first = std::min<uint32_t>(cmd.first_frame_index, static_cast<uint32_t>(n));
            const uint32_t count = std::min<uint32_t>(cmd.frame_count, static_cast<uint32_t>(n) - first);
            const uint32_t bytes = count * channels * uint32_t{sizeof(float)};
            if (bytes > cmd.max_output_data_length || (bytes && !cmd.output_data))
            {
                r.error_code = kHrXapuBufferTooSmall;
                return;
            }
            auto* out = static_cast<float*>(cmd.output_data);
            const float* __restrict src = pcm.data() + size_t{first} * channels;
            if (channels == 2 && deinterleave)
            {
                float* __restrict left = out;
                float* __restrict right = out + count;
                for (uint32_t i = 0; i < count; ++i)
                {
                    left[i] = src[2 * i];
                    right[i] = src[2 * i + 1];
                }
            }
            else if (bytes)
            {
                std::memcpy(out, src, bytes);
            }
            r.output_frame_count = count;
            r.output_data_length = bytes;
        }

        Hresult AME_WINABI hle_xapu_connect(const XapuConnectInput* input, XapuConnectOutput* output,
                                            void** handle)
        {
            if (!input || !output || !handle)
            {
                return kHrInvalidArg;
            }
            *handle = nullptr;
            XapuConnectInput params{};
            std::memcpy(&params, input, sizeof(params));
            // xapuconnectinputparameters.md: 1..500 streams, 1..16 queued commands per stream.
            const bool bad_type = params.process_type == XapuProcessType::none ||
                                  static_cast<uint32_t>(params.process_type) > static_cast<uint32_t>(XapuProcessType::convert_pcm);
            if (bad_type || params.max_stream_count < 1 || params.max_stream_count > 500 ||
                params.max_queued_commands_per_stream < 1 || params.max_queued_commands_per_stream > 16 ||
                params.base_data_length == 0)
            {
                return kHrInvalidArg;
            }
            if ((params.options & kXapuConnectEnableResultReadyEvent) != 0)
            {
                AME_LOG_WARN("xbox", "XApuConnect: result-ready event requested but not implemented; returning none");
            }
            if (audioTrace())
            {
                AME_LOG_INFO("audio", "XApuConnect: type %u streams %u queued %u base %u max frames %u options %#x",
                             static_cast<uint32_t>(params.process_type), params.max_stream_count,
                             params.max_queued_commands_per_stream, params.base_data_length,
                             params.max_frame_count_per_output, params.options);
            }
            auto* c = new XapuConnection();
            c->params = params;
            c->memory.assign(params.base_data_length, 0);
            c->streams.resize(params.max_stream_count);
            (void)copyStructOut(output, sizeof(*output),
                                  XapuConnectOutput{.base_data = c->memory.data(), .result_ready_event = nullptr});
            *handle = c;
            return kHrOk;
        }

        // xapudisconnect.md: resources are released even with results outstanding, but the call then reports
        // XAPU_E_PENDING_RESULTS.
        Hresult AME_WINABI hle_xapu_disconnect(void* handle)
        {
            auto* c = static_cast<XapuConnection*>(handle);
            if (!c)
            {
                return kHrInvalidArg;
            }
            bool pending = false;
            {
                std::lock_guard lock(c->mutex);
                pending = !c->results.empty();
            }
            delete c;
            return pending ? kHrXapuPendingResults : kHrOk;
        }

        Hresult AME_WINABI hle_xapu_enqueue_command(void* handle, const XapuCommandId* command, uint32_t* total)
        {
            auto* c = static_cast<XapuConnection*>(handle);
            if (!c || !command)
            {
                return kHrInvalidArg;
            }
            XapuCommandId id{};
            std::memcpy(&id, command, sizeof(id));
            if (id.type == XapuCommandType::none ||
                static_cast<uint32_t>(id.type) > static_cast<uint32_t>(XapuCommandType::reset))
            {
                return kHrXapuInvalidCommand;
            }
            std::lock_guard lock(c->mutex);
            if (id.stream_index >= c->streams.size())
            {
                return kHrXapuInvalidStreamIndex;
            }
            XapuStream& s = c->streams[id.stream_index];
            if (s.queued >= c->params.max_queued_commands_per_stream)
            {
                return kHrXapuQueueFull;
            }
            XapuResult r{};
            r.id = id;
            r.error_code = kHrOk;
            switch (id.type)
            {
            case XapuCommandType::activate: {
                r.error_code = s.active ? kHrXapuAlreadyActive : kHrOk;
                s.active = true;
                if (c->params.process_type == XapuProcessType::decodeOpus && !s.opus)
                {
                    XapuActivateCommand cmd{};
                    std::memcpy(&cmd, command, sizeof(cmd));
                    s.opus = xapu::OpusStream::create(cmd.channel_count);
                }
                break;
            }
            case XapuCommandType::deactivate:
                s.active = false;
                s.opus.reset();
                break;
            case XapuCommandType::reset:
                if (s.opus)
                {
                    s.opus->reset();
                }
                break;
            case XapuCommandType::process: {
                XapuDecodeConvertCommand cmd{};
                std::memcpy(&cmd, command, sizeof(cmd));
                if (audioTrace())
                {
                    static std::atomic<uint32_t> traced{0};
                    if (const uint32_t n = traced.fetch_add(1); n < 16 || (n & (n - 1)) == 0)
                    {
                        AME_LOG_INFO("audio", "XApu process #%u stream %u seq %u opt %#x frames %u+%u in %u out %u pitch %f: %s",
                                     n, id.stream_index, id.sequence, id.options, cmd.first_frame_index, cmd.frame_count,
                                     cmd.input_data_length, cmd.max_output_data_length, cmd.target_pitch,
                                     cmd.input_data ? hexBytes(cmd.input_data, std::min(cmd.input_data_length, 32u)).c_str() : "-");
                    }
                }
                r.output_data = cmd.output_data;
                r.input_data = cmd.input_data;
                r.input_data_length = cmd.input_data_length;
                r.current_pitch = cmd.target_pitch;
                // Without a decoder (no libopus in this build) the result carries no frames.
                if (s.opus)
                {
                    decodeOpus(*s.opus, cmd, (c->params.options & kXapuConnectDeinterleavedOutput) != 0, r);
                }
                break;
            }
            default: break;
            }
            c->results.push_back(r);
            ++s.queued;
            ++c->total_commands;
            ++c->total_results;
            if (total)
            {
                *total = c->total_commands;
            }
            return kHrOk;
        }

        Hresult AME_WINABI hle_xapu_dequeue_result(void* handle, XapuResult* out)
        {
            auto* c = static_cast<XapuConnection*>(handle);
            if (!c || !out)
            {
                return kHrInvalidArg;
            }
            std::lock_guard lock(c->mutex);
            if (c->results.empty())
            {
                return kHrXapuPendingResults;
            }
            const XapuResult r = c->results.front();
            c->results.pop_front();
            --c->streams[r.id.stream_index].queued;
            std::memcpy(out, &r, sizeof(r));
            return kHrOk;
        }

        // Returns the results waiting to be dequeued; *total is every result produced this session.
        uint32_t AME_WINABI hle_xapu_get_result_count(void* handle, uint32_t* total)
        {
            auto* c = static_cast<XapuConnection*>(handle);
            if (!c)
            {
                return 0;
            }
            std::lock_guard lock(c->mutex);
            if (total)
            {
                *total = c->total_results;
            }
            return static_cast<uint32_t>(c->results.size());
        }

        constexpr Hresult kHrXdspPendingResults = makeError(kFacilityAcp, 0x10A1);
        constexpr Hresult kHrXdspNoDeviceResources = makeError(kFacilityAcp, 0x10A2);
        constexpr Hresult kHrXdspNotAllHandlesDeactivated = makeError(kFacilityAcp, 0x10A4);
        constexpr Hresult kHrXdspInvalidImpulseResponseLength = makeError(kFacilityAcp, 0x10A7);

        enum class XdspProcessType : uint32_t
        {
            none,
            convolution,
            forward_fourier_transform,
            inverse_fourier_transform,
        };

#pragma pack(push, 1)
        // XDspActivationParameters
        struct XdspActivationParameters
        {
            XdspProcessType type;
            uint32_t options;
            uint32_t block_frame_count;
            uint32_t channel_count;
            uint32_t impulse_response_length_in_floats;
            const float* impulse_response;
        };
        static_assert(sizeof(XdspActivationParameters) == 28);

        // XDspStatus: the stream owner polls it from other threads.
        struct XdspStatus
        {
            uint32_t last_submitted_command_sequence;
            uint32_t last_processed_command_sequence;
            uint32_t first_failed_command_sequence;
            Hresult result;
        };
        static_assert(sizeof(XdspStatus) == 16);

        // XDspCommand
        struct XdspCommand
        {
            float begin_scale;
            float end_scale;
            float* input_block_buffer;
            float* output_block_buffer;
            float* block_buffer_multiplier;
        };
        static_assert(sizeof(XdspCommand) == 32);
#pragma pack(pop)

        struct XdspConnection;

        struct XdspStream
        {
            XdspConnection* client{};
            XdspActivationParameters params{};
            XdspStatus status{};
        };

        struct XdspConnection
        {
            std::mutex mutex{};
            uint32_t max_streams{};
            uint32_t max_channels{};
            uint32_t active_streams{};
        };

        Hresult AME_WINABI hle_xdsp_connect(float* base, uint32_t base_length, uint32_t /*ir_seconds*/,
                                            uint32_t max_streams, uint32_t max_channels, void** out)
        {
            if (out)
            {
                *out = nullptr;
            }
            // xdspaudio.h: maximumChannelCount other than 1 or 2 is E_INVALIDARG.
            if (!base || base_length == 0 || !out || max_streams == 0 || (max_channels != 1 && max_channels != 2))
            {
                return kHrInvalidArg;
            }
            auto* c = new XdspConnection();
            c->max_streams = max_streams;
            c->max_channels = max_channels;
            *out = c;
            return kHrOk;
        }

        Hresult AME_WINABI hle_xdsp_disconnect(void* dsp)
        {
            auto* c = static_cast<XdspConnection*>(dsp);
            if (!c)
            {
                return kHrInvalidArg;
            }
            {
                std::lock_guard lock(c->mutex);
                if (c->active_streams != 0)
                {
                    return kHrXdspNotAllHandlesDeactivated;
                }
            }
            delete c;
            return kHrOk;
        }

        // Activation rules from xdspaudio.h / xdspactivate.md.
        Hresult validateActivation(const XdspActivationParameters& p)
        {
            const uint32_t blocks = p.block_frame_count;
            switch (p.type)
            {
            case XdspProcessType::convolution:
                // Not checked against the client's maximumChannelCount: GTA 6 activates stereo convolution
                // streams on a client connected with 1, and no page says that fails.
                if ((blocks != 512 && blocks != 1024) || (p.channel_count != 1 && p.channel_count != 2) ||
                    !p.impulse_response)
                {
                    return kHrInvalidArg;
                }
                if (p.impulse_response_length_in_floats < 9 * blocks * 2 ||
                    p.impulse_response_length_in_floats > 16u * 48000 * 2)
                {
                    return kHrXdspInvalidImpulseResponseLength;
                }
                return kHrOk;
            case XdspProcessType::forward_fourier_transform:
            case XdspProcessType::inverse_fourier_transform:
                if ((blocks != 512 && blocks != 1024 && blocks != 2048) || p.channel_count != 1 ||
                    p.impulse_response_length_in_floats != 0 || p.impulse_response)
                {
                    return kHrInvalidArg;
                }
                return kHrOk;
            default: return kHrInvalidArg;
            }
        }

        Hresult AME_WINABI hle_xdsp_activate(void* dsp, const XdspActivationParameters* desc,
                                             const XdspStatus** status, void** stream)
        {
            if (!status || !stream)
            {
                return kHrPointer;
            }
            *status = nullptr;
            *stream = nullptr;
            auto* c = static_cast<XdspConnection*>(dsp);
            if (!c || !desc)
            {
                return kHrInvalidArg;
            }
            XdspActivationParameters params{};
            std::memcpy(&params, desc, sizeof(params));
            if (const Hresult hr = validateActivation(params); hrFailed(hr))
            {
                return hr;
            }
            std::lock_guard lock(c->mutex);
            if (c->active_streams >= c->max_streams)
            {
                return kHrXdspNoDeviceResources;
            }
            ++c->active_streams;
            auto* s = new XdspStream{.client = c, .params = params, .status = {}};
            *status = &s->status;
            *stream = s;
            return kHrOk;
        }

        Hresult AME_WINABI hle_xdsp_deactivate(void* stream)
        {
            auto* s = static_cast<XdspStream*>(stream);
            if (!s)
            {
                return kHrInvalidArg;
            }
            if (__atomic_load_n(&s->status.last_processed_command_sequence, __ATOMIC_ACQUIRE) !=
                __atomic_load_n(&s->status.last_submitted_command_sequence, __ATOMIC_ACQUIRE))
            {
                return kHrXdspPendingResults;
            }
            {
                std::lock_guard lock(s->client->mutex);
                --s->client->active_streams;
            }
            delete s;
            return kHrOk;
        }

        Hresult AME_WINABI hle_xdsp_submit_command(void* stream, const XdspCommand* command, uint32_t* sequence)
        {
            auto* s = static_cast<XdspStream*>(stream);
            if (!s || !command || !sequence)
            {
                return kHrInvalidArg;
            }
            XdspCommand cmd{};
            std::memcpy(&cmd, command, sizeof(cmd));
            if (!cmd.input_block_buffer || !cmd.output_block_buffer)
            {
                return kHrInvalidArg;
            }
            // One output block of blockFrameCount frames (xdspaudio.h XDspCommand::outputBlockBuffer).
            const size_t floats = size_t{s->params.block_frame_count} * s->params.channel_count;
            std::memset(cmd.output_block_buffer, 0, floats * sizeof(float));
            const uint32_t next = s->status.last_submitted_command_sequence + 1;
            __atomic_store_n(&s->status.last_submitted_command_sequence, next, __ATOMIC_RELEASE);
            __atomic_store_n(&s->status.result, kHrOk, __ATOMIC_RELEASE);
            __atomic_store_n(&s->status.last_processed_command_sequence, next, __ATOMIC_RELEASE);
            *sequence = next;
            return kHrOk;
        }
    } // namespace

    void registerAudioExports(HleRegistry& reg)
    {
        reg.registerExport("AcpHal.dll", "AcpHalCreate", entryAddr<&hle_acphal_create>());
        reg.registerExport("AcpHal.dll", "AcpHalAllocateShapeContexts", entryAddr<&hleAcphalAllocateShapeContexts>());
        reg.registerExport("AcpHal.dll", "AcpHalReleaseShapeContexts", entryAddr<&hle_acphal_release_shape_contexts>());
        reg.registerExport("AcpHal.dll", "ApuCreateHeap", entryAddr<&hle_apu_create_heap>());
        reg.registerExport("AcpHal.dll", "ApuAlloc", entryAddr<&hle_apu_alloc>());
        reg.registerExport("AcpHal.dll", "ApuFree", entryAddr<&hle_apu_free>());
        reg.registerExport("AcpHal.dll", "ApuMapVirtualAddress", entryAddr<&hle_apu_map_virtual_address>());
        reg.registerExport("AcpHal.dll", "ApuMapApuAddress", entryAddr<&hle_apu_map_apu_address>());
        reg.registerExport("AcpHal.dll", "ApuIsVirtualAddressValid", entryAddr<&hle_apu_is_virtual_address_valid>());

        reg.registerExport("xapu.dll", "XApuConnect", entryAddr<&hle_xapu_connect>());
        reg.registerExport("xapu.dll", "XApuDisconnect", entryAddr<&hle_xapu_disconnect>());
        reg.registerExport("xapu.dll", "XApuEnqueueCommand", entryAddr<&hle_xapu_enqueue_command>());
        reg.registerExport("xapu.dll", "XApuDequeueResult", entryAddr<&hle_xapu_dequeue_result>());
        reg.registerExport("xapu.dll", "XApuGetResultCount", entryAddr<&hle_xapu_get_result_count>());

        reg.registerExport("chad.dll", "XDspConnectWithMaximumStreamLimit", entryAddr<&hle_xdsp_connect>());
        reg.registerExport("chad.dll", "XDspDisconnect", entryAddr<&hle_xdsp_disconnect>());
        reg.registerExport("chad.dll", "XDspActivate", entryAddr<&hle_xdsp_activate>());
        reg.registerExport("chad.dll", "XDspDeactivate", entryAddr<&hle_xdsp_deactivate>());
        reg.registerExport("chad.dll", "XDspSubmitCommand", entryAddr<&hle_xdsp_submit_command>());
    }
} // namespace ame::xbox
