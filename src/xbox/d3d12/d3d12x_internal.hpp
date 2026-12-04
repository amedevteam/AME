#pragma once

// d3d12_xs HLE internals: function tables, guest object model and shared objects.

#include "shader/graphics.hpp"
#include "shader/resource_tracker.hpp"
#include "shader/xbox_container.hpp"
#include "xbox/d3d12/bindless_heap.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/d3d12/raw_cells.hpp"
#include "xbox/d3d12/d3d12x_types.hpp"
#include "xbox/d3d12/translation_cache.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"
#include "xbox/hle_com.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ame::xbox::d3d12
{
    constexpr Hresult kHrDxgiNotFound = static_cast<Hresult>(0x887A0002);     // DXGI_ERROR_NOT_FOUND
    constexpr Hresult kHrDeviceRemoved = static_cast<Hresult>(0x887A0005);   // DXGI_ERROR_DEVICE_REMOVED
    constexpr Hresult kHrDeviceHung = static_cast<Hresult>(0x887A0006);      // DXGI_ERROR_DEVICE_HUNG

    template <class I>
    const char* slotName(uint32_t slot) noexcept
    {
        if constexpr (requires { I::kNames; })
        {
            if (slot >= I::kFirstSlot && slot - I::kFirstSlot < std::size(I::kNames))
            {
                return I::kNames[slot - I::kFirstSlot];
            }
        }
        if constexpr (!std::is_void_v<typename I::Base>)
        {
            return slotName<typename I::Base>(slot);
        }
        else
        {
            return "?";
        }
    }

    // Slots nobody implemented: log once per slot, return E_NOTIMPL (callers of void methods ignore it).
    template <class I, uint32_t Slot>
    Hresult AME_WINABI unimplementedSlot(void* /*self*/)
    {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true))
        {
            AME_LOG_WARN("d3d12_xs", "not implemented: %s::%s (slot %u, +0x%X)", I::kName, slotName<I>(Slot), Slot,
                         Slot * 8u);
        }
        return kHrNotImpl;
    }

    // AME_D3D12_TRACE=1 logs every implemented call (debug level), which shows the title's call order.
    // AME_D3D12_TRACE=snap logs them at info level, with HRESULTs, only while an AME_PRESENT_DUMP frame is armed.
    bool traceCalls() noexcept;
    bool traceCallsArmed() noexcept;

    template <class I, uint32_t Slot, auto Fn>
    struct traced;

    template <class I, uint32_t Slot, typename R, typename... A, R(AME_WINABI* Fn)(A...)>
    struct traced<I, Slot, Fn>
    {
        static R AME_WINABI call(A... args)
        {
            if (traceCalls())
            {
                AME_LOG_DEBUG("d3d12_xs", "call %s::%s", I::kName, slotName<I>(Slot));
            }
            else if (traceCallsArmed())
            {
                if constexpr (std::is_same_v<R, Hresult>)
                {
                    const R hr = Fn(args...);
                    AME_LOG_INFO("d3d12_xs", "call %s::%s -> 0x%08X", I::kName, slotName<I>(Slot),
                                 static_cast<uint32_t>(hr));
                    return hr;
                }
                else
                {
                    AME_LOG_INFO("d3d12_xs", "call %s::%s", I::kName, slotName<I>(Slot));
                }
            }
            return Fn(args...);
        }
    };

    // Function table for interface I (from d3d12x_slots.hpp). impl<> marks an implemented method and stub<> a
    // method that returns a documented safe default; tools/d3d12x/render_doc.py reads both markers.
    template <class I>
    class FunctionTable
    {
      public:
        FunctionTable()
        {
            [&]<size_t... S>(std::index_sequence<S...>) {
                ((slots_[S] = entryAddr<&unimplementedSlot<I, static_cast<uint32_t>(S)>>()), ...);
            }(std::make_index_sequence<I::kSlotCount>{});
        }

        template <uint32_t Slot, auto Fn>
        void impl()
        {
            static_assert(Slot < I::kSlotCount);
            slots_[Slot] = entryAddr<&traced<I, Slot, Fn>::call>();
        }

        template <uint32_t Slot, auto Fn>
        void stub()
        {
            static_assert(Slot < I::kSlotCount);
            slots_[Slot] = entryAddr<&traced<I, Slot, Fn>::call>();
        }

        uint64_t address() const noexcept
        {
            return reinterpret_cast<uint64_t>(slots_.data());
        }

      private:
        std::array<uint64_t, I::kSlotCount> slots_{};
    };

    template <class I>
    bool iidInChain(const Guid& iid) noexcept
    {
        if (std::memcmp(&iid, I::kIid, sizeof(Guid)) == 0)
        {
            return true;
        }
        if constexpr (!std::is_void_v<typename I::Base>)
        {
            return iidInChain<typename I::Base>(iid);
        }
        else
        {
            return false;
        }
    }

    struct Device;

    template <class Fields>
    struct Object
    {
        Fields g{};
        Device* dev{nullptr};
        std::u16string name{};

        uint32_t& refCount() noexcept
        {
            return g.unknown.ref_count;
        }
    };

    template <class T>
    T* guestCast(const void* p) noexcept
    {
        return reinterpret_cast<T*>(const_cast<void*>(p));
    }

    uint32_t objectAddRef(uint32_t& count) noexcept;
    uint32_t objectRelease(uint32_t& count) noexcept;

    template <class T>
    uint32_t AME_WINABI objAddRef(T* self)
    {
        return objectAddRef(self->refCount());
    }

    template <class T>
    uint32_t AME_WINABI objRelease(T* self)
    {
        const uint32_t left = objectRelease(self->refCount());
        if (left == 0)
        {
            delete self;
        }
        return left;
    }

    template <class T>
    Hresult AME_WINABI objQueryInterface(T* self, const Guid* iid, void** out)
    {
        if (!out)
        {
            return kHrPointer;
        }
        *out = nullptr;
        if (!iid)
        {
            return kHrInvalidArg;
        }
        if (iidInChain<typename T::Iface>(*iid))
        {
            objectAddRef(self->refCount());
            *out = self;
            return kHrOk;
        }
        return kHrNoInterface;
    }

    template <class T>
    Hresult AME_WINABI objGetPrivateData(T* /*self*/, const Guid* /*id*/, uint32_t* size, void* /*data*/)
    {
        if (size)
        {
            *size = 0;
        }
        return kHrDxgiNotFound;
    }

    template <class T>
    Hresult AME_WINABI objSetPrivateData(T* /*self*/, const Guid* /*id*/, uint32_t /*size*/, const void* /*data*/)
    {
        return kHrOk;
    }

    template <class T>
    Hresult AME_WINABI objSetPrivateDataInterface(T* /*self*/, const Guid* /*id*/, const void* /*unknown*/)
    {
        return kHrOk;
    }

    template <class T>
    Hresult AME_WINABI objSetName(T* self, const char16_t* name)
    {
        self->name = name ? std::u16string(name) : std::u16string();
        return kHrOk;
    }

    void deviceGetDevice(Device* dev, const Guid* iid, void** out) noexcept;

    template <class T>
    void AME_WINABI objGetDevice(T* self, const Guid* iid, void** out)
    {
        deviceGetDevice(self->dev, iid, out);
    }

    // IUnknown + ID3D12Object (+ ID3D12DeviceChild when the interface has it).
    template <class T, class I>
    void addObjectMethods(FunctionTable<I>& t)
    {
        t.template impl<slots::IGraphicsUnknown::QueryInterface, &objQueryInterface<T>>();
        t.template impl<slots::IGraphicsUnknown::AddRef, &objAddRef<T>>();
        t.template impl<slots::IGraphicsUnknown::Release, &objRelease<T>>();
        if constexpr (std::is_base_of_v<slots::ID3D12Object, I>)
        {
            t.template stub<slots::ID3D12Object::GetPrivateData, &objGetPrivateData<T>>();
            t.template stub<slots::ID3D12Object::SetPrivateData, &objSetPrivateData<T>>();
            t.template stub<slots::ID3D12Object::SetPrivateDataInterface, &objSetPrivateDataInterface<T>>();
            t.template impl<slots::ID3D12Object::SetName, &objSetName<T>>();
        }
        if constexpr (std::is_base_of_v<slots::ID3D12DeviceChild, I>)
        {
            t.template impl<slots::ID3D12DeviceChild::GetDevice, &objGetDevice<T>>();
        }
    }

    template <class T>
    void initObject(T& obj, Device* dev, uint64_t table)
    {
        obj.g.unknown.function_table = table;
        obj.g.unknown.ref_count = 1;
        obj.dev = dev;
    }

    // Hands `obj` (refcount 1) to the guest as `riid`, or deletes it if it does not implement that interface.
    template <class T>
    Hresult returnObject(T* obj, const Guid* riid, void** out)
    {
        if (!out)
        {
            // D3D12 allows a null out pointer to test whether creation would succeed.
            delete obj;
            return kHrFalse;
        }
        if (riid && !iidInChain<typename T::Iface>(*riid))
        {
            AME_LOG_WARN("d3d12_xs", "%s does not implement IID %s", T::Iface::kName, formatGuid(*riid).c_str());
            delete obj;
            *out = nullptr;
            return kHrNoInterface;
        }
        *out = obj;
        return kHrOk;
    }

    struct ResourceObj;
    struct HeapObj;

    // Guest memory owned by d3d12 objects (heaps, committed resources, descriptor heaps), allocated
    // with XMemAlloc like the console runtime does. Arguments must match between guestAlloc and guestFree.
    // xgs12_pc_xs.dll uses ObjectType 4 / MemoryType 1 for shader-visible heaps & resources, and 6 / 3 for CPU heaps.
    void* guestAlloc(uint64_t size, bool low_4gb = false, uint32_t object_type = 4, uint32_t memory_type = 1) noexcept;
    void guestFree(void* p, uint64_t size, bool low_4gb = false, uint32_t object_type = 4,
                   uint32_t memory_type = 1) noexcept;

    struct Md5DigestHash
    {
        size_t operator()(const Md5Digest& d) const noexcept
        {
            uint64_t lo = 0;
            uint64_t hi = 0;
            std::memcpy(&lo, d.data(), sizeof(lo));
            std::memcpy(&hi, d.data() + sizeof(lo), sizeof(hi));
            return static_cast<size_t>(lo ^ (hi * 0x9e3779b97f4a7c15ull));
        }
    };

    // Concurrent single-flight cache: fast shared-lock reads on hits, and at most one thread runs `create()` per
    // missing key while other threads requesting the same key wait without holding any lock during creation.
    template <class Key, class Value, class Hash = std::hash<Key>>
    class SingleFlightCache
    {
      public:
        template <class Create>
        Value getOrCreate(const Key& key, Create&& create)
        {
            {
                std::shared_lock lock(mutex_);
                if (auto it = entries_.find(key); it != entries_.end())
                {
                    return it->second;
                }
            }

            {
                std::unique_lock lock(mutex_);
                for (;;)
                {
                    if (auto it = entries_.find(key); it != entries_.end())
                    {
                        return it->second;
                    }
                    if (in_flight_.insert(key).second)
                    {
                        break;
                    }
                    cv_.wait(lock);
                }
            }

            struct InFlightGuard
            {
                SingleFlightCache& self;
                const Key& key;
                bool committed{false};
                ~InFlightGuard()
                {
                    if (!committed)
                    {
                        std::unique_lock lock(self.mutex_);
                        self.in_flight_.erase(key);
                        lock.unlock();
                        self.cv_.notify_all();
                    }
                }
            } guard{*this, key};

            Value value = create();

            std::unique_lock lock(mutex_);
            auto [it, inserted] = entries_.emplace(key, std::move(value));
            in_flight_.erase(key);
            guard.committed = true;
            Value result = it->second;
            lock.unlock();
            cv_.notify_all();
            return result;
        }

      private:
        std::shared_mutex mutex_{};
        std::condition_variable_any cv_{};
        std::unordered_map<Key, Value, Hash> entries_{};
        std::unordered_set<Key, Hash> in_flight_{};
    };

    struct TranslatedStage;   // graphics_pipeline.cpp
    struct TranslatedCompute; // device.cpp
    struct TextureDescriptor;
    struct GraphicsShader;
    struct ComputeShaderObject;
    struct TextureBlitState;
    struct TextureBlitStateDeleter
    {
        void operator()(TextureBlitState* state) const noexcept;
    };
    struct IndirectState; // command_indirect.cpp
    struct IndirectStateDeleter
    {
        void operator()(IndirectState* state) const noexcept;
    };

    struct NativeRtState; // native_rt.cpp
    struct NativeRtStateDeleter
    {
        void operator()(NativeRtState* state) const noexcept;
    };

    struct Device : Object<DeviceFields>
    {
        using Iface = slots::ID3D12Device11;
        std::unique_ptr<VkBackend> vk{};
        void* null_cb{nullptr};
        std::mutex mutex{};
        std::vector<std::pair<uint64_t, uint64_t>> descriptor_heaps{}; // [base, size) of every live heap
        // Live D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER heaps with border color tables (N3).
        struct SamplerHeapInfo
        {
            uint64_t base{0};
            uint32_t count{0};
            uint64_t border_table{0};
        };
        std::vector<SamplerHeapInfo> sampler_heaps{};
        bool lookupSamplerBorderColor(uint64_t descriptor_addr, uint32_t border_index, std::array<float, 4>& out);
        void writeSamplerBorderColor(uint64_t descriptor_addr, const float color[4], uint32_t* dwords);
        void copySamplerBorderColor(uint64_t dst_addr, uint64_t src_addr);
        // Fence value mirrors (GetGpuAddressX), 8 bytes each; slots are not reused.
        std::vector<uint64_t*> fence_pages{};
        uint32_t fence_slots_used{0};
        uint64_t* allocateFenceSlot();
        // Per-submission GPU-visible spill chunks for compute root-parameter spill (CommitParameterSpill, P9).
        // Returned to `spill_free` only when the submission retires so in-flight tables are never overwritten.
        struct SpillChunk
        {
            uint8_t* base{nullptr};
            uint64_t size{0};
            uint64_t used{0};
            bool low_4gb{false};
        };
        std::mutex spill_mutex{};
        std::vector<std::unique_ptr<SpillChunk>> spill_free{};
        std::unique_ptr<SpillChunk> acquireSpillChunk(uint64_t min_bytes);
        void releaseSpillChunks(std::vector<std::unique_ptr<SpillChunk>> chunks);
        std::unique_ptr<VkImageCache> images{}; // shadow images of textures / targets (vk_images.hpp)
        std::unique_ptr<TextureBlitState, TextureBlitStateDeleter> blit_state{}; // lazy compute blit fallback
        // ExecuteIndirect as generated commands: the record expansion shader and the indirect commands layouts.
        std::unique_ptr<IndirectState, IndirectStateDeleter> indirect_state{};
        std::unique_ptr<NativeRtState, NativeRtStateDeleter> native_rt{}; // native acceleration structures
        std::unique_ptr<BindlessHeapSystem> bindless{}; // whole-heap bindless descriptor pools & indirection tables
        std::map<uint64_t, ResourceDesc> textures{}; // live texture resources by VA (mutex), for T# decoding
        // Live buffer resources by VA (mutex): what raw global addresses may reach, imported before a program with
        // an address table runs. One whose import failed is not retried (its memory is likely not committed).
        struct BufferRange
        {
            uint64_t size{0};
            bool import_failed{false};
        };
        std::map<uint64_t, BufferRange> buffers{};
        // 64 MiB cells of guest memory raw addresses stored in memory reach (raw_cells.hpp; its own leaf lock):
        // address-table writes cover their dirty parts.
        raw_cells::CellSet raw_cells{};
        uint64_t imported_raw_cells_generation{~uint64_t{0}};
        std::mutex raw_cover_mutex{}; // one coverage pass at a time (outermost: taken with no other lock held)
        // Bumped (mutex) when buffers or descriptor_heaps change. Address-table writes import them only when this
        // or the backend's import generation moved since the last time they did. Atomic so that bindless syncs can
        // check it without the device lock.
        std::atomic<uint64_t> memory_generation{0};
        uint64_t imported_memory_generation{~uint64_t{0}};
        uint64_t imported_backend_generation{~uint64_t{0}};
        // The shape of the image at `va` for a view: the texture resource there, else what the T# implies.
        VkImageDesc imageDescAt(uint64_t va, const TextureDescriptor* t);
        // Single-lock bindless texture lookup: resolves VkImageDesc, known-resource bit, and ALLOW_UNORDERED_ACCESS.
        VkImageDesc lookupTextureForBindless(uint64_t va, const TextureDescriptor& t, bool& known_out,
                                             bool& allow_uav_out);
        // Builds a VkImageDesc directly from an explicit ResourceDesc without mutating `textures`.
        VkImageDesc imageDescFromResource(uint64_t va, const ResourceDesc& r, const TextureDescriptor* t,
                                          bool use_cached_layout_only = true);
        // Guest-thread deferred XMemFree queue: prevents munmap/userptr PTE invalidation while GPU submissions are
        // still executing against freed resources, heaps, descriptor heaps, or command-allocator upload blocks.
        struct DeferredGuestFree
        {
            std::vector<uint64_t> marks{};
            void* ptr{nullptr};
            uint64_t attrs{0};
        };
        std::mutex deferred_free_mutex{};
        std::vector<DeferredGuestFree> deferred_guest_frees{};
        void drainDeferredGuestFrees(bool force = false) noexcept;
        // True when `va` is a registered live texture resource (CreatePlacedResource / CreateCommittedResource).
        bool isKnownTexture(uint64_t va);
        // True when [va, va + size) lies inside GPU-visible guest memory (XMem, live buffers, or descriptor heaps).
        bool isGpuAddressMapped(uint64_t va, uint64_t size);
        // The longest prefix of [va, va + size) inside GPU-visible guest memory, in whole pages past the first
        // (0 when `va` itself is not mapped).
        uint64_t mappedPrefix(uint64_t va, uint64_t size);
        // Remaining bytes from `va` to the end of the live registered D3D12 buffer containing `va` (0 if none).
        uint64_t bufferTailAt(uint64_t va);
        // The live registered D3D12 buffer containing `va`, as [base, base + size); false if none.
        bool bufferRangeAt(uint64_t va, uint64_t& base, uint64_t& size);
        // Sorted, merged [start, end) byte ranges of live BUFFER resources overlapping [va, va + size), plus the
        // current memory_generation snapshot under `mutex`.
        uint64_t bufferSubrangesOverlapping(uint64_t va, uint64_t size,
                                            std::vector<std::pair<uint64_t, uint64_t>>& out);
        uint64_t memoryGeneration() noexcept;
        // Graphics & compute shader caches: single-flight with shared-lock fast paths so concurrent PSO workers
        // never duplicate translation or vkCreateShadersEXT for the same bytecode, extracted program, or shader key.
        SingleFlightCache<uint64_t, std::shared_ptr<const TranslatedStage>> translations{};
        SingleFlightCache<Md5Digest, std::shared_ptr<const TranslatedStage>, Md5DigestHash> program_translations{};
        SingleFlightCache<uint64_t, std::shared_ptr<const TranslatedCompute>> compute_translations{};
        SingleFlightCache<Md5Digest, std::shared_ptr<const TranslatedCompute>, Md5DigestHash>
            compute_program_translations{};
        TranslationCache translation_store{}; // translation results across runs (graphics and compute)
        // The image class sets programs needed shader variants for, by the key of the program's default
        // translation (knownImageVariants); kept in translation_store as well.
        std::mutex image_variant_mutex{};
        std::unordered_map<Md5Digest, std::vector<shader::ImageClasses>, Md5DigestHash> image_variants{};
        SingleFlightCache<uint64_t, std::shared_ptr<GraphicsShader>> shader_objects{};
        // Driver compiles of graphics stages, shared by every shader object with the same final code and create info.
        SingleFlightCache<uint64_t, std::shared_ptr<AsyncShader>> graphics_shader_code{};
        std::mutex shader_mutex{};
        std::unordered_map<uint64_t, VkDescriptorSetLayout> set_layouts{}; // by binding definitions, never destroyed
        // Pipeline layouts by their set layouts' definitions, never destroyed. NVIDIA keeps 20-100 KB of host heap
        // per pipeline layout (more for larger set layouts), and GTA 6 creates 84K PSOs.
        std::unordered_map<uint64_t, VkPipelineLayout> pipeline_layouts{};
        // Compute shader objects by SPIR-V and bindings: titles create the same compute PSO many times, and NVIDIA
        // keeps about 0.7 MB of host heap per shader object.
        std::unordered_map<uint64_t, std::weak_ptr<ComputeShaderObject>> compute_shaders{};
        std::condition_variable compute_shaders_cv{};
        std::unordered_set<uint64_t> compute_shaders_in_flight{};
        VkDescriptorSetLayout empty_set_layout{VK_NULL_HANDLE};
        std::atomic<VkDescriptorSetLayout> shared_set_layout{VK_NULL_HANDLE}; // graphics stages' common layout
        VkDescriptorSetLayout bindless_res_set_layout{VK_NULL_HANDLE};        // cached from BindlessHeapSystem
        VkDescriptorSetLayout bindless_smp_set_layout{VK_NULL_HANDLE};        // cached from BindlessHeapSystem
        std::atomic<VkPipelineLayout> shared_graphics_pipeline_layout{VK_NULL_HANDLE};
        VkQueryPool timestamps{VK_NULL_HANDLE}; // ring shared by all queues (timestampPool())
        std::atomic<uint32_t> next_timestamp{0};
        // Query segments (command_queries.cpp): occlusion and pipeline statistics pools a submission takes and gives
        // back once it completes, and query_sum.comp. Never destroyed.
        std::mutex query_mutex{};
        std::array<std::vector<VkQueryPool>, 2> query_segment_pools{};
        VkPipelineLayout query_sum_layout{VK_NULL_HANDLE};
        VkShaderEXT query_sum_shader{VK_NULL_HANDLE};
        bool query_sum_tried{false};
        // Translation counters, logged with the PresentX rate.
        std::atomic<uint64_t> draws{0};
        std::atomic<uint64_t> draws_skipped{0};
        std::atomic<uint64_t> draws_total{0}; // never reset (frame dumps count draws per frame)
        std::atomic<uint64_t> clears{0};
        std::atomic<uint64_t> graphics_psos{0};
        std::atomic<uint64_t> graphics_psos_untranslated{0};
    };

    struct DescriptorHeapObj : Object<PlainFields>
    {
        using Iface = slots::ID3D12DescriptorHeap;
        DescriptorHeapDesc desc{};
        uint32_t increment{0};
        uint8_t* base{nullptr};
        uint64_t bytes{0};
        uint64_t border_table_offset{0}; // non-zero for D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER (N3)
        ~DescriptorHeapObj();
    };

    struct HeapObj : Object<PlainFields>
    {
        using Iface = slots::ID3D12Heap1;
        HeapDesc desc{};
        uint8_t* base{nullptr};
        ~HeapObj();
    };

    struct ResourceObj : Object<PlainFields>
    {
        using Iface = slots::ID3D12Resource2;
        ResourceDesc desc{};
        HeapProperties heap_props{};
        uint32_t heap_flags{0};
        uint64_t va{0};
        uint64_t size{0};
        bool owns_memory{false}; // committed resources free their memory on release
        HeapObj* heap{nullptr}; // placed resources keep their heap alive
        ~ResourceObj();
    };

    // D3D12 root signature as parsed from an RTS0 blob (root_signature.cpp).
    struct RootSignatureLayout
    {
        struct Range
        {
            uint32_t type{0};
            uint32_t num_descriptors{0};
            uint32_t base_register{0};
            uint32_t space{0};
            uint32_t flags{0};
            uint32_t offset{0};
        };
        struct Parameter
        {
            uint32_t type{0};
            uint32_t visibility{0};
            uint32_t shader_register{0};
            uint32_t space{0};
            uint32_t num_32bit_values{0};
            uint32_t flags{0};
            std::vector<Range> ranges{};
        };
        uint32_t version{kRootSignatureVersion1_1};
        uint32_t flags{0};
        std::vector<Parameter> parameters{};
        std::vector<StaticSamplerDesc> static_samplers{};
    };

    // RTS0 (de)serialization. `blob` may be a DXBC container holding an RTS0 part or a bare RTS0 payload.
    bool parseRootSignature(const uint8_t* blob, size_t size, RootSignatureLayout& out, std::string* error);
    std::vector<uint8_t> serializeRootSignature(const RootSignatureLayout& layout);
    // Turns a guest D3D12_VERSIONED_ROOT_SIGNATURE_DESC into the layout; false on malformed input.
    bool layoutFromDesc(const VersionedRootSignatureDesc& desc, RootSignatureLayout& out, std::string* error);

    struct RootSignatureObj : Object<PlainFields>
    {
        using Iface = slots::ID3D12RootSignature;
        RootSignatureLayout layout{};
    };

    // One translated graphics stage as a shader object, shared by every PSO that links it the same way.
    // Descriptor set index = the stage's slot (kGraphicsSet*), so stages of different PSOs combine freely.
    // Sets 3 and 4 hold the persistent device-wide bindless resource and sampler descriptor pools.
    constexpr uint32_t kGraphicsSetVertex = 0; // VS or MS
    constexpr uint32_t kGraphicsSetFragment = 1;
    constexpr uint32_t kGraphicsSetGeometry = 2;
    constexpr uint32_t kGraphicsStageSets = 3;
    constexpr uint32_t kGraphicsSetResourceHeap = 3;
    constexpr uint32_t kGraphicsSetSamplerHeap = 4;
    constexpr uint32_t kGraphicsSets = 5;

    constexpr uint32_t kComputeSetLocal = 0;
    constexpr uint32_t kComputeSetResourceHeap = 1;
    constexpr uint32_t kComputeSetSamplerHeap = 2;
    constexpr uint32_t kComputeSets = 3;
    // Graphics user data pushed per draw: one block of 32 dwords per hardware user-data register set, the geometry
    // front end (VS / MS / ES+GS) at dword 0 and PS at dword 32 (shader::graphicsUserDataOffsetDwords).
    constexpr uint32_t kGraphicsUserDataDwords = shader::kGraphicsUserDataDwords;
    constexpr uint32_t kGraphicsPushBytes = 2 * kGraphicsUserDataDwords * 4;

    // A shader translated with the image bindings of an ImageClasses declared with that class (the views imageView
    // chose for the formats bound to them). Its translation and driver compile run as one job on the backend's
    // compile pool, counted in the compile counts the title is held at PresentX for (variantCompileBegin); recorded
    // work that needs it parks its queue until `build` is ready (Translation::paused_compile) instead of waiting on
    // the translating thread.
    struct ShaderVariant
    {
        std::shared_ptr<AsyncShader> build{}; // ready once the object below is set and compiled
        std::shared_ptr<ComputeShaderObject> compute{}; // null when the variant failed
        std::shared_ptr<GraphicsShader> graphics{};
    };

    struct GraphicsShader
    {
        VkShaderStageFlagBits stage{VK_SHADER_STAGE_VERTEX_BIT};
        uint32_t set{0};
        VkShaderEXT shader{VK_NULL_HANDLE};
        std::shared_ptr<AsyncShader> async{}; // set instead of `shader` while the driver compile may be running
        // The shader object for binding; waits for its compile (VK_NULL_HANDLE when that failed).
        VkShaderEXT handle() const { return async ? async->get() : shader; }
        shader::NativeProgram program{}; // FSSM root layout, used to resolve root arguments
        uint64_t code_hash{0};           // shader::programCodeHash(program.code)
        shader::ResourcePlan plan{};
        shader::GraphicsInterface iface{};
        VkDescriptorSetLayout set_layout{VK_NULL_HANDLE};
        VkDeviceSize set_layout_size{0};
        VkDeviceSize set_extent{0}; // bytes up to the end of the last binding the shader reads
        std::vector<VkDeviceSize> binding_offsets{}; // per plan.bindings entry
        std::vector<uint32_t> binding_counts{};
        Md5Digest program_key{}; // of the stage's translation (knownImageVariants)
        // shader::imageClassBindings(plan), and how to build this object's variant for bound images of the other
        // class (graphicsShaderVariant): the same object from the stage translated with those bindings' classes.
        uint64_t class_bindings{0};
        std::function<std::shared_ptr<GraphicsShader>(const shader::ImageClasses&)> make_variant{};
        mutable std::mutex variant_mutex{};
        mutable std::map<shader::ImageClasses, std::shared_ptr<ShaderVariant>> variants{};
    };

    // The variant of `sh` for the image classes imageView chose (non-empty `classes`), its build started on first
    // request. Its `graphics` is null when the variant failed.
    std::shared_ptr<ShaderVariant> graphicsShaderVariant(Device& dev, const GraphicsShader& sh,
                                                         const shader::ImageClasses& classes, bool urgent = true);

    // A descriptor the first stage reads from a root table at `from_bytes`, which the PS (and the table the title
    // writes) has at `to_bytes` (see GraphicsPipeline::geo_table_remap).
    struct TableRemap
    {
        uint32_t user_data_dword{0};
        uint32_t from_bytes{0};
        uint32_t to_bytes{0};
    };

    // Graphics PSO: linked stages plus the state D3D12 bakes into the PSO, applied as dynamic state per draw.
    struct GraphicsPipeline
    {
        std::vector<std::shared_ptr<GraphicsShader>> shaders{}; // VS or MS first, then optional GS, then optional PS
        // Some GTA 6 Scaleform VS and PS programs disagree on a shared root table's layout. The VS's descriptors
        // are read where the PS layout has the same register (GraphicsPipeline.cpp tableRemapFor).
        std::vector<TableRemap> geo_table_remap{};
        // RECTLIST draws (Vulkan has no rectangle topology): the VS built to feed a geometry shader that completes
        // each triangle to its rectangle. Only for PSOs whose topology type is RECT.
        std::shared_ptr<GraphicsShader> rect_vs{};
        std::shared_ptr<GraphicsShader> rect_gs{};
        bool mesh{false};
        bool has_bindless_resources{false};
        bool has_bindless_samplers{false};
        bool has_bindless_storage_images{false};
        VkPipelineLayout layout{VK_NULL_HANDLE};
        BlendDesc blend{};
        uint32_t sample_mask{0xFFFFFFFFu};
        RasterizerDesc rasterizer{};
        DepthStencilDesc1 depth_stencil{};
        std::vector<VkVertexInputAttributeDescription2EXT> attributes{};
        std::array<uint32_t, 32> slot_divisor{}; // per input slot: 0 per-vertex, else per-instance step rate
        uint32_t slots_used{0};                   // bit per input slot
        uint32_t ib_strip_cut{0};
        uint32_t topology_type{kTopologyTypeTriangle};
        RtFormatArray rt_formats{};
        uint32_t dsv_format{0};
        SampleDesc sample{1, 0};
    };

    // A compute shader object shared by the PSOs with the same translation and bindings (device::compute_shaders).
    struct ComputeShaderObject
    {
        VkBackend* vk{nullptr};
        VkShaderEXT shader{VK_NULL_HANDLE};
        std::shared_ptr<AsyncShader> async{}; // as GraphicsShader::async
        VkShaderEXT handle() const { return async ? async->get() : shader; }
        ComputeShaderObject() = default;
        ComputeShaderObject(const ComputeShaderObject&) = delete;
        ComputeShaderObject& operator=(const ComputeShaderObject&) = delete;
        ~ComputeShaderObject();
    };

    struct PipelineStateObj : Object<PipelineStateFields>
    {
        using Iface = slots::ID3D12PipelineState;
        std::unique_ptr<GraphicsPipeline> graphics{};
        RootSignatureObj* root_signature{nullptr};
        shader::NativeProgram program{};
        uint64_t code_hash{0}; // compute: shader::programCodeHash(program.code)
        shader::ResourcePlan plan{};
        uint32_t wave_size{64};
        std::shared_ptr<ComputeShaderObject> compute_shader{}; // compute: null when translation failed
        VkDescriptorSetLayout set_layout{VK_NULL_HANDLE};    // compute: shared (device::set_layouts)
        VkPipelineLayout pipeline_layout{VK_NULL_HANDLE}; // compute: shared (device::pipeline_layouts)
        VkDeviceSize set_layout_size{0};
        bool has_bindless_resources{false};
        bool has_bindless_samplers{false};
        bool has_bindless_storage_images{false};
        std::vector<VkDeviceSize> binding_offsets{}; // per plan.bindings entry
        std::vector<uint32_t> binding_counts{};
        // compute: shader::imageClassBindings(plan), and the shader variants for bound images of the other class
        // (computeShaderVariant), built from `translation`.
        uint64_t class_bindings{0};
        std::shared_ptr<const TranslatedCompute> translation{};
        std::mutex variant_mutex{};
        std::map<shader::ImageClasses, std::shared_ptr<ShaderVariant>> variants{};
        ~PipelineStateObj();
    };

    // The image class sets the program whose default translation has `program_key` needed variants for, in this run
    // or (through the translation store) an earlier one with the same translator: PSO creation starts them.
    std::vector<shader::ImageClasses> knownImageVariants(Device& dev, const Md5Digest& program_key);
    void noteImageVariant(Device& dev, const Md5Digest& program_key, const shader::ImageClasses& classes);

    // The variant of `pso`'s compute shader for the image classes imageView chose (non-empty `classes`), its build
    // started on first request. Its `compute` is null when the translation failed; its build's shader is
    // VK_NULL_HANDLE when the translation or the driver compile failed.
    // `urgent`: recorded work waits for it (else it is started ahead of use, at PSO creation).
    std::shared_ptr<ShaderVariant> computeShaderVariant(Device& dev, PipelineStateObj& pso,
                                                        const shader::ImageClasses& classes, bool urgent = true);

    // The title bound `pso` on a command list: its shaders that are still waiting to be compiled go to the front
    // of the compile queue, so they are usually ready by the time the list is executed.
    void prioritizePipelineCompiles(Device& dev, const PipelineStateObj& pso);

    constexpr uint32_t kUserDataDwords = shader::kComputeUserDataDwords; // compute user SGPRs (COMPUTE_USER_DATA_0..15)
    constexpr uint32_t kComputePushDwords = shader::kComputePushDwords;  // user data + DispatchX thread limits + pad
    // RDNA2 COMPUTE_DISPATCH_INITIATOR::USE_THREAD_DIMENSIONS: DispatchX x/y/z are thread counts, not group counts.
    constexpr uint32_t kDispatchFlagUseThreadDimensions = 0x20u;

    struct FenceObj : Object<PlainFields>
    {
        using Iface = slots::ID3D12Fence1;
        uint32_t flags{0};
        // GetGpuAddressX: single-source-of-truth 64-bit guest word (Step 6 / R4). GPU signals write it bottom-of-pipe
        // with a ledger entry; CPU signals store it directly; backwards Signal values work naturally.
        uint64_t* value_mirror{nullptr};
    };

    struct CommandAllocatorObj : Object<PlainFields>
    {
        using Iface = slots::ID3D12CommandAllocator;
        uint32_t type{0};
        // AllocateFromCommandAllocatorX: GPU-visible guest memory handed out linearly and reused after Reset (the
        // title must not reset an allocator before the GPU is done with its lists).
        struct Block
        {
            uint8_t* base{nullptr};
            uint64_t size{0};
        };
        struct RetiredBlockSet
        {
            std::vector<uint64_t> marks{};
            std::vector<Block> blocks{};
        };
        std::mutex arena_mutex{};
        std::vector<Block> blocks{};
        std::vector<Block> free_blocks{};
        std::vector<RetiredBlockSet> retired_blocks{};
        size_t current{0};
        uint64_t used{0};
        void reclaimRetiredBlocksLocked();
        void* allocate(uint64_t size, uint64_t alignment);
        void resetArena();
        ~CommandAllocatorObj();
    };

    // The bytes of one resolved query: D3D12_QUERY_DATA_PIPELINE_STATISTICS's 11 counters, or one UINT64.
    constexpr uint32_t queryResultBytes(uint32_t heap_type) noexcept
    {
        return heap_type == kQueryHeapTypePipelineStatistics ? 11u * 8u : 8u;
    }

    struct QueryHeapObj : Object<PlainFields>
    {
        using Iface = slots::ID3D12QueryHeap;
        QueryHeapDesc desc{};
        VkQueryPool pool{VK_NULL_HANDLE}; // timestamp heaps
        std::vector<uint8_t> written{};   // timestamp heaps: non-zero once EndQuery has written that slot (C7)
        // Occlusion and pipeline statistics heaps: the results, as the console's heap memory holds the counters.
        // EndQuery writes a slot (command_queries.cpp) and ResolveQueryData copies what is there; slots start at 0.
        VkBuffer results{VK_NULL_HANDLE};
        VkDeviceMemory results_memory{VK_NULL_HANDLE};
        VkDeviceAddress results_address{0};
        ~QueryHeapObj();
    };

    struct CommandSignatureObj : Object<PlainFields>
    {
        using Iface = slots::ID3D12CommandSignature;
        uint32_t byte_stride{0};
        std::vector<IndirectArgumentDesc> arguments{};
    };

    // Bytes an argument occupies in a command record (command_indirect.cpp).
    uint32_t indirectArgumentSize(const IndirectArgumentDesc& a) noexcept;

    // Where in the pipeline a Write*BitValue*X lands (xgs12_pc_xs.dll): BottomOfPipe(2)X is a RELEASE_MEM end-of-pipe
    // event (after all preceding work), TopOfPipeX a WRITE_DATA the command processor executes when it reaches the
    // packet (preceding work may still run), BottomOfShaderX a RELEASE_MEM CS_DONE / PS_DONE end-of-shader event
    // (preceding compute or pixel shader waves done, render back-end output not necessarily).
    enum class WriteValuePoint : uint32_t
    {
        bottom_of_pipe,
        top_of_pipe,
        bottom_of_compute_shader,
        bottom_of_pixel_shader,
    };

    // Recorded command stream. Descriptors and guest memory are resolved at ExecuteCommandLists time, as D3D12
    // only requires heap contents to be valid when the GPU runs the list. CPU descriptors (RTV/DSV) are read when
    // recorded, as D3D12 requires.
    struct RecordedCommand
    {
        enum class Kind : uint8_t
        {
            clear_state,
            set_pipeline,
            set_root_signature,
            set_root_table,
            set_root_constants,
            set_root_va,
            set_descriptor_heaps, // a = CBV/SRV/UAV heap base, b = sampler heap base (0 = not set)
            dispatch,             // xyz = groups (or threads when index & kDispatchFlagUseThreadDimensions), index = flags
            copy_buffer,
            barrier,
            // graphics state (payload in CommandListObj::data unless noted)
            set_topology,      // index = D3D_PRIMITIVE_TOPOLOGY
            set_viewports,     // count viewports
            set_scissors,      // count rects
            set_blend_factor,  // 4 floats
            set_stencil_ref,   // index
            set_depth_bounds,  // 2 floats
            set_index_buffer,  // IndexBufferView
            set_vertex_buffers, // index = first slot, count views
            set_render_targets, // count RTV target_view_descriptors, then the DSV one (magic 0 = none)
            clear_rtv,         // target view, 4 floats, count rects
            clear_dsv,         // target view, index = flags, depth/stencil in xyz, count rects
            clear_uav,         // ClearUavPayload, count rects
            draw,              // DrawArguments
            draw_indexed,      // DrawIndexedArguments
            dispatch_mesh,     // xyz
            execute_indirect,  // a = signature, b = argument VA, size = count VA, count = max commands
            write_value,       // a = dst VA, b = value, count = 4 / 8, index = D3D12XBOX_WRITE_VALUE_BOP_FLAGS
                               // timestamp bits, xyz[0] = WriteValuePoint
            begin_query,       // a = heap, index = query, count = type
            end_query,
            resolve_query,     // a = heap, b = dst VA, index = first, count = number, xyz[0] = type
            copy_texture,      // TextureCopyPayload
            blit_texture,      // TextureBlitPayload
            wait_value,        // a = VA, b = reference, size = mask, count = 4 / 8, index = D3D12_COMPARISON_FUNC
            set_predication,   // a = predicate VA (0 = off), index = D3D12_PREDICATION_OP
            // Native acceleration structures (native_rt.hpp): count native_rt::AsBuildRecords, then index geometry
            // descs and size postbuild descs.
            build_as,
            copy_as,           // a = dst VA, b = src VA, index = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE
        };
        Kind op{};
        bool graphics{false}; // root arguments: graphics (true) or compute bind point
        uint32_t index{0};    // root parameter index / first constant
        uint32_t count{0};    // constants count
        uint32_t xyz[3]{};    // dispatch
        uint64_t a{0};        // table handle, root VA, dst VA, pipeline/root signature pointer
        uint64_t b{0};        // src VA
        uint64_t size{0};     // copy size
        uint32_t constants_offset{0}; // into CommandListObj::constants
        uint32_t data_offset{0};      // into CommandListObj::data
    };

    // ClearUnorderedAccessViewUint / ClearUnorderedAccessViewFloat payload (optional rects follow).
    struct ClearUavPayload
    {
        uint32_t descriptor[8];
        GpuVa resource_va;
        uint64_t resource_size;
        ResourceDesc resource_desc;
        uint32_t values[4];
        uint32_t is_float;
        uint32_t pad;
    };

    // CopyTextureRegion as recorded: both locations resolved to the resource's VA and description.
    struct TextureCopyPayload
    {
        struct Side
        {
            GpuVa va;
            ResourceDesc resource;
            TextureCopyLocation location;
        };
        Side dst;
        Side src;
        uint32_t dst_xyz[3];
        uint32_t has_box;
        Box src_box;
    };

    // HLE scaled linear blit (texture_blit.cpp): source/destination resources captured at record time.
    struct TextureBlitPayload
    {
        GpuVa src_va;
        ResourceDesc src_resource;
        GpuVa dst_va;
        ResourceDesc dst_resource;
        uint32_t src_width;
        uint32_t src_height;
        uint32_t dst_width;
        uint32_t dst_height;
        uint32_t src_dxgi_format;
        uint32_t dst_dxgi_format;
    };

    struct CommandQueueObj;

    // Immutable-once-closed recorded command payload, shared by ref so ID3D12GraphicsCommandList::Reset immediately
    // after ExecuteCommandLists detaches cleanly without mutating CPU-parked or in-flight lists (Step 4 / R7).
    struct CommandListStream
    {
        std::vector<RecordedCommand> commands{};
        std::vector<uint32_t> constants{};
        std::vector<uint8_t> data{}; // payloads of graphics commands
        std::vector<PipelineStateObj*> referenced_psos{}; // AddRef'd while live
        std::vector<QueryHeapObj*> referenced_queries{};  // AddRef'd while live
        void clear();
        ~CommandListStream();
    };

    struct CommandListObj : Object<CommandListFields>
    {
        using Iface = slots::ID3D12GraphicsCommandList8;
        std::mutex record_mutex{}; // serializes concurrent recording and open-list flushing (P7)
        bool open{true};
        bool minimal_state{false}; // ResetX(D3D12XBOX_COMMAND_LIST_RESET_FLAG_MINIMAL_STATE) (C12)
        CommandAllocatorObj* allocator{nullptr}; // from creation or the last Reset; the title keeps it alive
        CommandQueueObj* attached_queue{nullptr}; // open list attached by execute-before-close (C5)
        size_t submitted_commands{0};             // commands already flushed while open (C5)
        std::shared_ptr<CommandListStream> stream{std::make_shared<CommandListStream>()};
        void clearRecording();
        ~CommandListObj();
    };

    struct CommandQueueObj : Object<CommandQueueFields>
    {
        using Iface = slots::ID3D12CommandQueue;
        CommandQueueDesc desc{};
        VkQueueState* queue{nullptr};
        uint64_t vq_id{0};
        VkSemaphore vq_timeline{VK_NULL_HANDLE};
        std::atomic<uint64_t> vq_submitted{0};
        std::shared_ptr<VkVirtualQueueMark> vq_mark{};
        bool suspended{false}; // SuspendX / ResumeX (Q13)
        // Persisted command-list ExecState across MINIMAL_STATE lists on this queue (C12).
        std::shared_ptr<void> persisted_state{};
        // Fence / cross-queue timeline waits for this queue's next submission, under queue->submit_mutex.
        std::vector<std::pair<VkSemaphore, uint64_t>> waits{};
        // Per-D3D-queue CPU-parked submissions and dedicated executor thread (eliminates shared-VkQueue wait
        // deadlocks W1/R1 and avoids blocking the global waiter thread behind PSO compiles).
        struct ParkedItem
        {
            bool has_gate{false};
            uint64_t gate_va{0};
            uint32_t gate_bytes{8};
            uint32_t gate_func{0};
            uint64_t gate_reference{0};
            uint64_t gate_mask{~uint64_t{0}};
            uint64_t gate_own_entry_id{0};
            // Returns a continuation ParkedItem if execution paused again at another memory/fence wait.
            std::function<std::optional<ParkedItem>(std::optional<std::pair<VkSemaphore, uint64_t>>)> run{};
        };
        std::mutex park_mutex{};
        std::condition_variable park_cv{};
        std::deque<ParkedItem> parked{};
        bool park_active{false};
        bool park_waiting{false};
        bool park_ready{false};
        std::optional<std::pair<VkSemaphore, uint64_t>> park_unpark_wait{};
        // VkImageCache::harvestPoint() taken when a wait on this queue passed on a value guest memory held (which the
        // CPU may have written): the work after it reads guest writes at least that new.
        std::atomic<uint64_t> harvest_floor{0};
        bool executor_started{false};
        bool executor_stop{false};
        std::thread executor_thread{};
        ~CommandQueueObj();
    };

    // Entry points shared between translation units.
    const uint64_t* pipelineStateTable() noexcept;
    Hresult createComputePso(Device* self, const ComputePipelineStateDesc& desc, const Guid* riid, void** out);
    // GraphicsPipeline.cpp
    Hresult AME_WINABI devCreatePipelineState(Device* self, const PipelineStateStreamDesc* desc, const Guid* riid,
                                                 void** out);
    Hresult AME_WINABI devCreateGraphicsPipelineState(Device* self, const GraphicsPipelineStateDesc* desc,
                                                          const Guid* riid, void** out);
    Hresult AME_WINABI devCreateGraphicsPipelineStateX(Device* self, const GraphicsPipelineStateDesc* desc,
                                                            uint32_t num_ext, const void* ext, const Guid* riid,
                                                            void** out);
    const uint64_t* commandListTable() noexcept;
    const uint64_t* commandQueueTable() noexcept;
    const uint64_t* resourceTable() noexcept;
    struct TextureBlitResult
    {
        VkGuestImage* dst_image{nullptr};
        bool rebound_descriptors{false};
    };
    TextureBlitResult executeTextureBlit(Device& dev, VkCommandBuffer cb, bool queue_has_graphics,
                                         const TextureBlitPayload& p, std::vector<std::function<void()>>& completions,
                                         const QueuePoint& at);
    void executeCommandLists(CommandQueueObj& queue, uint32_t count, CommandListObj* const* lists);
    void flushOpenCommandList(CommandQueueObj& queue, CommandListObj& list);
    // Runs `fn` immediately on `queue` or queues it in FIFO order behind any CPU-parked memory/fence waits on `queue`.
    void submitOnCommandQueue(CommandQueueObj& queue, std::function<void()> fn);
    // Orders `queue`'s subsequent work after `fence` reaches `value`, parking on CPU if the signal is not submitted yet.
    void enqueueFenceWait(CommandQueueObj& queue, FenceObj& fence, uint64_t value);
    // After a device loss: the programs of each queue's first incomplete submissions.
    void reportLostSubmissions(VkBackend& vk);
    // command_execute.cpp: a global memory barrier, as between console command lists.
    void recordMemoryBarrier(VkCommandBuffer cb, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access);
    // Runs `fn` on a host thread once `queue` has completed submission `value` (CPU-side stand-ins for GPU writes to
    // memory the device cannot import).
    void runAfterSubmission(VkBackend& vk, VkQueueState& queue, uint64_t value, std::function<void()> fn);
    // The timestamp query pool shared by all queues (Write64BitValueBottomOfPipeX GPU_TIMESTAMP, EndQuery).
    VkQueryPool timestampPool(Device& dev, uint32_t& index);

    // present.cpp: presentation, frame pacing and GPU page mappings.
    void presentAttach(Device& dev); // after device creation: opens the swapchain when a window exists
    Hresult AME_WINABI queuePresentX(CommandQueueObj* self, uint32_t plane_count,
                                       const PresentPlaneParameters* planes, const PresentParameters* params);
    Hresult AME_WINABI queueCopyPageMappingsX(CommandQueueObj* self, GpuVa destination, uint32_t range_count,
                                                  const PageMappingRange* ranges, GpuVa pool, uint32_t pool_pages,
                                                  uint32_t flags);
    Hresult AME_WINABI queueClearPageMappingsX(CommandQueueObj* self, GpuVa destination, uint32_t page_count,
                                                   uint32_t flags);
    Hresult AME_WINABI queueCopyPageMappingsBatchX(CommandQueueObj* self, uint32_t batch_count,
                                                        const PageMappingBatch* batches, GpuVa pool,
                                                        uint32_t pool_pages, uint32_t flags);
    Hresult AME_WINABI devRegisterPagePoolX(Device* self, GpuVa address, uint32_t pages, uint64_t* out);
    Hresult AME_WINABI devRegisterPagePool2X(Device* self, GpuVa address, uint32_t pages, uint32_t flags,
                                                 uint64_t* out);
    Hresult AME_WINABI devUnregisterPagePoolX(Device* self, uint64_t pool);
    Hresult AME_WINABI devSetFrameIntervalX(Device* self, void* output, uint32_t length_us, uint32_t period,
                                                uint32_t flags);
    Hresult AME_WINABI devScheduleFrameEventX(Device* self, uint32_t type, uint32_t offset_us, void* signals,
                                                  uint32_t flags);
    Hresult AME_WINABI devWaitFrameEventX(Device* self, uint32_t type, uint32_t timeout_ms,
                                              const WaitFrameObjectList* waits, uint32_t flags,
                                              FramePipelineToken* token);
    Hresult AME_WINABI devGetFrameStatisticsX(Device* self, FramePipelineToken token, uint32_t type_set,
                                                  uint32_t* count, FrameStatistics* statistics);

    // QueryPerformanceCounter-based times of one presented frame (the title's QPC: guest time, 100 ns ticks).
    struct FrameTimes
    {
        FramePipelineToken token{0};
        uint64_t origin{0};       // the origin wait that handed out the token returned
        uint64_t present_call{0}; // PresentX entered
        uint64_t present_queue{0}; // PresentX paced the frame and queued it
        uint64_t vsync{0};        // the interval boundary the frame is shown at
        uint32_t plane_count{1};
    };
    struct FrameIntervalState
    {
        uint32_t length_us{16667};
        uint32_t period{1};
        uint32_t flags{0};
    };
    // GetFrameStatisticsX for one frame (`times` null: not presented or out of history) at QPC time `now`. Fills
    // interval, origin event, render, present and display entries in that order; display only once flipped.
    Hresult fillFrameStatistics(const FrameTimes* times, const FrameIntervalState& interval, uint64_t now,
                                uint32_t type_set, uint32_t* count, FrameStatistics* statistics);

    // Hardware V# (RDNA2 buffer resource) helpers.
    struct BufferDescriptor
    {
        uint64_t va{0};
        uint64_t bytes{0};
        uint32_t stride{0};
        uint32_t format{0}; // GFX10 BUF_FMT
    };
    BufferDescriptor decodeBufferDescriptor(const uint32_t* dwords) noexcept;
    // NUM_RECORDS of the V# `dwords` cut to `bytes` from its base (records when structured, bytes when raw), for a
    // binding that covers less than the V# declares: shaders bound typed and offset-entry buffers by these records.
    uint32_t boundNumRecords(const uint32_t* dwords, uint64_t bytes) noexcept;
    // Why a buffer descriptor binds nothing (reads 0, drops writes), or `clamped` when it binds less than it declares.
    enum class BufferDrop : uint8_t
    {
        not_buffer,     // TYPE [127:126] != 0: a T# or other data
        invalid_format, // DST_SEL and FORMAT all zero (INVALID format: an unbound resource), or a reserved FORMAT
        no_records,     // NUM_RECORDS 0
        bad_va,         // base below 64 KiB
        unmapped,       // no mapped guest memory at the base
        unresolved,     // mapped, but no Vulkan buffer covers it
        misaligned,     // base not at minStorageBufferOffsetAlignment where the binding cannot carry the offset
        no_texel,       // typed view of a format with no texel buffer support
        clamped,        // NUM_RECORDS reaches past the mapped memory: bound up to its end
        // Not a loss: base not at minStorageBufferOffsetAlignment, bound from the aligned address below it with the
        // offset in its typed buffer table entry (shader::ResourceBinding::offset_entry, bindless heap slots).
        offset_bound,
        count,
    };
    // Counts a buffer descriptor that binds less than it declares (or, for offset_bound, from below its base);
    // every 10 s logs the counts by reason with a few sample base addresses.
    void noteBufferDrop(BufferDrop why, uint64_t va) noexcept;
    // Checks a V# as RDNA2 reads it for untyped MUBUF access (ISA 8.1.4, 8.1.8): format and DST_SEL come from the
    // opcode, so they only matter when they say INVALID; NUM_RECORDS only bounds the range. Distinguishes V#s from
    // T#s and non-descriptor data when scanning mixed/sparse descriptor heaps. `out.bytes` is capped at 16 GiB.
    std::optional<BufferDrop> checkBufferDescriptor(const uint32_t* dwords, BufferDescriptor& out) noexcept;
    bool isPlausibleBufferDescriptor(const uint32_t* dwords, BufferDescriptor& out) noexcept;
    void encodeBufferDescriptor(uint32_t* dwords, uint64_t va, uint32_t num_records, uint32_t stride, uint32_t format,
                                  bool raw) noexcept;
    VkFormat vkFormatFromGfx10(uint32_t fmt) noexcept;
    VkDescriptorType vkDescriptorType(shader::ResourceKind k) noexcept;
    uint32_t gfx10FormatFromDxgi(uint32_t dxgi) noexcept;
    uint32_t dxgiFormatBytes(uint32_t dxgi) noexcept;

    enum class FormatClass : uint8_t
    {
        fp,
        uint,
        sint,
    };
    constexpr uint32_t kFormatDepth = 1u << 0;
    constexpr uint32_t kFormatStencil = 1u << 1;
    constexpr uint32_t kFormatBlockCompressed = 1u << 2;

    struct DxgiFormatInfo
    {
        VkFormat vk{VK_FORMAT_UNDEFINED}; // image / attachment format (typeless: a member of the family)
        uint32_t gfx10{0};                 // GFX10 image FORMAT for T#s
        uint32_t bytes{0};                 // per texel, or per 4x4 block when block compressed
        FormatClass cls{FormatClass::fp};
        std::array<uint8_t, 4> dst_sel{4, 5, 6, 7}; // T# DST_SEL_XYZW (SQ_SEL_*)
        uint32_t flags{0};
    };
    const DxgiFormatInfo& dxgiFormat(uint32_t dxgi) noexcept;
    // A one-channel alpha format: an R8 image here, sampled through an alpha-only swizzle and rendered with the
    // exported alpha moved to red (GraphicsCompileOptions::render_target_alpha_only).
    constexpr uint32_t kDxgiFormatA8Unorm = 65;
    // A colour DXGI format whose T# FORMAT is `gfx10` (the first in DXGI order; 0 when none), for T#s the title
    // built over memory no resource describes: it gives the element size and block shape XG lays the memory out by.
    uint32_t dxgiFormatForGfx10(uint32_t gfx10) noexcept;
    // Depth attachment format of a DXGI format usable with a DSV (typeless/colour aliases included).
    VkFormat depthFormatFor(uint32_t dxgi) noexcept;
    // Same-size view format of `f` whose numeric class is `want` (the class the translated shader declared).
    VkFormat numericViewFormat(VkFormat f, FormatClass want) noexcept;
    // The integer class of a format with 8-, 16- or 10:10:10:2-bit integer channels, whose texels no float view
    // keeps (a shader must declare the integer type to read or store them); fp for every other format.
    FormatClass narrowIntegerClass(VkFormat f) noexcept;
    // The class a load or store view of `f` must have for the shader to see the texels the hardware converts them
    // to: narrowIntegerClass for integer formats, fp for normalized, float, packed and compressed formats narrower
    // than 32 bits a channel; nullopt for 32-bit channels, whose bits every class views unchanged.
    std::optional<FormatClass> requiredViewClass(VkFormat f) noexcept;
    // The clear value a D3D float clear colour (ClearRenderTargetView, ClearUnorderedAccessViewFloat) writes to a
    // view of `f`: integer channels saturate to their range, truncated toward zero, NaN as 0
    // (TinyD3DX::ConvertColorToNative, xgs12_pc_xs.dll 0x180119650); other formats take the floats, which Vulkan
    // converts as the console does.
    VkClearColorValue floatClearColorValue(VkFormat f, const float* color) noexcept;

    enum : uint32_t // SQ_RSRC_IMG_* (T# TYPE)
    {
        kImgType1D = 8,
        kImgType2D = 9,
        kImgType3D = 10,
        kImgTypeCube = 11,
        kImgType1DArray = 12,
        kImgType2DArray = 13,
        kImgType2DMsaa = 14,
        kImgType2DMsaaArray = 15,
    };

    // Decoded RDNA2 image descriptor (T#), SQ_IMG_RSRC_WORD0..5.
    struct TextureDescriptor
    {
        uint64_t va{0};
        uint32_t format{0}; // GFX10 image format
        uint32_t width{1};
        uint32_t height{1};
        uint32_t depth{0}; // 3D: depth - 1; arrays: last slice of the view
        uint32_t type{kImgType2D};
        uint32_t base_level{0};
        uint32_t last_level{0};
        uint32_t max_mip{0}; // resource mip count - 1
        uint32_t base_array{0};
        uint32_t sw_mode{0};
        std::array<uint8_t, 4> dst_sel{4, 5, 6, 7};
    };
    void encodeTextureDescriptor(uint32_t* dwords, const TextureDescriptor& t) noexcept;
    TextureDescriptor decodeTextureDescriptor(const uint32_t* dwords) noexcept;
    // Validates RDNA2 T# invariants (TYPE 8..15, valid format/swizzle/dimensions/mips/samples) to avoid type
    // confusion with floats, pointers, or V#s in mixed/sparse descriptor heaps.
    bool isPlausibleTextureDescriptor(const uint32_t* dwords, TextureDescriptor& out) noexcept;
    bool isValidSwizzleMode(uint32_t sw_mode) noexcept;
    uint32_t maxMipLevels(uint32_t width, uint32_t height, uint32_t depth = 1) noexcept;
    VkFormat textureViewFormat(const TextureDescriptor& t) noexcept;
    // The resource a T# describes for T#s over unregistered memory (GTA 6 builds its UI T#s this way).
    // DEPTH only counts for volumes and arrays; custom linear pitches on 1D/2D T#s are not supported.
    ResourceDesc tsharpResourceDesc(const TextureDescriptor& t) noexcept;
    VkComponentMapping textureViewComponents(const TextureDescriptor& t) noexcept;
    // A stencil SRV (X32_TYPELESS_G8X24_UINT, X24_TYPELESS_G8_UINT, X16_TYPELESS_G8_UINT): its T# carries the
    // depth resource's address with the stencil plane's format. Over a depth/stencil image it reads the stencil
    // aspect, which a Vulkan view returns in R, so the T#'s stencil channel selects R.
    bool isStencilTextureView(const TextureDescriptor& t) noexcept;
    VkComponentMapping stencilViewComponents(const TextureDescriptor& t) noexcept;

    // Texel size of the colour formats the view code produces (0 = unknown / block compressed).
    inline uint32_t vkFormatBytes(VkFormat f) noexcept
    {
        switch (f)
        {
        case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8_SRGB: return 1;
        case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8_SRGB: case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16_SINT: case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_R5G6B5_UNORM_PACK16:
        case VK_FORMAT_A1R5G5B5_UNORM_PACK16: case VK_FORMAT_A4R4G4B4_UNORM_PACK16: case VK_FORMAT_D16_UNORM: return 2;
        case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM: case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R16G16B16A16_SFLOAT: case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32_SFLOAT: case VK_FORMAT_R64_UINT: return 8;
        case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32_SINT: case VK_FORMAT_R32G32B32_SFLOAT: return 12;
        case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT: case VK_FORMAT_R32G32B32A32_SFLOAT: return 16;
        case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SNORM: case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SRGB: case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_SNORM:
        case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT: case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_A2B10G10R10_UINT_PACK32: case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_D24_UNORM_S8_UINT: return 4;
        default: return 0;
        }
    }

    void encodeSamplerDescriptor(uint32_t* dwords, const SamplerDesc& s) noexcept;
    void encodeXboxSamplerDescriptor(uint32_t* dwords, const XboxSamplerDesc& s) noexcept;
    bool isPlausibleSamplerDescriptor(const uint32_t* dwords) noexcept;
    VkSamplerCreateInfo samplerInfoFromDescriptor(const uint32_t* dwords,
                                                  VkSamplerReductionModeCreateInfo& reduction,
                                                  VkSamplerCustomBorderColorCreateInfoEXT* custom_border = nullptr,
                                                  const std::array<float, 4>* border_color = nullptr) noexcept;

    // RTV/DSV descriptors. The console layout (CB/DB registers) is private to d3d12_xs and the title never parses it
    // (it only keeps a free-list index in the first dword of unused slots), so they hold the view in this form.
    constexpr uint32_t kTargetViewMagic = 0x56544D41u; // "AMTV"
    struct TargetViewDescriptor
    {
        uint32_t magic;
        uint32_t format; // view DXGI format
        GpuVa va;
        ResourceDesc resource;
        uint32_t mip;
        uint32_t first_slice;
        uint32_t slices;
        uint32_t depth_stencil; // 1 for DSVs
    };
    static_assert(sizeof(TargetViewDescriptor) <= kRtvDescriptorBytes);
    static_assert(offsetof(TargetViewDescriptor, resource) == 16);

    // Exports (graphics_stubs.cpp registers them).
    Hresult AME_WINABI d3d12XboxCreateDevice(void* adapter, const XboxCreateDeviceParameters* params,
                                                const Guid* riid, void** out_device);
    Hresult AME_WINABI d3d12ConfigureVirtualMemoryX(XboxVirtualMemoryConfiguration* config);
    Hresult AME_WINABI d3d12SerializeVersionedRootSignature(const VersionedRootSignatureDesc* desc,
                                                                void** out_blob, void** out_error);
    Hresult AME_WINABI d3d12SerializeRootSignature(const RootSignatureDesc* desc, uint32_t version,
                                                      void** out_blob, void** out_error);
    Hresult AME_WINABI d3d12CreateRootSignatureDeserializer(const void* data, size_t size, const Guid* riid,
                                                                void** out);
    Hresult AME_WINABI d3d12CreateVersionedRootSignatureDeserializer(const void* data, size_t size,
                                                                          const Guid* riid, void** out);
    void d3d12Shutdown() noexcept;
} // namespace ame::xbox::d3d12
