#pragma once

// Persistent whole-heap bindless descriptor pool and per-heap indirection tables.
//
// Console shader-visible CBV/SRV/UAV heaps can exceed 1M slots (exceeding discrete GPU per-set limits) while being
// largely sparse. Each shader-visible guest heap therefore owns a compact uint32 indirection SSBO (header + one pool
// index per guest slot), mapping live non-zero descriptors into a fixed-capacity interned Vulkan descriptor buffer
// pool where slot 0 is permanently null.

#include "platform/host_write_tracker.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ame::xbox::d3d12
{
    struct Device;
    struct DescriptorHeapObj;
    struct VkGuestImage;

    struct BindlessHostBuffer
    {
        VkBuffer buffer{VK_NULL_HANDLE};
        VkDeviceMemory memory{VK_NULL_HANDLE};
        VkDeviceAddress address{0};
        uint8_t* mapped{nullptr};
        VkDeviceSize size{0};
    };

    class BindlessHeapSystem
    {
      public:
        explicit BindlessHeapSystem(Device& dev);
        ~BindlessHeapSystem();

        BindlessHeapSystem(const BindlessHeapSystem&) = delete;
        BindlessHeapSystem& operator=(const BindlessHeapSystem&) = delete;

        // Shared descriptor set layouts for bindless sets (kResourceSet / kSamplerSet in shader::bindless_layout).
        VkDescriptorSetLayout resourceSetLayout();
        VkDescriptorSetLayout samplerSetLayout();

        // Descriptor buffer device addresses (valid once ensureResourcePool / ensureSamplerPool has run).
        VkDeviceAddress resourceBufferAddress() const noexcept { return res_desc_buf_.address; }
        VkDeviceAddress samplerBufferAddress() const noexcept { return smp_desc_buf_.address; }

        // Registers / unregisters a shader-visible CBV_SRV_UAV or SAMPLER guest descriptor heap.
        void registerHeap(DescriptorHeapObj& heap);
        void unregisterHeap(DescriptorHeapObj& heap);

        // Marks slots written through D3D12 API calls (Create*View, CreateSampler) dirty and tracks UAV handles.
        void markDirty(uint64_t cpu_va, uint32_t count, bool is_uav = false);

        // Propagates dirty state and UAV handle metadata across CopyDescriptors / CopyDescriptorsSimple.
        void noteCopy(uint64_t dst_va, uint64_t src_va, uint32_t count, uint32_t increment);

        // Nulls any pool slot referencing a destroyed resource overlapping [va, va + size) without resurrecting it.
        void onResourceDestroyed(uint64_t va, uint64_t size);
        // Marks pool slots overlapping [va, va + size) stale after physical-page remapping (CopyPageMappingsX /
        // XMemMapPhysicalPages) so live virtual textures refresh on the next sync.
        void onMappingChanged(uint64_t va, uint64_t size);
        // Detaches uffd_wp heap-chunk watches overlapping a newly created RADV host-pointer (userptr) BO so
        // PAGEMAP_SCAN never trips amdgpu_mn_invalidate_node() on shader-visible descriptor heaps.
        void onHostPointerImported(uint64_t va, uint64_t size);

        // Allocates a unique per-submission token so each heap scans page write-tracking at most once per submission.
        uint64_t nextSyncToken() noexcept;

        struct SyncResult
        {
            VkDeviceAddress indir_address{0};
            VkDeviceSize indir_size{0};
            VkDeviceAddress pool_address{0};
        };

        // Syncs dirty slots of the shader-visible heap at `heap_base_va` (0 = unbound -> returns null indirection),
        // appends any live images needing prepare() to `pending_images`, and marks UAV-flagged images in `uav_images`
        // when `has_storage_writes` is true. Caller MUST hold `dev.images->mutex()`.
        SyncResult syncResourceHeap(uint64_t heap_base_va, uint64_t sync_token, bool has_storage_writes,
                                    std::vector<std::pair<VkGuestImage*, bool>>& pending_images,
                                    std::vector<VkGuestImage*>& uav_images,
                                    std::vector<std::function<void()>>& completions);

        // Same for the bound shader-visible SAMPLER heap. Caller MUST hold `dev.images->mutex()`.
        SyncResult syncSamplerHeap(uint64_t heap_base_va, uint64_t sync_token,
                                   std::vector<std::function<void()>>& completions);

      private:
        struct ResourceKey
        {
            std::array<uint32_t, 8> words{};
            uint8_t kind{0}; // 1 = buffer (V#), 2 = image (T#)
            bool operator==(const ResourceKey&) const noexcept = default;
        };

        struct ResourceKeyHash
        {
            size_t operator()(const ResourceKey& k) const noexcept;
        };

        struct SamplerKey
        {
            std::array<uint32_t, 8> words{}; // 4 S# words + 4 custom border color words (N3)
            bool operator==(const SamplerKey&) const noexcept = default;
        };

        struct SamplerKeyHash
        {
            size_t operator()(const SamplerKey& k) const noexcept;
        };

        struct ResourcePoolSlot
        {
            uint32_t refcount{0};
            ResourceKey key{};
            uint64_t resource_va{0};
            uint64_t resource_end{0};
            VkDeviceAddress buffer_address{0};
            // Image identity (never caches a raw VkGuestImage* across image-cache mutex unlocks).
            uint64_t image_va{0};
            uint32_t image_width{0};
            uint32_t image_height{0};
            VkImage image_handle{VK_NULL_HANDLE};
            bool allow_uav{false};
            bool stale{false};
            bool destroyed{false};
        };

        struct SamplerPoolSlot
        {
            uint32_t refcount{0};
            SamplerKey key{};
        };

        struct HeapChunk
        {
            uint32_t first_slot{0};
            uint32_t slot_count{0};
            platform::WriteTracker::WatchId watch{0};
            bool initialized{false};
        };

        struct HeapMirror
        {
            DescriptorHeapObj* heap{nullptr};
            uint64_t base_va{0};
            uint64_t bytes{0};
            uint32_t count{0};
            uint32_t increment{0};
            bool is_sampler{false};
            BindlessHostBuffer indir_buf{};
            std::vector<uint32_t> slot_pool{};
            std::vector<uint32_t> shadow{};
            std::unordered_set<uint32_t> uav_slots{};
            std::vector<uint64_t> dirty_bits{};
            uint32_t dirty_word_lo{UINT32_MAX};
            uint32_t dirty_word_hi{0};
            std::vector<HeapChunk> chunks{};
            uint64_t last_scanned_token{0};
            uint64_t excluded_mem_gen{~uint64_t{0}};
            // Sorted half-open [first_slot, end_slot) ranges covered by live BUFFER resources (e.g. title scratch
            // tails sharing a shader-visible heap), excluded from write-tracking and descriptor scanning (D1).
            std::vector<std::pair<uint32_t, uint32_t>> excluded_slot_ranges{};
        };

        bool allocHostBuffer(VkDeviceSize bytes, VkBufferUsageFlags usage, BindlessHostBuffer& out);
        void freeHostBuffer(BindlessHostBuffer& buf) noexcept;
        void ensureLayoutsLocked();
        bool ensureNullIndirLocked();
        bool ensureResourcePoolLocked();
        bool ensureSamplerPoolLocked();
        void writeNullResourceSlotLocked(uint32_t pool_slot);
        void writeNullSamplerSlotLocked(uint32_t pool_slot);
        bool populateResourceSlotLocked(uint32_t pool_slot, const ResourceKey& key);
        bool populateSamplerSlotLocked(uint32_t pool_slot, const SamplerKey& key);
        uint32_t acquireResourceSlotLocked(const uint32_t* hw);
        void releaseResourceSlotLocked(uint32_t pool_slot, std::vector<uint32_t>& retired);
        uint32_t acquireSamplerSlotLocked(const uint32_t* hw, uint64_t slot_va);
        void releaseSamplerSlotLocked(uint32_t pool_slot, std::vector<uint32_t>& retired);
        void setDirtyBitLocked(HeapMirror& m, uint32_t slot) noexcept;
        void markDirtyLocked(uint64_t cpu_va, uint32_t count, bool is_uav);
        void addActiveImageSlotLocked(uint32_t pool_slot, VkImage handle, bool allow_uav);
        void removeActiveImageSlotLocked(uint32_t pool_slot);
        void indexResourceSlotVaLocked(uint32_t pool_slot, uint64_t va, uint64_t end);
        void unindexResourceSlotVaLocked(uint32_t pool_slot);
        void refreshExcludedRangesLocked(HeapMirror& m, std::vector<uint32_t>& retired);
        void applyHostPointerImportsLocked();
        void scanHeapWritesLocked(HeapMirror& m, bool use_harvested);
        void refreshStaleResourceSlotsLocked(std::vector<uint32_t>& touched_image_slots,
                                             uint32_t* refreshed_buffers_out = nullptr);
        void destroyHeapMirrorLocked(HeapMirror& m);

        Device& dev_;
        std::mutex mutex_{};
        uint32_t res_pool_slots_{0};
        uint32_t smp_pool_slots_{0};
        VkDeviceSize max_storage_buffer_range_{0xFFFFFFFFu};
        bool texel_buffers_{false};
        std::array<uint8_t, 256> storage_image_formats_{};
        std::atomic<uint64_t> next_sync_token_{1};

        VkDescriptorSetLayout res_set_layout_{VK_NULL_HANDLE};
        VkDescriptorSetLayout smp_set_layout_{VK_NULL_HANDLE};
        VkDeviceSize res_layout_size_{0};
        VkDeviceSize smp_layout_size_{0};
        std::array<VkDeviceSize, 6> res_binding_offsets_{};
        VkDeviceSize smp_binding_offset_{0};

        BindlessHostBuffer null_indir_buf_{};
        BindlessHostBuffer res_desc_buf_{};
        BindlessHostBuffer res_typed_table_buf_{};
        BindlessHostBuffer smp_desc_buf_{};
        VkSampler default_sampler_{VK_NULL_HANDLE};

        std::vector<uint8_t> null_sampled_image_{};
        std::vector<uint8_t> null_storage_image_{};
        std::vector<uint8_t> null_storage_buffer_{};
        std::vector<uint8_t> null_uniform_texel_{};
        std::vector<uint8_t> null_storage_texel_{};
        std::vector<uint8_t> default_sampler_desc_{};

        std::vector<ResourcePoolSlot> res_slots_{};
        std::unordered_map<ResourceKey, uint32_t, ResourceKeyHash> res_by_key_{};
        std::vector<uint32_t> res_free_{};
        uint32_t next_res_slot_{1};
        std::unordered_set<uint32_t> active_image_slots_{};
        std::unordered_set<uint32_t> active_buffer_slots_{};
        std::unordered_set<uint32_t> stale_res_slots_{};
        // VA interval index for O(log N + hits) invalidation in onResourceDestroyed/onMappingChanged.
        // Slots spanning > kLargeSlotSpan go into large_res_slots_ so one multi-GiB buffer cannot widen
        // max_res_slot_span_ and degrade lower_bound queries across the whole VA space.
        static constexpr uint64_t kLargeSlotSpan = 16ull << 20;
        std::multimap<uint64_t, uint32_t> res_slots_by_va_{};
        std::unordered_set<uint32_t> large_res_slots_{};
        uint64_t max_res_slot_span_{0};
        std::unordered_set<uint32_t> unready_image_slots_{};
        std::unordered_set<uint32_t> unwatched_image_slots_{};
        std::unordered_map<VkImage, uint32_t> active_image_handle_refs_{};
        std::unordered_set<uint32_t> active_uav_image_slots_{};
        uint64_t last_pool_import_gen_{0};
        uint64_t last_prepared_token_{0};
        uint64_t last_harvest_token_{0};
        bool last_harvest_ok_{false};
        uint64_t last_unwatched_frame_{0};
        uint64_t last_image_cache_gen_{0};

        std::vector<SamplerPoolSlot> smp_slots_{};
        std::unordered_map<SamplerKey, uint32_t, SamplerKeyHash> smp_by_key_{};
        std::vector<uint32_t> smp_free_{};
        uint32_t next_smp_slot_{1};

        // CPU descriptor addresses known to hold UAVs (including staging heaps, so CopyDescriptors propagates UAV-ness).
        std::unordered_set<uint64_t> uav_cpu_handles_{};

        // Registered shader-visible heaps keyed by guest base VA.
        std::map<uint64_t, std::unique_ptr<HeapMirror>> heaps_{};

        // Pending host-pointer (userptr) import notifications queued outside mutex_ from VkBackend::resolve().
        std::mutex host_imports_mutex_{};
        std::vector<platform::WriteRange> pending_host_imports_{};
        std::atomic<bool> host_imports_pending_{false};
    };
} // namespace ame::xbox::d3d12
