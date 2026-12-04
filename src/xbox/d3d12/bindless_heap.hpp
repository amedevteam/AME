#pragma once

// Persistent whole-heap bindless descriptor pool and per-heap indirection tables.
//
// Console shader-visible CBV/SRV/UAV heaps can exceed 1M slots (exceeding discrete GPU per-set limits) while being
// largely sparse. Each shader-visible guest heap therefore owns a compact uint32 indirection SSBO (header + one pool
// index per guest slot), mapping live non-zero descriptors into a fixed-capacity interned Vulkan descriptor buffer
// pool where slot 0 is permanently null.

#include "platform/host_write_tracker.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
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
        // when `has_storage_writes` is true. Planes of `ds_written`, the depth/stencil target the work writes (which
        // no view may read or store to meanwhile), are neither filled nor marked stored: each of the work's depth
        // writes would empty them again. Planes are prepared for the work recorded at `at`
        // (VkImageCache::needsPrepare). Caller MUST hold `dev.images->mutex()`.
        SyncResult syncResourceHeap(uint64_t heap_base_va, uint64_t sync_token, bool has_storage_writes,
                                    std::vector<std::pair<VkGuestImage*, bool>>& pending_images,
                                    std::vector<VkGuestImage*>& uav_images,
                                    std::vector<std::function<void()>>& completions,
                                    const VkGuestImage* ds_written = nullptr, const QueuePoint& at = {});

        // Same for the bound shader-visible SAMPLER heap. Caller MUST hold `dev.images->mutex()`.
        SyncResult syncSamplerHeap(uint64_t heap_base_va, uint64_t sync_token,
                                   std::vector<std::function<void()>>& completions);

        // Inspection (tests): the pool slot entry `entry` of the resource heap at `heap_base_va` leads to, the
        // VkGuestImage::id its descriptors view (0: none), and the slot the heap's indirection leads to.
        struct EntrySlot
        {
            uint32_t pool_slot{0};
            uint64_t image_id{0};
            uint32_t indirection{0};
        };
        EntrySlot entrySlot(uint64_t heap_base_va, uint32_t entry);
        // The word for `entry` of the indirection at `indir_address` (SyncResult::indir_address), which may have been
        // frozen since (freezeIndirLocked); UINT32_MAX when no live indirection has that address.
        uint32_t indirectionWord(VkDeviceAddress indir_address, uint32_t entry);
        // Indirections frozen for work in flight since the device was made.
        uint64_t indirectionFreezes();
        // The sampled image descriptor of `pool_slot` as the GPU reads it in the resource pool.
        std::vector<uint8_t> sampledDescriptor(uint32_t pool_slot);
        enum class SlotState
        {
            live,     // heap entries may lead to it
            retiring, // none does any more; it waits for the work that may still read it
            free,
        };
        SlotState resourceSlotState(uint32_t pool_slot);
        struct ResourcePoolStats
        {
            size_t free{0};     // never used or reaped
            size_t retiring{0}; // waiting for the work that may read them
            uint64_t moved{0};  // since the pool was made
            uint64_t detached{0};
            uint32_t slots{0}; // the pool's capacity, null slot 0 included
        };
        ResourcePoolStats resourcePoolStats();
        // Whether a moved image slot is published only once the work submitted before its view was made is done
        // (publishResourceSlotsLocked): devices whose image descriptors index a driver table of texture headers.
        bool defersMovedImageSlots() const noexcept { return image_descriptors_indexed_; }
        // AME_DESCRIPTOR_AUDIT: the pool's descriptors, as the GPU reads them, that name destroyed views (logged).
        size_t auditResourcePool();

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

        static constexpr uint8_t kNoPlane = 0xFFu;
        struct HeapMirror;
        struct EntryRef
        {
            HeapMirror* heap{nullptr};
            uint32_t entry{0};
        };
        struct ResourcePoolSlot
        {
            uint32_t refcount{0};
            // The heap entries that lead here (HeapMirror::entry_pos holds each one's index).
            std::vector<EntryRef> entries{};
            ResourceKey key{};
            uint64_t resource_va{0};
            uint64_t resource_end{0};
            VkDeviceAddress buffer_address{0};
            // Bytes of a buffer slot's descriptor from resource_va: its mapped prefix. [resource_va, resource_end)
            // also takes in the first page past that prefix, so mapping it marks the slot stale.
            uint64_t buffer_bytes{0};
            // Image identity (never caches a raw VkGuestImage* across image-cache mutex unlocks).
            uint64_t image_va{0};
            uint32_t image_width{0};
            uint32_t image_height{0};
            uint64_t image_id{0}; // VkGuestImage::id; 0 when the slot holds no image
            bool allow_uav{false};
            // The slot's descriptors view this plane (kPlaneDepth, kPlaneStencil) of the depth/stencil image
            // (VkImageCache::planeFor); kNoPlane when they view the image itself.
            uint8_t plane{kNoPlane};
            bool stale{false};
            bool destroyed{false};
            uint64_t populate_seq{0}; // populateResourceSlotLocked() calls
            // A sync returned since its descriptors were written: work may read them through the heaps' indirection
            // (it reads the indirection when it runs), so they are not written again (moveResourceSlotLocked).
            bool published{false};
            bool publish_queued{false}; // in unpublished_res_slots_
            // The published slot this one took over: the indirection still leads there until this one is published
            // (its entries' indirection points here). A slot retired before that retires the one it replaces too.
            uint32_t replaces{0};
            // The image its descriptors still view after onMappingChanged() let go of it, held (held_image_refs_)
            // until they are written again.
            uint64_t stale_image_id{0};
            // The image its descriptors view while it retires, held until the work that may read them is done.
            uint64_t retire_hold{0};
            // For the device fault report: the last image the slot's descriptors viewed (kept after the slot lets
            // go of it) and a hash of the sampled image descriptor written for it.
            uint64_t last_image_id{0};
            uint64_t last_sampled_hash{0};
            // view_serial_ when its image descriptors were last written (0: never); see ViewsMade.
            uint64_t views_made{0};
        };

        // An image or views populateResourceSlotLocked() left for syncResourceHeap() to make with neither lock
        // held; the slot keeps null descriptors until it is populated again once they exist.
        struct DeferredSlot
        {
            uint32_t pool_slot{0};
            uint64_t seq{0}; // the slot's populate_seq then
            VkGuestImage* existing{nullptr};
            VkImage image{VK_NULL_HANDLE};
            std::optional<VkImageCache::ImageBuild> build{};
            std::vector<VkImageCache::ViewRequest> views{}; // the missing ones
            std::vector<VkImageView> made{};
        };

        // Moved image slots whose entries' indirection still leads to the slots they replace, until the queues pass
        // these marks (taken once their views existed).
        struct DeferredPublish
        {
            std::vector<uint64_t> marks{};
            struct Slot
            {
                uint32_t pool_slot{0};
                uint32_t replaces{0};
                uint64_t populate_seq{0};
            };
            std::vector<Slot> slots{};
        };

        // Slots no heap entry leads to any more, kept as they are (and their images held) until the queues pass
        // these marks; then nulled and free.
        struct RetiredSlots
        {
            std::vector<uint64_t> marks{}; // VkBackend::submittedMarks() once the indirection no longer led to them
            std::vector<uint32_t> slots{};
        };

        // Image slots written up to view serial `serial` while the queues had submitted work up to `marks`: work
        // submitted before an NVIDIA view was made keeps the texture header its index named before (the view of an
        // image destroyed long ago), so it must not be led to such a slot until these marks pass.
        struct ViewsMade
        {
            uint64_t serial{0};
            std::vector<uint64_t> marks{};
        };

        // A resource heap's indirection frozen for the work that may read it (freezeIndirLocked), freed once the
        // queues pass `marks`.
        struct FrozenIndir
        {
            std::vector<uint64_t> marks{};
            BindlessHostBuffer buf{};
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
            // Per entry: its index in the entries of the slot it leads to (ResourcePoolSlot::entries).
            std::vector<uint32_t> entry_pos{};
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
            uint32_t live_entries{0}; // entries leading to a pool slot (resource heaps)
            // Entries left null for want of a free pool slot: dirty again once the pool has one.
            std::unordered_set<uint32_t> starved_entries{};
            std::chrono::steady_clock::time_point last_synced{};
            // indir_buf's address has been handed to work (SyncResult) since it was made; view_serial_ and the
            // submitted marks then (that work is submitted after them).
            bool indir_handed{false};
            uint64_t indir_handed_serial{0};
            std::vector<uint64_t> indir_handed_marks{};
        };

        bool allocHostBuffer(VkDeviceSize bytes, VkBufferUsageFlags usage, BindlessHostBuffer& out);
        void freeHostBuffer(BindlessHostBuffer& buf) noexcept;
        void ensureLayoutsLocked();
        bool ensureNullIndirLocked();
        bool ensureResourcePoolLocked();
        bool ensureSamplerPoolLocked();
        // Resource slot descriptors are written to the shadow (res_desc_shadow_, res_typed_shadow_), then committed
        // to the pool.
        void writeNullResourceSlotLocked(uint32_t pool_slot);
        void commitResourceSlotLocked(uint32_t pool_slot);
        void releaseHeldImageLocked(uint64_t image_id);
        void releaseStaleImageLocked(ResourcePoolSlot& slot);
        void writeNullSamplerSlotLocked(uint32_t pool_slot);
        // Writes the slot's descriptors for `key`. Descriptor buffers may not change while a submission reads them
        // (VK_EXT_descriptor_buffer; on NVIDIA a sampled image descriptor is a texture header index the driver gives
        // to the next view it creates, so pending work read the header of an image destroyed long before): a
        // published slot is moved first (moveResourceSlotLocked), and `pool_slot` becomes the new one (0 when the
        // pool had none: the slot was detached).
        bool populateResourceSlotLocked(uint32_t& pool_slot, const ResourceKey& key);
        bool populateResourceSlotBytesLocked(uint32_t pool_slot, const ResourceKey& key);
        bool populateSamplerSlotLocked(uint32_t pool_slot, const SamplerKey& key);
        uint32_t acquireResourceSlotLocked(const uint32_t* hw);
        void releaseResourceSlotLocked(uint32_t pool_slot);
        // A free slot (reaping retired ones when there is none); 0 when the pool is full.
        uint32_t takeFreeResourceSlotLocked();
        // Gives a published slot's key, references and heap entries to a free slot, to be written there; the
        // indirection leads there once it is published, and the old slot retires then. 0 when the pool is full.
        uint32_t moveResourceSlotLocked(uint32_t pool_slot);
        // For want of a free slot to move it to: its heap entries lead to null and are synced again; it retires.
        void detachResourceSlotLocked(uint32_t pool_slot);
        // No heap entry leads to the slot any more: it keeps its descriptors (and holds the image they view) until
        // the queues pass the work that may read them.
        void retireResourceSlotLocked(uint32_t pool_slot);
        // Neither the indirection nor the mirror leads to the slot any more: it waits for the work submitted so far.
        void queueRetiredResourceSlotLocked(uint32_t pool_slot);
        // Points the indirection of moved slots' entries at them (the slots they replace retire), and publishes the
        // slots written since. Moved image slots wait for the work submitted so far where defersMovedImageSlots().
        void publishResourceSlotsLocked();
        // Points the indirection at the deferred moved slots whose marks passed.
        void publishDeferredResourceSlotsLocked();
        // Whether `pool_slot` took over `old` (directly or through slots it replaced in turn) and is not published
        // yet: the indirection may still lead to `old`.
        bool replacesLocked(uint32_t pool_slot, uint32_t old) const noexcept;
        void reapRetiredResourceSlotsLocked();
        // The periodic pool line: live slots by kind, retiring, free, the heap entries that hold them.
        std::string resourcePoolLineLocked(std::chrono::steady_clock::time_point now);
        // With the pool nearly full and slots retiring: waits (neither lock held) for enough of them. True when it
        // let go of the locks.
        bool waitRetiredResourceSlotsLocked(std::unique_lock<std::mutex>& lock);
        // Points heap entry `entry` at `pool_slot` (its indirection word too), after the slot it led to.
        void setEntrySlotLocked(HeapMirror& m, uint32_t entry, uint32_t pool_slot);
        // Indexed image descriptors (NVIDIA): image slot `pool_slot` was written now (ViewsMade).
        void noteViewsMadeLocked(uint32_t pool_slot);
        // Whether work submitted and not done may read `m`'s indirection as it is (handed out) and so be led to
        // `pool_slot` before it can see its views' texture headers: views made after the handout, or not made yet.
        bool viewsNewerThanReadersLocked(const HeapMirror& m, uint32_t pool_slot);
        // `m`'s indirection, as the work handed it may read it, stays as it is until that work is done; the heap
        // goes on with a copy (made at most once between handouts).
        void freezeIndirLocked(HeapMirror& m);
        void reapFrozenIndirLocked();
        void noteFrozenMarksLocked(const std::vector<uint64_t>& marks);
        // The indirection address the work of this sync reads.
        void handOutIndirLocked(HeapMirror& m, SyncResult& res);
        // The one write of indirection words: a slot past the pool leads to null (and is logged once).
        void storeIndirLocked(HeapMirror& m, uint32_t entry, uint32_t pool_slot);
        uint32_t acquireSamplerSlotLocked(const uint32_t* hw, uint64_t slot_va);
        void releaseSamplerSlotLocked(uint32_t pool_slot, std::vector<uint32_t>& retired);
        void setDirtyBitLocked(HeapMirror& m, uint32_t slot) noexcept;
        void markDirtyLocked(uint64_t cpu_va, uint32_t count, bool is_uav);
        void addActiveImageSlotLocked(uint32_t pool_slot, uint64_t image_id, bool allow_uav);
        void removeActiveImageSlotLocked(uint32_t pool_slot);
        void indexResourceSlotVaLocked(uint32_t pool_slot, uint64_t va, uint64_t end);
        void unindexResourceSlotVaLocked(uint32_t pool_slot);
        void refreshExcludedRangesLocked(HeapMirror& m);
        void applyHostPointerImportsLocked();
        void scanHeapWritesLocked(HeapMirror& m, bool use_harvested);
        void refreshStaleResourceSlotsLocked(std::vector<uint32_t>& touched_image_slots,
                                             uint32_t* refreshed_buffers_out = nullptr);
        void destroyHeapMirrorLocked(HeapMirror& m);
        // Whether a resource heap sync for the work at `at` would change nothing and find no image to prepare: every
        // input it reads is where the last sync left it. Most syncs are these (one per draw or dispatch that reads
        // the heap, a translation's first one syncs what changed).
        // Why syncResourceHeap() has work for heap `m` (the first reason found); GpuProfileCount::count when it
        // has none.
        GpuProfileCount resourceSyncBusyLocked(const HeapMirror& m, uint64_t sync_token, const QueuePoint& at);
        // The images the UAV slots of the pool and of `m` store to, for work with storage writes.
        void storedImagesLocked(const HeapMirror& m, const VkGuestImage* ds_written,
                                std::vector<VkGuestImage*>& uav_images);
        uint64_t sampledDescriptorHash(uint32_t pool_slot) const noexcept;
        // Device fault report: the pool slots that viewed image `image_id` (guest `guest_va`), whether their
        // descriptors still do, and the heap entries that lead to them.
        void reportFaultImage(uint64_t image_id, uint64_t guest_va);
        // AME_DESCRIPTOR_AUDIT, at most once per `min_interval`: the pool slots whose descriptors (as the GPU reads
        // them) are a destroyed view's, with the slot's state, and slots whose pool bytes differ from the shadow.
        // Returns the stale descriptors found.
        size_t auditResourcePoolLocked();
        // Makes `work` with neither this lock nor the image cache's held (the caller holds both), then populates
        // the slots again, appending those that hold an image now to `populated`.
        void makeDeferredLocked(std::unique_lock<std::mutex>& lock, std::vector<DeferredSlot>& work,
                                std::vector<uint32_t>& populated);
        // While another sync makes deferred work, its slots are null: waits for the syncs making it when called
        // (not those that start meanwhile, which would keep it waiting for good), with neither lock held. True when
        // it waited.
        bool waitForDeferredLocked(std::unique_lock<std::mutex>& lock);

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
        // The pool's contents in cached memory (the pool is write-combined, so reads of it are slow).
        std::vector<uint8_t> res_desc_shadow_{};
        std::vector<uint8_t> res_typed_shadow_{};
        std::vector<uint32_t> unpublished_res_slots_{}; // ResourcePoolSlot::publish_queued
        std::deque<DeferredPublish> deferred_publish_{}; // by marks, oldest first
        uint64_t view_serial_{0};
        std::deque<ViewsMade> views_made_{}; // oldest first; dropped once their marks passed
        uint64_t views_settled_{0};          // serials up to this are older than every submission not done
        std::deque<FrozenIndir> frozen_indir_{}; // oldest first
        // Elementwise maximum of frozen_indir_'s marks: slots a frozen indirection may lead to retire behind them.
        std::vector<uint64_t> frozen_marks_{};
        std::vector<BindlessHostBuffer> spare_indir_{};
        uint64_t indir_freezes_{0};
        std::vector<uint64_t> marks_scratch_{};
        bool image_descriptors_indexed_{false};
        // By marks, oldest first: one batch per submission the slots retired after.
        std::deque<RetiredSlots> retired_res_slots_{};
        std::vector<uint64_t> retire_marks_{}; // scratch for queueRetiredResourceSlotLocked
        size_t retired_res_slot_count_{0};
        // Since the last detailed sync log line: slots moved, and detached for want of a free slot.
        uint32_t res_slot_moves_{0};
        uint32_t res_slots_detached_{0};
        uint64_t res_slot_moves_total_{0};
        uint64_t res_slots_detached_total_{0};
        uint64_t res_pool_waits_{0};
        std::chrono::steady_clock::time_point res_pool_wait_logged_{};
        std::chrono::steady_clock::time_point res_pool_logged_{};
        bool res_pool_short_{false}; // the last acquireResourceSlotLocked() found no free slot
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
        // By VkGuestImage::id. Written under both locks; the image cache's referenced query reads it under
        // image_refs_mutex_ alone (a leaf lock), since it can run while a sync holds mutex_.
        std::unordered_map<uint64_t, uint32_t> active_image_refs_{};
        // By VkGuestImage::id, under the same locks: images that retiring slots (ResourcePoolSlot::retire_hold) or
        // stale slots (ResourcePoolSlot::stale_image_id) still view. The referenced query counts them too.
        std::unordered_map<uint64_t, uint32_t> held_image_refs_{};
        std::mutex image_refs_mutex_{};
        std::unordered_set<uint32_t> active_uav_image_slots_{};
        // Slots viewing a plane: a depth/stencil write leaves a filled plane to be filled again on each queue that
        // reads it, and a fill may hold only within one QueuePoint::interval, so they are checked on a virtual
        // queue whenever VkImageCache::planesEpoch() or its interval moved since that queue's last check (by vq_id,
        // the epoch and the interval checked; a queue not seen yet checks them all).
        std::unordered_set<uint32_t> plane_image_slots_{};
        std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> plane_checks_{};
        uint64_t last_pool_import_gen_{0};
        uint64_t last_prepared_token_{0};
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

        std::vector<DeferredSlot>* deferred_{nullptr}; // where populateResourceSlotLocked() defers to, when set
        std::mutex deferred_mutex_{};
        std::condition_variable deferred_cv_{};
        // Syncs making deferred work, by the number of the window they opened (deferred_mutex_).
        uint64_t deferred_opened_{0};
        std::vector<uint64_t> deferred_open_{};
    };
} // namespace ame::xbox::d3d12
