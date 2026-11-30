#pragma once

// Shadow images for textures and render targets in guest memory.

#include "platform/host_write_tracker.hpp"
#include "xbox/d3d12/cpu_detile.hpp"
#include "xbox/d3d12/texture_layout.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ame::xbox::d3d12
{
    struct VkImageDesc
    {
        uint64_t va{0};
        VkImageType type{VK_IMAGE_TYPE_2D};
        VkFormat format{VK_FORMAT_UNDEFINED};
        uint32_t width{1};
        uint32_t height{1};
        uint32_t depth{1};
        uint32_t layers{1};
        uint32_t mips{1};
        VkSampleCountFlagBits samples{VK_SAMPLE_COUNT_1_BIT};
        uint32_t texel_bytes{4}; // per texel or per block, for the guest-memory upload
        bool block_compressed{false};
        const TextureLayout* layout{nullptr}; // console layout of the guest memory (xg_xs), when known
        uint32_t tsharp_sw_mode{0};            // SW_MODE of the T# the image was first viewed through
        uint32_t resource_format{0};           // DXGI format and layout of the resource desc (logs)
        uint32_t resource_layout{0};
    };

    // Residency role for shadow images: targets stay at top VRAM priority; sampled textures start medium and are
    // demoted when cold (or overflowed to host memory when VRAM budget is tight).
    enum class ImageRole : uint8_t
    {
        sampled = 0,
        storage = 1,
        target = 2,
    };

    struct VkImageSlab;

    struct VkGuestImage
    {
        VkImageDesc desc{};
        VkImage image{VK_NULL_HANDLE};
        VkDeviceMemory memory{VK_NULL_HANDLE};
        VkDeviceSize memory_offset{0};
        VkDeviceSize memory_bytes{0};
        VkImageSlab* slab{nullptr}; // non-null when suballocated from a VkImageCache slab
        uint64_t memory_address{0}; // device address of `memory` (VkBackend::recordsImageAddresses only)
        VkImageAspectFlags aspects{VK_IMAGE_ASPECT_COLOR_BIT};
        VkImageUsageFlags usage{0};
        bool cube_compatible{false};
        bool mutable_format{false};
        ImageRole role{ImageRole::sampled};
        float memory_priority{memory_priority::kSampled};
        bool device_local{false};
        uint64_t last_used_frame{0};
        bool layout_ready{false}; // in VK_IMAGE_LAYOUT_GENERAL, where every image stays
        bool loaded{false};       // guest memory copied in, or the GPU produced the contents
        bool gpu_written{false};  // rendered or stored to: the shadow is newer than guest memory
        bool zero_copy{false};    // directly bound to guest pages via VK_EXT_image_drm_format_modifier (UMA)
        uint64_t zero_copy_mod{0};
        std::vector<VkFormat> zero_copy_view_formats{};
        // CPU-written contents, so that textures the title rewrites (video frames, streamed mips, UI atlases) are
        // uploaded again: the bytes uploaded and either a page write watch over them and their aliases, checked on
        // the first use in each ExecuteCommandLists, or where that is unavailable a fingerprint, checked on the first
        // use in each frame.
        uint64_t upload_bytes{0};
        uint64_t guest_span{0};   // full guest byte footprint (tracks unmapped/partial virtual textures for remaps)
        bool partial_upload{false};
        bool mapping_dirty{false}; // xmem remapped pages in [desc.va, desc.va + guest_span): reload even if unwatched
        platform::WriteTracker::WatchId watch{0};
        bool watch_stale{false}; // the pages behind the range were remapped: upload and watch the new ones
        std::vector<platform::WriteRange> partial_watch_ranges{}; // sorted/merged guest ranges for partial_upload watches
        uint64_t fingerprint{0};
        uint64_t checked_frame{0};
        uint64_t checked_submission{0};

        struct ViewKey
        {
            VkImageViewType type;
            VkFormat format;
            VkImageAspectFlags aspects;
            VkComponentMapping components;
            uint32_t mip, mips, layer, layers;
            bool operator<(const ViewKey& o) const noexcept;
        };
        std::map<ViewKey, VkImageView> views{};
    };

    class VkImageCache
    {
      public:
        explicit VkImageCache(VkBackend& vk);
        ~VkImageCache();

        VkImageCache(const VkImageCache&) = delete;
        VkImageCache& operator=(const VkImageCache&) = delete;

        // The image at desc.va with the same extent and texel size, created when there is none (an existing image
        // that is too small or of another size class is replaced). Null when Vulkan cannot create it.
        VkGuestImage* acquire(const VkImageDesc& desc, ImageRole role = ImageRole::sampled);
        // An existing image at `va` (any format) whose level-0 extent is width x height; null when none.
        VkGuestImage* find(uint64_t va, uint32_t width, uint32_t height);

        VkImageView view(VkGuestImage& img, VkImageViewType type, VkFormat format, VkImageAspectFlags aspects,
                         VkComponentMapping components, uint32_t mip, uint32_t mips, uint32_t layer, uint32_t layers,
                         VkImageUsageFlags required_usage = 0);

        // Records what `img` needs before use in `cb`: the one-time transition to GENERAL and, when `load` is set
        // and the GPU has not produced the contents, the upload of its guest memory. LINEAR levels are copied as
        // rows; tiled levels are detiled by detile.comp into a staging buffer. Must be outside a render pass; binds
        // a compute shader and push constants, so callers rebind theirs afterwards.
        void prepare(VkCommandBuffer cb, VkGuestImage& img, bool load,
                     std::vector<std::function<void()>>* after_submission = nullptr);
        // Optional submission splitter for prepareBatch(): submits the current command buffer and returns a fresh one
        // on the same queue (with an ALL_COMMANDS barrier) so huge texture upload waves stay well below kernel/driver
        // GPU job timeouts without multiplying staging buffers.
        struct PrepareSplit
        {
            std::function<VkCommandBuffer()> split_cb{};
            uint32_t max_tasks_per_chunk{0};
            VkDeviceSize max_bytes_per_chunk{0};
            bool allow_cpu_detile{false};
        };

        // Batched form of prepare(): batches layout transitions into one barrier and reuses a single bounded detile
        // scratch buffer across waves so preparing thousands of textures does not multiply staging allocations.
        void prepareBatch(VkCommandBuffer cb, std::span<const std::pair<VkGuestImage*, bool>> items,
                          std::vector<std::function<void()>>* after_submission = nullptr,
                          const PrepareSplit* split = nullptr);
        bool needsPrepare(VkGuestImage& img, bool load) noexcept;
        // PresentX: fingerprinted images are compared with guest memory again on their next use, and cold shadow
        // images / idle device-local staging buffers are demoted or trimmed under VRAM pressure.
        void nextFrame();
        uint64_t currentFrame() const noexcept { return frame_.load(std::memory_order_relaxed); }
        // ExecuteCommandLists: watched images are checked again on their next use.
        void nextSubmission() noexcept { submission_.fetch_add(1, std::memory_order_relaxed); }
        // Coalesced guest-write harvest (caller holds mutex()): sweeps all uffd_wp ranges in contiguous spans,
        // marks affected images needing re-upload, and appends them to `dirty_out`. Returns false when the active
        // write tracker does not support coalesced harvesting.
        bool harvestGuestWrites(std::vector<VkGuestImage*>& dirty_out,
                                platform::WriteTracker::HarvestStats* stats = nullptr);
        // Monotonic counter bumped whenever the image map inserts, replaces, or forgets entries.
        uint64_t generation() const noexcept { return generation_.load(std::memory_order_relaxed); }
        // Monotonic counter bumped only when an existing image is replaced or forgotten (never on brand-new inserts).
        uint64_t replaceGeneration() const noexcept { return replace_generation_.load(std::memory_order_acquire); }
        // Appends guest VA ranges [va, span) of images replaced or forgotten since `last_gen` (caller holds mutex())
        // and writes the current replace generation to `cur_gen`. Returns false if the ring overflowed.
        bool retiredImageRangesSince(uint64_t last_gen, uint64_t& cur_gen,
                                     std::vector<std::pair<uint64_t, uint64_t>>& out) const;
        // Mapping coverage of a guest range (unmapped / partial / full). When installed, prepare() skips unmapped
        // virtual textures and uploads only resident mip levels of partially-mapped (streamed) textures.
        enum class RangeMapping : uint8_t
        {
            unmapped = 0,
            partial = 1,
            full = 2,
        };
        using MappingQuery = std::function<RangeMapping(uint64_t va, uint64_t size)>;
        void setMappingQuery(MappingQuery query) { mapping_query_ = std::move(query); }
        // The other host addresses that show a guest range (xmem's physical page views), watched along with it.
        using AliasSource = std::function<void(uint64_t va, uint64_t size, std::vector<platform::WriteRange>& out)>;
        void setAliasSource(AliasSource source) { alias_source_ = std::move(source); }
        // xmem remapped [va, va + size): images there watch pages that no longer back them. Any thread, no lock.
        void mappingChanged(uint64_t va, uint64_t size);
        // RADV imported [va, va + size) via amdgpu userptr: detach any uffd_wp watches overlapping that range so
        // hmm_range_fault does not ping-pong with write-protection. Any thread, no lock.
        void onHostPointerImported(uint64_t va, uint64_t size);
        // Since the last call: uploads after CPU writes, guest bytes hashed for fingerprints, write watch checks.
        struct WriteStats
        {
            uint64_t reuploads{0};
            uint64_t hashed_bytes{0};
            uint64_t watch_checks{0};
        };
        WriteStats takeWriteStats() noexcept;
        // Uploads done by the detile pass since startup (levels) and levels left as rows because their swizzle
        // pattern is unknown.
        uint64_t detiledLevels() const noexcept { return detiled_levels_.load(std::memory_order_relaxed); }
        uint64_t undetiledLevels() const noexcept { return undetiled_levels_.load(std::memory_order_relaxed); }
        uint64_t zeroCopyImages() const noexcept { return zero_copy_images_.load(std::memory_order_relaxed); }
        size_t slabCount() const noexcept { return slabs_.size(); }

        // Images overlapping [va, va + size) are dropped (resource destroyed or memory remapped); their Vulkan
        // objects go once the work submitted so far completes.
        void forget(uint64_t va, uint64_t size);

        // A sampler per distinct key (4 S# words + 4 custom border color words), created from `info` on first use.
        VkSampler sampler(const std::array<uint32_t, 8>& key, const VkSamplerCreateInfo& info);
        VkSampler sampler(const std::array<uint32_t, 4>& key, const VkSamplerCreateInfo& info)
        {
            return sampler(std::array<uint32_t, 8>{key[0], key[1], key[2], key[3], 0u, 0u, 0u, 0u}, info);
        }

        std::mutex& mutex() noexcept { return mutex_; }
        // Frame dumps read images without the lock; while pinned, retired images are not destroyed.
        void pin() noexcept { pins_.fetch_add(1, std::memory_order_acq_rel); }
        void unpin() noexcept { pins_.fetch_sub(1, std::memory_order_acq_rel); }
        // Every live image, by VA (requires mutex()).
        void eachImage(const std::function<void(VkGuestImage&)>& fn)
        {
            for (auto& [va, img] : images_)
            {
                fn(*img);
            }
        }

      private:
        struct StagingBuffer
        {
            VkBuffer buffer{VK_NULL_HANDLE};
            VkDeviceMemory memory{VK_NULL_HANDLE};
            VkDeviceSize size{0};
            VkDeviceAddress address{0};
            bool device_local{false};
        };

        struct CpuStagingBuffer
        {
            VkBuffer buffer{VK_NULL_HANDLE};
            VkDeviceMemory memory{VK_NULL_HANDLE};
            VkDeviceSize size{0};
            uint8_t* mapped{nullptr};
        };

        struct PendingWatch
        {
            VkGuestImage* img{nullptr};
            bool partial{false};
            std::vector<platform::WriteRange> watch_ranges{};
            std::vector<platform::WriteRange> partial_ranges{};
        };

        struct ExtImageFmtKey
        {
            VkFormat format{VK_FORMAT_UNDEFINED};
            uint64_t mod{0};
            VkExternalMemoryHandleTypeFlagBits handle_type{};
            VkImageUsageFlags usage{0};
            VkImageCreateFlags flags{0};
            bool operator==(const ExtImageFmtKey&) const noexcept = default;
        };

        struct ExtImageFmtKeyHash
        {
            size_t operator()(const ExtImageFmtKey& k) const noexcept;
        };

        struct OptImageFmtKey
        {
            VkFormat format{VK_FORMAT_UNDEFINED};
            VkImageType type{VK_IMAGE_TYPE_2D};
            VkImageUsageFlags usage{0};
            VkImageCreateFlags flags{0};
            bool operator==(const OptImageFmtKey&) const noexcept = default;
        };

        struct OptImageFmtKeyHash
        {
            size_t operator()(const OptImageFmtKey& k) const noexcept;
        };

        std::unique_ptr<VkGuestImage> tryCreateZeroCopy(const VkImageDesc& sanitized, ImageRole effective_role,
                                                        uint64_t cur_frame);
        bool slabAllocLocked(const VkMemoryRequirements& req, float prio, bool want_host_overflow, VkGuestImage& img);
        void slabFreeLocked(VkImageSlab* slab, VkDeviceSize offset, VkDeviceSize size) noexcept;
        const std::vector<VkDrmFormatModifierPropertiesEXT>& drmModPropsLocked(VkFormat format);
        const VkFormatProperties& formatPropsLocked(VkFormat format);
        void destroy(VkGuestImage& img) noexcept;
        void unwatchLocked(VkGuestImage& img) noexcept;
        void detachImageLocked(VkGuestImage& img) noexcept;
        void noteImageSpanLocked(VkGuestImage& img, uint64_t span);
        void noteRetiredImageRangeLocked(uint64_t gen, uint64_t va, uint64_t span);
        void retireImagePtrLocked(VkGuestImage* target, std::vector<std::unique_ptr<VkGuestImage>>& retired_imgs,
                                  std::vector<std::pair<uint64_t, uint64_t>>& retired_vas);
        void reapLocked();
        void trimDeviceLocalStaging();
        // Marks a loaded, CPU-written image for upload when its guest memory changed since (once per frame).
        void checkGuestWrites(VkGuestImage& img, bool apply_changes = true) noexcept;
        // Watches the pages of an uploaded range, or fingerprints it when they cannot be watched (`watchable` false:
        // the GPU's own use of the import would read as writes). When `pending_watches` is non-null, defers new
        // tracker.watch() registrations into `pending_watches` for batched flushing via WriteTracker::watchBatch().
        void trackGuestWrites(VkGuestImage& img, bool watchable,
                              std::vector<PendingWatch>* pending_watches = nullptr);
        // Watches mapped sub-ranges of a partially-mapped virtual texture without fingerprinting unmapped pages.
        void trackPartialGuestWrites(VkGuestImage& img, std::span<const platform::WriteRange> mapped_ranges,
                                     bool watchable, std::vector<PendingWatch>* pending_watches = nullptr);
        void applyMappingChangesLocked();
        bool detileReady();
        std::optional<StagingBuffer> acquireStaging(VkDeviceSize size);
        void releaseStaging(const StagingBuffer& s);
        void destroyStaging(const StagingBuffer& s) noexcept;
        std::optional<CpuStagingBuffer> acquireCpuStaging(VkDeviceSize size, std::chrono::milliseconds max_wait,
                                                          double* wait_ms_out = nullptr,
                                                          double* alloc_ms_out = nullptr);
        void releaseCpuStaging(const CpuStagingBuffer& s);
        void destroyCpuStaging(const CpuStagingBuffer& s) noexcept;

        VkBackend& vk_;
        float max_sampler_anisotropy_{16.0f};
        float max_sampler_lod_bias_{15.0f};
        std::mutex mutex_{};
        std::multimap<uint64_t, std::unique_ptr<VkGuestImage>> images_{}; // by VA
        struct Retired
        {
            std::vector<std::unique_ptr<VkGuestImage>> images{};
            std::vector<uint64_t> marks{};
        };
        std::vector<Retired> retired_{};
        std::vector<std::unique_ptr<VkImageSlab>> slabs_{};
        VkDeviceSize slab_max_image_bytes_{4ull << 20};
        VkDeviceSize slab_min_bytes_{4ull << 20};
        VkDeviceSize slab_mid_bytes_{8ull << 20};
        VkDeviceSize slab_max_bytes_{16ull << 20};
        uint32_t device_local_type_mask_{0};
        std::unordered_map<VkFormat, std::vector<VkDrmFormatModifierPropertiesEXT>> drm_mod_cache_{};
        std::unordered_map<ExtImageFmtKey, std::optional<VkImageFormatProperties>, ExtImageFmtKeyHash>
            ext_img_fmt_cache_{};
        std::unordered_map<OptImageFmtKey, std::optional<VkImageFormatProperties>, OptImageFmtKeyHash>
            opt_img_fmt_cache_{};
        std::unordered_map<VkFormat, VkFormatProperties> format_props_cache_{};
        std::map<std::array<uint32_t, 8>, VkSampler> samplers_{};

        // The detile pass: one compute shader object, its push-constant layout, and a pool of device-local staging
        // buffers (each in use until the submission that filled it completes).
        bool detile_tried_{false};
        VkShaderEXT detile_shader_{VK_NULL_HANDLE};
        VkPipelineLayout detile_layout_{VK_NULL_HANDLE};
        std::mutex staging_mutex_{};
        std::vector<StagingBuffer> staging_free_{};
        VkDeviceSize staging_free_bytes_{0};
        CpuDetilePool cpu_detile_pool_{};
        bool cpu_detile_enabled_{true};
        std::mutex cpu_staging_mutex_{};
        std::condition_variable cpu_staging_cv_{};
        std::vector<CpuStagingBuffer> cpu_staging_free_{};
        VkDeviceSize cpu_staging_free_bytes_{0};
        VkDeviceSize cpu_staging_in_flight_{0};
        VkDeviceSize cpu_staging_pool_cap_{256ull << 20};
        VkDeviceSize cpu_staging_in_flight_cap_{512ull << 20};
        std::atomic<uint64_t> detiled_levels_{0};
        std::atomic<uint64_t> undetiled_levels_{0};
        std::atomic<uint64_t> zero_copy_images_{0};
        bool zero_copy_enabled_{false};
        std::atomic<int> pins_{0};
        std::atomic<uint64_t> frame_{1};
        std::atomic<uint64_t> submission_{1};
        std::atomic<uint64_t> reuploads_{0};
        std::atomic<uint64_t> hashed_bytes_{0};
        std::atomic<uint64_t> watch_checks_{0};
        std::atomic<uint64_t> generation_{1};
        std::atomic<uint64_t> replace_generation_{1};
        AliasSource alias_source_{};
        MappingQuery mapping_query_{};
        static constexpr uint64_t kLargeImageSpan = 16ull << 20;
        static constexpr size_t kRetiredImageRangeHistory = 1024u;
        struct RetiredImageRange
        {
            uint64_t gen{0};
            uint64_t va{0};
            uint64_t span{0};
        };
        uint64_t max_small_guest_span_{0};
        std::unordered_set<VkGuestImage*> large_images_{};
        std::deque<RetiredImageRange> retired_image_ranges_{};
        std::mutex changes_mutex_{};
        std::vector<platform::WriteRange> mapping_changes_{};
        std::vector<platform::WriteRange> host_pointer_imports_{};
        std::atomic<bool> mapping_changes_pending_{false};
        std::unordered_map<platform::WriteTracker::WatchId, VkGuestImage*> by_watch_{};
        std::unordered_set<VkGuestImage*> dirty_images_{};
        uint64_t harvested_submission_{0};
    };
} // namespace ame::xbox::d3d12
