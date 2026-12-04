#pragma once

// Shadow images for textures and render targets in guest memory.

#include "platform/host_write_tracker.hpp"
#include "xbox/d3d12/cpu_detile.hpp"
#include "xbox/d3d12/gpu_profile.hpp"
#include "xbox/d3d12/texture_layout.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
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
        bool writable{false}; // the resource allows render target or unordered access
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
    // Images share a memory block (VkImageSlab) only with images of their bucket: written images (targets and
    // storage) keep their blocks at a high residency priority, and images of 64 KiB or less keep out of the gaps
    // large ones need.
    enum class ImageSlabBucket : uint8_t
    {
        small,
        sampled,
        written,
    };

    // Why an image is uploaded again (bits): platform::write_cause in the low byte, and these.
    namespace reload_cause
    {
        constexpr uint16_t mapping = 1u << 8;     // xmem remapped pages under it
        constexpr uint16_t fingerprint = 1u << 9; // its unwatched bytes hash differently
        constexpr uint16_t watch_stale = 1u << 10;
    } // namespace reload_cause

    constexpr uint8_t kPlaneDepth = 0;
    constexpr uint8_t kPlaneStencil = 1;

    // Where work that writes depth/stencil aspects or reads their planes is recorded (VkImageCache::plane). A plane
    // fill holds the image's aspect as the GPU timeline has it at the fill's point of its queue.
    struct QueuePoint
    {
        uint64_t vq{0};       // the recording CommandQueueObj's vq_id; 0 outside a queue's translation
        uint64_t point{0};    // its vq timeline point the work's submission signals; 0 when not tracked
        uint64_t interval{0}; // the stretch of its work since it last waited for other work (newSyncInterval())
    };

    // A fill of a plane recorded on virtual queue `vq`. It holds the aspect for the queue's later work when the
    // image's last write was ordered before it (`interval` 0); otherwise only until the queue waits for other work
    // again (its `interval` changes), as that wait may be for the write.
    struct PlaneFill
    {
        uint64_t vq{0};
        uint64_t interval{0};
    };

    struct VkGuestImage
    {
        // Unique for the cache's lifetime (VkImageCache::acquire). Vulkan handles are not: a driver may give a new
        // image the handle of one destroyed before it.
        uint64_t id{0};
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
        // Written as RGB9E5 where the device cannot: its texels are B10G11R11 bits, and RGB9E5 views of it are
        // B10G11R11 views (VkImageCache::substituteRgb9e5Locked).
        bool rgb9e5_as_b10g11r11{false};
        ImageRole role{ImageRole::sampled};
        float memory_priority{memory_priority::kSampled};
        bool device_local{false};
        uint64_t last_used_frame{0};
        VkBackend::ImageRetireCause retired_by{VkBackend::ImageRetireCause::none};
        bool destroyed_at_once{false};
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
        uint16_t reload_causes{0}; // reload_cause bits of the pending upload again
        bool uploaded{false};      // guest memory was copied in at least once
        // Every level and layer was written once (uploaded or zeroed). Until then memory carved again from a slab
        // holds the bytes of the image that used it before.
        bool initialized{false};
        // Vulkan cannot store to a depth/stencil image, so compute UAVs of its depth and stencil planes store to
        // colour images (R32_SFLOAT or R16_UNORM, R8_UINT) that stand in for them (VkImageCache::plane), indexed
        // by kPlane*.
        std::array<std::unique_ptr<VkGuestImage>, 2> planes{};
        VkGuestImage* plane_of{nullptr}; // the depth/stencil image this is a plane of
        uint8_t plane_index{0};
        uint8_t planes_current{0}; // bits of the planes that hold this image's aspect
        uint8_t planes_newer{0};   // bits of the planes stored to since: they hold the aspect, this image does not
        // The last write of the depth/stencil aspects other than from the planes (VkImageCache::aspectsWritten).
        QueuePoint aspects_written{};
        // A plane: the fills recorded since its image's aspect last changed (VkImageCache::preparePlane). A fill is
        // ordered before the later work of its own queue only, so another queue's work fills the plane on its queue
        // too before reading it.
        std::array<PlaneFill, 4> fills{};
        uint8_t fill_count{0};
        // Every write since the last upload came from writers that report their bytes (DirectStorage, XMem
        // copies) or remapped known pages: the next upload copies only the levels their spans and `reload_ranges`
        // touch.
        bool reload_exact{false};
        std::vector<platform::WriteRange> reload_ranges{};
        // The writer version (WriteTracker::writerVersion()) when the GPU last wrote it. Guest memory never gets
        // the GPU's bytes, so only a reported write with a higher version is newer: it replaces the levels it
        // touches. A GPU-written image is never scanned or fingerprinted (gpuWritesLocked).
        uint64_t gpu_version{0};
        bool reported_watch{false};   // `watch` sees reported writes only (WriteTracker::watchReported)
        bool gpu_watch_queued{false}; // gpuWrote() queued it for gpuWritesLocked()
        // Remaps that changed pages under it since it was created. The image (and its id) stays: the pages a remap
        // changed are reloaded (`remapped`), and with `remap_inexact` (writes of unknown extent were pending when its
        // watch went) the whole image.
        uint32_t mapping_generation{0};
        std::vector<platform::WriteRange> remapped{};
        bool remap_inexact{false};
        // During prepare() for a write: the levels (bit per mip) it overwrites whole, every layer and aspect, and
        // unconditionally. Their previous contents are not loaded.
        uint32_t overwritten_levels{0};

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

    // AME_RGB9E5_TRACE=1: log how RGB9E5 images and their B10G11R11 substitutes are created, viewed, uploaded,
    // copied, cleared and read back.
    bool rgb9e5Trace() noexcept;

    // VkImageCache's lock, which every queue's translation takes; AME_GPU_PROFILE reports the time spent waiting
    // for it, and the time it is held by the site the taking thread named (ImageLockSite) and by the phase of a draw
    // or dispatch (ImageLockPhase).
    //
    // Not recursive. It knows its holder: a thread taking it again aborts with a report instead of hanging, and
    // assertHeld() checks the functions that require it (debug builds).
    //
    // Lock order: a translation's VkQueueState::submit_mutex (or PresentX's presentation mutex), this lock, then
    // BindlessHeapSystem::mutex_, then the leaf locks (VkImageCache's memory_mutex_, staging and changes mutexes,
    // Device::mutex, raw_cover_mutex, image_variant_mutex, VkBackend's import, arena, queue and memory op mutexes,
    // WriteTracker's). Nothing takes this lock under BindlessHeapSystem::mutex_ or a leaf lock. A function that
    // lets go of it for a while (prepareBatch with PrepareSplit::unlock_to_stage, the bindless syncs' image and view
    // making) pins the cache first, so that the images it took stay alive.
    class ImageCacheMutex
    {
      public:
        ImageCacheMutex();
        void lock()
        {
            if (!mutex_.try_lock())
            {
                lockContended();
            }
            owner_.store(std::this_thread::get_id(), std::memory_order_relaxed);
            if (profiled_)
            {
                locked();
            }
        }
        bool try_lock()
        {
            if (!mutex_.try_lock())
            {
                return false;
            }
            owner_.store(std::this_thread::get_id(), std::memory_order_relaxed);
            if (profiled_)
            {
                locked();
            }
            return true;
        }
        void unlock()
        {
            if (profiled_)
            {
                unlocking();
            }
            owner_.store(std::thread::id{}, std::memory_order_relaxed);
            mutex_.unlock();
        }
        // Whether the calling thread holds it (exact for the calling thread: only it stores its own id).
        bool heldByThisThread() const noexcept
        {
            return owner_.load(std::memory_order_relaxed) == std::this_thread::get_id();
        }
        void assertHeld() const noexcept
        {
#ifndef NDEBUG
            if (!heldByThisThread())
            {
                notHeld();
            }
#endif
        }

      private:
        friend class ImageLockSite;
        friend class ImageLockPhase;
        void lockContended();
        [[noreturn]] void notHeld() const noexcept;
        void locked() noexcept;
        void unlocking() noexcept;
        // Ends the current phase's part of this hold at `now` (the caller holds the lock).
        void phaseEnd(std::chrono::steady_clock::time_point now) noexcept;
        std::mutex mutex_{};
        std::atomic<std::thread::id> owner_{};
        bool profiled_{false};
        std::chrono::steady_clock::time_point held_since_{};
        std::chrono::steady_clock::time_point phase_since_{};
        static inline thread_local GpuProfileCpu site_{GpuProfileCpu::image_held_other};
        static inline thread_local GpuProfileCpu phase_{GpuProfileCpu::count}; // count: none
    };

    // Names what this thread takes VkImageCache's lock for while in scope (a GpuProfileCpu image_held_* part).
    class ImageLockSite
    {
      public:
        explicit ImageLockSite(GpuProfileCpu site) noexcept : saved_(ImageCacheMutex::site_)
        {
            ImageCacheMutex::site_ = site;
        }
        ~ImageLockSite() { ImageCacheMutex::site_ = saved_; }
        ImageLockSite(const ImageLockSite&) = delete;
        ImageLockSite& operator=(const ImageLockSite&) = delete;

      private:
        GpuProfileCpu saved_;
    };

    // Names the phase of a draw or dispatch while in scope (a GpuProfileCpu image_phase_* part): the time `mutex` is
    // held in it is added to that part as well as to the site's, so that a site's holds split by what they did.
    class ImageLockPhase
    {
      public:
        ImageLockPhase(ImageCacheMutex& mutex, GpuProfileCpu phase) noexcept;
        ~ImageLockPhase();
        ImageLockPhase(const ImageLockPhase&) = delete;
        ImageLockPhase& operator=(const ImageLockPhase&) = delete;

      private:
        void enter(GpuProfileCpu phase) noexcept;
        ImageCacheMutex& mutex_;
        GpuProfileCpu saved_;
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
        // The live image at `va` with VkGuestImage::id `id`; null once it was replaced or forgotten.
        VkGuestImage* findById(uint64_t va, uint64_t id);
        // Whether image `id` left the map but is not destroyed yet (tests). Caller holds mutex().
        bool retiredAliveLocked(uint64_t id) const noexcept;

        // The plane image compute UAVs of depth/stencil image `img`'s depth or stencil plane store to, created on
        // first use; prepare() fills it from `img`. Null when `img` lacks that plane, is multisampled, or (for the
        // depth plane) is neither D32 (R32_SFLOAT plane) nor D16 (R16_UNORM plane: a store rounds to 16 bits as the
        // console's store to its D16 surface does, and the copy back keeps those bits).
        VkGuestImage* plane(VkGuestImage& img, uint8_t index);
        // What a descriptor of depth/stencil image `img` views, shared by descriptor tables and the bindless heap:
        // its depth or stencil plane (`stencil_view`) for a UAV, and for an SRV too once the image can be stored to
        // (a resource that allows unordered access, or a plane exists), so that a descriptor written once reads what
        // UAVs stored without following which copy is newer. Any other image is returned as is.
        VkGuestImage& planeFor(VkGuestImage& img, bool stencil_view, bool storage);
        static bool depthFormat(VkFormat format) noexcept;
        // `img`'s depth/stencil aspects were written other than from its planes (a draw writing depth or stencil, a
        // clear, a copy or an upload), by work recorded at `at`: its planes are filled from it again before they
        // are next read or stored to, on each queue that reads them. `completions` (run once that work's submission
        // completed) learn when the write is done, after which a fill on another queue holds it for good.
        void aspectsWritten(VkGuestImage& img, const QueuePoint& at, std::vector<std::function<void()>>* completions);
        // Bumped whenever a queue may have to fill a plane it did not need to fill before (aspectsWritten(), or a
        // fill that pushed out another queue's): bindless slots viewing planes need checking on a queue only after
        // it moved since that queue's last check (or the queue's interval changed), not at every sync. Shared by
        // every cache (a bump only costs a check).
        static uint64_t planesEpoch() noexcept { return planes_epoch_.load(std::memory_order_acquire); }
        // A new QueuePoint::interval: a queue's translation takes one at its start and after each wait in it.
        static uint64_t newSyncInterval() noexcept { return sync_intervals_.fetch_add(1, std::memory_order_relaxed); }
        // The GPU wrote `img` (a draw, clear, copy or store): its contents are newer than guest memory, which a
        // later reported write (a higher writer version) still replaces where it writes. Any thread, any lock.
        void gpuWrote(VkGuestImage& img) noexcept;
        // `cb` records a command that names `img` itself, not through a descriptor (a copy, clear, attachment, plane
        // fill or upload): AME_DESCRIPTOR_AUDIT reports the image destroyed before that work completes.
        void referenced(VkCommandBuffer cb, const VkGuestImage& img) const;
        // A shader store or UAV clear wrote `img`; a plane then holds newer data than its depth/stencil image.
        void stored(VkGuestImage& img) noexcept
        {
            if (img.plane_of)
            {
                img.loaded = img.gpu_written = true;
                img.plane_of->planes_newer |= static_cast<uint8_t>(1u << img.plane_index);
                gpuWrote(*img.plane_of);
                return;
            }
            gpuWrote(img);
        }
        // Before `img` is used as a depth/stencil target or cleared: copies the planes stored to since into it. Only
        // on a queue with graphics, where Vulkan can write depth/stencil aspects. The planes then still hold `img`'s
        // aspects.
        void resolvePlanes(VkCommandBuffer cb, VkGuestImage& img, std::vector<std::function<void()>>& after_submission);
        // The image a copy in `cb` reads (`write` false) or writes `aspect` of depth/stencil image `img` through. On
        // a queue with `graphics`: `img`, into which stores newer than it are copied back first (copyPlane orders
        // that after them and before the copy). Without, nothing may write a depth/stencil aspect, so a write, a read
        // of a newer plane, or a read whose other side is a plane (`to_plane`: Vulkan copies no colour to depth)
        // goes through the aspect's plane, filled first, which holds the newest data and is copied back at `img`'s
        // next depth/stencil use. `img` when it has no such plane. `at`: where `cb` is recorded.
        VkGuestImage& copyThrough(VkCommandBuffer cb, VkGuestImage& img, VkImageAspectFlags aspect, bool graphics,
                                  bool write, bool to_plane, std::vector<std::function<void()>>& after_submission,
                                  const QueuePoint& at);
        // A copy recorded at `at` wrote `img`: a plane then holds newer data than its image (stored()); an image's
        // planes are filled from it again (aspectsWritten()).
        void copied(VkGuestImage& img, const QueuePoint& at, std::vector<std::function<void()>>* completions)
        {
            if (img.plane_of)
            {
                stored(img);
                return;
            }
            gpuWrote(img);
            aspectsWritten(img, at, completions);
        }

        VkImageView view(VkGuestImage& img, VkImageViewType type, VkFormat format, VkImageAspectFlags aspects,
                         VkComponentMapping components, uint32_t mip, uint32_t mips, uint32_t layer, uint32_t layers,
                         VkImageUsageFlags required_usage = 0);

        // acquire() and view() in steps, for callers that hold another lock a driver call would hold up as well
        // (on NVIDIA vkCreateImageView and vkAllocateMemory wait for GPU progress for hundreds of ms): the steps
        // named *Locked run under mutex(), the others without it, where pin() keeps the images taken before alive.
        struct ImageBuild
        {
            std::unique_ptr<VkGuestImage> img{};
            VkImageDesc want{};
            VkImageDesc sanitized{};
            ImageRole role{ImageRole::sampled}; // effective
            bool rgb9e5_write{false};
            VkImageCreateInfo ci{};
            VkDeviceSize size_limit{0};
            VkMemoryRequirements req{};
            bool dedicated_required{false};
            bool dedicated_preferred{false};
            float priority{0.0f};
            // Made without mutex(): publishLocked() takes an image another thread entered meanwhile instead.
            bool unlocked{false};
            bool failed{false};
            // Its own steps (planning, creating, reserving, binding), not the waits of a batch between them.
            double work_ms{0.0};
            double alloc_ms{0.0};
        };
        // The image acquire() would return, or none and in `build` the one it would create.
        VkGuestImage* acquireOrPlan(const VkImageDesc& want, ImageRole role, std::optional<ImageBuild>& build);
        void createImage(ImageBuild& build);
        void reserveMemoryLocked(ImageBuild& build);
        void bindImage(ImageBuild& build);
        // Enters the built image into the cache (or with `unlocked`, returns the image another thread entered for
        // the same use meanwhile and discards the build); null when building failed.
        VkGuestImage* publishLocked(ImageBuild& build);
        struct ViewRequest
        {
            VkGuestImage::ViewKey key{};
            VkImageUsageFlags usage{0};
            VkImageView view{VK_NULL_HANDLE}; // the existing view, if any
        };
        // The view view() would return (`view` set when it exists); none when it would return null.
        std::optional<ViewRequest> viewRequestLocked(VkGuestImage& img, VkImageViewType type, VkFormat format,
                                                     VkImageAspectFlags aspects, VkComponentMapping components,
                                                     uint32_t mip, uint32_t mips, uint32_t layer, uint32_t layers,
                                                     VkImageUsageFlags required_usage = 0);
        VkImageView createView(VkImage image, const ViewRequest& request, bool under_lock = false);
        // Enters `made` (from createView) as `img`'s view, or returns the one another thread entered meanwhile and
        // discards `made`.
        VkImageView publishViewLocked(VkGuestImage& img, const ViewRequest& request, VkImageView made);
        // The format view() uses for a view of `img` requested as `format` (RGB9E5 on a substitute is B10G11R11).
        static VkFormat viewFormat(const VkGuestImage& img, VkFormat format) noexcept
        {
            return img.rgb9e5_as_b10g11r11 && format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
                       ? VK_FORMAT_B10G11R11_UFLOAT_PACK32
                       : format;
        }
        // The format of the views view() makes of `img` when asked for `format`: viewFormat, or the image's own
        // format where `format` is not one it can be viewed as.
        static VkFormat resolvedViewFormat(const VkGuestImage& img, VkFormat format) noexcept;

        // Records what `img` needs before use in `cb`: the one-time transition to GENERAL and, when `load` is set
        // and the GPU has not produced the contents, the upload of its guest memory. LINEAR levels are copied as
        // rows; tiled levels are detiled by detile.comp into a staging buffer. Must be outside a render pass; binds
        // a compute shader and push constants, so callers rebind theirs afterwards.
        // A write recorded right after it that overwrites levels whole and unconditionally passes them as
        // `overwritten_levels` (bit per mip): the load skips them.
        // A plane is prepared for the work recorded at `at`: filled there unless a fill already holds the image's
        // aspect for it (planeHolds; needsPrepare() and prepareBatch() too).
        void prepare(VkCommandBuffer cb, VkGuestImage& img, bool load,
                     std::vector<std::function<void()>>* after_submission = nullptr, uint32_t overwritten_levels = 0,
                     const QueuePoint& at = {});
        // Optional submission splitter for prepareBatch(): submits the current command buffer and returns a fresh one
        // on the same queue (with an ALL_COMMANDS barrier) so huge texture upload waves stay well below kernel/driver
        // GPU job timeouts without multiplying staging buffers.
        struct PrepareSplit
        {
            std::function<VkCommandBuffer()> split_cb{};
            uint32_t max_tasks_per_chunk{0};
            VkDeviceSize max_bytes_per_chunk{0};
            bool allow_cpu_detile{false};
            // Each runs before the command buffer prepareBatch() recorded into is submitted (split_cb submits too):
            // levels the CPU staged are staged again if the title wrote their guest memory since, as the console's
            // GPU reads it when the copy executes.
            std::vector<std::function<void()>>* before_submission{nullptr};
            // The caller holds mutex() once, through lock(): prepareBatch() may let go of it, with the cache pinned,
            // while it copies and detiles guest bytes into staging (and waits for staging), so other queues'
            // translations go on meanwhile. Images may be replaced or retired then, not destroyed.
            ImageCacheMutex* unlock_to_stage{nullptr};
        };

        // Batched form of prepare(): batches layout transitions into one barrier and reuses a single bounded detile
        // scratch buffer across waves so preparing thousands of textures does not multiply staging allocations.
        void prepareBatch(VkCommandBuffer cb, std::span<const std::pair<VkGuestImage*, bool>> items,
                          std::vector<std::function<void()>>* after_submission = nullptr,
                          const PrepareSplit* split = nullptr, const QueuePoint& at = {});
        bool needsPrepare(VkGuestImage& img, bool load, const QueuePoint& at = {}) noexcept;
        // For RGB9E5 substitutes: converts a region of `img` in place between B10G11R11 and RGB9E5 bits (to_rgb9e5
        // picks the direction), or with `dst` writes the region as RGB9E5 rows `dst_row_bytes` apart at that device
        // address and leaves `img` as it is. Binds a compute shader and push constants; false when it cannot.
        bool convertRgb9e5(VkCommandBuffer cb, VkGuestImage& img, const VkImageSubresourceLayers& sub,
                           VkOffset3D offset, VkExtent3D extent, bool to_rgb9e5,
                           std::vector<std::function<void()>>& after_submission, VkDeviceAddress dst = 0,
                           uint32_t dst_row_bytes = 0);
        // PresentX: fingerprinted images are compared with guest memory again on their next use, and cold shadow
        // images / idle device-local staging buffers are demoted or trimmed under VRAM pressure.
        void nextFrame();
        uint64_t currentFrame() const noexcept { return frame_.load(std::memory_order_relaxed); }
        // A point in the title's timeline: a harvest that starts after the call sees every guest CPU write made
        // before it. ExecuteCommandLists takes one, since the console's GPU reads what the title wrote before it.
        uint64_t harvestPoint() noexcept;
        // A translation starting on the calling thread: watched images are checked again on their next use, and its
        // harvest must start after `needs` (a harvestPoint(); 0 = this call). Translations of work submitted
        // together share one harvest that way, however late their queues get to them.
        void nextSubmission(uint64_t needs = 0) noexcept;
        // The harvest the translation started by nextSubmission() on this thread needs, taken before it locks
        // mutex() (the caller must not hold it): walking the watched textures' page tables takes milliseconds to a
        // hundred, and under the lock every queue's translation would wait for it. Threads share a harvest that
        // started after the point their translations need.
        void harvestForTranslation();
        // The translation on this thread needs a harvest that started after the translation did, as one that does
        // not wait for anything would (a memory wait it found passing on a value the CPU may have written). Takes it
        // now, as harvestForTranslation(). False when the translation had needed that already.
        bool harvestSinceTranslationStart();
        // Harvests that walked the watched pages (tests, logs).
        uint64_t harvestScans() const noexcept { return harvest_scans_.load(std::memory_order_relaxed); }
        // Coalesced guest-write harvest (caller holds mutex()): sweeps all uffd_wp ranges in contiguous spans unless
        // a harvest already started after the point the calling thread's translation needs, marks affected images
        // needing re-upload, and appends those not handed out yet to `dirty_out`. Returns false when the active
        // write tracker does not support coalesced harvesting.
        bool harvestGuestWrites(std::vector<VkGuestImage*>& dirty_out,
                                platform::WriteTracker::HarvestStats* stats = nullptr);
        // harvestGuestWrites() without handing out the dirty images (caller holds mutex()).
        bool harvestLocked(platform::WriteTracker::HarvestStats* stats = nullptr);
        // harvestGuestWrites() would neither harvest nor hand out anything (caller holds mutex()): no dirty images
        // wait, no GPU writes or remaps are queued, and the calling thread's translation has the harvest it needs.
        bool guestWritesTakenLocked() const noexcept;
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
        // Marks which of `ids` (VkGuestImage::id) a bindless heap references: shaders read those without the cache
        // seeing a use, so they are never evicted, and retired ones are not destroyed (reapLocked) until no slot
        // views them. Called with mutex() held, also while the bindless heap system holds its own lock: it may take
        // only a leaf lock.
        using ReferencedQuery = std::function<void(std::span<const uint64_t> ids, std::vector<uint8_t>& referenced)>;
        void setReferencedQuery(ReferencedQuery query) { referenced_query_ = std::move(query); }
        // Residency under the VRAM budget (AME_IMAGE_EVICT=0 turns it off): sampled images the GPU never wrote,
        // unused for kEvictIdleFrames and not referenced by a bindless heap, are evicted (their next use creates
        // and uploads them again) to keep device-local usage under the budget, rather than new images going to
        // host memory; with room again, images that went to host memory are moved back the same way.
        static constexpr uint64_t kEvictIdleFrames = 60;
        struct ResidencyStats
        {
            uint64_t evicted{0};       // images
            uint64_t evicted_bytes{0};
            uint64_t freed_at_once{0}; // of those, freed at once: no submission that used them is in flight
            uint64_t promoted{0};      // host-memory images retired to come back device-local
            uint64_t promoted_bytes{0};
            uint64_t reloaded{0};      // evicted images created again
            uint64_t compacted{0};     // of the evicted, moved out of mostly free host blocks
            uint64_t compacted_bytes{0};
        };
        // Since the last call.
        ResidencyStats takeResidencyStats() noexcept;
        // Driver calls that can wait for GPU progress (hundreds of ms on NVIDIA near the budget), since the last call
        // (the 10 s residency log takes them too): count and ms each.
        struct DriverCallStats
        {
            std::pair<uint64_t, double> allocs_locked{};   // vkAllocateMemory under mutex()
            std::pair<uint64_t, double> allocs_unlocked{}; // without it (bindImage of an unlocked build)
            std::pair<uint64_t, double> allocs_ahead{};    // blocks the memory thread allocated ahead of need
            std::pair<uint64_t, double> frees{};           // vkFreeMemory on the memory thread
            std::pair<uint64_t, double> views_locked{};    // vkCreateImageView under mutex()
            std::pair<uint64_t, double> views_unlocked{};
        };
        DriverCallStats takeDriverCalls() noexcept;
        // Image memory now (requires mutex()): blocks images are suballocated from, and images with their own.
        struct MemoryStats
        {
            uint64_t local_blocks{0};
            uint64_t local_block_bytes{0};
            uint64_t local_block_free{0};
            uint64_t host_blocks{0};
            uint64_t host_block_bytes{0};
            uint64_t host_block_free{0};
            uint64_t ready_blocks{0}; // allocated ahead, not taken yet
            uint64_t dedicated{0};    // live images with an allocation of their own
            uint64_t dedicated_bytes{0};
            uint64_t suballocated{0}; // live images in blocks
            uint64_t suballocated_bytes{0};
        };
        MemoryStats memoryStatsLocked();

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
            uint64_t retired_overwritten{0}; // retireOverwrittenLocked
        };
        WriteStats takeWriteStats() noexcept;
        // Uploads done by the detile pass since startup (levels) and levels left as rows because their swizzle
        // pattern is unknown.
        uint64_t detiledLevels() const noexcept { return detiled_levels_.load(std::memory_order_relaxed); }
        uint64_t undetiledLevels() const noexcept { return undetiled_levels_.load(std::memory_order_relaxed); }
        uint64_t zeroCopyImages() const noexcept { return zero_copy_images_.load(std::memory_order_relaxed); }
        size_t slabCount() const noexcept { return slabs_.size(); }
        // Slabs the memory thread allocated ahead of need, not taken yet.
        size_t readySlabCount()
        {
            std::lock_guard lock(memory_mutex_);
            return ready_slabs_.size();
        }

        // Images overlapping [va, va + size) are dropped (resource destroyed or memory remapped); their Vulkan
        // objects go once the work submitted so far completes.
        void forget(uint64_t va, uint64_t size);

        // A sampler per distinct key (4 S# words + 4 custom border color words), created from `info` on first use.
        VkSampler sampler(const std::array<uint32_t, 8>& key, const VkSamplerCreateInfo& info);
        VkSampler sampler(const std::array<uint32_t, 4>& key, const VkSamplerCreateInfo& info)
        {
            return sampler(std::array<uint32_t, 8>{key[0], key[1], key[2], key[3], 0u, 0u, 0u, 0u}, info);
        }

        ImageCacheMutex& mutex() noexcept { return mutex_; }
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

        // A level the CPU staged into a CpuStagingBuffer: rows copied from `src`, or `detile` when src is null.
        struct StagedLevel
        {
            platform::WriteTracker::WatchId watch{0};
            const uint8_t* src{nullptr};
            uint8_t* dst{nullptr};
            VkDeviceSize bytes{0};
            CpuDetileTask detile{};
            uint64_t va{0}; // the image, for logging
            uint32_t width{0};
            uint32_t height{0};
            VkFormat format{VK_FORMAT_UNDEFINED};
        };
        // Stages again the levels whose watch saw writes since they were staged. Any thread, no lock.
        void restageWritten(std::vector<StagedLevel>& staged);

        struct PendingWatch
        {
            VkGuestImage* img{nullptr};
            bool partial{false};
            std::vector<platform::WriteRange> watch_ranges{};
            std::vector<platform::WriteRange> partial_ranges{};
            bool rearm{false}; // an existing watch to re-arm (WriteTracker::rearmBatch), not a new one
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
        // Carves `img`'s memory out of a block of `bucket`: one with room, one the memory thread made ahead, or a
        // new one. For an `unlocked` build the new block is only planned (VkImageSlab::pending): its bindImage()
        // allocates it without the lock.
        bool slabAllocLocked(const VkMemoryRequirements& req, float prio, bool want_host_overflow,
                             ImageSlabBucket bucket, VkGuestImage& img, bool unlocked = false);
        static ImageSlabBucket slabBucket(ImageRole role, VkDeviceSize size) noexcept;
        void slabFreeLocked(VkImageSlab* slab, VkDeviceSize offset, VkDeviceSize size) noexcept;
        const std::vector<VkDrmFormatModifierPropertiesEXT>& drmModPropsLocked(VkFormat format);
        const VkFormatProperties& formatPropsLocked(VkFormat format);
        // Whether images the title writes as RGB9E5 are created as B10G11R11 (the device cannot write RGB9E5).
        bool substituteRgb9e5Locked();
        void destroy(VkGuestImage& img) noexcept;
        static VkBackend::ImageBindingNote bindingNote(const VkGuestImage& img) noexcept;
        void unwatchLocked(VkGuestImage& img) noexcept;
        void detachImageLocked(VkGuestImage& img) noexcept;
        // The entry of images_ at `va` with id `id`, or null (no side effects).
        VkGuestImage* liveImageLocked(uint64_t va, uint64_t id) const noexcept;
        void noteImageSpanLocked(VkGuestImage& img, uint64_t span);
        void noteRetiredImageRangeLocked(uint64_t gen, uint64_t va, uint64_t span);
        void retireImagePtrLocked(VkGuestImage* target, std::vector<std::unique_ptr<VkGuestImage>>& retired_imgs,
                                  std::vector<std::pair<uint64_t, uint64_t>>& retired_vas);
        void reapLocked();
        // Sampled images overlapping a new image at [va, va + span) whose guest memory was rewritten since their
        // upload: a streamer reusing the memory for another texture leaves no other trace of the old one. They are
        // retired at the next frame (retireOverwrittenLocked), not while a caller may still hold them.
        void noteOverwrittenLocked(uint64_t va, uint64_t span);
        bool isStaleLocked(const VkGuestImage& img) const;
        void retireOverwrittenLocked();
        // Images out of the map: destroyed once the work submitted by the next frame (retireOverwrittenLocked)
        // completes, so that a translation still recording a use of them when they left has submitted it.
        void retireNextFrameLocked(std::vector<std::unique_ptr<VkGuestImage>>& images);
        void trimDeviceLocalStaging();
        // Marks a loaded, CPU-written image for upload when its guest memory changed since (once per frame).
        void checkGuestWrites(VkGuestImage& img, bool apply_changes = true) noexcept;
        // Marks `img` for upload; with only reported writes and remaps of known pages (`ranges`) among the causes
        // since its last upload, only the levels they touch.
        void markReloadLocked(VkGuestImage& img, uint16_t causes,
                              std::span<const platform::WriteRange> ranges = {}) noexcept;
        // Marks the reload a remap of `img`'s pages (VkGuestImage::remapped) needs.
        void markRemappedLocked(VkGuestImage& img) noexcept;
        // GPU-written images whose reported writes are newer than the GPU's (gpu_version): marked to reload the
        // levels those writes touch. True when marked.
        bool checkGpuWrittenLocked(VkGuestImage& img) noexcept;
        // Images gpuWrote() queued: their page watch (scanned on every harvest) is replaced by a reported-only one.
        void gpuWritesLocked();
        // Marks the images of a harvest that started at `submission` and harvest point `point` for reload; `cursor` is
        // what the harvest left in its WriteTracker::harvest() cursor.
        void applyHarvestLocked(std::span<const platform::WriteTracker::WatchId> pending, uint64_t submission,
                                uint64_t point, uint64_t cursor);
        // Counts an upload of `img` by cause; with AME_UPLOAD_HASH=1 also whether the bytes changed since the last
        // upload at that address. `bytes` 0: a partial upload, not hashed.
        void noteUploadLocked(VkGuestImage& img, uint64_t bytes);
        // Every 10 s (nextFrame): the uploads by cause and the write tracker's size.
        void logUploadCausesLocked();
        // Every 10 s (nextFrame): where shadow image memory goes (residency, role, age, same-VA and overlapping
        // images, slab free space) against the device budget.
        void logResidencyLocked();
        // Every 10 s (nextFrame): the creates over kSlowCreateMs since the last log and the slowest of them. One line,
        // not one per image: a log line under the lock can take milliseconds (an unbuffered write to a busy disk).
        void logSlowCreatesLocked();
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
        bool rgb9e5ConvertReady();
        // Copies plane `plane`'s aspect between it and its depth/stencil image (into the image with `to_image`).
        bool copyPlane(VkCommandBuffer cb, VkGuestImage& plane, bool to_image,
                       std::vector<std::function<void()>>& after_submission);
        // Fills `plane` from its depth/stencil image at `at` unless it holds the image's aspect there (prepareBatch).
        void preparePlane(VkCommandBuffer cb, VkGuestImage& plane,
                          std::vector<std::function<void()>>* after_submission, const QueuePoint& at);
        // `plane` holds its image's aspect for the work recorded at `at`: stored to since (the title orders its
        // stores before its reads), or filled by that queue's work since the image changed, with the write before
        // the fill or no wait of the queue in between (PlaneFill).
        static bool planeHolds(const VkGuestImage& plane, const QueuePoint& at) noexcept;
        // The submission of the work that wrote `img`'s aspects last completed (aspectsWritten()'s completions).
        bool aspectsWriteDone(const VkGuestImage& img) const noexcept;
        // prepareBatch() without the RGB9E5 conversion of uploaded substitutes, which it appends to `rgb9e5_uploaded`;
        // `cb` follows submission splits.
        void uploadBatch(VkCommandBuffer& cb, std::span<const std::pair<VkGuestImage*, bool>> items,
                         std::vector<std::function<void()>>* after_submission, const PrepareSplit* split,
                         std::vector<VkGuestImage*>& rgb9e5_uploaded);
        std::optional<StagingBuffer> acquireStaging(VkDeviceSize size);
        void releaseStaging(const StagingBuffer& s);
        void destroyStaging(const StagingBuffer& s) noexcept;
        std::optional<CpuStagingBuffer> acquireCpuStaging(VkDeviceSize size, std::chrono::milliseconds max_wait,
                                                          double* wait_ms_out = nullptr,
                                                          double* alloc_ms_out = nullptr);
        void releaseCpuStaging(const CpuStagingBuffer& s);
        void destroyCpuStaging(const CpuStagingBuffer& s) noexcept;
        // Records copies of zeros into every level and layer of colour image `img`, ordered after the writes to it
        // before them and before those after them. False when it cannot (no zero buffer, not a single-sample
        // colour image).
        bool zeroImageLocked(VkCommandBuffer cb, VkGuestImage& img);

        VkBackend& vk_;
        float max_sampler_anisotropy_{16.0f};
        float max_sampler_lod_bias_{15.0f};
        ImageCacheMutex mutex_{};
        std::multimap<uint64_t, std::unique_ptr<VkGuestImage>> images_{}; // by VA
        // The entries of images_ by VkGuestImage::id, with their key: findById() runs for every bindless slot a sync
        // checks, and a hash lookup beats walking a tree of tens of thousands of images.
        struct IdEntry
        {
            uint64_t va{0};
            VkGuestImage* img{nullptr};
        };
        std::unordered_map<uint64_t, IdEntry> by_id_{};
        inline static std::atomic<uint64_t> planes_epoch_{0};
        inline static std::atomic<uint64_t> sync_intervals_{1};
        // By vq_id (below the size): the highest QueuePoint::point whose aspect writes completed (aspectsWritten).
        std::array<std::atomic<uint64_t>, 64> aspect_writes_done_{};
        uint64_t next_image_id_{1};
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
        // VAs whose RGB9E5 bits the title also accesses in another format: never substituted.
        std::unordered_set<uint64_t> rgb9e5_native_vas_{};
        std::map<std::array<uint32_t, 8>, VkSampler> samplers_{};

        // The detile pass: one compute shader object, its push-constant layout, and a pool of device-local staging
        // buffers (each in use until the submission that filled it completes).
        bool detile_tried_{false};
        VkShaderEXT detile_shader_{VK_NULL_HANDLE};
        VkPipelineLayout detile_layout_{VK_NULL_HANDLE};
        bool rgb9e5_tried_{false};
        VkShaderEXT rgb9e5_shader_{VK_NULL_HANDLE};
        VkPipelineLayout rgb9e5_layout_{VK_NULL_HANDLE};
        std::mutex staging_mutex_{};
        std::vector<StagingBuffer> staging_free_{};
        VkDeviceSize staging_free_bytes_{0};
        CpuDetilePool cpu_detile_pool_{};
        bool cpu_detile_enabled_{true};
        std::mutex cpu_staging_mutex_{};
        std::condition_variable cpu_staging_cv_{};
        std::vector<CpuStagingBuffer> cpu_staging_free_{};
        StagingBuffer zero_buffer_{}; // zeros for zeroImageLocked(), made on first use
        VkDeviceSize cpu_staging_free_bytes_{0};
        VkDeviceSize cpu_staging_in_flight_{0};
        VkDeviceSize cpu_staging_pool_cap_{256ull << 20};
        VkDeviceSize cpu_staging_in_flight_cap_{512ull << 20};
        std::atomic<uint64_t> cpu_staging_refused_{0}; // waves refused at twice the cap in flight, since the last log
        std::atomic<uint64_t> detiled_levels_{0};
        std::atomic<uint64_t> undetiled_levels_{0};
        std::atomic<uint64_t> unstaged_images_{0}; // images whose upload found no staging memory
        std::atomic<uint64_t> zero_copy_images_{0};
        bool zero_copy_enabled_{false};
        std::atomic<int> pins_{0};
        std::atomic<uint64_t> frame_{1};
        std::atomic<uint64_t> submission_{1};
        std::atomic<uint64_t> reuploads_{0};
        std::atomic<uint64_t> hashed_bytes_{0};
        std::atomic<uint64_t> watch_checks_{0};
        std::atomic<uint64_t> retired_overwritten_{0};
        std::atomic<uint64_t> restaged_images_{0}; // CPU-staged images written again before their submission
        std::atomic<uint64_t> restaged_bytes_{0};
        std::atomic<uint64_t> partial_reloads_{0}; // uploads of only the levels reported writes touched
        std::atomic<uint64_t> gpu_reloads_{0};     // of those, GPU-written images a newer reported write reached
        uint64_t remapped_images_{0}; // images a remap changed pages under, since the upload log (mutex_)
        std::mutex gpu_writes_mutex_{};
        std::vector<std::pair<uint64_t, uint64_t>> gpu_writes_{}; // (va, id) from gpuWrote()
        std::atomic<bool> gpu_writes_pending_{false};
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
        std::unordered_set<VkGuestImage*> overwritten_images_{};
        std::vector<std::unique_ptr<VkGuestImage>> retired_next_frame_{}; // out of the map, not yet marked

        // Residency (balanceResidencyLocked). Queue marks taken at the start of each recent frame: work recorded
        // in earlier frames is behind them, so an image last used before a frame whose marks passed is idle.
        std::deque<std::pair<uint64_t, std::vector<uint64_t>>> frame_marks_{};
        bool usePassedLocked(uint64_t last_used_frame) const;
        bool evictableLocked(const VkGuestImage& img, uint64_t cur_frame) const;
        // Takes `img` out of the map: destroyed now when no submission that used it can be in flight and no bindless
        // heap may view it (`held`), else with the images retired this frame.
        void evictLocked(VkGuestImage* img, bool promote, std::vector<std::pair<uint64_t, uint64_t>>& retired_vas,
                         bool held = false);
        // Drains host blocks mostly free (VkImageSlab::draining): their images are retired, bindless-held ones too,
        // and made again elsewhere by their next use or slot sync.
        void compactHostSlabsLocked(std::vector<std::pair<uint64_t, uint64_t>>& retired_vas, size_t max_retired);
        void finishEvictionsLocked(const std::vector<std::pair<uint64_t, uint64_t>>& retired_vas);
        // Runs every kResidencyUpdateFrames: evicts the least recently used candidates while device-local usage is
        // over the budget less a margin, or promotes host-memory images while there is room.
        void balanceResidencyLocked(uint64_t cur_frame);
        // Before a sampled image goes to host memory for want of budget: evicts candidates noted by the last
        // balance that can be freed at once, until `bytes` fit.
        bool evictForAllocationLocked(VkDeviceSize bytes);
        ReferencedQuery referenced_query_{};
        uint64_t cold_referenced_{0}; // last balance: idle images kept because a bindless heap references them
        uint64_t cold_referenced_bytes_{0};
        std::vector<std::pair<uint64_t, uint64_t>> evict_candidates_{}; // (va, id), least recently used first
        std::unordered_map<uint64_t, uint64_t> evicted_vas_{};             // va -> frame, for reload counts
        ResidencyStats residency_stats_{};
        ResidencyStats residency_log_{};
        uint64_t slabs_kept_{0}; // empty slabs kept for reuse instead of freed since the last log
        void freeImageMemoryLocked(VkDeviceMemory memory, VkDeviceSize device_bytes) noexcept;
        // The image acquire() would return, after replacing the ones at its address it cannot be (touches it).
        VkGuestImage* lookupLocked(const VkImageDesc& want, const VkImageDesc& sanitized, ImageRole role,
                                   ImageRole effective_role, bool rgb9e5_write, uint64_t cur_frame);
        bool slabCarveLocked(const VkMemoryRequirements& req, float prio, bool want_host_overflow,
                             ImageSlabBucket bucket, VkGuestImage& img, bool unlocked);
        // A device-local slab from memory_thread_ for a bucket, if it made one.
        std::unique_ptr<VkImageSlab> takeReadySlabLocked(uint32_t type_bits, ImageSlabBucket bucket);
        // Asks memory_thread_ for a slab when the device-local free space of the bucket runs low.
        void requestSlabLocked(uint32_t type_bits, ImageSlabBucket bucket);
        std::unique_ptr<VkImageSlab> allocateSlab(VkDeviceSize size, uint32_t type_bits, VkDeviceSize alignment,
                                                  float prio, ImageSlabBucket bucket, bool allow_host_overflow);

        // Driver calls that can wait for GPU progress, since the last residency log.
        struct DriverCalls
        {
            std::atomic<uint64_t> count{0};
            std::atomic<uint64_t> ns{0};
            void add(std::chrono::steady_clock::time_point start) noexcept;
            std::pair<uint64_t, double> take() noexcept; // calls, ms
        };
        DriverCalls allocs_locked_{};   // vkAllocateMemory under mutex_
        DriverCalls allocs_unlocked_{}; // without it (bindImage of an unlocked build)
        DriverCalls allocs_ahead_{};    // slabs memory_thread_ allocated ahead of need
        DriverCalls views_locked_{};    // vkCreateImageView under mutex_
        DriverCalls views_unlocked_{};
        DriverCalls frees_{};           // vkFreeMemory on memory_thread_

        // Vulkan objects whose last use completed, destroyed by memory_thread_ off every lock: vkFreeMemory waits
        // for GPU progress for hundreds of ms on NVIDIA near the budget. In order, so an image goes before the slab
        // memory it was bound to.
        struct Trash
        {
            std::vector<VkImageView> views{};
            VkImage image{VK_NULL_HANDLE};
            VkDeviceMemory memory{VK_NULL_HANDLE};
            VkDeviceSize device_bytes{0}; // device-local bytes freeing `memory` gives back
            // Not freed: given this residency priority (setMemoryPriority), in order with the frees.
            VkDeviceMemory reprioritized{VK_NULL_HANDLE};
            float priority{0.0f};
        };
        void trash(Trash t);
        // vkSetDeviceMemoryPriorityEXT, made by memory_thread_: on NVIDIA with VRAM full a change can wait for the
        // driver to move memory, which must not happen under mutex_ or on a translation's thread.
        void setMemoryPriority(VkDeviceMemory memory, float priority);
        void memoryThreadMain();
        std::mutex memory_mutex_{}; // after mutex_ when both are taken
        std::condition_variable memory_cv_{};
        std::vector<Trash> trash_{};
        bool memory_stop_{false};
        struct SlabRequest
        {
            uint32_t type_bits{0};
            ImageSlabBucket bucket{ImageSlabBucket::sampled};
        };
        std::optional<SlabRequest> slab_request_{};
        std::vector<std::unique_ptr<VkImageSlab>> ready_slabs_{};
        std::thread memory_thread_{};
        std::atomic<bool> overwritten_pending_{false};
        uint64_t overwritten_log_count_{0};
        std::chrono::steady_clock::time_point overwritten_log_time_{std::chrono::steady_clock::now()};
        // harvestPoint()'s clock, and its value when the last harvest started (0 = none yet; raised under mutex_).
        std::atomic<uint64_t> harvest_clock_{1};
        std::atomic<uint64_t> harvested_point_{0};
        // WriteTracker::harvest()'s cursor as of the last applied harvest (raised under mutex_).
        std::atomic<uint64_t> harvest_cursor_{0};
        // The point the latest translation started at: what a harvest outside translations needs.
        std::atomic<uint64_t> translation_point_{1};
        std::atomic<uint64_t> harvest_scans_{0};
        std::mutex harvest_mutex_{}; // harvestForTranslation(): one harvest at a time
        std::condition_variable harvest_done_{};
        bool harvest_running_{false};

        enum UploadKind : uint8_t
        {
            upload_new,
            upload_mapping,
            upload_lost,
            upload_producer,
            upload_reported,
            upload_scan,
            upload_rearm,
            upload_own,
            upload_epoch,
            upload_fingerprint,
            upload_stale,
            upload_other,
            upload_kinds,
        };
        struct UploadCount
        {
            uint64_t images{0};
            uint64_t alias_only{0}; // only the aliases of its watch were written
            uint64_t unchanged{0};  // AME_UPLOAD_HASH: the same bytes as the last upload at its address
            uint64_t bytes{0};
        };
        std::array<UploadCount, upload_kinds> upload_counts_{};
        bool upload_hash_{false};
        struct UploadedBytes
        {
            uint64_t size{0};
            uint64_t hash{0};
        };
        std::unordered_map<uint64_t, UploadedBytes> upload_hashes_{}; // AME_UPLOAD_HASH: last upload per address
        struct Reuploads
        {
            uint64_t count{0};
            uint64_t bytes{0};
            uint16_t causes{0};
            uint32_t width{0};
            uint32_t height{0};
        };
        std::unordered_map<uint64_t, Reuploads> reuploads_by_va_{}; // since the last upload log, by image address
        double alloc_ms_{0.0}; // vkAllocateMemory time of the image acquire() is creating
        double track_ms_{0.0};
        double rearm_ms_{0.0};
        double arm_ms_{0.0};
        std::chrono::steady_clock::time_point upload_log_time_{std::chrono::steady_clock::now()};
        // Creates over kSlowCreateMs since the last log (mutex_).
        struct SlowCreates
        {
            uint64_t count{0};
            double ms{0.0};
            // The slowest.
            double max_ms{0.0};
            double max_alloc_ms{0.0};
            VkImageDesc max_desc{};
            VkDeviceSize max_bytes{0};
            bool max_device_local{false};
            bool max_slab{false};
            bool max_unlocked{false};
        };
        SlowCreates slow_creates_{};
    };
} // namespace ame::xbox::d3d12
