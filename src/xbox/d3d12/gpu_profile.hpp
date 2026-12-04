#pragma once

// AME_GPU_PROFILE=<frames> (1 = 600): a GPU timestamp after every translated command that does work, read back once
// its submission has completed, and every <frames> presents a report of where the GPU time went (per program, per
// queue) and of the time spent waiting (GPU idle between submissions, parked memory waits, CPU time to translate,
// submit and present). A diagnostic, off unless set. Timestamps from different queues are compared as one clock.

#include <vulkan/vulkan.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>

namespace ame::shader
{
    struct CompiledSpirv;
    struct CompiledGraphicsStage;
} // namespace ame::shader

namespace ame::xbox::d3d12
{
    class VkBackend;

    bool gpuProfileEnabled() noexcept;

    // How a program was translated, for the report (the first note per code hash is kept).
    void gpuProfileNoteProgram(uint64_t code_hash, const shader::CompiledSpirv& compute);
    void gpuProfileNoteProgram(uint64_t code_hash, VkShaderStageFlagBits stage,
                               const shader::CompiledGraphicsStage& graphics);

    // A timed command: its RecordedCommand::Kind, its programs' code hashes (CS, or VS/MS and PS; 0 = none), its
    // group or vertex/instance counts, and for ExecuteIndirect the guest address of the first argument record and
    // the number of commands.
    struct GpuProfileWork
    {
        uint8_t op{0};
        bool compute{false};
        std::array<uint64_t, 2> programs{};
        std::array<uint32_t, 3> dims{};
        uint64_t indirect_args{0};
        uint32_t indirect_count{0};
        // XboxBvhBuilder.dll kernels: the guest range [lo, hi] their tree and scratch roots span (0 = none). Two of
        // them that overlap in time and memory on different queues are reported as a race.
        std::array<uint64_t, 2> bvh_scratch{};
    };
    constexpr uint8_t kGpuProfileUpload = 0xFF; // GpuProfileWork::op of image uploads and detiles
    // Parts of a build_as (native_rt.cpp), dims = {triangles or instances, structures, 1}; the rest of it (postbuild
    // values, the closing barrier) stays under build_as.
    constexpr uint8_t kGpuProfileAsPasses = 0xFE; // shadow headers and native_as.comp
    constexpr uint8_t kGpuProfileAsBlas = 0xFD;   // vkCmdBuildAccelerationStructuresKHR of the BLASes
    constexpr uint8_t kGpuProfileAsTlas = 0xFC;   // vkCmdBuildAccelerationStructuresKHR of the TLASes

    // The timestamps of one command buffer (a submission or a piece of one).
    struct GpuProfileSegment;
    struct GpuProfileSegmentDeleter
    {
        void operator()(GpuProfileSegment* s) const noexcept;
    };
    using GpuProfileSegmentPtr = std::unique_ptr<GpuProfileSegment, GpuProfileSegmentDeleter>;

    // Null when profiling is off. `queue` is the VkQueueState index.
    GpuProfileSegmentPtr gpuProfileBegin(VkBackend& vk, VkCommandBuffer cb, uint32_t queue);
    // Times the work recorded since the previous mark (or the start of the segment).
    void gpuProfileMark(GpuProfileSegment& s, VkCommandBuffer cb, const GpuProfileWork& work);
    // The last timestamp, recorded before `cb` ends. The returned function, run once the submission has completed,
    // reads the timestamps back and adds them to the report.
    std::function<void()> gpuProfileFinish(GpuProfileSegmentPtr s, VkCommandBuffer cb);

    // Parts of the CPU translation time, reported alongside it (summed over queue threads).
    enum class GpuProfileCpu : uint8_t
    {
        image_lock_wait, // waiting for VkImageCache's lock
        bindless_sync,   // BindlessHeapSystem::syncResourceHeap / syncSamplerHeap
        bindless_idle,   // the syncResourceHeap calls that had nothing to sync (counted in bindless_sync too)
        bindless_make,   // their images and views made with the locks let go (counted in bindless_sync too)
        bindless_wait,   // their waits for other syncs' images and views, or for retiring pool slots (same)
        image_upload,    // VkImageCache::prepareBatch
        harvest,         // VkImageCache::harvestForTranslation, waits for a shared harvest included
        harvest_scan,    // the harvests it ran (WriteTracker::harvest), one call each
        // VkImageCache's lock held, by what took it (ImageLockSite), from lock to unlock.
        image_held_draw,
        image_held_dispatch,
        image_held_copy,    // CopyTextureRegion and the texture blits
        image_held_clear,   // ClearRenderTargetView, ClearDepthStencilView, ClearUnorderedAccessView*
        image_held_frame,   // the per-present upkeep (VkImageCache::nextFrame)
        image_held_harvest, // a harvest's results entered
        image_held_other,
        image_held_long, // the holds of 1 ms or more (counted in their site too)
        // The draws' and dispatches' holds by phase (ImageLockPhase; counted in their site too).
        image_phase_bindless_sync,   // the bindless heap syncs
        image_phase_bindless_upload, // the uploads of the images they found
        image_phase_tables,          // the descriptor tables written (images and views looked up or made)
        image_phase_table_upload,    // the uploads of the images the tables view
        memory_priority, // vkSetDeviceMemoryPriorityEXT
        // An image lookup that missed: the overwritten images noted and the retired ones reaped, under the lock.
        image_miss_upkeep,
        // Parts of the bindless heap syncs (counted in bindless_sync).
        bindless_sampler, // syncSamplerHeap
        bindless_scan,    // the resource syncs' retired slots, imports, guest-write harvest and heap scan
        bindless_stale,   // their stale slots made again
        bindless_entries, // their written heap entries decoded and given slots (images and views made apart)
        bindless_check,   // their images checked for uploads (images and views made, and waits, apart)
        harvest_wait,    // its waits for a harvest another thread ran (counted in harvest too)
        harvest_walk,    // the PAGEMAP_SCAN walks of its harvests (counted in harvest_scan too)
        harvest_apply,   // marking the images its harvests found written, the image cache's lock included
        harvest_empty,   // its harvests that found no written page (counted in harvest_scan too)
        harvest_skip,    // its harvests that walked nothing, no page having faulted since a walk (same)
        harvest_remap,   // its walks that only a mapping change since the last walk called for (calls only)
        harvest_floor,   // translations that needed a harvest after a memory wait passed before them (calls only)
        harvest_restart, // translations that needed a newer harvest for a memory wait passed inside them
        // Parts of the present, reported on their own line.
        present_slot_wait, // VkPresenter::waitSlot: the frame two presents back to complete
        present_acquire,   // vkAcquireNextImageKHR
        present_queue,     // vkQueuePresentKHR
        count,
    };
    void gpuProfileAddCpu(GpuProfileCpu part, std::chrono::nanoseconds cpu);
    // What a harvestForTranslation() scan walked and found.
    struct GpuProfileHarvestScan
    {
        uint64_t bytes{0};       // watched bytes walked
        uint64_t largest_span{0};
        uint64_t dirty_bytes{0}; // written pages found
        uint32_t spans{0};
        uint32_t pieces{0};
        uint32_t dirty_runs{0};
        uint32_t fallbacks{0};   // spans that lost tracking somewhere and were read per watch
        uint32_t pending{0};     // watches the harvest handed out as written (kept reported spans included)
    };
    void gpuProfileAddHarvestScan(const GpuProfileHarvestScan& scan);

    // Events counted for the report, with no time of their own.
    enum class GpuProfileCount : uint8_t
    {
        // Why a resource heap sync was not idle (the first reason resourceSyncIdleLocked found).
        bindless_busy_scan,        // the translation's first sync of the heap (it scans the heap's writes)
        bindless_busy_dirty,       // heap entries written
        bindless_busy_imports,     // host pointer imports to apply, or an import retired
        bindless_busy_stale,       // stale pool slots
        bindless_busy_memory,      // guest memory mapped or unmapped (excluded ranges)
        bindless_busy_writes,      // guest writes not harvested yet
        bindless_busy_starved,     // entries waiting for a free pool slot
        bindless_busy_unready,     // pool slots whose images still need uploads
        bindless_busy_replaced,    // the image cache replaced or retired an image
        bindless_busy_unharvested, // the last harvest failed
        bindless_busy_planes,      // depth/stencil planes to check on this queue
        bindless_busy_unwatched,   // the frame's check of unwatched images
        bindless_busy_making,      // another sync is making images and views
        bindless_entries,          // heap entries decoded
        bindless_new_keys,         // of them, entries that changed slot
        count,
    };
    void gpuProfileCount(GpuProfileCount what, uint64_t n = 1) noexcept;

    // VkImageCache's lock taken (true) or let go (false) by this thread; only while profiling.
    void gpuProfileImageLockHeld(bool held) noexcept;

    // Brackets a vkAcquireNextImageKHR or vkQueuePresentKHR call, so that the submits other threads make meanwhile
    // are counted apart (a driver may hold every queue's submit while one of these waits).
    void gpuProfileWsiCall(bool begin) noexcept;

    // A vkQueueSubmit2 call: what it waited for and how deep its queue was. gpuProfileSubmitBegin() is taken right
    // before the call and handed back with its duration.
    struct GpuProfileSubmit
    {
        uint32_t queue{0};           // VkQueueState index
        uint32_t waits{0};           // semaphore waits
        uint32_t unreached_waits{0}; // timeline waits whose value no queue had reached when submitted
        uint32_t binary_waits{0};    // binary semaphore waits (the swapchain image)
        uint64_t in_flight{0};       // earlier submissions on this queue that had not completed
        uint64_t wsi_begun{0};       // gpuProfileSubmitBegin(): WSI calls begun and ended so far
        uint64_t wsi_ended{0};
    };
    void gpuProfileSubmitBegin(GpuProfileSubmit& s) noexcept;
    void gpuProfileAddSubmit(std::chrono::nanoseconds cpu, const GpuProfileSubmit& s);
    void gpuProfileAddFrameWait(std::chrono::nanoseconds cpu);  // a WaitFrameEventX call
    // A PresentX and the CPU time of its present; logs the report every <frames> presents.
    void gpuProfilePresent(std::chrono::nanoseconds cpu);
} // namespace ame::xbox::d3d12
