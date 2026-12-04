#pragma once

// Vulkan 1.3 device behind d3d12_xs: queues, guest-memory import, descriptor-buffer arenas.

#include "common/config.hpp"
#include "shader/compiler.hpp"
#include "xbox/d3d12/descriptor_audit.hpp"

#include <vulkan/vulkan.h>

#include <atomic>
#include <condition_variable>
#include <array>
#include <chrono>
#include <deque>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ame::xbox::d3d12
{
    struct VkConfig
    {
        // Instance extensions the presentation side needs (HostWindow::vulkanInstanceExtensions()). The
        // instance is created once per device, so they must be known before D3D12XboxCreateDevice.
        std::vector<std::string> instance_extensions{};
        // AME_VK_DEVICE: a physical device index (as logged at startup) or a case-insensitive substring of its name.
        std::string preferred_device{};
        VkValidation validation{VkValidation::off}; // VK_LAYER_KHRONOS_validation (AME_VK_VALIDATION)
        // Presentation surface, created right after the instance so device selection can check present support.
        // Unset (headless) means no surface and no VK_KHR_swapchain.
        std::function<VkSurfaceKHR(VkInstance)> create_surface{};
        std::function<void(VkInstance, VkSurfaceKHR)> destroy_surface{};
        // The surface is not a window (VK_EXT_headless_surface for a capture tool): present on the render device.
        bool offscreen_surface{false};
        // A capture tool is loaded: keep the buffer-device-address and descriptor-buffer capture/replay features,
        // without which RenderDoc cannot replay captures (VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS).
        bool capture_replay{false};
        // VK_KHR_pipeline_executable_properties where the device has it, for tools that read the driver's
        // statistics of a compiled program (bench-shaders --stats: registers, spills).
        bool pipeline_statistics{false};
    };

    // Tracks per-D3D-queue enqueued vs GPU-retired work so queueMarks()/marksPassed() cover CPU-parked queues too.
    struct VkVirtualQueueMark
    {
        std::mutex mutex{};
        uint64_t next_seq{0};
        uint64_t completed_seq{0};
        std::set<uint64_t> done_out_of_order{};

        uint64_t issue()
        {
            std::lock_guard lock(mutex);
            return ++next_seq;
        }

        void complete(uint64_t seq)
        {
            std::lock_guard lock(mutex);
            done_out_of_order.insert(seq);
            while (!done_out_of_order.empty() && *done_out_of_order.begin() == completed_seq + 1)
            {
                completed_seq = *done_out_of_order.begin();
                done_out_of_order.erase(done_out_of_order.begin());
            }
        }

        uint64_t enqueuedNow()
        {
            std::lock_guard lock(mutex);
            return next_seq;
        }

        uint64_t completedNow()
        {
            std::lock_guard lock(mutex);
            return completed_seq;
        }
    };

    struct VkQueueState
    {
        VkQueue queue{VK_NULL_HANDLE};
        uint32_t family{0};
        bool has_graphics{false};
        // Guards the queue, its command pool and `retire`; command buffers are recorded with it held.
        std::mutex submit_mutex{};
        VkCommandPool pool{VK_NULL_HANDLE};
        // Every submission on this queue signals `progress` with the next value; resources used by a submission
        // are released once the counter passes it.
        VkSemaphore progress{VK_NULL_HANDLE};
        std::atomic<uint64_t> last_submitted{0}; // written under submit_mutex, read by other queues' waits
        // Command buffers begun since the last submit (under submit_mutex): their work lands in the next submission,
        // so objects retired meanwhile must outlive it too (VkBackend::queueMarks).
        std::atomic<uint32_t> recording{0};
        // The progress value of the submission in vkQueueSubmit2 now (0: none), until last_submitted holds it
        // (VkBackend::submittedMarks).
        std::atomic<uint64_t> submitting{0};
        // The progress value last read back; after a device loss the semaphore can no longer be queried.
        std::atomic<uint64_t> completed_seen{0};
        std::vector<std::pair<uint64_t, std::function<void()>>> retire{};
        uint32_t index{0}; // in VkBackend::queues_ (its GPU marker slot)
        std::atomic<uint32_t> tenants{0}; // number of D3D12 CommandQueueObj instances sharing this VkQueue
        bool isShared() const noexcept { return tenants.load(std::memory_order_relaxed) > 1u; }
    };

    // A guest address range the GPU can reach: `buffer` covers the imported pages, `offset` is where `va` lands.
    struct VkGpuRange
    {
        VkBuffer buffer{VK_NULL_HANDLE};
        VkDeviceSize offset{0};
        VkDeviceAddress address{0};
        // amdgpu revalidates host-pointer (userptr) imports with write access after any change to their page
        // protection, so GPU use of them reads as CPU writes to platform::WriteTracker.
        bool gpu_use_writes_pages{false};
    };

    struct VkDescriptorSizes
    {
        size_t storage_buffer{0};
        size_t uniform_texel_buffer{0};
        size_t storage_texel_buffer{0};
        size_t sampled_image{0};
        size_t storage_image{0};
        size_t sampler{0};
        VkDeviceSize offset_alignment{1};

        size_t of(VkDescriptorType t) const noexcept
        {
            switch (t)
            {
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: return uniform_texel_buffer;
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: return storage_texel_buffer;
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: return sampled_image;
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: return storage_image;
            case VK_DESCRIPTOR_TYPE_SAMPLER: return sampler;
            default: return storage_buffer;
            }
        }
    };

    // Host-visible slice of a descriptor buffer, valid until the submission that used it retires.
    struct VkDescriptorArena
    {
        VkBuffer buffer{VK_NULL_HANDLE};
        VkDeviceMemory memory{VK_NULL_HANDLE};
        VkDeviceAddress address{0};
        uint8_t* mapped{nullptr};
        VkDeviceSize size{0};
        VkDeviceSize used{0};
        bool data{false}; // a storage buffer for per-draw shader data instead of a descriptor buffer
        // Device-local, unmapped preprocess memory of VK_EXT_device_generated_commands (acquirePreprocessArena).
        bool preprocess{false};
        // AME_DESCRIPTOR_AUDIT: the last submission that reads it (noteArenasSubmitted), null until one.
        const VkQueueState* queue{nullptr};
        uint64_t submitted{0};
    };

    // A physical page behind guest memory: its address in a single host mapping, and the host section (with the
    // page's offset) for drivers that import it as a dma-buf instead.
    struct VkHostPage
    {
        uint64_t host{0};
        intptr_t section{-1};
        uint64_t offset{0};
    };

    // Where a guest address lies, for imports made coarser than the requested range: a MEM_64K_PAGES reservation
    // whose pages are physical pages mapped one by one (`physical`), or a run of committed pages of one allocation.
    struct VkGuestRegion
    {
        uint64_t base{0};
        uint64_t size{0};
        bool physical{false};
    };

    // Process-wide guest import activity (VkBackend::importCounters), for the periodic log and tests.
    struct VkImportCounters
    {
        uint64_t allocations{0};   // vkAllocateMemory of resolve-side imports (backing slabs included)
        uint64_t frees{0};         // vkFreeMemory of them
        uint64_t binds{0};         // VkSparseMemoryBind entries submitted
        uint64_t bind_calls{0};    // vkQueueBindSparse calls
        uint64_t bind_ns{0};       // time in those calls, fence wait included
        uint64_t slabs{0};         // backing slabs imported
        uint64_t views_created{0}; // imports_ insertions
        uint64_t views_retired{0}; // imports_ removals
        uint64_t remap_rebinds{0}; // sparse views rebound by a mapping change (instead of retired)
        uint64_t page_list_hits{0}; // ranges served by an existing import of the same physical pages
    };

    // Memory residency priorities passed to VK_EXT_memory_priority and vkSetDeviceMemoryPriorityEXT so hot targets
    // stay resident in VRAM while cold textures and transient staging buffers page out first.
    namespace memory_priority
    {
        inline constexpr float kTarget = 1.0f;    // render targets, depth-stencil targets, present/swapchain images
        inline constexpr float kCritical = 0.95f; // descriptor/data arenas, overlay resources, GPU markers
        inline constexpr float kTable = 0.9f;     // guest address table
        inline constexpr float kStorage = 0.75f;  // storage images (GPU-written UAV textures)
        inline constexpr float kSampled = 0.5f;   // active sampled textures
        inline constexpr float kCold = 0.15f;     // cold sampled textures (evictable / swappable)
        inline constexpr float kStaging = 0.1f;   // detile staging, readback buffers, overflow allocations
    } // namespace memory_priority

    struct VkMemoryBudget
    {
        VkDeviceSize device_size{0};
        VkDeviceSize device_budget{0};
        VkDeviceSize device_usage{0};
        VkDeviceSize host_size{0};
        VkDeviceSize host_budget{0};
        VkDeviceSize host_usage{0};
        // What allocations may still take from system memory before the system or the process's memory limit
        // refuses it (VkBackend::guard_host_memory_ only; UINT64_MAX otherwise).
        VkDeviceSize host_headroom{~VkDeviceSize{0}};
    };

    struct VkMemoryAllocRequest
    {
        VkMemoryRequirements requirements{};
        VkMemoryPropertyFlags required_flags{0};
        VkMemoryPropertyFlags preferred_flags{0};
        // Avoid these flags on the primary candidate when a matching type without them exists.
        VkMemoryPropertyFlags avoid_flags{0};
        float priority{memory_priority::kSampled};
        // When DEVICE_LOCAL is preferred (not required), spill to non-DEVICE_LOCAL host memory on budget pressure
        // (for non-target priorities) or on VK_ERROR_OUT_OF_DEVICE_MEMORY.
        bool allow_host_overflow{true};
        const void* next{nullptr};
        const char* what{"memory"}; // what it is for, in refusal logs
    };

    struct VkMemoryAllocation
    {
        VkDeviceMemory memory{VK_NULL_HANDLE};
        uint32_t memory_type{0};
        bool device_local{false};
        bool overflowed{false};
    };

    // Host machine tier for shader compile admission defaults, classified from memory limit and logical CPU count.
    enum class MachineTier : uint8_t
    {
        low,         // < 20 GiB or <= 4 threads (e.g. 4c / 16 GB)
        standard,    // 20-47 GiB and >= 6 threads (e.g. 6-8c / 32 GB, or 24 GiB cgroup)
        high,        // 48-79 GiB and >= 12 threads (e.g. 12c / 64 GB)
        workstation, // >= 80 GiB and >= 16 threads (e.g. 16c / 96 GB)
    };
    const char* machineTierName(MachineTier tier) noexcept;
    MachineTier classifyMachineTier(uint64_t memory_bytes, uint32_t hardware_threads) noexcept;

    // Driver compile admission parameters (createShader), chosen from driver + host tier and env overrides.
    struct CompilePolicy
    {
        MachineTier tier{MachineTier::standard};
        uint64_t bytes_per_word{0};  // estimated compiler heap per SPIR-V word
        uint64_t estimate_cap{0};    // upper bound of one compile's estimate
        uint64_t budget{0};          // estimates admitted at once (one compile always runs)
        uint64_t exclusive_bytes{0}; // single compiles >= this wait to run solo (0 = never exclusive)
        uint32_t max_jobs{0};        // max concurrent gated compiles (0 = unlimited)
        uint64_t max_words{0};       // larger modules are not compiled (0 = no limit)
        uint64_t cache_min_words{0}; // smaller modules are compiled from SPIR-V every time (no binary cache)
        uint64_t private_limit{0};   // resident private memory past which no further compile is admitted
    };
    CompilePolicy chooseCompilePolicy(bool nvidia, uint64_t memory_bytes, uint32_t hardware_threads,
                                      std::optional<MachineTier> tier_override = std::nullopt) noexcept;

    // A shader object whose driver compile was handed to the backend's compile pool (VkBackend::compileAsync), so
    // creating a pipeline state does not wait for the driver. The title creates its PSOs on a few threads of its
    // own; the pool uses the machine's.
    class AsyncShader
    {
    public:
        // The shader, VK_NULL_HANDLE when its compile failed. Waits for a compile that is running; one that no
        // worker has picked up yet runs on the calling thread, so a draw never queues behind unrelated compiles.
        // The compile becomes urgent: it is admitted to the driver ahead of the backlog.
        VkShaderEXT get();
        // For destruction: the shader if it exists or is being compiled; a compile that has not started is dropped
        // (`*dropped`), its job never runs.
        VkShaderEXT take(bool* dropped = nullptr);
        // Whether get() returns without waiting.
        bool ready() const noexcept { return ready_.load(std::memory_order_acquire); }
        // get() without its guest time pause and log: for threads that do not hold up the title.
        VkShaderEXT wait(bool urgent);

    private:
        friend class VkBackend;
        enum class State : uint8_t
        {
            queued,
            running,
            done,
        };
        std::mutex mutex_{};
        std::condition_variable cv_{};
        State state_{State::queued};
        std::atomic<bool> ready_{false};
        std::atomic<bool> prioritized_{false};
        // Needed by recorded or executing work (get(), VkBackend::prioritizeCompile): the admission gate lets urgent
        // compiles in before any backlog compile, and re-reads this while the compile waits there.
        std::atomic<bool> urgent_{false};
        VkShaderEXT shader_{VK_NULL_HANDLE};
        std::function<VkShaderEXT()> job_{};
    };

    // What a device offers the shader translator (VkBackend::create derives it). The offline dev tools translate
    // with the presets, so they compile what the title compiles on that GPU.
    struct ShaderTargetFacts
    {
        bool gather_bias_lod_amd{false};
        bool atomic_float32_min_max{false};
        bool atomic_float64_min_max{false};
        bool image_int64_atomics{false};
        bool subgroup64{false};
        bool texel_buffers{false};
        bool maximal_reconvergence{false};
        bool ray_query{false};
        bool narrow_stores{false};
        bool ssbo_offset_entries{false}; // minStorageBufferOffsetAlignment above 4
        bool keep_address_selects{false}; // RADV (shader::TargetFeatures::keep_address_selects)

        static constexpr ShaderTargetFacts nvidia() noexcept
        {
            ShaderTargetFacts t{};
            t.maximal_reconvergence = true;
            t.narrow_stores = true;
            t.ssbo_offset_entries = true;
            t.image_int64_atomics = true;
            return t;
        }

        static constexpr ShaderTargetFacts radv() noexcept
        {
            ShaderTargetFacts t{};
            t.gather_bias_lod_amd = true;
            t.atomic_float32_min_max = true;
            t.atomic_float64_min_max = true;
            t.image_int64_atomics = true;
            t.subgroup64 = true;
            t.texel_buffers = true;
            t.maximal_reconvergence = true;
            t.narrow_stores = true;
            t.keep_address_selects = true;
            return t;
        }
    };

    inline shader::TargetFeatures shaderFeaturesFor(const ShaderTargetFacts& t) noexcept
    {
        shader::TargetFeatures f{};
        f.gather_bias_lod_amd = t.gather_bias_lod_amd;
        f.atomic_float32_min_max = t.atomic_float32_min_max;
        f.atomic_float64_min_max = t.atomic_float64_min_max;
        f.image_int64_atomics = t.image_int64_atomics;
        f.subgroup64 = t.subgroup64;
        f.texel_buffers = t.texel_buffers;
        f.per_thread_wave_ops = true;
        f.maximal_reconvergence = t.maximal_reconvergence;
        f.rt_native = t.ray_query;
        f.narrow_stores = t.narrow_stores;
        f.ssbo_offset_entries = t.ssbo_offset_entries;
        f.keep_address_selects = t.keep_address_selects;
        return f;
    }

    class VkBackend
    {
      public:
        static std::unique_ptr<VkBackend> create(const VkConfig& config, std::string* error = nullptr);
        ~VkBackend();

        VkBackend(const VkBackend&) = delete;
        VkBackend& operator=(const VkBackend&) = delete;

        VkInstance instance() const noexcept { return instance_; }
        VkPhysicalDevice physicalDevice() const noexcept { return physical_; }
        VkDevice device() const noexcept { return device_; }
        const std::string& deviceName() const noexcept { return device_name_; }
        uint32_t vendorId() const noexcept { return vendor_id_; }
        const VkDescriptorSizes& descriptorSizes() const noexcept { return desc_sizes_; }
        bool supportsSubgroupSize(uint32_t size) const noexcept;
        // Stages that accept requiredSubgroupSize (RADV: not the vertex stage).
        VkShaderStageFlags subgroupSizeStages() const noexcept { return subgroup_size_stages_; }
        // Descriptor memory outside the backend's arenas (the bindless pools) for the device fault report, which
        // looks for the descriptor whose buffer address a faulting read falls behind. `source` calls its argument
        // once per mapped region.
        using FaultScanVisitor = std::function<void(const char* name, const uint8_t* mapped, size_t size)>;
        void setFaultScanSource(std::function<void(const FaultScanVisitor&)> source)
        {
            fault_scan_source_ = std::move(source);
        }
        // Queues `job` (a createShader call with everything it needs captured) on the compile pool.
        std::shared_ptr<AsyncShader> compileAsync(std::function<VkShaderEXT()> job);
        // Moves a compile that is still queued to the front: the title has bound a pipeline that needs it.
        void prioritizeCompile(const std::shared_ptr<AsyncShader>& shader);
        bool nullDescriptors() const noexcept { return null_descriptor_; }
        // Whether `f` (a core format) can back a uniform / storage texel buffer on this device.
        bool texelBufferFormat(VkFormat f, bool storage) const noexcept
        {
            const auto i = static_cast<size_t>(f);
            return i < texel_formats_.size() && (texel_formats_[i] & (storage ? 2u : 1u)) != 0;
        }
        // The surface from VkConfig::create_surface (null when headless) and whether this device can present to it.
        VkSurfaceKHR surface() const noexcept { return surface_; }
        bool canPresent() const noexcept { return can_present_; }
        bool offscreenSurface() const noexcept { return offscreen_surface_; }
        // VK_EXT_swapchain_colorspace on the instance (HDR surface formats) and VK_EXT_hdr_metadata on this device.
        bool swapchainColorspace() const noexcept { return swapchain_colorspace_; }
        bool hdrMetadata() const noexcept { return hdr_metadata_; }
        uint32_t hostPointerAlignment() const noexcept { return static_cast<uint32_t>(host_pointer_alignment_); }
        // AME_GPU_MARKERS=1 (VK_AMD_buffer_marker): command translation writes a marker after each command, so a
        // submission that never completes names the last command the GPU finished.
        bool gpuMarkers() const noexcept { return marker_memory_ != VK_NULL_HANDLE; }
        // VK_AMD_buffer_marker: writes `value` at `buffer`+`offset` once all preceding commands have completed
        // `stage` (TOP_OF_PIPE: when the command is reached), inside or outside a rendering scope. False without the
        // extension.
        bool writeBufferMarker2(VkCommandBuffer cb, VkPipelineStageFlags2 stage, VkBuffer buffer, VkDeviceSize offset,
                                uint32_t value) const;
        // AME_VK_ADDRESS_REPORT: the driver does not report image bindings, so image memory is allocated with a
        // capture-replay address and recorded here (bind = false on free) for the fault report.
        bool recordsImageAddresses() const noexcept { return image_addresses_; }
        // Warnings and errors the validation layer reported (AME_VK_VALIDATION=threads only).
        uint64_t validationMessages() const noexcept { return validation_messages_.load(std::memory_order_relaxed); }
        // Why the image cache let go of an image (VkGuestImage::retired_by), for the fault report.
        enum class ImageRetireCause : uint8_t
        {
            none,           // destroyed with the cache, or never published
            replaced,       // an acquire at its VA needed another image
            overwritten,    // its guest memory was written (retireOverwrittenLocked)
            evicted,        // idle over the VRAM budget (balanceResidencyLocked)
            for_allocation, // idle, for a new image's memory (evictForAllocationLocked)
            promoted,       // in host memory, recreated device-local
            compacted,      // in a mostly free host block, recreated elsewhere so the block can go
            forgotten,      // its guest memory was freed or decommitted (VkImageCache::forget)
            remapped,       // a zero-copy image whose guest pages were remapped
        };
        static const char* retireCauseName(ImageRetireCause cause) noexcept;
        // The guest texture behind an image binding, for the fault report.
        struct ImageBindingNote
        {
            uint64_t guest_va{0};
            uint64_t image_id{0}; // VkGuestImage::id
            uint32_t width{0};
            uint32_t height{0};
            uint32_t mips{0};
            VkFormat format{VK_FORMAT_UNDEFINED};
            ImageRetireCause retired_by{ImageRetireCause::none}; // on unbinding
            bool destroyed_at_once{false}; // destroyed when retired, not after queue marks passed
            // A depth/stencil plane of the image (VkGuestImage::plane_index), whose own binding this is; 0xFF for
            // the image's.
            uint8_t plane{0xFF};
        };
        void noteBinding(uint64_t base, uint64_t size, VkObjectType type, uint64_t handle, bool bind,
                         const ImageBindingNote* image = nullptr);
        // AME_VK_ADDRESS_REPORT: the descriptor bytes of a view of guest image `image_id`, noted as the view is
        // destroyed. The fault report looks for them in the descriptor arenas and (through the fault image source)
        // the bindless pools: descriptor memory that still names a destroyed view (on NVIDIA a texture header
        // index whose header still points at the freed image) is what a shader read the freed image through.
        void noteDestroyedView(uint64_t image_id, VkDescriptorType type, std::span<const uint8_t> descriptor);
        // AME_DESCRIPTOR_AUDIT (null when off).
        DescriptorAudit* descriptorAudit() const noexcept { return descriptor_audit_.get(); }
        // AME_DESCRIPTOR_AUDIT: the descriptor arenas in use, searched for descriptors of destroyed views (by the
        // fault report; too slow to run while frames record). Returns the stale descriptors found.
        size_t auditArenas();
        // AME_DESCRIPTOR_AUDIT: `arenas` are read by submission `value` on `q` (destroy-time reports name it).
        void noteArenasSubmitted(std::span<VkDescriptorArena* const> arenas, const VkQueueState& q, uint64_t value);
        std::string describeArena(const uint8_t* base);
        struct DestroyedView
        {
            uint64_t image_id{0};
            VkDescriptorType type{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE};
            uint8_t size{0};
            std::array<uint8_t, 64> bytes{};
        };
        std::vector<DestroyedView> destroyedViews(uint64_t image_id);
        // Called by the fault report for each guest image whose binding (live, unbound, or the one an address runs
        // past) holds a faulting address, with neither the binding nor the import lock held: names the descriptors
        // that may still view it.
        void setFaultImageSource(std::function<void(uint64_t image_id, uint64_t guest_va)> source)
        {
            fault_image_source_ = std::move(source);
        }
        // Draws and dispatches per submission before a translated ExecuteCommandLists is cut into another
        // submission (0 = never). The kernel resets a GPU job that runs past its timeout (amdgpu: 10 s), and an
        // integrated GPU can take seconds for one of the title's frames at 4K. AME_SUBMIT_SPLIT=<n> overrides
        // the default (16 on integrated GPUs, else 0).
        uint32_t submitSplitDraws() const noexcept { return submit_split_draws_; }
        void writeMarker(VkCommandBuffer cb, const VkQueueState& queue, uint32_t value) const;
        uint32_t readMarker(const VkQueueState& queue) const noexcept;
        // With GPU markers: copies the first 16 bytes at `src`+`offset` (an ExecuteIndirect argument record) into a
        // ring slot of the marker buffer. Outside a rendering scope. Returns the slot + 1, or 0 when markers are off.
        uint32_t snapshotIndirect(VkCommandBuffer cb, VkBuffer src, VkDeviceSize offset);
        // The record in a snapshot slot, or nullopt while it still holds kIndirectSnapshotUnread (the copy has not
        // run: the slot is reused around the ring, so without the fill it would show an older command's record).
        std::optional<std::array<uint32_t, 4>> indirectSnapshot(uint32_t slot) const noexcept;
        static constexpr uint32_t kIndirectSnapshotUnread = 0xDEADF00Du;
        // The universal (graphics + compute) queue; presentation blits and presents run there.
        VkQueueState& universalQueue() noexcept { return *queues_[0]; }
        // The device's minStorageBufferOffsetAlignment, at least 4, raised by AME_VK_MIN_SSBO_ALIGN.
        VkDeviceSize minStorageBufferAlignment() const noexcept { return min_ssbo_alignment_; }
        VkDeviceSize maxStorageBufferRange() const noexcept { return max_ssbo_range_; }
        bool meshShaders() const noexcept { return mesh_shaders_; }
        // VkPhysicalDeviceMeshShaderPropertiesEXT::maxMeshWorkGroupCount and maxMeshWorkGroupTotalCount.
        const std::array<uint32_t, 3>& maxMeshWorkGroupCount() const noexcept { return max_mesh_groups_; }
        uint32_t maxMeshWorkGroupTotalCount() const noexcept { return max_mesh_group_total_; }
        const std::array<uint32_t, 3>& maxComputeWorkGroupCount() const noexcept { return max_compute_groups_; }
        // VK_EXT_device_generated_commands with every stage the translation binds as shader objects: ExecuteIndirect
        // signatures that change state per command run as generated commands.
        bool generatedCommands() const noexcept { return generated_commands_; }
        const VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT& generatedCommandsProperties() const noexcept
        {
            return dgc_props_;
        }
        bool geometryShaders() const noexcept { return geometry_shaders_; }
        bool occlusionQueryPrecise() const noexcept { return occlusion_query_precise_; }
        bool pipelineStatisticsQuery() const noexcept { return pipeline_statistics_query_; }
        bool conditionalRendering() const noexcept { return conditional_rendering_; }
        bool storageImageWriteWithoutFormat() const noexcept { return storage_image_write_without_format_; }
        // Native acceleration structures and ray queries (AME_RT_NATIVE=1 on a device that has them).
        bool rayQuery() const noexcept { return ray_query_; }
        VkDeviceSize accelerationStructureScratchAlignment() const noexcept { return as_scratch_alignment_; }
        // Optional SPIR-V features the shader translator may use on this device.
        shader::TargetFeatures shaderFeatures() const noexcept
        {
            ShaderTargetFacts t{};
            t.gather_bias_lod_amd = gather_bias_lod_amd_;
            t.atomic_float32_min_max = atomic_float32_min_max_;
            t.atomic_float64_min_max = atomic_float64_min_max_;
            t.image_int64_atomics = image_int64_atomics_;
            t.subgroup64 = !force_subgroup32_ && supportsSubgroupSize(64) &&
                           (subgroup_size_stages_ & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
            t.texel_buffers = texel_buffers_;
            t.maximal_reconvergence = maximal_reconvergence_;
            t.ray_query = ray_query_;
            t.narrow_stores = narrow_stores_;
            t.ssbo_offset_entries = min_ssbo_alignment_ > 4u;
            t.keep_address_selects = radv_;
            return shaderFeaturesFor(t);
        }
        // RADV: fragment shaders must not read gl_HelperInvocation up front (GraphicsPipeline.cpp).
        bool helperInvocationWorkaround() const noexcept { return radv_; }
        bool isIntegratedGpu() const noexcept { return integrated_gpu_; }
        bool isRadv() const noexcept { return radv_; }
        bool imageDrmFormatModifier() const noexcept { return drm_format_modifier_; }
        // Chooses the external memory handle type and base alignment granule for zero-copy guest image import.
        bool chooseImageImportHandle(uint64_t va, VkDeviceSize size,
                                     VkExternalMemoryHandleTypeFlagBits& handle_type,
                                     VkDeviceSize& base_granule) const;
        // Imports guest memory at [base_va, base_va + alloc_size) (aligned to base_granule) for a dedicated VkImage.
        VkDeviceMemory importImageMemory(uint64_t base_va, VkDeviceSize alloc_size, uint32_t type_bits,
                                         VkImage dedicated_image, VkExternalMemoryHandleTypeFlagBits handle_type);
        // The per-device shader cache directory (empty when disabled); the binary cache keeps its files here.
        const std::filesystem::path& shaderCacheDir() const noexcept { return shader_cache_dir_; }
        bool depthClipControl() const noexcept { return depth_clip_; }
        bool customBorderColor() const noexcept { return custom_border_color_; }
        float timestampPeriodNs() const noexcept { return timestamp_period_ns_; }
        const VkPhysicalDeviceMemoryProperties& memoryProperties() const noexcept { return mem_props_; }
        bool memoryBudget() const noexcept { return memory_budget_; }
        bool memoryPriority() const noexcept { return memory_priority_; }
        bool pageableDeviceLocalMemory() const noexcept { return pageable_memory_; }
        VkMemoryBudget queryMemoryBudget(bool refresh = false) const;
        // Caps the reported device-local budget (nullopt restores the driver's budget); used by AME_VRAM_BUDGET_MIB
        // and tests to exercise host-memory overflow without exhausting physical VRAM.
        void setDeviceBudgetCap(std::optional<VkDeviceSize> bytes) noexcept;
        // Device-local memory handed to a thread that frees it later: queryMemoryBudget() counts it as free from
        // noteFreeing() on, so allocations meanwhile do not go to host memory for want of it.
        void noteFreeing(VkDeviceSize bytes) noexcept;
        void noteFreed(VkDeviceSize bytes) noexcept;
        uint64_t overflowAllocations() const noexcept { return overflow_allocs_.load(std::memory_order_relaxed); }
        uint64_t overflowBytes() const noexcept { return overflow_bytes_.load(std::memory_order_relaxed); }

        // A queue for a D3D12 command list type. D3D12 queues get distinct VkQueues while the device has them,
        // so cross-queue fence waits cannot deadlock behind each other.
        VkQueueState& acquireQueue(uint32_t command_list_type);

        // Makes [va, va + size) GPU-visible (importing the page-aligned span on first use) and returns where it is.
        std::optional<VkGpuRange> resolve(uint64_t va, uint64_t size);
        // Makes the mapped parts of [va, va + size) reachable through the address table, without page lists:
        // physical pages become entries straight into the backing slabs (rewritten, never retired, when their
        // mapping changes; unmapped ones lose theirs), and committed memory gets the kHostWindow windows descriptor
        // resolves use, so the two share imports. Returns the ranges that could not be covered.
        std::vector<std::pair<uint64_t, uint64_t>> cover(uint64_t va, uint64_t size);
        // The guest VA -> device address table over the current imports (shader::address_table_layout), which
        // programs with raw global addresses read. It is rebuilt when the imports change; a replaced table stays
        // valid for the work submitted before, like a forgotten import.
        std::optional<VkGpuRange> addressTable(VkDeviceSize* size = nullptr);
        // AME_BVH_CHECK: whether the newest address table has one entry covering [va, va + bytes).
        bool addressTableCovers(uint64_t va, uint64_t bytes);
        // Bumped whenever the set of imports changes (and with it the address table).
        uint64_t importGeneration();
        // Bumped only when an existing import is retired or replaced (never on a brand-new insertion).
        uint64_t importRetireGeneration() const noexcept
        {
            return import_retire_generation_.load(std::memory_order_acquire);
        }
        // Appends guest VA ranges [base, size) of imports retired since `last_gen` and writes the current generation
        // to `cur_gen`. Returns false if the ring overflowed and callers must do a full buffer-slot check.
        bool retiredImportRangesSince(uint64_t last_gen, uint64_t& cur_gen,
                                      std::vector<std::pair<uint64_t, uint64_t>>& out);
        // Returns the live GPU device address covering [va, va + size) if already imported; never imports.
        std::optional<VkDeviceAddress> lookupImportedAddress(uint64_t va, uint64_t size);
        // Returns the remaining bytes inside an already-imported range covering `va` (0 if not imported).
        uint64_t importedTailAt(uint64_t va);
        // True on RADV when [va, va + size) is or would be imported via amdgpu userptr (HOST_ALLOCATION_BIT_EXT),
        // where arming uffd_wp triggers synchronous amdgpu_mn_invalidate_node() GPU waits during PAGEMAP_SCAN.
        bool usesHostPointerForRange(uint64_t va, uint64_t size);
        // Live import diagnostics (for tests and memory residency telemetry).
        size_t liveImportCount();
        uint64_t liveImportBytes();
        // Drops imports overlapping [va, va + size); call before guest memory is freed. Later resolves import the
        // pages anew; the old imports are destroyed once the work submitted so far has completed. `contained` keeps
        // what also covers memory outside the range (coarse windows) and views that follow page mappings.
        enum class Forget : uint8_t
        {
            all,
            contained,
        };
        void forget(uint64_t va, uint64_t size, Forget mode = Forget::all);
        // The physical page mappings of these ranges changed: sparse views over them are rebound (one bind call for
        // all ranges), other imports over them are dropped as by forget().
        void remapped(std::span<const std::pair<uint64_t, uint64_t>> ranges);
        static VkImportCounters importCounters() noexcept;
        // The sparse binding queue (VK_NULL_HANDLE without one); only for tests that measure binds themselves.
        VkQueue sparseQueue() const noexcept { return sparse_queue_; }
        // Bytes of physical backing imported at once (AME_VK_SLAB_MIB).
        uint64_t backingSlabBytes() const noexcept { return slab_bytes_; }

        // Host addresses showing the same physical pages as the 64 KiB pages of [va, va + pages * 64 KiB), each inside
        // one host mapping (xmem's per-chunk views). Ranges remapped page by page are imported through it.
        using PageSource = std::function<bool(uint64_t va, size_t pages, VkHostPage* host_pages)>;
        void setPageSource(PageSource source) { page_source_ = std::move(source); }
        using RegionSource = std::function<bool(uint64_t va, VkGuestRegion& out)>;
        void setRegionSource(RegionSource source) { region_source_ = std::move(source); }
        // Called before a backing slab is imported: from then on the GPU holds those host pages for good.
        using BackingPinHook = std::function<void(uint64_t host, uint64_t size)>;
        void setBackingPinHook(BackingPinHook hook) { backing_pin_hook_ = std::move(hook); }
        // Called outside import_mutex_ whenever RADV creates a new amdgpu userptr (HOST_ALLOCATION_BIT_EXT) import
        // over [va, va + size), so uffd_wp watchers can detach before hmm_range_fault ping-pongs with write-protect.
        using HostImportHook = std::function<void(uint64_t va, uint64_t size)>;
        void setHostImportHook(HostImportHook hook) { host_import_hook_ = std::move(hook); }
        // Called under the import lock (so it may only take leaf locks) for every retired host-pointer import of
        // committed, non-physical memory: an address-table coverage hole until something covers the range again.
        using RetireHook = std::function<void(uint64_t va, uint64_t size)>;
        void setRetireHook(RetireHook hook) { retire_hook_ = std::move(hook); }
        // The physical page at `host` was freed: its import goes once the work submitted so far completes.
        void releaseHostPage(uint64_t host);

        VkDescriptorArena* acquireArena(VkDeviceSize min_size, bool data = false);
        // Generated-commands preprocess memory of at least `min_size` bytes in a type of `memory_type_bits`.
        VkDescriptorArena* acquirePreprocessArena(VkDeviceSize min_size, uint32_t memory_type_bits);
        void releaseArena(VkDescriptorArena* arena);

        // Submits `cmds` waiting on/signalling the given timeline values and returns the queue progress value.
        // `on_retire` runs once the submission completes. Requires queue.submit_mutex.
        uint64_t submit(VkQueueState& queue, std::span<const VkCommandBuffer> cmds,
                        std::span<const std::pair<VkSemaphore, uint64_t>> waits,
                        std::span<const std::pair<VkSemaphore, uint64_t>> signals, std::function<void()> on_retire);
        void collect(VkQueueState& queue); // requires queue.submit_mutex
        // A submission or wait returned VK_ERROR_DEVICE_LOST. Sticky: D3D12 then reports the device as removed
        // (fences complete at UINT64_MAX, GetDeviceRemovedReason fails). `on_lost` runs once, on the first loss.
        bool deviceLost() const noexcept { return lost_.load(std::memory_order_acquire); }
        void setLostHook(std::function<void()> on_lost) { lost_hook_ = std::move(on_lost); }
        void waitIdle();
        // Waits until `queue` has finished the work submitted to it so far (no external synchronization needed).
        bool waitSubmitted(VkQueueState& queue, uint64_t timeout_ns);
        bool waitValue(VkQueueState& queue, uint64_t value, uint64_t timeout_ns);
        bool waitSemaphores(std::span<const std::pair<VkSemaphore, uint64_t>> waits, uint64_t timeout_ns);
        // For a queue whose work has not completed for a long time: some drivers (NVIDIA) report a GPU fault only to
        // the next submission, so an empty one asks. True when the device is lost.
        bool probeDeviceLost(VkQueueState& queue);

        // Per-queue submission counters now (one more for a queue that is recording a command buffer, which may
        // already reference the object), plus per-D3D-queue virtual-queue marks covering CPU-parked work: objects
        // retired while work is parked, recording, or in flight are destroyed once marksPassed() holds.
        std::vector<uint64_t> queueMarks() const;
        // Per-queue submission counters now, nothing else: for what only work already submitted can reach, such as a
        // bindless pool slot, which work reads through the heaps' host-visible indirection when it runs (work recorded
        // or parked later reads what the indirection leads to then). marksPassed() takes them.
        void submittedMarks(std::vector<uint64_t>& marks) const;
        std::shared_ptr<VkVirtualQueueMark> registerVirtualQueue();
        // Resources every queue family uses: concurrent sharing over the queues' families, since nothing transfers
        // queue family ownership (the pointer stays valid for the device's lifetime).
        void setSharing(VkSharingMode& mode, uint32_t& count, const uint32_t*& families) const noexcept;
        // The sum of every queue's submitted and completed submissions: it stops moving only while nothing is
        // submitted and the GPU is idle or hung.
        uint64_t workCounter() const;
        // True while any queue is actively recording/translating commands into a command buffer.
        bool anyRecording() const noexcept;
        bool marksPassed(const std::vector<uint64_t>& marks) const;
        // Defers Vulkan object destruction until every queue passes its current marks (W5: Release must never wait).
        void retireAfterQueues(std::function<void()> destroy);
        void reapDeferred();
        // Returns (progress_semaphore, done + 1) for every VkQueue with in-flight work, for WAIT_ANY completion waking.
        std::vector<std::pair<VkSemaphore, uint64_t>> pendingQueueNextValues() const;
        // Collects retired per-queue and device resources across idle queues (R8).
        void reapCompletedQueues();

        VkSemaphore createTimeline(uint64_t initial);
        std::optional<uint32_t> findMemoryType(uint32_t bits, VkMemoryPropertyFlags flags,
                                               VkMemoryPropertyFlags avoid = 0) const;
        // Allocates device memory with VK_EXT_memory_priority tagging, budget-aware placement, and automatic
        // fallback to non-DEVICE_LOCAL host memory when VRAM is full.
        VkMemoryAllocation allocateMemory(const VkMemoryAllocRequest& req);
        // vkAllocateMemory and vkFreeMemory on this device. Every allocation and free of its memory goes through
        // them: on NVIDIA they take one lock (see serialize_memory_ops_).
        VkResult allocateDeviceMemory(const VkMemoryAllocateInfo& info, VkDeviceMemory* out,
                                      const char* what = nullptr);
        void freeMemory(VkDeviceMemory memory) noexcept;
        // Updates a live allocation's residency priority when VK_EXT_pageable_device_local_memory is enabled.
        void setMemoryPriority(VkDeviceMemory memory, float priority) const noexcept;

        // Require queue.submit_mutex. discardCommands frees a command buffer that was begun but never submitted.
        VkCommandBuffer beginCommands(VkQueueState& queue);
        void freeCommands(VkQueueState& queue, VkCommandBuffer cmd);
        void discardCommands(VkQueueState& queue, VkCommandBuffer cmd);

        // Compiles one shader object. A driver compile of a large translated program takes hundreds of MiB of host
        // heap (RADV: about 0.5 KiB per SPIR-V word), and titles create PSOs from many threads at once, so large
        // compiles are admitted against a host-memory budget and the heap they used is returned to the OS afterwards.
        // Dispatch-loop modules too big for the driver (`dispatchBlocks` x SPIR-V words, see the .cpp; structured
        // modules pass 0) are refused with VK_ERROR_OUT_OF_HOST_MEMORY instead of compiled.
        VkResult createShader(const VkShaderCreateInfoEXT& info, uint32_t dispatch_blocks, VkShaderEXT* out);
        void destroyShader(VkShaderEXT shader);

        PFN_vkCreateShadersEXT vkCreateShadersEXT{nullptr};
        PFN_vkDestroyShaderEXT vkDestroyShaderEXT{nullptr};
        PFN_vkGetShaderBinaryDataEXT vkGetShaderBinaryDataEXT{nullptr};
        PFN_vkCmdBindShadersEXT vkCmdBindShadersEXT{nullptr};
        PFN_vkGetDescriptorSetLayoutSizeEXT vkGetDescriptorSetLayoutSizeEXT{nullptr};
        PFN_vkGetDescriptorSetLayoutBindingOffsetEXT vkGetDescriptorSetLayoutBindingOffsetEXT{nullptr};
        PFN_vkGetDescriptorEXT vkGetDescriptorEXT{nullptr};
        PFN_vkCmdBindDescriptorBuffersEXT vkCmdBindDescriptorBuffersEXT{nullptr};
        PFN_vkCmdSetDescriptorBufferOffsetsEXT vkCmdSetDescriptorBufferOffsetsEXT{nullptr};
        PFN_vkGetMemoryHostPointerPropertiesEXT vkGetMemoryHostPointerPropertiesEXT{nullptr};
        PFN_vkGetMemoryFdPropertiesKHR vkGetMemoryFdPropertiesKHR{nullptr};
        // Shader-object dynamic state (VK_EXT_shader_object exposes them without the separate extensions).
        PFN_vkCmdSetVertexInputEXT vkCmdSetVertexInputEXT{nullptr};
        PFN_vkCmdSetPolygonModeEXT vkCmdSetPolygonModeEXT{nullptr};
        PFN_vkCmdSetRasterizationSamplesEXT vkCmdSetRasterizationSamplesEXT{nullptr};
        PFN_vkCmdSetSampleMaskEXT vkCmdSetSampleMaskEXT{nullptr};
        PFN_vkCmdSetAlphaToCoverageEnableEXT vkCmdSetAlphaToCoverageEnableEXT{nullptr};
        PFN_vkCmdSetAlphaToOneEnableEXT vkCmdSetAlphaToOneEnableEXT{nullptr};
        PFN_vkCmdSetLogicOpEnableEXT vkCmdSetLogicOpEnableEXT{nullptr};
        PFN_vkCmdSetColorBlendEnableEXT vkCmdSetColorBlendEnableEXT{nullptr};
        PFN_vkCmdSetColorBlendEquationEXT vkCmdSetColorBlendEquationEXT{nullptr};
        PFN_vkCmdSetColorWriteMaskEXT vkCmdSetColorWriteMaskEXT{nullptr};
        PFN_vkCmdSetDepthClampEnableEXT vkCmdSetDepthClampEnableEXT{nullptr};
        PFN_vkCmdSetDepthClipEnableEXT vkCmdSetDepthClipEnableEXT{nullptr};
        PFN_vkCmdSetTessellationDomainOriginEXT vkCmdSetTessellationDomainOriginEXT{nullptr};
        PFN_vkCmdDrawMeshTasksEXT vkCmdDrawMeshTasksEXT{nullptr};
        PFN_vkCmdBeginConditionalRenderingEXT vkCmdBeginConditionalRenderingEXT{nullptr};
        PFN_vkCmdEndConditionalRenderingEXT vkCmdEndConditionalRenderingEXT{nullptr};
        PFN_vkCmdDrawMeshTasksIndirectEXT vkCmdDrawMeshTasksIndirectEXT{nullptr};
        PFN_vkCmdDrawMeshTasksIndirectCountEXT vkCmdDrawMeshTasksIndirectCountEXT{nullptr};
        PFN_vkSetDeviceMemoryPriorityEXT vkSetDeviceMemoryPriorityEXT{nullptr};
        PFN_vkGetGeneratedCommandsMemoryRequirementsEXT vkGetGeneratedCommandsMemoryRequirementsEXT{nullptr};
        PFN_vkCmdExecuteGeneratedCommandsEXT vkCmdExecuteGeneratedCommandsEXT{nullptr};
        PFN_vkCreateIndirectCommandsLayoutEXT vkCreateIndirectCommandsLayoutEXT{nullptr};
        PFN_vkDestroyIndirectCommandsLayoutEXT vkDestroyIndirectCommandsLayoutEXT{nullptr};
        // VK_KHR_acceleration_structure, loaded when rayQuery() holds (AME_RT_NATIVE=1).
        PFN_vkCreateAccelerationStructureKHR vkCreateAccelerationStructureKHR{nullptr};
        PFN_vkDestroyAccelerationStructureKHR vkDestroyAccelerationStructureKHR{nullptr};
        PFN_vkGetAccelerationStructureBuildSizesKHR vkGetAccelerationStructureBuildSizesKHR{nullptr};
        PFN_vkGetAccelerationStructureDeviceAddressKHR vkGetAccelerationStructureDeviceAddressKHR{nullptr};
        PFN_vkCmdBuildAccelerationStructuresKHR vkCmdBuildAccelerationStructuresKHR{nullptr};
        PFN_vkCmdCopyAccelerationStructureKHR vkCmdCopyAccelerationStructureKHR{nullptr};

      private:
        VkBackend() = default;

        enum class ImportKind : uint8_t
        {
            host_pointer,
            dma_buf,
            sparse,   // a sparse buffer whose pages are bound into backing slabs, rebound when the guest remaps
            internal, // the address table
            slab_view, // physically contiguous pages: a window of a slab's buffer (owns nothing)
        };

        // A host-pointer import of physical pages in one order (where sparse buffers cannot bind imported memory:
        // NVIDIA's take only device-local types), shared by every range showing those pages in that order (the
        // title maps texture pages at a CPU and a GPU window) and kept a while after its last range is remapped,
        // in case the pages come back.
        struct VkPageList
        {
            VkBuffer buffer{VK_NULL_HANDLE};
            VkDeviceMemory memory{VK_NULL_HANDLE};
            VkDeviceAddress address{0};
            uint64_t size{0};
            uint64_t hash{0};
            uint64_t last_use{0};
            std::vector<uint64_t> pages{}; // host views, in range order
        };

        struct VkImport
        {
            uint64_t base{0};
            uint64_t size{0};
            VkDeviceMemory memory{VK_NULL_HANDLE};
            VkBuffer buffer{VK_NULL_HANDLE};
            VkDeviceSize buffer_offset{0}; // of `base` in `buffer` (slab views)
            VkDeviceAddress address{0};
            ImportKind kind{ImportKind::host_pointer};
            bool uses_host_pointer{false}; // true if any backing memory came from importHostMemory() (amdgpu userptr)
            // Host views of the physical pages a host-pointer import of physical memory pins: freeing one retires it.
            std::vector<uint64_t> pages{};
            // Sparse views: the host view of the physical page bound at each 64 KiB page (0: the filler page).
            std::vector<uint64_t> bound{};
            std::shared_ptr<VkPageList> page_list{}; // owns buffer and memory when set
        };
        VkGpuRange rangeOf(const VkImport& imp, uint64_t va) const noexcept;

        // Long-lived import of a piece of xmem's physical backing (a chunk's permanent host view, or its memfd as a
        // dma-buf): imported on first GPU use, kept until the device goes.
        struct VkSlab
        {
            uint64_t host{0};
            intptr_t section{-1};
            uint64_t offset{0}; // in the section
            VkDeviceMemory memory{VK_NULL_HANDLE};
            VkBuffer buffer{VK_NULL_HANDLE};
            VkDeviceAddress address{0};
            bool uses_host_pointer{false};
            bool sparse_ok{false}; // its memory type can back sparse buffers
            uint64_t failed_ns{0}; // import failed at this time (memory null): retried after kFailedRetryNs
        };

        // Why a guest range could not be imported, for the failure log.
        enum class ImportFailure : uint8_t
        {
            none,
            not_physical_pages, // host-pointer import refused and the range is not all XMem physical pages
            buffer_create,
            dma_buf_export,
            dma_buf_import,
            sparse_unavailable,
            sparse_create,
            sparse_page_import,
            sparse_bind,
            no_page_import, // neither dma-buf export nor host-pointer import of the physical pages
        };
        static const char* failureName(ImportFailure f) noexcept;
        // Ranges that failed to import recently: retried after kFailedRetryNs, or once their pages change.
        struct FailedImport
        {
            uint64_t size{0};
            uint64_t time_ns{0};
            ImportFailure reason{ImportFailure::none};
        };

        // Imports dropped by forget(), destroyed once every queue has passed the value it had then reached.
        struct RetiredImports
        {
            std::vector<VkImport> imports{};
            std::vector<uint64_t> queue_values{}; // queues_ marks followed by virtual_queues_ marks (queueMarks())
        };

        static constexpr uint64_t kSparsePage = 64 * 1024;
        static constexpr uint64_t kFailedRetryNs = 2'000'000'000ull;

        void destroyImport(VkImport& imp) noexcept;
        VkBufferCreateInfo importBufferInfo(VkDeviceSize size) const;
        VkDeviceMemory importHostMemory(void* host, VkDeviceSize size, uint32_t type_bits,
                                        VkImage dedicated_image = VK_NULL_HANDLE);
        VkDeviceAddress bufferAddress(VkBuffer buffer) const;
        bool importHostRange(VkImport& imp);   // one host-pointer import over the range
        // One dma-buf over 64 KiB physical pages (consecutive ones become one udmabuf part).
        VkDeviceMemory importDmaBuf(std::span<const VkHostPage> pages, uint32_t type_bits,
                                    VkImage dedicated_image = VK_NULL_HANDLE);
        // A view of physical memory around [va, va + size): a sparse view over the reservation window or the range,
        // or a window of one slab when the pages are contiguous there.
        bool importPhysicalViewLocked(uint64_t va, uint64_t size, VkImport& imp);
        // The slab holding physical page `page`, imported now if needed; null when it cannot be imported.
        const VkSlab* slabForLocked(const VkHostPage& page);
        bool probeSparseLocked(); // memory type bits, filler page; false without sparse binding
        bool createSparseViewLocked(VkImport& imp);
        // Binds for pages [first, first + count) of a sparse view to `pages`, merged into `out` where they continue
        // its last entry; updates imp.bound.
        void appendBindsLocked(VkImport& imp, size_t first, size_t count, const VkHostPage* pages,
                               std::vector<VkSparseMemoryBind>& out);
        using PendingBinds = std::vector<std::pair<VkBuffer, std::vector<VkSparseMemoryBind>>>;
        bool submitBindsLocked(const PendingBinds& work); // one vkQueueBindSparse, waited for
        // [base, base + pages * 64 KiB) through a page list, existing or imported now from the guest mapping.
        bool importPageListLocked(uint64_t base, std::span<const VkHostPage> pages, VkImport& imp);
        void dropPageListLocked(const VkPageList* list); // from the cache (ranges using it keep it alive)
        void trimPageListsLocked();
        void logImportStatsLocked(bool force = false);
        void reapRetiredLocked();
        const VkImport* findCoveringImportLocked(uint64_t va, uint64_t size) const noexcept;
        // Moves an import into `r` (to be pushed to retired_) and returns the next one.
        std::map<uint64_t, VkImport>::iterator retireLocked(std::map<uint64_t, VkImport>::iterator it, RetiredImports& r);
        void linkPagesLocked(const VkImport& imp);
        void unlinkPagesLocked(const VkImport& imp);
        void noteDeviceLost(VkResult result, const char* where, bool imports_locked = false);
        void reportDeviceFault(bool imports_locked);
        void reportBinding(uint64_t addr);
        void reportBindingRecords(uint64_t addr, std::vector<std::pair<uint64_t, uint64_t>>& images);
        static VkBool32 VKAPI_PTR addressBindingCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                                           VkDebugUtilsMessageTypeFlagsEXT types,
                                                           const VkDebugUtilsMessengerCallbackDataEXT* data, void* user);
        static VkBool32 VKAPI_PTR validationCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                                       VkDebugUtilsMessageTypeFlagsEXT types,
                                                       const VkDebugUtilsMessengerCallbackDataEXT* data, void* user);

        VkInstance instance_{VK_NULL_HANDLE};
        VkSurfaceKHR surface_{VK_NULL_HANDLE};
        std::function<void(VkInstance, VkSurfaceKHR)> destroy_surface_{};
        bool can_present_{false};
        bool offscreen_surface_{false};
        VkPhysicalDevice physical_{VK_NULL_HANDLE};
        VkDevice device_{VK_NULL_HANDLE};
        std::string device_name_{};
        uint32_t vendor_id_{0};
        // NVIDIA 620.73.04 faults inside its memory manager (libnvidia-glcore.so+0xA92A7F SIGFPE, +0xA93D87 read
        // of 0x43) in vkAllocateMemory or vkFreeMemory when other threads allocate and free memory at once while
        // VRAM is full and allocations spill to host memory types (test_vk_overflow_alloc_stress, heavy
        // config; the title's load). Calls on distinct objects need no external synchronization by the spec.
        bool serialize_memory_ops_{false};
        std::mutex memory_op_mutex_{};
        // AME_VK_MEMORY_LOG: each allocation, free and priority change of the device's memory is logged before the
        // driver sees it, so the last lines before a driver fault name the call and what ran beside it.
        uint64_t logMemoryOp(const char* op, const VkMemoryAllocateInfo* info, VkDeviceMemory memory, float priority,
                             const char* what) const noexcept;
        bool memory_log_{false};
        mutable std::atomic<uint64_t> memory_log_seq_{0};
        mutable std::atomic<uint32_t> priority_calls_{0};  // vkSetDeviceMemoryPriorityEXT calls in flight
        mutable std::atomic<uint64_t> priority_memory_{0}; // the memory the latest of them started on
        uint32_t submit_split_draws_{0};
        uint32_t min_subgroup_{0};
        uint32_t max_subgroup_{0};
        VkShaderStageFlags subgroup_size_stages_{0};
        bool full_subgroups_{false};
        bool null_descriptor_{false};
        bool robust_buffers_{false}; // robustBufferAccess is on (AME_VK_ROBUST_BUFFERS)
        bool mesh_shaders_{false};
        std::array<uint32_t, 3> max_mesh_groups_{};
        uint32_t max_mesh_group_total_{0};
        std::array<uint32_t, 3> max_compute_groups_{};
        bool generated_commands_{false};
        VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT dgc_props_{};
        bool geometry_shaders_{false};
        bool occlusion_query_precise_{false};
        bool pipeline_statistics_query_{false};
        bool conditional_rendering_{false};
        bool gather_bias_lod_amd_{false};
        bool force_subgroup32_{false};
        bool texel_buffers_{true};
        std::array<uint8_t, VK_FORMAT_ASTC_12x12_SRGB_BLOCK + 1> texel_formats_{}; // bit 0 uniform, bit 1 storage
        bool atomic_float32_min_max_{false};
        bool image_int64_atomics_{false}; // VK_EXT_shader_image_atomic_int64 shaderImageInt64Atomics
        bool atomic_float64_min_max_{false};
        bool maximal_reconvergence_{false};
        bool ray_query_{false};
        bool narrow_stores_{false}; // storageBuffer8BitAccess and storageBuffer16BitAccess (AME_SHADER_NARROW_STORES)
        VkDeviceSize as_scratch_alignment_{256};
        bool radv_{false};
        bool depth_clip_{false};
        float timestamp_period_ns_{1.0f};
        VkDeviceSize host_pointer_alignment_{4096};
        VkDeviceSize min_ssbo_alignment_{4};
        VkDeviceSize max_ssbo_range_{0xFFFFFFFFu};
        VkDescriptorSizes desc_sizes_{};
        VkPhysicalDeviceMemoryProperties mem_props_{};
        bool memory_budget_{false};
        bool memory_priority_{false};
        bool pageable_memory_{false};
        mutable std::mutex budget_mutex_{};
        mutable VkMemoryBudget cached_budget_{};
        mutable uint64_t budget_time_ns_{0};
        mutable VkDeviceSize budget_delta_{0};
        mutable VkDeviceSize host_delta_{0}; // host-heap bytes allocated since cached_budget_ (budget_mutex_)
        VkDeviceSize budget_freeing_{0}; // noteFreeing() bytes not freed yet (budget_mutex_)
        std::atomic<uint64_t> device_budget_cap_{~uint64_t{0}};
        std::atomic<uint64_t> overflow_allocs_{0};
        std::atomic<uint64_t> overflow_bytes_{0};
        // NVIDIA 620.73.04 segfaults (libnvidia-glcore.so+0xA93D87, read of 0x43) inside vkAllocateMemory instead of
        // returning VK_ERROR_OUT_OF_HOST_MEMORY when the kernel refuses it system memory (its NV_ESC_RM_ALLOC ioctl
        // fails five times, then the driver dereferences the failed result). It takes that memory for the pinned
        // pages of host-heap memory types and, as VRAM fills, for device-local memory it pages out (charged as kernel
        // memory; the driver's heap usage then stays under its budget, so the budget cannot tell). Not a race: one
        // thread reproduces it at a cgroup MemoryMax (test_vk_overflow_alloc_stress under a low scope limit). So
        // allocations are refused before the driver sees them once the memory left to the process
        // (platform::vmMemoryHeadroom) would fall below kHostReserve.
        bool guard_host_memory_{false};
        std::atomic<uint64_t> host_refused_{0};

        std::vector<std::unique_ptr<VkQueueState>> queues_{};
        // AME_HANG_FILE=<path>: a line is appended when a queue's progress has not moved for AME_HANG_FILE_MS
        // (default 1500) with work outstanding, so an outside watcher can capture the hung GPU's wave state (umr)
        // before the kernel resets it. The process cannot run the capture itself: the seccomp guard denies execve.
        // Once per stall and queue, at most 8 times; slow work can trigger it too.
        void runHangWatch(std::string path, uint32_t milliseconds);
        std::thread hang_watch_{};
        std::atomic<bool> hang_watch_stop_{false};
        uint32_t universal_family_{0};
        uint32_t universal_count_{1};
        std::vector<uint32_t> queue_families_{}; // of queues_, for concurrent sharing
        size_t next_queue_{0};
        bool universal_taken_{false};
        bool copy_universal_taken_{false};
        mutable std::mutex queue_mutex_{};
        mutable std::vector<std::shared_ptr<VkVirtualQueueMark>> virtual_queues_{};

        std::mutex import_mutex_{};
        std::map<uint64_t, VkImport> imports_{}; // keyed by page-aligned base
        // Physical pages cover() made reachable, by guest base: address-table entries straight into the backing
        // slabs, disjoint, never imports of their own.
        struct PhysicalRun
        {
            uint64_t size{0};
            VkDeviceAddress address{0};
        };
        std::map<uint64_t, PhysicalRun> physical_runs_{};
        std::vector<RetiredImports> retired_{};
        struct DeferredDestroy
        {
            std::vector<uint64_t> marks{};
            std::function<void()> destroy{};
        };
        std::mutex deferred_mutex_{};
        std::vector<DeferredDestroy> deferred_{};
        // The last imports destroyed (ranges only), so a fault address can be traced to a use after destruction.
        static constexpr size_t kDestroyedHistory = 1u << 18;
        std::deque<VkImport> destroyed_{};
        PageSource page_source_{};
        RegionSource region_source_{};
        BackingPinHook backing_pin_hook_{};
        std::map<uint64_t, VkSlab> slabs_{}; // by host view address
        uint64_t slab_bytes_{64ull << 20};
        // How slabs are imported (RADV: udmabuf), and so the handle type of the buffers bound to them.
        VkExternalMemoryHandleTypeFlagBits slab_handle_{VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT};
        uint64_t slab_live_bytes_{0};
        int sparse_probe_{0}; // 0 not yet, 1 usable, -1 not
        uint32_t slab_type_bits_{0};
        // Sparse view pages without a mapping are bound here (never left unbound: RADV scalar loads fault on that).
        // Large, because RADV pays one VA update (about 44 us) per bind entry, and an unmapped run takes one entry
        // per filler-sized piece.
        VkDeviceMemory filler_memory_{VK_NULL_HANDLE};
        static constexpr uint64_t kFillerBytes = 16ull << 20;
        // Reservations are viewed in windows of this size (a range across a window boundary gets its own view).
        static constexpr uint64_t kViewWindow = 1ull << 30;
        // Committed (non-physical) memory is imported in aligned windows of this size, clipped to its committed run.
        static constexpr uint64_t kHostWindow = 8ull << 20;
        std::unordered_multimap<uint64_t, std::shared_ptr<VkPageList>> page_lists_{}; // by hash of the pages
        std::unordered_map<uint64_t, std::vector<const VkPageList*>> page_list_users_{}; // host page -> lists
        uint64_t page_list_bytes_{0};
        uint64_t page_list_tick_{0};
        static constexpr size_t kMaxPageLists = 8192;
        static constexpr uint64_t kMaxPageListBytes = 4ull << 30;
        uint64_t stats_log_ns_{0};
        VkImportCounters stats_logged_{};
        // Imports pinning each physical page (by host view address), for releaseHostPage.
        std::unordered_map<uint64_t, std::vector<uint64_t>> page_users_{};
        uint64_t max_import_size_{0};
        uint64_t live_import_bytes_{0};
        uint64_t retired_bytes_{0};
        bool imports_disjoint_{true};
        bool logged_large_imports_{false};
        uint64_t dma_buf_max_bytes_{0};
        size_t dma_buf_max_parts_{0};
        VkQueue sparse_queue_{VK_NULL_HANDLE};
        VkFence sparse_fence_{VK_NULL_HANDLE};
        bool dma_buf_import_{false};
        bool host_import_{false}; // VK_EXT_external_memory_host
        bool integrated_gpu_{false};
        bool drm_format_modifier_{false}; // VK_EXT_image_drm_format_modifier
        bool swapchain_colorspace_{false};
        bool hdr_metadata_{false};
        bool custom_border_color_{false}; // VK_EXT_custom_border_color (N3)
        bool storage_image_write_without_format_{false};
        bool device_fault_{false}; // VK_EXT_device_fault
        // VK_EXT_device_address_binding_report (AME_VK_ADDRESS_REPORT): live bindings by (address, object handle)
        // and the last ones unbound.
        struct AddressBinding
        {
            uint64_t base{0};
            uint64_t size{0};
            VkObjectType type{VK_OBJECT_TYPE_UNKNOWN};
            uint64_t handle{0};
            uint64_t time_ns{0}; // steady clock, of the bind or unbind
            ImageBindingNote image{};
        };
        bool address_report_{false};
        std::unique_ptr<DescriptorAudit> descriptor_audit_{};
        bool image_addresses_{false};
        VkDebugUtilsMessengerEXT messenger_{VK_NULL_HANDLE};
        // AME_VK_VALIDATION=threads: the layer's messages, logged with the reporting thread's host stack.
        VkDebugUtilsMessengerEXT validation_messenger_{VK_NULL_HANDLE};
        std::atomic<uint64_t> validation_messages_{0};
        std::mutex binding_mutex_{};
        std::map<std::pair<uint64_t, uint64_t>, AddressBinding> bindings_{};
        std::deque<AddressBinding> unbound_{};
        std::deque<DestroyedView> destroyed_views_{}; // binding_mutex_
        static constexpr size_t kDestroyedViewHistory = 1u << 18;
        // The descriptor arenas holding the destroyed views of `images` ({image id, guest VA}), for the report.
        void reportDestroyedViewsInArenas(const std::vector<std::pair<uint64_t, uint64_t>>& images);
        PFN_vkGetDeviceFaultInfoEXT vkGetDeviceFaultInfoEXT{nullptr};
        PFN_vkCmdWriteBufferMarkerAMD vkCmdWriteBufferMarkerAMD{nullptr};
        PFN_vkCmdWriteBufferMarker2AMD vkCmdWriteBufferMarker2AMD{nullptr};
        void createMarkerBuffer();
        VkBuffer marker_buffer_{VK_NULL_HANDLE};
        VkDeviceMemory marker_memory_{VK_NULL_HANDLE};
        static constexpr uint32_t kIndirectSnapshots = 4096;
        VkDeviceSize snapshot_base_{0}; // byte offset of the snapshot ring in the marker buffer
        std::atomic<uint32_t> next_snapshot_{0};
        volatile uint32_t* markers_{nullptr}; // mapped, one per queue, then the snapshot ring
        std::atomic<bool> lost_{false};
        std::function<void()> lost_hook_{};
        HostImportHook host_import_hook_{};
        RetireHook retire_hook_{};
        uint32_t resolves_since_reap_{0};
        std::map<uint64_t, FailedImport> failed_{}; // keyed by base
        ImportFailure last_failure_{ImportFailure::none};
        uint64_t import_failures_{0};
        uint64_t import_generation_{0}; // bumped whenever imports_ changes
        std::atomic<uint64_t> import_retire_generation_{0}; // bumped only when an existing import is retired/replaced
        struct RetiredImportRange
        {
            uint64_t gen{0};
            uint64_t base{0};
            uint64_t size{0};
        };
        static constexpr size_t kRetiredRangeHistory = 1024;
        std::deque<RetiredImportRange> retired_ranges_{};
        uint64_t table_generation_{~uint64_t{0}};
        VkImport table_{};                // the current address table (memory + buffer; size is its capacity)
        uint32_t* table_words_{nullptr};  // table_, kept mapped
        VkDeviceSize table_size_{0};      // of the table in it
        // Replaced address tables, reused once every queue is past the marks of their replacement (a rebuild per
        // mapping change inside noted cells would otherwise allocate a buffer each time).
        struct SpareTable
        {
            VkImport table{};
            uint32_t* words{nullptr};
            std::vector<uint64_t> marks{};
        };
        static constexpr size_t kSpareTables = 8;
        std::vector<SpareTable> spare_tables_{};
        // AME_ADDRESS_MISSES: the miss log every address table points at (address_table_layout), kept mapped, and
        // when it was last reported.
        VkImport miss_log_{};
        volatile uint32_t* miss_log_words_{nullptr};
        std::chrono::steady_clock::time_point miss_log_reported_{};
        void reportAddressMissesLocked(bool force);

      public:
        // AME_ADDRESS_MISSES: names the kind of guest memory a missed address is (xmemDescribe).
        void setGuestDescriber(std::function<std::string(uint64_t)> f) { describe_guest_ = std::move(f); }

      private:
        std::function<std::string(uint64_t)> describe_guest_{};
        std::function<void(const FaultScanVisitor&)> fault_scan_source_{};
        std::function<void(uint64_t, uint64_t)> fault_image_source_{};
        // {start, end, device - guest} triples of the last address tables built, newest last, for fault reports.
        std::deque<std::vector<uint64_t>> table_history_{};
        // Every distinct {start, end, device - guest} entry any address table held, with the generation that
        // first built it.
        std::map<std::array<uint64_t, 3>, uint64_t> table_entries_ever_{};
        static constexpr size_t kTableEntriesEver = 1u << 20;

        // Compile pool (compileAsync): started on first use, AME_COMPILE_THREADS workers (default: the admitted
        // compile jobs, at most all hardware threads but four, at least two; 0 compiles on the creating thread).
        std::mutex async_mutex_{};
        std::condition_variable async_cv_{};
        std::deque<std::shared_ptr<AsyncShader>> async_queue_{};
        std::vector<std::thread> async_workers_{};
        bool async_stop_{false};
        void asyncWorker();

        // Driver compile admission (createShader), chosen per driver and host tier when the device is created.
        CompilePolicy compile_policy_{};
        std::mutex compile_mutex_{};
        std::condition_variable compile_cv_{};
        uint64_t compile_bytes_in_flight_{0}; // estimated driver heap of the admitted large compiles
        uint32_t compile_jobs_in_flight_{0};  // count of admitted gated compiles currently running
        bool compile_exclusive_active_{false}; // an oversized compile is running solo
        uint32_t compile_urgent_waiting_{0};   // urgent compiles waiting for admission; backlog compiles yield
        VkResult compileShader(const VkShaderCreateInfoEXT& info, uint32_t dispatch_blocks, VkShaderEXT* out);
        // Live shader objects and their SPIR-V sizes, for mem_stats::category::vk_shaders.
        std::mutex shader_sizes_mutex_{};
        std::unordered_map<VkShaderEXT, size_t> shader_sizes_{};

        // Persistent driver binaries of the admission-gated (large) compiles; an empty directory disables it.
        std::string shaderCacheName(const VkShaderCreateInfoEXT& info) const;
        bool loadCachedShader(const VkShaderCreateInfoEXT& info, const std::filesystem::path& path, VkShaderEXT* out);
        void storeCachedShader(VkShaderEXT shader, const std::filesystem::path& path);
        std::filesystem::path shader_cache_dir_{};

        std::mutex arena_mutex_{};
        std::vector<std::unique_ptr<VkDescriptorArena>> arenas_{};
        std::vector<VkDescriptorArena*> free_arenas_{};
    };
} // namespace ame::xbox::d3d12
