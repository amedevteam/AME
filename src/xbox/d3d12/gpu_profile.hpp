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
    };
    constexpr uint8_t kGpuProfileUpload = 0xFF; // GpuProfileWork::op of image uploads and detiles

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
        image_upload,    // VkImageCache::prepareBatch
        count,
    };
    void gpuProfileAddCpu(GpuProfileCpu part, std::chrono::nanoseconds cpu);

    void gpuProfileAddSubmit(std::chrono::nanoseconds cpu);     // a vkQueueSubmit2 call
    void gpuProfileAddFrameWait(std::chrono::nanoseconds cpu);  // a WaitFrameEventX call
    // A PresentX and the CPU time of its present; logs the report every <frames> presents.
    void gpuProfilePresent(std::chrono::nanoseconds cpu);
} // namespace ame::xbox::d3d12
