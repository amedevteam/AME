// Wait32BitValueX / Wait64BitValueX: GPU work ordered against guest memory words.
//
// On the console the command processor polls the word (WAIT_REG_MEM); titles order queues with it, waiting for values
// another queue's list writes bottom-of-pipe. Vulkan has no memory wait, so we resolve waits in three tiers:
//   1. Pass immediately when the guest word already satisfies the compare (or the same queue already queued a
//      satisfying GPU write earlier in its stream).
//   2. Turn a wait on an already-submitted Write*BottomOfPipeX from another queue into a pure GPU-side Vulkan
//      timeline semaphore wait on that producer's submission (zero CPU polling latency).
//   3. Otherwise, park only that D3D12 queue's post-wait command buffers on the CPU (nothing blocked ever enters a
//      shared VkQueue, eliminating W1 sharing deadlocks). The waiter thread wakes as soon as a producer submits a
//      matching GPU write, the guest word changes, or the safety timeout fires.

#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <utility>

namespace ame::xbox::d3d12
{
    class VkBackend;
    struct VkQueueState;

    struct MemoryWait
    {
        uint64_t va{0};
        uint32_t bytes{8}; // 4 or 8
        uint32_t func{0};  // D3D12_COMPARISON_FUNC
        uint64_t reference{0};
        uint64_t mask{~uint64_t{0}};
    };

    struct WaitResolution
    {
        enum class Action : uint8_t
        {
            pass,     // word already passes (or same-queue GPU write already satisfies it)
            gpu_wait, // wait on an already-submitted producer's progress timeline semaphore
            park,     // park this D3D12 queue's post-wait work on the CPU until satisfied
        };
        Action action{Action::pass};
        VkSemaphore wait_semaphore{VK_NULL_HANDLE};
        uint64_t wait_value{0};
        uint64_t same_queue_not_before{0};
    };

    // (value & mask) <func> reference, as WAIT_REG_MEM compares. An unknown function passes.
    bool memoryWaitPasses(uint32_t func, uint64_t value, uint64_t reference, uint64_t mask) noexcept;
    // Reads the word from guest memory; an unreadable word does not pass.
    bool memoryWaitPassesNow(const MemoryWait& w) noexcept;

    // Decides whether `w` on `queue` passes now, can be lowered to a GPU timeline wait on a known producer, or must
    // park on the CPU.
    WaitResolution resolveMemoryWait(VkBackend& vk, VkQueueState& queue, const MemoryWait& w);

    // Callback invoked once a parked wait is satisfied (or times out). When satisfied by a newly-submitted producer
    // GPU write, `gpu_wait` carries `{producer.progress, producer_submission}` so the unparked submission orders
    // directly on the GPU without waiting for host visibility.
    using UnparkFn = std::function<void(std::optional<std::pair<VkSemaphore, uint64_t>> gpu_wait)>;

    // Parks one gate for the D3D12 queue identified by `d3d_queue_key` on the CPU waiter thread.
    void parkMemoryWait(VkBackend& vk, void* d3d_queue_key, VkQueueState& vk_queue, const MemoryWait& w,
                        uint64_t same_queue_not_before, UnparkFn unpark);

    // Records a Write*BottomOfPipeX of `value` (`bytes` = 4 or 8) to `va` translated for the next submission on `queue`
    // (requires queue.submit_mutex). `gpu_write` is true when the write is a GPU command (vkCmdFillBuffer/UpdateBuffer)
    // rather than a CPU completion fallback.
    void noteValueWrite(VkQueueState& queue, uint64_t va, uint64_t value, uint32_t bytes = 8, bool gpu_write = true);

    // Wakes the waiter thread after a submission containing recorded value writes has been submitted to Vulkan.
    void notifyMemoryWaiters();
} // namespace ame::xbox::d3d12
