// Wait32BitValueX / Wait64BitValueX: GPU work held until a guest memory word passes a comparison.
//
// On the console the command processor polls the word (WAIT_REG_MEM); titles order queues with it, waiting for values
// another queue's list writes bottom-of-pipe. Vulkan has no memory wait, so a list is cut at the wait and
// the rest of it waits on its queue's `hold` timeline semaphore, which a waiter thread signals from the CPU once the
// word passes (or once no queue has submitted or completed work for AME_GPU_WAIT_TIMEOUT_MS, default 2000, logged, so a
// wait nobody satisfies cannot hang the device).

#pragma once

#include <cstdint>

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

    // (value & mask) <func> reference, as WAIT_REG_MEM compares. An unknown function passes.
    bool memoryWaitPasses(uint32_t func, uint64_t value, uint64_t reference, uint64_t mask) noexcept;
    // Reads the word from guest memory; an unreadable word does not pass.
    bool memoryWaitPassesNow(const MemoryWait& w) noexcept;

    // Holds the work `queue` submits next until `w` passes: returns the value of queue.hold that work must wait for,
    // or 0 when the word passes already (or AME_GPU_WAIT=0, which only logs the waits). When this queue itself wrote w.va in a submission that has not completed, the
    // word is only tested after that submission. Requires queue.submit_mutex.
    uint64_t holdQueue(VkBackend& vk, VkQueueState& queue, const MemoryWait& w);

    // A write of `value` to `va` translated for the next submission on `queue` (requires queue.submit_mutex): the
    // producer side of the waits, for holdQueue and the log.
    void noteValueWrite(VkQueueState& queue, uint64_t va, uint64_t value);
} // namespace ame::xbox::d3d12
