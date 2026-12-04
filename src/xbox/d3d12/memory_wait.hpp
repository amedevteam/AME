// Virtual-queue write ledger and memory-wait / fence-wait resolution (Wait32BitValueX, Wait64BitValueX, Fence).
//
// Each D3D12 CommandQueueObj is a virtual queue (VQ) with its own monotonic timeline semaphore `vq_timeline`.
// Pending Write*BitValue*X writes and GPU fence signals are recorded in a non-lossy per-address ledger with three states
// (`snapshotted` -> `translated` -> `submitted`). Guards evaluate in five rules:
//   1. Earlier `translated`/`submitted` write on the same VQ (stream order).
//   2. Guest memory already satisfies the compare. Where this VQ already waits on another VQ's timeline point that
//      includes a pending write to the word, that write's value is compared instead of the (stale) memory.
//   3. Known `submitted` GPU producer on another VQ: pure GPU timeline semaphore wait on unshared VkQueues, or CPU
//      `WAIT_ANY` semaphore wait on shared VkQueues so co-tenants never head-of-line block each other.
//   4. Known `snapshotted` producer not yet submitted: park this VQ on CPU until the producer submits.
//   5. Unknown producer (e.g. GTA 6's CPU-written frame gate or shader atomics): park this VQ on CPU and wake on
//      ledger updates, `VK_SEMAPHORE_WAIT_ANY_BIT` queue completions, or guest memory changes.
// By default waits never release early on timeout; after 2 s with no progress a wait-for graph dump is logged. Setting
// `AME_GPU_WAIT_TIMEOUT_MS` opts into debug/test timeout release.

#pragma once

#include <vulkan/vulkan.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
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
            pass,     // word already passes (or same-VQ GPU write already satisfies it)
            gpu_wait, // wait on an already-submitted producer VQ's timeline semaphore
            park,     // park this D3D12 VQ on CPU until satisfied
        };
        Action action{Action::pass};
        VkSemaphore wait_semaphore{VK_NULL_HANDLE};
        uint64_t wait_value{0};
        uint64_t own_entry_id{0}; // non-zero when parked behind an earlier lowering write on the same VQ
        // pass: guest memory already held a passing value, which a CPU write may have put there (rather than a GPU
        // write of a queue): what the work after the wait reads may have been written by the CPU just before it.
        bool memory_passed{false};
    };

    // Allocates a unique monotonic virtual-queue identifier for a D3D12 CommandQueueObj.
    uint64_t allocateVirtualQueueId() noexcept;

    // (value & mask) <func> reference, as WAIT_REG_MEM compares. An unknown function passes.
    bool memoryWaitPasses(uint32_t func, uint64_t value, uint64_t reference, uint64_t mask) noexcept;
    // Reads the word from guest memory; an unreadable word does not pass.
    bool memoryWaitPassesNow(const MemoryWait& w) noexcept;

    // Whether a producer on `writer_vq` cuts its segment right after writing `va`: when `va` has been waited on with
    // a non-monotonic comparison (EQUAL, NOT_EQUAL, LESS, LESS_EQUAL), so that the segment's completion matches the
    // intermediate value landing; or by another VQ, so that its waits chain onto the submitted write (rule 3)
    // instead of parking until the rest of the producer's list is translated and submitted.
    bool cutsAfterWrite(uint64_t va, uint64_t writer_vq) noexcept;
    // How many cuts cutsAfterWrite asked for only because another VQ waits on the address.
    uint64_t memoryWaitCutsAfterWrites() noexcept;

    // Pre-scans a Write*BitValue*X / GPU fence write into the ledger as `snapshotted` when work is enqueued on `vq_id`.
    uint64_t noteSnapshottedWrite(uint64_t vq_id, uint64_t va, uint64_t value, uint32_t bytes = 8);
    // Marks a previously snapshotted write as `translated` in the segment currently being recorded on its VQ.
    void noteTranslatedWrite(uint64_t entry_id, uint64_t va, bool gpu_write);
    // Promotes translated writes of a segment to `submitted` right after vkQueueSubmit2 signals `(vq_sem, vq_point)`.
    void promoteWritesToSubmitted(VkBackend& vk, std::span<const std::pair<uint64_t, uint64_t>> entry_vas,
                                  VkSemaphore vq_sem, uint64_t vq_point);
    // Marks a CPU-fallback write (`!gpu_write`) as landed in guest memory and wakes parked waiters.
    void noteCpuWriteLanded(uint64_t entry_id, uint64_t va);

    // Evaluates guard rules 1-5 for `w` on `(vq_id, vk_queue)`.
    WaitResolution resolveMemoryWait(VkBackend& vk, uint64_t vq_id, VkQueueState& vk_queue, const MemoryWait& w);

    // Callback invoked once a parked gate is satisfied (or released by opt-in debug timeout / device loss).
    using UnparkFn = std::function<void(std::optional<std::pair<VkSemaphore, uint64_t>> gpu_wait)>;

    // Parks one gate for the D3D12 queue `vq_id` (`d3d_queue_key`).
    void parkMemoryWait(VkBackend& vk, uint64_t vq_id, uint32_t queue_type, void* d3d_queue_key,
                        VkQueueState& vk_queue, const MemoryWait& w, uint64_t own_entry_id, UnparkFn unpark);

    // Wakes the ledger/completion waiter thread (e.g. after CPU Fence::Signal or ledger promotion).
    void notifyMemoryWaiters();

    // How long parked waits held their queues in total, counting each once it is released.
    std::chrono::nanoseconds memoryWaitHeldTime();

    // Blocks the calling thread until `w` passes in guest memory (or `vk.deviceLost()`), waking via ledger / WAIT_ANY
    // completions rather than busy-polling. Used for synchronous CPU fence waits (`SetEventOnCompletion(..., nullptr)`).
    void waitForMemoryCondition(VkBackend& vk, const MemoryWait& w);

    // Sleeps until a ledger notification, a GPU queue completion (`WAIT_ANY`), or `max_wait_us` elapses. Used by the
    // asynchronous guest-event fence waiter thread.
    void waitAnyCompletionOrNotify(VkBackend* vk, uint64_t max_wait_us);
} // namespace ame::xbox::d3d12
