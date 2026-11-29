#pragma once

// Multi-threaded CPU block-slab detiler for Xbox Series / GFX10 tiled textures.

#include "xbox/d3d12/texture_layout.hpp"

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace ame::xbox::d3d12
{
    struct CpuDetileTask
    {
        const uint8_t* src{nullptr};   // guest pointer to blockBase(mip) (i.e., va + l->blockBase(m))
        uint64_t src_limit{0};         // safe readable bytes from src (for bounds checks)
        uint8_t* dst{nullptr};         // linear staging destination
        uint32_t bpe{4};               // 1, 2, 4, 8, or 16
        uint32_t width{1};             // in elements/blocks
        uint32_t height{1};
        uint32_t depth{1};
        uint32_t layers{1};
        uint32_t src_slice_bytes{0};
        uint32_t dst_row_bytes{0};
        uint32_t dst_depth_bytes{0};
        uint32_t dst_slice_bytes{0};
        uint32_t pitch_elements{1};
        uint32_t tail_x{0};
        uint32_t tail_y{0};
        uint32_t tail_z{0};
        const SwizzlePattern* pattern{nullptr};
        bool all_zero{false};          // out: true if every copied element was zero
    };

    // Detiles one tiled mip level (all depth slices and array layers) on the calling thread.
    // Bit-exact with detile.comp and TextureLayout::elementOffset for s_bits == 0 and bpe in {1, 2, 4, 8, 16}.
    void detileMipCpu(CpuDetileTask& task) noexcept;

    // Persistent worker thread pool for batch CPU detiling with lazy startup and work-stealing chunking.
    class CpuDetilePool
    {
      public:
        // worker_count == 0 selects std::clamp(hardware_concurrency() / 2, 2u, 16u).
        explicit CpuDetilePool(uint32_t worker_count = 0);
        ~CpuDetilePool();

        CpuDetilePool(const CpuDetilePool&) = delete;
        CpuDetilePool& operator=(const CpuDetilePool&) = delete;
        CpuDetilePool(CpuDetilePool&&) = delete;
        CpuDetilePool& operator=(CpuDetilePool&&) = delete;

        // Executes all detile tasks in `tasks`. Small batches (< 4 tasks and < 256 KiB total) run inline on the
        // calling thread with zero wakeup overhead; larger batches run across the worker pool and calling thread.
        void runBatch(std::span<CpuDetileTask> tasks);

        uint32_t workerCount() const noexcept { return worker_count_; }

      private:
        struct BatchState;

        void ensureStarted();
        void workerMain();
        void executeBatch(BatchState& batch) noexcept;

        uint32_t worker_count_{2};
        std::mutex batch_mutex_{};
        std::mutex state_mutex_{};
        std::condition_variable work_cv_{};
        std::condition_variable done_cv_{};
        std::vector<std::thread> workers_{};
        BatchState* active_batch_{nullptr};
        uint64_t generation_{0};
        uint32_t workers_remaining_{0};
        bool stopping_{false};
    };
} // namespace ame::xbox::d3d12
