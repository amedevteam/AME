#pragma once
// Private internal header shared across the d3d12 command-execution translation units:
// command_execute.cpp, command_descriptors.cpp, command_graphics.cpp, command_queue_exec.cpp, submission_crumbs.cpp.

#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/frame_dump.hpp"
#include "xbox/d3d12/gpu_profile.hpp"
#include "xbox/d3d12/memory_wait.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ame::xbox::d3d12
{
    using Cmd = RecordedCommand;

    constexpr uint32_t kMaxVertexBuffers = 32;
    constexpr uint32_t kTimestampQueries = 4096;
    constexpr VkPipelineStageFlags2 kAttachmentStages = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                                        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                                        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    constexpr uint32_t kWriteValueGpuTimestamp = 0x1;    // D3D12XBOX_WRITE_VALUE_BOP_FLAG_GPU_TIMESTAMP
    constexpr uint32_t kWriteValueSystemTimestamp = 0x2; // D3D12XBOX_WRITE_VALUE_BOP_FLAG_SYSTEM_TIMESTAMP

    template <class T>
    inline void logOnce(std::atomic<bool>& flag, const char* fmt, T arg)
    {
        if (!flag.exchange(true))
        {
            AME_LOG_WARN("d3d12_xs", fmt, arg);
        }
    }

    // A command followed by a GPU marker, and the end of the programs it used in Translation::programs.
    struct GpuMark
    {
        Cmd::Kind op{};
        uint32_t programs_end{0};
        std::array<uint32_t, 3> args{}; // a draw's vertex/index and instance counts, or its mesh group counts
        // ExecuteIndirect: the guest addresses of its arguments and count (0 = none), and the argument stride.
        uint64_t indirect_args{0};
        uint64_t indirect_count{0};
        uint32_t indirect_stride{0};
        uint32_t indirect_snapshot{0}; // VkBackend::snapshotIndirect slot of its first argument record
        uint32_t piece_index{0};       // 0-based split piece within the submission
        uint32_t open_queries{0};      // active queries when this command was recorded
        // An XboxBvhBuilder.dll kernel's first root descriptor VAs (its tree, counters and scratch), so a loss report
        // shows which builds the queues were in.
        std::array<uint64_t, 4> bvh_roots{};
    };

    // Adds a list's programs and marks from `programs_from` / `marks_from` on to its crumb (keyed by `tag`, made on
    // the first call), so a list cut into several submissions is reported while its later pieces are recorded.
    void publishCrumb(VkQueueState& q, uint32_t tag, uint64_t value,
                      const std::vector<const shader::NativeProgram*>& programs, size_t programs_from,
                      const std::vector<GpuMark>& marks, size_t marks_from, bool first);

    void enqueueCompletions(VkBackend& vk, VkQueueState& q, uint64_t value, std::vector<std::function<void()>> fns);

    // A traced frame (PassDump): dumps what a submission wrote once it completes (the readback waits on the queue).
    // `submission` is the PassDump::submission its pieces took already (Translation::boundReadbacks), if any.
    // Called without queue.submit_mutex.
    void dumpSubmission(Device& dev, VkQueueState& q, uint64_t value, std::vector<VkGuestImage*>& touched,
                        std::vector<std::unique_ptr<ImageReadback>>& draws, std::optional<uint32_t> submission);
    // Writes completed per-draw readbacks as <dir>/frame<frame>_s<submission>_<name> and releases them.
    void writeDrawDumps(const std::filesystem::path& dir, uint64_t frame, uint32_t submission,
                        std::vector<std::unique_ptr<ImageReadback>>& draws);

    struct RootParamState
    {
        uint64_t table{0};
        uint64_t va{0};
        std::array<uint32_t, 64> constants{};
    };

    // Intrusive ref-counted pointer for D3D12 objects stored in persisted ExecState (prevents MINIMAL_STATE UAF, P6).
    template <class T>
    class D3dRef
    {
      public:
        D3dRef() = default;
        ~D3dRef() { reset(); }
        D3dRef(const D3dRef& o) : ptr_(o.ptr_)
        {
            if (ptr_)
            {
                objectAddRef(ptr_->refCount());
            }
        }
        D3dRef(D3dRef&& o) noexcept : ptr_(std::exchange(o.ptr_, nullptr)) {}
        D3dRef& operator=(const D3dRef& o)
        {
            if (this != &o)
            {
                reset(o.ptr_);
            }
            return *this;
        }
        D3dRef& operator=(D3dRef&& o) noexcept
        {
            if (this != &o)
            {
                reset();
                ptr_ = std::exchange(o.ptr_, nullptr);
            }
            return *this;
        }
        D3dRef& operator=(T* p)
        {
            reset(p);
            return *this;
        }
        void reset(T* p = nullptr)
        {
            if (p == ptr_)
            {
                return;
            }
            if (p)
            {
                objectAddRef(p->refCount());
            }
            if (ptr_)
            {
                objRelease(ptr_);
            }
            ptr_ = p;
        }
        T* get() const noexcept { return ptr_; }
        T* operator->() const noexcept { return ptr_; }
        explicit operator bool() const noexcept { return ptr_ != nullptr; }
        operator T*() const noexcept { return ptr_; }

      private:
        T* ptr_{nullptr};
    };

    struct RootState
    {
        D3dRef<RootSignatureObj> root_signature{};
        std::vector<RootParamState> params{};

        RootParamState& param(uint32_t i)
        {
            const uint32_t clamped = std::min(i, kRootParameterMaxIndex);
            if (clamped >= params.size())
            {
                params.resize(clamped + 1);
            }
            return params[clamped];
        }
    };

    struct GraphicsState
    {
        uint32_t topology{4}; // D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST
        std::vector<Viewport> viewports{};
        std::vector<Rect> scissors{};
        float blend_factor[4]{1.0f, 1.0f, 1.0f, 1.0f};
        uint32_t stencil_ref{0};
        float depth_bounds[2]{0.0f, 1.0f};
        IndexBufferView index_buffer{};
        std::array<VertexBufferView, kMaxVertexBuffers> vertex_buffers{};
        std::vector<TargetViewDescriptor> rtvs{};
        TargetViewDescriptor dsv{};
    };

    // A D3D12 query between BeginQuery and EndQuery. In ExecState: a memory wait can pause the list inside one.
    struct OpenQuery
    {
        QueryHeapObj* heap{nullptr};
        uint32_t index{0};
        uint32_t type{0};                // kQueryType*
        std::vector<uint32_t> segments{}; // QueryStream ordinals it was open for, not summed yet
        bool accumulate{false};           // segments summed before a cut are already in its heap slot
    };

    struct ExecState
    {
        D3dRef<PipelineStateObj> pso{}; // compute PSO for dispatches
        D3dRef<PipelineStateObj> gfx_pso{};
        RootState compute{};
        RootState graphics{};
        GraphicsState gfx{};
        uint64_t resource_heap{0}; // SetDescriptorHeaps bases
        uint64_t sampler_heap{0};
        std::vector<OpenQuery> queries{}; // in BeginQuery order
        uint64_t predicate_va{0};         // SetPredication (0 = off; lists start without)
        uint32_t predicate_op{0};         // D3D12_PREDICATION_OP

        RootState& roots(bool graphics_bind) { return graphics_bind ? graphics : compute; }
    };

    struct Attachment
    {
        VkGuestImage* image{nullptr};
        VkImageView view{VK_NULL_HANDLE};
        VkFormat format{VK_FORMAT_UNDEFINED};
        uint32_t width{0};
        uint32_t height{0};
        uint32_t slices{1};
        bool operator==(const Attachment& o) const noexcept { return view == o.view; }
    };

    // An ExecuteIndirect expanded into a generated command stream (Translation::prepareGeneratedCommands), to be
    // executed with the shaders bound for it.
    struct GeneratedIndirect
    {
        VkDeviceAddress stream{0};
        VkDeviceAddress sequences{0}; // the sequence count the expansion wrote
        uint32_t max_count{0};
        uint32_t stride{0};
        VkPipelineLayout pipeline_layout{VK_NULL_HANDLE};
        VkShaderStageFlags push_stages{0};
        bool index_buffer{false}; // the sequences bind their own index buffer
        std::vector<std::array<uint32_t, 4>> tokens{}; // type, offset, push range or vertex binding
    };

    // Whether an ExecuteIndirect has to run as generated commands: more than one argument per command, per-record
    // dispatch flags, DispatchMeshX records, or a dispatch with a count buffer.
    bool needsGeneratedCommands(const CommandSignatureObj& sig, const Cmd& c) noexcept;

    // While the AME_TRACE_DUMP clock window is open: the dump directory (ExecuteIndirect draws dump their targets).
    std::optional<std::filesystem::path> traceWindowDir();

    struct Translation
    {
        Device& dev;
        VkBackend& vk;
        VkCommandBuffer cb{VK_NULL_HANDLE};
        std::vector<VkDescriptorArena*> arenas{};
        VkDescriptorArena* arena{nullptr};
        VkDescriptorArena* data_arena{nullptr};
        VkDescriptorArena* preprocess_arena{nullptr}; // generated commands preprocess memory

        // Persistent bindless heap pool buffers and current heap indirection SSBOs for this submission.
        uint64_t bindless_sync_token{0};
        VkDeviceAddress bound_res_pool{0};
        VkDeviceAddress bound_smp_pool{0};
        uint32_t res_pool_buf_index{0};
        uint32_t smp_pool_buf_index{0};
        VkDeviceAddress cur_res_indir_addr{0};
        VkDeviceSize cur_res_indir_size{0};
        VkDeviceAddress cur_smp_indir_addr{0};
        VkDeviceSize cur_smp_indir_size{0};

        // The open dynamic rendering scope, if any.
        bool rendering{false};
        std::vector<Attachment> colors{};
        Attachment depth{};
        uint32_t render_width{0};
        uint32_t render_height{0};

        // Images to make ready before the next draw/dispatch (collected while descriptors are written).
        std::vector<std::pair<VkGuestImage*, bool>> pending{};
        std::vector<VkGuestImage*> written{};             // storage images bound by the current draw/dispatch
        std::vector<std::function<void()>> completions{}; // CPU work once the submission has completed
        std::vector<std::function<void()>> before_submission{}; // CPU work right before the piece is submitted
        std::vector<VkGuestImage*> touched{};             // images written by this submission (frame dumps)
        // Per-submission compute spill chunks (retired only once the GPU completes this submission, P9).
        std::vector<std::unique_ptr<Device::SpillChunk>> spill_chunks{};

        // A traced frame (PassDump::draws): the colour targets after each draw, read once the submission is done.
        bool trace_draws{false};
        bool log_draws{false}; // AME_PRESENT_DUMP ...,drawlog: this submission logs each draw (logDraw)
        uint32_t logged_draws{0};
        uint32_t traced_draws{0};
        std::vector<const VkGuestImage*> traced_images{}; // sampled or stored by the draw being traced
        bool trace_dispatch{false}; // the dispatch being set up is traced (AME_TRACE_PROGRAMS)
        std::vector<BufferDescriptor> traced_buffers{}; // its buffer descriptors
        std::vector<const VkGuestImage*> window_srvs{};               // images of the window draw being dumped
        const GraphicsPipeline* window_pipeline{nullptr};
        // AME_TRACE_PIXELS: each traced draw's target texels before it, until its post readback compares them.
        struct PixelSlot
        {
            std::shared_ptr<ImageReadback> pool{};
            VkDeviceSize offset{0};
            VkDeviceSize bytes{0};
        };
        std::unordered_map<uint32_t, PixelSlot> window_pixels_pre{};
        // Shared by the pixel readbacks of many draws: an allocation each would run past the driver's count limit.
        std::shared_ptr<ImageReadback> window_pixel_pool{};
        VkDeviceSize window_pixel_used{0};
        std::deque<std::string> recent_root_cmds{}; // AME_TRACE_ROOT_TABLES: root argument calls since the last draws
        void noteRootCmd(const char* what, const Cmd& c);
        std::vector<std::unique_ptr<ImageReadback>> draw_readbacks{};
        bool dump_draw_targets{false};          // trace_draws in a frame whose submissions are dumped (draw_readbacks)
        std::filesystem::path dump_dir{};       // PassDump::dir and frame when the batch started
        uint64_t dump_frame{0};
        std::optional<uint32_t> dump_submission{}; // taken by the first early write of draw_readbacks
        // Host memory held by draw_readbacks and by the trace dump readbacks in `completions`.
        uint64_t readback_bytes{0};

        uint32_t st_topology{0};
        const shader::NativeProgram* set_program{nullptr};    // the program writeSet fills a set for (logs)
        std::vector<const shader::NativeProgram*> programs{}; // in order of use, for the device-loss report

        // AME_GPU_MARKERS: the commands a marker follows, and the tag (submission value) the markers carry.
        std::vector<GpuMark> marks{};
        uint32_t mark_tag{0};
        VkQueueState* mark_queue{nullptr};
        std::array<uint32_t, 3> mark_args{}; // the next mark's GpuMark::args
        uint32_t mark_snapshot{0};           // and its GpuMark::indirect_snapshot
        std::array<uint64_t, 4> mark_bvh_roots{}; // and its GpuMark::bvh_roots

        GpuProfileSegmentPtr profile{}; // AME_GPU_PROFILE: the timestamps of `cb`

        // VkBackend::submitSplitDraws and memory waits: the work recorded so far goes to the GPU as its own
        // submission, and recording continues in a new command buffer (open queries continue in new segments).
        // Barriers in later pieces still order against earlier ones (submission order).
        VkQueueState* split_queue{nullptr};
        // Whether `cb` runs on a queue with graphics: only those may copy into a depth/stencil aspect
        // (VUID-vkCmdCopyBufferToImage-commandBuffer-07737), which copying a plane back does.
        bool queueHasGraphics() const noexcept { return !split_queue || split_queue->has_graphics; }
        uint64_t vq_id{0};
        VkSemaphore vq_timeline{VK_NULL_HANDLE};
        std::atomic<uint64_t>* vq_submitted{nullptr};
        // A new one at each wait for other work (waitValue): plane fills that may predate a write such a wait
        // orders before this queue's later work hold only within one (QueuePoint::interval).
        uint64_t sync_interval{VkImageCache::newSyncInterval()};
        // Where the work recorded now runs: its vq timeline point is the one the current piece signals.
        QueuePoint queuePoint() const noexcept
        {
            return {vq_id, vq_submitted ? vq_submitted->load(std::memory_order_relaxed) + 1 : 0, sync_interval};
        }
        std::deque<uint64_t>* batch_write_ids{nullptr};
        std::vector<std::pair<uint64_t, uint64_t>> segment_writes{}; // (entry_id, va) translated in `cb`
        uint32_t split_draws{0};
        uint32_t draws_since_split{0};
        uint32_t piece_index{0};
        uint32_t piece_work{0}; // commands recorded into `cb` that do work
        bool lists_follow{false}; // more lists of the batch follow the one runStream translates
        std::vector<std::pair<VkSemaphore, uint64_t>> waits{}; // for the submission of `cb`
        std::shared_ptr<void> batch_keepalive{}; // keeps PreparedBatch alive until split pieces retire
        std::optional<std::pair<MemoryWait, uint64_t>> paused_wait{}; // set when a memory wait parks on CPU
        // Set when a dispatch or draw needs a shader variant still being built (ShaderVariant): translation stops
        // before that command, which runs again once the queue's executor has waited for the build.
        std::shared_ptr<AsyncShader> paused_compile{};
        bool variant_pause_ok{true}; // false while the command already recorded work it would record again
        bool published{false};        // the list has a crumb (publishCrumb)
        size_t published_programs{0}; // already in it
        size_t published_marks{0};

        const std::vector<TableRemap>* table_remaps{nullptr}; // of the stage writeSet fills, if any
        // While writeSet fills a stage: the image bindings whose sampled type may follow their descriptor
        // (shader::imageClassBindings), and the integer classes imageView gave them, which pick the shader variant.
        uint64_t class_bindings{0};
        shader::ImageClasses image_classes{};

        // D3D12 orders render target and depth writes (and clears) of successive draws without barriers, but two
        // Vulkan rendering scopes over the same attachment are unordered: a scope that follows render target
        // writes or clears since the last barrier waits for them.
        bool attachments_written{false};
        // Copies run in order on the console's command processor, and the title rewrites the same bytes with
        // successive CopyBufferRegions; Vulkan copies are unordered without a barrier.
        bool copies_written{false};

        // AME_BVH_CHECK: a title barrier was translated since the last dispatch, and the root descriptor ranges
        // writeSet chose for the dispatch being traced (user-data dword, VA, bound bytes).
        bool barrier_since_dispatch{false};
        bool barrier_before_dispatch{false}; // barrier_since_dispatch as the current dispatch found it
        std::string ops_since_dispatch{};    // AME_BVH_CHECK: command kinds recorded since the previous dispatch
        std::string ops_before_dispatch{};   // ops_since_dispatch as the current dispatch found it
        struct RootRange
        {
            uint32_t user_data_dword{0};
            uint64_t va{0};
            uint64_t range{0};
        };
        std::vector<RootRange>* root_ranges{nullptr};
        uint32_t bvh_leaves{0}; // leaf count bvhBefore read for the dispatch being traced (0 = unknown)
        bool bvh_skip{false};   // bvhBefore found a tree the climb would never leave: the dispatch is skipped

        // Occlusion and pipeline statistics queries (command_queries.cpp). Vulkan allows one active query of a type
        // in a command buffer, and a query must begin and end in one, whereas the console counts each query with
        // its own begin/end counter pairs, so they nest and overlap. Here the queries open at once share segments:
        // one Vulkan query per stream, ended and begun again whenever the open queries change and at every cut.
        // Each D3D12 query's result is the sum of the segments it was open for, written to its heap slot.
        struct QueryStream
        {
            struct Range
            {
                VkQueryPool pool{VK_NULL_HANDLE};
                uint32_t first{0};
                uint32_t count{0};
                uint32_t ordinal{0}; // of its first query
            };
            VkQueryPool pool{VK_NULL_HANDLE}; // from Device::query_segment_pools, given back once `cb` completes
            uint32_t next{0};                 // its next unused query
            std::optional<uint32_t> active{}; // the ordinal of the segment begun in `cb`
            std::vector<Range> ranges{};      // the segments recorded since the last flushQueries, by ordinal
            uint32_t ordinals{0};
        };
        struct QueryJob
        {
            uint64_t dst{0}; // heap slot address
            uint32_t stream{0};
            uint32_t flags{0}; // query_sum.comp Job::flags
            std::vector<uint32_t> segments{};
        };
        static constexpr uint32_t kQueryStreamOcclusion = 0;  // both occlusion types
        static constexpr uint32_t kQueryStreamStatistics = 1; // pipeline statistics
        std::array<QueryStream, 2> query_streams{};
        std::vector<QueryJob> query_jobs{};         // sums flushQueries writes
        ExecState* exec_state{nullptr};             // the state runStream translates with (its open queries)
        uint32_t openQueryCount() const noexcept;
        void openQuerySegments();
        void closeQuerySegments(uint32_t stream);
        void addQueryJob(QueryJob job);
        void flushQueries();
        void dropOpenQueries(ExecState& st);
        void query(const Cmd& c);
        void resolveQuery(const Cmd& c);

        // SetPredication (command_queries.cpp): VK_EXT_conditional_rendering reads 32 bits, so the 64-bit predicate
        // is reduced to 0 or 1 in a data arena word (again in each command buffer: the arena goes with it), and
        // conditional rendering spans each title draw or dispatch alone, never the translation's own work.
        VkBuffer predicate_buffer{VK_NULL_HANDLE}; // the reduced predicate in `cb`, if any
        VkDeviceSize predicate_offset{0};
        void setPredication(const Cmd& c, ExecState& st);
        void reducePredicate();
        bool beginPredicated();
        struct Predicated
        {
            Translation& tr;
            bool active;
            explicit Predicated(Translation& t) : tr(t), active(t.beginPredicated()) {}
            Predicated(const Predicated&) = delete;
            Predicated& operator=(const Predicated&) = delete;
            ~Predicated() { end(); }
            void end()
            {
                if (std::exchange(active, false))
                {
                    tr.vk.vkCmdEndConditionalRenderingEXT(tr.cb);
                }
            }
        };

        // --- Descriptor, arena, bindless, and image upload methods (command_descriptors.cpp) ---
        std::pair<uint8_t*, uint64_t> allocateSpill(uint64_t bytes);
        void bindDescriptorBuffers();
        bool prepareBindless(const ExecState& st, bool need_res, bool need_smp, bool has_storage_writes,
                             const VkGuestImage* ds_written = nullptr);
        bool reserveDescriptors(std::span<const std::pair<VkDeviceSize, VkDeviceSize>> sets);
        uint8_t* allocateDescriptors(VkDeviceSize size, VkDeviceSize layout_size, VkDeviceSize& offset);
        uint8_t* allocateData(VkDeviceSize size, VkDeviceAddress& address);
        size_t descriptorSize(VkDescriptorType t) const noexcept;
        VkImageView imageView(const shader::ResourceBinding& b, const uint32_t* hw);
        void writeDescriptor(uint8_t* dst, const shader::ResourceBinding& b, const uint32_t* hw,
                             uint32_t* typed_entry = nullptr);
        bool tableInHeap(uint64_t at, uint32_t bytes);
        static uint64_t tableBase(const ExecState& st, const RootState& roots, const shader::RootLayoutEntry& rl);
        static bool isTableEntry(uint32_t root_type) noexcept;
        const uint32_t* tableDescriptor(const ExecState& st, const RootState& roots,
                                        const shader::NativeProgram& program, const shader::ResourceBinding& b,
                                        uint32_t element);
        uint64_t rootDescriptorVa(const RootState& roots, const shader::NativeProgram& program,
                                  const shader::ResourceBinding& b);
        bool isRootCbv(const RootState& roots, const shader::NativeProgram& program,
                       const shader::ResourceBinding& b) const noexcept;
        void writeRootDescriptor(uint8_t* dst, const RootState& roots, const shader::NativeProgram& program,
                                 const shader::ResourceBinding& b, uint64_t va, uint32_t* typed_entry = nullptr);
        std::optional<VkGpuRange> guestAddressTable(VkDeviceSize& bytes);
        void writeAddressTable(uint8_t* dst, const shader::ResourceBinding& b);
        void writeStorageBufferAt(uint8_t* dst, VkDeviceAddress address, VkDeviceSize range);
        bool writeSet(const ExecState& st, const RootState& roots, const shader::NativeProgram& program,
                      const shader::ResourcePlan& plan, VkDeviceSize extent, VkDeviceSize layout_size,
                      const std::vector<VkDeviceSize>& offsets, const std::vector<uint32_t>& counts,
                      VkDeviceSize& set_offset);
        void writeTypedBufferTable(uint8_t* dst, const std::vector<uint32_t>& words);
        void userData(const ExecState& st, const RootState& roots, const shader::NativeProgram& program, uint32_t* out,
                      uint32_t dwords);
        void flushPendingImages(bool allow_cut);
        void flushPending();

        // --- Graphics rendering, dynamic state, draws, clears, and tracing (command_graphics.cpp) ---
        template <typename Shaders>
        void dumpWindowTargets(const Shaders& shaders, const Cmd& c, const char* tag);
        void traceHeapImages(uint32_t draw, const shader::NativeProgram& ps, const std::filesystem::path& dir,
                             bool readback);
        void traceBoundRootSignature(const PipelineStateObj& pso, const RootSignatureObj* bound);
        void traceIndirectDraw(const std::vector<const GraphicsShader*>& shaders, const Cmd& c,
                               const GraphicsState& g);
        void traceDraw(const GraphicsPipeline& p, const std::vector<const GraphicsShader*>& shaders, const Cmd& c,
                       const GraphicsState& g);
        void logDraw(const ExecState& st, const GraphicsPipeline& p, const std::vector<const GraphicsShader*>& shaders,
                     const Cmd& c);
        void endRendering();
        void orderAttachments();
        Attachment target(const TargetViewDescriptor& v, bool depth_view);
        bool beginRendering(const GraphicsState& g);
        void setGraphicsState(const ExecState& st, const GraphicsPipeline& p);
        void draw(const ExecState& st, const Cmd& c, const CommandListStream* list);
        bool bindIndexBuffer(const GraphicsState& g);
        void drawIndirect(const ExecState& st, const Cmd& c);
        void executeIndirect(const ExecState& st, const Cmd& c);
        // Generated commands (command_indirect.cpp): records the expansion of the argument records (outside a
        // rendering scope, before the shaders of the command are bound), then executes the generated stream.
        std::optional<GeneratedIndirect> prepareGeneratedCommands(const ExecState& st, const Cmd& c, bool compute);
        void executeGeneratedCommands(const GeneratedIndirect& g, std::span<const VkShaderEXT> shaders,
                                      VkShaderStageFlags stages);
        void clearRtv(const Cmd& c, const CommandListStream& list);
        void clearDsv(const Cmd& c, const CommandListStream& list);
        void clearUav(const Cmd& c, const CommandListStream& list);
        void clearRects(const Attachment& a, const VkImageAspectFlags* depth_aspects, VkClearColorValue color,
                        VkClearDepthStencilValue ds, const Cmd& c, const CommandListStream& list, size_t skip);

        // --- Compute, copies, waits, splitting, and command dispatch (command_execute.cpp) ---
        void mark(const Cmd& c);
        void profileMark(const Cmd& c, const ExecState& st);
        void maybeSplit();
        void boundReadbacks();
        uint64_t submitPiece(VkQueueState& q);
        bool cut();
        void waitValue(const Cmd& c);
        void fullBarrier(VkPipelineStageFlags2 dst_stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         VkAccessFlags2 dst_access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        void orderCopies();
        static uint32_t maxUserDataDword(const shader::NativeProgram& program) noexcept;
        void dispatch(const ExecState& st, const Cmd& c);
        int bvhBefore(const ExecState& st, const Cmd& c, const shader::NativeProgram& program);
        void bvhAfter(int role, const ExecState& st, const Cmd& c, const shader::NativeProgram& program,
                      const std::vector<RootRange>& ranges);
        void writeValue(const Cmd& c);
        void copy(const Cmd& c);
        void copyTexture(const TextureCopyPayload& p);
        // native_rt.cpp
        void buildAccelerationStructures(const Cmd& c, const CommandListStream& list);
        void copyAccelerationStructure(const Cmd& c);
        size_t runStream(const CommandListStream& stream, bool minimal_state, bool is_start, ExecState& st,
                         size_t start_cmd = 0);
        void runOne(const Cmd& c, const CommandListStream& list, ExecState& st);

        template <class T>
        static std::vector<T> payload(const CommandListStream& list, const Cmd& c, size_t n)
        {
            std::vector<T> out(n);
            std::memcpy(out.data(), list.data.data() + c.data_offset, n * sizeof(T));
            return out;
        }
    };
} // namespace ame::xbox::d3d12
