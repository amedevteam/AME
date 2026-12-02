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
#include <functional>
#include <memory>
#include <optional>
#include <span>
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
    };

    // Adds a list's programs and marks from `programs_from` / `marks_from` on to its crumb (keyed by `tag`, made on
    // the first call), so a list cut into several submissions is reported while its later pieces are recorded.
    void publishCrumb(VkQueueState& q, uint32_t tag, uint64_t value,
                      const std::vector<const shader::NativeProgram*>& programs, size_t programs_from,
                      const std::vector<GpuMark>& marks, size_t marks_from, bool first);

    void enqueueCompletions(VkBackend& vk, VkQueueState& q, uint64_t value, std::vector<std::function<void()>> fns);

    // A traced frame (PassDump): dumps what a submission wrote once it completes (the readback waits on the queue).
    // Called without queue.submit_mutex.
    void dumpSubmission(Device& dev, VkQueueState& q, uint64_t value, std::vector<VkGuestImage*>& touched,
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

    struct ExecState
    {
        D3dRef<PipelineStateObj> pso{}; // compute PSO for dispatches
        D3dRef<PipelineStateObj> gfx_pso{};
        RootState compute{};
        RootState graphics{};
        GraphicsState gfx{};
        uint64_t resource_heap{0}; // SetDescriptorHeaps bases
        uint64_t sampler_heap{0};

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

    // Texel size of the colour formats the view code produces (0 = unknown / block compressed).
    inline uint32_t vkFormatBytes(VkFormat f) noexcept
    {
        switch (f)
        {
        case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8_SRGB: return 1;
        case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8_SRGB: case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16_SINT: case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_R5G6B5_UNORM_PACK16:
        case VK_FORMAT_A1R5G5B5_UNORM_PACK16: case VK_FORMAT_A4R4G4B4_UNORM_PACK16: case VK_FORMAT_D16_UNORM: return 2;
        case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM: case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R16G16B16A16_SFLOAT: case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32_SFLOAT: return 8;
        case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32_SINT: case VK_FORMAT_R32G32B32_SFLOAT: return 12;
        case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT: case VK_FORMAT_R32G32B32A32_SFLOAT: return 16;
        case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SNORM: case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SRGB: case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_SNORM:
        case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT: case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_A2B10G10R10_UINT_PACK32: case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_D24_UNORM_S8_UINT: return 4;
        default: return 0;
        }
    }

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
        std::vector<std::pair<uint64_t, uint64_t>> traced_buffers{}; // (va, bytes) of its buffer descriptors
        std::vector<const VkGuestImage*> window_srvs{};               // images of the window draw being dumped
        const GraphicsPipeline* window_pipeline{nullptr};
        std::deque<std::string> recent_root_cmds{}; // AME_TRACE_ROOT_TABLES: root argument calls since the last draws
        void noteRootCmd(const char* what, const Cmd& c);
        std::vector<std::unique_ptr<ImageReadback>> draw_readbacks{};

        uint32_t st_topology{0};
        const shader::NativeProgram* set_program{nullptr};    // the program writeSet fills a set for (logs)
        std::vector<const shader::NativeProgram*> programs{}; // in order of use, for the device-loss report

        // AME_GPU_MARKERS: the commands a marker follows, and the tag (submission value) the markers carry.
        std::vector<GpuMark> marks{};
        uint32_t mark_tag{0};
        VkQueueState* mark_queue{nullptr};
        std::array<uint32_t, 3> mark_args{}; // the next mark's GpuMark::args
        uint32_t mark_snapshot{0};           // and its GpuMark::indirect_snapshot

        GpuProfileSegmentPtr profile{}; // AME_GPU_PROFILE: the timestamps of `cb`

        // VkBackend::submitSplitDraws and memory waits: the work recorded so far goes to the GPU as its own
        // submission, and recording continues in a new command buffer. Not inside a query, which must begin and
        // end in one command buffer. Barriers in later pieces still order against earlier ones (submission order).
        VkQueueState* split_queue{nullptr};
        uint64_t vq_id{0};
        VkSemaphore vq_timeline{VK_NULL_HANDLE};
        std::atomic<uint64_t>* vq_submitted{nullptr};
        std::deque<uint64_t>* batch_write_ids{nullptr};
        std::vector<std::pair<uint64_t, uint64_t>> segment_writes{}; // (entry_id, va) translated in `cb`
        uint32_t split_draws{0};
        uint32_t draws_since_split{0};
        uint32_t open_queries{0};
        uint32_t piece_index{0};
        uint32_t piece_work{0}; // commands recorded into `cb` that do work
        std::vector<std::pair<VkSemaphore, uint64_t>> waits{}; // for the submission of `cb`
        std::shared_ptr<void> batch_keepalive{}; // keeps PreparedBatch alive until split pieces retire
        std::optional<std::pair<MemoryWait, uint64_t>> paused_wait{}; // set when a memory wait parks on CPU
        bool published{false};        // the list has a crumb (publishCrumb)
        size_t published_programs{0}; // already in it
        size_t published_marks{0};

        const std::vector<TableRemap>* table_remaps{nullptr}; // of the stage writeSet fills, if any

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

        // --- Descriptor, arena, bindless, and image upload methods (command_descriptors.cpp) ---
        std::pair<uint8_t*, uint64_t> allocateSpill(uint64_t bytes);
        void bindDescriptorBuffers();
        bool prepareBindless(const ExecState& st, bool need_res, bool need_smp, bool has_storage_writes);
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
                                 const shader::ResourceBinding& b, uint64_t va);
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
        void clearRtv(const Cmd& c, const CommandListStream& list);
        void clearDsv(const Cmd& c, const CommandListStream& list);
        void clearUav(const Cmd& c, const CommandListStream& list);
        void clearRects(const Attachment& a, const VkImageAspectFlags* depth_aspects, VkClearColorValue color,
                        VkClearDepthStencilValue ds, const Cmd& c, const CommandListStream& list, size_t skip);

        // --- Compute, copies, queries, waits, splitting, and command dispatch (command_execute.cpp) ---
        void mark(const Cmd& c);
        void profileMark(const Cmd& c, const ExecState& st);
        void maybeSplit();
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
        void query(const Cmd& c);
        void resolveQuery(const Cmd& c);
        void copy(const Cmd& c);
        void copyTexture(const TextureCopyPayload& p);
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
