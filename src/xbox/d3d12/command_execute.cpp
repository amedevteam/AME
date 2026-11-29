// ExecuteCommandLists: recorded D3D12 command lists to Vulkan command buffers.

#include "platform/host_vm.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/frame_dump.hpp"
#include "xbox/d3d12/memory_wait.hpp"
#include "xbox/d3d12/texture_layout.hpp"
#include "xbox/hle_modules.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <thread>

namespace ame::xbox::d3d12
{
    namespace
    {
        using Cmd = RecordedCommand;

        // A command followed by a GPU marker, and the end of the programs it used in translation::programs.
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
        };

        // The programs of each queue's recent submissions: after a device loss, the first submission a queue did not
        // complete names the programs that may have faulted. Programs stay alive while their lists are unretired.
        struct SubmissionCrumb
        {
            uint64_t value{0};
            uint32_t tag{0}; // the low 16 bits of its first submission's value (its GPU markers carry it)
            std::vector<const shader::NativeProgram*> programs{};
            std::vector<GpuMark> marks{};
        };

        struct SubmissionCrumbs
        {
            std::mutex mutex;
            std::map<VkQueueState*, std::deque<SubmissionCrumb>> queues;
        };

        SubmissionCrumbs& crumbs()
        {
            static SubmissionCrumbs c;
            return c;
        }

        // Adds a list's programs and marks from `programs_from` / `marks_from` on to its crumb (keyed by `tag`, made on
        // the first call), so a list cut into several submissions is reported while its later pieces are recorded.
        void publishCrumb(VkQueueState& q, uint32_t tag, uint64_t value, const std::vector<const shader::NativeProgram*>& programs,
                           size_t programs_from, const std::vector<GpuMark>& marks, size_t marks_from, bool first)
        {
            auto& c = crumbs();
            std::lock_guard lock(c.mutex);
            auto& subs = c.queues[&q];
            if (first || subs.empty() || subs.back().tag != tag)
            {
                subs.push_back({0, tag, {}, {}});
                if (subs.size() > 16)
                {
                    subs.pop_front();
                }
            }
            SubmissionCrumb& sub = subs.back();
            sub.value = value;
            sub.programs.insert(sub.programs.end(), programs.begin() + static_cast<ptrdiff_t>(programs_from), programs.end());
            sub.marks.insert(sub.marks.end(), marks.begin() + static_cast<ptrdiff_t>(marks_from), marks.end());
        }

        template <class T>
        void logOnce(std::atomic<bool>& flag, const char* fmt, T arg)
        {
            if (!flag.exchange(true))
            {
                AME_LOG_WARN("d3d12_xs", fmt, arg);
            }
        }

        constexpr uint32_t kMaxVertexBuffers = 32;
        constexpr uint32_t kTimestampQueries = 4096;
        constexpr VkPipelineStageFlags2 kAttachmentStages = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                                            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        constexpr uint32_t kWriteValueGpuTimestamp = 0x1;    // D3D12XBOX_WRITE_VALUE_BOP_FLAG_GPU_TIMESTAMP
        constexpr uint32_t kWriteValueSystemTimestamp = 0x2; // D3D12XBOX_WRITE_VALUE_BOP_FLAG_SYSTEM_TIMESTAMP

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

        VkPrimitiveTopology vkTopology(uint32_t t) noexcept
        {
            switch (t)
            {
            case 1: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
            case 2: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
            case 3: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
            case 5: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
            case kTopologyTriangleFan: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
            case 10: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
            case 11: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
            case 12: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
            case 13: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
            default: return t >= 33 && t <= 64 ? VK_PRIMITIVE_TOPOLOGY_PATCH_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            }
        }

        bool stripTopology(VkPrimitiveTopology t) noexcept
        {
            return t == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP || t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ||
                   t == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY ||
                   t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
        }

        VkBlendFactor vkBlend(uint32_t b) noexcept
        {
            switch (b)
            {
            case 1: return VK_BLEND_FACTOR_ZERO;
            case 3: return VK_BLEND_FACTOR_SRC_COLOR;
            case 4: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
            case 5: return VK_BLEND_FACTOR_SRC_ALPHA;
            case 6: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            case 7: return VK_BLEND_FACTOR_DST_ALPHA;
            case 8: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
            case 9: return VK_BLEND_FACTOR_DST_COLOR;
            case 10: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
            case 11: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
            case 14: return VK_BLEND_FACTOR_CONSTANT_COLOR;
            case 15: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
            case 16: return VK_BLEND_FACTOR_SRC1_COLOR;
            case 17: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
            case 18: return VK_BLEND_FACTOR_SRC1_ALPHA;
            case 19: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
            case 20: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
            case 21: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
            default: return VK_BLEND_FACTOR_ONE;
            }
        }

        // An A8_UNORM target is backed by R8_UNORM (the PS exports alpha into both .r and .a). When moving the alpha
        // blend equation into the color slot, destination alpha lives in .r (attachment alpha is always 1) and
        // D3D12_BLEND_BLEND_FACTOR / SRC_ALPHA_SATURATE keep their alpha-slot semantics.
        VkBlendFactor a8ColorBlendFactor(VkBlendFactor f) noexcept
        {
            switch (f)
            {
            case VK_BLEND_FACTOR_DST_ALPHA: return VK_BLEND_FACTOR_DST_COLOR;
            case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
            case VK_BLEND_FACTOR_CONSTANT_COLOR: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
            case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
            case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE: return VK_BLEND_FACTOR_ONE;
            default: return f;
            }
        }

        VkBlendOp vkBlendOp(uint32_t op) noexcept
        {
            switch (op)
            {
            case 2: return VK_BLEND_OP_SUBTRACT;
            case 3: return VK_BLEND_OP_REVERSE_SUBTRACT;
            case 4: return VK_BLEND_OP_MIN;
            case 5: return VK_BLEND_OP_MAX;
            default: return VK_BLEND_OP_ADD;
            }
        }

        // D3D12_COMPARISON_FUNC (1 never .. 8 always) and D3D12_STENCIL_OP (1 keep .. 8 decr) are VkCompareOp /
        // VkStencilOp + 1. The Xbox-only stencil ops (9-16) have no Vulkan equivalent.
        VkCompareOp vkCompare(uint32_t f) noexcept
        {
            return f >= 1 && f <= 8 ? static_cast<VkCompareOp>(f - 1) : VK_COMPARE_OP_ALWAYS;
        }

        VkStencilOp vkStencilOp(uint32_t op) noexcept
        {
            return op >= 1 && op <= 8 ? static_cast<VkStencilOp>(op - 1) : VK_STENCIL_OP_KEEP;
        }

        VkImageViewType viewTypeFor(shader::ImageDim d) noexcept
        {
            switch (d)
            {
            case shader::ImageDim::d1: return VK_IMAGE_VIEW_TYPE_1D;
            case shader::ImageDim::d3: return VK_IMAGE_VIEW_TYPE_3D;
            case shader::ImageDim::cube: return VK_IMAGE_VIEW_TYPE_CUBE;
            case shader::ImageDim::d1_array: return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
            case shader::ImageDim::d2_array:
            case shader::ImageDim::d2_msaa_array: return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            default: return VK_IMAGE_VIEW_TYPE_2D;
            }
        }

        FormatClass classOf(shader::SampledType t) noexcept
        {
            return t == shader::SampledType::u32 ? FormatClass::uint
                   : t == shader::SampledType::i32 ? FormatClass::sint
                                                    : FormatClass::fp;
        }

        // Texel size of the colour formats the view code produces (0 = unknown / block compressed).
        uint32_t vkFormatBytes(VkFormat f) noexcept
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

        struct Attachment
        {
            VkGuestImage* image{nullptr};
            VkImageView view{VK_NULL_HANDLE};
            VkFormat format{VK_FORMAT_UNDEFINED};
            uint32_t width{0};
            uint32_t height{0};
            bool operator==(const Attachment& o) const noexcept { return view == o.view; }
        };

        void enqueueCompletions(VkBackend& vk, VkQueueState& q, uint64_t value,
                                std::vector<std::function<void()>> fns);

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
            // Images to make ready before the next draw/dispatch (collected while descriptors are written).
            std::vector<std::pair<VkGuestImage*, bool>> pending{};
            std::vector<VkGuestImage*> written{}; // storage images bound by the current draw/dispatch
            std::vector<std::function<void()>> completions{}; // CPU work once the submission has completed
            std::vector<VkGuestImage*> touched{};            // images written by this submission (frame dumps)
            // Per-submission compute spill chunks (retired only once the GPU completes this submission, P9).
            std::vector<std::unique_ptr<Device::SpillChunk>> spill_chunks{};

            std::pair<uint8_t*, uint64_t> allocateSpill(uint64_t bytes)
            {
                const uint64_t aligned = (std::max<uint64_t>(bytes, 64u) + 63u) & ~uint64_t{63};
                if (spill_chunks.empty() || spill_chunks.back()->used + aligned > spill_chunks.back()->size)
                {
                    auto chunk = dev.acquireSpillChunk(aligned);
                    if (!chunk)
                    {
                        return {nullptr, 0u};
                    }
                    spill_chunks.push_back(std::move(chunk));
                }
                Device::SpillChunk& c = *spill_chunks.back();
                const uint64_t offset = c.used;
                c.used += aligned;
                uint8_t* ptr = c.base + offset;
                return {ptr, reinterpret_cast<uint64_t>(ptr)};
            }
            // A traced frame (PassDump::draws): the colour targets after each draw, read once the submission is done.
            bool trace_draws{false};
            uint32_t traced_draws{0};
            std::vector<const VkGuestImage*> traced_images{}; // sampled or stored by the draw being traced
            std::vector<std::unique_ptr<ImageReadback>> draw_readbacks{};

            void traceDraw(const GraphicsPipeline& p, const std::vector<const GraphicsShader*>& shaders, const Cmd& c,
                            const GraphicsState& g)
            {
                endRendering();
                const uint32_t index = traced_draws++;
                std::string desc;
                for (const GraphicsShader* sh : shaders)
                {
                    char part[64];
                    std::snprintf(part, sizeof(part), " %s %016llx",
                                  sh->stage == VK_SHADER_STAGE_FRAGMENT_BIT ? "PS"
                                  : sh->stage == VK_SHADER_STAGE_GEOMETRY_BIT ? "GS"
                                  : sh->stage == VK_SHADER_STAGE_MESH_BIT_EXT ? "MS"
                                                                              : "VS",
                                  static_cast<unsigned long long>(shader::programCodeHash(sh->program.code)));
                    desc += part;
                }
                for (size_t i = 0; i < colors.size(); ++i)
                {
                    const Attachment& a = colors[i];
                    if (!a.image)
                    {
                        continue;
                    }
                    char part[96];
                    std::snprintf(part, sizeof(part), " RT%zu %011llx %ux%u f%d", i,
                                  static_cast<unsigned long long>(a.image->desc.va), a.width, a.height, a.format);
                    desc += part;
                    const VkImageDesc& d = a.image->desc;
                    if (d.type != VK_IMAGE_TYPE_2D || d.samples != VK_SAMPLE_COUNT_1_BIT || !frameDumpSupported(d.format))
                    {
                        continue;
                    }
                    if (auto rb = recordReadback(vk, cb, a.image->image, d.format, d.width, d.height))
                    {
                        char name[64];
                        std::snprintf(name, sizeof(name), "d%03u_rt%zu_%011llx.png", index, i,
                                      static_cast<unsigned long long>(d.va));
                        rb->name = name;
                        rb->what = "draw target";
                        draw_readbacks.push_back(std::move(rb));
                    }
                }
                // Images: VA, size, format, and G when the GPU produced the contents (C: uploaded from guest memory).
                for (const VkGuestImage* img : std::exchange(traced_images, {}))
                {
                    char part[96];
                    std::snprintf(part, sizeof(part), " tex %011llx %ux%u f%d %s",
                                  static_cast<unsigned long long>(img->desc.va), img->desc.width, img->desc.height,
                                  img->desc.format, img->gpu_written ? "G" : "C");
                    desc += part;
                }
                // Vertex inputs: location, Vulkan format, offset, slot, the slot's stride and its first vertex.
                for (const auto& a : p.attributes)
                {
                    const VertexBufferView& v = g.vertex_buffers[a.binding];
                    char part[160];
                    int n = std::snprintf(part, sizeof(part), " in%u f%d +%u slot%u stride %u size %u", a.location,
                                          a.format, a.offset, a.binding, v.stride_in_bytes, v.size_in_bytes);
                    if (v.buffer_location && a.offset + 16 <= v.size_in_bytes)
                    {
                        const auto* b = reinterpret_cast<const uint8_t*>(v.buffer_location + a.offset);
                        n += std::snprintf(part + n, sizeof(part) - n, " [%02x%02x%02x%02x %02x%02x%02x%02x]", b[0], b[1],
                                           b[2], b[3], b[4], b[5], b[6], b[7]);
                    }
                    desc += part;
                }
                AME_LOG_INFO("d3d12_xs", "frame dump: draw %u op %u topology %u pso %p:%s", index,
                             static_cast<unsigned>(c.op), st_topology, static_cast<const void*>(&p), desc.c_str());
            }
            uint32_t st_topology{0};
            const shader::NativeProgram* set_program{nullptr}; // the program writeSet fills a set for (logs)
            std::vector<const shader::NativeProgram*> programs{}; // in order of use, for the device-loss report
            // AME_GPU_MARKERS: the commands a marker follows, and the tag (submission value) the markers carry.
            std::vector<GpuMark> marks{};
            uint32_t mark_tag{0};
            VkQueueState* mark_queue{nullptr};
            std::array<uint32_t, 3> mark_args{}; // the next mark's GpuMark::args
            uint32_t mark_snapshot{0};           // and its GpuMark::indirectSnapshot

            void mark(const Cmd& c)
            {
                if (!mark_queue || marks.size() >= 0xFFFF)
                {
                    return;
                }
                GpuMark m{c.op, static_cast<uint32_t>(programs.size()), std::exchange(mark_args, {})};
                if (c.op == Cmd::Kind::execute_indirect)
                {
                    m.indirect_args = c.b;
                    m.indirect_count = c.size;
                    m.indirect_stride = reinterpret_cast<const CommandSignatureObj*>(c.a)->byte_stride;
                    m.args = {c.count, 0, 0};
                    m.indirect_snapshot = std::exchange(mark_snapshot, 0u);
                }
                marks.push_back(m);
                vk.writeMarker(cb, *mark_queue, (mark_tag << 16) | static_cast<uint32_t>(marks.size()));
            }

            // VkBackend::submitSplitDraws and memory waits: the work recorded so far goes to the GPU as its own
            // submission, and recording continues in a new command buffer. Not inside a query, which must begin and
            // end in one command buffer. Barriers in later pieces still order against earlier ones (submission order).
            VkQueueState* split_queue{nullptr};
            uint32_t split_draws{0};
            uint32_t draws_since_split{0};
            uint32_t open_queries{0};
            uint32_t piece_work{0}; // commands recorded into `cb` that do work
            std::vector<std::pair<VkSemaphore, uint64_t>> waits{}; // for the submission of `cb`
            std::shared_ptr<void> batch_keepalive{}; // keeps PreparedBatch alive until split pieces retire
            bool wrote_values{false}; // at least one Write*BottomOfPipeX recorded into `cb`
            std::optional<std::pair<MemoryWait, uint64_t>> paused_wait{}; // set when a memory wait parks on CPU
            bool published{false};        // the list has a crumb (publishCrumb)
            size_t published_programs{0}; // already in it
            size_t published_marks{0};

            void maybeSplit()
            {
                if (split_queue && split_draws != 0 && ++draws_since_split >= split_draws && open_queries == 0)
                {
                    cut();
                }
            }

            bool cut()
            {
                VkCommandBuffer next = vk.beginCommands(*split_queue);
                if (next == VK_NULL_HANDLE)
                {
                    return false;
                }
                draws_since_split = 0;
                piece_work = 0;
                fullBarrier(VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT);
                vkEndCommandBuffer(cb);
                const VkCommandBuffer piece = cb;
                VkBackend& backend = vk;
                VkQueueState& q = *split_queue;
                auto piece_arenas = std::exchange(arenas, {});
                arena = nullptr;
                data_arena = nullptr;
                bound_res_pool = 0;
                bound_smp_pool = 0;
                auto piece_completions = std::exchange(completions, {});
                auto piece_spills = std::make_shared<std::vector<std::unique_ptr<Device::SpillChunk>>>(
                    std::exchange(spill_chunks, {}));
                auto keep = batch_keepalive;
                Device* dev_ptr = &dev;
                const uint64_t value =
                    backend.submit(q, std::span(&piece, 1), waits, {},
                                   [&backend, &q, piece, piece_arenas = std::move(piece_arenas), piece_spills, dev_ptr,
                                    keep = std::move(keep)] {
                                       backend.freeCommands(q, piece);
                                       for (auto* a : piece_arenas)
                                       {
                                           backend.releaseArena(a);
                                       }
                                       if (!piece_spills->empty())
                                       {
                                           dev_ptr->releaseSpillChunks(std::move(*piece_spills));
                                       }
                                   });
                waits.clear();
                publishCrumb(q, mark_tag, value, programs, published_programs, marks, published_marks, !published);
                published = true;
                published_programs = programs.size();
                published_marks = marks.size();
                if (!piece_completions.empty())
                {
                    enqueueCompletions(backend, q, value, std::move(piece_completions));
                }
                if (std::exchange(wrote_values, false))
                {
                    notifyMemoryWaiters();
                }
                // submit() subtracted only `piece` from recording, so `next` stayed counted throughout.
                cb = next;
                // As at the start of a list: the work after a memory wait reads what other queues wrote.
                recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                      VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
                return true;
            }

            // Wait32/64BitValueX: pass immediately, chain onto a known producer's GPU timeline semaphore, or pause
            // translation and park only this D3D12 queue on the CPU (never blocking a shared VkQueue).
            void waitValue(const Cmd& c)
            {
                if (open_queries != 0)
                {
                    static std::atomic<bool> logged{false};
                    logOnce(logged, "memory wait on 0x%llX inside a query ignored", static_cast<unsigned long long>(c.a));
                    return;
                }
                const MemoryWait w{.va = c.a, .bytes = c.count, .func = c.index, .reference = c.b, .mask = c.size};
                const WaitResolution res = resolveMemoryWait(vk, *split_queue, w);
                if (res.action == WaitResolution::Action::pass)
                {
                    fullBarrier();
                    return;
                }
                if (res.action == WaitResolution::Action::gpu_wait)
                {
                    if (res.wait_semaphore == split_queue->progress)
                    {
                        fullBarrier();
                        return;
                    }
                    if (piece_work != 0 && !cut())
                    {
                        return;
                    }
                    waits.emplace_back(res.wait_semaphore, res.wait_value);
                    return;
                }
                paused_wait = std::pair<MemoryWait, uint64_t>{w, res.same_queue_not_before};
            }
            const std::vector<TableRemap>* table_remaps{nullptr}; // of the stage writeSet fills, if any

            void fullBarrier(VkPipelineStageFlags2 dst_stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                              VkAccessFlags2 dst_access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT)
            {
                endRendering();
                recordMemoryBarrier(cb, dst_stage, dst_access);
                attachments_written = false;
                copies_written = false;
            }

            void endRendering()
            {
                if (rendering)
                {
                    vkCmdEndRendering(cb);
                    rendering = false;
                    attachments_written = true;
                }
            }

            // D3D12 orders render target and depth writes (and clears) of successive draws without barriers, but two
            // Vulkan rendering scopes over the same attachment are unordered: a scope that follows render target
            // writes or clears since the last barrier waits for them.
            bool attachments_written{false};
            // Copies run in order on the console's command processor, and the title rewrites the same bytes with
            // successive CopyBufferRegions; Vulkan copies are unordered without a barrier.
            bool copies_written{false};

            void orderCopies()
            {
                if (std::exchange(copies_written, true))
                {
                    recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                                          VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
                }
            }

            void orderAttachments()
            {
                if (!attachments_written)
                {
                    return;
                }
                attachments_written = false;
                VkMemoryBarrier2 mb{};
                mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                mb.srcStageMask = kAttachmentStages | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                mb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
                mb.dstStageMask = kAttachmentStages;
                mb.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                VkDependencyInfo di{};
                di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                di.memoryBarrierCount = 1;
                di.pMemoryBarriers = &mb;
                vkCmdPipelineBarrier2(cb, &di);
            }

            void bindDescriptorBuffers()
            {
                if (!arena)
                {
                    return;
                }
                std::array<VkDescriptorBufferBindingInfoEXT, 3> bis{};
                uint32_t n = 0;
                bis[n].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
                bis[n].address = arena->address;
                bis[n].usage =
                    VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT | VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
                ++n;
                res_pool_buf_index = 0;
                if (bound_res_pool != 0)
                {
                    res_pool_buf_index = n;
                    bis[n].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
                    bis[n].address = bound_res_pool;
                    bis[n].usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT;
                    ++n;
                }
                smp_pool_buf_index = 0;
                if (bound_smp_pool != 0)
                {
                    smp_pool_buf_index = n;
                    bis[n].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
                    bis[n].address = bound_smp_pool;
                    bis[n].usage = VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
                    ++n;
                }
                vk.vkCmdBindDescriptorBuffersEXT(cb, n, bis.data());
            }

            bool prepareBindless(const ExecState& st, bool need_res, bool need_smp, bool has_storage_writes)
            {
                if (!dev.bindless)
                {
                    return false;
                }
                bool rebind = false;
                if (need_res)
                {
                    const auto sr = dev.bindless->syncResourceHeap(st.resource_heap, bindless_sync_token,
                                                                   has_storage_writes, pending, written, completions);
                    if (sr.pool_address == 0)
                    {
                        return false;
                    }
                    cur_res_indir_addr = sr.indir_address;
                    cur_res_indir_size = sr.indir_size;
                    if (bound_res_pool != sr.pool_address)
                    {
                        bound_res_pool = sr.pool_address;
                        rebind = true;
                    }
                }
                if (need_smp)
                {
                    const auto sr = dev.bindless->syncSamplerHeap(st.sampler_heap, bindless_sync_token, completions);
                    if (sr.pool_address == 0)
                    {
                        return false;
                    }
                    cur_smp_indir_addr = sr.indir_address;
                    cur_smp_indir_size = sr.indir_size;
                    if (bound_smp_pool != sr.pool_address)
                    {
                        bound_smp_pool = sr.pool_address;
                        rebind = true;
                    }
                }
                if (rebind && arena)
                {
                    bindDescriptorBuffers();
                }
                return true;
            }

            // Ensures every set of a draw ({size, layout_size}) fits consecutively in the current descriptor arena so a
            // later stage cannot switch arenas behind an earlier stage's offset.
            bool reserveDescriptors(std::span<const std::pair<VkDeviceSize, VkDeviceSize>> sets)
            {
                const VkDeviceSize align = vk.descriptorSizes().offset_alignment;
                auto needed_end = [&](VkDeviceSize start) {
                    VkDeviceSize pos = start;
                    VkDeviceSize end = start;
                    for (const auto& [size, layout_size] : sets)
                    {
                        const VkDeviceSize off = (pos + align - 1) / align * align;
                        end = std::max(end, off + std::max(size, layout_size));
                        pos = off + size;
                    }
                    return end;
                };
                if (arena && needed_end(arena->used) <= arena->size)
                {
                    return true;
                }
                arena = vk.acquireArena(needed_end(0));
                if (!arena)
                {
                    return false;
                }
                arenas.push_back(arena);
                bindDescriptorBuffers();
                return true;
            }

            // `size` bytes are written and taken from the arena; the set's whole layout (`layout_size`) must still
            // lie inside the buffer (VUID-vkCmdSetDescriptorBufferOffsetsEXT-pOffsets-08126), so the bindings a
            // shader never reads may overlap later sets.
            uint8_t* allocateDescriptors(VkDeviceSize size, VkDeviceSize layout_size, VkDeviceSize& offset)
            {
                const VkDeviceSize align = vk.descriptorSizes().offset_alignment;
                const VkDeviceSize span = std::max(size, layout_size);
                if (arena)
                {
                    offset = (arena->used + align - 1) / align * align;
                    if (offset + span <= arena->size)
                    {
                        arena->used = offset + size;
                        return arena->mapped + offset;
                    }
                }
                arena = vk.acquireArena(span);
                if (!arena)
                {
                    return nullptr;
                }
                arenas.push_back(arena);
                bindDescriptorBuffers();
                offset = 0;
                arena->used = size;
                return arena->mapped;
            }

            // Shader-readable per-draw data (storage buffer arenas, released with the descriptor arenas).
            uint8_t* allocateData(VkDeviceSize size, VkDeviceAddress& address)
            {
                const VkDeviceSize align = vk.minStorageBufferAlignment();
                VkDeviceSize offset = data_arena ? (data_arena->used + align - 1) / align * align : 0;
                if (!data_arena || offset + size > data_arena->size)
                {
                    data_arena = vk.acquireArena(size, true);
                    if (!data_arena)
                    {
                        return nullptr;
                    }
                    arenas.push_back(data_arena);
                    offset = 0;
                }
                data_arena->used = offset + size;
                address = data_arena->address + offset;
                return data_arena->mapped + offset;
            }

            size_t descriptorSize(VkDescriptorType t) const noexcept
            {
                return vk.descriptorSizes().of(t);
            }

            // T# -> a view of the shadow image at its VA, of the class the shader declared.
            VkImageView imageView(const shader::ResourceBinding& b, const uint32_t* hw)
            {
                TextureDescriptor t{};
                if (!isPlausibleTextureDescriptor(hw, t))
                {
                    return VK_NULL_HANDLE;
                }
                const bool storage = b.kind == shader::ResourceKind::storage_image;
                const bool known = dev.isKnownTexture(t.va);
                const VkImageDesc want = dev.imageDescAt(t.va, &t);
                uint64_t span = want.layout && want.layout->size > 0 ? want.layout->size : 0u;
                if (span == 0u)
                {
                    const uint32_t block = want.block_compressed ? 4u : 1u;
                    const bool volume = want.type == VK_IMAGE_TYPE_3D;
                    const uint32_t layers = volume ? 1u : std::max(1u, want.layers);
                    const uint64_t bpe = std::max<uint64_t>(1u, want.texel_bytes);
                    for (uint32_t m = 0; m < std::max(1u, want.mips); ++m)
                    {
                        const uint64_t w = (std::max(1u, want.width >> m) + block - 1u) / block;
                        const uint64_t h = (std::max(1u, want.height >> m) + block - 1u) / block;
                        const uint64_t z = volume ? std::max(1u, want.depth >> m) : 1u;
                        const uint64_t mb = w * h * z * layers * bpe;
                        span = span > UINT64_MAX - mb ? UINT64_MAX : span + mb;
                    }
                    span = std::max<uint64_t>(span, 256u);
                }
                const XmemMappingState map_state = xmemRangeMappingState(t.va, span);
                if (!known && map_state != XmemMappingState::full)
                {
                    return VK_NULL_HANDLE;
                }
                if (known && map_state == XmemMappingState::unmapped)
                {
                    return VK_NULL_HANDLE;
                }
                VkGuestImage* img = dev.images->acquire(want, storage ? ImageRole::storage : ImageRole::sampled);
                if (!img)
                {
                    return VK_NULL_HANDLE;
                }
                pending.emplace_back(img, !storage || !img->gpu_written);
                if (trace_draws)
                {
                    traced_images.push_back(img);
                }
                if (storage)
                {
                    written.push_back(img);
                }
                VkFormat format = textureViewFormat(t);
                if (b.atomic_image)
                {
                    format = b.stype == shader::SampledType::i32 ? VK_FORMAT_R32_SINT : VK_FORMAT_R32_UINT;
                }
                else
                {
                    format = numericViewFormat(format, classOf(b.stype));
                }
                // Mutable views must keep the image's texel size.
                const uint32_t image_bytes = vkFormatBytes(img->desc.format);
                if (format == VK_FORMAT_UNDEFINED || (image_bytes && vkFormatBytes(format) != image_bytes))
                {
                    format = numericViewFormat(img->desc.format, classOf(b.stype));
                }
                const VkComponentMapping identity{};
                const VkComponentMapping comps = storage ? identity : textureViewComponents(t);
                const bool layered = t.type != kImgType3D;
                const uint32_t mip = t.base_level;
                const uint32_t mips = storage ? 1u : t.last_level - std::min(t.last_level, t.base_level) + 1u;
                const uint32_t layer = layered ? t.base_array : 0u;
                const uint32_t layers = layered ? t.depth - std::min(t.depth, t.base_array) + 1u : 1u;
                return dev.images->view(*img, viewTypeFor(b.dim), format, VK_IMAGE_ASPECT_COLOR_BIT, comps, mip, mips,
                                        layer, layers);
            }

            // Writes one Vulkan descriptor decoded from an RDNA2 descriptor; null when it cannot be resolved. With
            // `typed_entry` (a typed buffer lowered to a storage buffer, or a runtime-stride one), the entry gets the
            // V# words (shader::typed_buffer_table_layout); it stays zero when the descriptor does not resolve. For a
            // lowered typed buffer a misaligned V# base is bound from the aligned address below it, and the entry
            // gets that byte offset.
            void writeDescriptor(uint8_t* dst, const shader::ResourceBinding& b, const uint32_t* hw,
                                  uint32_t* typed_entry = nullptr)
            {
                const VkDescriptorType type = vkDescriptorType(b.kind);
                const size_t size = descriptorSize(type);
                VkDescriptorGetInfoEXT gi{};
                gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                gi.type = type;
                VkDescriptorAddressInfoEXT addr{};
                addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
                VkDescriptorImageInfo image{};
                image.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                VkSampler sampler = VK_NULL_HANDLE;
                bool resolved = false;
                const bool buffer_kind = type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                                         type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
                                         type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
                // A buffer binding of a bindless array also covers heap slots that hold image descriptors (T#: word 3
                // TYPE [31:28] is 8 or more), which the shader never reads as buffers. A V#'s TYPE [31:30] is 0
                // (Mesa gfx10-rsrc.json); importing a T# or non-descriptor data read as a V# only costs time.
                BufferDescriptor bd{};
                if (hw && buffer_kind && isPlausibleBufferDescriptor(hw, bd))
                {
                    if (bd.va && bd.bytes && dev.isGpuAddressMapped(bd.va, bd.bytes))
                    {
                        auto r = vk.resolve(bd.va, bd.bytes);
                        if (!r)
                        {
                            static std::mutex m;
                            static std::set<uint64_t> seen;
                            std::lock_guard lock(m);
                            if (seen.insert(reinterpret_cast<uint64_t>(hw)).second && seen.size() < 64)
                            {
                                AME_LOG_WARN("d3d12_xs",
                                             "unresolved V# at %p: %08X %08X %08X %08X (kind %u, user data %u, table "
                                             "offset %u, array stride %u, runtime stride %d, program %016llx)",
                                             static_cast<const void*>(hw), hw[0], hw[1], hw[2], hw[3],
                                             static_cast<unsigned>(b.kind), b.user_data_dword, b.table_offset_bytes,
                                             b.array_stride_bytes, b.runtime_stride ? 1 : 0,
                                             set_program ? static_cast<unsigned long long>(
                                                               shader::programCodeHash(set_program->code))
                                                         : 0ull);
                            }
                        }
                        if (r)
                        {
                            addr.address = r->address;
                            addr.range = bd.bytes;
                            if (typed_entry && type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                            {
                                // Imports start on a page, so the aligned address is still inside this one.
                                const VkDeviceSize delta =
                                    b.runtime_stride ? 0 : addr.address % vk.minStorageBufferAlignment();
                                addr.address -= delta;
                                addr.range += delta;
                                typed_entry[0] = hw[1];
                                typed_entry[1] = hw[2];
                                typed_entry[2] = hw[3];
                                typed_entry[3] = static_cast<uint32_t>(delta);
                            }
                            addr.format = type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ? VK_FORMAT_UNDEFINED
                                                                                     : vkFormatFromGfx10(bd.format);
                            resolved = (addr.address % vk.minStorageBufferAlignment()) == 0 &&
                                       (type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                                        vk.texelBufferFormat(addr.format, type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER));
                            if (!resolved)
                            {
                                static std::atomic<bool> logged{false};
                                logOnce(logged, "buffer descriptor 0x%llX unusable (misaligned or no texel buffer)",
                                         static_cast<unsigned long long>(bd.va));
                                if (typed_entry)
                                {
                                    std::fill_n(typed_entry, shader::typed_buffer_table_layout::kEntryWords, 0u);
                                }
                            }
                        }
                    }
                }
                else if (hw && type == VK_DESCRIPTOR_TYPE_SAMPLER)
                {
                    if (isPlausibleSamplerDescriptor(hw))
                    {
                        std::array<uint32_t, 8> key{hw[0], hw[1], hw[2], hw[3] & 0xC0000000u, 0u, 0u, 0u, 0u};
                        VkSamplerReductionModeCreateInfo reduction{};
                        VkSamplerCustomBorderColorCreateInfoEXT custom_border{};
                        std::array<float, 4> border{};
                        bool has_custom = false;
                        if ((hw[3] >> 30) == 3u && vk.customBorderColor() &&
                            dev.lookupSamplerBorderColor(reinterpret_cast<uint64_t>(hw), hw[3] & 0xFFFu, border))
                        {
                            std::memcpy(key.data() + 4, border.data(), sizeof(border));
                            has_custom = true;
                        }
                        const VkSamplerCreateInfo info = samplerInfoFromDescriptor(
                            key.data(), reduction, has_custom ? &custom_border : nullptr,
                            has_custom ? &border : nullptr);
                        sampler = dev.images->sampler(key, info);
                        resolved = sampler != VK_NULL_HANDLE;
                    }
                }
                else if (hw && !buffer_kind)
                {
                    image.imageView = imageView(b, hw);
                    resolved = image.imageView != VK_NULL_HANDLE;
                }
                if (resolved)
                {
                    switch (type)
                    {
                    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: gi.data.pStorageBuffer = &addr; break;
                    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: gi.data.pUniformTexelBuffer = &addr; break;
                    case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: gi.data.pStorageTexelBuffer = &addr; break;
                    case VK_DESCRIPTOR_TYPE_SAMPLER: gi.data.pSampler = &sampler; break;
                    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: gi.data.pSampledImage = &image; break;
                    default: gi.data.pStorageImage = &image; break;
                    }
                }
                else if (!vk.nullDescriptors() || type == VK_DESCRIPTOR_TYPE_SAMPLER)
                {
                    std::memset(dst, 0, size);
                    return;
                }
                // Unresolved bindings stay null (robustness2 nullDescriptor): reads return 0, writes are dropped.
                vk.vkGetDescriptorEXT(vk.device(), &gi, size, dst);
            }

            bool tableInHeap(uint64_t at, uint32_t bytes)
            {
                std::lock_guard lock(dev.mutex);
                for (const auto& [base, size] : dev.descriptor_heaps)
                {
                    if (at >= base && bytes <= size && at - base <= size - bytes)
                    {
                        return true;
                    }
                }
                static std::atomic<bool> logged{false};
                logOnce(logged, "descriptor table entry 0x%llX is outside every descriptor heap",
                         static_cast<unsigned long long>(at));
                return false;
            }

            // The address a table-like root entry (table, resource heap, sampler heap) puts in user data.
            static uint64_t tableBase(const ExecState& st, const RootState& roots, const shader::RootLayoutEntry& rl)
            {
                switch (rl.root_type)
                {
                case shader::root_entry::table:
                    return rl.root_slot < roots.params.size() ? roots.params[rl.root_slot].table : 0;
                case shader::root_entry::resource_heap: return st.resource_heap;
                case shader::root_entry::sampler_heap: return st.sampler_heap;
                default: return 0;
                }
            }

            static bool isTableEntry(uint32_t root_type) noexcept
            {
                return root_type == shader::root_entry::table || root_type == shader::root_entry::resource_heap ||
                       root_type == shader::root_entry::sampler_heap;
            }

            const uint32_t* tableDescriptor(const ExecState& st, const RootState& roots,
                                             const shader::NativeProgram& program, const shader::ResourceBinding& b,
                                             uint32_t element)
            {
                if (b.has_inline_desc)
                {
                    return b.inline_desc.data();
                }
                if (b.is_fallback || b.is_oracle_builtin || b.is_root_descriptor)
                {
                    return nullptr;
                }
                for (const auto& rl : program.root_layout)
                {
                    if (isTableEntry(rl.root_type) && rl.first_user_data_dword == b.user_data_dword)
                    {
                        const uint64_t base = tableBase(st, roots, rl);
                        if (base == 0)
                        {
                            return nullptr;
                        }
                        uint32_t offset = b.table_offset_bytes;
                        if (table_remaps)
                        {
                            for (const TableRemap& r : *table_remaps)
                            {
                                if (r.user_data_dword == b.user_data_dword && r.from_bytes == offset)
                                {
                                    offset = r.to_bytes;
                                    break;
                                }
                            }
                        }
                        const uint64_t at = base + offset + uint64_t(element) * b.array_stride_bytes;
                        const uint32_t desc_bytes = std::clamp<uint32_t>(uint32_t(b.descriptor_dwords) * 4u, 16u, 32u);
                        return tableInHeap(at, desc_bytes) ? reinterpret_cast<const uint32_t*>(at) : nullptr;
                    }
                }
                return nullptr;
            }

            // Root CBV/SRV/UAV: the VA the root argument holds, plus the binding's constant offset.
            uint64_t rootDescriptorVa(const RootState& roots, const shader::NativeProgram& program,
                                        const shader::ResourceBinding& b)
            {
                for (const auto& rl : program.root_layout)
                {
                    if (rl.root_type == shader::root_entry::descriptor && rl.first_user_data_dword == b.user_data_dword)
                    {
                        if (rl.root_slot >= roots.params.size() || roots.params[rl.root_slot].va == 0)
                        {
                            return 0;
                        }
                        return roots.params[rl.root_slot].va + b.table_offset_bytes;
                    }
                }
                return 0;
            }

            // A storage buffer at a root VA. Root descriptors carry no size (D3D12 does not bounds-check them), so
            // the range is the largest of 64 KiB (a CBV's limit), the rest of its 64 KiB page or 4 bytes that imports.
            void writeRootDescriptor(uint8_t* dst, const shader::ResourceBinding& b, uint64_t va)
            {
                const VkDescriptorType type = vkDescriptorType(b.kind);
                const size_t size = descriptorSize(type);
                VkDescriptorAddressInfoEXT addr{};
                addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
                if (va && type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                {
                    constexpr uint64_t kPage = 64 * 1024;
                    for (const uint64_t range : {kPage, kPage - (va % kPage), uint64_t{4}})
                    {
                        if (auto r = vk.resolve(va, range))
                        {
                            addr.address = r->address;
                            addr.range = range;
                            break;
                        }
                    }
                }
                if (addr.address == 0 || addr.address % vk.minStorageBufferAlignment() != 0)
                {
                    if (addr.address != 0)
                    {
                        static std::atomic<bool> logged{false};
                        logOnce(logged, "root descriptor VA 0x%llX is misaligned for a storage buffer",
                                 static_cast<unsigned long long>(va));
                    }
                    writeDescriptor(dst, b, nullptr);
                    return;
                }
                VkDescriptorGetInfoEXT gi{};
                gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                gi.type = type;
                gi.data.pStorageBuffer = &addr;
                vk.vkGetDescriptorEXT(vk.device(), &gi, size, dst);
            }

            // The guest VA -> device address table of a program with raw global addresses. Those addresses can reach
            // any buffer resource, so every live one is imported first (each resolve after the first is a lookup).
            void writeAddressTable(uint8_t* dst, const shader::ResourceBinding& b)
            {
                std::vector<std::pair<uint64_t, uint64_t>> ranges;
                std::vector<std::pair<uint64_t, uint64_t>> heaps;
                const uint64_t backend_generation = vk.importGeneration();
                uint64_t memory_generation = 0;
                bool import = false;
                {
                    std::lock_guard lock(dev.mutex);
                    memory_generation = dev.memory_generation;
                    import = memory_generation != dev.imported_memory_generation ||
                             backend_generation != dev.imported_backend_generation;
                }
                if (import)
                {
                    std::lock_guard lock(dev.mutex);
                    for (const auto& [va, r] : dev.buffers)
                    {
                        if (!r.import_failed)
                        {
                            ranges.emplace_back(va, r.size);
                        }
                    }
                    // Programs also read descriptor words as data through the table (a V# base turned into a BVH
                    // T#, s_load from a table address plus a dynamic offset). Only shader-visible heaps can be
                    // reached, and those are the ones allocated below 4 GiB.
                    for (const auto& h : dev.descriptor_heaps)
                    {
                        if (h.first + h.second <= (uint64_t{1} << 32))
                        {
                            heaps.push_back(h);
                        }
                    }
                }
                std::vector<uint64_t> failed;
                for (const auto& [va, size] : ranges)
                {
                    if (!vk.resolve(va, size))
                    {
                        failed.push_back(va);
                    }
                }
                for (const auto& [va, size] : heaps)
                {
                    vk.resolve(va, size);
                }
                if (import)
                {
                    std::lock_guard lock(dev.mutex);
                    dev.imported_memory_generation = memory_generation;
                    dev.imported_backend_generation = vk.importGeneration();
                }
                if (!failed.empty())
                {
                    std::lock_guard lock(dev.mutex);
                    for (const uint64_t va : failed)
                    {
                        if (auto it = dev.buffers.find(va); it != dev.buffers.end())
                        {
                            it->second.import_failed = true;
                        }
                    }
                }
                VkDeviceSize bytes = 0;
                const auto table = vk.addressTable(&bytes);
                if (!table)
                {
                    static std::atomic<bool> logged{false};
                    logOnce(logged, "the guest address table (%s) could not be built; raw global addresses read 0", vk.deviceName().c_str());
                    writeDescriptor(dst, b, nullptr);
                    return;
                }
                VkDescriptorAddressInfoEXT addr{};
                addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
                addr.address = table->address;
                addr.range = bytes;
                VkDescriptorGetInfoEXT gi{};
                gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                gi.data.pStorageBuffer = &addr;
                vk.vkGetDescriptorEXT(vk.device(), &gi, descriptorSize(gi.type), dst);
            }

            void writeStorageBufferAt(uint8_t* dst, VkDeviceAddress address, VkDeviceSize range)
            {
                const size_t size = descriptorSize(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
                VkDescriptorGetInfoEXT gi{};
                gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                VkDescriptorAddressInfoEXT addr{};
                addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
                if (address != 0 && range != 0)
                {
                    addr.address = address;
                    addr.range = range;
                    gi.data.pStorageBuffer = &addr;
                }
                else if (!vk.nullDescriptors())
                {
                    std::memset(dst, 0, size);
                    return;
                }
                vk.vkGetDescriptorEXT(vk.device(), &gi, size, dst);
            }

            // Fills a descriptor set for `plan` and returns its offset in the bound arena (false when out of memory).
            bool writeSet(const ExecState& st, const RootState& roots, const shader::NativeProgram& program,
                           const shader::ResourcePlan& plan, VkDeviceSize extent,
                           VkDeviceSize layout_size, const std::vector<VkDeviceSize>& offsets,
                           const std::vector<uint32_t>& counts, VkDeviceSize& set_offset)
            {
                set_program = &program;
                if (programs.empty() || programs.back() != &program)
                {
                    programs.push_back(&program);
                }
                uint8_t* set = allocateDescriptors(std::max<VkDeviceSize>(extent, 1), layout_size, set_offset);
                if (!set)
                {
                    return false;
                }
                using namespace shader::typed_buffer_table_layout;
                std::vector<uint32_t> typed_table(size_t{std::max(plan.typedTableEntries(), 1u)} * kEntryWords, 0u);
                size_t table_index = plan.bindings.size();
                for (size_t i = 0; i < plan.bindings.size(); ++i)
                {
                    const auto& b = plan.bindings[i];
                    if (b.is_array)
                    {
                        continue;
                    }
                    if (b.is_bindless_resource_indir)
                    {
                        writeStorageBufferAt(set + offsets[i], cur_res_indir_addr, cur_res_indir_size);
                        continue;
                    }
                    if (b.is_bindless_sampler_indir)
                    {
                        writeStorageBufferAt(set + offsets[i], cur_smp_indir_addr, cur_smp_indir_size);
                        continue;
                    }
                    const size_t stride = descriptorSize(vkDescriptorType(b.kind));
                    if (b.is_address_table)
                    {
                        writeAddressTable(set + offsets[i], b);
                        continue;
                    }
                    if (b.is_typed_buffer_table)
                    {
                        table_index = i;
                        continue;
                    }
                    if (b.is_root_descriptor)
                    {
                        writeRootDescriptor(set + offsets[i], b, rootDescriptorVa(roots, program, b));
                        continue;
                    }
                    for (uint32_t e = 0; e < counts[i]; ++e)
                    {
                        uint32_t* entry = b.typed_table_slot != UINT32_MAX
                                              ? &typed_table[size_t{b.typed_table_slot + e} * kEntryWords]
                                              : nullptr;
                        writeDescriptor(set + offsets[i] + e * stride, b, tableDescriptor(st, roots, program, b, e),
                                        entry);
                    }
                }
                if (table_index < plan.bindings.size())
                {
                    writeTypedBufferTable(set + offsets[table_index], typed_table);
                }
                return true;
            }

            // The V# words of the typed buffers lowered to storage buffers, as a read-only storage buffer.
            void writeTypedBufferTable(uint8_t* dst, const std::vector<uint32_t>& words)
            {
                const VkDeviceSize bytes = words.size() * sizeof(uint32_t);
                VkDescriptorAddressInfoEXT addr{};
                addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
                uint8_t* data = allocateData(bytes, addr.address);
                VkDescriptorGetInfoEXT gi{};
                gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                if (!data)
                {
                    // Null: every typed access then reads 0 and drops stores.
                    if (!vk.nullDescriptors())
                    {
                        std::memset(dst, 0, descriptorSize(gi.type));
                        return;
                    }
                }
                else
                {
                    std::memcpy(data, words.data(), bytes);
                    addr.range = bytes;
                    gi.data.pStorageBuffer = &addr;
                }
                vk.vkGetDescriptorEXT(vk.device(), &gi, descriptorSize(gi.type), dst);
            }

            // User data as the console's driver loads it from the root arguments, indexed by FSSM user-data dword.
            // The translated code reads the root constants among it (ResourcePlan::userData); tables, heaps and
            // root descriptors are bound as descriptors instead, their addresses are kept for completeness.
            void userData(const ExecState& st, const RootState& roots, const shader::NativeProgram& program,
                           uint32_t* out, uint32_t dwords)
            {
                for (const auto& rl : program.root_layout)
                {
                    const uint32_t d = rl.first_user_data_dword;
                    if (d >= dwords)
                    {
                        continue;
                    }
                    const RootParamState* p = rl.root_slot < roots.params.size() ? &roots.params[rl.root_slot] : nullptr;
                    switch (rl.root_type)
                    {
                    case shader::root_entry::constants:
                        for (uint32_t k = 0; p && k < rl.user_sgprs && d + k < dwords && k < p->constants.size(); ++k)
                        {
                            out[d + k] = p->constants[k];
                        }
                        break;
                    case shader::root_entry::descriptor:
                        if (p)
                        {
                            out[d] = static_cast<uint32_t>(p->va);
                            if (d + 1 < dwords)
                            {
                                out[d + 1] = static_cast<uint32_t>(p->va >> 32);
                            }
                        }
                        break;
                    case shader::root_entry::table:
                    case shader::root_entry::resource_heap:
                    case shader::root_entry::sampler_heap:
                        // Shader-visible heaps live below 4 GiB, so the 32-bit table address is exact.
                        out[d] = static_cast<uint32_t>(tableBase(st, roots, rl));
                        break;
                    default: // static samplers have no user data
                        break;
                    }
                }
            }

            // Uploads/initialises images collected while writing descriptors (needs to be outside rendering).
            void flushPending()
            {
                bool any = false;
                for (auto& [img, load] : pending)
                {
                    any = any || dev.images->needsPrepare(*img, load);
                }
                if (any)
                {
                    endRendering();
                    // An upload overwrites an image earlier work in this submission may still sample or write (a
                    // CPU-written image uploaded again), and the detile pass reads guest memory earlier copies and
                    // dispatches may have written.
                    recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                          VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
                    dev.images->prepareBatch(cb, pending, &completions);
                    recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                          VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
                }
                pending.clear();
                for (VkGuestImage* img : written)
                {
                    img->loaded = true;
                    img->gpu_written = true;
                    touched.push_back(img);
                }
                written.clear();
            }

            // Highest FSSM user-data dword index referenced by a compute program's root layout. Dwords >= 16 live in
            // a GPU spill table passed in s[0:1] (xgs12_pc_xs.dll CComputeCommandList::CommitParameterSpill).
            static uint32_t maxUserDataDword(const shader::NativeProgram& program) noexcept
            {
                uint32_t max_dw = 0;
                for (const auto& rl : program.root_layout)
                {
                    if (rl.user_sgprs != 0)
                    {
                        max_dw = std::max(max_dw, rl.first_user_data_dword + rl.user_sgprs);
                    }
                }
                return max_dw;
            }

            void dispatch(const ExecState& st, const Cmd& c)
            {
                PipelineStateObj* pso = st.pso;
                if (!pso || pso->shader == VK_NULL_HANDLE)
                {
                    static std::atomic<bool> logged{false};
                    logOnce(logged, "Dispatch skipped: pipeline %p has no translated shader", static_cast<void*>(pso));
                    return;
                }
                endRendering();
                const uint32_t max_dword = maxUserDataDword(pso->program);
                const bool has_spill = max_dword > kUserDataDwords;
                std::vector<uint32_t> full_user(std::max(max_dword, kUserDataDwords), 0u);
                userData(st, st.compute, pso->program, full_user.data(), static_cast<uint32_t>(full_user.size()));
                uint64_t spill_va = 0;
                uint32_t spill_bytes = 0;
                if (has_spill)
                {
                    spill_bytes = static_cast<uint32_t>((max_dword - kUserDataDwords) * sizeof(uint32_t));
                    // Allocate from this submission's exclusive spill chunks BEFORE writeSet() so writeAddressTable()
                    // imports any new chunk; retired only once the GPU completes this submission (P9).
                    if (const auto [spill_ptr, va] = allocateSpill(spill_bytes); spill_ptr != nullptr)
                    {
                        spill_va = va;
                        std::memcpy(spill_ptr, full_user.data() + kUserDataDwords, spill_bytes);
                        full_user[0] = static_cast<uint32_t>(spill_va);
                        full_user[1] = static_cast<uint32_t>(spill_va >> 32);
                    }
                }
                std::lock_guard il(dev.images->mutex());
                const bool any_bindless = pso->has_bindless_resources || pso->has_bindless_samplers;
                if (any_bindless && !prepareBindless(st, pso->has_bindless_resources, pso->has_bindless_samplers,
                                                     pso->has_bindless_storage_images))
                {
                    return;
                }
                VkDeviceSize offset = 0;
                if (!writeSet(st, st.compute, pso->program, pso->plan, pso->set_layout_size, pso->set_layout_size,
                               pso->binding_offsets,
                               pso->binding_counts, offset))
                {
                    return;
                }
                flushPending();
                if (spill_va != 0)
                {
                    if (auto r = vk.resolve(spill_va, spill_bytes))
                    {
                        vkCmdUpdateBuffer(cb, r->buffer, r->offset, spill_bytes, full_user.data() + kUserDataDwords);
                        recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
                    }
                }
                if (any_bindless)
                {
                    const std::array<uint32_t, kComputeSets> buf_indices{
                        0u, pso->has_bindless_resources ? res_pool_buf_index : 0u,
                        pso->has_bindless_samplers ? smp_pool_buf_index : 0u};
                    const std::array<VkDeviceSize, kComputeSets> buf_offsets{offset, 0u, 0u};
                    vk.vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pso->pipeline_layout, 0,
                                                          kComputeSets, buf_indices.data(), buf_offsets.data());
                }
                else
                {
                    const uint32_t buffer_index = 0;
                    vk.vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pso->pipeline_layout, 0,
                                                          1, &buffer_index, &offset);
                }
                vkCmdPushConstants(cb, pso->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   kUserDataDwords * sizeof(uint32_t), full_user.data());
                const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
                vk.vkCmdBindShadersEXT(cb, 1, &stage, &pso->shader);
                if (c.op == Cmd::Kind::execute_indirect)
                {
                    if (auto args = vk.resolve(c.b, sizeof(DispatchArguments)))
                    {
                        vkCmdDispatchIndirect(cb, args->buffer, args->offset);
                    }
                    return;
                }
                vkCmdDispatch(cb, c.xyz[0], c.xyz[1], c.xyz[2]);
            }

            Attachment target(const TargetViewDescriptor& v, bool depth_view)
            {
                Attachment a{};
                if (v.magic != kTargetViewMagic || v.va == 0)
                {
                    return a;
                }
                VkImageDesc want = dev.imageDescAt(v.va, nullptr);
                if (want.format == VK_FORMAT_UNDEFINED)
                {
                    // The resource is gone or never registered: describe the image from the view's copy of it
                    // locally without inserting a stale unowned entry into dev.textures (R3).
                    want = dev.imageDescFromResource(v.va, v.resource, nullptr, false);
                }
                if (depth_view)
                {
                    want.format = depthFormatFor(v.resource.format);
                    if (want.format == VK_FORMAT_UNDEFINED)
                    {
                        want.format = depthFormatFor(v.format);
                    }
                }
                a.image = dev.images->acquire(want, ImageRole::target);
                if (!a.image)
                {
                    return a;
                }
                a.format = depth_view ? a.image->desc.format : dxgiFormat(v.format).vk;
                if (!depth_view && vkFormatBytes(a.format) != vkFormatBytes(a.image->desc.format))
                {
                    a.format = a.image->desc.format;
                }
                const bool array = v.slices > 1;
                a.view = dev.images->view(*a.image, array ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D, a.format,
                                          depth_view ? a.image->aspects : VK_IMAGE_ASPECT_COLOR_BIT, VkComponentMapping{},
                                          v.mip, 1, v.first_slice, v.slices);
                a.width = std::max(1u, a.image->desc.width >> std::min(v.mip, 15u));
                a.height = std::max(1u, a.image->desc.height >> std::min(v.mip, 15u));
                return a;
            }

            // Opens a rendering scope over the bound targets (reusing the open one when it matches).
            bool beginRendering(const GraphicsState& g)
            {
                std::vector<Attachment> want_colors;
                for (const auto& v : g.rtvs)
                {
                    want_colors.push_back(target(v, false));
                }
                const Attachment want_depth = target(g.dsv, true);
                if (rendering && want_colors == colors && want_depth == depth)
                {
                    return true;
                }
                endRendering();
                bool prepared = false;
                for (auto* a : {&want_depth})
                {
                    if (a->image && dev.images->needsPrepare(*a->image, false))
                    {
                        dev.images->prepare(cb, *a->image, false);
                        prepared = true;
                    }
                }
                for (auto& a : want_colors)
                {
                    if (a.image && dev.images->needsPrepare(*a.image, false))
                    {
                        dev.images->prepare(cb, *a.image, false);
                        prepared = true;
                    }
                }
                if (prepared)
                {
                    recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                          VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
                }
                colors = want_colors;
                depth = want_depth;
                uint32_t w = UINT32_MAX;
                uint32_t h = UINT32_MAX;
                std::vector<VkRenderingAttachmentInfo> ca(colors.size());
                for (size_t i = 0; i < colors.size(); ++i)
                {
                    ca[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                    ca[i].imageView = colors[i].view;
                    ca[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                    ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                    ca[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    if (colors[i].view != VK_NULL_HANDLE)
                    {
                        w = std::min(w, colors[i].width);
                        h = std::min(h, colors[i].height);
                        colors[i].image->loaded = colors[i].image->gpu_written = true;
                        touched.push_back(colors[i].image);
                    }
                }
                VkRenderingAttachmentInfo da{};
                da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                da.imageView = depth.view;
                da.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                if (depth.view != VK_NULL_HANDLE)
                {
                    w = std::min(w, depth.width);
                    h = std::min(h, depth.height);
                    depth.image->gpu_written = true;
                    touched.push_back(depth.image);
                }
                if (w == UINT32_MAX)
                {
                    // No targets (e.g. a UAV-only pass): a render area still has to exist.
                    w = 1;
                    h = 1;
                    if (!g.viewports.empty())
                    {
                        w = std::max(1u, static_cast<uint32_t>(g.viewports[0].width));
                        h = std::max(1u, static_cast<uint32_t>(g.viewports[0].height));
                    }
                }
                VkRenderingInfo ri{};
                ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
                ri.renderArea = {{0, 0}, {w, h}};
                ri.layerCount = 1;
                ri.colorAttachmentCount = static_cast<uint32_t>(ca.size());
                ri.pColorAttachments = ca.data();
                const bool has_depth = depth.view != VK_NULL_HANDLE;
                ri.pDepthAttachment = has_depth && (depth.image->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ? &da : nullptr;
                ri.pStencilAttachment = has_depth && (depth.image->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) ? &da : nullptr;
                orderAttachments();
                vkCmdBeginRendering(cb, &ri);
                rendering = true;
                return true;
            }

            void setGraphicsState(const ExecState& st, const GraphicsPipeline& p)
            {
                const GraphicsState& g = st.gfx;
                // D3D's viewport y grows down with clip-space y up: flip with a negative-height Vulkan viewport.
                std::vector<VkViewport> vps;
                for (const Viewport& v : g.viewports)
                {
                    vps.push_back({v.top_left_x, v.top_left_y + v.height, v.width, -v.height, v.min_depth, v.max_depth});
                }
                if (vps.empty())
                {
                    vps.push_back({0, 1, 1, -1, 0, 1});
                }
                vkCmdSetViewportWithCount(cb, static_cast<uint32_t>(vps.size()), vps.data());
                std::vector<VkRect2D> sc;
                for (const Rect& r : g.scissors)
                {
                    sc.push_back({{std::max(0, r.left), std::max(0, r.top)},
                                  {static_cast<uint32_t>(std::max(0, r.right - std::max(0, r.left))),
                                   static_cast<uint32_t>(std::max(0, r.bottom - std::max(0, r.top)))}});
                }
                // D3D12 culls everything without a scissor; GTA 6 always sets one, so mirror the viewport count.
                while (sc.size() < vps.size())
                {
                    sc.push_back({{0, 0}, {16384, 16384}});
                }
                sc.resize(vps.size());
                vkCmdSetScissorWithCount(cb, static_cast<uint32_t>(sc.size()), sc.data());

                const RasterizerDesc& r = p.rasterizer;
                vkCmdSetRasterizerDiscardEnable(cb, VK_FALSE);
                vk.vkCmdSetPolygonModeEXT(cb, r.fill_mode == 2 ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL);
                vkCmdSetCullMode(cb, r.cull_mode == 2 ? VK_CULL_MODE_FRONT_BIT
                                     : r.cull_mode == 3 ? VK_CULL_MODE_BACK_BIT
                                                        : VK_CULL_MODE_NONE);
                vkCmdSetFrontFace(cb, r.front_counter_clockwise ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE);
                const bool bias = r.depth_bias != 0 || r.slope_scaled_depth_bias != 0.0f;
                vkCmdSetDepthBiasEnable(cb, bias ? VK_TRUE : VK_FALSE);
                if (bias)
                {
                    vkCmdSetDepthBias(cb, static_cast<float>(r.depth_bias), r.depth_bias_clamp, r.slope_scaled_depth_bias);
                }
                vk.vkCmdSetDepthClampEnableEXT(cb, r.depth_clip_enable ? VK_FALSE : VK_TRUE);
                if (vk.depthClipControl())
                {
                    vk.vkCmdSetDepthClipEnableEXT(cb, r.depth_clip_enable ? VK_TRUE : VK_FALSE);
                }
                vkCmdSetLineWidth(cb, 1.0f);

                const VkSampleCountFlagBits samples =
                    static_cast<VkSampleCountFlagBits>(std::clamp<uint32_t>(p.sample.count, 1, 16));
                vk.vkCmdSetRasterizationSamplesEXT(cb, samples);
                const VkSampleMask mask = p.sample_mask;
                vk.vkCmdSetSampleMaskEXT(cb, samples, &mask);
                vk.vkCmdSetAlphaToCoverageEnableEXT(cb, p.blend.alpha_to_coverage_enable ? VK_TRUE : VK_FALSE);
                vk.vkCmdSetAlphaToOneEnableEXT(cb, VK_FALSE);

                const DepthStencilDesc1& ds = p.depth_stencil;
                const bool has_depth = depth.view != VK_NULL_HANDLE;
                vkCmdSetDepthTestEnable(cb, has_depth && ds.depth_enable ? VK_TRUE : VK_FALSE);
                vkCmdSetDepthWriteEnable(cb, has_depth && ds.depth_enable && ds.depth_write_mask ? VK_TRUE : VK_FALSE);
                vkCmdSetDepthCompareOp(cb, vkCompare(ds.depth_func));
                vkCmdSetDepthBoundsTestEnable(cb, has_depth && ds.depth_bounds_test_enable ? VK_TRUE : VK_FALSE);
                vkCmdSetDepthBounds(cb, std::clamp(g.depth_bounds[0], 0.0f, 1.0f), std::clamp(g.depth_bounds[1], 0.0f, 1.0f));
                vkCmdSetStencilTestEnable(cb, has_depth && ds.stencil_enable ? VK_TRUE : VK_FALSE);
                vkCmdSetStencilOp(cb, VK_STENCIL_FACE_FRONT_BIT, vkStencilOp(ds.front_face.stencil_fail_op),
                                  vkStencilOp(ds.front_face.stencil_pass_op), vkStencilOp(ds.front_face.stencil_depth_fail_op),
                                  vkCompare(ds.front_face.stencil_func));
                vkCmdSetStencilOp(cb, VK_STENCIL_FACE_BACK_BIT, vkStencilOp(ds.back_face.stencil_fail_op),
                                  vkStencilOp(ds.back_face.stencil_pass_op), vkStencilOp(ds.back_face.stencil_depth_fail_op),
                                  vkCompare(ds.back_face.stencil_func));
                vkCmdSetStencilCompareMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, ds.stencil_read_mask);
                vkCmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, ds.stencil_write_mask);
                vkCmdSetStencilReference(cb, VK_STENCIL_FACE_FRONT_AND_BACK, g.stencil_ref);

                const VkPrimitiveTopology topo = vkTopology(g.topology);
                vkCmdSetPrimitiveTopology(cb, topo);
                // D3D12 restarts strips at the cut value only; list restart is not a D3D12 feature.
                vkCmdSetPrimitiveRestartEnable(cb, p.ib_strip_cut != 0 && stripTopology(topo) ? VK_TRUE : VK_FALSE);

                const uint32_t count = static_cast<uint32_t>(colors.size());
                if (count)
                {
                    std::vector<VkBool32> enables(count);
                    std::vector<VkColorBlendEquationEXT> eqs(count);
                    std::vector<VkColorComponentFlags> masks(count);
                    for (uint32_t i = 0; i < count; ++i)
                    {
                        const RenderTargetBlendDesc& b = p.blend.render_target[std::min(i, kMaxRenderTargets - 1)];
                        // Integer targets cannot blend.
                        const bool integer = dxgiFormat(p.rt_formats.formats[std::min(i, kMaxRenderTargets - 1)]).cls !=
                                             FormatClass::fp;
                        enables[i] = b.blend_enable && !integer ? VK_TRUE : VK_FALSE;
                        eqs[i] = {vkBlend(b.src_blend), vkBlend(b.dest_blend), vkBlendOp(b.blend_op),
                                  vkBlend(b.src_blend_alpha), vkBlend(b.dest_blend_alpha), vkBlendOp(b.blend_op_alpha)};
                        masks[i] = b.render_target_write_mask & 0xFu;
                        if (p.rt_formats.formats[std::min(i, kMaxRenderTargets - 1)] == kDxgiFormatA8Unorm)
                        {
                            // The alpha channel lives in the attachment's red channel (the PS exports it there).
                            eqs[i].srcColorBlendFactor = a8ColorBlendFactor(eqs[i].srcAlphaBlendFactor);
                            eqs[i].dstColorBlendFactor = a8ColorBlendFactor(eqs[i].dstAlphaBlendFactor);
                            eqs[i].colorBlendOp = eqs[i].alphaBlendOp;
                            masks[i] = (masks[i] & VK_COLOR_COMPONENT_A_BIT) ? VK_COLOR_COMPONENT_R_BIT : 0u;
                        }
                        if (colors[i].view == VK_NULL_HANDLE)
                        {
                            masks[i] = 0;
                        }
                    }
                    vk.vkCmdSetColorBlendEnableEXT(cb, 0, count, enables.data());
                    vk.vkCmdSetColorBlendEquationEXT(cb, 0, count, eqs.data());
                    vk.vkCmdSetColorWriteMaskEXT(cb, 0, count, masks.data());
                }
                vk.vkCmdSetLogicOpEnableEXT(cb, VK_FALSE);
                vkCmdSetBlendConstants(cb, g.blend_factor);

                if (!p.mesh)
                {
                    std::vector<VkVertexInputBindingDescription2EXT> bindings;
                    for (uint32_t slot = 0; slot < kMaxVertexBuffers; ++slot)
                    {
                        if (!(p.slots_used & (1u << slot)))
                        {
                            continue;
                        }
                        VkVertexInputBindingDescription2EXT b{};
                        b.sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT;
                        b.binding = slot;
                        b.stride = g.vertex_buffers[slot].stride_in_bytes;
                        b.inputRate = p.slot_divisor[slot] ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX;
                        b.divisor = 1;
                        if (p.slot_divisor[slot] > 1)
                        {
                            static std::atomic<bool> logged{false};
                            logOnce(logged, "instance step rate %u treated as 1", p.slot_divisor[slot]);
                        }
                        bindings.push_back(b);
                    }
                    vk.vkCmdSetVertexInputEXT(cb, static_cast<uint32_t>(bindings.size()), bindings.data(),
                                              static_cast<uint32_t>(p.attributes.size()), p.attributes.data());
                    for (const auto& b : bindings)
                    {
                        const VertexBufferView& v = g.vertex_buffers[b.binding];
                        // D3D12: a zero-size vertex buffer view is empty/null (BufferLocation need not be valid).
                        auto range = (v.buffer_location && v.size_in_bytes > 0)
                                         ? vk.resolve(v.buffer_location, v.size_in_bytes)
                                         : std::nullopt;
                        if (range)
                        {
                            const VkDeviceSize size = v.size_in_bytes;
                            vkCmdBindVertexBuffers2(cb, b.binding, 1, &range->buffer, &range->offset, &size, nullptr);
                        }
                    }
                }
            }

            void draw(const ExecState& st, const Cmd& c, const CommandListObj* list)
            {
                PipelineStateObj* pso = st.gfx_pso;
                if (!pso || !pso->graphics || pso->graphics->shaders.empty())
                {
                    ++dev.draws_skipped;
                    static std::atomic<bool> logged{false};
                    logOnce(logged, "draw skipped: pipeline %p has no translated graphics shaders",
                             static_cast<void*>(pso));
                    return;
                }
                const GraphicsPipeline& p = *pso->graphics;
                const bool mesh_draw = c.op == Cmd::Kind::dispatch_mesh ||
                                       (c.op == Cmd::Kind::execute_indirect && p.mesh);
                if (mesh_draw != p.mesh)
                {
                    static std::atomic<bool> logged{false};
                    logOnce(logged, "draw skipped: %s PSO used with the other draw kind", p.mesh ? "mesh" : "vertex");
                    return;
                }
                std::lock_guard il(dev.images->mutex());
                if ((p.has_bindless_resources || p.has_bindless_samplers) &&
                    !prepareBindless(st, p.has_bindless_resources, p.has_bindless_samplers,
                                     p.has_bindless_storage_images))
                {
                    return;
                }
                std::array<std::pair<VkDeviceSize, VkDeviceSize>, kGraphicsStageSets> set_sizes{};
                size_t set_count = 0;
                for (const auto& sh : p.shaders)
                {
                    set_sizes[set_count++] = {std::max<VkDeviceSize>(sh->set_extent, 1), sh->set_layout_size};
                }
                if (!reserveDescriptors(std::span(set_sizes.data(), set_count)))
                {
                    return;
                }
                std::array<VkDeviceSize, kGraphicsSets> offsets{};
                std::array<uint32_t, kGraphicsUserDataDwords * 2> user{};
                for (const auto& sh : p.shaders)
                {
                    table_remaps = sh == p.shaders.front() && !p.geo_table_remap.empty() ? &p.geo_table_remap : nullptr;
                    const bool written = writeSet(st, st.graphics, sh->program, sh->plan, sh->set_extent, sh->set_layout_size,
                                                   sh->binding_offsets, sh->binding_counts, offsets[sh->set]);
                    table_remaps = nullptr;
                    if (!written)
                    {
                        return;
                    }
                    const uint32_t base = shader::graphicsUserDataOffsetDwords(sh->iface.stage);
                    userData(st, st.graphics, sh->program, user.data() + base, kGraphicsUserDataDwords);
                }
                flushPending();
                if (c.op == Cmd::Kind::execute_indirect && mark_queue)
                {
                    // The argument record the draw consumes, copied before the draw for the device-loss report.
                    if (auto args = vk.resolve(c.b, 16))
                    {
                        endRendering();
                        mark_snapshot = vk.snapshotIndirect(cb, args->buffer, args->offset);
                    }
                }
                beginRendering(st.gfx);
                ++dev.draws;
                ++dev.draws_total;
                setGraphicsState(st, p);

                // Sets without shaders use the empty layout; sets 3/4 bind the persistent bindless heap pools.
                const std::array<uint32_t, kGraphicsSets> buffers{
                    0u, 0u, 0u, p.has_bindless_resources ? res_pool_buf_index : 0u,
                    p.has_bindless_samplers ? smp_pool_buf_index : 0u};
                vk.vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout, 0, kGraphicsSets,
                                                      buffers.data(), offsets.data());
                vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_MESH_BIT_EXT, 0,
                                   kGraphicsPushBytes, user.data());

                std::vector<VkShaderStageFlagBits> stages = {VK_SHADER_STAGE_VERTEX_BIT,
                                                             VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                                                             VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                                                             VK_SHADER_STAGE_GEOMETRY_BIT, VK_SHADER_STAGE_FRAGMENT_BIT};
                if (vk.meshShaders())
                {
                    stages.push_back(VK_SHADER_STAGE_TASK_BIT_EXT);
                    stages.push_back(VK_SHADER_STAGE_MESH_BIT_EXT);
                }
                std::vector<VkShaderEXT> shaders(stages.size(), VK_NULL_HANDLE);
                // RECTLIST: the VS variant feeding the rectangle geometry shader, over a triangle list.
                const bool rect_list = st.gfx.topology == kTopologyRectList && p.rect_gs;
                if (st.gfx.topology == kTopologyRectList && !p.rect_gs)
                {
                    static std::atomic<bool> logged{false};
                    logOnce(logged, "draw: RECTLIST with a PSO of topology type %u draws triangles", p.topology_type);
                }
                std::vector<const GraphicsShader*> bound;
                for (const auto& sh : p.shaders)
                {
                    bound.push_back(rect_list && sh->stage == VK_SHADER_STAGE_VERTEX_BIT ? p.rect_vs.get() : sh.get());
                }
                if (rect_list)
                {
                    bound.push_back(p.rect_gs.get());
                }
                for (const GraphicsShader* sh : bound)
                {
                    for (size_t i = 0; i < stages.size(); ++i)
                    {
                        if (stages[i] == sh->stage)
                        {
                            shaders[i] = sh->shader;
                        }
                    }
                }
                vk.vkCmdBindShadersEXT(cb, static_cast<uint32_t>(stages.size()), stages.data(), shaders.data());

                switch (c.op)
                {
                case Cmd::Kind::draw: {
                    DrawArguments a{};
                    std::memcpy(&a, list->data.data() + c.data_offset, sizeof(a));
                    vkCmdDraw(cb, a.vertex_count_per_instance, a.instance_count, a.start_vertex_location,
                              a.start_instance_location);
                    mark_args = {a.vertex_count_per_instance, a.instance_count, 0};
                    break;
                }
                case Cmd::Kind::draw_indexed: {
                    DrawIndexedArguments a{};
                    std::memcpy(&a, list->data.data() + c.data_offset, sizeof(a));
                    if (bindIndexBuffer(st.gfx))
                    {
                        vkCmdDrawIndexed(cb, a.index_count_per_instance, a.instance_count, a.start_index_location,
                                         a.base_vertex_location, a.start_instance_location);
                        mark_args = {a.index_count_per_instance, a.instance_count, 0};
                    }
                    break;
                }
                case Cmd::Kind::dispatch_mesh:
                    vk.vkCmdDrawMeshTasksEXT(cb, c.xyz[0], c.xyz[1], c.xyz[2]);
                    mark_args = {c.xyz[0], c.xyz[1], c.xyz[2]};
                    break;
                default: drawIndirect(st, c); break;
                }
                if (trace_draws)
                {
                    st_topology = st.gfx.topology;
                    traceDraw(p, bound, c, st.gfx);
                }
            }

            bool bindIndexBuffer(const GraphicsState& g)
            {
                const IndexBufferView& ib = g.index_buffer;
                if (!ib.buffer_location || !ib.size_in_bytes)
                {
                    return false;
                }
                auto range = vk.resolve(ib.buffer_location, ib.size_in_bytes);
                if (!range)
                {
                    return false;
                }
                vkCmdBindIndexBuffer(cb, range->buffer, range->offset,
                                     ib.format == 42 ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16);
                return true;
            }

            void drawIndirect(const ExecState& st, const Cmd& c)
            {
                const auto* sig = reinterpret_cast<const CommandSignatureObj*>(c.a);
                const uint32_t type = sig->arguments.empty() ? 0u : sig->arguments.back().type;
                auto args = vk.resolve(c.b, uint64_t(sig->byte_stride) * c.count);
                auto count = c.size ? vk.resolve(c.size, 4) : std::nullopt;
                if (!args)
                {
                    return;
                }
                switch (type)
                {
                case kIndirectArgumentDraw:
                    if (count)
                        vkCmdDrawIndirectCount(cb, args->buffer, args->offset, count->buffer, count->offset, c.count,
                                               sig->byte_stride);
                    else
                        vkCmdDrawIndirect(cb, args->buffer, args->offset, c.count, sig->byte_stride);
                    break;
                case kIndirectArgumentDrawIndexed:
                    if (!bindIndexBuffer(st.gfx))
                        break;
                    if (count)
                        vkCmdDrawIndexedIndirectCount(cb, args->buffer, args->offset, count->buffer, count->offset,
                                                      c.count, sig->byte_stride);
                    else
                        vkCmdDrawIndexedIndirect(cb, args->buffer, args->offset, c.count, sig->byte_stride);
                    break;
                case kIndirectArgumentDispatchMesh:
                    if (count)
                        vk.vkCmdDrawMeshTasksIndirectCountEXT(cb, args->buffer, args->offset, count->buffer,
                                                              count->offset, c.count, sig->byte_stride);
                    else
                        vk.vkCmdDrawMeshTasksIndirectEXT(cb, args->buffer, args->offset, c.count, sig->byte_stride);
                    break;
                default: break;
                }
            }

            void executeIndirect(const ExecState& st, const Cmd& c)
            {
                const auto* sig = reinterpret_cast<const CommandSignatureObj*>(c.a);
                if (sig->arguments.size() != 1)
                {
                    static std::atomic<bool> logged{false};
                    logOnce(logged, "ExecuteIndirect with %zu arguments per command is not supported",
                             sig->arguments.size());
                    return;
                }
                switch (sig->arguments[0].type)
                {
                case kIndirectArgumentDispatch:
                case kIndirectArgumentXboxDispatchX:
                case kIndirectArgumentXboxDispatchSingle: {
                    if (c.size != 0)
                    {
                        // Do not read GPU-written count buffers on the CPU at translate time (P11).
                        static std::atomic<bool> logged{false};
                        logOnce(logged, "ExecuteIndirect dispatch count buffer 0x%llX ignored; running max_count",
                                static_cast<unsigned long long>(c.size));
                    }
                    for (uint32_t i = 0; i < c.count; ++i)
                    {
                        Cmd one = c;
                        one.b = c.b + uint64_t(i) * sig->byte_stride;
                        dispatch(st, one);
                    }
                    break;
                }
                case kIndirectArgumentDraw:
                case kIndirectArgumentDrawIndexed:
                case kIndirectArgumentDispatchMesh: draw(st, c, nullptr); break;
                default: {
                    static std::atomic<bool> logged{false};
                    logOnce(logged, "ExecuteIndirect argument type %u is not supported", sig->arguments[0].type);
                    break;
                }
                }
            }

            void clearRtv(const Cmd& c, const CommandListObj& list)
            {
                TargetViewDescriptor v{};
                float color[4]{};
                std::memcpy(&v, list.data.data() + c.data_offset, sizeof(v));
                std::memcpy(color, list.data.data() + c.data_offset + sizeof(v), sizeof(color));
                endRendering();
                std::lock_guard il(dev.images->mutex());
                Attachment a = target(v, false);
                if (!a.image)
                {
                    return;
                }
                dev.images->prepare(cb, *a.image, false);
                VkClearColorValue value{};
                if (v.format == kDxgiFormatA8Unorm)
                {
                    std::fill_n(value.float32, 4, color[3]);
                }
                else
                {
                    std::copy(color, color + 4, value.float32);
                    if (dxgiFormat(v.format).cls != FormatClass::fp)
                    {
                        for (int i = 0; i < 4; ++i)
                        {
                            value.uint32[i] = static_cast<uint32_t>(color[i]);
                        }
                    }
                }
                const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, v.mip, 1, v.first_slice, v.slices};
                recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                if (c.count == 0)
                {
                    vkCmdClearColorImage(cb, a.image->image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
                    attachments_written = true;
                }
                else
                {
                    clearRects(a, nullptr, value, {}, c, list, sizeof(v) + sizeof(color));
                }
                a.image->loaded = a.image->gpu_written = true;
                touched.push_back(a.image);
            }

            void clearDsv(const Cmd& c, const CommandListObj& list)
            {
                TargetViewDescriptor v{};
                float values[4]{};
                std::memcpy(&v, list.data.data() + c.data_offset, sizeof(v));
                std::memcpy(values, list.data.data() + c.data_offset + sizeof(v), sizeof(values));
                endRendering();
                std::lock_guard il(dev.images->mutex());
                Attachment a = target(v, true);
                if (!a.image)
                {
                    return;
                }
                dev.images->prepare(cb, *a.image, false);
                VkImageAspectFlags aspects = 0;
                if (c.index & kClearFlagDepth)
                {
                    aspects |= VK_IMAGE_ASPECT_DEPTH_BIT;
                }
                if (c.index & kClearFlagStencil)
                {
                    aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;
                }
                aspects &= a.image->aspects;
                if (!aspects)
                {
                    return;
                }
                const VkClearDepthStencilValue value{values[0], static_cast<uint32_t>(values[1])};
                recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                if (c.count == 0)
                {
                    const VkImageSubresourceRange range{aspects, v.mip, 1, v.first_slice, v.slices};
                    vkCmdClearDepthStencilImage(cb, a.image->image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
                    attachments_written = true;
                }
                else
                {
                    clearRects(a, &aspects, {}, value, c, list, sizeof(v) + sizeof(values));
                }
                a.image->gpu_written = true;
                touched.push_back(a.image);
            }

            void clearUav(const Cmd& c, const CommandListObj& list)
            {
                ClearUavPayload p{};
                std::memcpy(&p, list.data.data() + c.data_offset, sizeof(p));
                endRendering();
                if (p.resource_desc.dimension == kResourceDimensionBuffer)
                {
                    BufferDescriptor bd{};
                    uint64_t va = p.resource_va;
                    uint64_t bytes = p.resource_size;
                    if (isPlausibleBufferDescriptor(p.descriptor, bd))
                    {
                        va = bd.va;
                        bytes = bd.bytes;
                    }
                    auto dst = vk.resolve(va, bytes);
                    if (!dst || bytes < 4u || (dst->offset & 3u) != 0u)
                    {
                        return;
                    }
                    const uint64_t fill_bytes = bytes & ~uint64_t{3};
                    recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                    copies_written = true;
                    const bool uniform =
                        p.values[0] == p.values[1] && p.values[1] == p.values[2] && p.values[2] == p.values[3];
                    const uint32_t stride_dwords =
                        (!uniform && bd.stride >= 8u && bd.stride <= 16u && (bd.stride & 3u) == 0u) ? (bd.stride / 4u)
                                                                                                     : 1u;
                    if (uniform || stride_dwords == 1u)
                    {
                        vkCmdFillBuffer(cb, dst->buffer, dst->offset, fill_bytes, p.values[0]);
                    }
                    else
                    {
                        constexpr uint64_t kMaxUpdate = 65536u;
                        const uint64_t chunk_bytes = std::min(fill_bytes, kMaxUpdate);
                        std::vector<uint32_t> pattern(chunk_bytes / 4u);
                        for (size_t i = 0; i < pattern.size(); ++i)
                        {
                            pattern[i] = p.values[i % stride_dwords];
                        }
                        for (uint64_t off = 0; off < fill_bytes; off += chunk_bytes)
                        {
                            const uint64_t n = std::min(chunk_bytes, fill_bytes - off);
                            vkCmdUpdateBuffer(cb, dst->buffer, dst->offset + off, n, pattern.data());
                        }
                    }
                    return;
                }
                std::lock_guard il(dev.images->mutex());
                TextureDescriptor t{};
                const bool have_tsharp = isPlausibleTextureDescriptor(p.descriptor, t);
                const VkImageDesc want = dev.imageDescFromResource(p.resource_va, p.resource_desc,
                                                                   have_tsharp ? &t : nullptr, false);
                VkGuestImage* img = dev.images->acquire(want, ImageRole::storage);
                if (!img)
                {
                    return;
                }
                dev.images->prepare(cb, *img, false);
                const uint32_t mip = have_tsharp ? std::min(t.base_level, img->desc.mips - 1u) : 0u;
                const bool layered = img->desc.type != VK_IMAGE_TYPE_3D;
                const uint32_t first_layer =
                    (layered && have_tsharp) ? std::min(t.base_array, img->desc.layers - 1u) : 0u;
                const uint32_t layer_count =
                    layered
                        ? (have_tsharp
                               ? std::min(t.depth - std::min(t.depth, first_layer) + 1u, img->desc.layers - first_layer)
                               : img->desc.layers)
                        : 1u;
                VkClearColorValue value{};
                if (p.is_float)
                {
                    std::memcpy(value.float32, p.values, sizeof(value.float32));
                }
                else
                {
                    std::memcpy(value.uint32, p.values, sizeof(value.uint32));
                }
                recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                if (c.count == 0)
                {
                    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, mip, 1u, first_layer, layer_count};
                    vkCmdClearColorImage(cb, img->image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
                    attachments_written = true;
                }
                else
                {
                    const VkFormat fmt = have_tsharp && textureViewFormat(t) != VK_FORMAT_UNDEFINED
                                             ? textureViewFormat(t)
                                             : img->desc.format;
                    const VkImageViewType vt = layer_count > 1u ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
                    const VkImageView view = dev.images->view(*img, vt, fmt, VK_IMAGE_ASPECT_COLOR_BIT,
                                                              VkComponentMapping{}, mip, 1u, first_layer, layer_count);
                    if (view != VK_NULL_HANDLE)
                    {
                        Attachment a{img, view, fmt, std::max(1u, img->desc.width >> mip),
                                     std::max(1u, img->desc.height >> mip)};
                        clearRects(a, nullptr, value, {}, c, list, sizeof(p));
                    }
                }
                img->loaded = img->gpu_written = true;
                touched.push_back(img);
            }

            // Rect clears run inside a one-attachment rendering scope with vkCmdClearAttachments.
            void clearRects(const Attachment& a, const VkImageAspectFlags* depth_aspects, VkClearColorValue color,
                             VkClearDepthStencilValue ds, const Cmd& c, const CommandListObj& list, size_t skip)
            {
                VkRenderingAttachmentInfo at{};
                at.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                at.imageView = a.view;
                at.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                at.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                at.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingInfo ri{};
                ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
                ri.renderArea = {{0, 0}, {a.width, a.height}};
                ri.layerCount = 1;
                if (depth_aspects)
                {
                    ri.pDepthAttachment = (a.image->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ? &at : nullptr;
                    ri.pStencilAttachment = (a.image->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) ? &at : nullptr;
                }
                else
                {
                    ri.colorAttachmentCount = 1;
                    ri.pColorAttachments = &at;
                }
                recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                      VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
                vkCmdBeginRendering(cb, &ri);
                VkClearAttachment ca{};
                ca.aspectMask = depth_aspects ? *depth_aspects : VK_IMAGE_ASPECT_COLOR_BIT;
                ca.colorAttachment = 0;
                if (depth_aspects)
                {
                    ca.clearValue.depthStencil = ds;
                }
                else
                {
                    ca.clearValue.color = color;
                }
                std::vector<VkClearRect> rects;
                for (uint32_t i = 0; i < c.count; ++i)
                {
                    Rect r{};
                    std::memcpy(&r, list.data.data() + c.data_offset + skip + i * sizeof(Rect), sizeof(r));
                    const int32_t x0 = std::clamp(r.left, 0, static_cast<int32_t>(a.width));
                    const int32_t y0 = std::clamp(r.top, 0, static_cast<int32_t>(a.height));
                    const int32_t x1 = std::clamp(r.right, x0, static_cast<int32_t>(a.width));
                    const int32_t y1 = std::clamp(r.bottom, y0, static_cast<int32_t>(a.height));
                    if (x1 > x0 && y1 > y0)
                    {
                        rects.push_back({{{x0, y0}, {static_cast<uint32_t>(x1 - x0), static_cast<uint32_t>(y1 - y0)}}, 0, 1});
                    }
                }
                if (!rects.empty())
                {
                    vkCmdClearAttachments(cb, 1, &ca, static_cast<uint32_t>(rects.size()), rects.data());
                }
                vkCmdEndRendering(cb);
                attachments_written = true;
            }

            void writeValue(const Cmd& c)
            {
                auto dst = vk.resolve(c.a, c.count);
                fullBarrier(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT);
                const bool timestamp = (c.index & (kWriteValueGpuTimestamp | kWriteValueSystemTimestamp)) != 0;
                if (!timestamp)
                {
                    noteValueWrite(*split_queue, c.a, c.b, c.count, dst.has_value());
                    wrote_values = true;
                }
                uint32_t q = 0;
                VkQueryPool pool = timestamp ? timestampPool(dev, q) : VK_NULL_HANDLE;
                if (pool != VK_NULL_HANDLE)
                {
                    vkCmdResetQueryPool(cb, pool, q, 1);
                    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, q);
                }
                if (!dst)
                {
                    // Memory the GPU cannot import (e.g. ordinary title heap without host-pointer import): the CPU
                    // stores the value once the submission has completed, which is when the GPU write would land.
                    VkDevice device = vk.device();
                    const uint64_t va = c.a;
                    const uint32_t bytes = c.count;
                    const uint64_t value = c.b;
                    completions.emplace_back([device, pool, q, va, bytes, value] {
                        uint64_t v = value;
                        if (pool != VK_NULL_HANDLE)
                        {
                            vkGetQueryPoolResults(device, pool, q, 1, sizeof(v), &v, sizeof(v), VK_QUERY_RESULT_64_BIT);
                        }
                        std::memcpy(reinterpret_cast<void*>(va), &v, bytes);
                        notifyMemoryWaiters();
                    });
                    return;
                }
                if (pool != VK_NULL_HANDLE)
                {
                    vkCmdCopyQueryPoolResults(cb, pool, q, 1, dst->buffer, dst->offset, c.count,
                                              (c.count == 8 ? VK_QUERY_RESULT_64_BIT : 0) | VK_QUERY_RESULT_WAIT_BIT);
                    return;
                }
                if (c.count == 4)
                {
                    vkCmdFillBuffer(cb, dst->buffer, dst->offset, 4, static_cast<uint32_t>(c.b));
                }
                else
                {
                    vkCmdUpdateBuffer(cb, dst->buffer, dst->offset, 8, &c.b);
                }
            }

            void query(const Cmd& c)
            {
                auto* heap = reinterpret_cast<QueryHeapObj*>(c.a);
                endRendering();
                if (!heap || heap->pool == VK_NULL_HANDLE || c.index >= heap->desc.count)
                {
                    return;
                }
                if (c.count == kQueryTypeTimestamp)
                {
                    if (c.op == Cmd::Kind::end_query)
                    {
                        vkCmdResetQueryPool(cb, heap->pool, c.index, 1);
                        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, heap->pool, c.index);
                        if (c.index < heap->written.size())
                        {
                            heap->written[c.index] = 1u;
                        }
                    }
                    return;
                }
                if (c.op == Cmd::Kind::begin_query)
                {
                    vkCmdResetQueryPool(cb, heap->pool, c.index, 1);
                    vkCmdBeginQuery(cb, heap->pool, c.index,
                                    c.count == kQueryTypeOcclusion ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
                    ++open_queries;
                }
                else
                {
                    vkCmdEndQuery(cb, heap->pool, c.index);
                    if (c.index < heap->written.size())
                    {
                        heap->written[c.index] = 1u;
                    }
                    open_queries -= open_queries != 0 ? 1 : 0;
                }
            }

            void resolveQuery(const Cmd& c)
            {
                auto* heap = reinterpret_cast<QueryHeapObj*>(c.a);
                const uint32_t type = c.xyz[0];
                const uint64_t stride = type == kQueryTypePipelineStatistics ? 11 * 8 : 8;
                if (!heap || heap->pool == VK_NULL_HANDLE || c.index > heap->desc.count ||
                    c.count > heap->desc.count - c.index)
                {
                    return;
                }
                auto dst = vk.resolve(c.b, stride * c.count);
                if (!dst)
                {
                    return;
                }
                fullBarrier(VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                // Only copy slots that have had EndQuery recorded: vkCmdCopyQueryPoolResults with WAIT_BIT hangs
                // forever on an unwritten query slot, whereas xgs12_pc_xs.dll ResolveQueryData never waits (C7).
                uint32_t i = 0;
                while (i < c.count)
                {
                    while (i < c.count && (c.index + i >= heap->written.size() || heap->written[c.index + i] == 0u))
                    {
                        ++i;
                    }
                    const uint32_t run_start = i;
                    while (i < c.count && c.index + i < heap->written.size() && heap->written[c.index + i] != 0u)
                    {
                        ++i;
                    }
                    if (i > run_start)
                    {
                        vkCmdCopyQueryPoolResults(cb, heap->pool, c.index + run_start, i - run_start, dst->buffer,
                                                  dst->offset + uint64_t(run_start) * stride, stride,
                                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                    }
                }
                if (type == kQueryTypeBinaryOcclusion)
                {
                    static std::atomic<bool> logged{false};
                    logOnce(logged, "binary occlusion queries resolve to sample counts (%s)", "non-zero = visible");
                }
            }

            void copy(const Cmd& c)
            {
                auto dst = vk.resolve(c.a, c.size);
                auto src = vk.resolve(c.b, c.size);
                if (!dst || !src)
                {
                    static std::atomic<bool> logged{false};
                    logOnce(logged, "copy of 0x%llX bytes skipped: range not GPU-visible",
                             static_cast<unsigned long long>(c.size));
                    return;
                }
                endRendering();
                orderCopies();
                VkBufferCopy region{src->offset, dst->offset, c.size};
                vkCmdCopyBuffer(cb, src->buffer, dst->buffer, 1, &region);
            }

            // CopyTextureRegion between a texture's shadow image and buffer memory (placed footprints, linear rows)
            // or another texture.
            void copyTexture(const TextureCopyPayload& p)
            {
                // xgs12_pc_xs.dll C9: an empty source box is a no-op.
                if (p.has_box && (p.src_box.right <= p.src_box.left || p.src_box.bottom <= p.src_box.top ||
                                  p.src_box.back <= p.src_box.front))
                {
                    return;
                }
                endRendering();
                std::lock_guard il(dev.images->mutex());
                struct Endpoint
                {
                    VkGuestImage* image{nullptr};
                    uint32_t mip{0};
                    uint32_t layer{0};
                    VkImageAspectFlags aspect{VK_IMAGE_ASPECT_COLOR_BIT};
                    std::optional<VkGpuRange> buffer{};
                    SubresourceFootprint footprint{};
                };
                auto open = [&](const TextureCopyPayload::Side& s, bool source) {
                    Endpoint e{};
                    if (s.location.type == kTextureCopyPlacedFootprint)
                    {
                        e.footprint = s.location.placed_footprint.footprint;
                        // C9: placed-footprint size is format-aware (block rows for BC) and row_pitch must be 256-aligned.
                        constexpr uint32_t kTextureDataPitchAlignment = 256u;
                        if (e.footprint.row_pitch == 0 || (e.footprint.row_pitch % kTextureDataPitchAlignment) != 0)
                        {
                            return e;
                        }
                        const bool bc = (dxgiFormat(e.footprint.format).flags & kFormatBlockCompressed) != 0;
                        const uint32_t rows = bc ? (std::max(1u, e.footprint.height) + 3u) / 4u
                                                 : std::max(1u, e.footprint.height);
                        const uint64_t bytes = uint64_t(e.footprint.row_pitch) * rows * std::max(1u, e.footprint.depth);
                        e.buffer = vk.resolve(s.va + s.location.placed_footprint.offset, bytes);
                        return e;
                    }
                    if (s.resource.dimension == kResourceDimensionBuffer)
                    {
                        return e;
                    }
                    const VkImageDesc want = dev.imageDescAt(s.va, nullptr);
                    e.image = dev.images->acquire(want, source ? ImageRole::sampled : ImageRole::storage);
                    if (e.image)
                    {
                        const uint32_t mips = std::max<uint32_t>(1, s.resource.mip_levels);
                        const uint32_t layers = s.resource.dimension == kResourceDimensionTexture3D
                                                    ? 1u
                                                    : std::max<uint32_t>(1, s.resource.depth_or_array_size);
                        const uint32_t plane_stride = mips * layers;
                        const uint32_t plane = s.location.subresource_index / plane_stride;
                        const uint32_t in_plane = s.location.subresource_index % plane_stride;
                        e.mip = in_plane % mips;
                        e.layer = in_plane / mips;
                        const bool has_stencil = (e.image->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
                        const uint32_t max_planes = has_stencil ? 2u : 1u;
                        if (plane >= max_planes || e.mip >= e.image->desc.mips || e.layer >= e.image->desc.layers)
                        {
                            e.image = nullptr;
                            return e;
                        }
                        e.aspect = plane == 1u ? VK_IMAGE_ASPECT_STENCIL_BIT
                                               : (e.image->aspects & ~VkImageAspectFlags(VK_IMAGE_ASPECT_STENCIL_BIT));
                        if (dev.images->needsPrepare(*e.image, source))
                        {
                            // As in flushPending: earlier work may still use the image or write its guest memory.
                            recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                                  VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
                            dev.images->prepare(cb, *e.image, source, &completions);
                        }
                    }
                    return e;
                };
                const Endpoint src = open(p.src, true);
                const Endpoint dst = open(p.dst, false);
                recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                      VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
                copies_written = true;
                auto extent_of = [](const Endpoint& e) {
                    if (e.image)
                    {
                        return VkExtent3D{std::max(1u, e.image->desc.width >> e.mip), std::max(1u, e.image->desc.height >> e.mip),
                                          std::max(1u, e.image->desc.depth >> e.mip)};
                    }
                    return VkExtent3D{e.footprint.width, e.footprint.height, std::max(1u, e.footprint.depth)};
                };
                VkExtent3D extent = extent_of(src);
                VkOffset3D src_offset{0, 0, 0};
                if (p.has_box)
                {
                    src_offset = {static_cast<int32_t>(p.src_box.left), static_cast<int32_t>(p.src_box.top),
                                  static_cast<int32_t>(p.src_box.front)};
                    extent = {p.src_box.right - p.src_box.left, p.src_box.bottom - p.src_box.top,
                              std::max(1u, p.src_box.back - p.src_box.front)};
                }
                const VkOffset3D dst_offset{static_cast<int32_t>(p.dst_xyz[0]), static_cast<int32_t>(p.dst_xyz[1]),
                                            static_cast<int32_t>(p.dst_xyz[2])};
                auto row_length = [](const Endpoint& e) {
                    const uint32_t bpp = dxgiFormat(e.footprint.format).bytes;
                    const bool bc = (dxgiFormat(e.footprint.format).flags & kFormatBlockCompressed) != 0;
                    return bpp ? e.footprint.row_pitch / bpp * (bc ? 4u : 1u) : 0u;
                };
                if (src.image && dst.image)
                {
                    VkImageCopy region{};
                    region.srcSubresource = {src.aspect, src.mip, src.layer, 1};
                    region.dstSubresource = {dst.aspect, dst.mip, dst.layer, 1};
                    region.srcOffset = src_offset;
                    region.dstOffset = dst_offset;
                    region.extent = extent;
                    vkCmdCopyImage(cb, src.image->image, VK_IMAGE_LAYOUT_GENERAL, dst.image->image, VK_IMAGE_LAYOUT_GENERAL,
                                   1, &region);
                    dst.image->loaded = dst.image->gpu_written = true;
                    touched.push_back(dst.image);
                }
                else if (src.image && dst.buffer)
                {
                    VkBufferImageCopy region{};
                    region.bufferOffset = dst.buffer->offset;
                    region.bufferRowLength = row_length(dst);
                    region.imageSubresource = {src.aspect, src.mip, src.layer, 1};
                    region.imageOffset = src_offset;
                    region.imageExtent = extent;
                    vkCmdCopyImageToBuffer(cb, src.image->image, VK_IMAGE_LAYOUT_GENERAL, dst.buffer->buffer, 1, &region);
                }
                else if (src.buffer && dst.image)
                {
                    if (trace_draws)
                    {
                        AME_LOG_INFO("d3d12_xs",
                                     "frame dump: copy buffer 0x%llX -> image %011llx %ux%u mip %u at (%d,%d) %ux%u (%s)",
                                     static_cast<unsigned long long>(p.src.va), static_cast<unsigned long long>(dst.image->desc.va),
                                     dst.image->desc.width, dst.image->desc.height, dst.mip, dst_offset.x, dst_offset.y,
                                     extent.width, extent.height,
                                     dst.image->gpu_written ? "GPU-written" : dst.image->loaded ? "uploaded" : "not loaded");
                    }
                    VkBufferImageCopy region{};
                    VkDeviceSize box_offset = 0;
                    if (p.has_box)
                    {
                        // Account for non-zero source box origin in buffer-to-image copies (P8).
                        const DxgiFormatInfo& fi = dxgiFormat(src.footprint.format);
                        const bool bc = (fi.flags & kFormatBlockCompressed) != 0;
                        const uint32_t bw = bc ? 4u : 1u;
                        const uint32_t bpp = fi.bytes;
                        const uint32_t rows_per_slice = bc ? (std::max(1u, src.footprint.height) + 3u) / 4u
                                                           : std::max(1u, src.footprint.height);
                        const uint64_t slice_bytes = uint64_t(src.footprint.row_pitch) * rows_per_slice;
                        box_offset = uint64_t(src_offset.z) * slice_bytes +
                                     uint64_t(src_offset.y / bw) * src.footprint.row_pitch +
                                     uint64_t(src_offset.x / bw) * bpp;
                    }
                    region.bufferOffset = src.buffer->offset + box_offset;
                    region.bufferRowLength = row_length(src);
                    region.imageSubresource = {dst.aspect, dst.mip, dst.layer, 1};
                    region.imageOffset = dst_offset;
                    region.imageExtent = extent;
                    vkCmdCopyBufferToImage(cb, src.buffer->buffer, dst.image->image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
                    dst.image->loaded = dst.image->gpu_written = true;
                    touched.push_back(dst.image);
                }
                else
                {
                    static std::atomic<bool> logged{false};
                    logOnce(logged, "CopyTextureRegion between these locations is not supported (%s)",
                             "buffer to buffer or unresolved memory");
                }
            }

            template <class T>
            std::vector<T> payload(const CommandListObj& list, const Cmd& c, size_t n)
            {
                std::vector<T> out(n);
                std::memcpy(out.data(), list.data.data() + c.data_offset, n * sizeof(T));
                return out;
            }

            size_t runSlice(std::span<const Cmd> cmds, std::span<const uint32_t> consts, std::span<const uint8_t> bytes,
                            bool minimal_state, bool is_start, ExecState& st, size_t start_cmd = 0)
            {
                if (start_cmd == 0 && is_start && !minimal_state)
                {
                    st = {};
                }
                // Temporary view matching the payload/clear helpers without copying closed lists.
                CommandListObj view{};
                view.constants.assign(consts.begin(), consts.end());
                view.data.assign(bytes.begin(), bytes.end());
                for (size_t ci = start_cmd; ci < cmds.size(); ++ci)
                {
                    runOne(cmds[ci], view, st);
                    if (paused_wait)
                    {
                        endRendering();
                        return ci + 1;
                    }
                }
                endRendering();
                return cmds.size();
            }

            size_t run(const CommandListObj& list, ExecState& st, size_t start_cmd = 0)
            {
                if (start_cmd == 0 && !list.minimal_state)
                {
                    st = {};
                }
                for (size_t ci = start_cmd; ci < list.commands.size(); ++ci)
                {
                    runOne(list.commands[ci], list, st);
                    if (paused_wait)
                    {
                        endRendering();
                        return ci + 1;
                    }
                }
                endRendering();
                return list.commands.size();
            }

            void runOne(const Cmd& c, const CommandListObj& list, ExecState& st)
            {
                    switch (c.op)
                    {
                    case Cmd::Kind::set_pipeline: {
                        auto* pso = reinterpret_cast<PipelineStateObj*>(c.a);
                        (pso && pso->graphics ? st.gfx_pso : st.pso) = pso;
                        break;
                    }
                    case Cmd::Kind::clear_state:
                        // xgs12_pc_xs.dll D3d12GraphicsCommandList_ClearState (0x180088440): resets render targets,
                        // default graphics state and PSO, but preserves root signatures, root tables and heaps (C12).
                        st.gfx = {};
                        st.pso = nullptr;
                        st.gfx_pso = nullptr;
                        break;
                    case Cmd::Kind::set_root_signature: {
                        // xgs12_pc_xs.dll: NULL root signature is an error (does not wipe graphics state, C12), and
                        // re-setting the same root signature keeps existing root arguments intact (C8).
                        if (c.a == 0)
                        {
                            break;
                        }
                        RootState& r = st.roots(c.graphics);
                        auto* next_rs = reinterpret_cast<RootSignatureObj*>(c.a);
                        if (r.root_signature.get() != next_rs)
                        {
                            r.root_signature = next_rs;
                            r.params.clear();
                        }
                        break;
                    }
                    case Cmd::Kind::set_root_table:
                        if (c.index <= kRootParameterMaxIndex)
                        {
                            st.roots(c.graphics).param(c.index).table = c.a;
                        }
                        break;
                    case Cmd::Kind::set_root_va:
                        if (c.index <= kRootParameterMaxIndex)
                        {
                            st.roots(c.graphics).param(c.index).va = c.a;
                        }
                        break;
                    case Cmd::Kind::set_descriptor_heaps:
                        st.resource_heap = c.a;
                        st.sampler_heap = c.b;
                        break;
                    case Cmd::Kind::set_root_constants: {
                        if (c.index <= kRootParameterMaxIndex)
                        {
                            auto& p = st.roots(c.graphics).param(c.index);
                            for (uint32_t k = 0; k < c.count && c.b + k < p.constants.size(); ++k)
                            {
                                p.constants[c.b + k] = list.constants[c.constants_offset + k];
                            }
                        }
                        break;
                    }
                    case Cmd::Kind::dispatch: dispatch(st, c); break;
                    case Cmd::Kind::copy_buffer: copy(c); break;
                    case Cmd::Kind::barrier: fullBarrier(); break;
                    case Cmd::Kind::set_topology: st.gfx.topology = c.index; break;
                    case Cmd::Kind::set_viewports: st.gfx.viewports = payload<Viewport>(list, c, c.count); break;
                    case Cmd::Kind::set_scissors: st.gfx.scissors = payload<Rect>(list, c, c.count); break;
                    case Cmd::Kind::set_blend_factor:
                        std::memcpy(st.gfx.blend_factor, list.data.data() + c.data_offset, sizeof(st.gfx.blend_factor));
                        break;
                    case Cmd::Kind::set_stencil_ref: st.gfx.stencil_ref = c.index; break;
                    case Cmd::Kind::set_depth_bounds:
                        std::memcpy(st.gfx.depth_bounds, list.data.data() + c.data_offset, sizeof(st.gfx.depth_bounds));
                        break;
                    case Cmd::Kind::set_index_buffer: st.gfx.index_buffer = payload<IndexBufferView>(list, c, 1)[0]; break;
                    case Cmd::Kind::set_vertex_buffers: {
                        const auto views = payload<VertexBufferView>(list, c, c.count);
                        std::copy(views.begin(), views.end(), st.gfx.vertex_buffers.begin() + c.index);
                        break;
                    }
                    case Cmd::Kind::set_render_targets: {
                        auto views = payload<TargetViewDescriptor>(list, c, c.count + 1);
                        st.gfx.dsv = views.back();
                        views.pop_back();
                        st.gfx.rtvs = std::move(views);
                        break;
                    }
                    case Cmd::Kind::clear_rtv:
                        ++dev.clears;
                        clearRtv(c, list);
                        break;
                    case Cmd::Kind::clear_dsv:
                        ++dev.clears;
                        clearDsv(c, list);
                        break;
                    case Cmd::Kind::clear_uav:
                        ++dev.clears;
                        clearUav(c, list);
                        break;
                    case Cmd::Kind::draw:
                    case Cmd::Kind::draw_indexed:
                    case Cmd::Kind::dispatch_mesh: draw(st, c, &list); break;
                    case Cmd::Kind::execute_indirect: executeIndirect(st, c); break;
                    case Cmd::Kind::write_value: writeValue(c); break;
                    case Cmd::Kind::begin_query:
                    case Cmd::Kind::end_query: query(c); break;
                    case Cmd::Kind::resolve_query: resolveQuery(c); break;
                    case Cmd::Kind::copy_texture: copyTexture(payload<TextureCopyPayload>(list, c, 1)[0]); break;
                    case Cmd::Kind::wait_value: waitValue(c); break;
                    }
                    switch (c.op)
                    {
                    case Cmd::Kind::dispatch:
                    case Cmd::Kind::copy_buffer:
                    case Cmd::Kind::clear_rtv:
                    case Cmd::Kind::clear_dsv:
                    case Cmd::Kind::clear_uav:
                    case Cmd::Kind::draw:
                    case Cmd::Kind::draw_indexed:
                    case Cmd::Kind::dispatch_mesh:
                    case Cmd::Kind::execute_indirect:
                    case Cmd::Kind::write_value:
                    case Cmd::Kind::resolve_query:
                    case Cmd::Kind::copy_texture:
                        ++piece_work;
                        mark(c);
                        break;
                    default: break;
                    }
                    switch (c.op)
                    {
                    case Cmd::Kind::dispatch:
                    case Cmd::Kind::draw:
                    case Cmd::Kind::draw_indexed:
                    case Cmd::Kind::dispatch_mesh:
                    case Cmd::Kind::execute_indirect: maybeSplit(); break;
                    default: break;
                    }
            }
        };
    } // namespace

    namespace
    {
        // Runs CPU-side completions (see translation::writeValue) as soon as their submission finishes, rather than
        // at the queue's next submit: the title may poll the value before submitting anything else.
        // Each VkQueueState gets its own FIFO thread (Q11) so a held queue never head-of-line blocks another queue's
        // writes (which could be the very write the held queue is waiting for).
        class CompletionWorker
        {
          public:
            void add(VkBackend& vk, VkQueueState& q, uint64_t value, std::vector<std::function<void()>> fns)
            {
                QueueRunner* runner = nullptr;
                {
                    std::lock_guard lock(map_mutex_);
                    auto& slot = queues_[&q];
                    if (!slot)
                    {
                        slot = std::make_unique<QueueRunner>();
                    }
                    runner = slot.get();
                }
                std::lock_guard lock(runner->mutex);
                if (!runner->started)
                {
                    runner->started = true;
                    std::thread([runner] { runner->run(); }).detach();
                }
                runner->items.push_back({&vk, &q, value, std::move(fns)});
                runner->cv.notify_one();
            }

          private:
            struct Item
            {
                VkBackend* vk;
                VkQueueState* queue;
                uint64_t value;
                std::vector<std::function<void()>> fns;
            };

            struct QueueRunner
            {
                std::mutex mutex{};
                std::condition_variable cv{};
                std::deque<Item> items{};
                bool started{false};

                void run()
                {
                    std::unique_lock lock(mutex);
                    for (;;)
                    {
                        cv.wait(lock, [&] { return !items.empty(); });
                        Item it = std::move(items.front());
                        items.pop_front();
                        lock.unlock();
                        // After a device loss the work never completes; the CPU writes still run, as complete.
                        uint32_t waited = 0;
                        while (!it.vk->waitValue(*it.queue, it.value, 1'000'000'000ull) && !it.vk->deviceLost())
                        {
                            // NVIDIA reports a GPU fault only to the next submission, and a title waiting on this
                            // submission's fence submits nothing more: ask every 10 s, and name the stuck work once.
                            if (++waited % 10 != 0)
                            {
                                continue;
                            }
                            if (waited == 10)
                            {
                                AME_LOG_WARN("d3d12_xs", "queue family %u: submission %llu not complete after 10 s",
                                             it.queue->family, static_cast<unsigned long long>(it.value));
                                reportLostSubmissions(*it.vk);
                            }
                            it.vk->probeDeviceLost(*it.queue);
                        }
                        for (const auto& fn : it.fns)
                        {
                            fn();
                        }
                        lock.lock();
                    }
                }
            };

            std::mutex map_mutex_{};
            std::map<VkQueueState*, std::unique_ptr<QueueRunner>> queues_{};
        };

        CompletionWorker& completionsWorker()
        {
            // Never destroyed: its detached thread waits on the condition variable, and destroying that at exit
            // blocks the exit forever (glibc's pthread_cond_destroy waits for waiters).
            static CompletionWorker* w = new CompletionWorker();
            return *w;
        }

        void enqueueCompletions(VkBackend& vk, VkQueueState& q, uint64_t value,
                                std::vector<std::function<void()>> fns)
        {
            completionsWorker().add(vk, q, value, std::move(fns));
        }
    } // namespace

    void runAfterSubmission(VkBackend& vk, VkQueueState& queue, uint64_t value, std::function<void()> fn)
    {
        std::vector<std::function<void()>> fns;
        fns.push_back(std::move(fn));
        completionsWorker().add(vk, queue, value, std::move(fns));
    }

    void recordMemoryBarrier(VkCommandBuffer cb, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access)
    {
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        mb.dstStageMask = dst_stage;
        mb.dstAccessMask = dst_access;
        VkDependencyInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cb, &di);
    }

    VkQueryPool timestampPool(Device& dev, uint32_t& index)
    {
        {
            std::lock_guard lock(dev.mutex);
            if (dev.timestamps == VK_NULL_HANDLE)
            {
                VkQueryPoolCreateInfo qi{};
                qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
                qi.queryCount = kTimestampQueries;
                vkCreateQueryPool(dev.vk->device(), &qi, nullptr, &dev.timestamps);
            }
        }
        // A ring: an entry is reused only kTimestampQueries writes later, long after its copy has run.
        index = dev.next_timestamp.fetch_add(1) % kTimestampQueries;
        return dev.timestamps;
    }

    // A traced frame (PassDump): dumps what a submission wrote once it completes (the readback waits on the
    // queue). Called without queue.submit_mutex.
    void dumpSubmission(Device& dev, VkQueueState& q, uint64_t value, std::vector<VkGuestImage*>& touched,
                         std::vector<std::unique_ptr<ImageReadback>>& draws)
    {
        PassDump& d = passDumps();
        std::lock_guard pl(d.mutex);
        if (!d.armed.load(std::memory_order_relaxed))
        {
            return;
        }
        const uint32_t submission = d.submission++;
        if (!draws.empty() && dev.vk->waitValue(q, value, 10'000'000'000ull))
        {
            std::error_code ec;
            std::filesystem::create_directories(d.dir, ec);
            for (const auto& rb : draws)
            {
                char name[160];
                std::snprintf(name, sizeof(name), "frame%06llu_s%03u_%s", static_cast<unsigned long long>(d.frame),
                              submission, rb->name.c_str());
                writeDump(d.dir / name, finishReadback(*rb), rb->what.c_str());
            }
        }
        draws.clear();
        std::sort(touched.begin(), touched.end());
        touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
        struct Target
        {
            uint64_t va;
            VkImage image;
            VkFormat format;
            uint32_t width, height;
        };
        std::vector<Target> targets;
        dev.images->pin();
        {
            // Only images still in the cache: one the title destroyed meanwhile may be gone already.
            std::lock_guard il(dev.images->mutex());
            std::vector<VkGuestImage*> live;
            dev.images->eachImage([&](VkGuestImage& img) { live.push_back(&img); });
            std::sort(live.begin(), live.end());
            for (VkGuestImage* img : touched)
            {
                if (!std::binary_search(live.begin(), live.end(), img))
                {
                    continue;
                }
                const VkImageDesc& desc = img->desc;
                if (desc.type == VK_IMAGE_TYPE_2D && desc.samples == VK_SAMPLE_COUNT_1_BIT &&
                    frameDumpSupported(desc.format))
                {
                    targets.push_back({desc.va, img->image, desc.format, desc.width, desc.height});
                }
            }
        }
        AME_LOG_INFO("d3d12_xs", "frame dump: frame %llu submission %u wrote %zu image(s), %zu dumpable",
                     static_cast<unsigned long long>(d.frame), submission, touched.size(), targets.size());
        for (const Target& t : targets)
        {
            char name[112];
            std::snprintf(name, sizeof(name), "frame%06llu_s%03u_%011llx_%ux%u_f%d.png",
                          static_cast<unsigned long long>(d.frame), submission, static_cast<unsigned long long>(t.va),
                          t.width, t.height, t.format);
            std::error_code ec;
            std::filesystem::create_directories(d.dir, ec);
            dumpImage(*dev.vk, q, d.dir / name, t.image, t.format, t.width, t.height, "pass target");
        }
        dev.images->unpin();
    }

    namespace
    {
        std::string programHashes(const std::vector<const shader::NativeProgram*>& programs, size_t first, size_t end)
        {
            std::string list;
            for (size_t i = first; i < end && i < programs.size(); ++i)
            {
                char hex[24];
                std::snprintf(hex, sizeof(hex), " %016llx",
                              static_cast<unsigned long long>(shader::programCodeHash(programs[i]->code)));
                list += hex;
            }
            return list;
        }
    } // namespace

    void reportLostSubmissions(VkBackend& vk)
    {
        auto& c = crumbs();
        std::lock_guard lock(c.mutex);
        auto show_commands = [&](const SubmissionCrumb& sub, size_t from) {
            for (size_t i = from; i < sub.marks.size() && i < from + 3; ++i)
            {
                // Consecutive uses of one program are recorded once, so a command that added none ran the last
                // program recorded before it.
                const size_t end = sub.marks[i].programs_end;
                const size_t first = std::min<size_t>(i == 0 ? 0 : sub.marks[i - 1].programs_end, end > 0 ? end - 1 : 0);
                const GpuMark& m = sub.marks[i];
                AME_LOG_ERROR("d3d12_xs", "    command %zu: op %u (counts %u %u %u), programs:%s", i + 1,
                              static_cast<unsigned>(m.op), m.args[0], m.args[1], m.args[2],
                              programHashes(sub.programs, first, end).c_str());
                if (m.indirect_snapshot != 0)
                {
                    const auto w = vk.indirectSnapshot(m.indirect_snapshot);
                    AME_LOG_ERROR("d3d12_xs", "      first argument record as the GPU read it: %08X %08X %08X %08X", w[0],
                                  w[1], w[2], w[3]);
                }
                if (m.indirect_args != 0)
                {
                    // The arguments as the CPU sees them now (guest memory is host memory).
                    uint32_t count = m.args[0];
                    const bool counted = m.indirect_count != 0 && platform::vmRead(m.indirect_count, &count, 4);
                    std::string words;
                    for (uint32_t k = 0; k < std::min(count, m.args[0]) && k < 4; ++k)
                    {
                        std::array<uint32_t, 5> w{};
                        if (!platform::vmRead(m.indirect_args + uint64_t{k} * m.indirect_stride, w.data(),
                                               std::min<size_t>(sizeof(w), m.indirect_stride)))
                        {
                            words += " (unreadable)";
                            break;
                        }
                        char part[80];
                        std::snprintf(part, sizeof(part), " [%08X %08X %08X %08X %08X]", w[0], w[1], w[2], w[3], w[4]);
                        words += part;
                    }
                    AME_LOG_ERROR("d3d12_xs", "      ExecuteIndirect: args 0x%llX stride %u, count %s%u (max %u):%s",
                                  static_cast<unsigned long long>(m.indirect_args), m.indirect_stride,
                                  m.indirect_count == 0 ? "(none) " : counted ? "" : "(unreadable) ", count, m.args[0],
                                  words.c_str());
                }
            }
        };
        for (auto& [queue, subs] : c.queues)
        {
            uint64_t done = 0;
            if (vkGetSemaphoreCounterValue(vk.device(), queue->progress, &done) != VK_SUCCESS || done == 0)
            {
                done = queue->completed_seen.load(std::memory_order_relaxed);
            }
            size_t shown = 0;
            for (const auto& sub : subs)
            {
                if (sub.value <= done || shown++ == 2)
                {
                    continue;
                }
                AME_LOG_ERROR("d3d12_xs", "  queue family %u: submission %llu not complete (done %llu), %zu programs:%s",
                              queue->family, static_cast<unsigned long long>(sub.value),
                              static_cast<unsigned long long>(done), sub.programs.size(),
                              programHashes(sub.programs, 0, sub.programs.size()).c_str());
            }
            if (!vk.gpuMarkers() || subs.empty())
            {
                continue;
            }
            // The kernel may signal a lost context's fences, so the progress value can claim work the GPU never
            // ran; the marker, written after each command, tells where the queue stopped. It carries the tag of its
            // submission and the number of that submission's finished commands.
            const uint32_t marker = vk.readMarker(*queue);
            const auto it = std::find_if(subs.rbegin(), subs.rend(),
                                         [&](const SubmissionCrumb& s) { return s.tag == (marker >> 16); });
            if (it == subs.rend())
            {
                AME_LOG_ERROR("d3d12_xs",
                              "  queue family %u slot %u: GPU marker 0x%08X is from none of the last %zu submissions "
                              "(%llu to %llu)",
                              queue->family, queue->index, marker, subs.size(),
                              static_cast<unsigned long long>(subs.front().value),
                              static_cast<unsigned long long>(subs.back().value));
                continue;
            }
            const size_t finished = marker & 0xFFFF;
            if (finished < it->marks.size())
            {
                AME_LOG_ERROR("d3d12_xs",
                              "  queue family %u slot %u: GPU markers stop in submission %llu after %zu of %zu commands",
                              queue->family, queue->index, static_cast<unsigned long long>(it->value), finished,
                              it->marks.size());
                show_commands(*it, finished);
            }
            else if (it != subs.rbegin())
            {
                const SubmissionCrumb& next = *std::prev(it);
                AME_LOG_ERROR("d3d12_xs",
                              "  queue family %u slot %u: GPU markers finished submission %llu; submission %llu "
                              "finished none of its %zu commands",
                              queue->family, queue->index, static_cast<unsigned long long>(it->value),
                              static_cast<unsigned long long>(next.value), next.marks.size());
                show_commands(next, 0);
            }
            else
            {
                AME_LOG_ERROR("d3d12_xs",
                              "  queue family %u slot %u: GPU markers finished every command up to submission %llu",
                              queue->family, queue->index, static_cast<unsigned long long>(it->value));
            }
        }
    }

    CommandQueueObj::~CommandQueueObj()
    {
        {
            std::lock_guard lock(park_mutex);
            executor_stop = true;
        }
        park_cv.notify_all();
        if (executor_thread.joinable())
        {
            if (executor_thread.get_id() == std::this_thread::get_id())
            {
                executor_thread.detach();
            }
            else
            {
                executor_thread.join();
            }
        }
    }

    namespace
    {
        struct VqScope
        {
            std::shared_ptr<VkVirtualQueueMark> mark{};
            uint64_t seq{0};
            explicit VqScope(std::shared_ptr<VkVirtualQueueMark> m) : mark(std::move(m)), seq(mark ? mark->issue() : 0) {}
            ~VqScope()
            {
                if (mark && seq != 0)
                {
                    mark->complete(seq);
                }
            }
        };

        struct PreparedList
        {
            CommandListObj* list{nullptr}; // AddRef'd; released in ~PreparedBatch
            bool is_open{false};
            bool minimal{false};
            bool is_start{true};
            std::vector<RecordedCommand> open_cmds{};
            std::vector<uint32_t> open_consts{};
            std::vector<uint8_t> open_data{};

            size_t commandCount() const noexcept { return is_open ? open_cmds.size() : list->commands.size(); }
        };

        struct PreparedBatch
        {
            std::shared_ptr<VqScope> vq_scope{};
            std::vector<PreparedList> lists{};
            ~PreparedBatch()
            {
                for (const PreparedList& pl : lists)
                {
                    if (pl.list)
                    {
                        objRelease(pl.list);
                    }
                }
            }
        };

        // Dedicated per-D3D-queue executor thread: translates and submits parked continuations so the global waiter
        // thread never blocks on submit_mutex or PSO compilation.
        void commandQueueExecutorMain(CommandQueueObj& queue)
        {
            std::unique_lock lock(queue.park_mutex);
            for (;;)
            {
                queue.park_cv.wait(lock, [&] {
                    return queue.executor_stop ||
                           (queue.park_active && !queue.parked.empty() && (!queue.park_waiting || queue.park_ready));
                });
                if (queue.executor_stop)
                {
                    return;
                }
                if (queue.park_ready)
                {
                    queue.park_ready = false;
                    auto gw = std::exchange(queue.park_unpark_wait, std::nullopt);
                    CommandQueueObj::ParkedItem item = std::move(queue.parked.front());
                    queue.parked.pop_front();
                    lock.unlock();
                    if (item.run)
                    {
                        if (auto cont = item.run(gw))
                        {
                            lock.lock();
                            queue.parked.push_front(std::move(*cont));
                        }
                        else
                        {
                            lock.lock();
                        }
                    }
                    else
                    {
                        lock.lock();
                    }
                }
                else if (queue.parked.front().has_gate)
                {
                    const CommandQueueObj::ParkedItem& front = queue.parked.front();
                    const MemoryWait gate{.va = front.gate_va,
                                          .bytes = front.gate_bytes,
                                          .func = front.gate_func,
                                          .reference = front.gate_reference,
                                          .mask = front.gate_mask};
                    const uint64_t not_before = front.gate_not_before;
                    queue.park_waiting = true;
                    objectAddRef(queue.refCount());
                    lock.unlock();
                    parkMemoryWait(*queue.dev->vk, &queue, *queue.queue, gate, not_before,
                                   [q = &queue](std::optional<std::pair<VkSemaphore, uint64_t>> gpu_wait) {
                                       {
                                           std::lock_guard ql(q->park_mutex);
                                           q->park_unpark_wait = gpu_wait;
                                           q->park_waiting = false;
                                           q->park_ready = true;
                                       }
                                       q->park_cv.notify_one();
                                       objRelease(q);
                                   });
                    lock.lock();
                    continue;
                }
                else
                {
                    CommandQueueObj::ParkedItem item = std::move(queue.parked.front());
                    queue.parked.pop_front();
                    lock.unlock();
                    if (auto cont = item.run(std::nullopt))
                    {
                        lock.lock();
                        queue.parked.push_front(std::move(*cont));
                    }
                    else
                    {
                        lock.lock();
                    }
                }

                if (queue.parked.empty() && !queue.park_waiting)
                {
                    queue.park_active = false;
                    lock.unlock();
                    if (objRelease(&queue) == 0)
                    {
                        return;
                    }
                    lock.lock();
                    if (queue.executor_stop)
                    {
                        return;
                    }
                }
            }
        }

        void enqueueOrRunOnCommandQueue(CommandQueueObj& queue, CommandQueueObj::ParkedItem item)
        {
            {
                std::lock_guard lock(queue.park_mutex);
                if (queue.park_active || !queue.parked.empty())
                {
                    queue.parked.push_back(std::move(item));
                    queue.park_cv.notify_one();
                    return;
                }
                queue.park_active = true;
            }
            std::optional<CommandQueueObj::ParkedItem> cont;
            if (!item.has_gate)
            {
                cont = item.run(std::nullopt);
            }
            else
            {
                cont = std::move(item);
            }
            std::lock_guard lock(queue.park_mutex);
            if (cont)
            {
                queue.parked.push_front(std::move(*cont));
            }
            if (queue.parked.empty())
            {
                queue.park_active = false;
                return;
            }
            // Hand active ownership to this queue's dedicated executor thread so the calling title thread never blocks.
            objectAddRef(queue.refCount());
            if (!queue.executor_started)
            {
                queue.executor_started = true;
                queue.executor_thread = std::thread([q = &queue] { commandQueueExecutorMain(*q); });
            }
            queue.park_cv.notify_one();
        }

        std::optional<CommandQueueObj::ParkedItem>
        runPreparedBatch(CommandQueueObj& queue, std::shared_ptr<PreparedBatch> batch, size_t start_list,
                         size_t start_cmd, std::vector<std::pair<VkSemaphore, uint64_t>> carried_waits,
                         std::optional<std::pair<VkSemaphore, uint64_t>> unpark_gpu_wait)
        {
            VkBackend& vk = *queue.dev->vk;
            VkQueueState& q = *queue.queue;
            std::unique_lock lock(q.submit_mutex);
            Translation tr{*queue.dev, vk};
            tr.batch_keepalive = batch;
            if (queue.dev->bindless)
            {
                tr.bindless_sync_token = queue.dev->bindless->nextSyncToken();
            }
            if (queue.dev->images)
            {
                queue.dev->images->nextSubmission();
            }
            bool pinned_images = false;
            if (passDumps().armed.load(std::memory_order_acquire))
            {
                std::lock_guard pl(passDumps().mutex);
                tr.trace_draws = passDumps().draws;
                if (queue.dev->images)
                {
                    queue.dev->images->pin();
                    pinned_images = true;
                }
            }
            struct UnpinImages
            {
                VkImageCache* cache;
                ~UnpinImages()
                {
                    if (cache)
                    {
                        cache->unpin();
                    }
                }
            } unpin_images{pinned_images ? queue.dev->images.get() : nullptr};
            tr.cb = vk.beginCommands(q);
            tr.split_queue = &q;
            tr.split_draws = vk.submitSplitDraws();
            tr.mark_tag = static_cast<uint32_t>((q.last_submitted.load() + 1) & 0xFFFF);
            if (vk.gpuMarkers())
            {
                tr.mark_queue = &q;
            }
            if (tr.cb == VK_NULL_HANDLE)
            {
                AME_LOG_ERROR("d3d12_xs", "ExecuteCommandLists: no command buffer");
                return std::nullopt;
            }
            tr.waits = std::move(carried_waits);
            for (const auto& w : std::exchange(queue.waits, {}))
            {
                tr.waits.push_back(w);
            }
            if (unpark_gpu_wait && unpark_gpu_wait->first != q.progress)
            {
                tr.waits.push_back(*unpark_gpu_wait);
            }
            if (!queue.persisted_state)
            {
                queue.persisted_state = std::make_shared<ExecState>();
            }
            auto& st = *static_cast<ExecState*>(queue.persisted_state.get());

            auto submit_current = [&]() -> uint64_t {
                // Make GPU writes visible to CPU reads of the guest pages once the fence/progress value is reached.
                tr.fullBarrier(VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT);
                vkEndCommandBuffer(tr.cb);
                VkCommandBuffer cb = tr.cb;
                auto arenas = std::move(tr.arenas);
                auto completions = std::move(tr.completions);
                auto spills =
                    std::make_shared<std::vector<std::unique_ptr<Device::SpillChunk>>>(std::move(tr.spill_chunks));
                Device* dev_ptr = queue.dev;
                auto keep = batch;
                const uint64_t value = vk.submit(q, std::span(&cb, 1), tr.waits, {},
                                                 [&vk, &q, cb, arenas = std::move(arenas), spills, dev_ptr,
                                                  keep = std::move(keep)] {
                                                     vk.freeCommands(q, cb);
                                                     for (auto* a : arenas)
                                                     {
                                                         vk.releaseArena(a);
                                                     }
                                                     if (!spills->empty())
                                                     {
                                                         dev_ptr->releaseSpillChunks(std::move(*spills));
                                                     }
                                                 });
                publishCrumb(q, tr.mark_tag, value, tr.programs, tr.published_programs, tr.marks, tr.published_marks,
                             !tr.published);
                if (!completions.empty())
                {
                    completionsWorker().add(vk, q, value, std::move(completions));
                }
                if (std::exchange(tr.wrote_values, false))
                {
                    notifyMemoryWaiters();
                }
                return value;
            };

            for (size_t li = start_list; li < batch->lists.size(); ++li)
            {
                const PreparedList& pl = batch->lists[li];
                const size_t ci0 = (li == start_list) ? start_cmd : 0;
                tr.fullBarrier();
                const size_t next_ci =
                    pl.is_open ? tr.runSlice(pl.open_cmds, pl.open_consts, pl.open_data, pl.minimal, pl.is_start, st, ci0)
                               : tr.run(*pl.list, st, ci0);
                if (tr.paused_wait)
                {
                    const auto [gate, not_before] = *tr.paused_wait;
                    const size_t resume_li = next_ci < pl.commandCount() ? li : li + 1;
                    const size_t resume_ci = next_ci < pl.commandCount() ? next_ci : 0;
                    std::vector<std::pair<VkSemaphore, uint64_t>> next_carried;
                    if (tr.piece_work == 0)
                    {
                        vk.discardCommands(q, tr.cb);
                        next_carried = std::move(tr.waits);
                    }
                    else
                    {
                        const uint64_t value = submit_current();
                        if (passDumps().armed.load(std::memory_order_acquire))
                        {
                            lock.unlock();
                            dumpSubmission(*queue.dev, q, value, tr.touched, tr.draw_readbacks);
                        }
                    }
                    CommandQueueObj::ParkedItem cont{};
                    cont.has_gate = true;
                    cont.gate_va = gate.va;
                    cont.gate_bytes = gate.bytes;
                    cont.gate_func = gate.func;
                    cont.gate_reference = gate.reference;
                    cont.gate_mask = gate.mask;
                    cont.gate_not_before = not_before;
                    cont.run = [&queue, batch = std::move(batch), resume_li, resume_ci,
                                next_carried = std::move(next_carried)](
                                   std::optional<std::pair<VkSemaphore, uint64_t>> gw) mutable {
                        return runPreparedBatch(queue, std::move(batch), resume_li, resume_ci, std::move(next_carried),
                                                gw);
                    };
                    return cont;
                }
            }

            if (start_list >= batch->lists.size() && tr.piece_work == 0)
            {
                // Continuation resumed past the final command (e.g. a wait at the very end of a list): hand any
                // GPU timeline waits to the queue's next submission (such as a following Signal) and skip an empty cb.
                for (const auto& w : tr.waits)
                {
                    queue.waits.push_back(w);
                }
                vk.discardCommands(q, tr.cb);
                return std::nullopt;
            }

            const uint64_t value = submit_current();
            if (passDumps().armed.load(std::memory_order_acquire))
            {
                // The readback submits on the universal queue, which may be this one.
                lock.unlock();
                dumpSubmission(*queue.dev, q, value, tr.touched, tr.draw_readbacks);
            }
            return std::nullopt;
        }
    } // namespace

    void submitOnCommandQueue(CommandQueueObj& queue, std::function<void()> fn)
    {
        auto scope = std::make_shared<VqScope>(queue.vq_mark);
        CommandQueueObj::ParkedItem item{};
        item.run = [&queue, scope = std::move(scope), fn = std::move(fn)](
                       std::optional<std::pair<VkSemaphore, uint64_t>>) mutable -> std::optional<CommandQueueObj::ParkedItem> {
            VkQueueState& q = *queue.queue;
            const uint64_t before = q.last_submitted.load(std::memory_order_acquire);
            fn();
            const uint64_t after = q.last_submitted.load(std::memory_order_acquire);
            if (after > before && scope)
            {
                std::lock_guard lock(q.submit_mutex);
                q.retire.emplace_back(after, [s = std::move(scope)] {});
            }
            return std::nullopt;
        };
        enqueueOrRunOnCommandQueue(queue, std::move(item));
    }

    void enqueueFenceWait(CommandQueueObj& queue, FenceObj& fence, uint64_t value)
    {
        objectAddRef(fence.refCount());
        FenceObj* fence_ptr = &fence;
        CommandQueueObj::ParkedItem item{};
        item.run = [&queue, fence_ptr, value](
                       std::optional<std::pair<VkSemaphore, uint64_t>>) -> std::optional<CommandQueueObj::ParkedItem> {
            VkBackend& vk = *queue.dev->vk;
            VkQueueState& q = *queue.queue;
            const MemoryWait w{.va = reinterpret_cast<uint64_t>(fence_ptr->value_mirror),
                               .bytes = 8,
                               .func = 7, // >=
                               .reference = value,
                               .mask = ~uint64_t{0}};
            const WaitResolution res = resolveMemoryWait(vk, q, w);
            if (res.action == WaitResolution::Action::pass)
            {
                objRelease(fence_ptr);
                return std::nullopt;
            }
            if (res.action == WaitResolution::Action::gpu_wait)
            {
                if (res.wait_semaphore != q.progress)
                {
                    std::lock_guard lock(q.submit_mutex);
                    queue.waits.emplace_back(res.wait_semaphore, res.wait_value);
                }
                objRelease(fence_ptr);
                return std::nullopt;
            }
            // Signal has not been submitted yet: park this D3D12 queue on its executor thread instead of submitting a
            // wait-before-signal onto a potentially shared VkQueue (fixes RADV DIRECT/COPY deadlock, R1).
            CommandQueueObj::ParkedItem cont{};
            cont.has_gate = true;
            cont.gate_va = w.va;
            cont.gate_bytes = w.bytes;
            cont.gate_func = w.func;
            cont.gate_reference = w.reference;
            cont.gate_mask = w.mask;
            cont.gate_not_before = res.same_queue_not_before;
            cont.run = [&queue, fence_ptr](std::optional<std::pair<VkSemaphore, uint64_t>> gw) {
                if (gw && gw->first != queue.queue->progress)
                {
                    std::lock_guard lock(queue.queue->submit_mutex);
                    queue.waits.push_back(*gw);
                }
                objRelease(fence_ptr);
                return std::optional<CommandQueueObj::ParkedItem>{};
            };
            return cont;
        };
        enqueueOrRunOnCommandQueue(queue, std::move(item));
    }

    void executeCommandLists(CommandQueueObj& queue, uint32_t count, CommandListObj* const* lists)
    {
        auto batch = std::make_shared<PreparedBatch>();
        batch->vq_scope = std::make_shared<VqScope>(queue.vq_mark);
        batch->lists.reserve(count);
        for (uint32_t i = 0; i < count; ++i)
        {
            CommandListObj* l = lists[i];
            if (!l)
            {
                continue;
            }
            PreparedList pl{};
            bool skip = false;
            {
                std::lock_guard rl(l->record_mutex);
                pl.is_open = l->open;
                pl.minimal = l->minimal_state;
                if (pl.is_open)
                {
                    // Execute-before-close (C5, P7): snapshot the current slice under record_mutex so concurrent
                    // recording on another thread cannot reallocate vectors out from under translation.
                    if (l->attached_queue != nullptr)
                    {
                        static std::atomic<bool> logged{false};
                        logOnce(logged, "ExecuteCommandLists: open list %p is already attached to a queue",
                                static_cast<void*>(l));
                        skip = true;
                    }
                    else
                    {
                        l->attached_queue = &queue;
                        const size_t start_cmd = l->submitted_commands;
                        pl.is_start = start_cmd == 0;
                        l->submitted_commands = l->commands.size();
                        pl.open_cmds.assign(l->commands.begin() + static_cast<ptrdiff_t>(start_cmd), l->commands.end());
                        pl.open_consts = l->constants;
                        pl.open_data = l->data;
                    }
                }
            }
            if (skip)
            {
                continue;
            }
            objectAddRef(l->refCount());
            pl.list = l;
            batch->lists.push_back(std::move(pl));
        }
        if (batch->lists.empty())
        {
            return;
        }
        CommandQueueObj::ParkedItem item{};
        item.run = [&queue, batch = std::move(batch)](std::optional<std::pair<VkSemaphore, uint64_t>> gw) mutable {
            return runPreparedBatch(queue, std::move(batch), 0, 0, {}, gw);
        };
        enqueueOrRunOnCommandQueue(queue, std::move(item));
    }

    void flushOpenCommandList(CommandQueueObj& queue, CommandListObj& list)
    {
        PreparedList pl{};
        pl.is_open = true;
        {
            std::lock_guard rl(list.record_mutex);
            if (list.submitted_commands >= list.commands.size())
            {
                return;
            }
            const size_t start_cmd = list.submitted_commands;
            pl.is_start = start_cmd == 0;
            pl.minimal = list.minimal_state;
            list.submitted_commands = list.commands.size();
            pl.open_cmds.assign(list.commands.begin() + static_cast<ptrdiff_t>(start_cmd), list.commands.end());
            pl.open_consts = list.constants;
            pl.open_data = list.data;
        }
        objectAddRef(list.refCount());
        pl.list = &list;
        auto batch = std::make_shared<PreparedBatch>();
        batch->vq_scope = std::make_shared<VqScope>(queue.vq_mark);
        batch->lists.push_back(std::move(pl));
        CommandQueueObj::ParkedItem item{};
        item.run = [&queue, batch = std::move(batch)](std::optional<std::pair<VkSemaphore, uint64_t>> gw) mutable {
            return runPreparedBatch(queue, std::move(batch), 0, 0, {}, gw);
        };
        enqueueOrRunOnCommandQueue(queue, std::move(item));
    }
} // namespace ame::xbox::d3d12
