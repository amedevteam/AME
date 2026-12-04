// ExecuteIndirect command signatures that change state per command, or whose commands the Vulkan indirect commands
// cannot read as they are, run as VK_EXT_device_generated_commands.
//
// The console's command processor walks the argument records itself (CCommandSignature::Initialize,
// xgs12_pc_xs.dll 0x180059A50, encodes one microcode operation per argument; D3d12GraphicsCommandList_ExecuteIndirect
// 0x18005AB40 hands it the argument and count buffer addresses). Here a compute pass (indirect_expand.comp) rewrites
// the records into the stream of an indirect commands layout built from the signature and the bound shaders: root
// constants become push constant tokens at the user-data dwords the programs load them from, vertex and index buffer
// views get their guest addresses translated to device addresses, and the console-only commands (DispatchX flags,
// DispatchMeshX) become plain dispatches and mesh draws. The count buffer caps the sequence count on the GPU, so
// nothing waits for the CPU.

#include "xbox/d3d12/command_execute_internal.hpp"

#include "common/log.hpp"
#include "shader/graphics.hpp"

#include <map>

namespace ame::xbox::d3d12
{
    namespace
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
        alignas(uint32_t) constexpr uint8_t kIndirectExpandSpirv[] = {
#embed "indirect_expand.spv"
        };
#pragma clang diagnostic pop
        static_assert(sizeof(kIndirectExpandSpirv) % 4 == 0);

        // indirect_expand.comp's push constants and ops.
        struct ExpandParams
        {
            uint64_t src;
            uint64_t count;
            uint64_t dst;
            uint64_t ops;
            uint64_t table;
            uint64_t sequences;
            uint32_t src_stride;
            uint32_t dst_stride;
            uint32_t max_count;
            uint32_t op_count;
            uint32_t group_size[3];
            uint32_t pad;
        };
        static_assert(sizeof(ExpandParams) == 80);
        constexpr uint32_t kExpandGroup = 64; // indirect_expand.comp local_size_x

        struct ExpandOp
        {
            uint32_t kind;
            uint32_t src_offset;
            uint32_t dst_offset;
            uint32_t arg;
        };
        static_assert(sizeof(ExpandOp) == 16);

        enum : uint32_t
        {
            kOpCopy = 0,
            kOpAddress = 1,
            kOpGroups = 2,
            kOpLimits = 3,
            kOpMeshX = 4,
        };
        constexpr uint32_t kOpAddressOfView = 0xFFFFFFFFu; // kOpAddress: the view's size follows its address
        constexpr uint32_t kOpRecordFlags = 1u;           // kOpGroups / kOpLimits: DISPATCHX records carry flags

        // A token of the indirect commands layout; `a` / `b` are the push constant range (bytes) or the vertex
        // binding.
        struct TokenSpec
        {
            VkIndirectCommandsTokenTypeEXT type{};
            uint32_t offset{0};
            uint32_t a{0};
            uint32_t b{0};
        };
    } // namespace

    struct IndirectState
    {
        VkBackend* vk{nullptr};
        bool tried{false};
        VkPipelineLayout expand_layout{VK_NULL_HANDLE};
        VkShaderEXT expand_shader{VK_NULL_HANDLE};
        std::mutex layouts_mutex{};
        std::map<std::vector<uint64_t>, VkIndirectCommandsLayoutEXT> layouts{};

        ~IndirectState()
        {
            if (!vk)
            {
                return;
            }
            for (const auto& [key, layout] : layouts)
            {
                vk->vkDestroyIndirectCommandsLayoutEXT(vk->device(), layout, nullptr);
            }
            if (expand_shader != VK_NULL_HANDLE)
            {
                vk->destroyShader(expand_shader);
            }
            if (expand_layout != VK_NULL_HANDLE)
            {
                vkDestroyPipelineLayout(vk->device(), expand_layout, nullptr);
            }
        }
    };

    void IndirectStateDeleter::operator()(IndirectState* state) const noexcept
    {
        delete state;
    }

    // Bytes an argument occupies in a command record: the dword counts CCommandSignature::Initialize
    // (xgs12_pc_xs.dll 0x180059A50, root data through ProcessRootDataArgument 0x18005A670) encodes.
    // DispatchRays is the 104-byte D3D12_DISPATCH_RAYS_DESC XDXR rewrites the signature for.
    uint32_t indirectArgumentSize(const IndirectArgumentDesc& a) noexcept
    {
        switch (a.type)
        {
        case kIndirectArgumentDraw: return sizeof(DrawArguments);
        case kIndirectArgumentDrawIndexed: return sizeof(DrawIndexedArguments);
        case kIndirectArgumentDispatch:
        case kIndirectArgumentDispatchMesh:
        case kIndirectArgumentXboxDispatchSingle: return sizeof(DispatchArguments);
        case kIndirectArgumentXboxDispatchX: return sizeof(DispatchXArguments);
        case kIndirectArgumentXboxDispatchMeshX: return sizeof(DispatchMeshXArguments);
        case kIndirectArgumentVertexBufferView: return sizeof(VertexBufferView);
        case kIndirectArgumentIndexBufferView: return sizeof(IndexBufferView);
        case kIndirectArgumentConstant: return a.words[2] * 4u;
        case kIndirectArgumentConstantBufferView:
        case kIndirectArgumentShaderResourceView:
        case kIndirectArgumentUnorderedAccessView:
        case kIndirectArgumentXboxDescriptorTable: return 8u;
        case kIndirectArgumentXboxPipelineState: return 28u; // D3D12XBOX_DESCRIPTOR_PIPELINE_STATE, 7 dwords
        case kIndirectArgumentXboxPrimitiveTopology:
        case kIndirectArgumentXboxDpbbBreakBatch:
        case kIndirectArgumentXboxFlushPipelineX: return 4u;
        case kIndirectArgumentXboxComputeShaderLaunchParametersX: return 8u;
        case kIndirectArgumentXboxPadding: return a.words[0];
        case kIndirectArgumentDispatchRays: return 104u;
        default: return 0u;
        }
    }

    bool needsGeneratedCommands(const CommandSignatureObj& sig, const Cmd& c) noexcept
    {
        if (sig.arguments.size() != 1u)
        {
            return true;
        }
        const IndirectArgumentDesc& a = sig.arguments[0];
        switch (a.type)
        {
        case kIndirectArgumentDispatch: return c.size != 0u; // Vulkan has no dispatch with a count buffer
        case kIndirectArgumentXboxDispatchSingle:
            return c.size != 0u || (a.words[0] & kDispatchFlagUseThreadDimensions) != 0u;
        case kIndirectArgumentXboxDispatchX: // flags in every record
        case kIndirectArgumentXboxDispatchMeshX: return true;
        default: return false;
        }
    }

    namespace
    {
        bool ensureExpandReady(Device& dev)
        {
            std::lock_guard lock(dev.shader_mutex);
            if (!dev.indirect_state)
            {
                dev.indirect_state.reset(new IndirectState{});
                dev.indirect_state->vk = dev.vk.get();
            }
            IndirectState& st = *dev.indirect_state;
            if (st.tried)
            {
                return st.expand_shader != VK_NULL_HANDLE;
            }
            st.tried = true;
            VkBackend& vk = *dev.vk;
            const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ExpandParams)};
            VkPipelineLayoutCreateInfo li{};
            li.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            li.pushConstantRangeCount = 1;
            li.pPushConstantRanges = &range;
            if (vkCreatePipelineLayout(vk.device(), &li, nullptr, &st.expand_layout) != VK_SUCCESS)
            {
                st.expand_layout = VK_NULL_HANDLE;
                return false;
            }
            VkShaderCreateInfoEXT si{};
            si.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
            si.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            si.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
            si.codeSize = sizeof(kIndirectExpandSpirv);
            si.pCode = kIndirectExpandSpirv;
            si.pName = "main";
            si.pushConstantRangeCount = 1;
            si.pPushConstantRanges = &range;
            if (VkResult r = vk.createShader(si, 0, &st.expand_shader); r != VK_SUCCESS)
            {
                st.expand_shader = VK_NULL_HANDLE;
                AME_LOG_WARN("d3d12_xs", "ExecuteIndirect expansion unavailable (shader object: %d)", r);
                return false;
            }
            return true;
        }

        VkIndirectCommandsLayoutEXT commandsLayout(Device& dev, VkPipelineLayout pipeline_layout,
                                                   VkShaderStageFlags stages, VkShaderStageFlags push_stages,
                                                   uint32_t stride, const std::vector<TokenSpec>& tokens)
        {
            std::vector<uint64_t> key{reinterpret_cast<uint64_t>(pipeline_layout), stages, push_stages, stride};
            for (const TokenSpec& t : tokens)
            {
                key.push_back((uint64_t{static_cast<uint32_t>(t.type)} << 32) | t.offset);
                key.push_back((uint64_t{t.a} << 32) | t.b);
            }
            IndirectState& st = *dev.indirect_state;
            std::lock_guard lock(st.layouts_mutex);
            if (const auto it = st.layouts.find(key); it != st.layouts.end())
            {
                return it->second;
            }
            std::vector<VkIndirectCommandsLayoutTokenEXT> vk_tokens(tokens.size());
            std::vector<VkIndirectCommandsPushConstantTokenEXT> push(tokens.size());
            std::vector<VkIndirectCommandsVertexBufferTokenEXT> vertex(tokens.size());
            const VkIndirectCommandsIndexBufferTokenEXT index{VK_INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT};
            for (size_t i = 0; i < tokens.size(); ++i)
            {
                VkIndirectCommandsLayoutTokenEXT& t = vk_tokens[i];
                t.sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT;
                t.type = tokens[i].type;
                t.offset = tokens[i].offset;
                switch (tokens[i].type)
                {
                case VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT:
                    push[i].updateRange = {push_stages, tokens[i].a, tokens[i].b};
                    t.data.pPushConstant = &push[i];
                    break;
                case VK_INDIRECT_COMMANDS_TOKEN_TYPE_VERTEX_BUFFER_EXT:
                    vertex[i].vertexBindingUnit = tokens[i].a;
                    t.data.pVertexBuffer = &vertex[i];
                    break;
                case VK_INDIRECT_COMMANDS_TOKEN_TYPE_INDEX_BUFFER_EXT: t.data.pIndexBuffer = &index; break;
                default: break;
                }
            }
            VkIndirectCommandsLayoutCreateInfoEXT ci{};
            ci.sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT;
            ci.shaderStages = stages;
            ci.indirectStride = stride;
            ci.pipelineLayout = pipeline_layout;
            ci.tokenCount = static_cast<uint32_t>(vk_tokens.size());
            ci.pTokens = vk_tokens.data();
            VkIndirectCommandsLayoutEXT layout = VK_NULL_HANDLE;
            if (VkResult r = dev.vk->vkCreateIndirectCommandsLayoutEXT(dev.vk->device(), &ci, nullptr, &layout);
                r != VK_SUCCESS)
            {
                AME_LOG_WARN("d3d12_xs", "ExecuteIndirect: vkCreateIndirectCommandsLayoutEXT failed (%d)", r);
                layout = VK_NULL_HANDLE;
            }
            st.layouts.emplace(std::move(key), layout);
            return layout;
        }

        // The generated sequence of one signature for the bound programs.
        struct Plan
        {
            std::vector<ExpandOp> ops{};
            std::vector<TokenSpec> tokens{};
            uint32_t stride{0};
            bool index_buffer{false}; // the sequence binds its own index buffer
            bool uses_table{false};   // ops translate guest addresses
            const char* unsupported{nullptr};
            uint32_t unsupported_type{0};
        };

        // Where a stage's program loads its user data: the push constant dword of its user-data dword 0, and how
        // many there are.
        struct PlanStage
        {
            const shader::NativeProgram* program{nullptr};
            uint32_t push_base{0};
            uint32_t push_dwords{0};
        };

        bool usesRootParameter(std::span<const PlanStage> stages, uint32_t index)
        {
            for (const PlanStage& s : stages)
            {
                for (const auto& rl : s.program->root_layout)
                {
                    if (rl.root_slot == index)
                    {
                        return true;
                    }
                }
            }
            return false;
        }

        Plan buildPlan(const CommandSignatureObj& sig, std::span<const PlanStage> stages, bool compute, bool mesh,
                       uint32_t slots_used)
        {
            Plan plan;
            auto place = [&](uint32_t bytes, uint32_t align) {
                plan.stride = (plan.stride + align - 1u) / align * align;
                const uint32_t at = plan.stride;
                plan.stride += bytes;
                return at;
            };
            auto fail = [&](const char* why, uint32_t type) {
                plan.unsupported = why;
                plan.unsupported_type = type;
            };
            uint32_t src = 0;
            for (size_t i = 0; i < sig.arguments.size() && !plan.unsupported; ++i)
            {
                const IndirectArgumentDesc& a = sig.arguments[i];
                const bool last = i + 1 == sig.arguments.size();
                switch (a.type)
                {
                case kIndirectArgumentConstant: {
                    const uint32_t first = a.words[1];
                    const uint32_t count = a.words[2];
                    for (const PlanStage& s : stages)
                    {
                        for (const auto& rl : s.program->root_layout)
                        {
                            if (rl.root_type != shader::root_entry::constants || rl.root_slot != a.words[0])
                            {
                                continue;
                            }
                            // The constants the program has in user SGPRs (the rest are not loaded, as in userData).
                            const uint32_t lo = first;
                            const uint32_t hi = std::min(first + count, rl.user_sgprs);
                            if (lo >= hi)
                            {
                                continue;
                            }
                            if (rl.first_user_data_dword + hi > s.push_dwords)
                            {
                                fail("root constants in spilled user data", a.type);
                                break;
                            }
                            const uint32_t n = hi - lo;
                            const uint32_t at = place(n * 4u, 4u);
                            plan.ops.push_back({kOpCopy, src + (lo - first) * 4u, at, n});
                            plan.tokens.push_back({VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT, at,
                                                   (s.push_base + rl.first_user_data_dword + lo) * 4u, n * 4u});
                        }
                    }
                    break;
                }
                case kIndirectArgumentConstantBufferView:
                case kIndirectArgumentShaderResourceView:
                case kIndirectArgumentUnorderedAccessView:
                case kIndirectArgumentXboxDescriptorTable:
                    // Translated programs bind root descriptors and tables as descriptors written when the command
                    // is recorded; a parameter no bound program reads changes nothing.
                    if (usesRootParameter(stages, a.words[0]))
                    {
                        fail("per-command root descriptors and descriptor tables", a.type);
                    }
                    break;
                case kIndirectArgumentVertexBufferView: {
                    if (compute || mesh || (slots_used & (1u << a.words[0])) == 0u)
                    {
                        break; // no vertex input reads the slot
                    }
                    const uint32_t at = place(sizeof(VkBindVertexBufferIndirectCommandEXT), 8u);
                    // Size and stride first: a guest address outside every import binds a null (zero-size) buffer.
                    plan.ops.push_back({kOpCopy, src + 8u, at + 8u, 2u});
                    plan.ops.push_back({kOpAddress, src, at, kOpAddressOfView});
                    plan.tokens.push_back({VK_INDIRECT_COMMANDS_TOKEN_TYPE_VERTEX_BUFFER_EXT, at, a.words[0], 0u});
                    plan.uses_table = true;
                    break;
                }
                case kIndirectArgumentIndexBufferView: {
                    if (compute || mesh)
                    {
                        break;
                    }
                    const uint32_t at = place(sizeof(VkBindIndexBufferIndirectCommandEXT), 8u);
                    // DXGI input mode: the view's DXGI_FORMAT as it is.
                    plan.ops.push_back({kOpCopy, src + 8u, at + 8u, 2u});
                    plan.ops.push_back({kOpAddress, src, at, kOpAddressOfView});
                    plan.tokens.push_back({VK_INDIRECT_COMMANDS_TOKEN_TYPE_INDEX_BUFFER_EXT, at, 0u, 0u});
                    plan.uses_table = true;
                    plan.index_buffer = true;
                    break;
                }
                case kIndirectArgumentXboxPadding:
                case kIndirectArgumentXboxPrimitiveTopology: // must match the pipeline state's topology
                case kIndirectArgumentXboxDpbbBreakBatch:    // a binning hint
                    break;
                case kIndirectArgumentDraw:
                case kIndirectArgumentDrawIndexed:
                case kIndirectArgumentDispatchMesh: {
                    if (!last || compute || (a.type == kIndirectArgumentDispatchMesh) != mesh)
                    {
                        fail("an action argument for the other pipeline kind or before the last argument", a.type);
                        break;
                    }
                    const uint32_t bytes = indirectArgumentSize(a);
                    const uint32_t at = place(bytes, 4u);
                    plan.ops.push_back({kOpCopy, src, at, bytes / 4u});
                    plan.tokens.push_back({a.type == kIndirectArgumentDraw          ? VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_EXT
                                           : a.type == kIndirectArgumentDrawIndexed ? VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_EXT
                                                                                    : VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_EXT,
                                           at, 0u, 0u});
                    break;
                }
                case kIndirectArgumentXboxDispatchMeshX: {
                    if (!last || !mesh)
                    {
                        fail("an action argument for the other pipeline kind or before the last argument", a.type);
                        break;
                    }
                    // The payload address (Reserved1_And_PayloadAddr_39_36, PayloadAddr_35_4) reaches no translated
                    // program: mesh programs reading an amplification payload are not translated.
                    const uint32_t at = place(sizeof(DispatchArguments), 4u);
                    plan.ops.push_back({kOpMeshX, src, at, 0u});
                    plan.tokens.push_back({VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_EXT, at, 0u, 0u});
                    break;
                }
                case kIndirectArgumentDispatch:
                case kIndirectArgumentXboxDispatchX:
                case kIndirectArgumentXboxDispatchSingle: {
                    if (!last || !compute)
                    {
                        fail("an action argument for the other pipeline kind or before the last argument", a.type);
                        break;
                    }
                    // DISPATCHX records carry their D3D12XBOX_DISPATCH_FLAGS; DISPATCH_SINGLE has them in the
                    // signature (CCommandSignature::Initialize keeps DispatchSingle.Flags as the dispatch initiator).
                    const bool record_flags = a.type == kIndirectArgumentXboxDispatchX;
                    const uint32_t sig_flags = a.type == kIndirectArgumentXboxDispatchSingle ? a.words[0] : 0u;
                    const uint32_t arg = (record_flags ? kOpRecordFlags : 0u) | (sig_flags << 8);
                    if (record_flags || (sig_flags & kDispatchFlagUseThreadDimensions) != 0u)
                    {
                        // Thread-dimension dispatches bound their last groups by the thread counts.
                        const uint32_t limits = place(12u, 4u);
                        plan.ops.push_back({kOpLimits, src, limits, arg});
                        plan.tokens.push_back({VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT, limits,
                                               shader::kComputeDispatchLimitOffsetDwords * 4u, 12u});
                    }
                    const uint32_t at = place(sizeof(DispatchArguments), 4u);
                    plan.ops.push_back({kOpGroups, src, at, arg});
                    plan.tokens.push_back({VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT, at, 0u, 0u});
                    break;
                }
                default:
                    // PIPELINE_STATE, FLUSH_PIPELINEX (a cache flush and wait between commands),
                    // COMPUTE_SHADER_LAUNCH_PARAMETERSX and DispatchRays.
                    fail("the argument type", a.type);
                    break;
                }
                src += indirectArgumentSize(a);
            }
            if (!plan.unsupported && (plan.tokens.empty() || plan.tokens.back().type ==
                                                                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT))
            {
                fail("a signature without an action argument", 0u);
            }
            plan.stride = std::max<uint32_t>((plan.stride + 3u) & ~3u, 4u);
            return plan;
        }
    } // namespace

    std::optional<GeneratedIndirect> Translation::prepareGeneratedCommands(const ExecState& st, const Cmd& c,
                                                                           bool compute)
    {
        const auto* sig = reinterpret_cast<const CommandSignatureObj*>(c.a);
        if (!vk.generatedCommands())
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "ExecuteIndirect: signatures with argument type %u need VK_EXT_device_generated_commands",
                    sig->arguments.back().type);
            return std::nullopt;
        }
        if (!ensureExpandReady(dev))
        {
            return std::nullopt;
        }
        std::vector<PlanStage> stages;
        VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
        VkShaderStageFlags push_stages = 0;
        bool mesh = false;
        uint32_t slots_used = 0;
        std::array<uint32_t, 3> group_size{1u, 1u, 1u};
        if (compute)
        {
            const PipelineStateObj* pso = st.pso;
            stages.push_back({&pso->program, 0u, kUserDataDwords});
            pipeline_layout = pso->pipeline_layout;
            push_stages = VK_SHADER_STAGE_COMPUTE_BIT;
            group_size = pso->program.threadgroup_size;
        }
        else
        {
            const GraphicsPipeline& p = *st.gfx_pso->graphics;
            for (const auto& sh : p.shaders)
            {
                stages.push_back({&sh->program, shader::graphicsUserDataOffsetDwords(sh->iface.stage),
                                  kGraphicsUserDataDwords});
            }
            pipeline_layout = p.layout;
            push_stages = VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_MESH_BIT_EXT;
            mesh = p.mesh;
            slots_used = p.slots_used;
        }
        const Plan plan = buildPlan(*sig, stages, compute, mesh, slots_used);
        if (plan.unsupported)
        {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true))
            {
                AME_LOG_WARN("d3d12_xs", "ExecuteIndirect skipped: %s (argument type %u) is not supported",
                             plan.unsupported, plan.unsupported_type);
            }
            return std::nullopt;
        }
        const auto& props = vk.generatedCommandsProperties();
        if (plan.stride > props.maxIndirectCommandsIndirectStride ||
            plan.tokens.size() > props.maxIndirectCommandsTokenCount)
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "ExecuteIndirect skipped: a generated sequence of %u bytes exceeds the device limits",
                    plan.stride);
            return std::nullopt;
        }
        auto args = vk.resolve(c.b, uint64_t{sig->byte_stride} * (c.count - 1u) + std::max(sig->byte_stride, 4u));
        auto count = c.size ? vk.resolve(c.size, 4) : std::nullopt;
        if (!args || (c.size && !count))
        {
            return std::nullopt;
        }
        VkDeviceSize table_bytes = 0;
        std::optional<VkGpuRange> table;
        if (plan.uses_table)
        {
            table = guestAddressTable(table_bytes);
            if (!table)
            {
                static std::atomic<bool> logged{false};
                logOnce(logged, "ExecuteIndirect: the guest address table (%s) could not be built; buffer views bind "
                                "null buffers",
                        vk.deviceName().c_str());
            }
        }

        GeneratedIndirect g{};
        g.max_count = c.count;
        g.stride = plan.stride;
        g.pipeline_layout = pipeline_layout;
        g.push_stages = push_stages;
        g.index_buffer = plan.index_buffer;
        VkDeviceAddress ops_address = 0;
        uint8_t* ops = allocateData(plan.ops.size() * sizeof(ExpandOp), ops_address);
        uint8_t* stream = allocateData(uint64_t{plan.stride} * c.count, g.stream);
        uint8_t* sequences = allocateData(4u, g.sequences);
        if (!ops || !stream || !sequences)
        {
            return std::nullopt;
        }
        std::memcpy(ops, plan.ops.data(), plan.ops.size() * sizeof(ExpandOp));
        for (const TokenSpec& t : plan.tokens)
        {
            g.tokens.push_back({static_cast<uint32_t>(t.type), t.offset, t.a, t.b});
        }

        ExpandParams pc{};
        pc.src = args->address;
        pc.count = count ? count->address : 0u;
        pc.dst = g.stream;
        pc.ops = ops_address;
        pc.table = table ? table->address : 0u;
        pc.sequences = g.sequences;
        pc.src_stride = sig->byte_stride;
        pc.dst_stride = plan.stride;
        pc.max_count = c.count;
        pc.op_count = static_cast<uint32_t>(plan.ops.size());
        std::copy(group_size.begin(), group_size.end(), pc.group_size);

        // The expansion is the translation's own work: an open pipeline statistics query must not count its
        // invocations, so its segment ends here and the next one begins after it. Occlusion segments count samples
        // only and stay open; they see the generated draws themselves.
        closeQuerySegments(kQueryStreamStatistics);
        endRendering();
        const IndirectState& is = *dev.indirect_state;
        const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
        vk.vkCmdBindShadersEXT(cb, 1, &stage, &is.expand_shader);
        vkCmdPushConstants(cb, is.expand_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, (c.count + kExpandGroup - 1u) / kExpandGroup, 1u, 1u);
        // The generated commands read the stream and the sequence count the expansion wrote.
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT;
        mb.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT;
        VkDependencyInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cb, &di);
        openQuerySegments();
        return g;
    }

    void Translation::executeGeneratedCommands(const GeneratedIndirect& g, std::span<const VkShaderEXT> shaders,
                                               VkShaderStageFlags stages)
    {
        std::vector<TokenSpec> tokens;
        for (const auto& t : g.tokens)
        {
            tokens.push_back({static_cast<VkIndirectCommandsTokenTypeEXT>(t[0]), t[1], t[2], t[3]});
        }
        const VkIndirectCommandsLayoutEXT layout =
            commandsLayout(dev, g.pipeline_layout, stages, g.push_stages, g.stride, tokens);
        if (layout == VK_NULL_HANDLE)
        {
            return;
        }
        std::vector<VkShaderEXT> bound;
        for (const VkShaderEXT s : shaders)
        {
            if (s != VK_NULL_HANDLE)
            {
                bound.push_back(s);
            }
        }
        VkGeneratedCommandsShaderInfoEXT shader_info{};
        shader_info.sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_SHADER_INFO_EXT;
        shader_info.shaderCount = static_cast<uint32_t>(bound.size());
        shader_info.pShaders = bound.data();
        VkGeneratedCommandsMemoryRequirementsInfoEXT req_info{};
        req_info.sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_MEMORY_REQUIREMENTS_INFO_EXT;
        req_info.pNext = &shader_info;
        req_info.indirectCommandsLayout = layout;
        req_info.maxSequenceCount = g.max_count;
        VkMemoryRequirements2 req{};
        req.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
        vk.vkGetGeneratedCommandsMemoryRequirementsEXT(vk.device(), &req_info, &req);
        VkDeviceAddress preprocess = 0;
        const VkDeviceSize preprocess_size = req.memoryRequirements.size;
        if (preprocess_size != 0u)
        {
            // Each execution gets memory of its own (arenas return only once the submission completes), so the
            // preprocessing of one never overwrites what another still reads.
            const VkDeviceSize align = std::max<VkDeviceSize>(req.memoryRequirements.alignment, 4u);
            auto aligned_offset = [&](const VkDescriptorArena& a) {
                return (a.address + a.used + align - 1u) / align * align - a.address;
            };
            if (!preprocess_arena || aligned_offset(*preprocess_arena) + preprocess_size > preprocess_arena->size)
            {
                preprocess_arena = vk.acquirePreprocessArena(preprocess_size + align,
                                                             req.memoryRequirements.memoryTypeBits);
                if (!preprocess_arena)
                {
                    static std::atomic<bool> logged{false};
                    logOnce(logged, "ExecuteIndirect skipped: no preprocess memory for %llu bytes",
                            static_cast<unsigned long long>(preprocess_size));
                    return;
                }
                arenas.push_back(preprocess_arena);
            }
            const VkDeviceSize offset = aligned_offset(*preprocess_arena);
            preprocess_arena->used = offset + preprocess_size;
            preprocess = preprocess_arena->address + offset;
        }
        VkGeneratedCommandsInfoEXT info{};
        info.sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT;
        info.pNext = &shader_info;
        info.shaderStages = stages;
        info.indirectCommandsLayout = layout;
        info.indirectAddress = g.stream;
        info.indirectAddressSize = uint64_t{g.stride} * g.max_count;
        info.preprocessAddress = preprocess;
        info.preprocessSize = preprocess_size;
        info.maxSequenceCount = g.max_count;
        info.sequenceCountAddress = g.sequences;
        vk.vkCmdExecuteGeneratedCommandsEXT(cb, VK_FALSE, &info);
    }
} // namespace ame::xbox::d3d12
