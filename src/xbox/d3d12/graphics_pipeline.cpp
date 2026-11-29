// Graphics PSOs to VK_EXT_shader_object stages and baked dynamic state.

#include "common/hash.hpp"
#include "shader/dxbc.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/overlay.hpp"
#include "xbox/d3d12/shader_dump.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <set>
#include <type_traits>
#include <unordered_set>

namespace ame::xbox::d3d12
{
    // Result of translating one DXBC stage (shared by all PSOs using the bytecode with the same options).
    struct TranslatedStage
    {
        shader::NativeProgram program{};
        shader::CompiledGraphicsStage compiled{};
        std::vector<uint8_t> bytecode{}; // kept for AME_SHADER_DUMP only
    };

    namespace
    {
        // Both stages read a root table through the same address and are normally compiled for the same shape.
        // Some GTA 6 Scaleform programs have a VS built for a smaller table than the PS. Its reads move to the
        // PS entry with the same register, if that entry is not another resource type.
        std::vector<TableRemap> tableRemapFor(const shader::NativeProgram& geo, const shader::NativeProgram& ps)
        {
            auto layout_of = [](const shader::NativeProgram& p, uint32_t slot) {
                std::vector<std::pair<uint32_t, uint32_t>> v; // (offset in dwords, register)
                for (const auto& rl : p.root_layout)
                {
                    if (rl.root_type == shader::root_entry::table && rl.root_slot == slot)
                    {
                        v.emplace_back(rl.table_offset_dwords, rl.base_register);
                    }
                }
                return v;
            };
            std::vector<TableRemap> remap;
            for (const auto& g : geo.used_resources)
            {
                if (g.root_type != shader::root_entry::table)
                {
                    continue;
                }
                const auto lg = layout_of(geo, g.root_slot);
                const auto lp = layout_of(ps, g.root_slot);
                if (lp.empty() || lg.size() == lp.size())
                {
                    continue;
                }
                uint32_t candidates = 0;
                uint32_t to = 0;
                for (const auto& [offset, reg] : lp)
                {
                    const auto& used = ps.used_resources;
                    const bool other_type = std::any_of(used.begin(), used.end(), [&](const auto& u) {
                        return u.root_type == g.root_type && u.root_slot == g.root_slot &&
                               u.table_offset_dwords == offset && u.resource_type != g.resource_type;
                    });
                    if (reg == g.lower_bound && !other_type)
                    {
                        ++candidates;
                        to = offset;
                    }
                }
                const bool moved = candidates == 1 && to != g.table_offset_dwords;
                if (moved)
                {
                    remap.push_back({g.first_user_data_dword, g.table_offset_dwords * 4, to * 4});
                }
                static std::mutex m;
                static std::set<std::pair<uint64_t, uint64_t>> seen;
                const uint64_t hg = shader::programCodeHash(geo.code);
                const uint64_t hp = shader::programCodeHash(ps.code);
                std::lock_guard lock(m);
                if (seen.size() < 64 && seen.emplace(hg, hp).second)
                {
                    AME_LOG_DEBUG("d3d12_xs", "PSO %016llx/%016llx: root table %u has %zu entries, PS %zu, read at +%u",
                                 static_cast<unsigned long long>(hg), static_cast<unsigned long long>(hp), g.root_slot,
                                 lg.size(), lp.size(), moved ? to : g.table_offset_dwords);
                }
            }
            return remap;
        }

        template <class T>
        void logOnce(std::atomic<bool>& flag, const char* fmt, T arg)
        {
            if (!flag.exchange(true))
            {
                AME_LOG_WARN("d3d12_xs", fmt, arg);
            }
        }

        // The parsed PSO, independent of whether it came from a stream or a GRAPHICS_PIPELINE_STATE_DESC.
        struct PsoDescription
        {
            uint64_t root_signature{0};
            ShaderBytecode vs{}, ps{}, gs{}, hs{}, ds{}, ms{}, as{}, cs{};
            BlendDesc blend{};
            uint32_t sample_mask{0xFFFFFFFFu};
            RasterizerDesc rasterizer{3, 3, 0, 0, 0.0f, 0.0f, 1, 0, 0, 0, 0};
            DepthStencilDesc1 depth_stencil{};
            InputLayoutDesc input_layout{};
            uint32_t ib_strip_cut{0};
            uint32_t topology_type{kTopologyTypeTriangle};
            RtFormatArray rt_formats{};
            uint32_t dsv_format{0};
            SampleDesc sample{1, 0};
        };

        void defaultState(PsoDescription& d)
        {
            for (auto& rt : d.blend.render_target)
            {
                rt = {0, 0, 2, 1, 1, 2, 1, 1, 4, 0xF}; // ONE/ZERO/ADD, LOGIC_OP_NOOP, write all
            }
            d.depth_stencil = {1, 1, 2, 0, 0xFF, 0xFF, 0, {1, 1, 1, 8}, {1, 1, 1, 8}, 0};
        }

        template <class T>
        bool readPayload(const uint8_t* base, size_t size, size_t off, T& out)
        {
            if (off + sizeof(T) > size)
            {
                return false;
            }
            std::memcpy(&out, base + off, sizeof(T));
            return true;
        }

        // D3D12_PIPELINE_STATE_STREAM_DESC: a sequence of {type, payload} entries, each starting on 8 bytes with
        // the payload at its natural alignment (GTA 6 builds a fixed 688-byte stream of 15 entries).
        bool parseStream(const PipelineStateStreamDesc& desc, PsoDescription& out, std::string& err)
        {
            const auto* base = static_cast<const uint8_t*>(desc.stream);
            const size_t size = desc.size_in_bytes;
            if (!base || size == 0)
            {
                err = "empty stream";
                return false;
            }
            defaultState(out);
            size_t pos = 0;
            while (pos + 4 <= size)
            {
                uint32_t type = 0;
                std::memcpy(&type, base + pos, 4);
                size_t align = 4;
                size_t bytes = 4;
                void* dst = nullptr;
                uint32_t scratch = 0;
                switch (type)
                {
                case kSubobjectRootSignature: align = 8; bytes = 8; dst = &out.root_signature; break;
                case kSubobjectVs: align = 8; bytes = 16; dst = &out.vs; break;
                case kSubobjectPs: align = 8; bytes = 16; dst = &out.ps; break;
                case kSubobjectDs: align = 8; bytes = 16; dst = &out.ds; break;
                case kSubobjectHs: align = 8; bytes = 16; dst = &out.hs; break;
                case kSubobjectGs: align = 8; bytes = 16; dst = &out.gs; break;
                case kSubobjectCs: align = 8; bytes = 16; dst = &out.cs; break;
                case kSubobjectAs: align = 8; bytes = 16; dst = &out.as; break;
                case kSubobjectMs: align = 8; bytes = 16; dst = &out.ms; break;
                case kSubobjectStreamOutput: align = 8; bytes = sizeof(StreamOutputDesc); break;
                case kSubobjectBlend: bytes = sizeof(BlendDesc); dst = &out.blend; break;
                case kSubobjectSampleMask: dst = &out.sample_mask; break;
                case kSubobjectRasterizer: bytes = sizeof(RasterizerDesc); dst = &out.rasterizer; break;
                case kSubobjectDepthStencil:
                    bytes = kDepthStencilDescBytes;
                    dst = &out.depth_stencil;
                    out.depth_stencil.depth_bounds_test_enable = 0;
                    break;
                case kSubobjectDepthStencil1: bytes = sizeof(DepthStencilDesc1); dst = &out.depth_stencil; break;
                case kSubobjectInputLayout: align = 8; bytes = sizeof(InputLayoutDesc); dst = &out.input_layout; break;
                case kSubobjectIbStripCutValue: dst = &out.ib_strip_cut; break;
                case kSubobjectPrimitiveTopology: dst = &out.topology_type; break;
                case kSubobjectRenderTargetFormats: bytes = sizeof(RtFormatArray); dst = &out.rt_formats; break;
                case kSubobjectDepthStencilFormat: dst = &out.dsv_format; break;
                case kSubobjectSampleDesc: bytes = sizeof(SampleDesc); dst = &out.sample; break;
                case kSubobjectNodeMask:
                case kSubobjectFlags: dst = &scratch; break;
                case kSubobjectCachedPso: align = 8; bytes = sizeof(CachedPipelineState); break;
                case kSubobjectViewInstancing: align = 8; bytes = kViewInstancingDescBytes; break;
                case kSubobjectXboxPixelShaderOptions: bytes = kXboxPixelShaderOptionsBytes; break;
                case kSubobjectXboxDepthStencilOptions: bytes = sizeof(XboxDepthStencilOptionsDesc); break;
                case kSubobjectXboxGraphicsShaderLimits: bytes = kXboxGraphicsShaderLimitsBytes; break;
                case kSubobjectXboxTessellationParameters: bytes = kXboxTessellationParametersBytes; break;
                case kSubobjectXboxComputeShaderLimits: bytes = kXboxComputeShaderLimitsBytes; break;
                default: err = "unknown subobject type " + std::to_string(type); return false;
                }
                const size_t payload = (pos + 4 + align - 1) / align * align;
                if (payload + bytes > size)
                {
                    err = "subobject " + std::to_string(type) + " overruns the stream";
                    return false;
                }
                if (dst)
                {
                    std::memcpy(dst, base + payload, bytes);
                }
                pos = (payload + bytes + 7) / 8 * 8;
            }
            return true;
        }

        void fromGraphicsDesc(const GraphicsPipelineStateDesc& g, PsoDescription& out)
        {
            out.root_signature = g.root_signature;
            out.vs = g.vs;
            out.ps = g.ps;
            out.gs = g.gs;
            out.hs = g.hs;
            out.ds = g.ds;
            out.blend = g.blend_state;
            out.sample_mask = g.sample_mask;
            out.rasterizer = g.rasterizer_state;
            std::memcpy(&out.depth_stencil, g.depth_stencil_state, kDepthStencilDescBytes);
            out.depth_stencil.depth_bounds_test_enable = 0;
            out.input_layout = g.input_layout;
            out.ib_strip_cut = g.ib_strip_cut_value;
            out.topology_type = g.primitive_topology_type;
            std::copy(std::begin(g.rtv_formats), std::end(g.rtv_formats), out.rt_formats.formats);
            out.rt_formats.num_render_targets = g.num_render_targets;
            out.dsv_format = g.dsv_format;
            out.sample = g.sample;
        }

        bool present(const ShaderBytecode& b) noexcept
        {
            return b.bytecode != 0 && b.length != 0;
        }

        VkShaderStageFlagBits vkStageFor(shader::HwStage stage) noexcept
        {
            switch (stage)
            {
            case shader::HwStage::vs:
            case shader::HwStage::es: return VK_SHADER_STAGE_VERTEX_BIT;
            case shader::HwStage::ps: return VK_SHADER_STAGE_FRAGMENT_BIT;
            case shader::HwStage::ms: return VK_SHADER_STAGE_MESH_BIT_EXT;
            case shader::HwStage::gs: return VK_SHADER_STAGE_GEOMETRY_BIT;
            default: return static_cast<VkShaderStageFlagBits>(0);
            }
        }

        std::shared_ptr<const TranslatedStage> translate(Device& dev, const ShaderBytecode& code,
                                                          std::initializer_list<shader::HwStage> stages,
                                                          const shader::GraphicsCompileOptions& options)
        {
            const auto* bytes = reinterpret_cast<const uint8_t*>(code.bytecode);
            uint64_t key = fnv1a(bytes, code.length);
            for (shader::HwStage want : stages)
            {
                key = fnv1a(&want, sizeof(want), key);
            }
            key = fnv1a(&options.render_target_types, sizeof(options.render_target_types), key);
            key = fnv1a(&options.vertex_id_includes_base, sizeof(options.vertex_id_includes_base), key);
            key = fnv1a(&options.render_target_alpha_only, sizeof(options.render_target_alpha_only), key);
            {
                std::lock_guard lock(dev.shader_mutex);
                if (auto it = dev.translations.find(key); it != dev.translations.end())
                {
                    return it->second;
                }
            }
            std::shared_ptr<TranslatedStage> out;
            std::string err;
            auto container = shader::DxbcContainer::parse(std::span<const uint8_t>(bytes, code.length), &err);
            auto programs = container ? shader::extractXboxPrograms(*container, &err) : std::nullopt;
            const shader::NativeProgram* program = nullptr;
            for (shader::HwStage want : stages)
            {
                for (size_t i = 0; programs && i < programs->size(); ++i)
                {
                    if (!program && (*programs)[i].stage == want)
                    {
                        program = &(*programs)[i];
                    }
                }
            }
            if (!program)
            {
                AME_LOG_WARN("d3d12_xs", "graphics PSO: no supported native program in the bytecode (%s)",
                             err.empty() ? "legacy ES/GS or HS/DS pipeline" : err.c_str());
            }
            else
            {
                shader::GraphicsCompileOptions stage_options = options;
                stage_options.features = dev.vk->shaderFeatures();
                const VkShaderStageFlags vk_stage = vkStageFor(program->stage);
                stage_options.features.subgroup64 =
                    stage_options.features.subgroup64 && ((dev.vk->subgroupSizeStages() & vk_stage) != 0);
                const std::span<const uint8_t> bytecode(bytes, code.length);
                // The program is the first of `stages` the bytecode has, and the options hold the features.
                static_assert(std::has_unique_object_representations_v<shader::GraphicsCompileOptions>);
                Md5 h = TranslationCache::keyBase("graphics", stage_options.features);
                for (shader::HwStage want : stages)
                {
                    h.updateValue(want);
                }
                const Md5Digest disk_key = h.updateValue(stage_options).update(bytecode).finish();
                if (auto compiled = dev.translation_store.getOrTranslate<shader::CompiledGraphicsStage>(
                        disk_key, [&] { return shader::compileGraphicsStage(*program, stage_options, &err); },
                        program->code.size()))
                {
                    out = std::make_shared<TranslatedStage>();
                    out->program = *program;
                    out->compiled = std::move(*compiled);
                    if (shaderDumpEnabled())
                    {
                        out->bytecode.assign(bytecode.begin(), bytecode.end());
                        shaderDumpRecord(out->program, bytecode, out->compiled.spirv, {});
                    }
                }
                else
                {
                    AME_LOG_WARN("d3d12_xs", "graphics PSO: %s translation failed (%016llx): %s",
                                 shader::hwStageName(program->stage),
                                 static_cast<unsigned long long>(shader::programCodeHash(program->code)), err.c_str());
                    shaderDumpRecord(*program, bytecode, {}, err.empty() ? "translation failed" : err);
                }
            }
            std::lock_guard lock(dev.shader_mutex);
            dev.translations.emplace(key, out);
            return out;
        }

        // Rewrites Set 0 DescriptorSet decorations to `set` (the stage's slot), and maps bindless heap sets (1/2)
        // to the graphics bindless slots (kGraphicsSetResourceHeap / kGraphicsSetSamplerHeap).
        void setDescriptorSet(std::vector<uint32_t>& spirv, uint32_t set)
        {
            constexpr uint32_t kOpDecorate = 71;
            constexpr uint32_t kDecorationDescriptorSet = 34;
            for (size_t i = 5; i < spirv.size();)
            {
                const uint32_t words = spirv[i] >> 16;
                if (words == 0)
                {
                    break;
                }
                if ((spirv[i] & 0xFFFFu) == kOpDecorate && words >= 4 && spirv[i + 2] == kDecorationDescriptorSet)
                {
                    if (spirv[i + 3] == 0u)
                    {
                        spirv[i + 3] = set;
                    }
                    else if (spirv[i + 3] == shader::bindless_layout::kResourceSet)
                    {
                        spirv[i + 3] = kGraphicsSetResourceHeap;
                    }
                    else if (spirv[i + 3] == shader::bindless_layout::kSamplerSet)
                    {
                        spirv[i + 3] = kGraphicsSetSamplerHeap;
                    }
                }
                i += words;
            }
        }

        // RADV/ACO (Mesa 25-26) miscompiles a PS that reads gl_HelperInvocation before WQM is needed: the demote
        // clears EXEC and nothing is drawn. ame_shader seeds EXEC from !gl_HelperInvocation, so the load becomes
        // `false` on that driver. Helper lanes then count as active, which only matters to cross-lane ops.
        void dropHelperInvocationReads(std::vector<uint32_t>& spirv)
        {
            constexpr uint32_t kOpDecorate = 71;
            constexpr uint32_t kOpLoad = 61;
            constexpr uint32_t kOpCopyObject = 83;
            constexpr uint32_t kOpConstantFalse = 42;
            constexpr uint32_t kDecorationBuiltIn = 11;
            constexpr uint32_t kBuiltInHelperInvocation = 23;
            uint32_t helper = 0;
            uint32_t false_id = 0;
            for (size_t i = 5; i < spirv.size();)
            {
                const uint32_t words = spirv[i] >> 16;
                const uint32_t op = spirv[i] & 0xFFFFu;
                if (words == 0)
                {
                    return;
                }
                if (op == kOpDecorate && words >= 4 && spirv[i + 2] == kDecorationBuiltIn &&
                    spirv[i + 3] == kBuiltInHelperInvocation)
                {
                    helper = spirv[i + 1];
                }
                if (op == kOpConstantFalse && words == 3)
                {
                    false_id = spirv[i + 2];
                }
                if (op == kOpLoad && words == 4 && helper && false_id && spirv[i + 3] == helper)
                {
                    spirv[i] = (4u << 16) | kOpCopyObject;
                    spirv[i + 3] = false_id;
                }
                i += words;
            }
        }

        bool sameSemantic(const shader::InterfaceSemantic& a, const shader::InterfaceSemantic& b)
        {
            if (a.index != b.index || a.name.size() != b.name.size())
            {
                return false;
            }
            for (size_t i = 0; i < a.name.size(); ++i)
            {
                if (std::toupper(static_cast<unsigned char>(a.name[i])) != std::toupper(static_cast<unsigned char>(b.name[i])))
                {
                    return false;
                }
            }
            return true;
        }

        // VS/MS output locations -> the PS input location with the same semantic; outputs the PS does not read move
        // to locations the PS leaves free.
        std::vector<shader::LocationRemap> linkLocations(const shader::GraphicsInterface& producer,
                                                           const shader::GraphicsInterface* consumer)
        {
            std::vector<shader::LocationRemap> remap;
            if (!consumer)
            {
                return remap;
            }
            uint64_t used = 0;
            for (const auto& in : consumer->inputs)
            {
                used |= 1ull << (in.location & 63u);
            }
            std::vector<const shader::InterfaceLocation*> unmatched;
            for (const auto& out : producer.outputs)
            {
                const shader::InterfaceLocation* match = nullptr;
                for (const auto& in : consumer->inputs)
                {
                    if (in.high_half != out.high_half)
                    {
                        continue;
                    }
                    for (const auto& so : out.semantics)
                    {
                        for (const auto& si : in.semantics)
                        {
                            if (!match && sameSemantic(so, si))
                            {
                                match = &in;
                            }
                        }
                    }
                }
                if (match)
                {
                    remap.push_back({out.location, match->location});
                }
                else
                {
                    unmatched.push_back(&out);
                }
            }
            uint32_t next = 0;
            for (const auto* out : unmatched)
            {
                while (next < 64 && (used >> next) & 1u)
                {
                    ++next;
                }
                if (next >= 64)
                {
                    break;
                }
                used |= 1ull << next;
                remap.push_back({out->location, next});
            }
            return remap;
        }

        constexpr VkShaderStageFlags kAllStages = VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_MESH_BIT_EXT;

        // The descriptor set layouts of one PSO's stages. Every shader object bound for a draw must be created with
        // identically defined set layout arrays (VUID-vkCmdDraw-None-08879); on NVIDIA a fragment shader created
        // with another array than its vertex shader read its descriptors from an unmapped address.
        // Each stage is therefore created with the whole PSO's array, whose definitions (`key`) are part of the
        // shader object cache key. `bindings` (per stage set, empty for the stage's own numbering) are the binding
        // numbers of the shared layout below.
        struct PsoSetLayouts
        {
            std::array<VkDescriptorSetLayout, kGraphicsSets> sets{};
            uint64_t key{0};
            std::array<std::vector<uint32_t>, kGraphicsStageSets> bindings{};
        };

        // Per-PSO arrays need one shader object per set-layout pairing, which roughly doubled GTA 6's graphics
        // objects. Programs whose Set 0 bindings fit share one layout per set instead, renumbered by class.
        // Bindless descriptor arrays live in Sets 3 and 4, never in the per-stage set.
        struct SharedSetClass
        {
            VkDescriptorType type;
            uint32_t capacity; // the GTA 6 boot needs at most 33 / 45 / 10 / 6 singles
        };
        constexpr SharedSetClass kSharedSetClasses[] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64},       {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 64},
            {VK_DESCRIPTOR_TYPE_SAMPLER, 16},              {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16},
            {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 32}, {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 16},
        };
        // Marks shader objects made for the shared layout in the shader object key (in place of a definitions hash).
        constexpr uint64_t kSharedLayoutsKey = 0x5348415245444C59ull;

        // The shared layout's binding number for each non-array binding in `plan` (UINT32_MAX for bindless arrays),
        // or nothing when a class overflows.
        std::optional<std::vector<uint32_t>> sharedSetBindings(const shader::ResourcePlan& plan)
        {
            std::array<uint32_t, std::size(kSharedSetClasses)> used{};
            std::vector<uint32_t> out;
            out.reserve(plan.bindings.size());
            for (const auto& b : plan.bindings)
            {
                if (b.is_array)
                {
                    out.push_back(UINT32_MAX);
                    continue;
                }
                const VkDescriptorType type = vkDescriptorType(b.kind);
                uint32_t base = 0;
                size_t c = 0;
                while (c < std::size(kSharedSetClasses) && kSharedSetClasses[c].type != type)
                {
                    base += kSharedSetClasses[c].capacity;
                    ++c;
                }
                if (c == std::size(kSharedSetClasses) || used[c] == kSharedSetClasses[c].capacity)
                {
                    return std::nullopt;
                }
                out.push_back(base + used[c]++);
            }
            return out;
        }

        // Requires dev.shader_mutex.
        VkDescriptorSetLayout sharedSetLayout(Device& dev)
        {
            if (dev.shared_set_layout != VK_NULL_HANDLE)
            {
                return dev.shared_set_layout;
            }
            std::vector<VkDescriptorSetLayoutBinding> bindings;
            uint32_t binding = 0;
            for (const auto& c : kSharedSetClasses)
            {
                for (uint32_t i = 0; i < c.capacity; ++i)
                {
                    VkDescriptorSetLayoutBinding lb{};
                    lb.binding = binding++;
                    lb.descriptorType = c.type;
                    lb.descriptorCount = 1u;
                    lb.stageFlags = kAllStages;
                    bindings.push_back(lb);
                }
            }
            VkDescriptorSetLayoutCreateInfo dl{};
            dl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
            dl.bindingCount = static_cast<uint32_t>(bindings.size());
            dl.pBindings = bindings.data();
            if (vkCreateDescriptorSetLayout(dev.vk->device(), &dl, nullptr, &dev.shared_set_layout) != VK_SUCCESS)
            {
                dev.shared_set_layout = VK_NULL_HANDLE;
            }
            return dev.shared_set_layout;
        }

        // Rewrites the Binding decorations on variables belonging to `stage_set` from the plan's numbers to `to`
        // (leaving bindless heap set bindings in Sets 3/4 untouched).
        void renumberBindings(std::vector<uint32_t>& spirv, const shader::ResourcePlan& plan,
                               std::span<const uint32_t> to, uint32_t stage_set)
        {
            constexpr uint32_t kOpDecorate = 71;
            constexpr uint32_t kDecorationBinding = 33;
            constexpr uint32_t kDecorationDescriptorSet = 34;
            std::unordered_set<uint32_t> stage_vars;
            for (size_t i = 5; i < spirv.size();)
            {
                const uint32_t words = spirv[i] >> 16;
                if (words == 0)
                {
                    break;
                }
                if ((spirv[i] & 0xFFFFu) == kOpDecorate && words >= 4 && spirv[i + 2] == kDecorationDescriptorSet &&
                    spirv[i + 3] == stage_set)
                {
                    stage_vars.insert(spirv[i + 1]);
                }
                i += words;
            }
            std::unordered_map<uint32_t, uint32_t> map;
            for (size_t i = 0; i < plan.bindings.size(); ++i)
            {
                if (!plan.bindings[i].is_array && to[i] != UINT32_MAX)
                {
                    map.emplace(plan.bindings[i].binding, to[i]);
                }
            }
            for (size_t i = 5; i < spirv.size();)
            {
                const uint32_t words = spirv[i] >> 16;
                if (words == 0)
                {
                    break;
                }
                if ((spirv[i] & 0xFFFFu) == kOpDecorate && words >= 4 && spirv[i + 2] == kDecorationBinding &&
                    stage_vars.count(spirv[i + 1]) != 0)
                {
                    if (auto it = map.find(spirv[i + 3]); it != map.end())
                    {
                        spirv[i + 3] = it->second;
                    }
                }
                i += words;
            }
        }

        // The set layout for a stage's Set 0 bindings, shared by every stage with the same definitions.
        VkDescriptorSetLayout stageSetLayout(Device& dev, const shader::ResourcePlan& plan, uint64_t& key)
        {
            std::vector<VkDescriptorSetLayoutBinding> bindings;
            key = kFnv1aSeed;
            for (const auto& b : plan.bindings)
            {
                if (b.is_array)
                {
                    continue;
                }
                VkDescriptorSetLayoutBinding lb{};
                lb.binding = b.binding;
                lb.descriptorType = vkDescriptorType(b.kind);
                lb.descriptorCount = 1u;
                lb.stageFlags = kAllStages;
                bindings.push_back(lb);
                const uint32_t def[3] = {lb.binding, static_cast<uint32_t>(lb.descriptorType), lb.descriptorCount};
                key = fnv1a(def, sizeof(def), key);
            }
            std::lock_guard lock(dev.shader_mutex);
            if (auto it = dev.set_layouts.find(key); it != dev.set_layouts.end())
            {
                return it->second;
            }
            VkDescriptorSetLayoutCreateInfo dl{};
            dl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
            dl.bindingCount = static_cast<uint32_t>(bindings.size());
            dl.pBindings = bindings.data();
            VkDescriptorSetLayout layout = VK_NULL_HANDLE;
            if (vkCreateDescriptorSetLayout(dev.vk->device(), &dl, nullptr, &layout) != VK_SUCCESS)
            {
                return VK_NULL_HANDLE;
            }
            dev.set_layouts.emplace(key, layout);
            return layout;
        }

        std::shared_ptr<GraphicsShader> makeShaderObject(Device& dev, const TranslatedStage& t,
                                                            VkShaderStageFlagBits stage, VkShaderStageFlags next,
                                                            uint32_t set, std::span<const shader::LocationRemap> remap,
                                                            const PsoSetLayouts& layouts)
        {
            uint64_t key = fnv1a(t.compiled.spirv.data(), t.compiled.spirv.size() * 4);
            key = fnv1a(remap.data(), remap.size_bytes(), key);
            key = fnv1a(&set, sizeof(set), key);
            key = fnv1a(&next, sizeof(next), key);
            key = fnv1a(&layouts.key, sizeof(layouts.key), key);
            {
                std::lock_guard lock(dev.shader_mutex);
                if (auto it = dev.shader_objects.find(key); it != dev.shader_objects.end())
                {
                    return it->second;
                }
            }
            VkBackend& vk = *dev.vk;
            auto sh = std::make_shared<GraphicsShader>();
            sh->stage = stage;
            sh->set = set;
            sh->program = t.program;
            sh->plan = t.compiled.resources;
            sh->iface = t.compiled.interface;

            std::vector<uint32_t> spirv = t.compiled.spirv;
            std::string err;
            if (!remap.empty() && !shader::remapLocations(spirv, remap, &err))
            {
                AME_LOG_WARN("d3d12_xs", "graphics PSO: location relink failed: %s", err.c_str());
                return nullptr;
            }
            setDescriptorSet(spirv, set);
            const std::vector<uint32_t>& shared = layouts.bindings[set];
            if (!shared.empty())
            {
                renumberBindings(spirv, sh->plan, shared, set);
            }
            if (stage == VK_SHADER_STAGE_FRAGMENT_BIT && vk.helperInvocationWorkaround())
            {
                dropHelperInvocationReads(spirv);
            }

            sh->set_layout = layouts.sets[set];
            vk.vkGetDescriptorSetLayoutSizeEXT(vk.device(), sh->set_layout, &sh->set_layout_size);
            for (size_t i = 0; i < sh->plan.bindings.size(); ++i)
            {
                const auto& b = sh->plan.bindings[i];
                if (b.is_array)
                {
                    sh->binding_offsets.push_back(0u);
                    sh->binding_counts.push_back(0u);
                    continue;
                }
                VkDeviceSize off = 0;
                vk.vkGetDescriptorSetLayoutBindingOffsetEXT(vk.device(), sh->set_layout,
                                                            shared.empty() ? b.binding : shared[i], &off);
                sh->binding_offsets.push_back(off);
                sh->binding_counts.push_back(1u);
                sh->set_extent = std::max<VkDeviceSize>(
                    sh->set_extent, off + vk.descriptorSizes().of(vkDescriptorType(b.kind)));
            }
            if (shared.empty())
            {
                sh->set_extent = sh->set_layout_size;
            }

            const VkPushConstantRange pc{kAllStages, 0, kGraphicsPushBytes};
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{};
            sg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
            sg.requiredSubgroupSize = sh->iface.subgroup_size;
            VkShaderCreateInfoEXT si{};
            si.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
            // Translated code maps wave lane i to subgroup invocation i.
            if (vk.supportsSubgroupSize(sh->iface.subgroup_size) && (vk.subgroupSizeStages() & stage))
            {
                si.pNext = &sg;
            }
            else if (sh->iface.subgroup_size > 32u || !vk.supportsSubgroupSize(sh->iface.subgroup_size))
            {
                static std::atomic<bool> logged{false};
                logOnce(logged, "graphics PSO: wave%u subgroups cannot be pinned for this stage; cross-lane ops may "
                                 "be wrong",
                         sh->iface.subgroup_size);
            }
            else
            {
                static std::atomic<bool> logged_unpinned{false};
                if (!logged_unpinned.exchange(true))
                {
                    AME_LOG_DEBUG("d3d12_xs",
                                  "graphics PSO: stage 0x%X cannot pin subgroup size; compiled for wave%u",
                                  static_cast<uint32_t>(stage), sh->iface.subgroup_size);
                }
            }
            if (stage == VK_SHADER_STAGE_MESH_BIT_EXT)
            {
                si.flags |= VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT;
                if (sh->iface.mesh_workgroup_size % sh->iface.subgroup_size == 0)
                {
                    si.flags |= VK_SHADER_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
                }
            }
            si.stage = stage;
            si.nextStage = next;
            si.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
            si.codeSize = spirv.size() * sizeof(uint32_t);
            si.pCode = spirv.data();
            si.pName = "main";
            si.setLayoutCount = kGraphicsSets;
            si.pSetLayouts = layouts.sets.data();
            si.pushConstantRangeCount = 1;
            si.pPushConstantRanges = &pc;
            if (VkResult r = vk.createShader(si, t.compiled.dispatch_blocks, &sh->shader); r != VK_SUCCESS)
            {
                AME_LOG_WARN("d3d12_xs", "graphics PSO: vkCreateShadersEXT failed (%d) for stage 0x%X (%016llx)", r, stage,
                             static_cast<unsigned long long>(shader::programCodeHash(t.program.code)));
                shaderDumpRecord(t.program, t.bytecode, t.compiled.spirv,
                                   "vkCreateShadersEXT failed (" + std::to_string(r) + ")");
                return nullptr;
            }
            std::lock_guard lock(dev.shader_mutex);
            dev.shader_objects.emplace(key, sh);
            return sh;
        }

        // The RECTLIST geometry shader for a VS's outputs after relinking (shader::rectListGeometryShader). It has
        // no descriptors; its push constant range matches the other stages'.
        std::shared_ptr<GraphicsShader> makeRectListGs(Device& dev, const shader::GraphicsInterface& vs,
                                                           std::span<const shader::LocationRemap> remap,
                                                           const PsoSetLayouts& layouts)
        {
            std::vector<uint32_t> locations;
            for (const auto& out : vs.outputs)
            {
                uint32_t location = out.location;
                for (const auto& r : remap)
                {
                    if (r.from == out.location)
                    {
                        location = r.to;
                        break;
                    }
                }
                locations.push_back(location);
            }
            const std::vector<uint32_t> spirv =
                shader::rectListGeometryShader(locations, vs.clip_distances, vs.cull_distances);
            const uint64_t key = fnv1a(&layouts.key, sizeof(layouts.key), fnv1a(spirv.data(), spirv.size() * 4));
            {
                std::lock_guard lock(dev.shader_mutex);
                if (auto it = dev.shader_objects.find(key); it != dev.shader_objects.end())
                {
                    return it->second;
                }
            }
            auto sh = std::make_shared<GraphicsShader>();
            sh->stage = VK_SHADER_STAGE_GEOMETRY_BIT;
            sh->set = kGraphicsSetGeometry;
            const VkPushConstantRange pc{kAllStages, 0, kGraphicsPushBytes};
            VkShaderCreateInfoEXT si{};
            si.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
            si.stage = VK_SHADER_STAGE_GEOMETRY_BIT;
            si.nextStage = VK_SHADER_STAGE_FRAGMENT_BIT;
            si.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
            si.codeSize = spirv.size() * sizeof(uint32_t);
            si.pCode = spirv.data();
            si.pName = "main";
            si.setLayoutCount = kGraphicsSets;
            si.pSetLayouts = layouts.sets.data();
            si.pushConstantRangeCount = 1;
            si.pPushConstantRanges = &pc;
            if (VkResult r = dev.vk->createShader(si, 0, &sh->shader); r != VK_SUCCESS)
            {
                AME_LOG_WARN("d3d12_xs", "graphics PSO: vkCreateShadersEXT failed (%d) for the RECTLIST geometry shader",
                             r);
                return nullptr;
            }
            std::lock_guard lock(dev.shader_mutex);
            return dev.shader_objects.emplace(key, sh).first->second;
        }

        FormatClass rtClass(uint32_t dxgi) noexcept
        {
            return dxgiFormat(dxgi).cls;
        }

        // Builds the PSO; the PSO object exists even when translation fails, so draws using it are skipped (logged).
        void buildGraphics(Device& dev, PipelineStateObj& pso, const PsoDescription& d)
        {
            auto gp = std::make_unique<GraphicsPipeline>();
            gp->blend = d.blend;
            if (!d.blend.independent_blend_enable)
            {
                std::fill(std::begin(gp->blend.render_target) + 1, std::end(gp->blend.render_target),
                          d.blend.render_target[0]);
            }
            gp->sample_mask = d.sample_mask;
            gp->rasterizer = d.rasterizer;
            gp->depth_stencil = d.depth_stencil;
            gp->ib_strip_cut = d.ib_strip_cut;
            gp->topology_type = d.topology_type;
            gp->rt_formats = d.rt_formats;
            gp->dsv_format = d.dsv_format;
            gp->sample = d.sample;
            gp->mesh = present(d.ms);
            pso.graphics = std::move(gp);
            GraphicsPipeline& g = *pso.graphics;

            if (present(d.hs) || present(d.ds) || present(d.as))
            {
                static std::atomic<bool> logged{false};
                logOnce(logged, "graphics PSO: %s stages are not supported; the PSO draws nothing",
                         present(d.as) ? "amplification" : "tessellation");
                return;
            }
            if (g.mesh && !dev.vk->meshShaders())
            {
                static std::atomic<bool> logged{false};
                logOnce(logged, "graphics PSO: %s has no VK_EXT_mesh_shader; mesh PSOs draw nothing",
                         dev.vk->deviceName().c_str());
                return;
            }
            {
                std::lock_guard lock(dev.shader_mutex);
                if (dev.empty_set_layout == VK_NULL_HANDLE)
                {
                    VkDescriptorSetLayoutCreateInfo dl{};
                    dl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
                    dl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
                    vkCreateDescriptorSetLayout(dev.vk->device(), &dl, nullptr, &dev.empty_set_layout);
                }
            }

            shader::GraphicsCompileOptions ps_options{};
            for (uint32_t i = 0; i < kMaxRenderTargets; ++i)
            {
                const FormatClass c = rtClass(d.rt_formats.formats[i]);
                ps_options.render_target_types[i] = c == FormatClass::uint   ? shader::IoType::u32
                                                     : c == FormatClass::sint ? shader::IoType::i32
                                                                               : shader::IoType::f32;
                if (d.rt_formats.formats[i] == kDxgiFormatA8Unorm)
                {
                    ps_options.render_target_alpha_only |= uint8_t(1u << i);
                }
            }
            // Vulkan's VertexIndex/InstanceIndex include the draw's bases; D3D's SV_VertexID/InstanceID do not.
            const shader::GraphicsCompileOptions geo_options{};

            std::shared_ptr<const TranslatedStage> ps;
            if (present(d.ps))
            {
                ps = translate(dev, d.ps, {shader::HwStage::ps}, ps_options);
                if (!ps)
                {
                    return;
                }
            }
            if (present(d.gs))
            {
                // Legacy ES+GS pairs: not lowered by ame_shader yet (the GS stage slot is reserved for it).
                static std::atomic<bool> logged{false};
                logOnce(logged, "graphics PSO: geometry shaders are not supported yet (%s)", "ES+GS lowering");
                return;
            }
            const ShaderBytecode& geo_code = g.mesh ? d.ms : d.vs;
            if (!present(geo_code))
            {
                return;
            }
            auto geo = translate(dev, geo_code, {g.mesh ? shader::HwStage::ms : shader::HwStage::vs, shader::HwStage::ms},
                                 geo_options);
            if (!geo)
            {
                return;
            }
            const bool geo_is_mesh = geo->compiled.interface.stage == shader::ShaderStage::mesh;
            g.mesh = geo_is_mesh;
            if (g.mesh && !dev.vk->meshShaders())
            {
                return;
            }
            const auto remap = linkLocations(geo->compiled.interface, ps ? &ps->compiled.interface : nullptr);
            auto stage_has_storage_images = [](const shader::ResourcePlan& pl) {
                return std::any_of(pl.bindings.begin(), pl.bindings.end(), [](const auto& b) {
                    return b.is_array && b.kind == shader::ResourceKind::storage_image;
                });
            };
            g.has_bindless_resources =
                geo->compiled.resources.hasBindlessResources() || (ps && ps->compiled.resources.hasBindlessResources());
            g.has_bindless_samplers =
                geo->compiled.resources.hasBindlessSamplers() || (ps && ps->compiled.resources.hasBindlessSamplers());
            g.has_bindless_storage_images = stage_has_storage_images(geo->compiled.resources) ||
                                            (ps && stage_has_storage_images(ps->compiled.resources));

            PsoSetLayouts layouts{};
            layouts.sets.fill(dev.empty_set_layout);
            auto geo_shared = sharedSetBindings(geo->compiled.resources);
            auto ps_shared = ps ? sharedSetBindings(ps->compiled.resources) : std::vector<uint32_t>{};
            if (geo_shared && ps_shared)
            {
                {
                    std::lock_guard lock(dev.shader_mutex);
                    layouts.sets[kGraphicsSetVertex] = sharedSetLayout(dev);
                }
                layouts.sets[kGraphicsSetFragment] = layouts.sets[kGraphicsSetVertex];
                layouts.key = kSharedLayoutsKey;
                layouts.bindings[kGraphicsSetVertex] = std::move(*geo_shared);
                layouts.bindings[kGraphicsSetFragment] = std::move(*ps_shared);
            }
            else
            {
                uint64_t geo_key = 0;
                uint64_t ps_key = 0;
                layouts.sets[kGraphicsSetVertex] = stageSetLayout(dev, geo->compiled.resources, geo_key);
                if (ps)
                {
                    layouts.sets[kGraphicsSetFragment] = stageSetLayout(dev, ps->compiled.resources, ps_key);
                }
                layouts.key = fnv1a(&ps_key, sizeof(ps_key), fnv1a(&geo_key, sizeof(geo_key)));
            }
            if (g.has_bindless_resources)
            {
                layouts.sets[kGraphicsSetResourceHeap] = dev.bindless->resourceSetLayout();
            }
            if (g.has_bindless_samplers)
            {
                layouts.sets[kGraphicsSetSamplerHeap] = dev.bindless->samplerSetLayout();
            }
            const uint8_t bl_flags = (g.has_bindless_resources ? 1u : 0u) | (g.has_bindless_samplers ? 2u : 0u);
            if (bl_flags != 0u)
            {
                layouts.key = fnv1a(&bl_flags, sizeof(bl_flags), layouts.key);
            }
            if (layouts.sets[kGraphicsSetVertex] == VK_NULL_HANDLE ||
                layouts.sets[kGraphicsSetFragment] == VK_NULL_HANDLE ||
                layouts.sets[kGraphicsSetResourceHeap] == VK_NULL_HANDLE ||
                layouts.sets[kGraphicsSetSamplerHeap] == VK_NULL_HANDLE)
            {
                return;
            }
            const VkShaderStageFlagBits geo_stage = g.mesh ? VK_SHADER_STAGE_MESH_BIT_EXT : VK_SHADER_STAGE_VERTEX_BIT;
            auto geo_obj = makeShaderObject(dev, *geo, geo_stage, ps ? VK_SHADER_STAGE_FRAGMENT_BIT : 0,
                                              kGraphicsSetVertex, remap, layouts);
            if (!geo_obj)
            {
                return;
            }
            std::shared_ptr<GraphicsShader> ps_obj;
            if (ps)
            {
                ps_obj = makeShaderObject(dev, *ps, VK_SHADER_STAGE_FRAGMENT_BIT, 0, kGraphicsSetFragment, {}, layouts);
                if (!ps_obj)
                {
                    return;
                }
            }
            if (d.topology_type == kTopologyTypeRect && !g.mesh)
            {
                if (dev.vk->geometryShaders())
                {
                    g.rect_vs = makeShaderObject(dev, *geo, VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_GEOMETRY_BIT,
                                                   kGraphicsSetVertex, remap, layouts);
                    g.rect_gs = g.rect_vs ? makeRectListGs(dev, geo->compiled.interface, remap, layouts) : nullptr;
                }
                if (!g.rect_gs)
                {
                    static std::atomic<bool> logged{false};
                    logOnce(logged, "graphics PSO: RECTLIST needs geometry shaders on %s; rectangles draw as "
                                     "triangles",
                             dev.vk->deviceName().c_str());
                }
            }

            // Input layout: each VS input location gets the element with its semantic.
            if (!g.mesh)
            {
                std::array<uint32_t, 32> next_offset{};
                std::vector<std::pair<InputElementDesc, uint32_t>> elements; // element + resolved offset
                for (uint32_t i = 0; i < d.input_layout.num_elements && d.input_layout.elements; ++i)
                {
                    const InputElementDesc& e = d.input_layout.elements[i];
                    const uint32_t slot = e.input_slot & 31u;
                    const uint32_t offset = e.aligned_byte_offset == kAppendAlignedElement ? next_offset[slot]
                                                                                           : e.aligned_byte_offset;
                    next_offset[slot] = offset + dxgiFormat(e.format).bytes;
                    elements.emplace_back(e, offset);
                    g.slot_divisor[slot] = e.input_slot_class == 1 ? std::max(1u, e.instance_data_step_rate) : 0u;
                    if (e.input_slot_class == 1 && e.instance_data_step_rate == 0)
                    {
                        g.slot_divisor[slot] = 0xFFFFFFFFu; // step rate 0: every instance reads element 0
                    }
                }
                for (const auto& in : geo_obj->iface.inputs)
                {
                    for (const auto& sem : in.semantics)
                    {
                        if (sem.system_value != 0)
                        {
                            continue;
                        }
                        for (const auto& [e, offset] : elements)
                        {
                            if (!e.semantic_name || !sameSemantic(sem, {e.semantic_name, e.semantic_index, 0, 0}))
                            {
                                continue;
                            }
                            VkVertexInputAttributeDescription2EXT a{};
                            a.sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
                            a.location = in.location;
                            a.binding = e.input_slot & 31u;
                            a.format = dxgiFormat(e.format).vk;
                            if (in.type != shader::IoType::f32)
                            {
                                a.format = numericViewFormat(a.format, in.type == shader::IoType::u32
                                                                             ? FormatClass::uint
                                                                             : FormatClass::sint);
                            }
                            a.offset = offset;
                            if (a.format != VK_FORMAT_UNDEFINED &&
                                std::none_of(g.attributes.begin(), g.attributes.end(),
                                             [&](const auto& x) { return x.location == a.location; }))
                            {
                                g.attributes.push_back(a);
                                g.slots_used |= 1u << a.binding;
                            }
                        }
                    }
                }
            }

            if (ps_obj)
            {
                g.geo_table_remap = tableRemapFor(geo_obj->program, ps_obj->program);
            }
            g.shaders.push_back(geo_obj);
            if (ps_obj)
            {
                g.shaders.push_back(ps_obj);
            }
            std::lock_guard lock(dev.shader_mutex);
            if (auto it = dev.pipeline_layouts.find(layouts.key); it != dev.pipeline_layouts.end())
            {
                g.layout = it->second;
                return;
            }
            const VkPushConstantRange pc{VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_MESH_BIT_EXT, 0, kGraphicsPushBytes};
            VkPipelineLayoutCreateInfo pl{};
            pl.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pl.setLayoutCount = kGraphicsSets;
            pl.pSetLayouts = layouts.sets.data();
            pl.pushConstantRangeCount = 1;
            pl.pPushConstantRanges = &pc;
            if (vkCreatePipelineLayout(dev.vk->device(), &pl, nullptr, &g.layout) != VK_SUCCESS)
            {
                g.layout = VK_NULL_HANDLE;
                g.shaders.clear();
                return;
            }
            dev.pipeline_layouts.emplace(layouts.key, g.layout);
        }

        Hresult createFromDescription(Device* self, const PsoDescription& d, const Guid* riid, void** out)
        {
            if (present(d.cs))
            {
                ComputePipelineStateDesc c{};
                c.root_signature = d.root_signature;
                c.cs = d.cs;
                return createComputePso(self, c, riid, out);
            }
            auto* pso = new PipelineStateObj();
            initObject(*pso, self, reinterpret_cast<uint64_t>(pipelineStateTable()));
            if (d.root_signature)
            {
                pso->root_signature = guestCast<RootSignatureObj>(reinterpret_cast<void*>(d.root_signature));
                objectAddRef(pso->root_signature->refCount());
            }
            psoCompileBegin();
            buildGraphics(*self, *pso, d);
            psoCompileEnd(pso->graphics->shaders.empty());
            ++self->graphics_psos;
            if (pso->graphics->shaders.empty())
            {
                ++self->graphics_psos_untranslated;
            }
            return returnObject(pso, riid, out);
        }
    } // namespace

    Hresult AME_WINABI devCreatePipelineState(Device* self, const PipelineStateStreamDesc* desc, const Guid* riid,
                                                 void** out)
    {
        if (!desc)
        {
            return kHrInvalidArg;
        }
        PsoDescription d{};
        std::string err;
        if (!parseStream(*desc, d, err))
        {
            AME_LOG_WARN("d3d12_xs", "CreatePipelineState: %s", err.c_str());
            return kHrInvalidArg;
        }
        return createFromDescription(self, d, riid, out);
    }

    Hresult AME_WINABI devCreateGraphicsPipelineState(Device* self, const GraphicsPipelineStateDesc* desc,
                                                          const Guid* riid, void** out)
    {
        if (!desc)
        {
            return kHrInvalidArg;
        }
        PsoDescription d{};
        defaultState(d);
        fromGraphicsDesc(*desc, d);
        return createFromDescription(self, d, riid, out);
    }

    Hresult AME_WINABI devCreateGraphicsPipelineStateX(Device* self, const GraphicsPipelineStateDesc* desc,
                                                            uint32_t /*num_ext*/, const void* /*ext*/, const Guid* riid,
                                                            void** out)
    {
        // The extended descs are Xbox tuning (shader limits, PS options) without a Vulkan equivalent.
        return devCreateGraphicsPipelineState(self, desc, riid, out);
    }
} // namespace ame::xbox::d3d12
