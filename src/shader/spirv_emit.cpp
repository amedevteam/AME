#include "shader/spirv_emit.hpp"

#include "shader/spirv_ssa.hpp"
#include "shader/structurize.hpp"

#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ame::shader
{
    namespace
    {
        // SPIR-V 1.5 binary constants (Khronos SPIR-V specification)
        constexpr uint32_t kSpvMagic = 0x07230203u;
        constexpr uint32_t kSpvVersion15 = 0x00010500u;

        constexpr uint32_t kMemSemAcquireReleaseWorkgroup =
            static_cast<uint32_t>(spv::MemorySemanticsAcquireReleaseMask) |
            static_cast<uint32_t>(spv::MemorySemanticsWorkgroupMemoryMask);
        constexpr uint32_t kMemSemAcquireDevice =
            static_cast<uint32_t>(spv::MemorySemanticsAcquireMask) |
            static_cast<uint32_t>(spv::MemorySemanticsUniformMemoryMask);
        constexpr uint32_t kMemSemReleaseDevice =
            static_cast<uint32_t>(spv::MemorySemanticsReleaseMask) |
            static_cast<uint32_t>(spv::MemorySemanticsUniformMemoryMask);
        constexpr uint32_t kMemSemAcquireReleaseDevice =
            static_cast<uint32_t>(spv::MemorySemanticsAcquireReleaseMask) |
            static_cast<uint32_t>(spv::MemorySemanticsUniformMemoryMask);

        void pushString(std::vector<uint32_t>& out, std::string_view s)
        {
            const size_t n = s.size();
            const size_t wc = (n / 4) + 1;
            for (size_t w = 0; w < wc; ++w)
            {
                uint32_t word = 0;
                for (size_t b = 0; b < 4; ++b)
                {
                    const size_t idx = w * 4 + b;
                    if (idx < n)
                    {
                        word |= static_cast<uint32_t>(static_cast<uint8_t>(s[idx])) << (b * 8);
                    }
                }
                out.push_back(word);
            }
        }

        void pushInst(std::vector<uint32_t>& out, uint16_t opcode, std::initializer_list<uint32_t> operands)
        {
            const uint32_t wc = static_cast<uint32_t>(1 + operands.size());
            out.push_back((wc << 16) | opcode);
            for (uint32_t op : operands)
            {
                out.push_back(op);
            }
        }

        class SpirvEmitter
        {
        public:
            SpirvEmitter(const ir::Program& prog, const CompileOptions& opts, const ResourcePlan* resources)
                : prog_(prog), opts_(opts)
            {
                dual_ = !opts.wave32 && !opts.features.subgroup64 &&
                        (opts.stage == ShaderStage::compute || opts.stage == ShaderStage::mesh);
                if (resources != nullptr)
                {
                    plan_ = *resources;
                    if (!opts.features.texel_buffers)
                    {
                        lowerTypedBuffersToStorage(plan_);
                    }
                }
                else
                {
                    plan_.oracle_abi = true;
                    ResourceBinding in_b{};
                    in_b.binding = 0u;
                    in_b.kind = ResourceKind::ssbo_ro;
                    in_b.is_oracle_builtin = true;
                    in_b.debug_name = "in_buf";
                    plan_.bindings.push_back(std::move(in_b));

                    ResourceBinding out_b{};
                    out_b.binding = 1u;
                    out_b.kind = ResourceKind::ssbo_rw;
                    out_b.is_oracle_builtin = true;
                    out_b.debug_name = "out_buf";
                    plan_.bindings.push_back(std::move(out_b));
                }
            }

            bool build(std::vector<uint32_t>& out_words, std::string* error)
            {
                if (isGraphics() && opts_.graphics == nullptr)
                {
                    return failMsg(error, "graphics stage compiled without graphics_emit_config");
                }
                if (isGraphics() && opts_.stage != ShaderStage::mesh && !legacyRingStage() &&
                    ((opts_.lds_bytes > 0u) || prog_.uses_lds))
                {
                    return failMsg(error, "LDS access in a vertex/pixel shader has no Vulkan equivalent");
                }
                findWaveReductions();
                thread_blockers_ = laneBlockers(true);
                // What a lane alone in its wave cannot reproduce; the rest of the blockers are wave operations that
                // have a value for such a lane (per_thread_wave_ops).
                constexpr uint32_t kShuffles = lane_blocker::dpp | lane_blocker::lane_shuffle | lane_blocker::late_wqm;
                const uint32_t blocking = opts_.features.per_thread_wave_ops ? (thread_blockers_ & kShuffles)
                                                                             : thread_blockers_;
                if (opts_.stage == ShaderStage::compute && opts_.features.per_thread && blocking == 0u &&
                    !perThreadDisabled())
                {
                    thread_ = true;
                    dual_ = false;
                    findExecTrue();
                }
                if (dual_ && opts_.stage == ShaderStage::compute && opts_.features.half_waves && wave64LaneLocal())
                {
                    dual_ = false;
                    half_wave_ = true;
                }
                findMaskReadSgprs();
                if (dual_)
                {
                    findLaneVaryingSgprs();
                }
                if (prog_.has_branches && opts_.structured_cfg && !cfg::dispatchLoopForced())
                {
                    structured_ = cfg::structurize(prog_, &cfg_fallback_);
                }
                findCoherentBindings();
                initModule();
                if (!emitBody(error))
                {
                    return false;
                }
                if (thread_)
                {
                    foldTrueSelections();
                }
                if (uses_bda_)
                {
                    header_sec_[addressing_model_word_] = spv::AddressingModelPhysicalStorageBuffer64;
                }
                // NVIDIA inlines every call unless told not to. Each typed access calls a format switch, and inlined
                // they made up most of what its compiler processed in large modules (6.5K calls in one ScreenProbes
                // kernel; 44 calls cost a RaytracingResolve kernel 6 of its 23 s). A few calls are cheaper inlined
                // (10 calls: 3.0 s inlined, 4.7 s as calls). RADV inlines regardless.
                if (helper_calls_ >= kHelperCallsNotInlined)
                {
                    for (const size_t w : helper_control_words_) extra_functions_[w] = spv::FunctionControlDontInlineMask;
                }
                // Each inlined address lookup is a loop. With over a thousand of them (the BVH kernels) a call is
                // much cheaper for NVIDIA (one kernel 206 to 120 Ginst, half the memory); with 16 (a foliage mesh
                // shader) the call made its compile 2.5x slower than inlining.
                if (translate_calls_ >= kTranslateCallsNotInlined)
                {
                    extra_functions_[translate_control_word_] = spv::FunctionControlDontInlineMask;
                }
                if (bvh_calls_ >= kBvhCallsNotInlined)
                {
                    extra_functions_[bvh_control_word_] = spv::FunctionControlDontInlineMask;
                }
                assemble(out_words);
                return true;
            }

            bool structured() const noexcept { return structured_.has_value(); }
            bool dualBank() const noexcept { return dual_; }
            bool halfWave() const noexcept { return half_wave_; }
            bool perThread() const noexcept { return thread_; }
            uint32_t threadBlockers() const noexcept { return thread_blockers_; }
            uint32_t subgroupSize() const noexcept { return (opts_.wave32 || !opts_.features.subgroup64) ? 32u : 64u; }
            std::array<uint32_t, 3> localSize() const noexcept
            {
                if (dual_)
                {
                    return {dualHostInvocations(), 1u, 1u};
                }
                return {std::max<uint32_t>(1u, opts_.workgroup_size[0]), std::max<uint32_t>(1u, opts_.workgroup_size[1]),
                        std::max<uint32_t>(1u, opts_.workgroup_size[2])};
            }
            const std::string& cfgFallbackReason() const noexcept { return cfg_fallback_; }
            uint32_t dispatchBlocks() const noexcept
            {
                return (prog_.has_branches && !structured_) ? static_cast<uint32_t>(prog_.blocks.size()) : 0u;
            }

        private:
            uint32_t allocId() noexcept { return next_id_++; }

            void requireCap(uint32_t cap) { caps_.insert(cap); }

            uint32_t constU32(uint32_t v)
            {
                if (const auto it = u32_consts_.find(v); it != u32_consts_.end())
                {
                    return it->second;
                }
                const uint32_t id = allocId();
                pushInst(types_consts_, spv::OpConstant, {ty_u32_, id, v});
                u32_consts_.emplace(v, id);
                return id;
            }

            uint32_t constF32(float f)
            {
                const uint32_t bits = std::bit_cast<uint32_t>(f);
                if (const auto it = f32_consts_.find(bits); it != f32_consts_.end())
                {
                    return it->second;
                }
                const uint32_t id = allocId();
                pushInst(types_consts_, spv::OpConstant, {ty_f32_, id, bits});
                f32_consts_.emplace(bits, id);
                return id;
            }

            void emitName(uint32_t id, std::string_view name)
            {
                std::vector<uint32_t> tmp;
                tmp.push_back(id);
                pushString(tmp, name);
                const uint32_t wc = static_cast<uint32_t>(1 + tmp.size());
                debug_names_.push_back((wc << 16) | spv::OpName);
                debug_names_.insert(debug_names_.end(), tmp.begin(), tmp.end());
            }

            void emitMemberName(uint32_t struct_id, uint32_t member, std::string_view name)
            {
                std::vector<uint32_t> tmp;
                tmp.push_back(struct_id);
                tmp.push_back(member);
                pushString(tmp, name);
                const uint32_t wc = static_cast<uint32_t>(1 + tmp.size());
                debug_names_.push_back((wc << 16) | spv::OpMemberName);
                debug_names_.insert(debug_names_.end(), tmp.begin(), tmp.end());
            }

            uint32_t typeImage(uint32_t sampled_ty, uint32_t dim, bool arrayed, bool ms, uint32_t sampled, uint32_t fmt)
            {
                const std::array<uint32_t, 6> key{sampled_ty, dim, arrayed ? 1u : 0u, ms ? 1u : 0u, sampled, fmt};
                if (const auto it = image_types_.find(key); it != image_types_.end())
                {
                    return it->second;
                }
                const uint32_t id = allocId();
                pushInst(types_consts_, spv::OpTypeImage, {id, sampled_ty, dim, 0u, key[2], key[3], sampled, fmt});
                image_types_.emplace(key, id);
                return id;
            }

            uint32_t typeSampledImage(uint32_t image_ty)
            {
                if (const auto it = sampled_image_types_.find(image_ty); it != sampled_image_types_.end())
                {
                    return it->second;
                }
                const uint32_t id = allocId();
                pushInst(types_consts_, spv::OpTypeSampledImage, {id, image_ty});
                sampled_image_types_.emplace(image_ty, id);
                return id;
            }

            // Pointer types must be unique; the built-in SSBO/push/input/function pointers are pre-registered.
            uint32_t typePtr(uint32_t storage, uint32_t pointee)
            {
                const uint64_t key = (static_cast<uint64_t>(storage) << 32) | pointee;
                if (const auto it = ptr_types_.find(key); it != ptr_types_.end())
                {
                    return it->second;
                }
                const uint32_t id = allocId();
                pushInst(types_consts_, spv::OpTypePointer, {id, storage, pointee});
                ptr_types_.emplace(key, id);
                return id;
            }

            void emitCommonVectorTypes()
            {
                ty_uvec2_ = allocId();
                ty_ivec2_ = allocId();
                ty_ivec3_ = allocId();
                ty_ivec4_ = allocId();
                ty_vec3_f32_ = allocId();
                ty_vec4_f32_ = allocId();
                pushInst(types_consts_, spv::OpTypeVector, {ty_uvec2_, ty_u32_, 2u});
                pushInst(types_consts_, spv::OpTypeVector, {ty_ivec2_, ty_i32_, 2u});
                pushInst(types_consts_, spv::OpTypeVector, {ty_ivec3_, ty_i32_, 3u});
                pushInst(types_consts_, spv::OpTypeVector, {ty_ivec4_, ty_i32_, 4u});
                pushInst(types_consts_, spv::OpTypeVector, {ty_vec3_f32_, ty_f32_, 3u});
                pushInst(types_consts_, spv::OpTypeVector, {ty_vec4_f32_, ty_f32_, 4u});
            }

            struct ImageShape
            {
                uint32_t spv_dim{spv::Dim2D};
                uint32_t coords{2};   // Integer/float coordinate components (incl. array layer)
                bool arrayed{false};
                bool ms{false};
            };

            static ImageShape shapeOf(ImageDim d) noexcept
            {
                switch (d)
                {
                case ImageDim::d1: return {spv::Dim1D, 1u, false, false};
                case ImageDim::d2: return {spv::Dim2D, 2u, false, false};
                case ImageDim::d3: return {spv::Dim3D, 3u, false, false};
                case ImageDim::cube: return {spv::DimCube, 3u, false, false};
                case ImageDim::d1_array: return {spv::Dim1D, 2u, true, false};
                case ImageDim::d2_array: return {spv::Dim2D, 3u, true, false};
                case ImageDim::d2_msaa: return {spv::Dim2D, 2u, false, true};
                case ImageDim::d2_msaa_array: return {spv::Dim2D, 3u, true, true};
                }
                return {};
            }

            uint32_t scalarTypeOf(SampledType t) const noexcept
            {
                return (t == SampledType::u32) ? ty_u32_ : ((t == SampledType::i32) ? ty_i32_ : ty_f32_);
            }

            uint32_t vec4TypeOf(SampledType t) const noexcept
            {
                return (t == SampledType::u32) ? ty_uvec4_ : ((t == SampledType::i32) ? ty_ivec4_ : ty_vec4_f32_);
            }

            bool hasComputeDispatchLimits() const noexcept
            {
                return !isGraphics() && !plan_.oracle_abi && opts_.compute_dispatch_thread_limits;
            }

            void findCoherentBindings()
            {
                using Op = ir::OpKind;
                for (const auto& bb : prog_.blocks)
                {
                    for (const auto& ins : bb.insts)
                    {
                        const bool is_device_atomic =
                            ins.op == Op::buffer_atomic || ins.op == Op::global_atomic ||
                            (ins.op >= Op::buffer_atomic_add && ins.op <= Op::buffer_atomic_dec);
                        const bool is_glc_mem =
                            ins.glc &&
                            (ins.op == Op::buffer_load || ins.op == Op::buffer_store ||
                             ins.op == Op::buffer_load_sub || ins.op == Op::buffer_store_sub ||
                             ins.op == Op::buffer_load_format || ins.op == Op::buffer_store_format ||
                             ins.op == Op::global_load || ins.op == Op::global_store ||
                             ins.op == Op::global_load_sub || ins.op == Op::global_store_sub ||
                             ins.op == Op::s_load || ins.op == Op::s_buffer_load);
                        if (!is_device_atomic && !is_glc_mem)
                        {
                            continue;
                        }
                        has_device_coherence_ = true;
                        const auto* info = plan_.findInst(ins.source_offset);
                        if (info != nullptr)
                        {
                            if (info->resolved)
                            {
                                coherent_bindings_.insert(info->binding);
                            }
                        }
                        else if (plan_.oracle_abi)
                        {
                            const bool is_load =
                                ins.op == Op::buffer_load || ins.op == Op::buffer_load_sub ||
                                ins.op == Op::buffer_load_format || ins.op == Op::s_load ||
                                ins.op == Op::s_buffer_load ||
                                ((ins.op == Op::global_load || ins.op == Op::global_load_sub) && ins.saddr != 2u);
                            coherent_bindings_.insert(is_load ? 0u : 1u);
                        }
                    }
                }
            }

            uint32_t coherentSsboStruct(bool read_only)
            {
                uint32_t& ty = read_only ? ty_coherent_in_struct_ : ty_coherent_out_struct_;
                if (ty == 0u)
                {
                    ty = allocId();
                    pushInst(types_consts_, spv::OpTypeStruct, {ty, ty_rt_arr_u32_});
                    pushInst(annotations_, spv::OpMemberDecorate, {ty, 0u, spv::DecorationOffset, 0u});
                    if (read_only)
                    {
                        pushInst(annotations_, spv::OpMemberDecorate, {ty, 0u, spv::DecorationNonWritable});
                    }
                    pushInst(annotations_, spv::OpMemberDecorate, {ty, 0u, spv::DecorationCoherent});
                    pushInst(annotations_, spv::OpDecorate, {ty, spv::DecorationBlock});
                    emitName(ty, read_only ? "CoherentInBuffer" : "CoherentOutBuffer");
                    emitMemberName(ty, 0u, "data");
                }
                return ty;
            }

            // Declares the per-binding descriptor type (OpTypeImage / OpTypeSampler / SSBO block, optionally as a
            // bindless runtime array) and its module-scope variable.
            void emitDescriptorVariables()
            {
                for (const auto& b : plan_.bindings)
                {
                    const uint32_t var_id = binding_vars_[b.binding];
                    DescriptorInfo di{};
                    di.kind = b.kind;
                    di.is_array = b.is_array;
                    di.stype = b.stype;
                    di.shape = shapeOf(b.dim);
                    uint32_t storage = spv::StorageClassUniformConstant;
                    const bool coherent = coherent_bindings_.contains(b.binding);

                    switch (b.kind)
                    {
                    case ResourceKind::ssbo_ro:
                        di.elem_type = coherent ? coherentSsboStruct(true) : ty_in_struct_;
                        storage = spv::StorageClassStorageBuffer;
                        break;
                    case ResourceKind::ssbo_rw:
                    case ResourceKind::unknown:
                        di.elem_type = coherent ? coherentSsboStruct(false) : ty_out_struct_;
                        storage = spv::StorageClassStorageBuffer;
                        break;
                    case ResourceKind::sampler:
                        if (ty_sampler_ == 0u)
                        {
                            ty_sampler_ = allocId();
                            pushInst(types_consts_, spv::OpTypeSampler, {ty_sampler_});
                        }
                        di.elem_type = ty_sampler_;
                        break;
                    case ResourceKind::uniform_texel_buffer:
                    case ResourceKind::storage_texel_buffer:
                    {
                        const bool storage_tb = (b.kind == ResourceKind::storage_texel_buffer);
                        requireCap(storage_tb ? spv::CapabilityImageBuffer : spv::CapabilitySampledBuffer);
                        if (storage_tb)
                        {
                            requireCap(spv::CapabilityStorageImageReadWithoutFormat);
                            requireCap(spv::CapabilityStorageImageWriteWithoutFormat);
                        }
                        di.elem_type = typeImage(scalarTypeOf(b.stype), spv::DimBuffer, false, false,
                                                  storage_tb ? 2u : 1u, spv::ImageFormatUnknown);
                        break;
                    }
                    case ResourceKind::storage_image:
                    case ResourceKind::sampled_image:
                    {
                        const bool storage_img = (b.kind == ResourceKind::storage_image);
                        uint32_t fmt = spv::ImageFormatUnknown;
                        if (storage_img && b.atomic_image)
                        {
                            fmt = (b.stype == SampledType::i32) ? spv::ImageFormatR32i : spv::ImageFormatR32ui;
                        }
                        else if (storage_img)
                        {
                            requireCap(spv::CapabilityStorageImageReadWithoutFormat);
                            requireCap(spv::CapabilityStorageImageWriteWithoutFormat);
                        }
                        if (di.shape.spv_dim == spv::Dim1D)
                        {
                            requireCap(storage_img ? spv::CapabilityImage1D : spv::CapabilitySampled1D);
                        }
                        if (storage_img && di.shape.ms)
                        {
                            requireCap(spv::CapabilityStorageImageMultisample);
                            if (di.shape.arrayed)
                            {
                                requireCap(spv::CapabilityImageMSArray);
                            }
                        }
                        di.elem_type = typeImage(scalarTypeOf(b.stype), di.shape.spv_dim, di.shape.arrayed,
                                                  di.shape.ms, storage_img ? 2u : 1u, fmt);
                        break;
                    }
                    }

                    di.storage = storage;
                    uint32_t var_type = di.elem_type;
                    if (b.is_array)
                    {
                        requireCap(spv::CapabilityRuntimeDescriptorArray);
                        var_type = allocId();
                        pushInst(types_consts_, spv::OpTypeRuntimeArray, {var_type, di.elem_type});
                    }
                    di.elem_ptr_type = typePtr(storage, di.elem_type);
                    const uint32_t var_ptr_type = b.is_array ? typePtr(storage, var_type) : di.elem_ptr_type;
                    pushInst(types_consts_, spv::OpVariable, {var_ptr_type, var_id, storage});
                    const uint32_t desc_set =
                        b.is_array ? (b.kind == ResourceKind::sampler ? bindless_layout::kSamplerSet
                                                                      : bindless_layout::kResourceSet)
                                   : 0u;
                    const uint32_t desc_binding = b.is_array ? bindless_layout::bindingForKind(b.kind) : b.binding;
                    pushInst(annotations_, spv::OpDecorate, {var_id, spv::DecorationDescriptorSet, desc_set});
                    pushInst(annotations_, spv::OpDecorate, {var_id, spv::DecorationBinding, desc_binding});
                    emitName(var_id, b.debug_name.empty() ? ("res_b" + std::to_string(b.binding)) : b.debug_name);
                    di.var = var_id;
                    descriptors_.emplace(b.binding, di);
                }
                if (heap_typed_table_var_ != 0u)
                {
                    pushInst(types_consts_, spv::OpVariable,
                             {ty_ptr_sb_in_, heap_typed_table_var_, spv::StorageClassStorageBuffer});
                    pushInst(annotations_, spv::OpDecorate,
                             {heap_typed_table_var_, spv::DecorationDescriptorSet, bindless_layout::kResourceSet});
                    pushInst(annotations_, spv::OpDecorate,
                             {heap_typed_table_var_, spv::DecorationBinding, bindless_layout::kBindingTypedTable});
                    emitName(heap_typed_table_var_, "heap_typed_table");
                }
            }

            void initModule()
            {

                // Capabilities are collected while emitting and prepended in assemble().
                requireCap(spv::CapabilityShader);

                glsl_ext_ = allocId();
                {
                    std::vector<uint32_t> tmp;
                    tmp.push_back(glsl_ext_);
                    pushString(tmp, "GLSL.std.450");
                    const uint32_t wc = static_cast<uint32_t>(1 + tmp.size());
                    header_sec_.push_back((wc << 16) | spv::OpExtInstImport);
                    header_sec_.insert(header_sec_.end(), tmp.begin(), tmp.end());
                }

                addressing_model_word_ = header_sec_.size() + 1u;
                pushInst(header_sec_, spv::OpMemoryModel, {spv::AddressingModelLogical, spv::MemoryModelGLSL450});

                // Core IDs
                main_fn_ = allocId();
                for (const auto& b : plan_.bindings)
                {
                    const uint32_t var_id = allocId();
                    binding_vars_.emplace(b.binding, var_id);
                }
                if (plan_.oracle_abi)
                {
                    in_buf_var_ = binding_vars_.count(0u) ? binding_vars_[0u] : allocId();
                    out_buf_var_ = binding_vars_.count(1u) ? binding_vars_[1u] : allocId();
                    push_const_var_ = allocId();
                }
                else if (!plan_.user_data.empty() || plan_.hasBindlessResources() || plan_.hasBindlessSamplers() ||
                         hasComputeDispatchLimits())
                {
                    user_data_var_ = allocId();
                }
                if (plan_.usesHeapTypedTable())
                {
                    heap_typed_table_var_ = allocId();
                }
                local_id_var_ = allocId();
                workgroup_id_var_ = allocId();
                if (dual_)
                {
                    dual_lane_var_ = allocId();
                    dual_wave_var_ = allocId();
                }

                if (opts_.stage == ShaderStage::mesh)
                {
                    findAllocBarriers();
                }
                // ES/GS LDS accesses are the ESGS/GSVS rings, lowered to stage interfaces and private arrays.
                need_lds_ = !legacyRingStage() && ((opts_.lds_bytes > 0u) || prog_.uses_lds);
                if (need_lds_)
                {
                    lds_var_ = allocId();
                }
                if (prog_.uses_getpc && !prog_.code_words.empty())
                {
                    code_var_ = allocId();
                    // RADV expands the initializer into one store per element and copy-propagates them in time
                    // quadratic in the count, so only the words from the lowest table address on are embedded.
                    const auto total = static_cast<uint32_t>(prog_.code_words.size());
                    code_base_words_ = std::min(prog_.code_min_word, total - 1u);
                    code_words_ = total - code_base_words_;
                    // One OpConstantComposite holds at most 65532 elements. Larger windows keep their tail, where
                    // the compiler places the constant pool after the last instruction.
                    if (code_words_ > kMaxCompositeWords)
                    {
                        code_base_words_ = total - kMaxCompositeWords;
                        code_words_ = kMaxCompositeWords;
                    }
                }

                if (isGraphics())
                {
                    gfxAllocInterface();
                }

                // OpEntryPoint GLCompute %main "main" <interface vars>
                {
                    std::vector<uint32_t> tmp;
                    tmp.push_back(execModel());
                    tmp.push_back(main_fn_);
                    pushString(tmp, "main");
                    for (const auto& b : plan_.bindings)
                    {
                        tmp.push_back(binding_vars_[b.binding]);
                    }
                    if (heap_typed_table_var_ != 0u)
                    {
                        tmp.push_back(heap_typed_table_var_);
                    }
                    if (plan_.oracle_abi)
                    {
                        tmp.push_back(push_const_var_);
                    }
                    if (user_data_var_ != 0u)
                    {
                        tmp.push_back(user_data_var_);
                    }
                    if (hasWorkgroupBuiltins())
                    {
                        tmp.push_back(local_id_var_);
                        tmp.push_back(workgroup_id_var_);
                    }
                    if (dual_)
                    {
                        tmp.push_back(dual_lane_var_);
                        tmp.push_back(dual_wave_var_);
                    }
                    tmp.insert(tmp.end(), gfx_interface_.begin(), gfx_interface_.end());
                    if (need_lds_)
                    {
                        tmp.push_back(lds_var_);
                    }
                    if (code_var_ != 0u)
                    {
                        tmp.push_back(code_var_);
                    }
                    const uint32_t wc = static_cast<uint32_t>(1 + tmp.size());
                    entry_sec_.push_back((wc << 16) | spv::OpEntryPoint);
                    entry_sec_.insert(entry_sec_.end(), tmp.begin(), tmp.end());
                }

                if (hasWorkgroupBuiltins())
                {
                    const auto ls = localSize();
                    pushInst(entry_sec_, spv::OpExecutionMode, {main_fn_, spv::ExecutionModeLocalSize, ls[0], ls[1], ls[2]});
                }

                // Types
                ty_void_ = allocId();
                ty_fn_void_ = allocId();
                ty_bool_ = allocId();
                ty_u32_ = allocId();
                ty_i32_ = allocId();
                ty_f32_ = allocId();
                ty_vec2_f32_ = allocId();
                ty_uvec3_ = allocId();
                ty_u32_pair_ = allocId();
                ty_rt_arr_u32_ = allocId();
                ty_in_struct_ = allocId();
                ty_out_struct_ = allocId();
                ty_arr_u32_4_ = allocId();
                ty_pc_struct_ = allocId();
                ty_ptr_sb_in_ = allocId();
                ty_ptr_sb_out_ = allocId();
                ty_ptr_sb_u32_ = allocId();
                ty_ptr_pc_struct_ = allocId();
                ty_ptr_pc_u32_ = allocId();
                ty_ptr_in_uvec3_ = allocId();
                ty_ptr_fn_u32_ = allocId();
                ty_ptr_fn_bool_ = allocId();

                pushInst(types_consts_, spv::OpTypeVoid, {ty_void_});
                pushInst(types_consts_, spv::OpTypeFunction, {ty_fn_void_, ty_void_});
                pushInst(types_consts_, spv::OpTypeBool, {ty_bool_});
                pushInst(types_consts_, spv::OpTypeInt, {ty_u32_, 32u, 0u});
                pushInst(types_consts_, spv::OpTypeInt, {ty_i32_, 32u, 1u});
                pushInst(types_consts_, spv::OpTypeFloat, {ty_f32_, 32u});
                pushInst(types_consts_, spv::OpTypeVector, {ty_vec2_f32_, ty_f32_, 2u});
                pushInst(types_consts_, spv::OpTypeVector, {ty_uvec3_, ty_u32_, 3u});
                ty_uvec4_ = allocId();
                pushInst(types_consts_, spv::OpTypeVector, {ty_uvec4_, ty_u32_, 4u});
                pushInst(types_consts_, spv::OpTypeStruct, {ty_u32_pair_, ty_u32_, ty_u32_});

                emitCommonVectorTypes();

                const_true_ = allocId();
                const_false_ = allocId();
                pushInst(types_consts_, spv::OpConstantTrue, {ty_bool_, const_true_});
                pushInst(types_consts_, spv::OpConstantFalse, {ty_bool_, const_false_});

                const uint32_t c4 = constU32(4u);
                pushInst(types_consts_, spv::OpTypeRuntimeArray, {ty_rt_arr_u32_, ty_u32_});
                pushInst(types_consts_, spv::OpTypeStruct, {ty_in_struct_, ty_rt_arr_u32_});
                pushInst(types_consts_, spv::OpTypeStruct, {ty_out_struct_, ty_rt_arr_u32_});
                pushInst(types_consts_, spv::OpTypeArray, {ty_arr_u32_4_, ty_u32_, c4});
                pushInst(types_consts_, spv::OpTypeStruct, {ty_pc_struct_, ty_arr_u32_4_});

                pushInst(types_consts_, spv::OpTypePointer, {ty_ptr_sb_in_, spv::StorageClassStorageBuffer, ty_in_struct_});
                pushInst(types_consts_, spv::OpTypePointer, {ty_ptr_sb_out_, spv::StorageClassStorageBuffer, ty_out_struct_});
                pushInst(types_consts_, spv::OpTypePointer, {ty_ptr_sb_u32_, spv::StorageClassStorageBuffer, ty_u32_});
                pushInst(types_consts_, spv::OpTypePointer, {ty_ptr_pc_struct_, spv::StorageClassPushConstant, ty_pc_struct_});
                pushInst(types_consts_, spv::OpTypePointer, {ty_ptr_pc_u32_, spv::StorageClassPushConstant, ty_u32_});
                pushInst(types_consts_, spv::OpTypePointer, {ty_ptr_in_uvec3_, spv::StorageClassInput, ty_uvec3_});
                pushInst(types_consts_, spv::OpTypePointer, {ty_ptr_fn_u32_, spv::StorageClassFunction, ty_u32_});
                pushInst(types_consts_, spv::OpTypePointer, {ty_ptr_fn_bool_, spv::StorageClassFunction, ty_bool_});
                ptr_types_[(static_cast<uint64_t>(spv::StorageClassStorageBuffer) << 32) | ty_in_struct_] = ty_ptr_sb_in_;
                ptr_types_[(static_cast<uint64_t>(spv::StorageClassStorageBuffer) << 32) | ty_out_struct_] = ty_ptr_sb_out_;
                ptr_types_[(static_cast<uint64_t>(spv::StorageClassStorageBuffer) << 32) | ty_u32_] = ty_ptr_sb_u32_;
                ptr_types_[(static_cast<uint64_t>(spv::StorageClassPushConstant) << 32) | ty_pc_struct_] = ty_ptr_pc_struct_;
                ptr_types_[(static_cast<uint64_t>(spv::StorageClassPushConstant) << 32) | ty_u32_] = ty_ptr_pc_u32_;
                ptr_types_[(static_cast<uint64_t>(spv::StorageClassInput) << 32) | ty_uvec3_] = ty_ptr_in_uvec3_;
                ptr_types_[(static_cast<uint64_t>(spv::StorageClassFunction) << 32) | ty_u32_] = ty_ptr_fn_u32_;
                ptr_types_[(static_cast<uint64_t>(spv::StorageClassFunction) << 32) | ty_bool_] = ty_ptr_fn_bool_;

                // Module-scope descriptor variables from ResourcePlan
                emitDescriptorVariables();

                if (plan_.oracle_abi)
                {
                    pushInst(types_consts_, spv::OpVariable, {ty_ptr_pc_struct_, push_const_var_, spv::StorageClassPushConstant});
                }
                if (user_data_var_ != 0u)
                {
                    declareUserDataBlock();
                }
                if (hasWorkgroupBuiltins())
                {
                    pushInst(types_consts_, spv::OpVariable, {ty_ptr_in_uvec3_, local_id_var_, spv::StorageClassInput});
                    pushInst(types_consts_, spv::OpVariable, {ty_ptr_in_uvec3_, workgroup_id_var_, spv::StorageClassInput});
                }
                if (dual_)
                {
                    const uint32_t ptr_in_u32 = typePtr(spv::StorageClassInput, ty_u32_);
                    pushInst(types_consts_, spv::OpVariable, {ptr_in_u32, dual_lane_var_, spv::StorageClassInput});
                    pushInst(types_consts_, spv::OpVariable, {ptr_in_u32, dual_wave_var_, spv::StorageClassInput});
                    pushInst(annotations_, spv::OpDecorate,
                              {dual_lane_var_, spv::DecorationBuiltIn, spv::BuiltInSubgroupLocalInvocationId});
                    pushInst(annotations_, spv::OpDecorate, {dual_wave_var_, spv::DecorationBuiltIn, spv::BuiltInSubgroupId});
                    emitName(dual_lane_var_, "gl_SubgroupInvocationID");
                    emitName(dual_wave_var_, "gl_SubgroupID");
                    requireCap(spv::CapabilityGroupNonUniform);
                }

                if (need_lds_)
                {
                    lds_dwords_ = (std::max<uint32_t>(opts_.lds_bytes, 4096u) + 3u) / 4u;
                    const uint32_t c_lds_n = constU32(lds_dwords_);
                    ty_arr_lds_ = allocId();
                    ty_ptr_wg_arr_ = allocId();
                    ty_ptr_wg_u32_ = allocId();
                    pushInst(types_consts_, spv::OpTypeArray, {ty_arr_lds_, ty_u32_, c_lds_n});
                    pushInst(types_consts_, spv::OpTypePointer, {ty_ptr_wg_arr_, spv::StorageClassWorkgroup, ty_arr_lds_});
                    pushInst(types_consts_, spv::OpTypePointer, {ty_ptr_wg_u32_, spv::StorageClassWorkgroup, ty_u32_});
                    pushInst(types_consts_, spv::OpVariable, {ty_ptr_wg_arr_, lds_var_, spv::StorageClassWorkgroup});
                }

                if (code_var_ != 0u)
                {
                    const uint32_t arr_ty = allocId();
                    pushInst(types_consts_, spv::OpTypeArray, {arr_ty, ty_u32_, constU32(code_words_)});
                    std::vector<uint32_t> elems;
                    elems.reserve(code_words_);
                    for (size_t w = code_base_words_; w < prog_.code_words.size(); ++w)
                    {
                        elems.push_back(constU32(prog_.code_words[w]));
                    }
                    const uint32_t init = allocId();
                    std::vector<uint32_t> ops{arr_ty, init};
                    ops.insert(ops.end(), elems.begin(), elems.end());
                    types_consts_.push_back((static_cast<uint32_t>(1u + ops.size()) << 16) | spv::OpConstantComposite);
                    types_consts_.insert(types_consts_.end(), ops.begin(), ops.end());
                    pushInst(types_consts_, spv::OpVariable, {typePtr(spv::StorageClassPrivate, arr_ty), code_var_, spv::StorageClassPrivate, init});
                    emitName(code_var_, "program_code");
                }

                // Annotations
                pushInst(annotations_, spv::OpDecorate, {ty_rt_arr_u32_, spv::DecorationArrayStride, 4u});
                pushInst(annotations_, spv::OpMemberDecorate, {ty_in_struct_, 0u, spv::DecorationOffset, 0u});
                pushInst(annotations_, spv::OpMemberDecorate, {ty_in_struct_, 0u, spv::DecorationNonWritable});
                pushInst(annotations_, spv::OpDecorate, {ty_in_struct_, spv::DecorationBlock});
                pushInst(annotations_, spv::OpMemberDecorate, {ty_out_struct_, 0u, spv::DecorationOffset, 0u});
                pushInst(annotations_, spv::OpDecorate, {ty_out_struct_, spv::DecorationBlock});
                pushInst(annotations_, spv::OpDecorate, {ty_arr_u32_4_, spv::DecorationArrayStride, 4u});
                pushInst(annotations_, spv::OpMemberDecorate, {ty_pc_struct_, 0u, spv::DecorationOffset, 0u});
                pushInst(annotations_, spv::OpDecorate, {ty_pc_struct_, spv::DecorationBlock});

                if (hasWorkgroupBuiltins())
                {
                    pushInst(annotations_, spv::OpDecorate, {local_id_var_, spv::DecorationBuiltIn, spv::BuiltInLocalInvocationId});
                    pushInst(annotations_, spv::OpDecorate, {workgroup_id_var_, spv::DecorationBuiltIn, spv::BuiltInWorkgroupId});
                }

                // Debug names
                emitName(main_fn_, "main");
                emitName(ty_in_struct_, "InBuffer");
                emitMemberName(ty_in_struct_, 0u, "data");
                emitName(ty_out_struct_, "OutBuffer");
                emitMemberName(ty_out_struct_, 0u, "data");
                emitName(ty_pc_struct_, "PushConstants");
                emitMemberName(ty_pc_struct_, 0u, "params");
                if (plan_.oracle_abi)
                {
                    emitName(push_const_var_, "push_const");
                }
                if (hasWorkgroupBuiltins())
                {
                    emitName(local_id_var_, "gl_LocalInvocationID");
                    emitName(workgroup_id_var_, "gl_WorkGroupID");
                }
                if (isGraphics())
                {
                    gfxDeclareInterface();
                }
                if (need_lds_)
                {
                    emitName(lds_var_, "lds_mem");
                }

                // Register file sizes
                num_vgprs_ = std::max<uint32_t>(prog_.max_vgpr + 1u, 4u);
                num_sgprs_ = std::max<uint32_t>({prog_.max_sgpr + 1u, opts_.user_sgprs + 4u, 16u});

                // Function header & entry label
                pushInst(func_header_, spv::OpFunction, {ty_void_, main_fn_, 0u, ty_fn_void_});
                const uint32_t entry_lbl = allocId();
                pushInst(func_header_, spv::OpLabel, {entry_lbl});

                // Function-scoped OpVariables (MUST all appear before any non-OpVariable instruction)
                const uint32_t c0 = constU32(0u);
                v_regs_.resize(num_vgprs_);
                pending_vgpr_orig_.assign(num_vgprs_, 0u);
                pending_vgpr_list_.clear();
                for (uint32_t i = 0; i < num_vgprs_; ++i)
                {
                    v_regs_[i] = allocId();
                    pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_u32_, v_regs_[i], spv::StorageClassFunction, c0});
                }

                s_regs_.resize(num_sgprs_);
                s_mask_.assign(num_sgprs_, 0u);
                for (uint32_t i = 0; i < num_sgprs_; ++i)
                {
                    s_regs_[i] = allocId();
                    pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_u32_, s_regs_[i], spv::StorageClassFunction, c0});
                    if (needsSgprMask(i))
                    {
                        s_mask_[i] = allocId();
                        pushInst(func_vars_, spv::OpVariable,
                                 {ty_ptr_fn_bool_, s_mask_[i], spv::StorageClassFunction, const_false_});
                    }
                }

                vcc_var_ = allocId();
                pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_bool_, vcc_var_, spv::StorageClassFunction, const_false_});
                exec_var_ = allocId();
                pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_bool_, exec_var_, spv::StorageClassFunction, const_true_});
                scc_var_ = allocId();
                pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_bool_, scc_var_, spv::StorageClassFunction, const_false_});
                m0_var_ = allocId();
                pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_u32_, m0_var_, spv::StorageClassFunction, c0});

                if (dual_)
                {
                    // Bank 1 (lanes 32-63) gets its own copy of the whole register state, SGPRs included: SGPRs
                    // stay equal in both banks except where a waterfall makes them per lane.
                    allocBankRegisters();
                }
                else
                {
                    analyzeLaneSpills(c0);
                }

                if (isGraphics() && gfx().has_done_export)
                {
                    ps_alive_var_ = allocId();
                    pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_bool_, ps_alive_var_, spv::StorageClassFunction, const_false_});
                }

                if (prog_.has_branches && !structured_)
                {
                    pc_var_ = allocId();
                    pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_u32_, pc_var_, spv::StorageClassFunction, c0});
                    running_var_ = allocId();
                    pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_bool_, running_var_, spv::StorageClassFunction, const_true_});
                }
            }

            uint32_t emitLoad(uint32_t ty, uint32_t ptr)
            {
                if (exec_known_ && ptr == exec_var_)
                {
                    return const_true_;
                }
                const uint32_t id = allocId();
                pushInst(body_, spv::OpLoad, {ty, id, ptr});
                return id;
            }

            void emitStore(uint32_t ptr, uint32_t val)
            {
                if (ptr == exec_var_)
                {
                    exec_known_ = false;
                    exec_stored_ = true;
                }
                pushInst(body_, spv::OpStore, {ptr, val});
            }

            uint32_t emitUnop(uint16_t op, uint32_t ty, uint32_t a)
            {
                const uint32_t id = allocId();
                pushInst(body_, op, {ty, id, a});
                return id;
            }

            uint32_t emitBinop(uint16_t op, uint32_t ty, uint32_t a, uint32_t b)
            {
                if (op == spv::OpLogicalAnd && (a == const_true_ || b == const_true_))
                {
                    return (a == const_true_) ? b : a;
                }
                const uint32_t id = allocId();
                pushInst(body_, op, {ty, id, a, b});
                return id;
            }

            uint32_t emitSelect(uint32_t ty, uint32_t cond, uint32_t t_val, uint32_t f_val)
            {
                if (cond == const_true_)
                {
                    return t_val;
                }
                const uint32_t id = allocId();
                pushInst(body_, spv::OpSelect, {ty, id, cond, t_val, f_val});
                return id;
            }

            uint32_t emitGlsl1(uint32_t glsl_op, uint32_t ty, uint32_t a)
            {
                const uint32_t id = allocId();
                pushInst(body_, spv::OpExtInst, {ty, id, glsl_ext_, glsl_op, a});
                return id;
            }

            uint32_t emitGlsl2(uint32_t glsl_op, uint32_t ty, uint32_t a, uint32_t b)
            {
                const uint32_t id = allocId();
                pushInst(body_, spv::OpExtInst, {ty, id, glsl_ext_, glsl_op, a, b});
                return id;
            }

            uint32_t emitGlsl3(uint32_t glsl_op, uint32_t ty, uint32_t a, uint32_t b, uint32_t c)
            {
                const uint32_t id = allocId();
                pushInst(body_, spv::OpExtInst, {ty, id, glsl_ext_, glsl_op, a, b, c});
                return id;
            }

            uint32_t bitcastU32ToF32(uint32_t u) { return emitUnop(spv::OpBitcast, ty_f32_, u); }
            uint32_t bitcastF32ToU32(uint32_t f) { return emitUnop(spv::OpBitcast, ty_u32_, f); }

            uint32_t readU32(const ir::ValueRef& ref)
            {
                if (&ref == dpp_src_ref_)
                {
                    return dpp_src_val_;
                }
                switch (ref.type)
                {
                case ir::ValueRef::Kind::vgpr:
                    return emitLoad(ty_u32_, v_regs_[ref.reg]);
                case ir::ValueRef::Kind::sgpr:
                    return emitLoad(ty_u32_, s_regs_[ref.reg]);
                case ir::ValueRef::Kind::imm_u32:
                    return constU32(ref.imm);
                case ir::ValueRef::Kind::vcc_lo:
                    return waveMaskWord(true, 0u);
                case ir::ValueRef::Kind::exec_lo:
                    return waveMaskWord(false, 0u);
                case ir::ValueRef::Kind::vcc_hi:
                    return opts_.wave32 ? constU32(0u) : waveMaskWord(true, 1u);
                case ir::ValueRef::Kind::exec_hi:
                    return opts_.wave32 ? constU32(0u) : waveMaskWord(false, 1u);
                case ir::ValueRef::Kind::scc:
                    return emitSelect(ty_u32_, emitLoad(ty_bool_, scc_var_), constU32(1u), constU32(0u));
                case ir::ValueRef::Kind::vccz:
                    return emitSelect(ty_u32_, waveAnyMask(true), constU32(0u), constU32(1u));
                case ir::ValueRef::Kind::execz:
                    return emitSelect(ty_u32_, waveAnyMask(false), constU32(0u), constU32(1u));
                case ir::ValueRef::Kind::m0:
                    return emitLoad(ty_u32_, m0_var_);
                case ir::ValueRef::Kind::null_reg:
                case ir::ValueRef::Kind::none:
                    return constU32(0u);
                }
                return constU32(0u);
            }

            // High dword of a 64-bit scalar operand (wave64 masks, s_*_b64 ALU).
            uint32_t readU32Hi(const ir::ValueRef& ref)
            {
                switch (ref.type)
                {
                case ir::ValueRef::Kind::sgpr:
                    return (ref.reg + 1u < num_sgprs_) ? emitLoad(ty_u32_, s_regs_[ref.reg + 1u]) : constU32(0u);
                case ir::ValueRef::Kind::vcc_lo:
                    return opts_.wave32 ? constU32(0u) : waveMaskWord(true, 1u);
                case ir::ValueRef::Kind::exec_lo:
                    return opts_.wave32 ? constU32(0u) : waveMaskWord(false, 1u);
                case ir::ValueRef::Kind::imm_u32:
                    // 64-bit operands sign-extend inline integer constants.
                    return constU32((!ref.is_inline_flt && static_cast<int32_t>(ref.imm) < 0 &&
                                      static_cast<int32_t>(ref.imm) >= -16)
                                         ? 0xFFFFFFFFu
                                         : 0u);
                default:
                    return constU32(0u);
                }
            }

            // Wave lane i maps to subgroup invocation i, so the runtime must dispatch with
            // requiredSubgroupSize == wave size and full subgroups.
            uint32_t emitBallot(uint32_t b)
            {
                if (thread_)
                {
                    // The lane is alone in its wave: lane 0.
                    const uint32_t c0 = constU32(0u);
                    return makeVector(ty_u32_, {emitSelect(ty_u32_, b, constU32(1u), c0), c0, c0, c0});
                }
                requireCap(spv::CapabilityGroupNonUniform);
                requireCap(spv::CapabilityGroupNonUniformBallot);
                const uint32_t id = allocId();
                pushInst(body_, spv::OpGroupNonUniformBallot, {ty_uvec4_, id, constU32(spv::ScopeSubgroup), b});
                return id;
            }

            uint32_t emitBallotWord(uint32_t b, uint32_t word)
            {
                if (thread_)
                {
                    return (word == 0u) ? emitSelect(ty_u32_, b, constU32(1u), constU32(0u)) : constU32(0u);
                }
                const uint32_t bal = emitBallot(b);
                const uint32_t id = allocId();
                pushInst(body_, spv::OpCompositeExtract, {ty_u32_, id, bal, word});
                return id;
            }

            uint32_t emitAny(uint32_t b)
            {
                if (thread_)
                {
                    return b;
                }
                requireCap(spv::CapabilityGroupNonUniform);
                requireCap(spv::CapabilityGroupNonUniformVote);
                const uint32_t id = allocId();
                pushInst(body_, spv::OpGroupNonUniformAny, {ty_bool_, id, constU32(spv::ScopeSubgroup), b});
                return id;
            }

            uint32_t emitShuffle(uint32_t ty, uint32_t val, uint32_t lane)
            {
                if (dual_)
                {
                    // Every shuffle the ISA offers (DPP, permlane, ds_swizzle / ds_[b]permute) stays inside its
                    // 32-lane half, i.e. inside one bank.
                    lane = emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(31u));
                }
                requireCap(spv::CapabilityGroupNonUniform);
                requireCap(spv::CapabilityGroupNonUniformShuffle);
                const uint32_t id = allocId();
                pushInst(body_, spv::OpGroupNonUniformShuffle, {ty, id, constU32(spv::ScopeSubgroup), val, lane});
                return id;
            }

            uint32_t emitBroadcast(uint32_t val, uint32_t lane)
            {
                if (thread_)
                {
                    return val;
                }
                requireCap(spv::CapabilityGroupNonUniform);
                requireCap(spv::CapabilityGroupNonUniformBallot);
                const uint32_t id = allocId();
                pushInst(body_, spv::OpGroupNonUniformBroadcast,
                          {ty_u32_, id, constU32(spv::ScopeSubgroup), val, lane});
                return id;
            }

            // Lane of the first EXEC-active lane, or 0 when EXEC == 0 (v_readfirstlane_b32 semantics).
            uint32_t emitFirstActiveLane()
            {
                if (thread_)
                {
                    return constU32(0u);
                }
                if (dual_)
                {
                    const uint32_t lo = waveMaskWord(false, 0u);
                    const uint32_t hi = waveMaskWord(false, 1u);
                    const uint32_t hi_lane = emitBinop(spv::OpIAdd, ty_u32_, emitGlsl1(GLSLstd450FindILsb, ty_u32_, hi),
                                                        constU32(32u));
                    const uint32_t hi_or_0 = emitSelect(ty_u32_, emitBinop(spv::OpINotEqual, ty_bool_, hi, constU32(0u)),
                                                         hi_lane, constU32(0u));
                    return emitSelect(ty_u32_, emitBinop(spv::OpINotEqual, ty_bool_, lo, constU32(0u)),
                                       emitGlsl1(GLSLstd450FindILsb, ty_u32_, lo), hi_or_0);
                }
                const uint32_t ex = emitLoad(ty_bool_, exec_var_);
                const uint32_t lsb = allocId();
                pushInst(body_, spv::OpGroupNonUniformBallotFindLSB,
                          {ty_u32_, lsb, constU32(spv::ScopeSubgroup), emitBallot(ex)});
                return emitSelect(ty_u32_, emitAny(ex), lsb, constU32(0u));
            }

            // A wave64 compute program whose lanes never observe the wave width or other lanes, except through DPP,
            // permlane, ds_swizzle / ds_[b]permute within 32 lanes and EXEC-skip branches, runs the same on 32-wide
            // subgroups as on waves whose lanes 32-63 were not launched. Lane masks may only be consumed as masks and
            // numbers may not become masks; which SGPRs hold a mask is a forward may-analysis over the CFG.
            bool wave64LaneLocal() const { return laneBlockers(false) == 0u; }

            // Why a program's lanes may observe each other or the wave width (0: they cannot). With `per_thread` the
            // question is whether a lane runs the same alone in its wave, which also rules out every lane shuffle,
            // quads and wave-wide readfirstlane; without it, whether a wave64 program runs the same on its low half.
            uint32_t laneBlockers(bool per_thread) const
            {
                using K = ir::ValueRef::Kind;
                using Op = ir::OpKind;
                constexpr uint32_t kScc = 127u; // the state's SCC bit; SGPRs and the specials sit below
                constexpr uint32_t kVcc = 126u; // VCC's bit in `lane`
                const uint32_t mask_dwords = (per_thread && opts_.wave32) ? 1u : 2u;
                // `mask`: may hold a lane mask (bit kScc: SCC may be "any lane" of one). `varied`: may hold
                // something other than 0 or ~0 per dword (a uniform all-or-none mask is also a number).
                // per_thread only: `lane`: a mask that may differ between the lanes it was made for. The compiler
                // turns a uniform bool into EXEC & <condition>, which does not. `loose`: a mask that may have bits
                // outside the current EXEC; "any lane" of one that is neither only says whether EXEC is empty.
                // `vvar`: VGPRs that may differ between the active lanes.
                struct State
                {
                    std::bitset<128> mask{};
                    std::bitset<128> varied{};
                    std::bitset<128> lane{};
                    std::bitset<128> loose{};
                    std::bitset<256> vvar{};
                    bool exec_written{false};
                    bool operator==(const State&) const = default;
                };

                auto is_salu = [](Op o) { return o >= Op::s_mov && o <= Op::s_bfm_b64; };
                auto is_mask_logic = [](Op o) {
                    switch (o)
                    {
                    case Op::s_mov: case Op::s_mov_b64: case Op::s_cmov: case Op::s_cselect: case Op::s_not:
                    case Op::s_and: case Op::s_or: case Op::s_xor: case Op::s_andn2: case Op::s_orn2: case Op::s_nand:
                    case Op::s_nor: case Op::s_xnor:
                        return true;
                    default:
                        return false;
                    }
                };
                auto is_saveexec = [](Op o) {
                    return (o >= Op::s_and_saveexec && o <= Op::s_orn1_saveexec) || o == Op::s_andn2_wrexec ||
                           o == Op::s_andn1_wrexec;
                };
                // SALU logic that sets SCC to "any lane" when it combines masks.
                auto is_logic_scc = [&](Op o) {
                    return is_saveexec(o) ||
                           (is_mask_logic(o) && o != Op::s_mov && o != Op::s_mov_b64 && o != Op::s_cmov && o != Op::s_cselect);
                };
                auto sets_scc_numeric = [](Op o) {
                    switch (o)
                    {
                    case Op::s_add_u32: case Op::s_sub_u32: case Op::s_add_i32: case Op::s_sub_i32:
                    case Op::s_addc_u32: case Op::s_subb_u32: case Op::s_min_i32: case Op::s_min_u32:
                    case Op::s_max_i32: case Op::s_max_u32: case Op::s_lshl: case Op::s_lshr: case Op::s_ashr:
                    case Op::s_lshl1_add_u32: case Op::s_lshl2_add_u32: case Op::s_lshl3_add_u32:
                    case Op::s_lshl4_add_u32: case Op::s_bfe_u32: case Op::s_bfe_i32: case Op::s_cmp:
                    case Op::s_bitcmp0_b32: case Op::s_bitcmp1_b32: case Op::s_abs_i32: case Op::s_bcnt1_i32_b32:
                        return true;
                    default:
                        return false;
                    }
                };
                auto reads_scc = [](const ir::Instruction& ins) {
                    if (ins.op == Op::cbranch_scc0 || ins.op == Op::cbranch_scc1 || ins.op == Op::s_cselect ||
                        ins.op == Op::s_cmov || ins.op == Op::s_addc_u32 || ins.op == Op::s_subb_u32)
                    {
                        return true;
                    }
                    for (uint8_t i = 0; i < ins.src_count; ++i)
                    {
                        if (ins.src[i].type == K::scc) return true;
                    }
                    return false;
                };
                auto regs_of = [](const ir::ValueRef& r, auto&& fn) {
                    if (r.type != K::sgpr) return;
                    for (uint32_t d = 0; d < std::max<uint32_t>(1u, r.dwords); ++d)
                    {
                        if (r.reg + d < kScc) fn(r.reg + d);
                    }
                };
                auto sgpr_mask = [&](const State& st, const ir::ValueRef& r) {
                    bool any = false;
                    regs_of(r, [&](uint32_t g) { any = any || st.mask[g]; });
                    return any;
                };
                auto is_mask_value = [&](const State& st, const ir::ValueRef& r) {
                    return r.isMaskSpecial() || r.type == K::vccz || r.type == K::execz || sgpr_mask(st, r);
                };
                auto is_uniform_bool = [&](const State& st, const ir::ValueRef& r) {
                    if (r.type == K::imm_u32) return r.imm == 0u || r.imm == 0xFFFFFFFFu;
                    if (r.type != K::sgpr || sgpr_mask(st, r)) return false;
                    bool varied = false;
                    regs_of(r, [&](uint32_t g) { varied = varied || st.varied[g]; });
                    return !varied;
                };
                auto set_regs = [&](State& st, const ir::ValueRef& r, bool m, bool varied) {
                    regs_of(r, [&](uint32_t g) {
                        st.mask[g] = m;
                        st.varied[g] = varied;
                    });
                };
                auto lane_src = [&](const State& st, const ir::ValueRef& r) {
                    if (r.isExec() || r.type == K::execz) return false;
                    if (r.isVcc() || r.type == K::vccz) return bool(st.lane[kVcc]);
                    bool any = false;
                    regs_of(r, [&](uint32_t g) { any = any || (st.mask[g] && st.lane[g]); });
                    return any;
                };
                auto loose_src = [&](const State& st, const ir::ValueRef& r) {
                    if (r.isExec()) return false;
                    if (r.type == K::imm_u32) return r.imm != 0u;
                    if (r.isVcc()) return bool(st.loose[kVcc]);
                    bool any = r.type != K::sgpr;
                    regs_of(r, [&](uint32_t g) { any = any || !st.mask[g] || st.loose[g]; });
                    return any;
                };
                // per_thread: the value is the same in every active lane.
                auto uniform_src = [&](const State& st, const ir::ValueRef& r) {
                    switch (r.type)
                    {
                    case K::vgpr:
                        for (uint32_t d = 0; d < std::max<uint32_t>(1u, r.dwords); ++d)
                        {
                            if (r.reg + d >= st.vvar.size() || st.vvar[r.reg + d]) return false;
                        }
                        return true;
                    case K::scc:
                        return !(st.mask[kScc] && st.lane[kScc]);
                    default:
                        return !lane_src(st, r);
                    }
                };
                // VALU whose result depends on its sources alone.
                auto is_pure_valu = [](const ir::Instruction& ins) {
                    const Op o = ins.op;
                    if (ins.has_sdwa || ins.has_dpp16 || ins.has_dpp8 || ins.dst.dwords > 1u) return false;
                    if (o == Op::v_fmac_f32 || o == Op::v_mac_f32 || o == Op::v_mac_legacy_f32) return false;
                    return o == Op::v_mov || o == Op::v_cndmask ||
                           (o >= Op::v_add_f32 && o <= Op::v_ldexp_f32) ||
                           (o >= Op::v_cvt_f32_i32 && o <= Op::v_cvt_rpi_i32_f32) ||
                           (o >= Op::v_cvt_f32_ubyte0 && o <= Op::v_cvt_f32_ubyte3) ||
                           (o >= Op::v_add_u32 && o <= Op::v_subrev_u32) ||
                           (o >= Op::v_min_i32 && o <= Op::v_mad_u32_u24) ||
                           (o >= Op::v_bfe_u32 && o <= Op::v_alignbit_b32);
                };
                // Applies `ins` to `st`; returns what in it makes the program lane-dependent. `back_edge`: `ins` is
                // a branch to itself or an earlier block.
                auto step = [&](State& st, const ir::Instruction& ins, bool back_edge) {
                    uint32_t why = 0u;
                    switch (ins.op)
                    {
                    case Op::v_readlane_b32: case Op::v_writelane_b32: case Op::v_mbcnt_lo_u32_b32:
                    case Op::v_mbcnt_hi_u32_b32:
                        why |= lane_blocker::cross_lane;
                        break;
                    case Op::cbranch_vccz: case Op::cbranch_vccnz:
                        if (!per_thread || st.lane[kVcc] || st.loose[kVcc]) why |= lane_blocker::vcc_branch;
                        break;
                    case Op::v_readfirstlane_b32:
                        if (!plan_.isWaterfallReadfirstlane(ins.source_offset) &&
                            !(per_thread && uniform_src(st, ins.src[0])))
                        {
                            why |= lane_blocker::read_first_lane;
                        }
                        break;
                    case Op::v_permlane16_b32: case Op::v_permlanex16_b32: case Op::ds_swizzle_b32:
                    case Op::ds_permute_b32: case Op::ds_bpermute_b32:
                        if (per_thread)
                        {
                            why |= reduction_steps_.contains(&ins) ? lane_blocker::wave_reduction
                                                                   : lane_blocker::lane_shuffle;
                        }
                        break;
                    case Op::s_wqm:
                        // Whole quads are there from the start; later, a lane alone cannot tell whether its quad
                        // needs it as a helper.
                        if (per_thread) why |= st.exec_written ? lane_blocker::late_wqm : lane_blocker::derivatives;
                        break;
                    case Op::image_sample: case Op::image_get_lod: case Op::image_gather4:
                    {
                        const uint16_t fl = ins.mimg_flags;
                        const bool implicit_lod =
                            (ins.op == Op::image_sample &&
                             (fl & (ir::mimg_flag::lz | ir::mimg_flag::lod | ir::mimg_flag::deriv)) == 0u) ||
                            ins.op == Op::image_get_lod ||
                            (ins.op == Op::image_gather4 && (fl & ir::mimg_flag::bias) != 0u);
                        if (per_thread && implicit_lod) why |= lane_blocker::derivatives;
                        break;
                    }
                    default:
                        break;
                    }
                    if (per_thread && (ins.has_dpp16 || ins.has_dpp8))
                    {
                        why |= reduction_steps_.contains(&ins) ? lane_blocker::wave_reduction : lane_blocker::dpp;
                    }
                    else if (ins.has_dpp16 && ins.dpp_row_mask != 0xFu)
                    {
                        why |= lane_blocker::dpp; // half waves: rows 2-3 are the other half
                    }
                    if (ins.dst.type == K::exec_hi || ins.dst.type == K::vcc_hi) why |= lane_blocker::partial_mask;
                    if (reads_scc(ins) && st.mask[kScc])
                    {
                        // per_thread: "any lane" of EXEC & <uniform> is that condition wherever a lane is active, and
                        // a loop that runs while any lane is live runs each lane until it is done.
                        const bool loop = back_edge && (ins.op == Op::cbranch_scc0 || ins.op == Op::cbranch_scc1);
                        if (!per_thread || (st.lane[kScc] && !loop)) why |= lane_blocker::scc_of_mask;
                    }

                    const bool salu = is_salu(ins.op);
                    const bool logic = is_mask_logic(ins.op) || is_saveexec(ins.op);
                    if (salu && ins.dst.isMaskSpecial() && (!logic || ins.dst.dwords < mask_dwords))
                    {
                        why |= lane_blocker::partial_mask; // EXEC / VCC computed arithmetically, or one half of it
                    }
                    bool any_mask_src = false;
                    bool all_uniform_bool = ins.src_count > 0u;
                    for (uint8_t i = 0; i < ins.src_count; ++i)
                    {
                        any_mask_src = any_mask_src || is_mask_value(st, ins.src[i]);
                        all_uniform_bool = all_uniform_bool && is_uniform_bool(st, ins.src[i]);
                    }
                    const bool mask_dst = ins.dst.isMaskSpecial() || (logic && any_mask_src);
                    for (uint8_t i = 0; i < ins.src_count; ++i)
                    {
                        const ir::ValueRef& s = ins.src[i];
                        if (s.type == K::exec_hi || s.type == K::vcc_hi) why |= lane_blocker::partial_mask;
                        if (salu && s.isMaskSpecial() && s.dwords < mask_dwords) why |= lane_blocker::partial_mask;
                        const bool carry_in = (ins.op == Op::v_cndmask || ins.op == Op::v_add_co_ci_u32 ||
                                               ins.op == Op::v_sub_co_ci_u32 || ins.op == Op::v_subrev_co_ci_u32) &&
                                              i == 2u;
                        const bool mask_pos = (logic && mask_dst) || carry_in;
                        const bool m = is_mask_value(st, s);
                        if (m && !mask_pos)
                        {
                            why |= lane_blocker::mask_as_number;
                        }
                        if (mask_pos && !m && s.type != K::scc && !is_uniform_bool(st, s))
                        {
                            why |= lane_blocker::number_as_mask;
                        }
                    }

                    // Register effects.
                    const bool cmp = ins.op == Op::v_cmp || ins.op == Op::v_cmp_class;
                    const bool writes_exec = ins.dst.isExec() || ins.sdst.isExec() || is_saveexec(ins.op) ||
                                             (cmp && ins.updates_exec);
                    // Lanes only leave EXEC.
                    const bool shrinks_exec =
                        ins.op == Op::s_and_saveexec || ins.op == Op::s_andn1_saveexec || (cmp && ins.updates_exec) ||
                        (ins.dst.isExec() && ((ins.op == Op::s_and && (ins.src[0].isExec() || ins.src[1].isExec())) ||
                                              (ins.op == Op::s_andn2 && ins.src[0].isExec())));
                    bool lane_result = true;
                    bool loose_result = true;
                    if (per_thread)
                    {
                        const bool l0 = ins.src_count > 0u && lane_src(st, ins.src[0]);
                        const bool l1 = ins.src_count > 1u && lane_src(st, ins.src[1]);
                        const bool o0 = ins.src_count > 0u && loose_src(st, ins.src[0]);
                        const bool o1 = ins.src_count > 1u && loose_src(st, ins.src[1]);
                        switch (ins.op)
                        {
                        case Op::s_mov: case Op::s_mov_b64:
                            lane_result = l0;
                            loose_result = o0;
                            break;
                        case Op::s_cselect:
                            lane_result = l0 || l1 || (st.mask[kScc] && st.lane[kScc]);
                            loose_result = o0 || o1;
                            break;
                        case Op::s_and:
                            lane_result = l0 || l1;
                            loose_result = o0 && o1;
                            break;
                        case Op::s_andn2:
                            lane_result = l0 || l1;
                            loose_result = o0;
                            break;
                        case Op::s_or: case Op::s_xor:
                            // Masks made under different EXECs do not combine into a uniform one.
                            lane_result = l0 || l1 || o0 || o1;
                            loose_result = o0 || o1;
                            break;
                        case Op::s_not: case Op::s_nand: case Op::s_nor: case Op::s_xnor: case Op::s_orn2:
                            lane_result = l0 || l1;
                            break;
                        default:
                            break;
                        }
                        if (is_saveexec(ins.op))
                        {
                            lane_result = false; // the old EXEC: set for every lane it was made for
                        }
                        if (cmp)
                        {
                            // A compare of uniform values is EXEC & <condition>.
                            lane_result = ins.has_dpp16 || ins.has_dpp8 || ins.has_sdwa;
                            for (uint8_t i = 0; i < ins.src_count; ++i)
                            {
                                lane_result = lane_result || !uniform_src(st, ins.src[i]);
                            }
                            loose_result = lane_result;
                        }
                        if (ins.dst.type == K::vgpr)
                        {
                            bool uniform = is_pure_valu(ins);
                            for (uint8_t i = 0; uniform && i < ins.src_count; ++i)
                            {
                                uniform = uniform_src(st, ins.src[i]);
                            }
                            for (uint32_t d = 0; d < std::max<uint32_t>(1u, ins.dst.dwords); ++d)
                            {
                                if (ins.dst.reg + d < st.vvar.size()) st.vvar[ins.dst.reg + d] = !uniform;
                            }
                        }
                        if (ins.op >= Op::s_mov && !isScalarOp(ins.op) && !is_pure_valu(ins))
                        {
                            // Memory, image and multi-register results.
                            for (const uint32_t base : {uint32_t{ins.vdata}, uint32_t{ins.vdst}, uint32_t{ins.dst.reg}})
                            {
                                for (uint32_t d = 0; d < 4u && base + d < st.vvar.size(); ++d) st.vvar[base + d] = true;
                            }
                        }
                    }
                    auto set_form = [&](const ir::ValueRef& r, bool lane, bool loose) {
                        regs_of(r, [&](uint32_t g) {
                            st.lane[g] = lane;
                            st.loose[g] = loose;
                        });
                        if (r.isVcc())
                        {
                            st.lane[kVcc] = lane;
                            st.loose[kVcc] = loose;
                        }
                    };
                    if (cmp)
                    {
                        set_regs(st, ins.dst, true, true);
                        set_regs(st, ins.sdst, true, true);
                        set_form(ins.dst, lane_result, loose_result);
                        set_form(ins.sdst, lane_result, loose_result);
                    }
                    else
                    {
                        const bool m = is_saveexec(ins.op) || (logic && any_mask_src);
                        set_regs(st, ins.dst, m, !(logic && !m && all_uniform_bool));
                        set_regs(st, ins.sdst, ins.has_carry_out, true);
                        set_form(ins.dst, lane_result, loose_result);
                        set_form(ins.sdst, true, true);
                    }
                    if (is_logic_scc(ins.op))
                    {
                        st.mask[kScc] = is_saveexec(ins.op) || ins.dst.isMaskSpecial() || any_mask_src;
                        // "Any lane" of the new EXEC is no more than an EXEC-skip test.
                        st.lane[kScc] = (lane_result || loose_result) && !is_saveexec(ins.op) && !ins.dst.isExec();
                    }
                    else if (sets_scc_numeric(ins.op))
                    {
                        st.mask[kScc] = false;
                    }
                    if (writes_exec)
                    {
                        st.exec_written = st.exec_written || ins.op != Op::s_wqm;
                        st.loose.set();
                        if (!shrinks_exec) st.vvar.set(); // lanes whose registers were never written join
                    }
                    return why;
                };

                uint32_t blockers = 0u;
                std::unordered_map<uint32_t, size_t> index_of;
                for (size_t b = 0; b < prog_.blocks.size(); ++b) index_of.emplace(prog_.blocks[b].id, b);
                std::vector<State> in(prog_.blocks.size());
                if (!in.empty())
                {
                    in[0].varied.set(); // user data and system SGPRs are numbers
                    in[0].lane.set();
                    in[0].loose.set();
                    in[0].vvar.set();
                }
                std::vector<bool> queued(prog_.blocks.size(), true);
                std::vector<size_t> work;
                for (size_t b = prog_.blocks.size(); b-- > 0;) work.push_back(b);
                while (!work.empty())
                {
                    const size_t b = work.back();
                    work.pop_back();
                    queued[b] = false;
                    State st = in[b];
                    bool back_edge = false;
                    if (const auto& target = prog_.blocks[b].branch_target_block)
                    {
                        const auto it = index_of.find(*target);
                        back_edge = it != index_of.end() && it->second <= b;
                    }
                    const auto& insts = prog_.blocks[b].insts;
                    for (size_t i = 0; i < insts.size(); ++i)
                    {
                        blockers |= step(st, insts[i], back_edge && i + 1u == insts.size());
                        if (blockers != 0u && !per_thread) return blockers;
                    }
                    for (const auto& succ : {prog_.blocks[b].fallthrough_block, prog_.blocks[b].branch_target_block})
                    {
                        if (!succ) continue;
                        const auto it = index_of.find(*succ);
                        if (it == index_of.end()) continue;
                        const State merged{in[it->second].mask | st.mask, in[it->second].varied | st.varied,
                                           in[it->second].lane | st.lane, in[it->second].loose | st.loose,
                                           in[it->second].vvar | st.vvar,
                                           in[it->second].exec_written || st.exec_written};
                        if (merged != in[it->second])
                        {
                            in[it->second] = merged;
                            if (!queued[it->second])
                            {
                                queued[it->second] = true;
                                work.push_back(it->second);
                            }
                        }
                    }
                }
                return blockers;
            }

            static bool perThreadDisabled() noexcept
            {
                const char* v = std::getenv("AME_SHADER_PER_THREAD");
                return v != nullptr && v[0] == '0';
            }

            static bool writesExec(const ir::Instruction& ins) noexcept
            {
                using Op = ir::OpKind;
                return ins.dst.isExec() || ins.sdst.isExec() || (ins.op >= Op::s_and_saveexec && ins.op <= Op::s_orn1_saveexec) ||
                       ins.op == Op::s_andn2_wrexec || ins.op == Op::s_andn1_wrexec || ins.op == Op::s_wqm ||
                       ((ins.op == Op::v_cmp || ins.op == Op::v_cmp_class) && ins.updates_exec);
            }

            // Steps of a wave reduction as the compiler lowers WaveActiveSum / BitOr / Min / ...: a register combined
            // with a lane permutation of itself (`v_or_b32 v1, v1, v1 dpp`), and `v_permlanex16_b32 v2, v1` feeding
            // the same combine in the next instruction. The lanes they pull in hold the reduction's identity when
            // they are not running, so for a lane alone in its wave each step leaves the register as it is.
            void findWaveReductions()
            {
                using Op = ir::OpKind;
                using K = ir::ValueRef::Kind;
                for (const auto& bb : prog_.blocks)
                {
                    for (size_t i = 0; i < bb.insts.size(); ++i)
                    {
                        const auto& ins = bb.insts[i];
                        if ((ins.has_dpp16 || ins.has_dpp8) && ins.src_count == 2u && ins.dst.type == K::vgpr &&
                            ins.src[0].type == K::vgpr && ins.src[1].type == K::vgpr && ins.src[0].reg == ins.dst.reg &&
                            ins.src[1].reg == ins.dst.reg && !ins.has_sdwa)
                        {
                            reduction_steps_.insert(&ins);
                            continue;
                        }
                        if ((ins.op != Op::v_permlanex16_b32 && ins.op != Op::v_permlane16_b32) || i + 1u >= bb.insts.size() ||
                            ins.dst.type != K::vgpr || ins.src[0].type != K::vgpr)
                        {
                            continue;
                        }
                        const auto& next = bb.insts[i + 1u];
                        const uint32_t acc = ins.src[0].reg;
                        const uint32_t tmp = ins.dst.reg;
                        if (next.src_count == 2u && next.dst.type == K::vgpr && next.dst.reg == acc && tmp != acc &&
                            !next.has_dpp16 && !next.has_dpp8 && !next.has_sdwa && next.src[0].type == K::vgpr &&
                            next.src[1].type == K::vgpr &&
                            ((next.src[0].reg == tmp && next.src[1].reg == acc) ||
                             (next.src[0].reg == acc && next.src[1].reg == tmp)))
                        {
                            reduction_steps_.insert(&ins);
                            reduction_steps_.insert(&next);
                        }
                    }
                }
            }

            // Per-thread programs branch on the thread's own EXEC bit, so past an EXEC-skip branch the bit is set until
            // EXEC is next written. Collects the instructions that always run with it set (exec_true_): their
            // results need no EXEC select and their memory accesses no guard. A forward must-analysis.
            void findExecTrue()
            {
                using Op = ir::OpKind;
                struct State
                {
                    bool exec{true};     // the thread's EXEC bit is set
                    bool scc_exec{true}; // SCC is "EXEC != 0"
                    bool reached{false};
                };
                const size_t n = prog_.blocks.size();
                if (n == 0u) return;
                std::unordered_map<uint32_t, size_t> index_of;
                for (size_t b = 0; b < n; ++b) index_of.emplace(prog_.blocks[b].id, b);
                auto step = [](State& st, const ir::Instruction& ins) {
                    const bool saveexec = (ins.op >= Op::s_and_saveexec && ins.op <= Op::s_orn1_saveexec) ||
                                          ins.op == Op::s_andn2_wrexec || ins.op == Op::s_andn1_wrexec;
                    const bool salu = ins.op >= Op::s_mov && ins.op <= Op::s_bfm_b64;
                    if (writesExec(ins))
                    {
                        st.exec = false;
                        // SALU logic sets SCC to "result != 0"; s_mov and v_cmpx leave it.
                        st.scc_exec = saveexec || (ins.dst.isExec() && ins.op >= Op::s_and && ins.op <= Op::s_xnor);
                    }
                    else if ((salu && !keepsScc(ins.op)) || ins.dst.type == ir::ValueRef::Kind::scc ||
                             ins.sdst.type == ir::ValueRef::Kind::scc)
                    {
                        st.scc_exec = false;
                    }
                };
                std::vector<State> in(n);
                in[0] = State{!hasComputeDispatchLimits(), false, true};
                std::vector<size_t> work{0u};
                auto flow = [&](const std::optional<uint32_t>& succ, State st) {
                    if (!succ) return;
                    const auto it = index_of.find(*succ);
                    if (it == index_of.end()) return;
                    State& dst = in[it->second];
                    const State merged = dst.reached ? State{dst.exec && st.exec, dst.scc_exec && st.scc_exec, true}
                                                     : State{st.exec, st.scc_exec, true};
                    if (merged.exec != dst.exec || merged.scc_exec != dst.scc_exec || !dst.reached)
                    {
                        dst = merged;
                        work.push_back(it->second);
                    }
                };
                while (!work.empty())
                {
                    const size_t b = work.back();
                    work.pop_back();
                    State st = in[b];
                    const auto& bb = prog_.blocks[b];
                    for (const auto& ins : bb.insts) step(st, ins);
                    State taken = st;
                    State fall = st;
                    if (!bb.insts.empty())
                    {
                        switch (bb.insts.back().op)
                        {
                        case Op::cbranch_execz:
                            taken.exec = false;
                            fall.exec = true;
                            break;
                        case Op::cbranch_execnz:
                            taken.exec = true;
                            fall.exec = false;
                            break;
                        case Op::cbranch_scc1:
                            if (st.scc_exec)
                            {
                                taken.exec = true;
                                fall.exec = false;
                            }
                            break;
                        case Op::cbranch_scc0:
                            if (st.scc_exec)
                            {
                                taken.exec = false;
                                fall.exec = true;
                            }
                            break;
                        default:
                            break;
                        }
                    }
                    flow(bb.branch_target_block, taken);
                    flow(bb.fallthrough_block, fall);
                }
                for (size_t b = 0; b < n; ++b)
                {
                    if (!in[b].reached) continue;
                    State st = in[b];
                    for (const auto& ins : prog_.blocks[b].insts)
                    {
                        if (st.exec) exec_true_.insert(&ins);
                        step(st, ins);
                    }
                }
            }

            // Removes `if (true)` selections whose merge block has no other predecessor: the EXEC guards of
            // instructions that run with EXEC known set.
            void foldTrueSelections()
            {
                struct Inst
                {
                    size_t at;
                    uint16_t op;
                    uint16_t wc;
                };
                std::vector<Inst> insts;
                for (size_t i = 0; i < body_.size();)
                {
                    const uint16_t wc = static_cast<uint16_t>(body_[i] >> 16);
                    insts.push_back({i, static_cast<uint16_t>(body_[i] & 0xFFFFu), wc});
                    i += std::max<uint16_t>(wc, 1u);
                }
                std::unordered_map<uint32_t, uint32_t> refs;
                std::unordered_map<uint32_t, size_t> label_at;
                for (size_t k = 0; k < insts.size(); ++k)
                {
                    const uint32_t* w = &body_[insts[k].at];
                    switch (insts[k].op)
                    {
                    case spv::OpLabel:
                        label_at[w[1]] = k;
                        break;
                    case spv::OpBranch:
                    case spv::OpSelectionMerge:
                        ++refs[w[1]];
                        break;
                    case spv::OpLoopMerge:
                        ++refs[w[1]];
                        ++refs[w[2]];
                        break;
                    case spv::OpBranchConditional:
                        ++refs[w[2]];
                        ++refs[w[3]];
                        break;
                    case spv::OpSwitch:
                        ++refs[w[2]];
                        for (uint32_t o = 4; o < insts[k].wc; o += 2u) ++refs[w[o]];
                        break;
                    case spv::OpPhi:
                        for (uint32_t o = 4; o < insts[k].wc; o += 2u) refs[w[o]] += 2u; // never folded
                        break;
                    default:
                        break;
                    }
                }
                std::vector<bool> dead(insts.size(), false);
                bool any = false;
                for (size_t k = 0; k + 2u < insts.size(); ++k)
                {
                    if (insts[k].op != spv::OpSelectionMerge || insts[k + 1u].op != spv::OpBranchConditional ||
                        insts[k + 1u].wc != 4u || insts[k + 2u].op != spv::OpLabel)
                    {
                        continue;
                    }
                    const uint32_t merge = body_[insts[k].at + 1u];
                    const uint32_t* br = &body_[insts[k + 1u].at];
                    const uint32_t then_lbl = body_[insts[k + 2u].at + 1u];
                    if (br[1] != const_true_ || br[2] != then_lbl || br[3] != merge || refs[then_lbl] != 1u ||
                        refs[merge] != 3u)
                    {
                        continue;
                    }
                    const auto it = label_at.find(merge);
                    if (it == label_at.end() || it->second == 0u) continue;
                    const size_t m = it->second;
                    if (insts[m - 1u].op != spv::OpBranch || body_[insts[m - 1u].at + 1u] != merge) continue;
                    dead[k] = dead[k + 1u] = dead[k + 2u] = dead[m - 1u] = dead[m] = true;
                    any = true;
                }
                if (!any) return;
                std::vector<uint32_t> out;
                out.reserve(body_.size());
                for (size_t k = 0; k < insts.size(); ++k)
                {
                    if (dead[k]) continue;
                    out.insert(out.end(), body_.begin() + static_cast<std::ptrdiff_t>(insts[k].at),
                               body_.begin() + static_cast<std::ptrdiff_t>(insts[k].at + insts[k].wc));
                }
                body_ = std::move(out);
            }

            // SGPRs only differ between the banks where a waterfall made them per lane (and SCC where it was computed
            // from those). Scalar ALU and SMEM instructions that touch neither those nor lane masks are emitted for bank
            // 0 only and their results copied to bank 1.
            static bool isScalarOp(ir::OpKind o) noexcept
            {
                return (o >= ir::OpKind::s_mov && o <= ir::OpKind::s_bfm_b64) || o == ir::OpKind::s_getpc_b64 ||
                       o == ir::OpKind::s_load || o == ir::OpKind::s_buffer_load;
            }

            static bool keepsScc(ir::OpKind o) noexcept
            {
                using Op = ir::OpKind;
                switch (o)
                {
                case Op::s_mov: case Op::s_mov_b64: case Op::s_cmov: case Op::s_cselect: case Op::s_brev:
                case Op::s_mul_i32: case Op::s_mul_hi_u32: case Op::s_mul_hi_i32: case Op::s_bfm_b32: case Op::s_bfm_b64:
                case Op::s_sext_i32_i8: case Op::s_sext_i32_i16: case Op::s_ff1_i32_b32: case Op::s_flbit_i32_b32:
                case Op::s_ff1_i32_b64: case Op::s_bitset0_b32: case Op::s_bitset1_b32: case Op::s_getpc_b64:
                case Op::s_load: case Op::s_buffer_load:
                    return true;
                default:
                    return false;
                }
            }

            // SGPRs a scalar instruction writes.
            static std::pair<uint32_t, uint32_t> scalarWrites(const ir::Instruction& ins) noexcept
            {
                if (ins.op == ir::OpKind::s_load || ins.op == ir::OpKind::s_buffer_load)
                {
                    return {ins.sdata, ins.data_dwords};
                }
                if (ins.dst.type != ir::ValueRef::Kind::sgpr)
                {
                    return {0u, 0u};
                }
                const bool wide = ins.op == ir::OpKind::s_mov_b64 || ins.op == ir::OpKind::s_getpc_b64 ||
                                  ins.op == ir::OpKind::s_lshl_b64 || ins.op == ir::OpKind::s_lshr_b64 ||
                                  ins.op == ir::OpKind::s_bfm_b64;
                return {ins.dst.reg, std::max<uint32_t>(ins.dst.dwords, wide ? 2u : 1u)};
            }

            bool needsSgprMask(uint32_t reg) const noexcept
            {
                return reg < mask_read_sgprs_.size() && mask_read_sgprs_[reg];
            }

            // SGPRs whose lane-mask view (s_mask_) can reach a mask consumer: v_cndmask / carry-in selectors and
            // EXEC / VCC writes, through the SALU logic that copies mask views. Only those SGPRs allocate and
            // maintain s_mask_ variables, avoiding dead bit-extract refreshes on integer SGPRs.
            //
            // On native (non-dual) targets s_regs_ already holds all lane bits, so s_mask_[r] is purely an
            // optimization: we drop it for SGPRs heavily written by integer ALU/SMEM where eager refresh costs more
            // than lazy bit extraction at readMask() sites.
            void findMaskReadSgprs()
            {
                using Op = ir::OpKind;
                mask_read_sgprs_.assign(128u, false);
                auto is_mask_logic = [](Op op) {
                    return op == Op::s_mov || op == Op::s_mov_b64 || op == Op::s_cmov || op == Op::s_cselect ||
                           op == Op::s_not || (op >= Op::s_and && op <= Op::s_xnor);
                };
                auto is_full_mask = [&](const ir::Instruction& ins) {
                    if (ins.op == Op::s_mov) return opts_.wave32;
                    if (ins.op == Op::s_mov_b64) return true;
                    return opts_.wave32 || ins.dst.dwords >= 2u;
                };
                auto is_saveexec_or_wrexec = [](Op op) {
                    return (op >= Op::s_and_saveexec && op <= Op::s_orn1_saveexec) ||
                           op == Op::s_andn2_wrexec || op == Op::s_andn1_wrexec;
                };
                auto add = [&](const ir::ValueRef& r, bool& changed) {
                    if (r.type != ir::ValueRef::Kind::sgpr || r.reg >= 128u) return;
                    if (!mask_read_sgprs_[r.reg])
                    {
                        mask_read_sgprs_[r.reg] = true;
                        changed = true;
                    }
                    // On dual-bank wave64, keep the conservative 2-dword pair coverage if a wide ref appears.
                    if (dual_ && !opts_.wave32 && r.reg + 1u < 128u && !mask_read_sgprs_[r.reg + 1u])
                    {
                        mask_read_sgprs_[r.reg + 1u] = true;
                        changed = true;
                    }
                };
                auto is_marked = [&](const ir::ValueRef& r) {
                    return r.type == ir::ValueRef::Kind::sgpr && r.reg < 128u && mask_read_sgprs_[r.reg];
                };

                for (bool changed = true; changed;)
                {
                    changed = false;
                    for (const auto& bb : prog_.blocks)
                    {
                        for (const auto& ins : bb.insts)
                        {
                            const bool selector = ins.op == Op::v_cndmask || ins.op == Op::v_add_co_ci_u32 ||
                                                  ins.op == Op::v_sub_co_ci_u32 || ins.op == Op::v_subrev_co_ci_u32;
                            if (selector && ins.src_count > 2u)
                            {
                                add(ins.src[2], changed);
                                continue;
                            }
                            if (is_saveexec_or_wrexec(ins.op) && ins.src_count > 0u)
                            {
                                add(ins.src[0], changed);
                                continue;
                            }
                            if (is_mask_logic(ins.op) && is_full_mask(ins) &&
                                (ins.dst.isMaskSpecial() || is_marked(ins.dst)))
                            {
                                for (uint8_t i = 0; i < ins.src_count; ++i) add(ins.src[i], changed);
                                if (ins.op == Op::s_cmov) add(ins.dst, changed);
                            }
                        }
                    }
                }

                if (dual_) return;

                // Profitability filter on native targets where s_regs_ already holds the full wave mask:
                // compare eager s_mask_ maintenance cost against lazy maskBitFromWords() at readMask() sites.
                std::array<uint32_t, 128> bool_w{};
                std::array<uint32_t, 128> bitop_w{};
                std::array<uint32_t, 128> refresh_w{};
                for (const auto& bb : prog_.blocks)
                {
                    for (const auto& ins : bb.insts)
                    {
                        if (ins.sdst.type == ir::ValueRef::Kind::sgpr && ins.sdst.reg < 128u)
                        {
                            ++bool_w[ins.sdst.reg];
                        }
                        if (is_saveexec_or_wrexec(ins.op))
                        {
                            if (ins.dst.type == ir::ValueRef::Kind::sgpr && ins.dst.reg < 128u)
                            {
                                ++bool_w[ins.dst.reg];
                            }
                            continue;
                        }
                        if (is_mask_logic(ins.op) && is_full_mask(ins) &&
                            ins.dst.type == ir::ValueRef::Kind::sgpr && ins.dst.reg < 128u)
                        {
                            const bool mov_imm = (ins.op == Op::s_mov || ins.op == Op::s_mov_b64) &&
                                                 !(ins.src[0].isMaskSpecial() ||
                                                   ins.src[0].type == ir::ValueRef::Kind::sgpr);
                            if (mov_imm)
                            {
                                ++refresh_w[ins.dst.reg];
                            }
                            else
                            {
                                ++bitop_w[ins.dst.reg];
                                for (uint8_t i = 0; i < ins.src_count; ++i)
                                {
                                    if (ins.src[i].isMaskSpecial())
                                    {
                                        ++bool_w[ins.dst.reg];
                                        break;
                                    }
                                }
                            }
                            continue;
                        }
                        const auto [first, count] =
                            (ins.op == Op::v_readfirstlane_b32 || ins.op == Op::v_readlane_b32)
                                ? std::pair<uint32_t, uint32_t>{ins.dst.reg, 1u}
                                : scalarWrites(ins);
                        for (uint32_t r = first; r < first + count && r < 128u; ++r)
                        {
                            ++refresh_w[r];
                            if (!opts_.wave32 && r > 0u) ++refresh_w[r - 1u];
                        }
                    }
                }

                const uint32_t extract_cost = opts_.wave32 ? 3u : 6u;
                for (bool changed = true; changed;)
                {
                    changed = false;
                    std::array<uint32_t, 128> mask_r{};
                    for (const auto& bb : prog_.blocks)
                    {
                        for (const auto& ins : bb.insts)
                        {
                            const bool selector = ins.op == Op::v_cndmask || ins.op == Op::v_add_co_ci_u32 ||
                                                  ins.op == Op::v_sub_co_ci_u32 || ins.op == Op::v_subrev_co_ci_u32;
                            if (selector && ins.src_count > 2u && ins.src[2].type == ir::ValueRef::Kind::sgpr &&
                                ins.src[2].reg < 128u)
                            {
                                ++mask_r[ins.src[2].reg];
                                continue;
                            }
                            if (is_saveexec_or_wrexec(ins.op) && ins.src_count > 0u &&
                                ins.src[0].type == ir::ValueRef::Kind::sgpr && ins.src[0].reg < 128u)
                            {
                                ++mask_r[ins.src[0].reg];
                                continue;
                            }
                            if (is_mask_logic(ins.op) && is_full_mask(ins) &&
                                (ins.dst.isMaskSpecial() || is_marked(ins.dst)))
                            {
                                for (uint8_t i = 0; i < ins.src_count; ++i)
                                {
                                    if (ins.src[i].type == ir::ValueRef::Kind::sgpr && ins.src[i].reg < 128u)
                                    {
                                        ++mask_r[ins.src[i].reg];
                                    }
                                }
                                if (ins.op == Op::s_cmov && ins.dst.type == ir::ValueRef::Kind::sgpr &&
                                    ins.dst.reg < 128u)
                                {
                                    ++mask_r[ins.dst.reg];
                                }
                            }
                        }
                    }

                    for (uint32_t r = 0; r < 128u; ++r)
                    {
                        if (!mask_read_sgprs_[r]) continue;
                        const uint64_t keep_cost =
                            static_cast<uint64_t>(refresh_w[r]) * (extract_cost + 1u) +
                            static_cast<uint64_t>(bitop_w[r]) * 2u;
                        const uint64_t drop_cost =
                            static_cast<uint64_t>(mask_r[r]) * extract_cost +
                            static_cast<uint64_t>(bool_w[r]) * 3u;
                        if (mask_r[r] == 0u || keep_cost > drop_cost)
                        {
                            mask_read_sgprs_[r] = false;
                            changed = true;
                        }
                    }
                }
            }

            // Per-lane SGPRs: waterfall heads and what scalar code derives from them (flow-insensitive).
            void findLaneVaryingSgprs()
            {
                lane_sgprs_.assign(128u, false);
                auto tainted = [&](const ir::ValueRef& r) {
                    if (r.type == ir::ValueRef::Kind::scc) return lane_scc_;
                    if (r.type != ir::ValueRef::Kind::sgpr) return false;
                    for (uint32_t d = 0; d < std::max<uint32_t>(1u, r.dwords); ++d)
                    {
                        if (r.reg + d < lane_sgprs_.size() && lane_sgprs_[r.reg + d]) return true;
                    }
                    return false;
                };
                for (bool changed = true; changed;)
                {
                    changed = false;
                    for (const auto& bb : prog_.blocks)
                    {
                        for (const auto& ins : bb.insts)
                        {
                            bool lane = ins.op == ir::OpKind::v_readfirstlane_b32 &&
                                        plan_.isWaterfallReadfirstlane(ins.source_offset);
                            if (!lane && isScalarOp(ins.op))
                            {
                                for (uint8_t i = 0; i < ins.src_count; ++i) lane = lane || tainted(ins.src[i]);
                                if (ins.op == ir::OpKind::s_load || ins.op == ir::OpKind::s_buffer_load)
                                {
                                    lane = lane || tainted(ir::ValueRef::makeSgpr(ins.sbase, 2u));
                                }
                                if (lane && !keepsScc(ins.op) && !lane_scc_)
                                {
                                    lane_scc_ = true;
                                    changed = true;
                                }
                            }
                            if (!lane) continue;
                            const auto [first, count] = ins.op == ir::OpKind::v_readfirstlane_b32
                                                            ? std::pair<uint32_t, uint32_t>{ins.dst.reg, 1u}
                                                            : scalarWrites(ins);
                            for (uint32_t r = first; r < first + count && r < lane_sgprs_.size(); ++r)
                            {
                                if (!lane_sgprs_[r])
                                {
                                    lane_sgprs_[r] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }

            bool bankUniform(const ir::Instruction& ins) const
            {
                if (!isScalarOp(ins.op) || lane_scc_ ||
                    (ins.op >= ir::OpKind::s_and_saveexec && ins.op <= ir::OpKind::s_orn1_saveexec) ||
                    ins.op == ir::OpKind::s_andn2_wrexec || ins.op == ir::OpKind::s_andn1_wrexec)
                {
                    return false;
                }
                auto varies = [&](const ir::ValueRef& r) {
                    if (r.isMaskSpecial() || r.type == ir::ValueRef::Kind::vccz ||
                        r.type == ir::ValueRef::Kind::execz)
                    {
                        return true;
                    }
                    if (r.type != ir::ValueRef::Kind::sgpr) return false;
                    for (uint32_t d = 0; d < std::max<uint32_t>(1u, r.dwords); ++d)
                    {
                        if (r.reg + d < lane_sgprs_.size() && lane_sgprs_[r.reg + d]) return true;
                    }
                    return false;
                };
                if (varies(ins.dst)) return false;
                for (uint8_t i = 0; i < ins.src_count; ++i)
                {
                    if (varies(ins.src[i])) return false;
                }
                if ((ins.op == ir::OpKind::s_load || ins.op == ir::OpKind::s_buffer_load) &&
                    varies(ir::ValueRef::makeSgpr(ins.sbase, 2u)))
                {
                    return false;
                }
                const auto [first, count] = scalarWrites(ins);
                for (uint32_t r = first; r < first + count; ++r)
                {
                    if (r < lane_sgprs_.size() && lane_sgprs_[r]) return false;
                }
                return true;
            }

            // After a bank-0-only scalar instruction: bank 1 takes its SGPRs (and their lane-mask views), SCC, M0.
            void copyScalarResults(const ir::Instruction& ins)
            {
                const auto [first, count] = scalarWrites(ins);
                const uint32_t end = std::min<uint32_t>(first + count, num_sgprs_);
                for (uint32_t r = first; r < end; ++r)
                {
                    emitStore(other_.s[r], emitLoad(ty_u32_, s_regs_[r]));
                }
                if (!keepsScc(ins.op))
                {
                    emitStore(other_.scc, emitLoad(ty_bool_, scc_var_));
                }
                if (ins.dst.type == ir::ValueRef::Kind::m0)
                {
                    emitStore(other_.m0, emitLoad(ty_u32_, m0_var_));
                }
                selectBank(1u);
                for (uint32_t r = first; r < end; ++r)
                {
                    refreshSgprMask(r);
                }
                selectBank(0u);
            }

            // A guest wave64 is one 32-wide subgroup whose invocation i carries lanes i (bank 0) and i + 32 (bank 1).
            // Each instruction is emitted once per bank against that bank's registers. Values one bank needs from
            // the other (the other half of a mask, a lane read across halves) are read in a prefix placed before
            // both passes, so they are the instruction's inputs; results each bank computes for its own half (a mask
            // SGPR word, SCC from a wave-wide any) are copied across after both passes.
            uint32_t dualGuestInvocations() const noexcept
            {
                return std::max<uint32_t>(1u, opts_.workgroup_size[0]) * std::max<uint32_t>(1u, opts_.workgroup_size[1]) *
                       std::max<uint32_t>(1u, opts_.workgroup_size[2]);
            }

            uint32_t dualHostInvocations() const noexcept { return ((dualGuestInvocations() + 63u) / 64u) * 32u; }

            uint32_t emitBankLane() { return emitLoad(ty_u32_, dual_lane_var_); }

            // Flat thread id of this bank's lane within the guest workgroup: wave * 64 + bank * 32 + lane.
            uint32_t emitGuestThreadId()
            {
                const uint32_t wave = emitLoad(ty_u32_, dual_wave_var_);
                uint32_t t = emitBinop(spv::OpBitwiseOr, ty_u32_,
                                        emitBinop(spv::OpShiftLeftLogical, ty_u32_, wave, constU32(6u)), emitBankLane());
                if (bank_ != 0u)
                {
                    t = emitBinop(spv::OpBitwiseOr, ty_u32_, t, constU32(32u));
                }
                return t;
            }

            void allocBankRegisters()
            {
                auto var = [&](uint32_t ptr_ty, uint32_t init) {
                    const uint32_t id = allocId();
                    pushInst(func_vars_, spv::OpVariable, {ptr_ty, id, spv::StorageClassFunction, init});
                    return id;
                };
                const uint32_t c0 = constU32(0u);
                other_.v.resize(num_vgprs_);
                other_.pending_vgpr_orig.assign(num_vgprs_, 0u);
                other_.pending_vgpr_list.clear();
                for (auto& id : other_.v)
                {
                    id = var(ty_ptr_fn_u32_, c0);
                }
                other_.s.resize(num_sgprs_);
                other_.smask.assign(num_sgprs_, 0u);
                for (uint32_t i = 0; i < num_sgprs_; ++i)
                {
                    other_.s[i] = var(ty_ptr_fn_u32_, c0);
                    if (needsSgprMask(i))
                    {
                        other_.smask[i] = var(ty_ptr_fn_bool_, const_false_);
                    }
                }
                other_.vcc = var(ty_ptr_fn_bool_, const_false_);
                other_.exec = var(ty_ptr_fn_bool_, const_true_);
                other_.scc = var(ty_ptr_fn_bool_, const_false_);
                other_.m0 = var(ty_ptr_fn_u32_, c0);
            }

            void selectBank(uint32_t bank)
            {
                if (bank == bank_)
                {
                    return;
                }
                std::swap(v_regs_, other_.v);
                std::swap(pending_vgpr_orig_, other_.pending_vgpr_orig);
                std::swap(pending_vgpr_list_, other_.pending_vgpr_list);
                std::swap(s_regs_, other_.s);
                std::swap(s_mask_, other_.smask);
                std::swap(vcc_var_, other_.vcc);
                std::swap(exec_var_, other_.exec);
                std::swap(scc_var_, other_.scc);
                std::swap(m0_var_, other_.m0);
                bank_ = bank;
            }

            // Evaluates `fn` against the other bank's registers: in the instruction prefix while a bank pass is
            // being emitted, otherwise in place.
            template <typename Fn>
            uint32_t otherBankValue(Fn&& fn)
            {
                const uint32_t here = bank_;
                if (in_bank_pass_)
                {
                    std::swap(body_, bank_prefix_);
                }
                selectBank(here ^ 1u);
                const uint32_t v = fn();
                selectBank(here);
                if (in_bank_pass_)
                {
                    std::swap(body_, bank_prefix_);
                }
                return v;
            }

            // Word w of the wave's EXEC or VCC mask.
            uint32_t waveMaskWord(bool vcc, uint32_t w)
            {
                auto own = [&] {
                    return emitBallotWord(emitLoad(ty_bool_, vcc ? vcc_var_ : exec_var_), dual_ ? 0u : w);
                };
                if (!dual_ || w == bank_)
                {
                    return own();
                }
                return otherBankValue(own);
            }

            // EXEC / VCC != 0 over the whole wave.
            uint32_t waveAnyMask(bool vcc)
            {
                auto own = [&] { return emitAny(emitLoad(ty_bool_, vcc ? vcc_var_ : exec_var_)); };
                const uint32_t mine = own();
                if (!dual_)
                {
                    return mine;
                }
                return emitBinop(spv::OpLogicalOr, ty_bool_, mine, otherBankValue(own));
            }

            // SCC = any lane of `b` set, over the whole wave.
            void storeSccAny(uint32_t b)
            {
                emitStore(scc_var_, emitAny(b));
                if (dual_)
                {
                    merge_scc_ = true;
                }
            }

            // v_readlane / v_readfirstlane of a uniform lane; `own` / `other` are the source in this / the other bank.
            uint32_t readWaveLane(uint32_t own, uint32_t other, uint32_t lane)
            {
                if (!dual_)
                {
                    return emitBroadcast(own, lane);
                }
                const uint32_t in_own = emitBinop(spv::OpIEqual, ty_bool_,
                                                   emitBinop(spv::OpShiftRightLogical, ty_u32_, lane, constU32(5u)),
                                                   constU32(bank_));
                return emitBroadcast(emitSelect(ty_u32_, in_own, own, other),
                                      emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(31u)));
            }

            void emitBankMerges()
            {
                for (const auto& [reg, from] : bank_merges_)
                {
                    const uint32_t src = (from == bank_) ? s_regs_[reg] : other_.s[reg];
                    const uint32_t dst = (from == bank_) ? other_.s[reg] : s_regs_[reg];
                    emitStore(dst, emitLoad(ty_u32_, src));
                }
                if (merge_scc_)
                {
                    const uint32_t any = emitBinop(spv::OpLogicalOr, ty_bool_, emitLoad(ty_bool_, scc_var_),
                                                    emitLoad(ty_bool_, other_.scc));
                    emitStore(scc_var_, any);
                    emitStore(other_.scc, any);
                }
                bank_merges_.clear();
                merge_scc_ = false;
            }

            // Per-lane bit of a wave mask held as (lo, hi) dwords.
            uint32_t maskBitFromWords(uint32_t lo, uint32_t hi)
            {
                if (thread_)
                {
                    return emitBinop(spv::OpINotEqual, ty_bool_, emitBinop(spv::OpBitwiseAnd, ty_u32_, lo, constU32(1u)),
                                      constU32(0u));
                }
                if (dual_)
                {
                    const uint32_t word = (bank_ == 0u) ? lo : hi;
                    const uint32_t bit = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                                    emitBinop(spv::OpShiftRightLogical, ty_u32_, word, emitBankLane()),
                                                    constU32(1u));
                    return emitBinop(spv::OpINotEqual, ty_bool_, bit, constU32(0u));
                }
                const uint32_t lane = emitWaveLaneId();
                uint32_t word = lo;
                if (!opts_.wave32)
                {
                    const uint32_t is_hi = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, lane, constU32(32u));
                    word = emitSelect(ty_u32_, is_hi, hi, lo);
                }
                const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(31u));
                const uint32_t bit = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                                emitBinop(spv::OpShiftRightLogical, ty_u32_, word, sh), constU32(1u));
                return emitBinop(spv::OpINotEqual, ty_bool_, bit, constU32(0u));
            }

            // Recomputes the per-lane mask view of SGPR r (and of r-1, whose wave64 high dword is r).
            void refreshSgprMask(uint32_t r)
            {
                auto refresh = [&](uint32_t base) {
                    if (base >= num_sgprs_ || s_mask_[base] == 0u)
                    {
                        return;
                    }
                    const uint32_t lo = emitLoad(ty_u32_, s_regs_[base]);
                    const uint32_t hi = (!opts_.wave32 && base + 1u < num_sgprs_)
                                            ? emitLoad(ty_u32_, s_regs_[base + 1u])
                                            : constU32(0u);
                    emitStore(s_mask_[base], maskBitFromWords(lo, hi));
                };
                refresh(r);
                if (!opts_.wave32 && r > 0u)
                {
                    refresh(r - 1u);
                }
            }

            // Writes a full wave mask given as (lo, hi) dwords to an SGPR (pair) or to EXEC/VCC.
            void writeMaskWords(const ir::ValueRef& dst, uint32_t lo, uint32_t hi)
            {
                if (dst.type == ir::ValueRef::Kind::sgpr)
                {
                    emitStore(s_regs_[dst.reg], lo);
                    const bool pair = !opts_.wave32 && dst.dwords >= 2u && dst.reg + 1u < num_sgprs_;
                    if (pair)
                    {
                        emitStore(s_regs_[dst.reg + 1u], hi);
                    }
                    refreshSgprMask(pair ? dst.reg + 1u : dst.reg);
                }
                else if (dst.type == ir::ValueRef::Kind::exec_lo)
                {
                    emitStore(exec_var_, maskBitFromWords(lo, hi));
                }
                else if (dst.type == ir::ValueRef::Kind::vcc_lo)
                {
                    emitStore(vcc_var_, maskBitFromWords(lo, hi));
                }
            }

            uint32_t readMask(const ir::ValueRef& ref)
            {
                switch (ref.type)
                {
                case ir::ValueRef::Kind::exec_lo:
                    return emitLoad(ty_bool_, exec_var_);
                case ir::ValueRef::Kind::vcc_lo:
                    return emitLoad(ty_bool_, vcc_var_);
                case ir::ValueRef::Kind::sgpr:
                    if (s_mask_[ref.reg] != 0u)
                    {
                        return emitLoad(ty_bool_, s_mask_[ref.reg]);
                    }
                    return maskBitFromWords(readU32(ref), opts_.wave32 ? constU32(0u) : readU32Hi(ref));
                case ir::ValueRef::Kind::scc:
                    return emitLoad(ty_bool_, scc_var_);
                case ir::ValueRef::Kind::vccz:
                    return emitUnop(spv::OpLogicalNot, ty_bool_, waveAnyMask(true));
                case ir::ValueRef::Kind::execz:
                    return emitUnop(spv::OpLogicalNot, ty_bool_, waveAnyMask(false));
                case ir::ValueRef::Kind::imm_u32:
                    if (ref.imm == 0u || ref.imm == 0xFFFFFFFFu)
                    {
                        return (ref.imm != 0u) ? const_true_ : const_false_;
                    }
                    return maskBitFromWords(constU32(ref.imm), readU32Hi(ref));
                default:
                    return const_false_;
                }
            }

            void writeMaskDst(const ir::ValueRef& dst, uint32_t bval)
            {
                if (dst.type == ir::ValueRef::Kind::exec_lo)
                {
                    emitStore(exec_var_, bval);
                }
                else if (dst.type == ir::ValueRef::Kind::vcc_lo)
                {
                    emitStore(vcc_var_, bval);
                }
                else if (dst.type == ir::ValueRef::Kind::sgpr)
                {
                    // The SGPR(s) hold the wave mask bits; s_mask_ keeps the exact per-lane predicate.
                    if (dual_)
                    {
                        // Each bank has its own half of the mask; the other bank's copy gets it after both passes.
                        const uint32_t reg = dst.reg + bank_;
                        if (reg < num_sgprs_)
                        {
                            emitStore(s_regs_[reg], emitBallotWord(bval, 0u));
                            bank_merges_.push_back({reg, bank_});
                        }
                        if (s_mask_[dst.reg] != 0u)
                        {
                            emitStore(s_mask_[dst.reg], bval);
                        }
                        return;
                    }
                    emitStore(s_regs_[dst.reg], emitBallotWord(bval, 0u));
                    if (!opts_.wave32 && dst.reg + 1u < num_sgprs_)
                    {
                        emitStore(s_regs_[dst.reg + 1u], emitBallotWord(bval, 1u));
                    }
                    if (s_mask_[dst.reg] != 0u)
                    {
                        emitStore(s_mask_[dst.reg], bval);
                    }
                }
            }

            void writeSgprU32(const ir::ValueRef& dst, uint32_t val, uint32_t mask_override = 0)
            {
                if (dst.type == ir::ValueRef::Kind::sgpr)
                {
                    emitStore(s_regs_[dst.reg], val);
                    if (mask_override != 0)
                    {
                        if (s_mask_[dst.reg] != 0u)
                        {
                            emitStore(s_mask_[dst.reg], mask_override);
                        }
                    }
                    else
                    {
                        refreshSgprMask(dst.reg);
                    }
                }
                else if (dst.type == ir::ValueRef::Kind::exec_lo || dst.type == ir::ValueRef::Kind::vcc_lo)
                {
                    const uint32_t var = (dst.type == ir::ValueRef::Kind::exec_lo) ? exec_var_ : vcc_var_;
                    if (mask_override != 0)
                    {
                        emitStore(var, mask_override);
                    }
                    else if (dual_)
                    {
                        // A 32-bit write only replaces the low-half lanes, which are bank 0.
                        if (bank_ == 0u)
                        {
                            emitStore(var, maskBitFromWords(val, val));
                        }
                    }
                    else
                    {
                        // A 32-bit write only replaces the low-half lanes.
                        const uint32_t hi =
                            opts_.wave32 ? constU32(0u) : emitBallotWord(emitLoad(ty_bool_, var), 1u);
                        emitStore(var, maskBitFromWords(val, hi));
                    }
                }
                else if ((dst.type == ir::ValueRef::Kind::exec_hi || dst.type == ir::ValueRef::Kind::vcc_hi) &&
                         !opts_.wave32)
                {
                    const uint32_t var = (dst.type == ir::ValueRef::Kind::exec_hi) ? exec_var_ : vcc_var_;
                    if (dual_)
                    {
                        if (bank_ == 1u)
                        {
                            emitStore(var, maskBitFromWords(val, val));
                        }
                        return;
                    }
                    const uint32_t lo = emitBallotWord(emitLoad(ty_bool_, var), 0u);
                    emitStore(var, maskBitFromWords(lo, val));
                }
                else if (dst.type == ir::ValueRef::Kind::m0)
                {
                    emitStore(m0_var_, val);
                }
            }

            bool allowsDeferredVgprWrite(const ir::Instruction& ins) const noexcept
            {
                using Op = ir::OpKind;
                if (ins.has_dpp16 || ins.has_dpp8) return false;
                if (ins.dst.isExec() || ins.sdst.isExec()) return false;
                switch (ins.op)
                {
                case Op::nop:
                case Op::wait_vscnt:
                case Op::s_mov:
                case Op::s_mov_b64:
                case Op::s_cmov:
                case Op::s_cselect:
                case Op::s_not:
                case Op::s_abs_i32:
                case Op::s_brev:
                case Op::s_wqm:
                case Op::s_bcnt1_i32_b64:
                case Op::s_ff1_i32_b64:
                case Op::s_lshl_b64:
                case Op::s_lshr_b64:
                case Op::s_bfm_b64:
                case Op::s_getpc_b64:
                case Op::v_mbcnt_lo_u32_b32:
                case Op::v_mbcnt_hi_u32_b32:
                case Op::v_fma_mix_f32:
                case Op::v_fma_mixlo_f16:
                case Op::v_fma_mixhi_f16:
                    return true;
                case Op::v_cmp:
                case Op::v_cmp_class:
                    return !ins.updates_exec;
                default:
                    break;
                }
                if (ins.op >= Op::s_add_u32 && ins.op <= Op::s_xnor) return true;
                if (ins.op >= Op::s_lshl && ins.op <= Op::s_bitset1_b32) return true;
                if (ins.op >= Op::v_mov && ins.op <= Op::v_dot4c_i32_i8) return true;
                if (ins.op >= Op::v_add_u32 && ins.op <= Op::v_trig_preop_f64) return true;
                if (ins.op >= Op::v_cubeid_f32 && ins.op <= Op::v_ashrrev_i64) return true;
                return false;
            }

            void flushPendingVgprs()
            {
                if (pending_vgpr_list_.empty()) return;
                const uint32_t active = emitLoad(ty_bool_, exec_var_);
                for (const uint16_t idx : pending_vgpr_list_)
                {
                    const uint32_t cur = emitLoad(ty_u32_, v_regs_[idx]);
                    emitStore(v_regs_[idx], emitSelect(ty_u32_, active, cur, pending_vgpr_orig_[idx]));
                    pending_vgpr_orig_[idx] = 0u;
                }
                pending_vgpr_list_.clear();
            }

            void flushAllPendingVgprs()
            {
                flushPendingVgprs();
                if (dual_)
                {
                    const uint32_t cur_bank = bank_;
                    selectBank(cur_bank ^ 1u);
                    flushPendingVgprs();
                    selectBank(cur_bank);
                }
            }

            void writeVgprU32(uint16_t idx, uint32_t new_u32)
            {
                if (exec_known_ && dpp_write_en_ == 0u)
                {
                    emitStore(v_regs_[idx], new_u32);
                    return;
                }
                if (dpp_write_en_ == 0u && defer_vgpr_writes_)
                {
                    if (pending_vgpr_orig_[idx] == 0u)
                    {
                        pending_vgpr_orig_[idx] = emitLoad(ty_u32_, v_regs_[idx]);
                        pending_vgpr_list_.push_back(idx);
                    }
                    emitStore(v_regs_[idx], new_u32);
                    return;
                }
                const uint32_t old_val = emitLoad(ty_u32_, v_regs_[idx]);
                const uint32_t active = (dpp_write_en_ != 0u) ? dpp_write_en_ : emitLoad(ty_bool_, exec_var_);
                const uint32_t sel = emitSelect(ty_u32_, active, new_u32, old_val);
                emitStore(v_regs_[idx], sel);
            }

            uint32_t applySdwaSrc(uint32_t val, uint8_t sel, bool sext)
            {
                if (sel == 6u)
                {
                    return val;
                }
                if (sel <= 3u)
                {
                    const uint32_t shift = static_cast<uint32_t>(sel) * 8u;
                    uint32_t v = (shift == 0u) ? val
                                               : emitBinop(spv::OpShiftRightLogical, ty_u32_, val, constU32(shift));
                    if (sext)
                    {
                        const uint32_t c24 = constU32(24u);
                        v = emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, c24);
                        v = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, v, c24);
                    }
                    else
                    {
                        v = emitBinop(spv::OpBitwiseAnd, ty_u32_, v, constU32(0xFFu));
                    }
                    return v;
                }
                if (sel == 4u || sel == 5u)
                {
                    const uint32_t shift = static_cast<uint32_t>(sel - 4u) * 16u;
                    uint32_t v = (shift == 0u) ? val
                                               : emitBinop(spv::OpShiftRightLogical, ty_u32_, val, constU32(shift));
                    if (sext)
                    {
                        const uint32_t c16 = constU32(16u);
                        v = emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, c16);
                        v = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, v, c16);
                    }
                    else
                    {
                        v = emitBinop(spv::OpBitwiseAnd, ty_u32_, v, constU32(0xFFFFu));
                    }
                    return v;
                }
                return val;
            }

            uint32_t applySdwaDst(uint16_t dst_reg, uint32_t val, uint8_t dst_sel, uint8_t dst_unused)
            {
                if (dst_sel == 6u)
                {
                    return val;
                }
                const bool is_byte = (dst_sel <= 3u);
                const bool is_word = (dst_sel == 4u || dst_sel == 5u);
                if (!is_byte && !is_word)
                {
                    return val;
                }
                const uint32_t shift = is_byte ? (static_cast<uint32_t>(dst_sel) * 8u)
                                               : (static_cast<uint32_t>(dst_sel - 4u) * 16u);
                const uint32_t low_mask = is_byte ? 0xFFu : 0xFFFFu;

                if (dst_unused == 1u)
                {
                    // SEXT: sign-extend upper unused bits, zero-fill lower unused bits
                    const uint32_t sext_sh = constU32(is_byte ? 24u : 16u);
                    uint32_t s = emitBinop(spv::OpShiftLeftLogical, ty_u32_, val, sext_sh);
                    s = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, s, sext_sh);
                    if (shift != 0u)
                    {
                        s = emitBinop(spv::OpShiftLeftLogical, ty_u32_, s, constU32(shift));
                    }
                    return s;
                }

                uint32_t extracted = emitBinop(spv::OpBitwiseAnd, ty_u32_, val, constU32(low_mask));
                if (shift != 0u)
                {
                    extracted = emitBinop(spv::OpShiftLeftLogical, ty_u32_, extracted, constU32(shift));
                }

                if (dst_unused == 2u)
                {
                    // PRESERVE: merge into old VGPR register bits
                    const uint32_t old_val = emitLoad(ty_u32_, v_regs_[dst_reg]);
                    const uint32_t keep_mask = ~(low_mask << shift);
                    const uint32_t preserved = emitBinop(spv::OpBitwiseAnd, ty_u32_, old_val, constU32(keep_mask));
                    return emitBinop(spv::OpBitwiseOr, ty_u32_, preserved, extracted);
                }

                // dst_unused == 0: PAD (zero-fill unused bits)
                return extracted;
            }

            uint32_t readSrcU32(const ir::Instruction& ins, uint8_t idx)
            {
                uint32_t u = readU32(ins.src[idx]);
                if (ins.has_sdwa && idx < 2u)
                {
                    u = applySdwaSrc(u, ins.sdwa_src_sel[idx], ins.sdwa_src_sext[idx]);
                }
                return u;
            }

            uint32_t readSrcF32(const ir::Instruction& ins, uint8_t idx)
            {
                const auto& ref = ins.src[idx];
                uint32_t f = 0;
                if (ins.has_sdwa && idx < 2u && ins.sdwa_src_sel[idx] != 6u)
                {
                    uint32_t u = applySdwaSrc(readU32(ref), ins.sdwa_src_sel[idx], false);
                    f = bitcastU32ToF32(u);
                }
                else
                {
                    f = (ref.type == ir::ValueRef::Kind::imm_u32)
                            ? constF32(std::bit_cast<float>(ref.imm))
                            : bitcastU32ToF32(readU32(ref));
                }
                if (ref.abs)
                {
                    f = emitGlsl1(GLSLstd450FAbs, ty_f32_, f);
                }
                if (ref.neg)
                {
                    f = emitUnop(spv::OpFNegate, ty_f32_, f);
                }
                return f;
            }

            void writeVgprU32Inst(const ir::Instruction& ins, uint32_t new_u32)
            {
                if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                {
                    return;
                }
                uint32_t v = new_u32;
                if (ins.has_sdwa && ins.sdwa_dst_sel != 6u)
                {
                    v = applySdwaDst(ins.dst.reg, v, ins.sdwa_dst_sel, ins.sdwa_dst_unused);
                }
                writeVgprU32(ins.dst.reg, v);
            }

            uint32_t applyFloatOutMods(uint32_t fval, uint8_t omod, bool clamp)
            {
                if (omod == 1)
                {
                    fval = emitBinop(spv::OpFMul, ty_f32_, fval, constF32(2.0f));
                }
                else if (omod == 2)
                {
                    fval = emitBinop(spv::OpFMul, ty_f32_, fval, constF32(4.0f));
                }
                else if (omod == 3)
                {
                    fval = emitBinop(spv::OpFMul, ty_f32_, fval, constF32(0.5f));
                }
                if (clamp)
                {
                    fval = emitGlsl3(GLSLstd450FClamp, ty_f32_, fval, constF32(0.0f), constF32(1.0f));
                }
                return fval;
            }

            void writeVgprF32(const ir::Instruction& ins, uint32_t fval)
            {
                if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                {
                    return;
                }
                fval = applyFloatOutMods(fval, ins.omod, ins.clamp);
                writeVgprU32Inst(ins, bitcastF32ToU32(fval));
            }

            uint32_t emitMulLegacyF32(uint32_t a, uint32_t b)
            {
                const uint32_t zero = constF32(0.0f);
                const uint32_t a_eq0 = emitBinop(spv::OpFOrdEqual, ty_bool_, a, zero);
                const uint32_t b_eq0 = emitBinop(spv::OpFOrdEqual, ty_bool_, b, zero);
                const uint32_t either_zero = emitBinop(spv::OpLogicalOr, ty_bool_, a_eq0, b_eq0);
                const uint32_t prod = emitBinop(spv::OpFMul, ty_f32_, a, b);
                return emitSelect(ty_f32_, either_zero, zero, prod);
            }

            // packHalf2x16 rounds toward zero on RADV (v_cvt_pkrtz_f16_f32), which suits v_cvt_pkrtz; f16 ALU
            // results use emitPackF16Rne.
            uint32_t emitPackHalf2x16(uint32_t lo_f32, uint32_t hi_f32)
            {
                const uint32_t vec = allocId();
                pushInst(body_, spv::OpCompositeConstruct, {ty_vec2_f32_, vec, lo_f32, hi_f32});
                return emitGlsl1(GLSLstd450PackHalf2x16, ty_u32_, vec);
            }

            // Two f32 values rounded to nearest even f16 (OpFConvert), packed low / high: the rounding of every
            // GFX10.3 f16 ALU result and of v_cvt_f16_f32.
            uint32_t emitPackF16Rne(uint32_t lo_f32, uint32_t hi_f32)
            {
                const uint32_t t = tyF16();
                const uint32_t vec = allocId();
                pushInst(body_, spv::OpCompositeConstruct,
                          {ty_v2f16_, vec, emitUnop(spv::OpFConvert, t, lo_f32), emitUnop(spv::OpFConvert, t, hi_f32)});
                return emitUnop(spv::OpBitcast, ty_u32_, vec);
            }

            // fma of three f16 values held as f32 (exactly), rounded once in native f16; the result is returned as
            // f32 again (exact) for writeVop3pF16.
            uint32_t emitFmaF16OfF32(uint32_t a, uint32_t b, uint32_t c)
            {
                const uint32_t t = tyF16();
                const uint32_t r = emitGlsl3(GLSLstd450Fma, t, emitUnop(spv::OpFConvert, t, a),
                                              emitUnop(spv::OpFConvert, t, b), emitUnop(spv::OpFConvert, t, c));
                return emitUnop(spv::OpFConvert, ty_f32_, r);
            }

            // CLAMP on an f16 result is a non-IEEE output modifier: [0, 1], with NaN and -0 becoming +0.
            uint32_t clampF16Result(uint32_t f, uint32_t ty)
            {
                const uint32_t zero = (ty == ty_f32_) ? constF32(0.0f) : constF16(0u);
                const uint32_t one = (ty == ty_f32_) ? constF32(1.0f) : constF16(0x3C00u);
                const uint32_t is_nan = emitUnop(spv::OpIsNan, ty_bool_, f);
                const uint32_t c = emitGlsl3(GLSLstd450FClamp, ty, f, zero, one);
                const uint32_t to_zero =
                    emitBinop(spv::OpLogicalOr, ty_bool_, is_nan, emitBinop(spv::OpFOrdEqual, ty_bool_, c, zero));
                return emitSelect(ty, to_zero, zero, c);
            }

            std::pair<uint32_t, uint32_t> emitUnpackHalf2x16(uint32_t packed_u32)
            {
                const uint32_t vec = emitGlsl1(GLSLstd450UnpackHalf2x16, ty_vec2_f32_, packed_u32);
                const uint32_t lo = allocId();
                const uint32_t hi = allocId();
                pushInst(body_, spv::OpCompositeExtract, {ty_f32_, lo, vec, 0u});
                pushInst(body_, spv::OpCompositeExtract, {ty_f32_, hi, vec, 1u});
                return {lo, hi};
            }

            uint32_t readF16AsF32(const ir::Instruction& ins, uint8_t idx)
            {
                const auto& ref = ins.src[idx];
                uint32_t f = 0;
                if (ref.type == ir::ValueRef::Kind::imm_u32 && ref.is_inline_flt)
                {
                    // An f16 operand sees 1/(2*pi) as f16 0x3118, not the f32 constant.
                    f = constF32(ref.imm == 0x3E22F983u ? 0.1591796875f : std::bit_cast<float>(ref.imm));
                }
                else
                {
                    const uint32_t u = readSrcU32(ins, idx);
                    const auto [lo, hi] = emitUnpackHalf2x16(u);
                    f = (!ins.has_sdwa && (((ins.vop3_opsel >> idx) & 1u) != 0u)) ? hi : lo;
                }
                if (ref.abs)
                {
                    f = emitGlsl1(GLSLstd450FAbs, ty_f32_, f);
                }
                if (ref.neg)
                {
                    f = emitUnop(spv::OpFNegate, ty_f32_, f);
                }
                return f;
            }

            void writeVgprF16(const ir::Instruction& ins, uint32_t fval)
            {
                if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                {
                    return;
                }
                // OMOD is ignored while f16 output denormals are enabled (ISA 6.2.1; the MODE the title runs with,
                // verified on the Radeon).
                if (ins.clamp)
                {
                    fval = clampF16Result(fval, ty_f32_);
                }
                writeVgprHalf(ins, emitPackF16Rne(fval, constF32(0.0f)));
            }

            // A 16-bit VALU result replaces one half of the destination VGPR (op_sel[3] selects the high half) and
            // preserves the other, on GFX10.3 for VOP1/VOP2/VOP3 alike (rdna2_oracle verified); SDWA forms follow
            // dst_sel instead. `bits` must have its upper 16 bits clear.
            void writeVgprHalf(const ir::Instruction& ins, uint32_t bits)
            {
                if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                {
                    return;
                }
                if (ins.has_sdwa)
                {
                    writeVgprU32Inst(ins, bits);
                    return;
                }
                const uint32_t old_val = emitLoad(ty_u32_, v_regs_[ins.dst.reg]);
                if ((ins.vop3_opsel & 8u) != 0u)
                {
                    const uint32_t lo_keep = emitBinop(spv::OpBitwiseAnd, ty_u32_, old_val, constU32(0xFFFFu));
                    const uint32_t hi_new = emitBinop(spv::OpShiftLeftLogical, ty_u32_, bits, constU32(16u));
                    writeVgprU32(ins.dst.reg, emitBinop(spv::OpBitwiseOr, ty_u32_, lo_keep, hi_new));
                    return;
                }
                const uint32_t hi_keep = emitBinop(spv::OpBitwiseAnd, ty_u32_, old_val, constU32(0xFFFF0000u));
                writeVgprU32(ins.dst.reg, emitBinop(spv::OpBitwiseOr, ty_u32_, hi_keep, bits));
            }

            // Native f16 (Float16) values: the f16 transcendentals then map 1:1 onto the hardware instruction,
            // which is correctly rounded on GFX10.3. Types are declared on first use so modules without them are
            // unchanged.
            uint32_t tyF16()
            {
                if (ty_f16_ == 0u)
                {
                    requireCap(spv::CapabilityFloat16);
                    ty_f16_ = allocId();
                    ty_v2f16_ = allocId();
                    pushInst(types_consts_, spv::OpTypeFloat, {ty_f16_, 16u});
                    pushInst(types_consts_, spv::OpTypeVector, {ty_v2f16_, ty_f16_, 2u});
                }
                return ty_f16_;
            }

            uint32_t constF16(uint16_t bits)
            {
                if (const auto it = f16_consts_.find(bits); it != f16_consts_.end())
                {
                    return it->second;
                }
                const uint32_t ty = tyF16();
                const uint32_t id = allocId();
                pushInst(types_consts_, spv::OpConstant, {ty, id, bits});
                f16_consts_.emplace(bits, id);
                return id;
            }

            // Inline float constants arrive as f32 bits; a 16-bit operand sees the f16 constant of the same value
            // (1/(2*pi) rounds to 0x3118).
            static uint16_t inlineF32ToF16(uint32_t f32) noexcept
            {
                const uint32_t sign = (f32 >> 16) & 0x8000u;
                const int32_t exp = static_cast<int32_t>((f32 >> 23) & 0xFFu) - 127 + 15;
                const uint32_t mant = f32 & 0x7FFFFFu;
                if ((f32 & 0x7FFFFFFFu) == 0u || exp <= 0 || exp >= 31)
                {
                    return static_cast<uint16_t>(sign);
                }
                uint32_t h = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
                const uint32_t rem = mant & 0x1FFFu;
                if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u))
                {
                    ++h;
                }
                return static_cast<uint16_t>(sign | h);
            }

            // Raw 16 bits of a 16-bit integer source operand (op_sel picks the high half), in the low half of a u32.
            // An inline float constant supplies the low half of its f32 pattern here, unlike f16 operands.
            uint32_t readSrcB16(const ir::Instruction& ins, uint8_t idx)
            {
                const auto& ref = ins.src[idx];
                if (ref.type == ir::ValueRef::Kind::imm_u32)
                {
                    return constU32(ref.imm & 0xFFFFu);
                }
                uint32_t u = readSrcU32(ins, idx);
                if (!ins.has_sdwa && (((ins.vop3_opsel >> idx) & 1u) != 0u))
                {
                    u = emitBinop(spv::OpShiftRightLogical, ty_u32_, u, constU32(16u));
                }
                return emitBinop(spv::OpBitwiseAnd, ty_u32_, u, constU32(0xFFFFu));
            }

            // 16-bit integer source widened to 32 bits (zero- or sign-extended).
            uint32_t readSrcI16(const ir::Instruction& ins, uint8_t idx, bool is_signed)
            {
                const uint32_t b = readSrcB16(ins, idx);
                if (!is_signed)
                {
                    return b;
                }
                const uint32_t c16 = constU32(16u);
                return emitBinop(spv::OpShiftRightArithmetic, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, b, c16),
                                  c16);
            }

            uint32_t readSrcF16(const ir::Instruction& ins, uint8_t idx)
            {
                const auto& ref = ins.src[idx];
                uint32_t h = 0;
                if (ref.type == ir::ValueRef::Kind::imm_u32)
                {
                    h = constF16(static_cast<uint16_t>(ref.is_inline_flt ? inlineF32ToF16(ref.imm) : (ref.imm & 0xFFFFu)));
                }
                else
                {
                    const uint32_t u = readSrcU32(ins, idx);
                    tyF16();
                    const uint32_t pair = emitUnop(spv::OpBitcast, ty_v2f16_, u);
                    const uint32_t half = (!ins.has_sdwa && (((ins.vop3_opsel >> idx) & 1u) != 0u)) ? 1u : 0u;
                    h = extract(ty_f16_, pair, half);
                }
                if (ref.abs)
                {
                    h = emitGlsl1(GLSLstd450FAbs, ty_f16_, h);
                }
                if (ref.neg)
                {
                    h = emitUnop(spv::OpFNegate, ty_f16_, h);
                }
                return h;
            }

            // f16 value as 16 raw bits in the low half of a u32.
            uint32_t f16ToBits(uint32_t h)
            {
                const uint32_t pair = allocId();
                pushInst(body_, spv::OpCompositeConstruct, {ty_v2f16_, pair, h, constF16(0u)});
                return emitUnop(spv::OpBitcast, ty_u32_, pair);
            }

            void writeVgprF16Native(const ir::Instruction& ins, uint32_t h)
            {
                if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                {
                    return;
                }
                // OMOD is ignored for f16 results (see writeVgprF16).
                if (ins.clamp)
                {
                    h = clampF16Result(h, ty_f16_);
                }
                writeVgprHalf(ins, f16ToBits(h));
            }

            std::pair<uint32_t, uint32_t> readVop3pF16(const ir::Instruction& ins, uint8_t idx)
            {
                const auto& ref = ins.src[idx];
                uint32_t raw_lo = 0;
                uint32_t raw_hi = 0;
                if (ref.type == ir::ValueRef::Kind::imm_u32 && ref.is_inline_flt)
                {
                    raw_lo = constF32(std::bit_cast<float>(ref.imm));
                    raw_hi = constF32(0.0f);
                }
                else
                {
                    const auto [u_lo, u_hi] = emitUnpackHalf2x16(readU32(ref));
                    raw_lo = u_lo;
                    raw_hi = u_hi;
                }
                uint32_t lo = (((ins.vop3p_opsel >> idx) & 1u) != 0u) ? raw_hi : raw_lo;
                uint32_t hi = (((ins.vop3p_opsel_hi >> idx) & 1u) != 0u) ? raw_hi : raw_lo;
                if (((ins.vop3p_neg_lo >> idx) & 1u) != 0u)
                {
                    lo = emitUnop(spv::OpFNegate, ty_f32_, lo);
                }
                if (((ins.vop3p_neg_hi >> idx) & 1u) != 0u)
                {
                    hi = emitUnop(spv::OpFNegate, ty_f32_, hi);
                }
                return {lo, hi};
            }

            void writeVop3pF16(const ir::Instruction& ins, uint32_t lo_f32, uint32_t hi_f32)
            {
                if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                {
                    return;
                }
                if (ins.clamp)
                {
                    lo_f32 = clampF16Result(lo_f32, ty_f32_);
                    hi_f32 = clampF16Result(hi_f32, ty_f32_);
                }
                writeVgprU32(ins.dst.reg, emitPackF16Rne(lo_f32, hi_f32));
            }

            // Integer dot products: D = S2 (or D for v_dot4c) + sum of the lane products of S0 and S1, exact for 4 x i8,
            // 4 x u8 and 8 x 4-bit lanes. CLAMP saturates the final accumulation to the 32-bit range instead of
            // wrapping (verified on the RDNA2 oracle).
            bool emitIntegerDot(const ir::Instruction& ins, std::string* error)
            {
                using Op = ir::OpKind;
                const bool accumulate_dst = ins.op == Op::v_dot4c_i32_i8;
                const bool is_signed = ins.op == Op::v_dot2_i32_i16 || ins.op == Op::v_dot4_i32_i8 ||
                                       ins.op == Op::v_dot8_i32_i4 || accumulate_dst;
                const bool halves = ins.op == Op::v_dot2_i32_i16 || ins.op == Op::v_dot2_u32_u16;
                if (ins.vop3p_neg_lo != 0u || ins.vop3p_neg_hi != 0u || (ins.vop3p_opsel & 4u) != 0u ||
                    (!accumulate_dst && (ins.vop3p_opsel_hi & 4u) == 0u))
                {
                    return failMsg(error, "Unsupported neg / accumulator op_sel modifiers on an integer dot product");
                }
                const uint32_t acc = accumulate_dst ? emitLoad(ty_u32_, v_regs_[ins.dst.reg]) : readU32(ins.src[2]);
                const bool clamp = ins.clamp && !accumulate_dst;

                if (halves)
                {
                    const auto [a_lo, a_hi] = readVop3pI16(ins, 0, is_signed);
                    const auto [b_lo, b_hi] = readVop3pI16(ins, 1, is_signed);
                    const uint32_t p0 = emitBinop(spv::OpIMul, ty_u32_, a_lo, b_lo);
                    const uint32_t p1 = emitBinop(spv::OpIMul, ty_u32_, a_hi, b_hi);
                    const uint32_t sum = emitBinop(spv::OpIAdd, ty_u32_, p0, p1);
                    if (!clamp)
                    {
                        writeVgprU32Inst(ins, emitBinop(spv::OpIAdd, ty_u32_, sum, acc));
                    }
                    else if (!is_signed)
                    {
                        // Every term is non-negative, so saturating step by step equals saturating the exact sum.
                        writeVgprU32Inst(ins, emitUaddSat(emitUaddSat(p0, p1), acc));
                    }
                    else
                    {
                        // p0 + p1 only leaves the i32 range for (-32768)^2 + (-32768)^2 = 2^31; then the exact result
                        // is acc + 2^31, which saturates for acc >= 0 and is exact (and wraps back into range) below.
                        const uint32_t big = constU32(0x40000000u);
                        const uint32_t both_max = emitBinop(spv::OpLogicalAnd, ty_bool_,
                                                             emitBinop(spv::OpIEqual, ty_bool_, p0, big),
                                                             emitBinop(spv::OpIEqual, ty_bool_, p1, big));
                        const uint32_t acc_neg = emitBinop(spv::OpSLessThan, ty_bool_, acc, constU32(0u));
                        const uint32_t over = emitSelect(ty_u32_, acc_neg,
                                                          emitBinop(spv::OpIAdd, ty_u32_, acc, constU32(0x80000000u)),
                                                          constU32(0x7FFFFFFFu));
                        writeVgprU32Inst(ins, emitSelect(ty_u32_, both_max, over, emitSaddSat(acc, sum)));
                    }
                    return true;
                }

                const uint32_t a0 = accumulate_dst ? readSrcU32(ins, 0) : readDotSrc(ins, 0);
                const uint32_t b = accumulate_dst ? readSrcU32(ins, 1) : readDotSrc(ins, 1);
                const bool bytes = ins.op != Op::v_dot8_i32_i4 && ins.op != Op::v_dot8_u32_u4;
                if (bytes && opts_.features.integer_dot_product)
                {
                    requireCap(spv::CapabilityDotProduct);
                    requireCap(spv::CapabilityDotProductInput4x8BitPacked);
                    extensions_.insert("SPV_KHR_integer_dot_product");
                    const uint32_t r = allocId();
                    if (clamp)
                    {
                        pushInst(body_, is_signed ? spv::OpSDotAccSat : spv::OpUDotAccSat,
                                  {ty_u32_, r, a0, b, acc, spv::PackedVectorFormatPackedVectorFormat4x8Bit});
                        writeVgprU32Inst(ins, r);
                    }
                    else
                    {
                        pushInst(body_, is_signed ? spv::OpSDot : spv::OpUDot,
                                  {ty_u32_, r, a0, b, spv::PackedVectorFormatPackedVectorFormat4x8Bit});
                        writeVgprU32Inst(ins, emitBinop(spv::OpIAdd, ty_u32_, r, acc));
                    }
                    return true;
                }
                const uint32_t lanes = bytes ? 4u : 8u;
                const uint32_t width = bytes ? 8u : 4u;
                const uint16_t extract_op = is_signed ? spv::OpBitFieldSExtract : spv::OpBitFieldUExtract;
                uint32_t sum = 0;
                for (uint32_t i = 0; i < lanes; ++i)
                {
                    const uint32_t ea = allocId();
                    const uint32_t eb = allocId();
                    pushInst(body_, extract_op, {ty_u32_, ea, a0, constU32(i * width), constU32(width)});
                    pushInst(body_, extract_op, {ty_u32_, eb, b, constU32(i * width), constU32(width)});
                    const uint32_t p = emitBinop(spv::OpIMul, ty_u32_, ea, eb);
                    sum = (i == 0u) ? p : emitBinop(spv::OpIAdd, ty_u32_, sum, p);
                }
                if (!clamp)
                {
                    writeVgprU32Inst(ins, emitBinop(spv::OpIAdd, ty_u32_, sum, acc));
                }
                else
                {
                    writeVgprU32Inst(ins, is_signed ? emitSaddSat(acc, sum) : emitUaddSat(acc, sum));
                }
                return true;
            }

            // A packed dot-product source: op_sel / op_sel_hi pick which 16-bit half of the operand feeds the low and
            // the high half of the lanes, as for the other VOP3P sources.
            uint32_t readDotSrc(const ir::Instruction& ins, uint8_t idx)
            {
                const uint32_t raw = readU32(ins.src[idx]);
                const bool sel_lo = ((ins.vop3p_opsel >> idx) & 1u) != 0u;
                const bool sel_hi = ((ins.vop3p_opsel_hi >> idx) & 1u) != 0u;
                if (!sel_lo && sel_hi)
                {
                    return raw;
                }
                const uint32_t lo = emitBinop(spv::OpBitwiseAnd, ty_u32_, raw, constU32(0xFFFFu));
                const uint32_t hi = emitBinop(spv::OpShiftRightLogical, ty_u32_, raw, constU32(16u));
                return packU16x2(sel_lo ? hi : lo, sel_hi ? hi : lo);
            }

            uint32_t emitUaddSat(uint32_t a, uint32_t b)
            {
                const uint32_t r = emitBinop(spv::OpIAdd, ty_u32_, a, b);
                return emitSelect(ty_u32_, emitBinop(spv::OpULessThan, ty_bool_, r, a), constU32(0xFFFFFFFFu), r);
            }

            uint32_t emitSaddSat(uint32_t a, uint32_t b)
            {
                const uint32_t r = emitBinop(spv::OpIAdd, ty_u32_, a, b);
                // Overflow iff a and b share a sign that r does not; the result then saturates towards a's sign.
                const uint32_t ovf = emitBinop(spv::OpBitwiseAnd, ty_u32_, emitBinop(spv::OpBitwiseXor, ty_u32_, a, r),
                                                emitBinop(spv::OpBitwiseXor, ty_u32_, b, r));
                const uint32_t sat = emitBinop(spv::OpBitwiseXor, ty_u32_,
                                                emitBinop(spv::OpShiftRightArithmetic, ty_u32_, a, constU32(31u)),
                                                constU32(0x7FFFFFFFu));
                return emitSelect(ty_u32_, emitBinop(spv::OpSLessThan, ty_bool_, ovf, constU32(0u)), sat, r);
            }

            std::pair<uint32_t, uint32_t> readVop3pI16(const ir::Instruction& ins, uint8_t idx, bool is_signed)
            {
                const uint32_t raw = readU32(ins.src[idx]);
                uint32_t raw_lo = 0;
                uint32_t raw_hi = 0;
                if (is_signed)
                {
                    const uint32_t c16 = constU32(16u);
                    raw_lo = emitBinop(spv::OpShiftRightArithmetic, ty_u32_,
                                        emitBinop(spv::OpShiftLeftLogical, ty_u32_, raw, c16), c16);
                    raw_hi = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, raw, c16);
                }
                else
                {
                    raw_lo = emitBinop(spv::OpBitwiseAnd, ty_u32_, raw, constU32(0xFFFFu));
                    raw_hi = emitBinop(spv::OpShiftRightLogical, ty_u32_, raw, constU32(16u));
                }
                const uint32_t lo = (((ins.vop3p_opsel >> idx) & 1u) != 0u) ? raw_hi : raw_lo;
                const uint32_t hi = (((ins.vop3p_opsel_hi >> idx) & 1u) != 0u) ? raw_hi : raw_lo;
                return {lo, hi};
            }

            uint32_t packU16x2(uint32_t lo, uint32_t hi)
            {
                const uint32_t m16 = constU32(0xFFFFu);
                const uint32_t lo16 = emitBinop(spv::OpBitwiseAnd, ty_u32_, lo, m16);
                const uint32_t hi16 = emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                                                 emitBinop(spv::OpBitwiseAnd, ty_u32_, hi, m16),
                                                 constU32(16u));
                return emitBinop(spv::OpBitwiseOr, ty_u32_, lo16, hi16);
            }

            uint32_t emitWaveLaneId()
            {
                if (thread_)
                {
                    return constU32(0u);
                }
                if (dual_)
                {
                    const uint32_t lane = emitBankLane();
                    return (bank_ == 0u) ? lane : emitBinop(spv::OpBitwiseOr, ty_u32_, lane, constU32(32u));
                }
                if (!hasWorkgroupBuiltins())
                {
                    return emitLoad(ty_u32_, gfx_subgroup_lane_var_);
                }
                const uint32_t lid = emitLoad(ty_uvec3_, local_id_var_);
                const uint32_t lx = allocId();
                pushInst(body_, spv::OpCompositeExtract, {ty_u32_, lx, lid, 0u});
                uint32_t flat_tid = lx;
                const uint32_t wx = std::max<uint32_t>(1u, opts_.workgroup_size[0]);
                const uint32_t wy = std::max<uint32_t>(1u, opts_.workgroup_size[1]);
                const uint32_t wz = std::max<uint32_t>(1u, opts_.workgroup_size[2]);
                if (wy > 1u || wz > 1u)
                {
                    const uint32_t ly = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, ly, lid, 1u});
                    flat_tid = emitBinop(spv::OpIAdd, ty_u32_, flat_tid,
                                          emitBinop(spv::OpIMul, ty_u32_, ly, constU32(wx)));
                    if (wz > 1u)
                    {
                        const uint32_t lz = allocId();
                        pushInst(body_, spv::OpCompositeExtract, {ty_u32_, lz, lid, 2u});
                        flat_tid = emitBinop(spv::OpIAdd, ty_u32_, flat_tid,
                                              emitBinop(spv::OpIMul, ty_u32_, lz, constU32(wx * wy)));
                    }
                }
                // A half wave (wave64LaneLocal) is lanes 0-31 of a wave whose upper half was not launched.
                const uint32_t lane_mask = (opts_.wave32 || half_wave_) ? 31u : 63u;
                return emitBinop(spv::OpBitwiseAnd, ty_u32_, flat_tid, constU32(lane_mask));
            }

            uint32_t emitDsDwordIdx(uint8_t vaddr_reg, uint32_t byte_offset)
            {
                uint32_t byte_addr = emitLoad(ty_u32_, v_regs_[vaddr_reg]);
                if (byte_offset != 0u)
                {
                    byte_addr = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, constU32(byte_offset));
                }
                return emitBinop(spv::OpShiftRightLogical, ty_u32_, byte_addr, constU32(2u));
            }

            uint32_t emitCmpFloat(ir::CmpPred pred, uint32_t a, uint32_t b)
            {
                switch (pred)
                {
                case ir::CmpPred::f: return const_false_;
                case ir::CmpPred::tru: return const_true_;
                case ir::CmpPred::lt: return emitBinop(spv::OpFOrdLessThan, ty_bool_, a, b);
                case ir::CmpPred::eq: return emitBinop(spv::OpFOrdEqual, ty_bool_, a, b);
                case ir::CmpPred::le: return emitBinop(spv::OpFOrdLessThanEqual, ty_bool_, a, b);
                case ir::CmpPred::gt: return emitBinop(spv::OpFOrdGreaterThan, ty_bool_, a, b);
                case ir::CmpPred::lg: return emitBinop(spv::OpFOrdNotEqual, ty_bool_, a, b);
                case ir::CmpPred::ge: return emitBinop(spv::OpFOrdGreaterThanEqual, ty_bool_, a, b);
                case ir::CmpPred::o:
                {
                    const uint32_t na = emitUnop(spv::OpLogicalNot, ty_bool_, emitUnop(spv::OpIsNan, ty_bool_, a));
                    const uint32_t nb = emitUnop(spv::OpLogicalNot, ty_bool_, emitUnop(spv::OpIsNan, ty_bool_, b));
                    return emitBinop(spv::OpLogicalAnd, ty_bool_, na, nb);
                }
                case ir::CmpPred::u:
                {
                    const uint32_t na = emitUnop(spv::OpIsNan, ty_bool_, a);
                    const uint32_t nb = emitUnop(spv::OpIsNan, ty_bool_, b);
                    return emitBinop(spv::OpLogicalOr, ty_bool_, na, nb);
                }
                case ir::CmpPred::nge: return emitBinop(spv::OpFUnordLessThan, ty_bool_, a, b);
                case ir::CmpPred::nlg: return emitBinop(spv::OpFUnordEqual, ty_bool_, a, b);
                case ir::CmpPred::ngt: return emitBinop(spv::OpFUnordLessThanEqual, ty_bool_, a, b);
                case ir::CmpPred::nle: return emitBinop(spv::OpFUnordGreaterThan, ty_bool_, a, b);
                case ir::CmpPred::neq: return emitBinop(spv::OpFUnordNotEqual, ty_bool_, a, b);
                case ir::CmpPred::nlt: return emitBinop(spv::OpFUnordGreaterThanEqual, ty_bool_, a, b);
                }
                return const_false_;
            }

            // 64-bit integer operand as (lo, hi). Constants expand per ISA 6.2.1: inline integers and i64 literals
            // sign-extend, u64 literals zero-extend, and inline float constants are the f64 value (verified on the
            // Radeon).
            static uint64_t immU64(const ir::ValueRef& ref, bool is_signed) noexcept
            {
                if (ref.is_inline_flt)
                {
                    // 1/(2*pi) has its own f64 encoding; the others are exact in f32.
                    return (ref.imm == 0x3E22F983u) ? 0x3FC45F306DC9C882ull
                                                    : std::bit_cast<uint64_t>(static_cast<double>(std::bit_cast<float>(ref.imm)));
                }
                const bool negative = static_cast<int32_t>(ref.imm) < 0;
                const bool inline_int = static_cast<int32_t>(ref.imm) >= -16 && static_cast<int32_t>(ref.imm) <= 64;
                const bool sext = negative && (inline_int || is_signed);
                return uint64_t{ref.imm} | (sext ? 0xFFFFFFFF00000000ull : 0ull);
            }

            std::pair<uint32_t, uint32_t> readSrcU64(const ir::ValueRef& ref, bool is_signed)
            {
                switch (ref.type)
                {
                case ir::ValueRef::Kind::vgpr:
                    return {emitLoad(ty_u32_, v_regs_[ref.reg]),
                            emitLoad(ty_u32_, v_regs_[std::min<uint32_t>(ref.reg + 1u, num_vgprs_ - 1u)])};
                case ir::ValueRef::Kind::imm_u32:
                {
                    const uint64_t bits = immU64(ref, is_signed);
                    return {constU32(static_cast<uint32_t>(bits)), constU32(static_cast<uint32_t>(bits >> 32))};
                }
                default:
                    return {readU32(ref), readU32Hi(ref)};
                }
            }

            // FP64 VALU: FLOAT_MODE with f64 denormals, IEEE_MODE and DX10_CLAMP.
            // Values travel as u64 bit patterns and are bitcast to f64 only for the native operations, which are
            // NoContraction so RADV keeps them exact (no x + 0 -> x). NaN results are selected explicitly: the
            // hardware returns the first NaN operand quieted (src0 before src1, no sNaN priority) and
            // 0xFFF8000000000000 for invalid operations; NVIDIA does neither. OMOD is ignored on f64 opcodes.
            static constexpr uint64_t kF64Sign = 0x8000000000000000ull;
            static constexpr uint64_t kF64Inf = 0x7FF0000000000000ull;
            static constexpr uint64_t kF64Quiet = 0x0008000000000000ull;
            static constexpr uint64_t kF64DefaultNan = 0xFFF8000000000000ull;
            static constexpr uint64_t kF64One = 0x3FF0000000000000ull;

            uint32_t noContraction(uint32_t id)
            {
                pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationNoContraction});
                return id;
            }

            uint32_t asF64(uint32_t bits) { return emitUnop(spv::OpBitcast, f64Type(), bits); }
            uint32_t f64Bits(uint32_t f) { return emitUnop(spv::OpBitcast, u64Type(), f); }
            uint32_t u64And(uint32_t a, uint64_t m) { return emitBinop(spv::OpBitwiseAnd, u64Type(), a, constU64(m)); }
            uint32_t u64Or(uint32_t a, uint64_t m) { return emitBinop(spv::OpBitwiseOr, u64Type(), a, constU64(m)); }
            uint32_t u64Eq(uint32_t a, uint64_t m) { return emitBinop(spv::OpIEqual, ty_bool_, a, constU64(m)); }
            uint32_t selectU64(uint32_t cond, uint32_t t, uint32_t f) { return emitSelect(u64Type(), cond, t, f); }
            uint32_t selectU32(uint32_t cond, uint32_t t, uint32_t f) { return emitSelect(ty_u32_, cond, t, f); }
            // A u32-typed constant from a signed value.
            uint32_t constS32(int32_t v) { return constU32(static_cast<uint32_t>(v)); }
            // Signed clamp of u32-typed values with compares and selects: spirv-opt's constant folding of GLSL SClamp
            // on u32-typed operands broke v_div_scale_f64's ldexp by +-128 (f64_valu_edges with AME_SPIRV_OPT=1).
            uint32_t sclampU32(uint32_t x, uint32_t lo, uint32_t hi)
            {
                const uint32_t m = selectU32(emitBinop(spv::OpSLessThan, ty_bool_, x, lo), lo, x);
                return selectU32(emitBinop(spv::OpSGreaterThan, ty_bool_, m, hi), hi, m);
            }

            uint32_t f64IsNan(uint32_t b)
            {
                return emitBinop(spv::OpUGreaterThan, ty_bool_, u64And(b, ~kF64Sign), constU64(kF64Inf));
            }
            uint32_t f64IsSnan(uint32_t b)
            {
                return emitBinop(spv::OpLogicalAnd, ty_bool_, f64IsNan(b), u64Eq(u64And(b, kF64Quiet), 0u));
            }
            uint32_t f64IsInf(uint32_t b) { return u64Eq(u64And(b, ~kF64Sign), kF64Inf); }
            uint32_t f64IsZero(uint32_t b) { return u64Eq(u64And(b, ~kF64Sign), 0u); }
            uint32_t f64IsDenorm(uint32_t b)
            {
                return emitBinop(spv::OpLogicalAnd, ty_bool_, emitBinop(spv::OpIEqual, ty_bool_, f64Exp(b), constU32(0u)),
                                  emitUnop(spv::OpLogicalNot, ty_bool_, f64IsZero(b)));
            }
            uint32_t f64Quiet(uint32_t b) { return u64Or(b, kF64Quiet); }
            // Biased exponent field.
            uint32_t f64Exp(uint32_t b)
            {
                return emitUnop(spv::OpUConvert, ty_u32_,
                                 emitBinop(spv::OpShiftRightLogical, u64Type(), u64And(b, ~kF64Sign), constU32(52u)));
            }

            // A native result whose NaN becomes the default NaN, then the first NaN source (quieted) in `srcs` order.
            uint32_t f64NanFixup(uint32_t r, std::initializer_list<uint32_t> srcs)
            {
                r = selectU64(f64IsNan(r), constU64(kF64DefaultNan), r);
                for (auto it = std::rbegin(srcs); it != std::rend(srcs); ++it)
                {
                    r = selectU64(f64IsNan(*it), f64Quiet(*it), r);
                }
                return r;
            }

            uint32_t f64Native2(uint16_t op, uint32_t a, uint32_t b)
            {
                return f64Bits(noContraction(emitBinop(op, f64Type(), asF64(a), asF64(b))));
            }
            uint32_t f64Glsl1(uint32_t glsl_op, uint32_t a)
            {
                return f64Bits(noContraction(emitGlsl1(glsl_op, f64Type(), asF64(a))));
            }
            uint32_t f64Fma(uint32_t a, uint32_t b, uint32_t c)
            {
                return f64Bits(noContraction(emitGlsl3(GLSLstd450Fma, f64Type(), asF64(a), asF64(b), asF64(c))));
            }

            // 2^k for k in [-1022, 1023] (an i32 value).
            uint32_t f64Pow2(uint32_t k)
            {
                const uint32_t field = emitUnop(spv::OpUConvert, u64Type(), emitBinop(spv::OpIAdd, ty_u32_, k, constU32(1023u)));
                return emitBinop(spv::OpShiftLeftLogical, u64Type(), field, constU32(52u));
            }

            // {significand in [0.5, 1) with the sign, exponent} of a finite non-zero value; denormals are normalized.
            std::pair<uint32_t, uint32_t> f64Frexp(uint32_t b)
            {
                const uint32_t denorm = emitBinop(spv::OpIEqual, ty_bool_, f64Exp(b), constU32(0u));
                const uint32_t n = selectU64(denorm, f64Native2(spv::OpFMul, b, constU64(0x4350000000000000ull)), b); // 2^54
                const uint32_t e = emitBinop(spv::OpISub, ty_u32_, f64Exp(n),
                                              selectU32(denorm, constU32(1022u + 54u), constU32(1022u)));
                return {u64Or(u64And(n, 0x800FFFFFFFFFFFFFull), 0x3FE0000000000000ull), e};
            }

            // x * 2^n (n an i32 value) rounded once: the significand is scaled exactly to a normal value and a final
            // power-of-two multiply does the only rounding (underflow) or overflows. Zero and inf pass, NaN is quieted.
            uint32_t f64Ldexp(uint32_t x, uint32_t n)
            {
                const auto [m, e] = f64Frexp(x);
                const uint32_t n_cl = sclampU32(n, constS32(-2200), constS32(2200));
                const uint32_t big_e = sclampU32(emitBinop(spv::OpIAdd, ty_u32_, e, n_cl),
                                                  constS32(-1100), constS32(1100));
                const uint32_t s = selectU32(emitBinop(spv::OpSLessThan, ty_bool_, big_e, constU32(0u)), constS32(-200),
                                              constS32(100));
                const uint32_t p1 = f64Pow2(emitBinop(spv::OpISub, ty_u32_, big_e, s));
                const uint32_t r = f64Native2(spv::OpFMul, f64Native2(spv::OpFMul, m, p1), f64Pow2(s));
                const uint32_t pass = emitBinop(spv::OpLogicalOr, ty_bool_, f64IsInf(x), f64IsZero(x));
                return selectU64(f64IsNan(x), f64Quiet(x), selectU64(pass, x, r));
            }

            // An f64 source: a VGPR / SGPR pair or a constant (a 32-bit literal is the high dword, inline integers
            // sign-extend, inline floats are the f64 value). ABS / NEG only touch the sign bit.
            uint32_t readSrcF64(const ir::Instruction& ins, uint8_t idx)
            {
                const auto& ref = ins.src[idx];
                uint32_t b = 0;
                if (ref.type == ir::ValueRef::Kind::imm_u32)
                {
                    b = constU64(ref.is_literal ? (uint64_t{ref.imm} << 32) : immU64(ref, true));
                }
                else
                {
                    const auto [lo, hi] = readSrcU64(ref, true);
                    b = makeU64(lo, hi);
                }
                if (ref.abs)
                {
                    b = u64And(b, ~kF64Sign);
                }
                if (ref.neg)
                {
                    b = emitBinop(spv::OpBitwiseXor, u64Type(), b, constU64(kF64Sign));
                }
                return b;
            }

            // CLAMP on an f64 result: NaN, -0 and negatives become +0, values above 1.0 become 1.0.
            uint32_t f64Clamp(uint32_t b)
            {
                const uint32_t to_zero = emitBinop(spv::OpLogicalOr, ty_bool_, f64IsNan(b),
                                                    emitBinop(spv::OpUGreaterThanEqual, ty_bool_, b, constU64(kF64Sign)));
                const uint32_t one = emitBinop(spv::OpUGreaterThan, ty_bool_, b, constU64(kF64One));
                return selectU64(to_zero, constU64(0u), selectU64(one, constU64(kF64One), b));
            }

            void writeVgprF64(const ir::Instruction& ins, uint32_t b)
            {
                if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                {
                    return;
                }
                if (ins.clamp)
                {
                    b = f64Clamp(b);
                }
                const auto [lo, hi] = splitU64(b);
                writeVgprU32(ins.dst.reg, lo);
                if (ins.dst.reg + 1u < num_vgprs_)
                {
                    writeVgprU32(static_cast<uint16_t>(ins.dst.reg + 1u), hi);
                }
            }

            // IEEE min/max: an sNaN source wins quieted (src0 first); otherwise a NaN src1 gives src0 and a NaN src0
            // gives src1, so two quiet NaNs give src0. -0 orders below +0.
            uint32_t f64MinMax(uint32_t a, uint32_t b, bool is_max)
            {
                auto key = [&](uint32_t x) {
                    const uint32_t neg = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, x, constU64(kF64Sign));
                    return selectU64(neg, emitUnop(spv::OpNot, u64Type(), x), u64Or(x, kF64Sign));
                };
                const uint32_t pick_a =
                    emitBinop(is_max ? spv::OpUGreaterThanEqual : spv::OpULessThanEqual, ty_bool_, key(a), key(b));
                uint32_t r = selectU64(pick_a, a, b);
                r = selectU64(f64IsNan(a), b, r);
                r = selectU64(f64IsNan(b), a, r);
                r = selectU64(f64IsSnan(b), f64Quiet(b), r);
                return selectU64(f64IsSnan(a), f64Quiet(a), r);
            }

            // f64 -> f32 bits, rounded to nearest even in integer arithmetic (FConvert rounding is not pinned down
            // across drivers). The hardware rounds to 24 bits as if the exponent were unbounded and flushes a result
            // below FLT_MIN to signed zero; a NaN keeps its sign and the top of its payload, quieted.
            uint32_t f64ToF32Bits(uint32_t b)
            {
                const auto [lo, hi] = splitU64(b);
                const uint32_t sign = emitBinop(spv::OpBitwiseAnd, ty_u32_, hi, constU32(0x80000000u));
                // 23 mantissa bits, and the 29 bits below them.
                const uint32_t m23 = emitBinop(
                    spv::OpBitwiseOr, ty_u32_,
                    emitBinop(spv::OpShiftLeftLogical, ty_u32_, emitBinop(spv::OpBitwiseAnd, ty_u32_, hi, constU32(0xFFFFFu)),
                               constU32(3u)),
                    emitBinop(spv::OpShiftRightLogical, ty_u32_, lo, constU32(29u)));
                const uint32_t rem = emitBinop(spv::OpBitwiseAnd, ty_u32_, lo, constU32(0x1FFFFFFFu));
                const uint32_t half = constU32(0x10000000u);
                const uint32_t odd = emitBinop(spv::OpINotEqual, ty_bool_, emitBinop(spv::OpBitwiseAnd, ty_u32_, m23, constU32(1u)),
                                                constU32(0u));
                const uint32_t up = emitBinop(
                    spv::OpLogicalOr, ty_bool_, emitBinop(spv::OpUGreaterThan, ty_bool_, rem, half),
                    emitBinop(spv::OpLogicalAnd, ty_bool_, emitBinop(spv::OpIEqual, ty_bool_, rem, half), odd));
                // Biased f32 exponent E = e - 896: (E << 23) + mantissa, where a rounding carry steps the exponent.
                const uint32_t big_e = emitBinop(spv::OpISub, ty_u32_, f64Exp(b), constU32(896u));
                const uint32_t packed = emitBinop(
                    spv::OpIAdd, ty_u32_,
                    emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                               sclampU32(big_e, constU32(0u), constU32(255u)), constU32(23u)),
                    emitBinop(spv::OpIAdd, ty_u32_, m23, selectU32(up, constU32(1u), constU32(0u))));
                const uint32_t inf = constU32(0x7F800000u);
                uint32_t mag = selectU32(emitBinop(spv::OpULessThan, ty_bool_, packed, constU32(0x00800000u)), constU32(0u),
                                          packed);
                mag = selectU32(emitBinop(spv::OpSLessThan, ty_bool_, big_e, constU32(0u)), constU32(0u), mag);
                mag = selectU32(emitBinop(spv::OpUGreaterThanEqual, ty_bool_, packed, inf), inf, mag);
                const uint32_t nan = emitBinop(spv::OpBitwiseOr, ty_u32_, sign,
                                                emitBinop(spv::OpBitwiseOr, ty_u32_, constU32(0x7FC00000u), m23));
                return selectU32(f64IsNan(b), nan, emitBinop(spv::OpBitwiseOr, ty_u32_, sign, mag));
            }

            // f32 bits -> f64 bits, exact. f32 denormal inputs are flushed (FLOAT_MODE); NaNs are quieted with the payload.
            uint32_t f32ToF64Bits(uint32_t u)
            {
                const uint32_t sign = emitBinop(spv::OpBitwiseAnd, ty_u32_, u, constU32(0x80000000u));
                const uint32_t e = emitBinop(spv::OpBitwiseAnd, ty_u32_, emitBinop(spv::OpShiftRightLogical, ty_u32_, u, constU32(23u)),
                                              constU32(0xFFu));
                const uint32_t m = emitBinop(spv::OpBitwiseAnd, ty_u32_, u, constU32(0x7FFFFFu));
                const uint32_t is_max = emitBinop(spv::OpIEqual, ty_bool_, e, constU32(0xFFu));
                const uint32_t e64 = selectU32(is_max, constU32(0x7FFu), emitBinop(spv::OpIAdd, ty_u32_, e, constU32(896u)));
                uint32_t hi = emitBinop(
                    spv::OpBitwiseOr, ty_u32_, sign,
                    emitBinop(spv::OpBitwiseOr, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, e64, constU32(20u)),
                               emitBinop(spv::OpShiftRightLogical, ty_u32_, m, constU32(3u))));
                const uint32_t nan =
                    emitBinop(spv::OpLogicalAnd, ty_bool_, is_max, emitBinop(spv::OpINotEqual, ty_bool_, m, constU32(0u)));
                hi = selectU32(nan, emitBinop(spv::OpBitwiseOr, ty_u32_, hi, constU32(0x00080000u)), hi);
                const uint32_t lo = emitBinop(spv::OpShiftLeftLogical, ty_u32_, m, constU32(29u));
                const uint32_t zero = emitBinop(spv::OpIEqual, ty_bool_, e, constU32(0u));
                return selectU64(zero, makeU64(constU32(0u), sign), makeU64(lo, hi));
            }

            // The bits of 2/pi that V_TRIG_PREOP_F64 indexes, most significant first: 1184 on the Radeon (the ISA says
            // 1201), zeros after them.
            static constexpr uint32_t kTwoOverPiWords[] = {
                0xA2F9836Eu, 0x4E441529u, 0xFC2757D1u, 0xF534DDC0u, 0xDB629599u, 0x3C439041u, 0xFE5163ABu, 0xDEBBC561u,
                0xB7246E3Au, 0x424DD2E0u, 0x06492EEAu, 0x09D1921Cu, 0xFE1DEB1Cu, 0xB129A73Eu, 0xE88235F5u, 0x2EBB4484u,
                0xE99C7026u, 0xB45F7E41u, 0x3991D639u, 0x835339F4u, 0x9C845F8Bu, 0xBDF9283Bu, 0x1FF897FFu, 0xDE05980Fu,
                0xEF2F118Bu, 0x5A0A6D1Fu, 0x6D367ECFu, 0x27CB09B7u, 0x4F463F66u, 0x9E5FEA2Du, 0x7527BAC7u, 0xEBE5F17Bu,
                0x3D0739F7u, 0x8A5292EAu, 0x6BFB5FB1u, 0x1F8D5D08u, 0x56033046u,
            };

            // Word `idx` of kTwoOverPiWords, 0 past its end.
            uint32_t twoOverPiWord(uint32_t idx)
            {
                constexpr auto n = static_cast<uint32_t>(std::size(kTwoOverPiWords));
                if (two_over_pi_var_ == 0u)
                {
                    const uint32_t arr_ty = allocId();
                    pushInst(types_consts_, spv::OpTypeArray, {arr_ty, ty_u32_, constU32(n)});
                    std::vector<uint32_t> ops{arr_ty, allocId()};
                    for (const uint32_t w : kTwoOverPiWords)
                    {
                        ops.push_back(constU32(w));
                    }
                    types_consts_.push_back((static_cast<uint32_t>(1u + ops.size()) << 16) | spv::OpConstantComposite);
                    types_consts_.insert(types_consts_.end(), ops.begin(), ops.end());
                    two_over_pi_var_ = allocId();
                    pushInst(types_consts_, spv::OpVariable,
                              {typePtr(spv::StorageClassPrivate, arr_ty), two_over_pi_var_, spv::StorageClassPrivate, ops[1]});
                    emitName(two_over_pi_var_, "two_over_pi");
                    addEntryInterface(two_over_pi_var_);
                }
                const uint32_t w = emitLoad(ty_u32_, access(typePtr(spv::StorageClassPrivate, ty_u32_), two_over_pi_var_,
                                                             {emitGlsl2(GLSLstd450UMin, ty_u32_, idx, constU32(n - 1u))}));
                return selectU32(emitBinop(spv::OpULessThan, ty_bool_, idx, constU32(n)), w, constU32(0u));
            }

            // V_TRIG_PREOP_F64: the 53 bits of 2/pi from bit `shift` after the binary point, times 2^(-53 - shift)
            // (+128 for exponents >= 1968), rounded toward zero.
            uint32_t f64TrigPreop(uint32_t x, uint32_t seg)
            {
                const uint32_t e = f64Exp(x);
                const uint32_t shift = emitBinop(
                    spv::OpIAdd, ty_u32_,
                    emitBinop(spv::OpIMul, ty_u32_, emitBinop(spv::OpBitwiseAnd, ty_u32_, seg, constU32(31u)), constU32(53u)),
                    emitBinop(spv::OpISub, ty_u32_, emitGlsl2(GLSLstd450UMax, ty_u32_, e, constU32(1077u)), constU32(1077u)));
                // The 96 bits of the three words from shift / 32 on, shifted left by shift % 32; their top 53.
                const uint32_t wi = emitBinop(spv::OpShiftRightLogical, ty_u32_, shift, constU32(5u));
                const uint32_t bit = emitBinop(spv::OpBitwiseAnd, ty_u32_, shift, constU32(31u));
                const uint32_t top = makeU64(twoOverPiWord(emitBinop(spv::OpIAdd, ty_u32_, wi, constU32(1u))),
                                              twoOverPiWord(wi));
                const uint32_t w2 = emitUnop(spv::OpUConvert, u64Type(),
                                              twoOverPiWord(emitBinop(spv::OpIAdd, ty_u32_, wi, constU32(2u))));
                const uint32_t shifted = emitBinop(
                    spv::OpBitwiseOr, u64Type(), emitBinop(spv::OpShiftLeftLogical, u64Type(), top, bit),
                    emitBinop(spv::OpShiftRightLogical, u64Type(), w2,
                               emitBinop(spv::OpISub, ty_u32_, constU32(32u), bit)));
                const uint32_t result = emitBinop(spv::OpShiftRightLogical, u64Type(), shifted, constU32(11u));
                const uint32_t scale = emitBinop(
                    spv::OpIAdd, ty_u32_, emitBinop(spv::OpISub, ty_u32_, constS32(-53), shift),
                    selectU32(emitBinop(spv::OpUGreaterThanEqual, ty_bool_, e, constU32(1968u)), constU32(128u), constU32(0u)));
                // result * 2^scale = result * 2^(s - 1074): on the denormal grid (truncated) unless it is normal, where
                // the product of the exact integer and a power of two (itself possibly denormal) is exact.
                const uint32_t s = emitBinop(spv::OpIAdd, ty_u32_, scale, constU32(1074u));
                const uint32_t neg_s = emitUnop(spv::OpSNegate, ty_u32_, s);
                const uint32_t right = selectU64(emitBinop(spv::OpULessThan, ty_bool_, neg_s, constU32(64u)),
                                                  emitBinop(spv::OpShiftRightLogical, u64Type(), result,
                                                             emitGlsl2(GLSLstd450UMin, ty_u32_, neg_s, constU32(63u))),
                                                  constU64(0u));
                const uint32_t s_cl = sclampU32(s, constU32(0u), constU32(52u));
                const uint32_t left = emitBinop(spv::OpShiftLeftLogical, u64Type(), result, s_cl);
                const uint32_t denorm_left = emitBinop(
                    spv::OpLogicalAnd, ty_bool_, emitBinop(spv::OpSLessThanEqual, ty_bool_, s, constU32(52u)),
                    emitBinop(spv::OpULessThan, ty_bool_, result,
                               emitBinop(spv::OpShiftLeftLogical, u64Type(), constU64(1u),
                                          emitBinop(spv::OpISub, ty_u32_, constU32(52u), s_cl))));
                const uint32_t sc = sclampU32(scale, constS32(-1074), constS32(1023));
                const uint32_t p2 = selectU64(
                    emitBinop(spv::OpSGreaterThanEqual, ty_bool_, sc, constS32(-1022)),
                    f64Pow2(sclampU32(sc, constS32(-1022), constS32(1023))),
                    emitBinop(spv::OpShiftLeftLogical, u64Type(), constU64(1u),
                               sclampU32(emitBinop(spv::OpIAdd, ty_u32_, sc, constU32(1074u)),
                                          constU32(0u), constU32(63u))));
                const uint32_t normal = f64Native2(spv::OpFMul, f64Bits(emitUnop(spv::OpConvertUToF, f64Type(), result)), p2);
                return selectU64(emitBinop(spv::OpSLessThan, ty_bool_, s, constU32(0u)), right,
                                  selectU64(denorm_left, left, normal));
            }

            // V_DIV_SCALE_F64 as the Radeon behaves: {the scaled operand, the post-scale flag for V_DIV_FMAS_F64}. S1 is
            // the denominator, S2 the numerator, S0 one of them. The ISA's "1 / S1 == DENORM" is an exponent of 2045 or
            // more and its "S2 / S1 == DENORM" an exponent difference of -768 or less; with both, the denominator is
            // scaled down (ISA: up). Zero, inf and NaN are never rescaled (NaN stays unquieted). The flag ignores the
            // zero check.
            std::pair<uint32_t, uint32_t> f64DivScale(uint32_t s0, uint32_t s1, uint32_t s2)
            {
                const uint32_t e1 = f64Exp(s1);
                const uint32_t e2 = f64Exp(s2);
                const uint32_t diff = emitBinop(spv::OpISub, ty_u32_, e2, e1);
                const uint32_t rcp_tiny = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, e1, constU32(2045u));
                const uint32_t quot_tiny = emitBinop(spv::OpSLessThanEqual, ty_bool_, diff, constS32(-768));
                const uint32_t keep = emitBinop(spv::OpLogicalOr, ty_bool_, f64IsZero(s0),
                                                 emitBinop(spv::OpIEqual, ty_bool_, f64Exp(s0), constU32(0x7FFu)));
                const uint32_t up = selectU64(keep, s0, f64Ldexp(s0, constU32(128u)));
                const uint32_t down = selectU64(keep, s0, f64Ldexp(s0, constS32(-128)));
                const uint32_t is_s1 = emitBinop(spv::OpIEqual, ty_bool_, s0, s1);
                const uint32_t is_s2 = emitBinop(spv::OpIEqual, ty_bool_, s0, s2);

                // The if / else-if chain, applied from its last branch so earlier ones override.
                uint32_t d = s0;
                uint32_t vcc = const_false_;
                auto branch = [&](uint32_t cond, uint32_t dv, uint32_t flag) {
                    d = selectU64(cond, dv, d);
                    vcc = emitSelect(ty_bool_, cond, flag, vcc);
                };
                branch(emitBinop(spv::OpULessThanEqual, ty_bool_, e2, constU32(53u)), up, const_false_);
                branch(quot_tiny, selectU64(is_s2, up, s0), const_true_);
                branch(rcp_tiny, down, const_false_);
                branch(emitBinop(spv::OpLogicalAnd, ty_bool_, rcp_tiny, quot_tiny), selectU64(is_s1, down, s0), const_true_);
                branch(emitBinop(spv::OpIEqual, ty_bool_, e1, constU32(0u)), up, const_false_);
                branch(emitBinop(spv::OpSGreaterThanEqual, ty_bool_, diff, constU32(768u)), selectU64(is_s1, up, s0), const_true_);
                d = selectU64(emitBinop(spv::OpLogicalOr, ty_bool_, f64IsZero(s1), f64IsZero(s2)), constU64(kF64DefaultNan),
                               d);
                return {d, vcc};
            }

            // V_DIV_FIXUP_F64 (S0 quotient, S1 denominator, S2 numerator) per the ISA pseudo-code, except that the
            // overflow check is on the quotient's exponent (an inf / NaN quotient gives a signed inf).
            uint32_t f64DivFixup(uint32_t s0, uint32_t s1, uint32_t s2)
            {
                const uint32_t sign = u64And(emitBinop(spv::OpBitwiseXor, u64Type(), s1, s2), kF64Sign);
                const uint32_t exp_diff = emitBinop(spv::OpISub, ty_u32_, f64Exp(s2), f64Exp(s1));
                uint32_t d = emitBinop(spv::OpBitwiseOr, u64Type(), sign, u64And(s0, ~kF64Sign));
                d = selectU64(emitBinop(spv::OpIEqual, ty_bool_, f64Exp(s0), constU32(0x7FFu)), u64Or(sign, kF64Inf), d);
                d = selectU64(emitBinop(spv::OpSLessThan, ty_bool_, exp_diff, constS32(-1075)), sign, d);
                d = selectU64(emitBinop(spv::OpLogicalOr, ty_bool_, f64IsInf(s1), f64IsZero(s2)), sign, d);
                d = selectU64(emitBinop(spv::OpLogicalOr, ty_bool_, f64IsZero(s1), f64IsInf(s2)), u64Or(sign, kF64Inf), d);
                const uint32_t invalid = emitBinop(
                    spv::OpLogicalOr, ty_bool_, emitBinop(spv::OpLogicalAnd, ty_bool_, f64IsInf(s1), f64IsInf(s2)),
                    emitBinop(spv::OpLogicalAnd, ty_bool_, f64IsZero(s1), f64IsZero(s2)));
                d = selectU64(invalid, constU64(kF64DefaultNan), d);
                d = selectU64(f64IsNan(s1), f64Quiet(s1), d);
                return selectU64(f64IsNan(s2), f64Quiet(s2), d);
            }

            // Radeon FMA NaN rules: NaN src0/src1 first (quieted), then inf * 0 (default NaN), then NaN src2, then
            // inf - inf (default NaN).
            uint32_t f64FmaNanFixup(uint32_t a, uint32_t b, uint32_t c, uint32_t r)
            {
                r = selectU64(f64IsNan(r), constU64(kF64DefaultNan), r);
                r = selectU64(f64IsNan(c), f64Quiet(c), r);
                const uint32_t inf_zero =
                    emitBinop(spv::OpLogicalOr, ty_bool_, emitBinop(spv::OpLogicalAnd, ty_bool_, f64IsInf(a), f64IsZero(b)),
                               emitBinop(spv::OpLogicalAnd, ty_bool_, f64IsZero(a), f64IsInf(b)));
                r = selectU64(inf_zero, constU64(kF64DefaultNan), r);
                r = selectU64(f64IsNan(b), f64Quiet(b), r);
                return selectU64(f64IsNan(a), f64Quiet(a), r);
            }

            uint32_t emitCmpInt64(ir::CmpPred pred, bool is_signed, std::pair<uint32_t, uint32_t> a,
                                    std::pair<uint32_t, uint32_t> b)
            {
                const uint32_t hi_eq = emitBinop(spv::OpIEqual, ty_bool_, a.second, b.second);
                const uint32_t lo_eq = emitBinop(spv::OpIEqual, ty_bool_, a.first, b.first);
                auto ordered = [&](ir::CmpPred p) {
                    // hi decides unless equal, then the unsigned lo comparison.
                    const uint32_t hi_cmp = emitCmpInt(p, is_signed, a.second, b.second);
                    const uint32_t lo_cmp = emitCmpInt(p, false, a.first, b.first);
                    return emitSelect(ty_bool_, hi_eq, lo_cmp, hi_cmp);
                };
                switch (pred)
                {
                case ir::CmpPred::f: return const_false_;
                case ir::CmpPred::tru: return const_true_;
                case ir::CmpPred::eq: return emitBinop(spv::OpLogicalAnd, ty_bool_, hi_eq, lo_eq);
                case ir::CmpPred::lg:
                case ir::CmpPred::neq:
                    return emitUnop(spv::OpLogicalNot, ty_bool_, emitBinop(spv::OpLogicalAnd, ty_bool_, hi_eq, lo_eq));
                case ir::CmpPred::lt:
                case ir::CmpPred::le:
                case ir::CmpPred::gt:
                case ir::CmpPred::ge: return ordered(pred);
                default: return const_false_;
                }
            }

            uint32_t emitCmpInt(ir::CmpPred pred, bool is_signed, uint32_t a, uint32_t b)
            {
                switch (pred)
                {
                case ir::CmpPred::f: return const_false_;
                case ir::CmpPred::tru: return const_true_;
                case ir::CmpPred::eq: return emitBinop(spv::OpIEqual, ty_bool_, a, b);
                case ir::CmpPred::lg:
                case ir::CmpPred::neq: return emitBinop(spv::OpINotEqual, ty_bool_, a, b);
                case ir::CmpPred::lt:
                    return emitBinop(is_signed ? spv::OpSLessThan : spv::OpULessThan, ty_bool_, a, b);
                case ir::CmpPred::le:
                    return emitBinop(is_signed ? spv::OpSLessThanEqual : spv::OpULessThanEqual, ty_bool_, a, b);
                case ir::CmpPred::gt:
                    return emitBinop(is_signed ? spv::OpSGreaterThan : spv::OpUGreaterThan, ty_bool_, a, b);
                case ir::CmpPred::ge:
                    return emitBinop(is_signed ? spv::OpSGreaterThanEqual : spv::OpUGreaterThanEqual, ty_bool_, a, b);
                default:
                    return const_false_;
                }
            }

            uint32_t emitBfe(uint32_t src, uint32_t offset_raw, uint32_t width_raw, bool is_signed)
            {
                const uint32_t c0 = constU32(0u);
                const uint32_t c31 = constU32(31u);
                const uint32_t c32 = constU32(32u);
                const uint32_t offset = emitBinop(spv::OpBitwiseAnd, ty_u32_, offset_raw, c31);
                const uint32_t width = emitBinop(spv::OpBitwiseAnd, ty_u32_, width_raw, constU32(0x7Fu));
                const uint32_t w_zero = emitBinop(spv::OpIEqual, ty_bool_, width, c0);
                const uint32_t w_ge32 = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, width, c32);
                const uint32_t w_safe = emitSelect(ty_u32_, w_ge32, c31, width);

                if (!is_signed)
                {
                    const uint32_t shifted = emitBinop(spv::OpShiftRightLogical, ty_u32_, src, offset);
                    const uint32_t mask =
                        emitBinop(spv::OpISub, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(1u), w_safe),
                                   constU32(1u));
                    const uint32_t masked = emitBinop(spv::OpBitwiseAnd, ty_u32_, shifted, mask);
                    const uint32_t full_or_part = emitSelect(ty_u32_, w_ge32, shifted, masked);
                    return emitSelect(ty_u32_, w_zero, c0, full_or_part);
                }
                else
                {
                    const uint32_t shifted = emitBinop(spv::OpShiftRightLogical, ty_u32_, src, offset);
                    const uint32_t shl_amt = emitBinop(spv::OpISub, ty_u32_, c32, w_safe);
                    const uint32_t shl_safe = emitBinop(spv::OpBitwiseAnd, ty_u32_, shl_amt, c31);
                    const uint32_t sext = emitBinop(
                        spv::OpShiftRightArithmetic, ty_u32_,
                        emitBinop(spv::OpShiftLeftLogical, ty_u32_, shifted, shl_safe), shl_safe);
                    const uint32_t full = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, src, offset);
                    const uint32_t full_or_part = emitSelect(ty_u32_, w_ge32, full, sext);
                    return emitSelect(ty_u32_, w_zero, c0, full_or_part);
                }
            }

            uint32_t emitBoolCombine(ir::OpKind op, uint32_t a, uint32_t b)
            {
                switch (op)
                {
                case ir::OpKind::s_and:
                case ir::OpKind::s_and_saveexec:
                    return emitBinop(spv::OpLogicalAnd, ty_bool_, a, b);
                case ir::OpKind::s_or:
                case ir::OpKind::s_or_saveexec:
                    return emitBinop(spv::OpLogicalOr, ty_bool_, a, b);
                case ir::OpKind::s_xor:
                case ir::OpKind::s_xor_saveexec:
                    return emitBinop(spv::OpLogicalNotEqual, ty_bool_, a, b);
                case ir::OpKind::s_andn2:
                case ir::OpKind::s_andn2_saveexec:
                    return emitBinop(spv::OpLogicalAnd, ty_bool_, a, emitUnop(spv::OpLogicalNot, ty_bool_, b));
                case ir::OpKind::s_orn2:
                case ir::OpKind::s_orn2_saveexec:
                    return emitBinop(spv::OpLogicalOr, ty_bool_, a, emitUnop(spv::OpLogicalNot, ty_bool_, b));
                case ir::OpKind::s_nand:
                case ir::OpKind::s_nand_saveexec:
                    return emitUnop(spv::OpLogicalNot, ty_bool_, emitBinop(spv::OpLogicalAnd, ty_bool_, a, b));
                case ir::OpKind::s_nor:
                case ir::OpKind::s_nor_saveexec:
                    return emitUnop(spv::OpLogicalNot, ty_bool_, emitBinop(spv::OpLogicalOr, ty_bool_, a, b));
                case ir::OpKind::s_xnor:
                case ir::OpKind::s_xnor_saveexec:
                    return emitBinop(spv::OpLogicalEqual, ty_bool_, a, b);
                case ir::OpKind::s_andn1_saveexec:
                    return emitBinop(spv::OpLogicalAnd, ty_bool_, emitUnop(spv::OpLogicalNot, ty_bool_, a), b);
                case ir::OpKind::s_orn1_saveexec:
                    return emitBinop(spv::OpLogicalOr, ty_bool_, emitUnop(spv::OpLogicalNot, ty_bool_, a), b);
                default:
                    return a;
                }
            }

            uint32_t emitU32BitwiseCombine(ir::OpKind op, uint32_t a, uint32_t b)
            {
                switch (op)
                {
                case ir::OpKind::s_and: return emitBinop(spv::OpBitwiseAnd, ty_u32_, a, b);
                case ir::OpKind::s_or: return emitBinop(spv::OpBitwiseOr, ty_u32_, a, b);
                case ir::OpKind::s_xor: return emitBinop(spv::OpBitwiseXor, ty_u32_, a, b);
                case ir::OpKind::s_andn2:
                    return emitBinop(spv::OpBitwiseAnd, ty_u32_, a, emitUnop(spv::OpNot, ty_u32_, b));
                case ir::OpKind::s_orn2:
                    return emitBinop(spv::OpBitwiseOr, ty_u32_, a, emitUnop(spv::OpNot, ty_u32_, b));
                case ir::OpKind::s_nand:
                    return emitUnop(spv::OpNot, ty_u32_, emitBinop(spv::OpBitwiseAnd, ty_u32_, a, b));
                case ir::OpKind::s_nor:
                    return emitUnop(spv::OpNot, ty_u32_, emitBinop(spv::OpBitwiseOr, ty_u32_, a, b));
                case ir::OpKind::s_xnor:
                    return emitUnop(spv::OpNot, ty_u32_, emitBinop(spv::OpBitwiseXor, ty_u32_, a, b));
                default:
                    return a;
                }
            }

            // The runtime's user-data dwords, read as the SGPRs' initial values (ResourcePlan::userData):
            // PushConstant UserData { uint data[n]; } at byte offset 4 * user_data_offset_dwords.
            void declareUserDataBlock()
            {
                uint32_t count = 0;
                for (const auto& u : plan_.user_data)
                {
                    count = std::max<uint32_t>(count, u.dword + 1u);
                }
                for (const auto& b : plan_.bindings)
                {
                    if (b.is_array)
                    {
                        count = std::max<uint32_t>(count, static_cast<uint32_t>(b.user_data_dword) + 1u);
                    }
                }
                if (hasComputeDispatchLimits())
                {
                    count = std::max<uint32_t>(count, kComputeDispatchLimitOffsetDwords + 3u);
                }
                count = std::max(count, 1u);
                const uint32_t arr = allocId();
                const uint32_t block = allocId();
                pushInst(types_consts_, spv::OpTypeArray, {arr, ty_u32_, constU32(count)});
                pushInst(types_consts_, spv::OpTypeStruct, {block, arr});
                pushInst(types_consts_, spv::OpVariable,
                          {typePtr(spv::StorageClassPushConstant, block), user_data_var_, spv::StorageClassPushConstant});
                pushInst(annotations_, spv::OpDecorate, {arr, spv::DecorationArrayStride, 4u});
                pushInst(annotations_, spv::OpMemberDecorate,
                          {block, 0u, spv::DecorationOffset, 4u * opts_.user_data_offset_dwords});
                pushInst(annotations_, spv::OpDecorate, {block, spv::DecorationBlock});
                emitName(block, "UserData");
                emitMemberName(block, 0u, "data");
                emitName(user_data_var_, "user_data");
            }

            void loadUserData()
            {
                for (const auto& u : plan_.user_data)
                {
                    if (u.sgpr >= num_sgprs_)
                    {
                        continue;
                    }
                    const uint32_t ptr = allocId();
                    pushInst(body_, spv::OpAccessChain,
                              {ty_ptr_pc_u32_, ptr, user_data_var_, constU32(0u), constU32(u.dword)});
                    writeSgprU32(ir::ValueRef::makeSgpr(u.sgpr, 1u), emitLoad(ty_u32_, ptr));
                }
            }

            void emitProlog()
            {
                if (!dual_)
                {
                    emitBankProlog();
                    return;
                }
                for (uint32_t bank = 0; bank < 2u; ++bank)
                {
                    selectBank(bank);
                    emitBankProlog();
                }
                selectBank(0u);
            }

            // LocalInvocationIndex of this lane in the guest workgroup.
            uint32_t emitLocalIndex()
            {
                return dual_ ? emitGuestThreadId() : emitLoad(ty_u32_, gfx_local_index_var_);
            }

            void emitBankProlog()
            {
                if (user_data_var_ != 0u)
                {
                    loadUserData();
                }
                if (isGraphics())
                {
                    gfxProlog();
                    return;
                }
                // Initialize v0..v2 from gl_LocalInvocationID
                std::array<uint32_t, 3> local_xyz{};
                uint32_t init_exec = const_true_;
                if (dual_)
                {
                    // The guest id of this bank's lane, decomposed over the guest workgroup shape. Lanes past the
                    // end of a partial last wave start inactive, as on the hardware.
                    const uint32_t t = emitGuestThreadId();
                    const uint32_t wx = std::max<uint32_t>(1u, opts_.workgroup_size[0]);
                    const uint32_t wy = std::max<uint32_t>(1u, opts_.workgroup_size[1]);
                    const uint32_t x = (wx == 1u) ? constU32(0u) : emitBinop(spv::OpUMod, ty_u32_, t, constU32(wx));
                    const uint32_t txy = (wx == 1u) ? t : emitBinop(spv::OpUDiv, ty_u32_, t, constU32(wx));
                    const uint32_t y = (wy == 1u) ? constU32(0u) : emitBinop(spv::OpUMod, ty_u32_, txy, constU32(wy));
                    const uint32_t z = (wy == 1u) ? txy : emitBinop(spv::OpUDiv, ty_u32_, txy, constU32(wy));
                    const uint32_t y_val = (opts_.workgroup_size[1] <= 1u && opts_.workgroup_size[2] <= 1u)
                                               ? constU32(0u)
                                               : y;
                    const uint32_t z_val = (opts_.workgroup_size[2] <= 1u) ? constU32(0u) : z;
                    local_xyz = {x, y_val, z_val};
                    emitStore(v_regs_[0], x);
                    emitStore(v_regs_[1], y_val);
                    emitStore(v_regs_[2], z_val);
                    if (dualGuestInvocations() % 64u != 0u)
                    {
                        init_exec = emitBinop(spv::OpULessThan, ty_bool_, t, constU32(dualGuestInvocations()));
                    }
                }
                else
                {
                    const uint32_t lid = emitLoad(ty_uvec3_, local_id_var_);
                    for (uint32_t c = 0; c < 3u; ++c)
                    {
                        const uint32_t comp = allocId();
                        pushInst(body_, spv::OpCompositeExtract, {ty_u32_, comp, lid, c});
                        local_xyz[c] = comp;
                        emitStore(v_regs_[c], comp);
                    }
                }

                const uint32_t c0 = constU32(0u);
                const bool need_wgid = opts_.tgid_x_en || plan_.tgid_y_en || plan_.tgid_z_en ||
                                       (hasComputeDispatchLimits() && user_data_var_ != 0u);
                const uint32_t wgid = need_wgid ? emitLoad(ty_uvec3_, workgroup_id_var_) : 0u;

                if (hasComputeDispatchLimits() && user_data_var_ != 0u)
                {
                    for (uint32_t c = 0; c < 3u; ++c)
                    {
                        const uint32_t wg_c = allocId();
                        pushInst(body_, spv::OpCompositeExtract, {ty_u32_, wg_c, wgid, c});
                        const uint32_t ws_c = std::max<uint32_t>(1u, opts_.workgroup_size[c]);
                        uint32_t gid_c = 0;
                        if (ws_c == 1u)
                        {
                            gid_c = wg_c;
                        }
                        else
                        {
                            const uint32_t base_c = emitBinop(spv::OpIMul, ty_u32_, wg_c, constU32(ws_c));
                            gid_c = emitBinop(spv::OpIAdd, ty_u32_, base_c, local_xyz[c]);
                        }
                        const uint32_t lim_ptr = allocId();
                        pushInst(body_, spv::OpAccessChain,
                                 {ty_ptr_pc_u32_, lim_ptr, user_data_var_, c0,
                                  constU32(kComputeDispatchLimitOffsetDwords + c)});
                        const uint32_t ok_c = emitBinop(spv::OpULessThan, ty_bool_, gid_c, emitLoad(ty_u32_, lim_ptr));
                        if (init_exec == const_true_)
                        {
                            init_exec = ok_c;
                        }
                        else
                        {
                            init_exec = emitBinop(spv::OpLogicalAnd, ty_bool_, init_exec, ok_c);
                        }
                    }
                }
                if (init_exec != const_true_)
                {
                    emitStore(exec_var_, init_exec);
                }

                // Initialize s4..s7 from PushConstants.params[0..3] in oracle ABI mode
                if (plan_.oracle_abi && push_const_var_ != 0u)
                {
                    for (uint32_t i = 0; i < 4u; ++i)
                    {
                        const uint32_t ptr = allocId();
                        pushInst(body_, spv::OpAccessChain, {ty_ptr_pc_u32_, ptr, push_const_var_, c0, constU32(i)});
                        // Through writeSgprU32, so a parameter pair also reads correctly as a wave mask.
                        writeSgprU32(ir::ValueRef::makeSgpr(4u + i, 1u), emitLoad(ty_u32_, ptr));
                    }
                }

                // Initialize s[opts_.user_sgprs..] from gl_WorkGroupID.{x,y,z}
                if (opts_.tgid_x_en || plan_.tgid_y_en || plan_.tgid_z_en)
                {
                    uint32_t sys_sgpr = opts_.user_sgprs;
                    auto init_wg_comp = [&](uint32_t comp_idx) {
                        if (sys_sgpr < num_sgprs_)
                        {
                            const uint32_t wg_c = allocId();
                            pushInst(body_, spv::OpCompositeExtract, {ty_u32_, wg_c, wgid, comp_idx});
                            emitStore(s_regs_[sys_sgpr], wg_c);
                            if (s_mask_[sys_sgpr] != 0u)
                            {
                                const uint32_t nz = emitBinop(spv::OpINotEqual, ty_bool_, wg_c, c0);
                                emitStore(s_mask_[sys_sgpr], nz);
                            }
                            ++sys_sgpr;
                        }
                    };
                    if (opts_.tgid_x_en) init_wg_comp(0u);
                    if (plan_.tgid_y_en) init_wg_comp(1u);
                    if (plan_.tgid_z_en) init_wg_comp(2u);
                }
            }

            struct BufRef
            {
                uint32_t var{0};
                uint32_t array_index{0}; // 0 = not a descriptor array
                bool non_uniform{false};
                bool uses_heap_typed_table{false};
                uint32_t table_entry{0}; // typed buffer table entry of a runtime-stride binding (0 = none)
            };

            uint32_t bindlessIndirVar(bool is_sampler) const
            {
                const auto* b = is_sampler ? plan_.bindlessSamplerIndir() : plan_.bindlessResourceIndir();
                if (b == nullptr)
                {
                    return 0u;
                }
                const auto it = descriptors_.find(b->binding);
                return it != descriptors_.end() ? it->second.var : 0u;
            }

            void decorateNonUniform(uint32_t id)
            {
                requireCap(spv::CapabilityShaderNonUniform);
                pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationNonUniform});
            }

            // Bindless interned pool slot: the elided descriptor fetch mapped guest heap slot -> pool slot via the
            // per-heap indirection SSBO (0 = permanent null descriptor). Clamp against the pool's max index from the
            // header so an uninitialized SGPR can never index past the descriptor buffer.
            uint32_t descriptorArrayIndex(uint8_t head_sgpr, bool non_uniform, bool is_sampler)
            {
                const uint32_t indir_var = bindlessIndirVar(is_sampler);
                uint32_t idx = constU32(0u);
                if (head_sgpr < num_sgprs_ && indir_var != 0u)
                {
                    const uint32_t max_slot = addressTableWord(indir_var, constU32(2u));
                    idx = emitGlsl2(GLSLstd450UMin, ty_u32_, emitLoad(ty_u32_, s_regs_[head_sgpr]), max_slot);
                }
                if (non_uniform)
                {
                    decorateNonUniform(idx);
                }
                return idx;
            }

            void requireNonUniformCap(ResourceKind k)
            {
                switch (k)
                {
                case ResourceKind::ssbo_ro:
                case ResourceKind::ssbo_rw:
                case ResourceKind::unknown: requireCap(spv::CapabilityStorageBufferArrayNonUniformIndexing); break;
                case ResourceKind::storage_image: requireCap(spv::CapabilityStorageImageArrayNonUniformIndexing); break;
                case ResourceKind::uniform_texel_buffer:
                    requireCap(spv::CapabilityUniformTexelBufferArrayNonUniformIndexing);
                    break;
                case ResourceKind::storage_texel_buffer:
                    requireCap(spv::CapabilityStorageTexelBufferArrayNonUniformIndexing);
                    break;
                case ResourceKind::sampled_image:
                case ResourceKind::sampler: requireCap(spv::CapabilitySampledImageArrayNonUniformIndexing); break;
                }
            }

            BufRef resolveBuffer(const ir::Instruction& ins, uint32_t fallback_binding)
            {
                uint32_t binding = fallback_binding;
                const auto* info = plan_.findInst(ins.source_offset);
                if (info != nullptr)
                {
                    if (!info->resolved)
                    {
                        return {};
                    }
                    binding = info->binding;
                }
                const auto it = descriptors_.find(binding);
                if (it == descriptors_.end() ||
                    (it->second.kind != ResourceKind::ssbo_ro && it->second.kind != ResourceKind::ssbo_rw &&
                     it->second.kind != ResourceKind::unknown))
                {
                    return {};
                }
                BufRef r{};
                r.var = it->second.var;
                if (it->second.is_array && info != nullptr)
                {
                    r.non_uniform = info->index_non_uniform;
                    const uint8_t head_sgpr =
                        (ins.op == ir::OpKind::s_buffer_load || ins.op == ir::OpKind::s_load) ? ins.sbase : ins.srsrc;
                    r.array_index = descriptorArrayIndex(head_sgpr, r.non_uniform, false);
                    if (r.non_uniform)
                    {
                        requireNonUniformCap(it->second.kind);
                    }
                }
                if (const auto* rb = plan_.findBinding(binding); rb != nullptr && rb->runtime_stride)
                {
                    if (rb->uses_heap_typed_table && heap_typed_table_var_ != 0u)
                    {
                        r.uses_heap_typed_table = true;
                        r.table_entry = r.array_index != 0u ? r.array_index : constU32(0u);
                    }
                    else if (rb->typed_table_slot != UINT32_MAX && plan_.typedBufferTable())
                    {
                        r.table_entry = constU32(rb->typed_table_slot);
                    }
                }
                return r;
            }

            uint32_t bufPtr(const BufRef& b, uint32_t dword_idx)
            {
                const uint32_t ptr = allocId();
                if (b.array_index != 0u)
                {
                    pushInst(body_, spv::OpAccessChain, {ty_ptr_sb_u32_, ptr, b.var, b.array_index, constU32(0u), dword_idx});
                    if (b.non_uniform)
                    {
                        decorateNonUniform(ptr);
                    }
                }
                else
                {
                    pushInst(body_, spv::OpAccessChain, {ty_ptr_sb_u32_, ptr, b.var, constU32(0u), dword_idx});
                }
                return ptr;
            }

            // Program word `word` (dword index from the start of the code), clamped into the embedded window.
            uint32_t loadCodeWord(uint32_t word)
            {
                if (code_base_words_ != 0u)
                {
                    word = emitBinop(spv::OpISub, ty_u32_, emitGlsl2(GLSLstd450UMax, ty_u32_, word, constU32(code_base_words_)),
                                      constU32(code_base_words_));
                }
                const uint32_t idx = emitGlsl2(GLSLstd450UMin, ty_u32_, word, constU32(code_words_ - 1u));
                return emitLoad(ty_u32_, access(typePtr(spv::StorageClassPrivate, ty_u32_), code_var_, {idx}));
            }

            bool failUnresolvedBuffer(const ir::Instruction& ins, std::string* error)
            {
                if (error != nullptr)
                {
                    *error = "Unresolved buffer descriptor (raw 64-bit VGPR address or non-SSBO binding) at offset " +
                             std::to_string(ins.source_offset);
                }
                return false;
            }

            uint32_t u64Type()
            {
                if (ty_u64_ == 0u)
                {
                    requireCap(spv::CapabilityInt64);
                    ty_u64_ = allocId();
                    pushInst(types_consts_, spv::OpTypeInt, {ty_u64_, 64u, 0u});
                }
                return ty_u64_;
            }

            uint32_t f64Type()
            {
                if (ty_f64_ == 0u)
                {
                    requireCap(spv::CapabilityFloat64);
                    ty_f64_ = allocId();
                    pushInst(types_consts_, spv::OpTypeFloat, {ty_f64_, 64u});
                }
                return ty_f64_;
            }

            uint32_t constU64(uint64_t v)
            {
                if (const auto it = u64_consts_.find(v); it != u64_consts_.end())
                {
                    return it->second;
                }
                const uint32_t id = allocId();
                pushInst(types_consts_, spv::OpConstant,
                          {u64Type(), id, static_cast<uint32_t>(v), static_cast<uint32_t>(v >> 32)});
                u64_consts_.emplace(v, id);
                return id;
            }

            // A constant of the 32- or 64-bit unsigned type `ty`.
            uint32_t constUint(uint32_t ty, uint64_t v)
            {
                return (ty == ty_u32_) ? constU32(static_cast<uint32_t>(v)) : constU64(v);
            }

            uint32_t makeU64(uint32_t lo, uint32_t hi)
            {
                const uint32_t vec = allocId();
                pushInst(body_, spv::OpCompositeConstruct, {ty_uvec2_, vec, lo, hi});
                return emitUnop(spv::OpBitcast, u64Type(), vec);
            }

            std::pair<uint32_t, uint32_t> splitU64(uint32_t v)
            {
                const uint32_t vec = emitUnop(spv::OpBitcast, ty_uvec2_, v);
                return {extract(ty_u32_, vec, 0u), extract(ty_u32_, vec, 1u)};
            }

            // Adds a module-scope variable declared after OpEntryPoint to its interface list (SPIR-V 1.4+).
            void addEntryInterface(uint32_t var)
            {
                const uint32_t wc = entry_sec_[0] >> 16;
                entry_sec_.insert(entry_sec_.begin() + wc, var);
                entry_sec_[0] = ((wc + 1u) << 16) | (entry_sec_[0] & 0xFFFFu);
            }

            // u32 word `idx` of the address table.
            uint32_t addressTableWord(uint32_t table_var, uint32_t idx)
            {
                return emitLoad(ty_u32_, access(ty_ptr_sb_u32_, table_var, {constU32(0u), idx}));
            }

            // translate_guest_address(u64 va) -> u64 device address, 0 when no table entry covers va: a binary search
            // over the address table (address_table_layout), emitted once as its own function.
            uint32_t emitTranslateGuestAddress(uint32_t va)
            {
                if (translate_fn_ == 0u)
                {
                    uses_bda_ = true;
                    requireCap(spv::CapabilityPhysicalStorageBufferAddresses);
                    const uint32_t u64 = u64Type();
                    const uint32_t fn_ty = allocId();
                    pushInst(types_consts_, spv::OpTypeFunction, {fn_ty, u64, u64});
                    const uint32_t table = descriptors_.at(plan_.addressTable()->binding).var;
                    translate_fn_ = allocId();
                    emitName(translate_fn_, "translate_guest_address");

                    std::vector<uint32_t> main_body;
                    std::swap(main_body, body_);
                    const uint32_t addr = allocId();
                    pushInst(body_, spv::OpFunction, {u64, translate_fn_, spv::FunctionControlMaskNone, fn_ty});
                    translate_control_word_ = body_.size() - 2u;
                    pushInst(body_, spv::OpFunctionParameter, {u64, addr});
                    pushInst(body_, spv::OpLabel, {allocId()});
                    const uint32_t lo_var = allocId();
                    const uint32_t hi_var = allocId();
                    pushInst(body_, spv::OpVariable, {ty_ptr_fn_u32_, lo_var, spv::StorageClassFunction});
                    pushInst(body_, spv::OpVariable, {ty_ptr_fn_u32_, hi_var, spv::StorageClassFunction});
                    using namespace address_table_layout;
                    auto qword = [&](uint32_t entry, uint32_t field) {
                        const uint32_t w = emitBinop(spv::OpIAdd, ty_u32_,
                                                      emitBinop(spv::OpIMul, ty_u32_, entry, constU32(kEntryWords)),
                                                      constU32(kHeaderWords + 2u * field));
                        return makeU64(addressTableWord(table, w),
                                        addressTableWord(table, emitBinop(spv::OpIAdd, ty_u32_, w, constU32(1u))));
                    };
                    emitStore(lo_var, constU32(0u));
                    emitStore(hi_var, addressTableWord(table, constU32(0u)));
                    const uint32_t header = allocId();
                    const uint32_t body = allocId();
                    const uint32_t cont = allocId();
                    const uint32_t merge = allocId();
                    pushInst(body_, spv::OpBranch, {header});
                    pushInst(body_, spv::OpLabel, {header});
                    const uint32_t lo = emitLoad(ty_u32_, lo_var);
                    const uint32_t hi = emitLoad(ty_u32_, hi_var);
                    const uint32_t more = emitBinop(spv::OpULessThan, ty_bool_, lo, hi);
                    pushInst(body_, spv::OpLoopMerge, {merge, cont, 0u});
                    pushInst(body_, spv::OpBranchConditional, {more, body, merge});
                    pushInst(body_, spv::OpLabel, {body});
                    // Find the last entry whose base is <= va.
                    const uint32_t mid = emitBinop(spv::OpShiftRightLogical, ty_u32_, emitBinop(spv::OpIAdd, ty_u32_, lo, hi),
                                                    constU32(1u));
                    const uint32_t le = emitBinop(spv::OpULessThanEqual, ty_bool_, qword(mid, 0u), addr);
                    emitStore(lo_var, emitSelect(ty_u32_, le, emitBinop(spv::OpIAdd, ty_u32_, mid, constU32(1u)), lo));
                    emitStore(hi_var, emitSelect(ty_u32_, le, hi, mid));
                    pushInst(body_, spv::OpBranch, {cont});
                    pushInst(body_, spv::OpLabel, {cont});
                    pushInst(body_, spv::OpBranch, {header});
                    pushInst(body_, spv::OpLabel, {merge});
                    const uint32_t found = emitLoad(ty_u32_, lo_var);
                    const uint32_t any = emitBinop(spv::OpINotEqual, ty_bool_, found, constU32(0u));
                    // The runtime sizes the table for at least one entry, so entry 0 is readable when it is empty.
                    const uint32_t idx = emitSelect(ty_u32_, any, emitBinop(spv::OpISub, ty_u32_, found, constU32(1u)),
                                                     constU32(0u));
                    const uint32_t inside = emitBinop(spv::OpLogicalAnd, ty_bool_, any,
                                                       emitBinop(spv::OpULessThan, ty_bool_, addr, qword(idx, 1u)));
                    const uint32_t result = emitSelect(u64, inside, emitBinop(spv::OpIAdd, u64, addr, qword(idx, 2u)),
                                                        constU64(0u));
                    pushInst(body_, spv::OpReturnValue, {result});
                    pushInst(body_, spv::OpFunctionEnd, {});
                    translate_control_word_ += extra_functions_.size();
                    extra_functions_.insert(extra_functions_.end(), body_.begin(), body_.end());
                    std::swap(main_body, body_);
                }
                ++translate_calls_;
                const uint32_t id = allocId();
                pushInst(body_, spv::OpFunctionCall, {u64Type(), id, translate_fn_, va});
                return id;
            }

            // Guest VA of a GLOBAL access without a binding: SGPR pair + 32-bit VGPR offset, or a 64-bit VGPR pair,
            // plus the signed instruction offset.
            uint32_t globalGuestAddress(const ir::Instruction& ins)
            {
                auto sgpr = [&](uint32_t r) { return (r < num_sgprs_) ? emitLoad(ty_u32_, s_regs_[r]) : constU32(0u); };
                auto vgpr = [&](uint32_t r) { return (r < num_vgprs_) ? emitLoad(ty_u32_, v_regs_[r]) : constU32(0u); };
                uint32_t addr = 0;
                if (globalHasSgprBase(ins))
                {
                    addr = emitBinop(spv::OpIAdd, u64Type(), makeU64(sgpr(ins.saddr), sgpr(ins.saddr + 1u)),
                                      emitUnop(spv::OpUConvert, u64Type(), vgpr(ins.vaddr)));
                }
                else
                {
                    addr = makeU64(vgpr(ins.vaddr), vgpr(ins.vaddr + 1u));
                }
                if (ins.simm != 0)
                {
                    addr = emitBinop(spv::OpIAdd, u64Type(), addr,
                                      constU64(static_cast<uint64_t>(static_cast<int64_t>(ins.simm))));
                }
                return addr;
            }

            // The intersection unit's arithmetic as measured on the Radeon (tests/bvh_reference.hpp is the CPU model
            // and the record of what the sweeps found): every f32 operation rounds toward zero and flushes denormal
            // results, so each one is an RNE operation plus its exact error (TwoSum, FMA residual), stepped one ulp
            // toward zero when the error points that way.
            uint32_t bvhNc(uint32_t id)
            {
                pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationNoContraction});
                return id;
            }

            // Comparisons are exact too, so no driver reorders them around the error terms.
            uint32_t bvhCmp(uint16_t op, uint32_t a, uint32_t b) { return bvhNc(emitBinop(op, ty_bool_, a, b)); }

            uint32_t bvhBits(uint32_t f) { return bitcastF32ToU32(f); }

            uint32_t bvhFlush(uint32_t f)
            {
                const uint32_t b = bvhBits(f);
                const uint32_t denorm = emitBinop(spv::OpIEqual, ty_bool_, laneAnd(b, 0x7F800000u), constU32(0u));
                return bitcastU32ToF32(emitSelect(ty_u32_, denorm, laneAnd(b, 0x80000000u), b));
            }

            uint32_t bvhTowardZero(uint32_t rne, uint32_t err, uint32_t a, uint32_t b)
            {
                const uint32_t bits = bvhBits(rne);
                const uint32_t opposite =
                    emitBinop(spv::OpINotEqual, ty_bool_, emitBinop(spv::OpShiftRightLogical, ty_u32_, bvhBits(err), constU32(31u)),
                               emitBinop(spv::OpShiftRightLogical, ty_u32_, bits, constU32(31u)));
                const uint32_t inf = emitUnop(spv::OpIsInf, ty_bool_, rne);
                uint32_t adj = emitBinop(spv::OpLogicalAnd, ty_bool_, bvhCmp(spv::OpFOrdNotEqual, err, constF32(0.0f)),
                                          opposite);
                adj = emitBinop(spv::OpLogicalAnd, ty_bool_, adj, bvhCmp(spv::OpFOrdNotEqual, rne, constF32(0.0f)));
                adj = emitBinop(spv::OpLogicalAnd, ty_bool_, adj, emitUnop(spv::OpLogicalNot, ty_bool_, inf));
                uint32_t r = emitSelect(ty_u32_, adj, emitBinop(spv::OpISub, ty_u32_, bits, constU32(1u)), bits);
                // Overflow of finite operands saturates at the largest finite value.
                const uint32_t finite_in = emitUnop(spv::OpLogicalNot, ty_bool_,
                                                     emitBinop(spv::OpLogicalOr, ty_bool_, emitUnop(spv::OpIsInf, ty_bool_, a),
                                                                emitUnop(spv::OpIsInf, ty_bool_, b)));
                const uint32_t ovf = emitBinop(spv::OpLogicalAnd, ty_bool_, inf, finite_in);
                r = emitSelect(ty_u32_, ovf, emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(bits, 0x80000000u), constU32(0x7F7FFFFFu)), r);
                return bvhFlush(bitcastU32ToF32(r));
            }

            uint32_t bvhAdd(uint32_t a, uint32_t b)
            {
                const uint32_t s = bvhNc(emitBinop(spv::OpFAdd, ty_f32_, a, b));
                const uint32_t bb = bvhNc(emitBinop(spv::OpFSub, ty_f32_, s, a));
                const uint32_t ea = bvhNc(emitBinop(spv::OpFSub, ty_f32_, a, bvhNc(emitBinop(spv::OpFSub, ty_f32_, s, bb))));
                const uint32_t eb = bvhNc(emitBinop(spv::OpFSub, ty_f32_, b, bb));
                return bvhTowardZero(s, bvhNc(emitBinop(spv::OpFAdd, ty_f32_, ea, eb)), a, b);
            }

            uint32_t bvhSub(uint32_t a, uint32_t b) { return bvhAdd(a, emitUnop(spv::OpFNegate, ty_f32_, b)); }

            uint32_t bvhMul(uint32_t a, uint32_t b)
            {
                const uint32_t p = bvhNc(emitBinop(spv::OpFMul, ty_f32_, a, b));
                const uint32_t err = bvhNc(emitGlsl3(GLSLstd450Fma, ty_f32_, a, b, emitUnop(spv::OpFNegate, ty_f32_, p)));
                return bvhTowardZero(p, err, a, b);
            }

            // IEEE minNum / maxNum (a NaN operand gives the other one); the sign of a zero result does not matter
            // where these are used.
            uint32_t bvhMin(uint32_t a, uint32_t b)
            {
                const uint32_t pick_b = emitBinop(spv::OpLogicalOr, ty_bool_, emitUnop(spv::OpIsNan, ty_bool_, a),
                                                   bvhCmp(spv::OpFOrdLessThan, b, a));
                return emitSelect(ty_f32_, pick_b, b, a);
            }

            uint32_t bvhMax(uint32_t a, uint32_t b)
            {
                const uint32_t pick_b = emitBinop(spv::OpLogicalOr, ty_bool_, emitUnop(spv::OpIsNan, ty_bool_, a),
                                                   bvhCmp(spv::OpFOrdGreaterThan, b, a));
                return emitSelect(ty_f32_, pick_b, b, a);
            }

            // x grown by `ulps` units in the last place, saturating at +inf; negative x is returned unchanged.
            uint32_t bvhGrow(uint32_t x, uint32_t ulps)
            {
                const uint32_t mag = laneAnd(bvhBits(x), 0x7FFFFFFFu);
                const uint32_t grown = emitGlsl2(GLSLstd450UMin, ty_u32_, emitBinop(spv::OpIAdd, ty_u32_, mag, ulps),
                                                  constU32(0x7F800000u));
                return emitSelect(ty_f32_, bvhCmp(spv::OpFOrdLessThan, x, constF32(0.0f)), x,
                                   bitcastU32ToF32(grown));
            }

            // A triangle result word: zeros are +0 and NaNs the negative default NaN.
            uint32_t bvhOutBits(uint32_t f)
            {
                const uint32_t b = emitSelect(ty_u32_, bvhCmp(spv::OpFOrdEqual, f, constF32(0.0f)),
                                               constU32(0u), bvhBits(f));
                return emitSelect(ty_u32_, emitUnop(spv::OpIsNan, ty_bool_, f), constU32(0xFFC00000u), b);
            }

            uint32_t bvhAnd(uint32_t a, uint32_t b) { return emitBinop(spv::OpLogicalAnd, ty_bool_, a, b); }
            uint32_t bvhOr(uint32_t a, uint32_t b) { return emitBinop(spv::OpLogicalOr, ty_bool_, a, b); }
            uint32_t bvhNot(uint32_t a) { return emitUnop(spv::OpLogicalNot, ty_bool_, a); }

            // Box node: four slab tests, children sorted by entry distance when the T# asks for it.
            std::array<uint32_t, 4> bvhBox(const std::array<uint32_t, 32>& w, uint32_t box32, uint32_t valid,
                                            uint32_t extent, const std::array<uint32_t, 3>& org,
                                            const std::array<uint32_t, 3>& inv, uint32_t grow_ulps, uint32_t sort)
            {
                std::array<uint32_t, 4> child{}, dist{};
                const uint32_t ext_grown = bvhGrow(extent, grow_ulps);
                for (uint32_t c = 0; c < 4; ++c)
                {
                    std::array<uint32_t, 6> h{};
                    for (uint32_t p = 0; p < 3; ++p)
                    {
                        const auto [x, y] = emitUnpackHalf2x16(w[4u + 3u * c + p]);
                        h[2u * p] = x;
                        h[2u * p + 1u] = y;
                    }
                    std::array<uint32_t, 3> tn{}, tf{};
                    for (uint32_t k = 0; k < 3; ++k)
                    {
                        const uint32_t lo = emitSelect(ty_f32_, box32, bitcastU32ToF32(w[4u + 6u * c + k]), h[k]);
                        const uint32_t hi = emitSelect(ty_f32_, box32, bitcastU32ToF32(w[4u + 6u * c + 3u + k]), h[3u + k]);
                        const uint32_t a = bvhMul(bvhSub(bvhFlush(lo), org[k]), inv[k]);
                        const uint32_t b = bvhMul(bvhSub(bvhFlush(hi), org[k]), inv[k]);
                        const uint32_t fwd = bvhCmp(spv::OpFOrdGreaterThanEqual, inv[k], constF32(0.0f));
                        tn[k] = emitSelect(ty_f32_, fwd, a, b);
                        tf[k] = emitSelect(ty_f32_, fwd, b, a);
                    }
                    const uint32_t near_t = bvhMax(bvhMax(tn[0], tn[1]), tn[2]);
                    const uint32_t far_t = bvhMin(bvhMin(tf[0], tf[1]), tf[2]);
                    const uint32_t entry = emitSelect(ty_f32_, bvhCmp(spv::OpFOrdGreaterThan, near_t, constF32(0.0f)),
                                                       near_t, constF32(0.0f));
                    uint32_t hit = bvhAnd(valid, emitBinop(spv::OpINotEqual, ty_bool_, w[c], constU32(0xFFFFFFFFu)));
                    hit = bvhAnd(hit, bvhCmp(spv::OpFOrdGreaterThanEqual, far_t, constF32(0.0f)));
                    hit = bvhAnd(hit, bvhCmp(spv::OpFOrdLessThanEqual, entry, ext_grown));
                    hit = bvhAnd(hit, bvhCmp(spv::OpFOrdLessThanEqual, near_t, bvhGrow(far_t, grow_ulps)));
                    child[c] = emitSelect(ty_u32_, hit, w[c], constU32(0xFFFFFFFFu));
                    dist[c] = emitSelect(ty_f32_, hit, entry, constF32(std::numeric_limits<float>::infinity()));
                }
                constexpr std::array<std::pair<uint32_t, uint32_t>, 5> net{{{0, 2}, {1, 3}, {0, 1}, {2, 3}, {1, 2}}};
                for (const auto& [a, b] : net)
                {
                    const uint32_t swap = bvhAnd(sort, bvhCmp(spv::OpFOrdLessThan, dist[b], dist[a]));
                    const uint32_t da = dist[a], ca = child[a];
                    dist[a] = emitSelect(ty_f32_, swap, dist[b], da);
                    dist[b] = emitSelect(ty_f32_, swap, da, dist[b]);
                    child[a] = emitSelect(ty_u32_, swap, child[b], ca);
                    child[b] = emitSelect(ty_u32_, swap, ca, child[b]);
                }
                return child;
            }

            // Triangle node: one of the four triangles over its five vertices, a watertight test in a frame whose
            // z is the largest direction axis.
            std::array<uint32_t, 4> bvhTriangle(const std::array<uint32_t, 32>& w, uint32_t kind, uint32_t valid,
                                                 const std::array<uint32_t, 3>& org_in, const std::array<uint32_t, 3>& dir_in,
                                                 uint32_t return_ij)
            {
                constexpr uint32_t tri[4][3] = {{0, 1, 2}, {1, 3, 2}, {2, 3, 4}, {2, 4, 0}};
                std::array<std::array<uint32_t, 3>, 3> p{};
                for (uint32_t v = 0; v < 3; ++v)
                {
                    for (uint32_t k = 0; k < 3; ++k)
                    {
                        uint32_t word = w[tri[0][v] * 3u + k];
                        for (uint32_t kk = 1; kk < 4; ++kk)
                        {
                            word = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, kind, constU32(kk)),
                                               w[tri[kk][v] * 3u + k], word);
                        }
                        p[v][k] = bvhFlush(bitcastU32ToF32(word));
                    }
                }
                std::array<uint32_t, 3> o0{}, d0{}, ad{};
                for (uint32_t k = 0; k < 3; ++k)
                {
                    o0[k] = bvhFlush(org_in[k]);
                    d0[k] = bvhFlush(dir_in[k]);
                    ad[k] = emitGlsl1(GLSLstd450FAbs, ty_f32_, d0[k]);
                }
                const uint32_t y_largest = bvhCmp(spv::OpFOrdLessThan, ad[0], ad[1]);
                const uint32_t z_largest =
                    bvhCmp(spv::OpFOrdLessThan, emitSelect(ty_f32_, y_largest, ad[1], ad[0]), ad[2]);
                auto rotate = [&](const std::array<uint32_t, 3>& v) {
                    std::array<uint32_t, 3> o{};
                    for (uint32_t i = 0; i < 3; ++i)
                    {
                        o[i] = emitSelect(ty_f32_, z_largest, v[i],
                                           emitSelect(ty_f32_, y_largest, v[(i + 2u) % 3u], v[(i + 1u) % 3u]));
                    }
                    return o;
                };
                const auto org = rotate(o0);
                const auto dir = rotate(d0);
                std::array<std::array<uint32_t, 3>, 3> proj{};
                for (uint32_t v = 0; v < 3; ++v)
                {
                    const auto pos = rotate(p[v]);
                    std::array<uint32_t, 3> rel{};
                    for (uint32_t k = 0; k < 3; ++k)
                    {
                        rel[k] = bvhSub(pos[k], org[k]);
                    }
                    proj[v] = {bvhSub(bvhMul(rel[0], dir[2]), bvhMul(dir[0], rel[2])),
                               bvhSub(bvhMul(rel[1], dir[2]), bvhMul(dir[1], rel[2])), rel[2]};
                }
                std::array<uint32_t, 3> edge{}, weighted{};
                for (uint32_t i = 0; i < 3; ++i)
                {
                    const auto& a = proj[(i + 1u) % 3u];
                    const auto& b = proj[(i + 2u) % 3u];
                    edge[i] = bvhSub(bvhMul(b[0], a[1]), bvhMul(b[1], a[0]));
                    weighted[i] = bvhMul(edge[i], dir[2]);
                }
                const uint32_t num = bvhAdd(bvhAdd(bvhMul(edge[0], proj[0][2]), bvhMul(edge[1], proj[1][2])),
                                             bvhMul(edge[2], proj[2][2]));
                const uint32_t den = bvhAdd(bvhAdd(weighted[0], weighted[1]), weighted[2]);
                const uint32_t zero = constF32(0.0f);
                uint32_t neg = 0, pos = 0;
                for (uint32_t i = 0; i < 3; ++i)
                {
                    const uint32_t n = bvhCmp(spv::OpFOrdLessThan, edge[i], zero);
                    const uint32_t g = bvhCmp(spv::OpFOrdGreaterThan, edge[i], zero);
                    neg = (i == 0u) ? n : bvhOr(neg, n);
                    pos = (i == 0u) ? g : bvhOr(pos, g);
                }
                const uint32_t winding = bvhCmp(spv::OpFOrdGreaterThan, den, zero);
                uint32_t missed = bvhOr(bvhAnd(neg, pos), bvhCmp(spv::OpFOrdEqual, den, zero));
                missed = bvhOr(missed, emitUnop(spv::OpIsNan, ty_bool_, num));
                missed = bvhOr(missed, emitBinop(spv::OpFOrdLessThan, ty_bool_,
                                                   emitSelect(ty_f32_, winding, num, emitUnop(spv::OpFNegate, ty_f32_, num)), zero));
                // An edge through the ray belongs to the triangle on its left (by sheared y, horizontal edges by the
                // opposite vertex).
                for (uint32_t i = 0; i < 3; ++i)
                {
                    const uint32_t f = proj[(i + 1u) % 3u][1], s = proj[(i + 2u) % 3u][1];
                    const uint32_t f0 = bvhCmp(spv::OpFOrdEqual, f, zero);
                    const uint32_t horizontal = bvhAnd(f0, bvhCmp(spv::OpFOrdEqual, s, zero));
                    const uint32_t below = bvhOr(bvhCmp(spv::OpFOrdLessThan, f, zero),
                                                  bvhAnd(f0, bvhCmp(spv::OpFOrdGreaterThan, s, zero)));
                    const uint32_t excluded =
                        emitSelect(ty_bool_, horizontal, bvhCmp(spv::OpFOrdGreaterThan, proj[i][1], zero),
                                    emitBinop(spv::OpLogicalNotEqual, ty_bool_, below, winding));
                    missed = bvhOr(missed, bvhAnd(bvhCmp(spv::OpFOrdEqual, edge[i], zero), excluded));
                }
                const uint32_t id_word = w[15];
                const uint32_t remap = emitBinop(spv::OpShiftRightLogical, ty_u32_, id_word,
                                                  emitBinop(spv::OpShiftLeftLogical, ty_u32_, kind, constU32(3u)));
                auto coord = [&](uint32_t shift) {
                    const uint32_t idx = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, remap, constU32(shift)), 3u);
                    const uint32_t f = emitSelect(ty_f32_, emitBinop(spv::OpIEqual, ty_bool_, idx, constU32(1u)), weighted[1],
                                                   emitSelect(ty_f32_, emitBinop(spv::OpIEqual, ty_bool_, idx, constU32(2u)),
                                                               weighted[2], weighted[0]));
                    return bvhOutBits(f);
                };
                const uint32_t num_bits = bvhOutBits(num);
                const uint32_t den_bits = bvhOutBits(den);
                const uint32_t inf_bits = constU32(0x7F800000u);
                const uint32_t one_bits = constU32(0x3F800000u);
                // IJ mode: a miss keeps den and gets t_num = inf with den's sign. Otherwise (inf, 1.0, id, status).
                const uint32_t ij_miss_num = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(den_bits, 0x80000000u), inf_bits);
                std::array<uint32_t, 4> ij{emitSelect(ty_u32_, missed, ij_miss_num, num_bits), den_bits, coord(0u), coord(2u)};
                std::array<uint32_t, 4> id{emitSelect(ty_u32_, missed, inf_bits, num_bits),
                                           emitSelect(ty_u32_, missed, one_bits, den_bits),
                                           emitBinop(spv::OpIAdd, ty_u32_, id_word, kind),
                                           emitSelect(ty_u32_, missed, constU32(0u), constU32(1u))};
                std::array<uint32_t, 4> out{};
                for (uint32_t i = 0; i < 4; ++i)
                {
                    out[i] = emitSelect(ty_u32_, return_ij, ij[i], id[i]);
                }
                // An invalid ray (NaN anywhere, infinite origin) misses.
                const std::array<uint32_t, 4> invalid{inf_bits, one_bits,
                                                      emitSelect(ty_u32_, return_ij, constU32(0u), constU32(0xFFFFFFFFu)),
                                                      constU32(0u)};
                for (uint32_t i = 0; i < 4; ++i)
                {
                    out[i] = emitSelect(ty_u32_, valid, out[i], invalid[i]);
                }
                return out;
            }

            // bvh_intersect(uvec4 T#, u64 node, f32 extent, vec3 origin, vec3 dir, vec3 inv_dir) -> uvec4, emitted
            // once per module. Nodes are fetched through the guest address table; an address outside it reads 0.
            uint32_t emitBvhFunction()
            {
                if (bvh_fn_ != 0u)
                {
                    return bvh_fn_;
                }
                const uint32_t u64 = u64Type();
                const uint32_t fn_ty = allocId();
                pushInst(types_consts_, spv::OpTypeFunction,
                          {fn_ty, ty_uvec4_, ty_uvec4_, u64, ty_f32_, ty_vec3_f32_, ty_vec3_f32_, ty_vec3_f32_});
                bvh_fn_ = allocId();
                emitName(bvh_fn_, "bvh_intersect");
                // The emulation computes with infinities and NaNs; without this RADV may fold comparisons and
                // selects assuming there are none (shaderSignedZeroInfNanPreserveFloat32 holds on RADV and NVIDIA).
                requireCap(spv::CapabilitySignedZeroInfNanPreserve);
                pushInst(entry_sec_, spv::OpExecutionMode, {main_fn_, spv::ExecutionModeSignedZeroInfNanPreserve, 32u});

                std::vector<uint32_t> main_body;
                std::swap(main_body, body_);
                const uint32_t p_t = allocId(), p_node = allocId(), p_ext = allocId(), p_org = allocId(),
                               p_dir = allocId(), p_inv = allocId();
                pushInst(body_, spv::OpFunction, {ty_uvec4_, bvh_fn_, spv::FunctionControlMaskNone, fn_ty});
                bvh_control_word_ = body_.size() - 2u;
                pushInst(body_, spv::OpFunctionParameter, {ty_uvec4_, p_t});
                pushInst(body_, spv::OpFunctionParameter, {u64, p_node});
                pushInst(body_, spv::OpFunctionParameter, {ty_f32_, p_ext});
                pushInst(body_, spv::OpFunctionParameter, {ty_vec3_f32_, p_org});
                pushInst(body_, spv::OpFunctionParameter, {ty_vec3_f32_, p_dir});
                pushInst(body_, spv::OpFunctionParameter, {ty_vec3_f32_, p_inv});
                pushInst(body_, spv::OpLabel, {allocId()});
                std::array<uint32_t, 32> word_vars{};
                for (auto& v : word_vars)
                {
                    v = allocId();
                    pushInst(body_, spv::OpVariable, {ty_ptr_fn_u32_, v, spv::StorageClassFunction});
                }
                std::array<uint32_t, 4> out_vars{};
                for (auto& v : out_vars)
                {
                    v = allocId();
                    pushInst(body_, spv::OpVariable, {ty_ptr_fn_u32_, v, spv::StorageClassFunction});
                }

                std::array<uint32_t, 4> t{};
                for (uint32_t i = 0; i < 4; ++i)
                {
                    t[i] = extract(ty_u32_, p_t, i);
                }
                std::array<uint32_t, 3> org{}, dir{}, inv{};
                for (uint32_t k = 0; k < 3; ++k)
                {
                    org[k] = extract(ty_f32_, p_org, k);
                    dir[k] = extract(ty_f32_, p_dir, k);
                    inv[k] = extract(ty_f32_, p_inv, k);
                }
                // T#: base [39:0] in 256-byte units, box growing ulps [62:55], sort [63], size [105:64] (nodes - 1),
                // triangle return mode [120].
                const uint32_t base = emitBinop(spv::OpShiftLeftLogical, u64, makeU64(t[0], laneAnd(t[1], 0xFFu)), constU32(8u));
                const uint32_t grow_ulps = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, t[1], constU32(23u)), 0xFFu);
                const uint32_t sort = emitBinop(spv::OpINotEqual, ty_bool_, laneAnd(t[1], 0x80000000u), constU32(0u));
                const uint32_t size = makeU64(t[2], laneAnd(t[3], 0x3FFu));
                const uint32_t return_ij = emitBinop(spv::OpINotEqual, ty_bool_, laneAnd(t[3], 1u << 24), constU32(0u));
                const uint32_t kind = laneAnd(emitUnop(spv::OpUConvert, ty_u32_, p_node), 7u);
                const uint32_t index = emitBinop(spv::OpShiftRightLogical, u64, p_node, constU32(3u));
                // The node address is a 48-bit GPU VA (RADV's own BVH pointers use the canonical upper half).
                const uint32_t addr = emitSext48(
                    emitBinop(spv::OpIAdd, u64, base, emitBinop(spv::OpShiftLeftLogical, u64, index, constU32(6u))));
                const uint32_t is_tri = emitBinop(spv::OpULessThan, ty_bool_, kind, constU32(4u));
                const uint32_t box32 = emitBinop(spv::OpIEqual, ty_bool_, kind, constU32(5u));
                const uint32_t last = emitBinop(spv::OpIAdd, u64, index, emitSelect(u64, box32, constU64(1u), constU64(0u)));
                const uint32_t in_range = bvhAnd(emitBinop(spv::OpULessThanEqual, ty_bool_, kind, constU32(5u)),
                                                  emitBinop(spv::OpULessThanEqual, ty_bool_, last, size));
                uint32_t valid = bvhNot(emitUnop(spv::OpIsNan, ty_bool_, p_ext));
                for (uint32_t k = 0; k < 3; ++k)
                {
                    valid = bvhAnd(valid, bvhNot(bvhOr(emitUnop(spv::OpIsNan, ty_bool_, org[k]), emitUnop(spv::OpIsInf, ty_bool_, org[k]))));
                    valid = bvhAnd(valid, bvhNot(bvhOr(emitUnop(spv::OpIsNan, ty_bool_, dir[k]), emitUnop(spv::OpIsNan, ty_bool_, inv[k]))));
                }

                // Out of range or node types 6 / 7: the miss result of the node kind.
                const uint32_t tri_miss_id = emitSelect(ty_u32_, return_ij, constU32(0u), constU32(0xFFFFFFFFu));
                const std::array<uint32_t, 4> miss{emitSelect(ty_u32_, is_tri, constU32(0x7F800000u), constU32(0xFFFFFFFFu)),
                                                   emitSelect(ty_u32_, is_tri, constU32(0x3F800000u), constU32(0xFFFFFFFFu)),
                                                   emitSelect(ty_u32_, is_tri, tri_miss_id, constU32(0xFFFFFFFFu)),
                                                   emitSelect(ty_u32_, is_tri, constU32(0u), constU32(0xFFFFFFFFu))};
                for (uint32_t i = 0; i < 4; ++i)
                {
                    emitStore(out_vars[i], miss[i]);
                }
                for (const uint32_t v : word_vars)
                {
                    emitStore(v, constU32(0u));
                }
                auto selection = [&](uint32_t cond, auto&& body) {
                    const uint32_t then_lbl = allocId();
                    const uint32_t merge_lbl = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                    pushInst(body_, spv::OpBranchConditional, {cond, then_lbl, merge_lbl});
                    pushInst(body_, spv::OpLabel, {then_lbl});
                    body();
                    pushInst(body_, spv::OpBranch, {merge_lbl});
                    pushInst(body_, spv::OpLabel, {merge_lbl});
                };
                const uint32_t ptr_ty = typePtr(spv::StorageClassPhysicalStorageBuffer, ty_u32_);
                auto fetch_half = [&](uint32_t va, uint32_t first) {
                    const uint32_t device = emitTranslateGuestAddress(va);
                    selection(emitBinop(spv::OpINotEqual, ty_bool_, device, constU64(0u)), [&] {
                        for (uint32_t i = 0; i < 16; ++i)
                        {
                            const uint32_t at = (i == 0u) ? device : emitBinop(spv::OpIAdd, u64, device, constU64(4u * i));
                            const uint32_t val = allocId();
                            pushInst(body_, spv::OpLoad, {ty_u32_, val, emitUnop(spv::OpConvertUToPtr, ptr_ty, at),
                                                           spv::MemoryAccessAlignedMask, 4u});
                            emitStore(word_vars[first + i], val);
                        }
                    });
                };
                selection(in_range, [&] {
                    fetch_half(addr, 0u);
                    selection(box32, [&] { fetch_half(emitSext48(emitBinop(spv::OpIAdd, u64, addr, constU64(64u))), 16u); });
                    std::array<uint32_t, 32> w{};
                    for (uint32_t i = 0; i < 32; ++i)
                    {
                        w[i] = emitLoad(ty_u32_, word_vars[i]);
                    }
                    const uint32_t tri_lbl = allocId();
                    const uint32_t box_lbl = allocId();
                    const uint32_t merge_lbl = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                    pushInst(body_, spv::OpBranchConditional, {is_tri, tri_lbl, box_lbl});
                    pushInst(body_, spv::OpLabel, {tri_lbl});
                    const auto tri_out = bvhTriangle(w, kind, valid, org, dir, return_ij);
                    for (uint32_t i = 0; i < 4; ++i)
                    {
                        emitStore(out_vars[i], tri_out[i]);
                    }
                    pushInst(body_, spv::OpBranch, {merge_lbl});
                    pushInst(body_, spv::OpLabel, {box_lbl});
                    std::array<uint32_t, 3> org_f{}, inv_f{};
                    for (uint32_t k = 0; k < 3; ++k)
                    {
                        org_f[k] = bvhFlush(org[k]);
                        inv_f[k] = bvhFlush(inv[k]);
                    }
                    const auto box_out = bvhBox(w, box32, valid, bvhFlush(p_ext), org_f, inv_f, grow_ulps, sort);
                    for (uint32_t i = 0; i < 4; ++i)
                    {
                        emitStore(out_vars[i], box_out[i]);
                    }
                    pushInst(body_, spv::OpBranch, {merge_lbl});
                    pushInst(body_, spv::OpLabel, {merge_lbl});
                });
                std::vector<uint32_t> res;
                for (const uint32_t v : out_vars)
                {
                    res.push_back(emitLoad(ty_u32_, v));
                }
                pushInst(body_, spv::OpReturnValue, {makeVector(ty_u32_, res)});
                pushInst(body_, spv::OpFunctionEnd, {});
                bvh_control_word_ += extra_functions_.size();
                extra_functions_.insert(extra_functions_.end(), body_.begin(), body_.end());
                std::swap(main_body, body_);
                return bvh_fn_;
            }

            bool emitBvhIntersect(const ir::Instruction& ins, std::string* error)
            {
                if (plan_.addressTable() == nullptr)
                {
                    return failMsg(error, "image_bvh_intersect_ray without an address table binding");
                }
                const uint32_t fn = emitBvhFunction();
                std::array<uint32_t, 4> t{};
                for (uint32_t i = 0; i < 4; ++i)
                {
                    t[i] = (ins.srsrc + i < num_sgprs_) ? emitLoad(ty_u32_, s_regs_[ins.srsrc + i]) : constU32(0u);
                }
                uint32_t slot = 0;
                const uint32_t node_lo = mimgAddr(ins, slot++);
                const uint32_t node = ins.mimg_bvh64 ? makeU64(node_lo, mimgAddr(ins, slot++))
                                                     : emitUnop(spv::OpUConvert, u64Type(), node_lo);
                const uint32_t extent = bitcastU32ToF32(mimgAddr(ins, slot++));
                std::vector<uint32_t> org, dir, inv;
                for (uint32_t k = 0; k < 3; ++k)
                {
                    org.push_back(bitcastU32ToF32(mimgAddr(ins, slot++)));
                }
                if (ins.mimg_a16)
                {
                    // dir.xy, (dir.z, inv.x), inv.yz as f16 pairs.
                    std::array<uint32_t, 6> h{};
                    for (uint32_t p = 0; p < 3; ++p)
                    {
                        const auto [lo, hi] = emitUnpackHalf2x16(mimgAddr(ins, slot++));
                        h[2u * p] = lo;
                        h[2u * p + 1u] = hi;
                    }
                    dir = {h[0], h[1], h[2]};
                    inv = {h[3], h[4], h[5]};
                }
                else
                {
                    for (uint32_t k = 0; k < 3; ++k)
                    {
                        dir.push_back(bitcastU32ToF32(mimgAddr(ins, slot++)));
                    }
                    for (uint32_t k = 0; k < 3; ++k)
                    {
                        inv.push_back(bitcastU32ToF32(mimgAddr(ins, slot++)));
                    }
                }
                uint32_t merge_lbl = 0;
                beginExecGuard(merge_lbl);
                const uint32_t res = allocId();
                pushInst(body_, spv::OpFunctionCall,
                          {ty_uvec4_, res, fn, makeVector(ty_u32_, {t[0], t[1], t[2], t[3]}), node, extent,
                           makeVector(ty_f32_, org), makeVector(ty_f32_, dir), makeVector(ty_f32_, inv)});
                ++bvh_calls_;
                for (uint32_t i = 0; i < 4; ++i)
                {
                    if (ins.vdata + i < num_vgprs_)
                    {
                        emitStore(v_regs_[ins.vdata + i], extract(ty_u32_, res, i));
                    }
                }
                endExecGuard(merge_lbl);
                return true;
            }

            // A 48-bit GPU virtual address (V# / T# base) as a canonical 64-bit one: bit 47 extends upwards.
            uint32_t emitSext48(uint32_t va)
            {
                const uint32_t u64 = u64Type();
                return emitBinop(spv::OpShiftRightArithmetic, u64, emitBinop(spv::OpShiftLeftLogical, u64, va, constU32(16u)),
                                  constU32(16u));
            }

            // SMEM byte offset: the SGPR / M0 offset operand plus the immediate.
            uint32_t smemByteOffset(const ir::Instruction& ins)
            {
                uint32_t byte_addr = constU32(0u);
                bool has_term = false;
                if (ins.src_count >= 2u && ins.src[1].type != ir::ValueRef::Kind::none &&
                    ins.src[1].type != ir::ValueRef::Kind::null_reg &&
                    !(ins.src[1].type == ir::ValueRef::Kind::imm_u32 && ins.src[1].imm == 0u))
                {
                    byte_addr = readU32(ins.src[1]);
                    has_term = true;
                }
                if (ins.simm != 0)
                {
                    const uint32_t c_off = constU32(static_cast<uint32_t>(ins.simm));
                    byte_addr = has_term ? emitBinop(spv::OpIAdd, ty_u32_, byte_addr, c_off) : c_off;
                }
                return byte_addr;
            }

            // s_load / s_buffer_load from a base the program holds at run time: the guest address (s_load: the
            // SGPR pair, s_buffer_load: the V# base) translated through the address table. s_buffer_load dwords at
            // not wholly below NUM_RECORDS read 0, as does an address outside every table entry.
            void emitSmemGuestLoad(const ir::Instruction& ins, uint32_t byte_offset)
            {
                const uint32_t u64 = u64Type();
                auto sgpr = [&](uint32_t r) { return (r < num_sgprs_) ? emitLoad(ty_u32_, s_regs_[r]) : constU32(0u); };
                const bool buffer = ins.op == ir::OpKind::s_buffer_load;
                uint32_t base = 0;
                uint32_t records = 0;
                if (buffer)
                {
                    base = emitSext48(makeU64(sgpr(ins.sbase), laneAnd(sgpr(ins.sbase + 1u), 0xFFFFu)));
                    records = sgpr(ins.sbase + 2u);
                }
                else
                {
                    base = makeU64(sgpr(ins.sbase), sgpr(ins.sbase + 1u));
                }
                uint32_t offset = 0;
                uint32_t va = 0;
                if (buffer)
                {
                    offset = laneAnd(byte_offset, ~3u);
                    va = emitBinop(spv::OpIAdd, u64, base, emitUnop(spv::OpUConvert, u64, offset));
                }
                else
                {
                    // s_load: optional unsigned 32-bit SGPR offset + signed 21-bit immediate, dword-aligned.
                    va = base;
                    if (ins.src_count >= 2u && ins.src[1].type != ir::ValueRef::Kind::none &&
                        ins.src[1].type != ir::ValueRef::Kind::null_reg &&
                        !(ins.src[1].type == ir::ValueRef::Kind::imm_u32 && ins.src[1].imm == 0u))
                    {
                        va = emitBinop(spv::OpIAdd, u64, va, emitUnop(spv::OpUConvert, u64, readU32(ins.src[1])));
                    }
                    if (ins.simm != 0)
                    {
                        va = emitBinop(spv::OpIAdd, u64, va,
                                       constU64(static_cast<uint64_t>(static_cast<int64_t>(ins.simm))));
                    }
                    va = emitBinop(spv::OpBitwiseAnd, u64, va, constU64(~uint64_t{3u}));
                }
                const uint32_t device = emitTranslateGuestAddress(va);
                const uint32_t mapped = emitBinop(spv::OpINotEqual, ty_bool_, device, constU64(0u));
                for (uint32_t k = 0; k < ins.data_dwords; ++k)
                {
                    writeSgprU32(ir::ValueRef::makeSgpr(static_cast<uint16_t>(ins.sdata + k), 1u), constU32(0u));
                }
                const uint32_t load_lbl = allocId();
                const uint32_t merge_lbl = allocId();
                pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                pushInst(body_, spv::OpBranchConditional, {mapped, load_lbl, merge_lbl});
                pushInst(body_, spv::OpLabel, {load_lbl});
                const uint32_t ptr_ty = typePtr(spv::StorageClassPhysicalStorageBuffer, ty_u32_);
                for (uint32_t k = 0; k < ins.data_dwords; ++k)
                {
                    const uint32_t at = (k == 0u) ? device : emitBinop(spv::OpIAdd, u64, device, constU64(4u * k));
                    const uint32_t ptr = emitUnop(spv::OpConvertUToPtr, ptr_ty, at);
                    uint32_t val = allocId();
                    if (ins.glc)
                    {
                        pushInst(body_, spv::OpAtomicLoad,
                                 {ty_u32_, val, ptr, constU32(spv::ScopeDevice), constU32(kMemSemAcquireDevice)});
                    }
                    else
                    {
                        pushInst(body_, spv::OpLoad, {ty_u32_, val, ptr, spv::MemoryAccessAlignedMask, 4u});
                    }
                    if (buffer)
                    {
                        const uint32_t end = emitBinop(spv::OpIAdd, ty_u32_, offset, constU32(4u * k + 4u));
                        val = emitSelect(ty_u32_, emitBinop(spv::OpULessThanEqual, ty_bool_, end, records), val,
                                          constU32(0u));
                    }
                    writeSgprU32(ir::ValueRef::makeSgpr(static_cast<uint16_t>(ins.sdata + k), 1u), val);
                }
                pushInst(body_, spv::OpBranch, {merge_lbl});
                pushInst(body_, spv::OpLabel, {merge_lbl});
            }

            // saddr is an SGPR pair (s0..s105) rather than off/null.
            static bool globalHasSgprBase(const ir::Instruction& ins) noexcept { return ins.saddr < 106u; }

            // Where a memory instruction lands: a storage-buffer binding (dword index and byte offset into it) or,
            // when `device` is set, a u64 device address reached through PhysicalStorageBuffer pointers.
            struct MemTarget
            {
                BufRef buf{};
                uint32_t binding{0};
                uint32_t dword_idx{0};
                uint32_t byte_addr{0};
                uint32_t device{0};
            };

            // A storage-buffer variable aliasing `binding` as `T data[]` (0 for bindless arrays).
            uint32_t bufferView(uint32_t binding, uint32_t elem_ty, uint32_t elem_bytes)
            {
                const auto key = std::make_pair(binding, elem_ty);
                if (const auto it = buffer_views_.find(key); it != buffer_views_.end())
                {
                    return it->second;
                }
                if (descriptors_.at(binding).is_array)
                {
                    return 0u;
                }
                const uint32_t arr = allocId();
                const uint32_t st = allocId();
                const uint32_t var = allocId();
                pushInst(types_consts_, spv::OpTypeRuntimeArray, {arr, elem_ty});
                pushInst(types_consts_, spv::OpTypeStruct, {st, arr});
                pushInst(types_consts_, spv::OpVariable, {typePtr(spv::StorageClassStorageBuffer, st), var,
                                                           spv::StorageClassStorageBuffer});
                pushInst(annotations_, spv::OpDecorate, {arr, spv::DecorationArrayStride, elem_bytes});
                pushInst(annotations_, spv::OpMemberDecorate, {st, 0u, spv::DecorationOffset, 0u});
                if (coherent_bindings_.contains(binding))
                {
                    pushInst(annotations_, spv::OpMemberDecorate, {st, 0u, spv::DecorationCoherent});
                }
                pushInst(annotations_, spv::OpDecorate, {st, spv::DecorationBlock});
                pushInst(annotations_, spv::OpDecorate, {var, spv::DecorationDescriptorSet, 0u});
                pushInst(annotations_, spv::OpDecorate, {var, spv::DecorationBinding, binding});
                addEntryInterface(var);
                buffer_views_.emplace(key, var);
                return var;
            }

            // Pointer to element `k` (of `elem_bytes`) at the target; 0 when the binding cannot be viewed as `elem_ty`.
            uint32_t targetPtr(const MemTarget& t, uint32_t elem_ty, uint32_t elem_bytes, uint32_t k)
            {
                if (t.device != 0u)
                {
                    const uint32_t u64 = u64Type();
                    uint32_t a = emitBinop(spv::OpBitwiseAnd, u64, t.device, constU64(~static_cast<uint64_t>(elem_bytes - 1u)));
                    if (k != 0u)
                    {
                        a = emitBinop(spv::OpIAdd, u64, a, constU64(static_cast<uint64_t>(k) * elem_bytes));
                    }
                    return emitUnop(spv::OpConvertUToPtr, typePtr(spv::StorageClassPhysicalStorageBuffer, elem_ty), a);
                }
                if (elem_bytes == 4u && elem_ty == ty_u32_)
                {
                    return bufPtr(t.buf, (k == 0u) ? t.dword_idx : emitBinop(spv::OpIAdd, ty_u32_, t.dword_idx, constU32(k)));
                }
                const uint32_t view = bufferView(t.binding, elem_ty, elem_bytes);
                if (view == 0u)
                {
                    return 0u;
                }
                uint32_t idx = (elem_bytes == 4u) ? t.dword_idx
                                                  : emitBinop(spv::OpShiftRightLogical, ty_u32_, t.byte_addr, constU32(3u));
                if (k != 0u)
                {
                    idx = emitBinop(spv::OpIAdd, ty_u32_, idx, constU32(k));
                }
                return access(typePtr(spv::StorageClassStorageBuffer, elem_ty), view, {constU32(0u), idx});
            }

            uint32_t targetLoad(const MemTarget& t, uint32_t ptr, bool coherent = false)
            {
                if (t.device == 0u)
                {
                    return emitLoad(ty_u32_, ptr);
                }
                const uint32_t id = allocId();
                if (coherent)
                {
                    pushInst(body_, spv::OpAtomicLoad,
                             {ty_u32_, id, ptr, constU32(spv::ScopeDevice), constU32(kMemSemAcquireDevice)});
                }
                else
                {
                    pushInst(body_, spv::OpLoad, {ty_u32_, id, ptr, spv::MemoryAccessAlignedMask, 4u});
                }
                return id;
            }

            void targetStore(const MemTarget& t, uint32_t ptr, uint32_t val, bool coherent = false)
            {
                if (t.device == 0u)
                {
                    emitStore(ptr, val);
                    return;
                }
                if (coherent)
                {
                    pushInst(body_, spv::OpAtomicStore,
                             {ptr, constU32(spv::ScopeDevice), constU32(kMemSemReleaseDevice), val});
                    return;
                }
                pushInst(body_, spv::OpStore, {ptr, val, spv::MemoryAccessAlignedMask, 4u});
            }

            // A {buffer,global}_atomic_* on the target; returns the pre-op value (u32, or u64 for `wide`).
            uint32_t emitTargetAtomic(const MemTarget& t, ir::AtomicKind kind, bool wide, uint32_t val, uint32_t cmp)
            {
                const uint32_t ity = wide ? u64Type() : ty_u32_;
                const uint32_t bytes = wide ? 8u : 4u;
                if (wide)
                {
                    requireCap(spv::CapabilityInt64Atomics);
                }
                const bool float_minmax = kind == ir::AtomicKind::fmin || kind == ir::AtomicKind::fmax;
                if (float_minmax && (wide ? opts_.features.atomic_float64_min_max : opts_.features.atomic_float32_min_max))
                {
                    const uint32_t fty = wide ? f64Type() : ty_f32_;
                    if (const uint32_t fptr = targetPtr(t, fty, bytes, 0u); fptr != 0u)
                    {
                        requireCap(wide ? spv::CapabilityAtomicFloat64MinMaxEXT : spv::CapabilityAtomicFloat32MinMaxEXT);
                        extensions_.insert("SPV_EXT_shader_atomic_float_min_max");
                        const uint32_t old_val = allocId();
                        pushInst(body_, kind == ir::AtomicKind::fmin ? spv::OpAtomicFMinEXT : spv::OpAtomicFMaxEXT,
                                  {fty, old_val, fptr, constU32(spv::ScopeDevice),
                                   constU32(kMemSemAcquireReleaseDevice), emitUnop(spv::OpBitcast, fty, val)});
                        return emitUnop(spv::OpBitcast, ity, old_val);
                    }
                }
                const uint32_t ptr = targetPtr(t, ity, bytes, 0u);
                if (ptr == 0u)
                {
                    return 0u;
                }
                return emitAtomicRmw(kind, ptr, spv::ScopeDevice, val, cmp, ity);
            }

            // Loads a descriptor (image / sampler / texel buffer) for an instruction, indexing bindless arrays.
            uint32_t loadDescriptor(uint32_t binding, bool indexed, uint8_t head_sgpr, bool non_uniform)
            {
                const auto& di = descriptors_.at(binding);
                uint32_t ptr = di.var;
                if (di.is_array)
                {
                    const uint32_t idx =
                        indexed ? descriptorArrayIndex(head_sgpr, non_uniform, di.kind == ResourceKind::sampler)
                                : constU32(0u);
                    ptr = allocId();
                    pushInst(body_, spv::OpAccessChain, {di.elem_ptr_type, ptr, di.var, idx});
                    if (non_uniform)
                    {
                        requireNonUniformCap(di.kind);
                        decorateNonUniform(ptr);
                    }
                }
                const uint32_t val = emitLoad(di.elem_type, ptr);
                if (di.is_array && non_uniform)
                {
                    decorateNonUniform(val);
                }
                return val;
            }

            // Address component j following `whole` full-dword operands (offset/bias/z-compare). With A16 the
            // components are packed two per dword (16-bit ints, or f16 widened to f32 bits when as_float).
            uint32_t mimgComp(const ir::Instruction& ins, uint32_t whole, uint32_t j, bool as_float)
            {
                if (!ins.mimg_a16)
                {
                    return mimgAddr(ins, whole + j);
                }
                const uint32_t w = mimgAddr(ins, whole + j / 2u);
                if (as_float)
                {
                    const auto [lo, hi] = emitUnpackHalf2x16(w);
                    return bitcastF32ToU32(((j & 1u) != 0u) ? hi : lo);
                }
                return laneAnd(((j & 1u) != 0u) ? emitBinop(spv::OpShiftRightLogical, ty_u32_, w, constU32(16u)) : w,
                                0xFFFFu);
            }

            // GFX10 cube sampling takes face-projected (s, t, face) as produced by v_cube{sc,tc,ma,id}_f32
            // (s, t in [1, 2]); Vulkan wants a direction vector, so invert the projection per face.
            uint32_t emitCubeDirection(const std::vector<uint32_t>& stf)
            {
                const uint32_t u = emitBinop(spv::OpFMul, ty_f32_, emitBinop(spv::OpFSub, ty_f32_, stf[0], constF32(1.5f)),
                                              constF32(2.0f));
                const uint32_t v = emitBinop(spv::OpFMul, ty_f32_, emitBinop(spv::OpFSub, ty_f32_, stf[1], constF32(1.5f)),
                                              constF32(2.0f));
                // Cube arrays encode slice * 8 + face; the array slice is dropped (non-arrayed cube view).
                const uint32_t face =
                    laneAnd(emitUnop(spv::OpConvertFToU, ty_u32_, emitGlsl1(GLSLstd450RoundEven, ty_f32_, stf[2])), 7u);
                const uint32_t nu = emitUnop(spv::OpFNegate, ty_f32_, u);
                const uint32_t nv = emitUnop(spv::OpFNegate, ty_f32_, v);
                const uint32_t one = constF32(1.0f);
                const uint32_t mone = constF32(-1.0f);
                // Rows: +X, -X, +Y, -Y, +Z, -Z.
                const std::array<std::array<uint32_t, 3>, 6> dirs{{
                    {one, nv, nu}, {mone, nv, u}, {u, one, v}, {u, mone, nv}, {u, nv, one}, {nu, nv, mone},
                }};
                std::array<uint32_t, 3> c{dirs[5][0], dirs[5][1], dirs[5][2]};
                for (int f = 4; f >= 0; --f)
                {
                    const uint32_t is_f = emitBinop(spv::OpIEqual, ty_bool_, face, constU32(static_cast<uint32_t>(f)));
                    for (size_t k = 0; k < 3; ++k)
                    {
                        c[k] = emitSelect(ty_f32_, is_f, dirs[static_cast<size_t>(f)][k], c[k]);
                    }
                }
                return makeVector(ty_f32_, {c[0], c[1], c[2]});
            }

            // Direction-space gradient of a cube sample whose face-space (s, t) derivatives are (ds, dt). The direction
            // from emitCubeDirection has a unit major axis, so the in-face components move by 2 * ds / 2 * dt and
            // the major one not at all; the driver's projection back to face space (Mesa ac_nir prepare_cube_coords:
            // deriv_sc / |2 ma|, deriv_ma = 0) then recovers ds / dt exactly.
            uint32_t emitCubeGradient(uint32_t face_coord, uint32_t ds, uint32_t dt)
            {
                const uint32_t du = emitBinop(spv::OpFMul, ty_f32_, ds, constF32(2.0f));
                const uint32_t dv = emitBinop(spv::OpFMul, ty_f32_, dt, constF32(2.0f));
                const uint32_t face =
                    laneAnd(emitUnop(spv::OpConvertFToU, ty_u32_, emitGlsl1(GLSLstd450RoundEven, ty_f32_, face_coord)), 7u);
                const uint32_t ndu = emitUnop(spv::OpFNegate, ty_f32_, du);
                const uint32_t ndv = emitUnop(spv::OpFNegate, ty_f32_, dv);
                const uint32_t zero = constF32(0.0f);
                // Rows: +X, -X, +Y, -Y, +Z, -Z (the derivatives of emitCubeDirection's rows).
                const std::array<std::array<uint32_t, 3>, 6> rows{{
                    {zero, ndv, ndu}, {zero, ndv, du}, {du, zero, dv}, {du, zero, ndv}, {du, ndv, zero}, {ndu, ndv, zero},
                }};
                std::array<uint32_t, 3> c{rows[5][0], rows[5][1], rows[5][2]};
                for (int f = 4; f >= 0; --f)
                {
                    const uint32_t is_f = emitBinop(spv::OpIEqual, ty_bool_, face, constU32(static_cast<uint32_t>(f)));
                    for (size_t k = 0; k < 3; ++k)
                    {
                        c[k] = emitSelect(ty_f32_, is_f, rows[static_cast<size_t>(f)][k], c[k]);
                    }
                }
                return makeVector(ty_f32_, {c[0], c[1], c[2]});
            }

            uint32_t constI32(int32_t v)
            {
                const auto bits = static_cast<uint32_t>(v);
                if (const auto it = i32_consts_.find(bits); it != i32_consts_.end())
                {
                    return it->second;
                }
                const uint32_t id = allocId();
                pushInst(types_consts_, spv::OpConstant, {ty_i32_, id, bits});
                i32_consts_.emplace(bits, id);
                return id;
            }

            uint32_t constIvec(const std::vector<int32_t>& v)
            {
                if (v.size() == 1u)
                {
                    return constI32(v[0]);
                }
                const uint32_t vty = (v.size() == 2u) ? ty_ivec2_ : ((v.size() == 3u) ? ty_ivec3_ : ty_ivec4_);
                std::vector<uint32_t> ops{vty, allocId()};
                for (const int32_t c : v)
                {
                    ops.push_back(constI32(c));
                }
                types_consts_.push_back((static_cast<uint32_t>(1u + ops.size()) << 16) | spv::OpConstantComposite);
                types_consts_.insert(types_consts_.end(), ops.begin(), ops.end());
                return ops[1];
            }

            // MIMG texel offsets: 6-bit signed fields at bits [5:0], [13:8], [21:16] of the offset dword.
            std::vector<uint32_t> unpackTexelOffsetLanes(uint32_t offset_dw, uint32_t n)
            {
                std::vector<uint32_t> oc;
                for (uint32_t i = 0; i < n; ++i)
                {
                    uint32_t f = emitBinop(spv::OpShiftLeftLogical, ty_u32_, offset_dw, constU32(26u - 8u * i));
                    f = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, f, constU32(26u));
                    oc.push_back(emitUnop(spv::OpBitcast, ty_i32_, f));
                }
                return oc;
            }

            uint32_t unpackTexelOffsets(uint32_t offset_dw, uint32_t n)
            {
                return makeVector(ty_i32_, unpackTexelOffsetLanes(offset_dw, n));
            }

            // The value `reg` holds at `at` when a v_mov_b32 of an immediate in the same block sets it and nothing in
            // between may overwrite it (sample offsets must be constants in Vulkan; the compiler materializes them so).
            std::optional<uint32_t> constantVgprBefore(const ir::Instruction& at, uint32_t reg) const
            {
                for (const auto& bb : prog_.blocks)
                {
                    const auto it = std::find_if(bb.insts.begin(), bb.insts.end(), [&](const ir::Instruction& i) {
                        return i.source_offset == at.source_offset;
                    });
                    if (it == bb.insts.end())
                    {
                        continue;
                    }
                    for (auto p = std::make_reverse_iterator(it); p != bb.insts.rend(); ++p)
                    {
                        if (p->op == ir::OpKind::v_mov && p->dst.type == ir::ValueRef::Kind::vgpr && p->dst.reg == reg &&
                            p->src[0].type == ir::ValueRef::Kind::imm_u32 && !p->has_dpp16 && !p->has_dpp8 &&
                            !p->has_sdwa && !p->src[0].neg && !p->src[0].abs)
                        {
                            return p->src[0].imm;
                        }
                        if (ir::mayWriteVgpr(*p, reg))
                        {
                            return std::nullopt;
                        }
                    }
                    return std::nullopt;
                }
                return std::nullopt;
            }

            // gather4_l without VK_AMD_texture_gather_bias_lod: the 2x2 footprint at level
            // n = clamp(floor(lod + 0.5), 0, levels - 1) is read with four explicit-LOD samples at texel centers.
            // Point and bilinear filtering return the texel unchanged there, so the result matches the hardware
            // gather except near integer u * w - 0.5, for fractional LODs, and for sampler LOD bias or clamp.
            std::array<uint32_t, 4> emitGatherLodFallback(uint32_t si, uint32_t img, const std::vector<uint32_t>& fc,
                                                             uint32_t lod, uint32_t offset_dw,
                                                             std::optional<uint32_t> const_offset, uint32_t component,
                                                             uint32_t vec4_ty, SampledType st, bool non_uniform)
            {
                requireCap(spv::CapabilityImageQuery);
                const bool arrayed = fc.size() > 2u;
                const uint32_t levels = allocId();
                pushInst(body_, spv::OpImageQueryLevels, {ty_u32_, levels, img});
                const uint32_t rounded = emitGlsl1(GLSLstd450Floor, ty_f32_, emitBinop(spv::OpFAdd, ty_f32_, lod, constF32(0.5f)));
                const uint32_t level_f = emitGlsl3(GLSLstd450FClamp, ty_f32_, rounded, constF32(0.0f),
                                                    emitUnop(spv::OpConvertUToF, ty_f32_,
                                                              emitBinop(spv::OpISub, ty_u32_, levels, constU32(1u))));
                const uint32_t level = emitUnop(spv::OpConvertFToU, ty_u32_, level_f);
                const uint32_t size = allocId();
                pushInst(body_, spv::OpImageQuerySizeLod, {arrayed ? ty_uvec3_ : ty_uvec2_, size, img, level});
                std::array<uint32_t, 2> centers0{};
                std::array<uint32_t, 2> centers1{};
                std::vector<uint32_t> off;
                if (const_offset.has_value())
                {
                    for (uint32_t i = 0; i < 2u; ++i)
                    {
                        off.push_back(constF32(static_cast<float>(static_cast<int32_t>(sext6(*const_offset >> (8u * i))))));
                    }
                }
                else if (offset_dw != 0u)
                {
                    for (const uint32_t o : unpackTexelOffsetLanes(offset_dw, 2u))
                    {
                        off.push_back(emitUnop(spv::OpConvertSToF, ty_f32_, o));
                    }
                }
                for (uint32_t i = 0; i < 2u; ++i)
                {
                    const uint32_t extent = emitUnop(spv::OpConvertUToF, ty_f32_, extract(ty_u32_, size, i));
                    const uint32_t scaled = emitBinop(spv::OpFSub, ty_f32_, emitBinop(spv::OpFMul, ty_f32_, fc[i], extent),
                                                       constF32(0.5f));
                    uint32_t first = emitGlsl1(GLSLstd450Floor, ty_f32_, scaled);
                    if (!off.empty())
                    {
                        first = emitBinop(spv::OpFAdd, ty_f32_, first, off[i]);
                    }
                    centers0[i] = emitBinop(spv::OpFDiv, ty_f32_, emitBinop(spv::OpFAdd, ty_f32_, first, constF32(0.5f)), extent);
                    centers1[i] = emitBinop(spv::OpFDiv, ty_f32_, emitBinop(spv::OpFAdd, ty_f32_, first, constF32(1.5f)), extent);
                }
                // Gather order: x = (i0, j1), y = (i1, j1), z = (i1, j0), w = (i0, j0).
                const std::array<std::pair<uint32_t, uint32_t>, 4> taps{{
                    {centers0[0], centers1[1]}, {centers1[0], centers1[1]}, {centers1[0], centers0[1]}, {centers0[0], centers0[1]},
                }};
                std::array<uint32_t, 4> out{};
                for (size_t t = 0; t < taps.size(); ++t)
                {
                    std::vector<uint32_t> c{taps[t].first, taps[t].second};
                    if (arrayed)
                    {
                        c.push_back(fc[2]);
                    }
                    const uint32_t texel = allocId();
                    pushInst(body_, spv::OpImageSampleExplicitLod,
                              {vec4_ty, texel, si, makeVector(ty_f32_, c), spv::ImageOperandsLodMask, level_f});
                    if (non_uniform)
                    {
                        decorateNonUniform(texel);
                    }
                    out[t] = texelToU32(texel, st)[component];
                }
                return out;
            }

            // Returns the address dword for MIMG address slot `slot`.
            uint32_t mimgAddr(const ir::Instruction& ins, uint32_t slot)
            {
                const uint32_t reg = (slot < ins.mimg_addr_regs.size()) ? ins.mimg_addr_regs[slot] : 0u;
                return emitLoad(ty_u32_, v_regs_[std::min<uint32_t>(reg, num_vgprs_ - 1u)]);
            }

            uint32_t makeVector(uint32_t scalar_ty, const std::vector<uint32_t>& comps)
            {
                if (comps.size() == 1u)
                {
                    return comps[0];
                }
                uint32_t vty = 0;
                const size_t n = comps.size();
                if (scalar_ty == ty_u32_) vty = (n == 2) ? ty_uvec2_ : ((n == 3) ? ty_uvec3_ : ty_uvec4_);
                else if (scalar_ty == ty_i32_) vty = (n == 2) ? ty_ivec2_ : ((n == 3) ? ty_ivec3_ : ty_ivec4_);
                else vty = (n == 2) ? ty_vec2_f32_ : ((n == 3) ? ty_vec3_f32_ : ty_vec4_f32_);
                const uint32_t id = allocId();
                std::vector<uint32_t> ops{vty, id};
                ops.insert(ops.end(), comps.begin(), comps.end());
                body_.push_back((static_cast<uint32_t>(1u + ops.size()) << 16) | spv::OpCompositeConstruct);
                body_.insert(body_.end(), ops.begin(), ops.end());
                return id;
            }

            uint32_t extract(uint32_t ty, uint32_t composite, uint32_t index)
            {
                const uint32_t id = allocId();
                pushInst(body_, spv::OpCompositeExtract, {ty, id, composite, index});
                return id;
            }

            // Writes the dmask-selected channels of a 4-component texel result into consecutive VGPRs
            // (D16: two 16-bit channels per VGPR).
            void storeTexelReg(uint32_t reg, uint32_t val)
            {
                const uint16_t r = static_cast<uint16_t>(std::min<uint32_t>(reg, num_vgprs_ - 1u));
                if (texel_write_masked_)
                {
                    writeVgprU32(r, val);
                }
                else
                {
                    emitStore(v_regs_[r], val);
                }
            }

            void writeTexelResult(const ir::Instruction& ins, const std::array<uint32_t, 4>& comps_u32, bool is_float)
            {
                std::vector<uint32_t> vals;
                const uint8_t dmask = (ins.mimg_dmask != 0u) ? ins.mimg_dmask : 0x1u;
                for (uint32_t ch = 0; ch < 4u; ++ch)
                {
                    if (((dmask >> ch) & 1u) != 0u)
                    {
                        vals.push_back(comps_u32[ch]);
                    }
                }
                uint32_t reg = ins.vdata;
                if (!ins.mimg_d16)
                {
                    for (const uint32_t v : vals)
                    {
                        storeTexelReg(reg++, v);
                    }
                }
                else
                {
                    for (size_t i = 0; i < vals.size(); i += 2)
                    {
                        const uint32_t lo = vals[i];
                        const uint32_t hi = (i + 1 < vals.size()) ? vals[i + 1] : constU32(0u);
                        uint32_t packed = 0;
                        if (is_float)
                        {
                            packed = emitPackHalf2x16(bitcastU32ToF32(lo), bitcastU32ToF32(hi));
                        }
                        else
                        {
                            packed = packU16x2(lo, hi);
                        }
                        storeTexelReg(reg++, packed);
                    }
                }
                // TFE/LWE status dword: report "resident" (0).
                const uint32_t channel_regs = ins.mimg_d16 ? static_cast<uint32_t>((vals.size() + 1u) / 2u)
                                                           : static_cast<uint32_t>(vals.size());
                if (ins.data_dwords > channel_regs)
                {
                    storeTexelReg(reg, constU32(0u));
                }
            }

            // Reads the dmask-selected store data channels (missing channels are 0) as raw u32 bits.
            std::array<uint32_t, 4> readTexelData(const ir::Instruction& ins)
            {
                std::array<uint32_t, 4> comps{constU32(0u), constU32(0u), constU32(0u), constU32(0u)};
                const uint8_t dmask = (ins.mimg_dmask != 0u) ? ins.mimg_dmask : 0x1u;
                uint32_t reg = ins.vdata;
                uint32_t half = 0;
                uint32_t cur = 0;
                for (uint32_t ch = 0; ch < 4u; ++ch)
                {
                    if (((dmask >> ch) & 1u) == 0u)
                    {
                        continue;
                    }
                    if (!ins.mimg_d16)
                    {
                        comps[ch] = emitLoad(ty_u32_, v_regs_[std::min<uint32_t>(reg++, num_vgprs_ - 1u)]);
                        continue;
                    }
                    if (half == 0u)
                    {
                        cur = emitLoad(ty_u32_, v_regs_[std::min<uint32_t>(reg++, num_vgprs_ - 1u)]);
                    }
                    const auto [lo, hi] = emitUnpackHalf2x16(cur);
                    comps[ch] = bitcastF32ToU32(half == 0u ? lo : hi);
                    half ^= 1u;
                }
                return comps;
            }

            uint32_t emitMubufDwordIdx(const ir::Instruction& ins, uint32_t stride_bytes, const BufRef& buf)
            {
                return emitBinop(spv::OpShiftRightLogical, ty_u32_, emitMubufByteAddr(ins, stride_bytes, buf),
                                  constU32(2u));
            }

            // An idxen access without a traced stride to a runtime-stride binding scales the index by the stride in
            // its V# word 1, from the typed buffer table.
            uint32_t emitMubufByteAddr(const ir::Instruction& ins, uint32_t stride_bytes, const BufRef& buf)
            {
                if (buf.table_entry == 0u || !ins.mubuf_idxen || stride_bytes != 0u)
                {
                    return emitMubufByteAddr(ins, stride_bytes);
                }
                const uint32_t table = buf.uses_heap_typed_table
                                           ? heap_typed_table_var_
                                           : descriptors_.at(plan_.typedBufferTable()->binding).var;
                const uint32_t vw1 = addressTableWord(
                    table, emitBinop(spv::OpIMul, ty_u32_, buf.table_entry, constU32(typed_buffer_table_layout::kEntryWords)));
                const uint32_t stride = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw1, constU32(16u)), 0x3FFFu);
                return emitMubufByteAddr(ins, 0u, stride);
            }

            // `stride_id`, when nonzero, is the stride as a run-time value (from the typed buffer table).
            uint32_t emitMubufByteAddr(const ir::Instruction& ins, uint32_t stride_bytes, uint32_t stride_id = 0u)
            {
                uint32_t byte_addr = constU32(0u);
                bool has_term = false;
                auto scale = [&](uint32_t idx_val) {
                    if (stride_id != 0u)
                    {
                        return emitBinop(spv::OpIMul, ty_u32_, idx_val, stride_id);
                    }
                    const uint32_t stride = (stride_bytes > 0u) ? stride_bytes : 4u;
                    return (stride == 1u) ? idx_val : emitBinop(spv::OpIMul, ty_u32_, idx_val, constU32(stride));
                };

                if (ins.mubuf_idxen && ins.mubuf_offen)
                {
                    const uint32_t idx_val = emitLoad(ty_u32_, v_regs_[ins.vaddr]);
                    const uint32_t off_val = emitLoad(ty_u32_, v_regs_[ins.vaddr + 1u]);
                    byte_addr = emitBinop(spv::OpIAdd, ty_u32_, scale(idx_val), off_val);
                    has_term = true;
                }
                else if (ins.mubuf_idxen)
                {
                    byte_addr = scale(emitLoad(ty_u32_, v_regs_[ins.vaddr]));
                    has_term = true;
                }
                else if (ins.mubuf_offen)
                {
                    byte_addr = emitLoad(ty_u32_, v_regs_[ins.vaddr]);
                    has_term = true;
                }

                if (ins.mubuf_offset != 0u)
                {
                    const uint32_t c_off = constU32(ins.mubuf_offset);
                    byte_addr = has_term ? emitBinop(spv::OpIAdd, ty_u32_, byte_addr, c_off) : c_off;
                    has_term = true;
                }

                if (ins.src_count >= 3u && ins.src[2].type != ir::ValueRef::Kind::none &&
                    ins.src[2].type != ir::ValueRef::Kind::null_reg &&
                    !(ins.src[2].type == ir::ValueRef::Kind::imm_u32 && ins.src[2].imm == 0u))
                {
                    const uint32_t soff = readU32(ins.src[2]);
                    byte_addr = has_term ? emitBinop(spv::OpIAdd, ty_u32_, byte_addr, soff) : soff;
                }
                return byte_addr;
            }

            // GFX10 unified buffer format (BUF_FMT) decomposition.
            enum class NumKind : uint8_t
            {
                unorm,
                snorm,
                uscaled,
                sscaled,
                uint,
                sint,
                flt,
            };

            struct BufFormat
            {
                uint8_t channels{0};
                std::array<uint8_t, 4> bits{};
                std::array<uint8_t, 4> shift{}; // bit offset of each channel inside the element
                uint8_t bytes{0};
                NumKind kind{NumKind::uint};
            };

            static std::optional<BufFormat> decodeBufFormat(uint32_t fmt) noexcept
            {
                static constexpr NumKind k7[] = {NumKind::unorm, NumKind::snorm, NumKind::uscaled, NumKind::sscaled,
                                                  NumKind::uint,  NumKind::sint,  NumKind::flt};
                static constexpr NumKind k3[] = {NumKind::uint, NumKind::sint, NumKind::flt};
                auto uniform = [](uint8_t ch, uint8_t bits, NumKind k) {
                    BufFormat f{};
                    f.channels = ch;
                    f.kind = k;
                    f.bytes = static_cast<uint8_t>(ch * bits / 8u);
                    for (uint8_t i = 0; i < ch; ++i)
                    {
                        f.bits[i] = bits;
                        f.shift[i] = static_cast<uint8_t>(i * bits);
                    }
                    return f;
                };
                auto packed = [](std::array<uint8_t, 4> bits, uint8_t ch, NumKind k) {
                    BufFormat f{};
                    f.channels = ch;
                    f.kind = k;
                    f.bytes = 4u;
                    uint8_t off = 0;
                    for (uint8_t i = 0; i < ch; ++i)
                    {
                        f.bits[i] = bits[i];
                        f.shift[i] = off;
                        off = static_cast<uint8_t>(off + bits[i]);
                    }
                    return f;
                };
                if (fmt >= 1u && fmt <= 6u) return uniform(1u, 8u, k7[fmt - 1u]);
                if (fmt >= 7u && fmt <= 13u) return uniform(1u, 16u, k7[fmt - 7u]);
                if (fmt >= 14u && fmt <= 19u) return uniform(2u, 8u, k7[fmt - 14u]);
                if (fmt >= 20u && fmt <= 22u) return uniform(1u, 32u, k3[fmt - 20u]);
                if (fmt >= 23u && fmt <= 29u) return uniform(2u, 16u, k7[fmt - 23u]);
                // Packed names list channels from the most significant end: 10_11_11 = X:11 Y:11 Z:10.
                if (fmt >= 30u && fmt <= 36u) return packed({11u, 11u, 10u, 0u}, 3u, k7[fmt - 30u]);
                if (fmt >= 37u && fmt <= 43u) return packed({10u, 11u, 11u, 0u}, 3u, k7[fmt - 37u]);
                if (fmt >= 44u && fmt <= 49u) return packed({2u, 10u, 10u, 10u}, 4u, k7[fmt - 44u]);
                if (fmt >= 50u && fmt <= 55u) return packed({10u, 10u, 10u, 2u}, 4u, k7[fmt - 50u]);
                if (fmt >= 56u && fmt <= 61u) return uniform(4u, 8u, k7[fmt - 56u]);
                if (fmt >= 62u && fmt <= 64u) return uniform(2u, 32u, k3[fmt - 62u]);
                if (fmt >= 65u && fmt <= 71u) return uniform(4u, 16u, k7[fmt - 65u]);
                if (fmt >= 72u && fmt <= 74u) return uniform(3u, 32u, k3[fmt - 72u]);
                if (fmt >= 75u && fmt <= 77u) return uniform(4u, 32u, k3[fmt - 75u]);
                return std::nullopt;
            }

            // Exactly rounded x / d for integer-valued x (|x| < 2^24): reciprocal estimate plus one FMA
            // Newton step, which is correctly rounded for these operand ranges.
            uint32_t emitExactDiv(uint32_t x, float d)
            {
                const uint32_t r = constF32(1.0f / d);
                const uint32_t q = emitBinop(spv::OpFMul, ty_f32_, x, r);
                const uint32_t nq = emitUnop(spv::OpFNegate, ty_f32_, q);
                const uint32_t e = emitGlsl3(GLSLstd450Fma, ty_f32_, nq, constF32(d), x);
                const uint32_t res = emitGlsl3(GLSLstd450Fma, ty_f32_, e, r, q);
                // Keep drivers from re-associating the Newton step.
                for (const uint32_t id : {q, nq, e, res})
                {
                    pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationNoContraction});
                }
                return res;
            }

            // Decodes an unsigned small float (5-bit exponent, `mbits` mantissa) or IEEE half to f32 bits.
            uint32_t emitSmallFloatToF32(uint32_t raw, uint32_t mbits, bool has_sign)
            {
                const uint32_t mant = laneAnd(raw, (1u << mbits) - 1u);
                const uint32_t exp = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, raw, constU32(mbits)), 0x1Fu);
                const uint32_t norm = emitBinop(spv::OpBitwiseOr, ty_u32_,
                                                 emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                                                            emitBinop(spv::OpIAdd, ty_u32_, exp, constU32(112u)),
                                                            constU32(23u)),
                                                 emitBinop(spv::OpShiftLeftLogical, ty_u32_, mant, constU32(23u - mbits)));
                const uint32_t special = emitBinop(spv::OpBitwiseOr, ty_u32_, constU32(0x7F800000u),
                                                    emitBinop(spv::OpShiftLeftLogical, ty_u32_, mant, constU32(23u - mbits)));
                // Denormal: mant * 2^(-14 - mbits), exact in f32.
                const uint32_t denorm = bitcastF32ToU32(
                    emitBinop(spv::OpFMul, ty_f32_, emitUnop(spv::OpConvertUToF, ty_f32_, mant),
                               constF32(std::ldexp(1.0f, -14 - static_cast<int>(mbits)))));
                uint32_t r = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, exp, constU32(31u)), special, norm);
                r = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, exp, constU32(0u)), denorm, r);
                if (has_sign)
                {
                    const uint32_t sign = emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                                                     laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, raw,
                                                                         constU32(mbits + 5u)),
                                                              1u),
                                                     constU32(31u));
                    r = emitBinop(spv::OpBitwiseOr, ty_u32_, r, sign);
                }
                return r;
            }

            // Converts one raw channel (already shifted down, `bits` wide) to the 32-bit register value.
            uint32_t emitChannelToReg(uint32_t raw, uint32_t bits, NumKind k)
            {
                auto sext = [&](uint32_t v) {
                    if (bits >= 32u) return v;
                    const uint32_t sh = constU32(32u - bits);
                    return emitBinop(spv::OpShiftRightArithmetic, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, sh), sh);
                };
                switch (k)
                {
                case NumKind::uint: return raw;
                case NumKind::sint: return sext(raw);
                case NumKind::uscaled: return bitcastF32ToU32(emitUnop(spv::OpConvertUToF, ty_f32_, raw));
                case NumKind::sscaled: return bitcastF32ToU32(emitUnop(spv::OpConvertSToF, ty_f32_, sext(raw)));
                case NumKind::unorm:
                {
                    if (bits >= 32u) return bitcastF32ToU32(emitUnop(spv::OpConvertUToF, ty_f32_, raw));
                    const float maxv = static_cast<float>((1u << bits) - 1u);
                    return bitcastF32ToU32(emitExactDiv(emitUnop(spv::OpConvertUToF, ty_f32_, raw), maxv));
                }
                case NumKind::snorm:
                {
                    const float maxv = static_cast<float>((1u << (bits - 1u)) - 1u);
                    const uint32_t q = emitExactDiv(emitUnop(spv::OpConvertSToF, ty_f32_, sext(raw)), maxv);
                    return bitcastF32ToU32(emitGlsl2(GLSLstd450FMax, ty_f32_, q, constF32(-1.0f)));
                }
                case NumKind::flt:
                    if (bits == 32u) return raw;
                    if (bits == 16u) return emitSmallFloatToF32(raw, 10u, true);
                    return emitSmallFloatToF32(raw, bits - 5u, false);
                }
                return raw;
            }

            // f32 bits -> f16 bits with round-toward-zero (overflow clamps to max finite), done in integer ops so
            // the result does not depend on the driver's packHalf2x16 rounding.
            uint32_t emitF32ToF16Rtz(uint32_t u)
            {
                const uint32_t sign = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, u, constU32(16u)), 0x8000u);
                const uint32_t exp8 = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, u, constU32(23u)), 0xFFu);
                const uint32_t frac = laneAnd(u, 0x7FFFFFu);
                const uint32_t e = emitBinop(spv::OpISub, ty_u32_, exp8, constU32(127u)); // signed
                auto s_lt = [&](uint32_t a, int32_t b) {
                    return emitBinop(spv::OpSLessThan, ty_bool_, a, constU32(static_cast<uint32_t>(b)));
                };
                const uint32_t normal = emitBinop(
                    spv::OpBitwiseOr, ty_u32_,
                    emitBinop(spv::OpShiftLeftLogical, ty_u32_, emitBinop(spv::OpIAdd, ty_u32_, e, constU32(15u)),
                               constU32(10u)),
                    emitBinop(spv::OpShiftRightLogical, ty_u32_, frac, constU32(13u)));
                const uint32_t den_shift = emitBinop(spv::OpISub, ty_u32_, constU32(0xFFFFFFFFu), e); // -e - 1
                const uint32_t denorm = emitBinop(spv::OpShiftRightLogical, ty_u32_,
                                                   emitBinop(spv::OpBitwiseOr, ty_u32_, frac, constU32(0x800000u)),
                                                   den_shift);
                const uint32_t nan_inf = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, frac, constU32(0u)),
                                                     constU32(0x7C00u),
                                                     emitBinop(spv::OpBitwiseOr, ty_u32_, constU32(0x7E00u),
                                                                emitBinop(spv::OpShiftRightLogical, ty_u32_, frac, constU32(13u))));
                uint32_t mag = normal;
                mag = emitSelect(ty_u32_, s_lt(e, -14), denorm, mag);
                mag = emitSelect(ty_u32_, s_lt(e, -24), constU32(0u), mag);
                mag = emitSelect(ty_u32_, emitBinop(spv::OpSGreaterThan, ty_bool_, e, constU32(15u)), constU32(0x7BFFu), mag);
                mag = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, exp8, constU32(0xFFu)), nan_inf, mag);
                return emitBinop(spv::OpBitwiseOr, ty_u32_, sign, mag);
            }

            static bool isIntKind(NumKind k) noexcept
            {
                return k == NumKind::uint || k == NumKind::sint;
            }

            // Converts a 32-bit register value to a raw `bits`-wide channel for typed stores.
            std::optional<uint32_t> emitRegToChannel(uint32_t reg_val, uint32_t bits, NumKind k)
            {
                const uint32_t mask = (bits >= 32u) ? 0xFFFFFFFFu : ((1u << bits) - 1u);
                switch (k)
                {
                case NumKind::uint:
                case NumKind::sint: return laneAnd(reg_val, mask);
                case NumKind::unorm:
                case NumKind::snorm:
                {
                    if (bits >= 32u) return std::nullopt;
                    const bool is_s = (k == NumKind::snorm);
                    const float maxv = static_cast<float>(is_s ? ((1u << (bits - 1u)) - 1u) : mask);
                    const uint32_t f = emitGlsl3(GLSLstd450FClamp, ty_f32_, bitcastU32ToF32(reg_val),
                                                  constF32(is_s ? -1.0f : 0.0f), constF32(1.0f));
                    // Verified on RDNA2: the hardware rounds the exact product f * max half away from zero, so a
                    // product that only rounds to a .5 tie in f32 is resolved by the sign of the FMA residual.
                    const uint32_t p = emitBinop(spv::OpFMul, ty_f32_, f, constF32(maxv));
                    const uint32_t np = emitUnop(spv::OpFNegate, ty_f32_, p);
                    const uint32_t resid = emitGlsl3(GLSLstd450Fma, ty_f32_, f, constF32(maxv), np);
                    for (const uint32_t id : {p, np, resid})
                    {
                        pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationNoContraction});
                    }
                    const uint32_t fl = emitGlsl1(GLSLstd450Floor, ty_f32_, p);
                    const uint32_t tie = emitBinop(spv::OpFOrdEqual, ty_bool_, emitBinop(spv::OpFSub, ty_f32_, p, fl),
                                                    constF32(0.5f));
                    const uint32_t dir = emitSelect(ty_f32_, emitBinop(spv::OpFOrdLessThan, ty_bool_, resid, constF32(0.0f)),
                                                     fl, emitBinop(spv::OpFAdd, ty_f32_, fl, constF32(1.0f)));
                    const uint32_t away = emitSelect(ty_f32_, emitBinop(spv::OpFOrdGreaterThanEqual, ty_bool_, p, constF32(0.0f)),
                                                      emitBinop(spv::OpFAdd, ty_f32_, fl, constF32(1.0f)), fl);
                    const uint32_t tie_res = emitSelect(ty_f32_, emitBinop(spv::OpFOrdEqual, ty_bool_, resid, constF32(0.0f)),
                                                         away, dir);
                    const uint32_t scaled = emitSelect(ty_f32_, tie, tie_res, emitGlsl1(GLSLstd450RoundEven, ty_f32_, p));
                    const uint32_t iv = is_s ? emitUnop(spv::OpConvertFToS, ty_u32_, scaled)
                                             : emitUnop(spv::OpConvertFToU, ty_u32_, scaled);
                    return laneAnd(iv, mask);
                }
                case NumKind::flt:
                    if (bits == 32u) return reg_val;
                    if (bits == 16u)
                    {
                        return emitF32ToF16Rtz(reg_val);
                    }
                    return std::nullopt;
                default:
                    return std::nullopt;
                }
            }

            // Untyped MUBUF (buffer_{load,store}[_sub], buffer_atomic*) through a run-time V# in s[srsrc..srsrc+3]:
            // decodes BASE/STRIDE/NUM_RECORDS/OOB_SELECT from the SGPRs, translates the guest VA through the address
            // table, and accesses PhysicalStorageBuffer64. Out-of-bounds or unmapped lanes read 0 and drop writes.
            bool emitMubufGuest(const ir::Instruction& ins, ir::AtomicKind legacy_atomic_kind, bool is_legacy_atomic,
                                std::string* error)
            {
                using Op = ir::OpKind;
                if (plan_.addressTable() == nullptr)
                {
                    return failMsg(error, "Raw MUBUF address without an address table binding");
                }

                uint32_t merge_lbl = 0;
                beginExecGuard(merge_lbl);

                const uint32_t u64 = u64Type();
                auto sgpr = [&](uint32_t r) { return (r < num_sgprs_) ? emitLoad(ty_u32_, s_regs_[r]) : constU32(0u); };
                const uint32_t vw0 = sgpr(ins.srsrc);
                const uint32_t vw1 = sgpr(ins.srsrc + 1u);
                const uint32_t vw2 = sgpr(ins.srsrc + 2u);
                const uint32_t vw3 = sgpr(ins.srsrc + 3u);

                const uint32_t base = emitSext48(makeU64(vw0, laneAnd(vw1, 0xFFFFu)));
                const uint32_t stride =
                    laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw1, constU32(16u)), 0x3FFFu);
                const uint32_t oob_sel =
                    laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw3, constU32(28u)), 3u);
                const uint32_t byte_addr = emitMubufByteAddr(ins, 0u, stride);

                const uint32_t index = ins.mubuf_idxen ? emitLoad(ty_u32_, v_regs_[ins.vaddr]) : constU32(0u);
                const uint32_t idx_ok = emitBinop(spv::OpULessThan, ty_bool_, index, vw2);
                const uint32_t raw_ok = emitBinop(spv::OpULessThan, ty_bool_, byte_addr, vw2);
                const uint32_t nz_ok = emitBinop(spv::OpINotEqual, ty_bool_, vw2, constU32(0u));

                uint32_t elem_off = constU32(ins.mubuf_offset);
                bool has_elem_term = (ins.mubuf_offset != 0u);
                if (ins.mubuf_offen)
                {
                    const uint32_t voff_reg = ins.mubuf_idxen ? (ins.vaddr + 1u) : ins.vaddr;
                    const uint32_t voff = emitLoad(ty_u32_, v_regs_[voff_reg]);
                    elem_off = has_elem_term ? emitBinop(spv::OpIAdd, ty_u32_, voff, elem_off) : voff;
                    has_elem_term = true;
                }
                if (ins.src_count >= 3u && ins.src[2].type != ir::ValueRef::Kind::none &&
                    ins.src[2].type != ir::ValueRef::Kind::null_reg &&
                    !(ins.src[2].type == ir::ValueRef::Kind::imm_u32 && ins.src[2].imm == 0u))
                {
                    const uint32_t soff = readU32(ins.src[2]);
                    elem_off = has_elem_term ? emitBinop(spv::OpIAdd, ty_u32_, elem_off, soff) : soff;
                }
                const uint32_t oob0_ok =
                    emitBinop(spv::OpLogicalAnd, ty_bool_, idx_ok, emitBinop(spv::OpULessThan, ty_bool_, elem_off, stride));
                const uint32_t is_oob1 = emitBinop(spv::OpIEqual, ty_bool_, oob_sel, constU32(1u));
                const uint32_t is_oob2 = emitBinop(spv::OpIEqual, ty_bool_, oob_sel, constU32(2u));
                const uint32_t is_oob3 = emitBinop(spv::OpIEqual, ty_bool_, oob_sel, constU32(3u));
                const uint32_t is_raw = emitBinop(
                    spv::OpLogicalOr, ty_bool_, is_oob3, emitBinop(spv::OpIEqual, ty_bool_, stride, constU32(0u)));
                const uint32_t in_bounds = emitSelect(
                    ty_bool_, is_raw, raw_ok,
                    emitSelect(ty_bool_, is_oob2, nz_ok, emitSelect(ty_bool_, is_oob1, idx_ok, oob0_ok)));

                const uint32_t va = emitBinop(spv::OpIAdd, u64, base, emitUnop(spv::OpUConvert, u64, byte_addr));
                MemTarget t{};
                t.device = emitTranslateGuestAddress(va);
                t.byte_addr = emitUnop(spv::OpUConvert, ty_u32_, va);
                const uint32_t mapped = emitBinop(spv::OpINotEqual, ty_bool_, t.device, constU64(0u));
                const uint32_t hit = emitBinop(spv::OpLogicalAnd, ty_bool_, in_bounds, mapped);

                const uint32_t hit_lbl = allocId();
                const uint32_t miss_lbl = allocId();
                const uint32_t hit_merge = allocId();
                pushInst(body_, spv::OpSelectionMerge, {hit_merge, 0u});
                pushInst(body_, spv::OpBranchConditional, {hit, hit_lbl, miss_lbl});

                pushInst(body_, spv::OpLabel, {hit_lbl});
                if (ins.op == Op::buffer_load)
                {
                    for (uint32_t k = 0; k < ins.data_dwords; ++k)
                    {
                        const uint32_t ptr = targetPtr(t, ty_u32_, 4u, k);
                        emitStore(v_regs_[ins.vdata + k], targetLoad(t, ptr, ins.glc));
                    }
                }
                else if (ins.op == Op::buffer_store)
                {
                    for (uint32_t k = 0; k < ins.data_dwords; ++k)
                    {
                        const uint32_t ptr = targetPtr(t, ty_u32_, 4u, k);
                        targetStore(t, ptr, emitLoad(ty_u32_, v_regs_[ins.vdata + k]), ins.glc);
                    }
                }
                else if (ins.op == Op::buffer_load_sub)
                {
                    emitStore(v_regs_[ins.vdata],
                              subdwordLoadResult(ins, targetLoad(t, targetPtr(t, ty_u32_, 4u, 0u), ins.glc), t.byte_addr));
                }
                else if (ins.op == Op::buffer_store_sub)
                {
                    emitSubdwordStore(targetPtr(t, ty_u32_, 4u, 0u), spv::ScopeDevice, t.byte_addr,
                                      subdwordStoreValue(ins), ins.mem_bytes);
                }
                else if (is_legacy_atomic)
                {
                    const uint32_t ptr = targetPtr(t, ty_u32_, 4u, 0u);
                    const uint32_t val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
                    const uint32_t cmp = (legacy_atomic_kind == ir::AtomicKind::cmpswap)
                                             ? emitLoad(ty_u32_, v_regs_[ins.vdata + 1u])
                                             : 0u;
                    const uint32_t old_val = emitAtomicRmw(legacy_atomic_kind, ptr, spv::ScopeDevice, val, cmp);
                    if (ins.glc)
                    {
                        emitStore(v_regs_[ins.vdata], old_val);
                    }
                }
                else
                {
                    const bool wide = ins.mem_bytes == 8u;
                    const auto [val, cmp] = atomicOperands(ins, ins.vdata, wide);
                    const uint32_t old_val = emitTargetAtomic(t, ins.atomic, wide, val, cmp);
                    if (old_val == 0u)
                    {
                        return failMsg(error, "Unsupported raw MUBUF atomic");
                    }
                    if (ins.glc)
                    {
                        writeAtomicResult(ins.vdata, old_val, wide);
                    }
                }
                pushInst(body_, spv::OpBranch, {hit_merge});

                pushInst(body_, spv::OpLabel, {miss_lbl});
                if (ins.op == Op::buffer_load)
                {
                    for (uint32_t k = 0; k < ins.data_dwords; ++k)
                    {
                        emitStore(v_regs_[ins.vdata + k], constU32(0u));
                    }
                }
                else if (ins.op == Op::buffer_load_sub)
                {
                    emitStore(v_regs_[ins.vdata], subdwordLoadResult(ins, constU32(0u), t.byte_addr));
                }
                else if ((is_legacy_atomic || ins.op == Op::buffer_atomic) && ins.glc)
                {
                    emitStore(v_regs_[ins.vdata], constU32(0u));
                    if (ins.op == Op::buffer_atomic && ins.mem_bytes == 8u && ins.vdata + 1u < num_vgprs_)
                    {
                        emitStore(v_regs_[ins.vdata + 1u], constU32(0u));
                    }
                }
                pushInst(body_, spv::OpBranch, {hit_merge});

                pushInst(body_, spv::OpLabel, {hit_merge});
                endExecGuard(merge_lbl);
                return true;
            }

            // buffer_{load,store}_{u,s}{byte,short}[_d16[_hi]]
            bool emitBufferSub(const ir::Instruction& ins, std::string* error)
            {
                const auto* info = plan_.findInst(ins.source_offset);
                if (info != nullptr && info->raw_address)
                {
                    return emitMubufGuest(ins, ir::AtomicKind::add, false, error);
                }
                const uint32_t stride = (info != nullptr) ? info->stride_bytes : 0u;
                const bool is_load = (ins.op == ir::OpKind::buffer_load_sub);
                const BufRef buf = resolveBuffer(ins, is_load ? 0u : 1u);
                if (buf.var == 0u)
                {
                    return failUnresolvedBuffer(ins, error);
                }
                uint32_t merge_lbl = 0;
                beginExecGuard(merge_lbl);
                const uint32_t byte_addr = emitMubufByteAddr(ins, stride, buf);
                const uint32_t ptr = bufPtr(buf, emitBinop(spv::OpShiftRightLogical, ty_u32_, byte_addr, constU32(2u)));
                if (is_load)
                {
                    emitStore(v_regs_[ins.vdata], subdwordLoadResult(ins, emitLoad(ty_u32_, ptr), byte_addr));
                }
                else
                {
                    emitSubdwordStore(ptr, spv::ScopeDevice, byte_addr, subdwordStoreValue(ins), ins.mem_bytes);
                }
                endExecGuard(merge_lbl);
                return true;
            }

            // A sub-dword load's VDATA value from its containing dword `word` at `byte_addr` (D16 forms keep the other
            // half of VDATA).
            uint32_t subdwordLoadResult(const ir::Instruction& ins, uint32_t word, uint32_t byte_addr)
            {
                const uint32_t bits = ins.mem_bytes * 8u;
                const uint32_t sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(byte_addr, 3u), constU32(3u));
                uint32_t v = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, word, sh), (1u << bits) - 1u);
                if (ins.mem_signed)
                {
                    const uint32_t s = constU32(32u - bits);
                    v = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, s), s);
                }
                if (ins.mem_d16)
                {
                    const uint32_t old_val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
                    v = ins.mem_d16_hi
                            ? emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(old_val, 0x0000FFFFu),
                                         emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, constU32(16u)))
                            : emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(old_val, 0xFFFF0000u), laneAnd(v, 0xFFFFu));
                }
                return v;
            }

            uint32_t subdwordStoreValue(const ir::Instruction& ins)
            {
                uint32_t v = emitLoad(ty_u32_, v_regs_[ins.vdata]);
                if (ins.mem_d16_hi)
                {
                    v = emitBinop(spv::OpShiftRightLogical, ty_u32_, v, constU32(16u));
                }
                return v;
            }

            // Data operands of a 32- or 64-bit atomic starting at VGPR `vdata`: the source, and the compare value of
            // the cmpswap kinds (which follows the source).
            std::pair<uint32_t, uint32_t> atomicOperands(const ir::Instruction& ins, uint32_t vdata, bool wide)
            {
                auto v = [&](uint32_t r) { return (r < num_vgprs_) ? emitLoad(ty_u32_, v_regs_[r]) : constU32(0u); };
                const bool has_cmp = ins.atomic == ir::AtomicKind::cmpswap || ins.atomic == ir::AtomicKind::fcmpswap;
                if (!wide)
                {
                    return {v(vdata), has_cmp ? v(vdata + 1u) : 0u};
                }
                const uint32_t val = makeU64(v(vdata), v(vdata + 1u));
                return {val, has_cmp ? makeU64(v(vdata + 2u), v(vdata + 3u)) : 0u};
            }

            // Writes an atomic's pre-op value (u32, or u64 for `wide`) to VGPR `reg` (and reg + 1).
            void writeAtomicResult(uint32_t reg, uint32_t old_val, bool wide)
            {
                if (!wide)
                {
                    emitStore(v_regs_[reg], old_val);
                    return;
                }
                const auto [lo, hi] = splitU64(old_val);
                emitStore(v_regs_[reg], lo);
                if (reg + 1u < num_vgprs_)
                {
                    emitStore(v_regs_[reg + 1u], hi);
                }
            }

            // The memory part of a GLOBAL instruction at `t`, inside its EXEC guard.
            bool emitGlobalAccess(const ir::Instruction& ins, const MemTarget& t, std::string* error)
            {
                using Op = ir::OpKind;
                switch (ins.op)
                {
                case Op::global_load:
                    for (uint32_t k = 0; k < ins.data_dwords; ++k)
                    {
                        const uint32_t ptr = targetPtr(t, ty_u32_, 4u, k);
                        emitStore(v_regs_[ins.vdata + k], targetLoad(t, ptr, ins.glc));
                    }
                    return true;
                case Op::global_store:
                    for (uint32_t k = 0; k < ins.data_dwords; ++k)
                    {
                        const uint32_t ptr = targetPtr(t, ty_u32_, 4u, k);
                        targetStore(t, ptr, emitLoad(ty_u32_, v_regs_[ins.vdata + k]), ins.glc);
                    }
                    return true;
                case Op::global_load_sub:
                    emitStore(v_regs_[ins.vdata],
                               subdwordLoadResult(ins, targetLoad(t, targetPtr(t, ty_u32_, 4u, 0u), ins.glc),
                                                  t.byte_addr));
                    return true;
                case Op::global_store_sub:
                    emitSubdwordStore(targetPtr(t, ty_u32_, 4u, 0u), spv::ScopeDevice, t.byte_addr,
                                        subdwordStoreValue(ins), ins.mem_bytes);
                    return true;
                default:
                {
                    const bool wide = ins.mem_bytes == 8u;
                    const auto [val, cmp] = atomicOperands(ins, ins.vdata, wide);
                    const uint32_t old_val = emitTargetAtomic(t, ins.atomic, wide, val, cmp);
                    if (old_val == 0u)
                    {
                        return failMsg(error, "64-bit or float atomic on a bindless buffer array");
                    }
                    if (ins.dst.type == ir::ValueRef::Kind::vgpr)
                    {
                        writeAtomicResult(ins.vdst, old_val, wide);
                    }
                    return true;
                }
                }
            }

            // What a GLOBAL access that reaches no memory returns: 0 for loads (D16 forms keep the other half) and
            // atomic results.
            void writeGlobalMiss(const ir::Instruction& ins, uint32_t byte_addr)
            {
                using Op = ir::OpKind;
                if (ins.op == Op::global_load)
                {
                    for (uint32_t k = 0; k < ins.data_dwords; ++k)
                    {
                        emitStore(v_regs_[ins.vdata + k], constU32(0u));
                    }
                }
                else if (ins.op == Op::global_load_sub)
                {
                    emitStore(v_regs_[ins.vdata], subdwordLoadResult(ins, constU32(0u), byte_addr));
                }
                else if (ins.op == Op::global_atomic && ins.dst.type == ir::ValueRef::Kind::vgpr)
                {
                    for (uint32_t k = 0; k < ins.dst.dwords && ins.vdst + k < num_vgprs_; ++k)
                    {
                        emitStore(v_regs_[ins.vdst + k], constU32(0u));
                    }
                }
            }

            // GLOBAL load/store/atomic. Accesses whose base the resource tracker bound go to that binding at the
            // 32-bit offset; the others (raw_address) translate their 64-bit guest VA through the address table and
            // use a PhysicalStorageBuffer pointer. A VA outside the table reads 0 and drops writes. Loads from
            // s_getpc_b64-derived addresses read the embedded code words.
            bool emitGlobal(const ir::Instruction& ins, std::string* error)
            {
                using Op = ir::OpKind;
                const auto* info = plan_.findInst(ins.source_offset);
                const bool raw = info != nullptr && info->raw_address;
                const bool is_load = ins.op == Op::global_load || ins.op == Op::global_load_sub;
                const bool code_only = info != nullptr && info->code_address && is_load && code_var_ != 0u;
                MemTarget t{};
                if (!raw && !code_only)
                {
                    const uint32_t fallback = is_load ? ((ins.saddr == 2u) ? 1u : 0u) : 1u;
                    t.buf = resolveBuffer(ins, fallback);
                    if (t.buf.var == 0u)
                    {
                        return failUnresolvedBuffer(ins, error);
                    }
                    t.binding = (info != nullptr) ? info->binding : fallback;
                }
                else if (raw && plan_.addressTable() == nullptr)
                {
                    return failMsg(error, "Raw global address without an address table binding");
                }

                uint32_t merge_lbl = 0;
                beginExecGuard(merge_lbl);
                if (!raw && !code_only)
                {
                    uint32_t byte_addr = emitLoad(ty_u32_, v_regs_[ins.vaddr]);
                    if (ins.simm != 0)
                    {
                        byte_addr = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, constU32(static_cast<uint32_t>(ins.simm)));
                    }
                    t.byte_addr = byte_addr;
                    t.dword_idx = emitBinop(spv::OpShiftRightLogical, ty_u32_, byte_addr, constU32(2u));
                    if (!emitGlobalAccess(ins, t, error))
                    {
                        return false;
                    }
                    endExecGuard(merge_lbl);
                    return true;
                }

                uint32_t code_merge = 0;
                if (is_load && code_var_ != 0u && !globalHasSgprBase(ins) && ins.vaddr + 1u < num_vgprs_)
                {
                    // A 64-bit VGPR address formed from s_getpc_b64 plus an offset: a lookup table inside the program.
                    const uint32_t hi = emitLoad(ty_u32_, v_regs_[ins.vaddr + 1u]);
                    const uint32_t is_code = emitBinop(spv::OpIEqual, ty_bool_, hi, constU32(kCodeAddrHi));
                    const uint32_t code_lbl = allocId();
                    const uint32_t data_lbl = allocId();
                    code_merge = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {code_merge, 0u});
                    pushInst(body_, spv::OpBranchConditional, {is_code, code_lbl, data_lbl});
                    pushInst(body_, spv::OpLabel, {code_lbl});
                    uint32_t byte_addr = emitLoad(ty_u32_, v_regs_[ins.vaddr]);
                    if (ins.simm != 0)
                    {
                        byte_addr = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, constU32(static_cast<uint32_t>(ins.simm)));
                    }
                    const uint32_t base_idx = emitBinop(spv::OpShiftRightLogical, ty_u32_, byte_addr, constU32(2u));
                    if (ins.op == Op::global_load_sub)
                    {
                        emitStore(v_regs_[ins.vdata], subdwordLoadResult(ins, loadCodeWord(base_idx), byte_addr));
                    }
                    for (uint32_t k = 0; ins.op == Op::global_load && k < ins.data_dwords; ++k)
                    {
                        emitStore(v_regs_[ins.vdata + k],
                                   loadCodeWord(emitBinop(spv::OpIAdd, ty_u32_, base_idx, constU32(k))));
                    }
                    pushInst(body_, spv::OpBranch, {code_merge});
                    pushInst(body_, spv::OpLabel, {data_lbl});
                }
                if (code_only)
                {
                    writeGlobalMiss(ins, emitLoad(ty_u32_, v_regs_[ins.vaddr]));
                    if (code_merge != 0u)
                    {
                        pushInst(body_, spv::OpBranch, {code_merge});
                        pushInst(body_, spv::OpLabel, {code_merge});
                    }
                    endExecGuard(merge_lbl);
                    return true;
                }
                const uint32_t va = globalGuestAddress(ins);
                t.device = emitTranslateGuestAddress(va);
                t.byte_addr = emitUnop(spv::OpUConvert, ty_u32_, va);
                const uint32_t hit = emitBinop(spv::OpINotEqual, ty_bool_, t.device, constU64(0u));
                const uint32_t hit_lbl = allocId();
                const uint32_t miss_lbl = allocId();
                const uint32_t hit_merge = allocId();
                pushInst(body_, spv::OpSelectionMerge, {hit_merge, 0u});
                pushInst(body_, spv::OpBranchConditional, {hit, hit_lbl, miss_lbl});
                pushInst(body_, spv::OpLabel, {hit_lbl});
                if (!emitGlobalAccess(ins, t, error))
                {
                    return false;
                }
                pushInst(body_, spv::OpBranch, {hit_merge});
                pushInst(body_, spv::OpLabel, {miss_lbl});
                writeGlobalMiss(ins, t.byte_addr);
                pushInst(body_, spv::OpBranch, {hit_merge});
                pushInst(body_, spv::OpLabel, {hit_merge});
                if (code_merge != 0u)
                {
                    pushInst(body_, spv::OpBranch, {code_merge});
                    pushInst(body_, spv::OpLabel, {code_merge});
                }
                endExecGuard(merge_lbl);
                return true;
            }

            // Bit f % 32 of word f / 32: GFX10 buffer format f converts to and from floats (D16 forms pack halves).
            static std::array<uint32_t, 4> floatFormatMask() noexcept
            {
                std::array<uint32_t, 4> m{};
                for (uint32_t f = 0; f < 128u; ++f)
                {
                    if (const auto fmt = decodeBufFormat(f); fmt.has_value() && !isIntKind(fmt->kind))
                    {
                        m[f / 32u] |= 1u << (f % 32u);
                    }
                }
                return m;
            }

            uint32_t emitIsFloatFormat(uint32_t fmt)
            {
                const auto m = floatFormatMask();
                const uint32_t word = emitBinop(spv::OpShiftRightLogical, ty_u32_, fmt, constU32(5u));
                uint32_t bits = constU32(m[3]);
                for (uint32_t w = 3u; w-- > 0u;)
                {
                    bits = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, word, constU32(w)), constU32(m[w]), bits);
                }
                const uint32_t bit = emitBinop(spv::OpShiftRightLogical, ty_u32_, bits, laneAnd(fmt, 31u));
                return emitBinop(spv::OpINotEqual, ty_bool_, laneAnd(bit, 1u), constU32(0u));
            }

            // Opens a function `name` returning `ret` with `params` u32 parameters (ids in `args`); body_ collects its
            // code until endHelperFunction moves it to extra_functions_ and restores the caller's body.
            uint32_t beginHelperFunction(const char* name, uint32_t ret, uint32_t params, std::vector<uint32_t>& args,
                                           std::vector<uint32_t>& saved_body)
            {
                const uint32_t fn_ty = allocId();
                std::vector<uint32_t> fn_ty_ops{fn_ty, ret};
                fn_ty_ops.insert(fn_ty_ops.end(), params, ty_u32_);
                types_consts_.push_back((static_cast<uint32_t>(1u + fn_ty_ops.size()) << 16) | spv::OpTypeFunction);
                types_consts_.insert(types_consts_.end(), fn_ty_ops.begin(), fn_ty_ops.end());
                const uint32_t fn = allocId();
                emitName(fn, name);
                std::swap(saved_body, body_);
                pushInst(body_, spv::OpFunction, {ret, fn, spv::FunctionControlMaskNone, fn_ty});
                args.clear();
                for (uint32_t i = 0; i < params; ++i)
                {
                    args.push_back(allocId());
                    pushInst(body_, spv::OpFunctionParameter, {ty_u32_, args.back()});
                }
                pushInst(body_, spv::OpLabel, {allocId()});
                return fn;
            }

            void endHelperFunction(std::vector<uint32_t>& saved_body)
            {
                helper_control_words_.push_back(extra_functions_.size() + 3u);
                pushInst(body_, spv::OpFunctionEnd, {});
                extra_functions_.insert(extra_functions_.end(), body_.begin(), body_.end());
                std::swap(saved_body, body_);
            }

            // OpSwitch on `selector` over typed_buffer_table_layout::kFormats; other formats take the empty default.
            // Formats whose channels all have the same width and kind (8_UNORM, 8_8_UNORM, 8_8_8_8_UNORM, ...) share
            // one case, which keeps the module and the driver's work small: `each(widest, channels)` emits the body
            // for the widest of them, with `channels` the run-time channel count (0 when the case has one format).
            template <class Each>
            void emitFormatSwitch(uint32_t selector, Each&& each)
            {
                struct FormatCase
                {
                    BufFormat widest{};
                    std::vector<std::pair<uint32_t, uint32_t>> members{}; // format, channels
                };
                std::vector<FormatCase> cases;
                std::map<std::pair<NumKind, uint8_t>, size_t> uniform_cases; // (kind, channel bits) -> case
                for (const uint32_t f : typed_buffer_table_layout::kFormats)
                {
                    const auto fmt = decodeBufFormat(f);
                    if (!fmt)
                    {
                        continue;
                    }
                    bool uniform = true;
                    for (uint32_t c = 0; c < fmt->channels; ++c)
                    {
                        uniform = uniform && fmt->bits[c] == fmt->bits[0] && fmt->shift[c] == c * fmt->bits[0];
                    }
                    if (!uniform)
                    {
                        cases.push_back(FormatCase{*fmt, {{f, fmt->channels}}});
                        continue;
                    }
                    const auto [it, added] = uniform_cases.emplace(std::pair{fmt->kind, fmt->bits[0]}, cases.size());
                    if (added)
                    {
                        cases.push_back(FormatCase{*fmt, {}});
                    }
                    FormatCase& fc = cases[it->second];
                    if (fmt->channels > fc.widest.channels)
                    {
                        fc.widest = *fmt;
                    }
                    fc.members.emplace_back(f, fmt->channels);
                }
                const uint32_t merge = allocId();
                const uint32_t dflt = allocId();
                std::vector<uint32_t> ops{selector, dflt};
                std::vector<uint32_t> labels;
                for (const auto& c : cases)
                {
                    labels.push_back(allocId());
                    for (const auto& m : c.members)
                    {
                        ops.push_back(m.first);
                        ops.push_back(labels.back());
                    }
                }
                pushInst(body_, spv::OpSelectionMerge, {merge, 0u});
                body_.push_back((static_cast<uint32_t>(1u + ops.size()) << 16) | spv::OpSwitch);
                body_.insert(body_.end(), ops.begin(), ops.end());
                for (size_t i = 0; i < cases.size(); ++i)
                {
                    pushInst(body_, spv::OpLabel, {labels[i]});
                    const auto& c = cases[i];
                    uint32_t channels = 0u;
                    if (c.members.size() > 1u)
                    {
                        channels = constU32(c.widest.channels);
                        for (const auto& [f, n] : c.members)
                        {
                            if (n != c.widest.channels)
                            {
                                channels = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, selector, constU32(f)),
                                                       constU32(n), channels);
                            }
                        }
                    }
                    each(c.widest, channels);
                    pushInst(body_, spv::OpBranch, {merge});
                }
                pushInst(body_, spv::OpLabel, {dflt});
                pushInst(body_, spv::OpBranch, {merge});
                pushInst(body_, spv::OpLabel, {merge});
            }

            // typed_decode(fmt, dst_sel, sub_shift, w0, w1, w2, w3) -> uvec4 register values: the element in w0..w3
            // (w0 shifted down by sub_shift bits for sub-dword formats) converted as on the static path, then
            // swizzled by DST_SEL. Unknown formats read 0. Emitted once as its own function.
            uint32_t emitTypedDecodeCall(uint32_t fmt, uint32_t sel, uint32_t sub_shift, const std::array<uint32_t, 4>& w)
            {
                if (typed_decode_fn_ == 0u)
                {
                    std::vector<uint32_t> saved;
                    std::vector<uint32_t> a;
                    typed_decode_fn_ = beginHelperFunction("typed_decode", ty_uvec4_, 7u, a, saved);
                    std::array<uint32_t, 5> vars{};
                    for (auto& v : vars)
                    {
                        v = allocId();
                        pushInst(body_, spv::OpVariable, {ty_ptr_fn_u32_, v, spv::StorageClassFunction, constU32(0u)});
                    }
                    emitFormatSwitch(a[0], [&](const BufFormat& f, uint32_t channels) {
                        std::array<uint32_t, 4> words{a[3], a[4], a[5], a[6]};
                        if (f.bytes < 4u)
                        {
                            words[0] = emitBinop(spv::OpShiftRightLogical, ty_u32_, words[0], a[2]);
                        }
                        else if (channels != 0u && f.bits[0] < 32u)
                        {
                            // A narrower member of the case may be a sub-dword element.
                            const uint32_t sub = emitBinop(spv::OpULessThan, ty_bool_,
                                                            emitBinop(spv::OpIMul, ty_u32_, channels, constU32(f.bits[0])),
                                                            constU32(32u));
                            words[0] = emitSelect(ty_u32_, sub, emitBinop(spv::OpShiftRightLogical, ty_u32_, words[0], a[2]),
                                                   words[0]);
                        }
                        for (uint32_t c = 0; c < f.channels; ++c)
                        {
                            const uint32_t word = f.bytes <= 4u ? words[0] : words[f.shift[c] / 32u];
                            const uint32_t sh = f.bytes <= 4u ? f.shift[c] : f.shift[c] % 32u;
                            uint32_t raw = sh == 0u ? word : emitBinop(spv::OpShiftRightLogical, ty_u32_, word, constU32(sh));
                            if (f.bits[c] < 32u)
                            {
                                raw = laneAnd(raw, (1u << f.bits[c]) - 1u);
                            }
                            uint32_t v = emitChannelToReg(raw, f.bits[c], f.kind);
                            if (channels != 0u && c > 0u)
                            {
                                // Channels a member lacks read 0.
                                v = emitSelect(ty_u32_, emitBinop(spv::OpULessThan, ty_bool_, constU32(c), channels), v,
                                                constU32(0u));
                            }
                            emitStore(vars[c], v);
                        }
                        emitStore(vars[4], constU32(isIntKind(f.kind) ? 1u : 0x3F800000u));
                    });
                    std::array<uint32_t, 4> conv{};
                    for (uint32_t c = 0; c < 4u; ++c)
                    {
                        conv[c] = emitLoad(ty_u32_, vars[c]);
                    }
                    const uint32_t one = emitLoad(ty_u32_, vars[4]);
                    std::vector<uint32_t> out;
                    for (uint32_t c = 0; c < 4u; ++c)
                    {
                        // DST_SEL: 0 -> 0, 1 -> 1, 4..7 -> X..W (2 and 3 are reserved; read as 0 here).
                        const uint32_t s = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, a[1], constU32(3u * c)), 7u);
                        uint32_t v = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, s, constU32(1u)), one,
                                                 constU32(0u));
                        for (uint32_t k = 0; k < 4u; ++k)
                        {
                            v = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, s, constU32(4u + k)), conv[k], v);
                        }
                        out.push_back(v);
                    }
                    pushInst(body_, spv::OpReturnValue, {makeVector(ty_u32_, out)});
                    endHelperFunction(saved);
                }
                const uint32_t id = allocId();
                ++helper_calls_;
                pushInst(body_, spv::OpFunctionCall,
                          {ty_uvec4_, id, typed_decode_fn_, fmt, sel, sub_shift, w[0], w[1], w[2], w[3]});
                return id;
            }

            // typed_encode(fmt, x, y, z, w) -> {uvec4 words, element bytes}: register values packed as on the static
            // path. Formats it cannot store (scaled, small floats, unknown) give 0 bytes, so nothing is written.
            uint32_t emitTypedEncodeCall(uint32_t fmt, const std::array<uint32_t, 4>& vals)
            {
                if (typed_encode_fn_ == 0u)
                {
                    typed_encode_ret_ = allocId();
                    pushInst(types_consts_, spv::OpTypeStruct, {typed_encode_ret_, ty_uvec4_, ty_u32_});
                    std::vector<uint32_t> saved;
                    std::vector<uint32_t> a;
                    typed_encode_fn_ = beginHelperFunction("typed_encode", typed_encode_ret_, 5u, a, saved);
                    std::array<uint32_t, 5> vars{};
                    for (auto& v : vars)
                    {
                        v = allocId();
                        pushInst(body_, spv::OpVariable, {ty_ptr_fn_u32_, v, spv::StorageClassFunction, constU32(0u)});
                    }
                    emitFormatSwitch(a[0], [&](const BufFormat& f, uint32_t channels) {
                        std::vector<uint32_t> words(std::max<uint32_t>(1u, f.bytes / 4u), constU32(0u));
                        for (uint32_t c = 0; c < f.channels; ++c)
                        {
                            auto raw = emitRegToChannel(a[1u + c], f.bits[c], f.kind);
                            if (!raw.has_value())
                            {
                                return; // 0 bytes: not stored
                            }
                            if (channels != 0u && c > 0u)
                            {
                                raw = emitSelect(ty_u32_, emitBinop(spv::OpULessThan, ty_bool_, constU32(c), channels),
                                                  *raw, constU32(0u));
                            }
                            const uint32_t w = f.bytes <= 4u ? 0u : f.shift[c] / 32u;
                            const uint32_t sh = f.bytes <= 4u ? f.shift[c] : f.shift[c] % 32u;
                            const uint32_t placed =
                                sh == 0u ? *raw : emitBinop(spv::OpShiftLeftLogical, ty_u32_, *raw, constU32(sh));
                            words[w] = emitBinop(spv::OpBitwiseOr, ty_u32_, words[w], placed);
                        }
                        for (size_t k = 0; k < words.size(); ++k)
                        {
                            emitStore(vars[k], words[k]);
                        }
                        emitStore(vars[4], channels == 0u ? constU32(f.bytes)
                                                           : emitBinop(spv::OpIMul, ty_u32_, channels,
                                                                        constU32(f.bits[0] / 8u)));
                    });
                    std::vector<uint32_t> words;
                    for (uint32_t k = 0; k < 4u; ++k)
                    {
                        words.push_back(emitLoad(ty_u32_, vars[k]));
                    }
                    const uint32_t packed = makeVector(ty_u32_, words);
                    const uint32_t bytes = emitLoad(ty_u32_, vars[4]);
                    const uint32_t result = allocId();
                    pushInst(body_, spv::OpCompositeConstruct, {typed_encode_ret_, result, packed, bytes});
                    pushInst(body_, spv::OpReturnValue, {result});
                    endHelperFunction(saved);
                }
                const uint32_t id = allocId();
                ++helper_calls_;
                pushInst(body_, spv::OpFunctionCall,
                          {typed_encode_ret_, id, typed_encode_fn_, fmt, vals[0], vals[1], vals[2], vals[3]});
                return id;
            }

            // A typed access whose format is only in the V# at run time, on a texel buffer lowered to a storage
            // buffer (lowerTypedBuffersToStorage). Stride, NUM_RECORDS, FORMAT, DST_SEL and OOB_SELECT come from
            // the typed buffer table. Out-of-bounds elements (index >= NUM_RECORDS when structured, byte offset >=
            // NUM_RECORDS when raw) read 0 and drop stores, and no access leaves the V#'s range.
            template <class ReadChannels>
            bool emitBufferTypedRuntime(const ir::Instruction& ins, const ResourceBinding& rb,
                                           ReadChannels& read_channels, std::string* error)
            {
                const bool is_load = (ins.op == ir::OpKind::buffer_load_format);
                const BufRef buf = resolveBuffer(ins, is_load ? 0u : 1u);
                if (buf.var == 0u)
                {
                    return failUnresolvedBuffer(ins, error);
                }
                const uint32_t active = emitLoad(ty_bool_, exec_var_);
                uint32_t table = 0u;
                uint32_t entry = 0u;
                if (rb.uses_heap_typed_table)
                {
                    if (heap_typed_table_var_ == 0u)
                    {
                        return failUnresolvedBuffer(ins, error);
                    }
                    table = heap_typed_table_var_;
                    entry = buf.array_index != 0u ? emitSelect(ty_u32_, active, buf.array_index, constU32(0u))
                                                  : constU32(0u);
                }
                else
                {
                    const auto* table_b = plan_.typedBufferTable();
                    if (table_b == nullptr)
                    {
                        return failUnresolvedBuffer(ins, error);
                    }
                    table = descriptors_.at(table_b->binding).var;
                    entry = constU32(rb.typed_table_slot);
                }
                const uint32_t base = emitBinop(spv::OpIMul, ty_u32_, entry, constU32(typed_buffer_table_layout::kEntryWords));
                auto table_word = [&](uint32_t k) {
                    return addressTableWord(table, k == 0u ? base : emitBinop(spv::OpIAdd, ty_u32_, base, constU32(k)));
                };
                const uint32_t vw1 = table_word(0u);
                const uint32_t num_records = table_word(1u);
                const uint32_t vw3 = table_word(2u);
                const uint32_t delta = table_word(3u);
                const uint32_t stride = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw1, constU32(16u)), 0x3FFFu);
                const uint32_t fmt = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw3, constU32(12u)), 0x7Fu);
                const uint32_t sel = laneAnd(vw3, 0xFFFu);
                const uint32_t oob_raw =
                    emitBinop(spv::OpIEqual, ty_bool_,
                               laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw3, constU32(28u)), 3u), constU32(3u));
                const uint32_t raw = emitBinop(spv::OpLogicalOr, ty_bool_, oob_raw,
                                                emitBinop(spv::OpIEqual, ty_bool_, stride, constU32(0u)));
                const uint32_t byte_addr = emitMubufByteAddr(ins, 0u, stride);
                const uint32_t index = ins.mubuf_idxen ? emitLoad(ty_u32_, v_regs_[ins.vaddr]) : constU32(0u);
                const uint32_t in_bounds = emitBinop(
                    spv::OpLogicalAnd, ty_bool_, active,
                    emitSelect(ty_bool_, raw, emitBinop(spv::OpULessThan, ty_bool_, byte_addr, num_records),
                                emitBinop(spv::OpULessThan, ty_bool_, index, num_records)));
                // Last dword of the V#'s range in the bound storage buffer (nonempty whenever inBounds holds).
                const uint32_t limit =
                    emitSelect(ty_u32_, raw, num_records, emitBinop(spv::OpIMul, ty_u32_, num_records, stride));
                const uint32_t last_dw = emitBinop(
                    spv::OpShiftRightLogical, ty_u32_,
                    emitBinop(spv::OpISub, ty_u32_, emitBinop(spv::OpIAdd, ty_u32_, limit, delta), constU32(1u)),
                    constU32(2u));
                const uint32_t addr = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, delta);
                const uint32_t dw = emitBinop(spv::OpShiftRightLogical, ty_u32_, addr, constU32(2u));
                const uint32_t is_float = emitIsFloatFormat(fmt);
                auto dword_at = [&](uint32_t k) { return k == 0u ? dw : emitBinop(spv::OpIAdd, ty_u32_, dw, constU32(k)); };
                auto open_if = [&](uint32_t cond) {
                    const uint32_t then_lbl = allocId();
                    const uint32_t merge = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {merge, 0u});
                    pushInst(body_, spv::OpBranchConditional, {cond, then_lbl, merge});
                    pushInst(body_, spv::OpLabel, {then_lbl});
                    return merge;
                };
                auto close_if = [&](uint32_t merge) {
                    pushInst(body_, spv::OpBranch, {merge});
                    pushInst(body_, spv::OpLabel, {merge});
                };
                const uint32_t channels = ins.fmt_channels;

                if (is_load)
                {
                    const uint32_t result_var = allocId();
                    pushInst(func_vars_, spv::OpVariable,
                              {typePtr(spv::StorageClassFunction, ty_uvec4_), result_var, spv::StorageClassFunction});
                    emitStore(result_var, makeVector(ty_u32_, {constU32(0u), constU32(0u), constU32(0u), constU32(0u)}));
                    const uint32_t m = open_if(in_bounds);
                    std::array<uint32_t, 4> words{};
                    for (uint32_t k = 0; k < 4u; ++k)
                    {
                        words[k] = emitLoad(ty_u32_, bufPtr(buf, emitGlsl2(GLSLstd450UMin, ty_u32_, dword_at(k), last_dw)));
                    }
                    const uint32_t sub_shift = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(addr, 3u), constU32(3u));
                    emitStore(result_var, emitTypedDecodeCall(fmt, sel, sub_shift, words));
                    close_if(m);
                    const uint32_t texel = emitLoad(ty_uvec4_, result_var);
                    std::array<uint32_t, 4> vals{};
                    for (uint32_t c = 0; c < 4u; ++c)
                    {
                        vals[c] = extract(ty_u32_, texel, c);
                    }
                    if (!ins.mem_d16)
                    {
                        for (uint32_t c = 0; c < channels; ++c)
                        {
                            writeVgprU32(static_cast<uint16_t>(ins.vdata + c), vals[c]);
                        }
                    }
                    else
                    {
                        for (uint32_t c = 0; c < channels; c += 2)
                        {
                            const uint32_t lo = vals[c];
                            const uint32_t hi = (c + 1u < channels) ? vals[c + 1u] : constU32(0u);
                            uint32_t packed = emitSelect(ty_u32_, is_float,
                                                          emitPackHalf2x16(bitcastU32ToF32(lo), bitcastU32ToF32(hi)),
                                                          packU16x2(lo, hi));
                            if (ins.mem_d16_hi)
                            {
                                const uint32_t old_val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
                                packed = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(old_val, 0xFFFFu),
                                                    emitBinop(spv::OpShiftLeftLogical, ty_u32_, packed, constU32(16u)));
                            }
                            writeVgprU32(static_cast<uint16_t>(ins.vdata + c / 2u), packed);
                        }
                    }
                }
                else
                {
                    std::array<uint32_t, 4> vals = read_channels(true);
                    if (ins.mem_d16)
                    {
                        const auto ints = read_channels(false);
                        for (uint32_t c = 0; c < 4u; ++c)
                        {
                            vals[c] = emitSelect(ty_u32_, is_float, vals[c], ints[c]);
                        }
                    }
                    for (uint32_t c = channels; c < 4u; ++c)
                    {
                        vals[c] = constU32(0u);
                    }
                    const uint32_t enc = emitTypedEncodeCall(fmt, vals);
                    const uint32_t words = extract(ty_uvec4_, enc, 0u);
                    const uint32_t bytes = extract(ty_u32_, enc, 1u);
                    const uint32_t m = open_if(in_bounds);
                    const uint32_t w0 = extract(ty_u32_, words, 0u);
                    for (const uint32_t n : {1u, 2u})
                    {
                        const uint32_t mn = open_if(emitBinop(spv::OpIEqual, ty_bool_, bytes, constU32(n)));
                        emitSubdwordStore(bufPtr(buf, dw), spv::ScopeDevice, addr, w0, n);
                        close_if(mn);
                    }
                    for (uint32_t k = 0; k < 4u; ++k)
                    {
                        const uint32_t idx = dword_at(k);
                        const uint32_t cond =
                            emitBinop(spv::OpLogicalAnd, ty_bool_,
                                       emitBinop(spv::OpUGreaterThan, ty_bool_, bytes, constU32(4u * k + 3u)),
                                       emitBinop(spv::OpULessThanEqual, ty_bool_, idx, last_dw));
                        const uint32_t mk = open_if(cond);
                        emitStore(bufPtr(buf, idx), k == 0u ? w0 : extract(ty_u32_, words, k));
                        close_if(mk);
                    }
                    close_if(m);
                }
                return true;
            }

            // [t]buffer_{load,store}_format_*: software conversion when the format is static (MTBUF) or comes
            // from a compile-time V#; otherwise a texel buffer view performs it, or without texel buffers
            // emitBufferTypedRuntime from the V# words in the typed buffer table.
            bool emitBufferTyped(const ir::Instruction& ins, std::string* error)
            {
                const bool is_load = (ins.op == ir::OpKind::buffer_load_format);
                const auto* info = plan_.findInst(ins.source_offset);
                if (info == nullptr || !info->resolved)
                {
                    return failUnresolvedBuffer(ins, error);
                }
                const uint32_t channels = ins.fmt_channels;
                const auto& di = descriptors_.at(info->binding);

                std::array<uint32_t, 4> sel{4u, 5u, 6u, 7u};
                if (info->buf_word3_known)
                {
                    for (uint32_t c = 0; c < 4u; ++c)
                    {
                        sel[c] = (info->buf_word3 >> (3u * c)) & 7u;
                    }
                }

                auto write_channels = [&](const std::array<uint32_t, 4>& vals, bool float_kind) {
                    if (!ins.mem_d16)
                    {
                        for (uint32_t c = 0; c < channels; ++c)
                        {
                            emitStore(v_regs_[ins.vdata + c], vals[c]);
                        }
                        return;
                    }
                    for (uint32_t c = 0; c < channels; c += 2)
                    {
                        const uint32_t lo = vals[c];
                        const uint32_t hi = (c + 1u < channels) ? vals[c + 1u] : constU32(0u);
                        uint32_t packed = float_kind ? emitPackHalf2x16(bitcastU32ToF32(lo), bitcastU32ToF32(hi))
                                                     : packU16x2(lo, hi);
                        if (ins.mem_d16_hi)
                        {
                            const uint32_t old_val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
                            packed = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(old_val, 0xFFFFu),
                                                emitBinop(spv::OpShiftLeftLogical, ty_u32_, packed, constU32(16u)));
                        }
                        emitStore(v_regs_[ins.vdata + c / 2u], packed);
                    }
                };
                auto read_channels = [&](bool float_kind) {
                    std::array<uint32_t, 4> vals{constU32(0u), constU32(0u), constU32(0u), constU32(0u)};
                    for (uint32_t c = 0; c < channels; ++c)
                    {
                        if (!ins.mem_d16)
                        {
                            vals[c] = emitLoad(ty_u32_, v_regs_[ins.vdata + c]);
                            continue;
                        }
                        const uint32_t word = emitLoad(ty_u32_, v_regs_[ins.vdata + c / 2u]);
                        const bool use_hi = ins.mem_d16_hi || ((c & 1u) != 0u);
                        if (float_kind)
                        {
                            const auto [lo, hi] = emitUnpackHalf2x16(word);
                            vals[c] = bitcastF32ToU32(use_hi ? hi : lo);
                        }
                        else
                        {
                            vals[c] = laneAnd(use_hi ? emitBinop(spv::OpShiftRightLogical, ty_u32_, word, constU32(16u)) : word,
                                               0xFFFFu);
                        }
                    }
                    return vals;
                };

                if (!ins.buf_fmt_static && !info->buf_word3_known)
                {
                    if (const auto* rb = plan_.findBinding(info->binding);
                        rb != nullptr && (rb->typed_table_slot != UINT32_MAX || rb->uses_heap_typed_table))
                    {
                        return emitBufferTypedRuntime(ins, *rb, read_channels, error);
                    }
                }

                if (isTexelBufferKind(di.kind))
                {
                    if (ins.mubuf_offen || ins.mubuf_offset != 0u ||
                        !(ins.src[2].type == ir::ValueRef::Kind::null_reg ||
                          (ins.src[2].type == ir::ValueRef::Kind::imm_u32 && ins.src[2].imm == 0u)))
                    {
                        return failMsg(error, "Unsupported byte offset on a runtime-format typed buffer access");
                    }
                    uint32_t merge_lbl = 0;
                    beginExecGuard(merge_lbl);
                    const uint32_t tb = loadDescriptor(info->binding, info->indexed, ins.srsrc, info->index_non_uniform);
                    const uint32_t index = ins.mubuf_idxen ? emitLoad(ty_u32_, v_regs_[ins.vaddr]) : constU32(0u);
                    if (is_load)
                    {
                        const uint32_t texel = allocId();
                        pushInst(body_, (di.kind == ResourceKind::storage_texel_buffer) ? spv::OpImageRead : spv::OpImageFetch,
                                  {vec4TypeOf(di.stype), texel, tb, index});
                        write_channels(texelToU32(texel, di.stype), di.stype == SampledType::f32);
                    }
                    else
                    {
                        if (di.kind != ResourceKind::storage_texel_buffer)
                        {
                            return failMsg(error, "Typed buffer store to a read-only texel buffer binding");
                        }
                        const auto vals = read_channels(di.stype == SampledType::f32);
                        std::vector<uint32_t> comps;
                        for (const uint32_t v : vals)
                        {
                            comps.push_back((di.stype == SampledType::u32) ? v
                                                                            : emitUnop(spv::OpBitcast, scalarTypeOf(di.stype), v));
                        }
                        pushInst(body_, spv::OpImageWrite, {tb, index, makeVector(scalarTypeOf(di.stype), comps)});
                    }
                    endExecGuard(merge_lbl);
                    return true;
                }

                const uint32_t fmt_id = ins.buf_fmt_static ? ins.buf_fmt
                                                           : (info->buf_word3_known ? ((info->buf_word3 >> 12) & 0x7Fu) : 0u);
                const auto fmt = decodeBufFormat(fmt_id);
                if (!fmt.has_value())
                {
                    return failMsg(error, "Unsupported or unknown buffer format " + std::to_string(fmt_id));
                }
                const BufRef buf = resolveBuffer(ins, is_load ? 0u : 1u);
                if (buf.var == 0u)
                {
                    return failUnresolvedBuffer(ins, error);
                }
                const bool float_kind = !isIntKind(fmt->kind);

                uint32_t merge_lbl = 0;
                beginExecGuard(merge_lbl);
                const uint32_t byte_addr = emitMubufByteAddr(ins, info->stride_bytes, buf);
                const uint32_t dw_idx = emitBinop(spv::OpShiftRightLogical, ty_u32_, byte_addr, constU32(2u));
                const uint32_t elem_dwords = std::max<uint32_t>(1u, fmt->bytes / 4u);
                auto channel_word = [&](uint32_t c, const std::vector<uint32_t>& words) -> std::pair<uint32_t, uint32_t> {
                    // Returns (word, bit shift inside that word) holding channel c.
                    if (fmt->bytes <= 4u)
                    {
                        return {words[0], fmt->shift[c]};
                    }
                    return {words[fmt->shift[c] / 32u], fmt->shift[c] % 32u};
                };

                if (is_load)
                {
                    std::vector<uint32_t> words;
                    for (uint32_t k = 0; k < elem_dwords; ++k)
                    {
                        const uint32_t idx = (k == 0u) ? dw_idx : emitBinop(spv::OpIAdd, ty_u32_, dw_idx, constU32(k));
                        words.push_back(emitLoad(ty_u32_, bufPtr(buf, idx)));
                    }
                    if (fmt->bytes < 4u)
                    {
                        const uint32_t sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(byte_addr, 3u), constU32(3u));
                        words[0] = emitBinop(spv::OpShiftRightLogical, ty_u32_, words[0], sh);
                    }
                    const uint32_t one = float_kind ? constU32(0x3F800000u) : constU32(1u);
                    // Verified on RDNA2: channels missing from the format (including W) read as 0.
                    std::array<uint32_t, 4> conv{constU32(0u), constU32(0u), constU32(0u), constU32(0u)};
                    for (uint32_t c = 0; c < fmt->channels; ++c)
                    {
                        const auto [w, sh] = channel_word(c, words);
                        uint32_t raw = (sh == 0u) ? w : emitBinop(spv::OpShiftRightLogical, ty_u32_, w, constU32(sh));
                        if (fmt->bits[c] < 32u)
                        {
                            raw = laneAnd(raw, (1u << fmt->bits[c]) - 1u);
                        }
                        conv[c] = emitChannelToReg(raw, fmt->bits[c], fmt->kind);
                    }
                    std::array<uint32_t, 4> out{};
                    for (uint32_t c = 0; c < 4u; ++c)
                    {
                        switch (sel[c])
                        {
                        case 0u: out[c] = constU32(0u); break;
                        case 1u: out[c] = one; break;
                        case 4u: case 5u: case 6u: case 7u: out[c] = conv[sel[c] - 4u]; break;
                        default: out[c] = constU32(0u); break;
                        }
                    }
                    write_channels(out, float_kind);
                }
                else
                {
                    const auto vals = read_channels(float_kind);
                    std::vector<uint32_t> words(elem_dwords, constU32(0u));
                    for (uint32_t c = 0; c < fmt->channels; ++c)
                    {
                        const uint32_t src = (c < channels) ? vals[c] : constU32(0u);
                        const auto raw = emitRegToChannel(src, fmt->bits[c], fmt->kind);
                        if (!raw.has_value())
                        {
                            return failMsg(error, "Unsupported typed buffer store format " + std::to_string(fmt_id));
                        }
                        const uint32_t w = (fmt->bytes <= 4u) ? 0u : fmt->shift[c] / 32u;
                        const uint32_t sh = (fmt->bytes <= 4u) ? fmt->shift[c] : fmt->shift[c] % 32u;
                        const uint32_t placed = (sh == 0u) ? *raw : emitBinop(spv::OpShiftLeftLogical, ty_u32_, *raw, constU32(sh));
                        words[w] = emitBinop(spv::OpBitwiseOr, ty_u32_, words[w], placed);
                    }
                    if (fmt->bytes < 4u)
                    {
                        emitSubdwordStore(bufPtr(buf, dw_idx), spv::ScopeDevice, byte_addr, words[0], fmt->bytes);
                    }
                    else
                    {
                        for (uint32_t k = 0; k < elem_dwords; ++k)
                        {
                            const uint32_t idx = (k == 0u) ? dw_idx : emitBinop(spv::OpIAdd, ty_u32_, dw_idx, constU32(k));
                            emitStore(bufPtr(buf, idx), words[k]);
                        }
                    }
                }
                endExecGuard(merge_lbl);
                return true;
            }

            static bool failMsg(std::string* error, std::string msg)
            {
                if (error != nullptr)
                {
                    *error = std::move(msg);
                }
                return false;
            }

            static uint32_t sext6(uint32_t v) noexcept
            {
                return static_cast<uint32_t>(static_cast<int32_t>((v & 0x3Fu) << 26) >> 26);
            }

            void beginExecGuard(uint32_t& merge_lbl)
            {
                const uint32_t active = emitLoad(ty_bool_, exec_var_);
                const uint32_t then_lbl = allocId();
                merge_lbl = allocId();
                pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});
                pushInst(body_, spv::OpLabel, {then_lbl});
            }

            void endExecGuard(uint32_t merge_lbl)
            {
                pushInst(body_, spv::OpBranch, {merge_lbl});
                pushInst(body_, spv::OpLabel, {merge_lbl});
            }

            std::array<uint32_t, 4> texelToU32(uint32_t texel, SampledType st)
            {
                std::array<uint32_t, 4> out{};
                for (uint32_t ch = 0; ch < 4u; ++ch)
                {
                    const uint32_t c = extract(scalarTypeOf(st), texel, ch);
                    out[ch] = (st == SampledType::u32) ? c : emitUnop(spv::OpBitcast, ty_u32_, c);
                }
                return out;
            }

            // MIMG lowering. Address dwords follow the GFX10 layout: [offset] [bias] [z-compare] coords... [lod].
            bool emitImageOp(const ir::Instruction& ins, std::string* error)
            {
                using Op = ir::OpKind;
                const auto* info = plan_.findInst(ins.source_offset);
                if (info == nullptr || !info->resolved || descriptors_.count(info->binding) == 0u)
                {
                    return failMsg(error, "Unresolved MIMG image descriptor binding");
                }
                const DescriptorInfo& di = descriptors_.at(info->binding);
                if (!isImageKind(di.kind))
                {
                    return failMsg(error, "MIMG resource is not bound as an image");
                }
                const bool storage = (di.kind == ResourceKind::storage_image);
                const ImageDim dim = static_cast<ImageDim>(ins.mimg_dim & 7u);
                const ImageShape shape = di.shape;
                if (dim == ImageDim::cube && ins.op != Op::image_sample && ins.op != Op::image_gather4 &&
                    ins.op != Op::image_get_resinfo)
                {
                    return failMsg(error, "Unsupported MIMG cube texel addressing (needs a 2D-array view)");
                }
                const uint16_t fl = ins.mimg_flags;
                const bool sampler_op = ins.op == Op::image_sample || ins.op == Op::image_gather4 ||
                                        ins.op == Op::image_get_lod;
                if ((sampler_op || ins.op == Op::image_load_mip) && storage)
                {
                    return failMsg(error, "MIMG sampling/mip access on a storage image binding");
                }
                if ((ins.op == Op::image_store || ins.op == Op::image_store_mip || ins.op == Op::image_atomic) && !storage)
                {
                    return failMsg(error, "MIMG store/atomic on a sampled image binding");
                }
                if (ins.op == Op::image_store_mip)
                {
                    return failMsg(error, "Unsupported image_store_mip (storage images bind a single mip level)");
                }
                const bool gather_lod = ins.op == Op::image_gather4 && (fl & (ir::mimg_flag::lod | ir::mimg_flag::bias)) != 0u;
                bool implicit_lod = (ins.op == Op::image_sample &&
                                     (fl & (ir::mimg_flag::lz | ir::mimg_flag::lod | ir::mimg_flag::deriv)) == 0u) ||
                                    ins.op == Op::image_get_lod ||
                                    (ins.op == Op::image_gather4 && (fl & ir::mimg_flag::bias) != 0u);
                if ((fl & ir::mimg_flag::deriv) != 0u && ins.mimg_a16)
                {
                    return failMsg(error, "Unsupported image_sample_d with A16 coordinates");
                }
                if (implicit_lod && opts_.stage == ShaderStage::vertex)
                {
                    // A hardware VS has no meaningful quads; sample the base level like the compiler does for VS.
                    if (ins.op == Op::image_get_lod)
                    {
                        return failMsg(error, "image_get_lod in a vertex shader");
                    }
                    implicit_lod = false;
                }
                if (implicit_lod && opts_.stage != ShaderStage::pixel && !enableComputeDerivatives(error))
                {
                    return false;
                }
                // Vulkan only takes a non-constant Offset on gathers; a sample's offset must be a compile-time constant.
                std::optional<uint32_t> const_offset{};
                if ((fl & ir::mimg_flag::offset) != 0u && ins.mimg_addr_count > 0u)
                {
                    const_offset = constantVgprBefore(ins, ins.mimg_addr_regs[0]);
                }
                if (ins.op == Op::image_sample && (fl & ir::mimg_flag::offset) != 0u &&
                    (!const_offset.has_value() || shape.spv_dim == spv::DimCube))
                {
                    return failMsg(error, "Unsupported image_sample_*_o (non-constant texel offset)");
                }
                if (ins.op == Op::image_get_lod && dim == ImageDim::cube)
                {
                    return failMsg(error, "Unsupported image_get_lod on a cube");
                }
                if ((fl & ir::mimg_flag::clamp) != 0u && ins.op != Op::image_sample)
                {
                    return failMsg(error, "Unsupported MIMG LOD clamp on a gather");
                }
                if (gather_lod && !opts_.features.gather_bias_lod_amd &&
                    ((fl & ir::mimg_flag::bias) != 0u || (fl & ir::mimg_flag::compare) != 0u || ins.mimg_unrm ||
                     shape.spv_dim != spv::Dim2D || shape.ms || di.stype != SampledType::f32))
                {
                    return failMsg(error, "Unsupported gather4 bias / compare / non-2D explicit LOD without "
                                           "VK_AMD_texture_gather_bias_lod");
                }
                if (sampler_op && !info->has_sampler)
                {
                    return failMsg(error, "MIMG sampling without a resolved sampler");
                }

                const SampledType st = di.stype;
                const uint32_t comp_ty = scalarTypeOf(st);
                const uint32_t vec4_ty = vec4TypeOf(st);
                const bool is_float = (st == SampledType::f32);
                const bool non_uniform = info->index_non_uniform;

                auto int_coords = [&](uint32_t first) {
                    std::vector<uint32_t> c;
                    for (uint32_t i = 0; i < shape.coords; ++i)
                    {
                        c.push_back(mimgComp(ins, first, i, false));
                    }
                    return makeVector(ty_u32_, c);
                };

                // Implicit-LOD ops take derivatives across the quad, so they must run in uniform control flow for
                // every lane (like hardware WQM); results are EXEC-masked on write instead.
                uint32_t merge_lbl = 0;
                texel_write_masked_ = implicit_lod;
                if (!implicit_lod)
                {
                    beginExecGuard(merge_lbl);
                }

                if (ins.op == Op::image_atomic)
                {
                    // Atomics need the image pointer itself (OpImageTexelPointer), not a loaded image.
                    uint32_t img_ptr = di.var;
                    if (di.is_array)
                    {
                        const uint32_t idx =
                            info->indexed ? descriptorArrayIndex(ins.srsrc, non_uniform, false) : constU32(0u);
                        img_ptr = allocId();
                        pushInst(body_, spv::OpAccessChain, {di.elem_ptr_type, img_ptr, di.var, idx});
                        if (non_uniform)
                        {
                            requireNonUniformCap(di.kind);
                            decorateNonUniform(img_ptr);
                        }
                    }
                    const uint32_t coord = int_coords(0u);
                    const uint32_t sample = shape.ms ? mimgComp(ins, 0u, shape.coords, false) : constU32(0u);
                    const uint32_t texel_ptr = allocId();
                    pushInst(body_, spv::OpImageTexelPointer,
                              {typePtr(spv::StorageClassImage, ty_u32_), texel_ptr, img_ptr, coord, sample});
                    if (non_uniform)
                    {
                        decorateNonUniform(texel_ptr);
                    }
                    const uint32_t val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
                    const uint32_t cmp = (ins.atomic == ir::AtomicKind::cmpswap)
                                             ? emitLoad(ty_u32_, v_regs_[ins.vdata + 1u])
                                             : 0u;
                    const uint32_t old_val = emitAtomicRmw(ins.atomic, texel_ptr, spv::ScopeDevice, val, cmp, 0u, true);
                    if (ins.glc)
                    {
                        emitStore(v_regs_[ins.vdata], old_val);
                    }
                    endExecGuard(merge_lbl);
                    return true;
                }

                const uint32_t img = loadDescriptor(info->binding, info->indexed, ins.srsrc, non_uniform);

                switch (ins.op)
                {
                case Op::image_get_resinfo:
                {
                    requireCap(spv::CapabilityImageQuery);
                    const uint32_t n = (shape.spv_dim == spv::DimCube) ? 2u : shape.coords;
                    const uint32_t size_ty = (n == 1u) ? ty_u32_ : ((n == 2u) ? ty_uvec2_ : ty_uvec3_);
                    const uint32_t size = allocId();
                    if (storage || shape.ms)
                    {
                        pushInst(body_, spv::OpImageQuerySize, {size_ty, size, img});
                    }
                    else
                    {
                        pushInst(body_, spv::OpImageQuerySizeLod, {size_ty, size, img, mimgComp(ins, 0u, 0u, false)});
                    }
                    uint32_t levels = constU32(1u);
                    if (!storage && !shape.ms)
                    {
                        levels = allocId();
                        pushInst(body_, spv::OpImageQueryLevels, {ty_u32_, levels, img});
                    }
                    std::array<uint32_t, 4> comps{constU32(1u), constU32(1u), constU32(1u), levels};
                    for (uint32_t i = 0; i < n; ++i)
                    {
                        comps[i] = (n == 1u) ? size : extract(ty_u32_, size, i);
                    }
                    writeTexelResult(ins, comps, false);
                    break;
                }

                case Op::image_load:
                case Op::image_load_mip:
                {
                    const uint32_t coord = int_coords(0u);
                    uint32_t slot = shape.coords;
                    const uint32_t texel = allocId();
                    if (storage)
                    {
                        if (shape.ms)
                        {
                            pushInst(body_, spv::OpImageRead,
                                      {vec4_ty, texel, img, coord, spv::ImageOperandsSampleMask, mimgComp(ins, 0u, slot, false)});
                        }
                        else
                        {
                            pushInst(body_, spv::OpImageRead, {vec4_ty, texel, img, coord});
                        }
                    }
                    else if (shape.ms)
                    {
                        pushInst(body_, spv::OpImageFetch,
                                  {vec4_ty, texel, img, coord, spv::ImageOperandsSampleMask, mimgComp(ins, 0u, slot, false)});
                    }
                    else
                    {
                        const uint32_t lod = (ins.op == Op::image_load_mip) ? mimgComp(ins, 0u, slot, false) : constU32(0u);
                        pushInst(body_, spv::OpImageFetch, {vec4_ty, texel, img, coord, spv::ImageOperandsLodMask, lod});
                    }
                    if (non_uniform)
                    {
                        decorateNonUniform(texel);
                    }
                    writeTexelResult(ins, texelToU32(texel, st), is_float);
                    break;
                }

                case Op::image_store:
                {
                    const uint32_t coord = int_coords(0u);
                    const auto data = readTexelData(ins);
                    std::vector<uint32_t> comps;
                    for (const uint32_t c : data)
                    {
                        comps.push_back((st == SampledType::u32) ? c : emitUnop(spv::OpBitcast, comp_ty, c));
                    }
                    const uint32_t texel = makeVector(comp_ty, comps);
                    if (shape.ms)
                    {
                        pushInst(body_, spv::OpImageWrite,
                                  {img, coord, texel, spv::ImageOperandsSampleMask, mimgComp(ins, 0u, shape.coords, false)});
                    }
                    else
                    {
                        pushInst(body_, spv::OpImageWrite, {img, coord, texel});
                    }
                    break;
                }

                case Op::image_sample:
                case Op::image_gather4:
                {
                    const uint32_t smp =
                        loadDescriptor(info->sampler_binding, info->sampler_indexed, ins.mimg_ssamp, non_uniform);
                    const uint32_t si = allocId();
                    pushInst(body_, spv::OpSampledImage, {typeSampledImage(di.elem_type), si, img, smp});
                    if (non_uniform)
                    {
                        decorateNonUniform(si);
                    }
                    const bool is_cube = shape.spv_dim == spv::DimCube;
                    uint32_t slot = 0;
                    uint32_t offset_dw = 0;
                    if ((fl & ir::mimg_flag::offset) != 0u)
                    {
                        offset_dw = mimgAddr(ins, slot++);
                    }
                    uint32_t bias = 0;
                    if ((fl & ir::mimg_flag::bias) != 0u)
                    {
                        bias = bitcastU32ToF32(mimgAddr(ins, slot++));
                    }
                    uint32_t dref = 0;
                    if ((fl & ir::mimg_flag::compare) != 0u)
                    {
                        dref = bitcastU32ToF32(mimgAddr(ins, slot++));
                    }
                    // _d: {dx[0..g), dy[0..g)} precede the coordinates; g excludes the array layer, and a cube takes
                    // face-space (s, t) derivatives.
                    std::vector<uint32_t> dx;
                    std::vector<uint32_t> dy;
                    if ((fl & ir::mimg_flag::deriv) != 0u)
                    {
                        const uint32_t g = is_cube ? 2u : shape.coords - (shape.arrayed ? 1u : 0u);
                        for (uint32_t i = 0; i < g; ++i) dx.push_back(bitcastU32ToF32(mimgAddr(ins, slot + i)));
                        for (uint32_t i = 0; i < g; ++i) dy.push_back(bitcastU32ToF32(mimgAddr(ins, slot + g + i)));
                        slot += 2u * g;
                    }
                    const uint32_t whole = slot;
                    std::vector<uint32_t> fc;
                    for (uint32_t i = 0; i < shape.coords; ++i)
                    {
                        fc.push_back(bitcastU32ToF32(mimgComp(ins, whole, i, true)));
                    }
                    const uint32_t coord = is_cube ? emitCubeDirection(fc) : makeVector(ty_f32_, fc);
                    uint32_t grad_x = 0;
                    uint32_t grad_y = 0;
                    if (!dx.empty())
                    {
                        grad_x = is_cube ? emitCubeGradient(fc[2], dx[0], dx[1]) : makeVector(ty_f32_, dx);
                        grad_y = is_cube ? emitCubeGradient(fc[2], dy[0], dy[1]) : makeVector(ty_f32_, dy);
                    }
                    // _l / _cl: the LOD or the LOD clamp follows the coordinates.
                    uint32_t lod = 0;
                    if ((fl & ir::mimg_flag::lod) != 0u)
                    {
                        lod = bitcastU32ToF32(mimgComp(ins, whole, shape.coords, true));
                    }
                    uint32_t min_lod = 0;
                    if ((fl & ir::mimg_flag::clamp) != 0u)
                    {
                        requireCap(spv::CapabilityMinLod);
                        min_lod = bitcastU32ToF32(mimgComp(ins, whole, shape.coords, true));
                    }
                    const uint32_t n_off = shape.coords - (shape.arrayed ? 1u : 0u);

                    // Image operands, keyed (and so ordered) by their mask bit as SPIR-V requires.
                    std::map<uint32_t, std::vector<uint32_t>> img_operands;
                    if (const_offset.has_value())
                    {
                        std::vector<int32_t> oc;
                        for (uint32_t i = 0; i < n_off; ++i)
                        {
                            oc.push_back(static_cast<int32_t>(sext6(*const_offset >> (8u * i))));
                        }
                        img_operands[spv::ImageOperandsConstOffsetMask] = {constIvec(oc)};
                    }
                    else if (offset_dw != 0u)
                    {
                        requireCap(spv::CapabilityImageGatherExtended);
                        img_operands[spv::ImageOperandsOffsetMask] = {unpackTexelOffsets(offset_dw, n_off)};
                    }
                    if (min_lod != 0u)
                    {
                        img_operands[spv::ImageOperandsMinLodMask] = {min_lod};
                    }
                    auto emit_with_operands = [&](uint16_t opc, std::vector<uint32_t> ops,
                                                  std::map<uint32_t, std::vector<uint32_t>> extra) {
                        extra.insert(img_operands.begin(), img_operands.end());
                        uint32_t mask = 0;
                        for (const auto& [bit, ids] : extra)
                        {
                            mask |= bit;
                        }
                        if (mask != 0u)
                        {
                            ops.push_back(mask);
                            for (const auto& [bit, ids] : extra)
                            {
                                ops.insert(ops.end(), ids.begin(), ids.end());
                            }
                        }
                        body_.push_back((static_cast<uint32_t>(1u + ops.size()) << 16) | opc);
                        body_.insert(body_.end(), ops.begin(), ops.end());
                    };
                    auto dref_comps = [&](uint32_t r) {
                        return std::array<uint32_t, 4>{(st == SampledType::u32) ? r : emitUnop(spv::OpBitcast, ty_u32_, r),
                                                       constU32(0u), constU32(0u), constU32(0u)};
                    };
                    const uint32_t component = static_cast<uint32_t>(
                        std::countr_zero(static_cast<unsigned>((ins.mimg_dmask != 0u) ? ins.mimg_dmask : 1u)));

                    const uint32_t result = allocId();
                    std::array<uint32_t, 4> comps{};
                    if (ins.op == Op::image_get_lod)
                    {
                        requireCap(spv::CapabilityImageQuery);
                        pushInst(body_, spv::OpImageQueryLod, {ty_vec2_f32_, result, si, coord});
                        comps = {bitcastF32ToU32(extract(ty_f32_, result, 0u)), bitcastF32ToU32(extract(ty_f32_, result, 1u)),
                                 constU32(0u), constU32(0u)};
                    }
                    else if (ins.op == Op::image_sample)
                    {
                        std::map<uint32_t, std::vector<uint32_t>> lod_ops;
                        uint16_t opc = 0;
                        if (implicit_lod)
                        {
                            if (bias != 0u)
                            {
                                lod_ops[spv::ImageOperandsBiasMask] = {bias};
                            }
                            opc = (dref != 0u) ? spv::OpImageSampleDrefImplicitLod : spv::OpImageSampleImplicitLod;
                        }
                        else
                        {
                            if (grad_x != 0u)
                            {
                                lod_ops[spv::ImageOperandsGradMask] = {grad_x, grad_y};
                            }
                            else
                            {
                                lod_ops[spv::ImageOperandsLodMask] = {(lod != 0u) ? lod : constF32(0.0f)};
                            }
                            opc = (dref != 0u) ? spv::OpImageSampleDrefExplicitLod : spv::OpImageSampleExplicitLod;
                        }
                        if (dref != 0u)
                        {
                            emit_with_operands(opc, {comp_ty, result, si, coord, dref}, lod_ops);
                            comps = dref_comps(result);
                        }
                        else
                        {
                            emit_with_operands(opc, {vec4_ty, result, si, coord}, lod_ops);
                            comps = texelToU32(result, st);
                        }
                    }
                    else if (gather_lod && !opts_.features.gather_bias_lod_amd)
                    {
                        comps = emitGatherLodFallback(si, img, fc, lod, offset_dw, const_offset, component, vec4_ty,
                                                         st, non_uniform);
                    }
                    else
                    {
                        std::map<uint32_t, std::vector<uint32_t>> lod_ops;
                        if (gather_lod)
                        {
                            requireCap(spv::CapabilityImageGatherBiasLodAMD);
                            extensions_.insert("SPV_AMD_texture_gather_bias_lod");
                            if (lod != 0u)
                            {
                                lod_ops[spv::ImageOperandsLodMask] = {lod};
                            }
                            else
                            {
                                lod_ops[spv::ImageOperandsBiasMask] = {bias};
                            }
                        }
                        if (dref != 0u)
                        {
                            emit_with_operands(spv::OpImageDrefGather, {vec4_ty, result, si, coord, dref}, lod_ops);
                        }
                        else
                        {
                            emit_with_operands(spv::OpImageGather, {vec4_ty, result, si, coord, constU32(component)},
                                               lod_ops);
                        }
                        comps = texelToU32(result, st);
                    }
                    if (non_uniform)
                    {
                        decorateNonUniform(result);
                    }
                    if (ins.op == Op::image_gather4)
                    {
                        // Gather always returns four texels regardless of DMASK (which selects the channel).
                        ir::Instruction g = ins;
                        g.mimg_dmask = 0xFu;
                        writeTexelResult(g, comps, is_float);
                    }
                    else
                    {
                        writeTexelResult(ins, comps, is_float);
                    }
                    break;
                }

                default:
                    break;
                }

                texel_write_masked_ = false;
                if (merge_lbl != 0u)
                {
                    endExecGuard(merge_lbl);
                }
                return true;
            }

            // Implicit LOD in compute: AMD quads are 4 consecutive lanes, i.e. a linear derivative group.
            bool enableComputeDerivatives(std::string* error)
            {
                const uint64_t total = static_cast<uint64_t>(std::max<uint32_t>(1u, opts_.workgroup_size[0])) *
                                       std::max<uint32_t>(1u, opts_.workgroup_size[1]) *
                                       std::max<uint32_t>(1u, opts_.workgroup_size[2]);
                if ((total % 4u) != 0u)
                {
                    return failMsg(error, "Implicit-LOD sampling needs a workgroup size that is a multiple of 4");
                }
                if (!derivatives_enabled_)
                {
                    derivatives_enabled_ = true;
                    requireCap(spv::CapabilityComputeDerivativeGroupLinearKHR);
                    extensions_.insert("SPV_KHR_compute_shader_derivatives");
                    pushInst(entry_sec_, spv::OpExecutionMode, {main_fn_, spv::ExecutionModeDerivativeGroupLinearKHR});
                }
                return true;
            }

            // RDNA2 float atomics follow MODE.FP_DENORM like the VALU; translated programs run with the D3D default
            // FLOAT_MODE 0xC0 (fp32 denormals flushed, fp16/fp64 preserved), as the oracle UMD does.
            static constexpr bool kAtomicFp32DenormFlush = true;

            struct FloatBits
            {
                uint32_t sign{0};
                uint32_t abs_mask{0};
                uint32_t inf{0};
                uint32_t quiet{0};
                uint32_t min_normal{0};
            };

            FloatBits floatBitConsts(uint32_t ty)
            {
                const bool wide = ty != ty_u32_;
                return {constUint(ty, wide ? 0x8000000000000000ull : 0x80000000u),
                        constUint(ty, wide ? 0x7FFFFFFFFFFFFFFFull : 0x7FFFFFFFu),
                        constUint(ty, wide ? 0x7FF0000000000000ull : 0x7F800000u),
                        constUint(ty, wide ? 0x0008000000000000ull : 0x00400000u),
                        constUint(ty, wide ? 0x0010000000000000ull : 0x00800000u)};
            }

            uint32_t floatBitsIsNan(uint32_t ty, const FloatBits& c, uint32_t x)
            {
                return emitBinop(spv::OpUGreaterThan, ty_bool_, emitBinop(spv::OpBitwiseAnd, ty, x, c.abs_mask), c.inf);
            }

            uint32_t floatBitsIsSnan(uint32_t ty, const FloatBits& c, uint32_t x)
            {
                return emitBinop(spv::OpLogicalAnd, ty_bool_, floatBitsIsNan(ty, c, x),
                                  emitBinop(spv::OpIEqual, ty_bool_, emitBinop(spv::OpBitwiseAnd, ty, x, c.quiet),
                                             constUint(ty, 0u)));
            }

            // Denormals become zero of the same sign where the mode flushes them (fp32 only).
            uint32_t floatBitsFlush(uint32_t ty, const FloatBits& c, uint32_t x)
            {
                if (ty != ty_u32_ || !kAtomicFp32DenormFlush)
                {
                    return x;
                }
                const uint32_t tiny =
                    emitBinop(spv::OpULessThan, ty_bool_, emitBinop(spv::OpBitwiseAnd, ty, x, c.abs_mask), c.min_normal);
                return emitSelect(ty, tiny, emitBinop(spv::OpBitwiseAnd, ty, x, c.sign), x);
            }

            // RDNA2 buffer/global fmin/fmax on raw bits (verified on the Radeon): IEEE minNum/maxNum with -0 < +0 on the
            // flushed operands; a signalling NaN wins (DATA's before MEM's) and comes back quieted, two quiet NaNs give
            // DATA, and one quiet NaN gives the other operand.
            uint32_t emitFloatMinmaxBits(bool is_min, uint32_t ty, uint32_t mem, uint32_t data)
            {
                const FloatBits c = floatBitConsts(ty);
                const uint32_t m = floatBitsFlush(ty, c, mem);
                const uint32_t d = floatBitsFlush(ty, c, data);
                // Unsigned keys in float order: negative values reversed, below the positive ones.
                auto key = [&](uint32_t x) {
                    const uint32_t neg = emitBinop(spv::OpINotEqual, ty_bool_, emitBinop(spv::OpBitwiseAnd, ty, x, c.sign),
                                                    constUint(ty, 0u));
                    return emitSelect(ty, neg, emitUnop(spv::OpNot, ty, x), emitBinop(spv::OpBitwiseOr, ty, x, c.sign));
                };
                const uint32_t pick_d = emitBinop(is_min ? spv::OpULessThan : spv::OpUGreaterThan, ty_bool_, key(d), key(m));
                const uint32_t m_nan = floatBitsIsNan(ty, c, mem);
                const uint32_t d_nan = floatBitsIsNan(ty, c, data);
                uint32_t r = emitSelect(ty, pick_d, d, m);
                r = emitSelect(ty, m_nan, d, r);
                r = emitSelect(ty, d_nan, m, r);
                r = emitSelect(ty, emitBinop(spv::OpLogicalAnd, ty_bool_, m_nan, d_nan), data, r);
                r = emitSelect(ty, floatBitsIsSnan(ty, c, mem), emitBinop(spv::OpBitwiseOr, ty, mem, c.quiet), r);
                r = emitSelect(ty, floatBitsIsSnan(ty, c, data), emitBinop(spv::OpBitwiseOr, ty, data, c.quiet), r);
                return r;
            }

            // fcmpswap's compare: ordered float equality on the flushed operands (+0 == -0, NaN never equal).
            uint32_t emitFloatBitsEqual(uint32_t ty, uint32_t a, uint32_t b)
            {
                const FloatBits c = floatBitConsts(ty);
                const uint32_t fa = floatBitsFlush(ty, c, a);
                const uint32_t fb = floatBitsFlush(ty, c, b);
                const uint32_t both_zero =
                    emitBinop(spv::OpIEqual, ty_bool_,
                               emitBinop(spv::OpBitwiseAnd, ty, emitBinop(spv::OpBitwiseOr, ty, fa, fb), c.abs_mask),
                               constUint(ty, 0u));
                const uint32_t same = emitBinop(spv::OpLogicalOr, ty_bool_, emitBinop(spv::OpIEqual, ty_bool_, fa, fb), both_zero);
                const uint32_t any_nan =
                    emitBinop(spv::OpLogicalOr, ty_bool_, floatBitsIsNan(ty, c, a), floatBitsIsNan(ty, c, b));
                return emitBinop(spv::OpLogicalAnd, ty_bool_, same, emitUnop(spv::OpLogicalNot, ty_bool_, any_nan));
            }

            // Emits an atomic read-modify-write on a u32 (or `ty`: u64) pointer and returns the pre-op value. inc/dec
            // use AMD wrapping semantics (inc: old >= src ? 0 : old + 1; dec: old == 0 || old > src ? src : old - 1),
            // csub saturates at 0 and the float kinds compare as RDNA2 does. None has a SPIR-V equivalent, so they are
            // lowered to a compare-exchange loop (fmin/fmax skip the exchange when the value stays).
            uint32_t emitAtomicRmw(ir::AtomicKind kind, uint32_t ptr, uint32_t scope, uint32_t val, uint32_t cmp,
                                     uint32_t ty = 0u, bool image_mem = false)
            {
                if (ty == 0u)
                {
                    ty = ty_u32_;
                }
                const uint32_t c_scope = constU32(scope);
                uint32_t sem_rmw = spv::MemorySemanticsMaskNone;
                uint32_t sem_load = spv::MemorySemanticsMaskNone;
                if (scope == spv::ScopeDevice && !image_mem)
                {
                    sem_rmw = kMemSemAcquireReleaseDevice;
                    sem_load = kMemSemAcquireDevice;
                }
                const uint32_t c_sem = constU32(sem_rmw);
                const uint32_t c_sem_load = constU32(sem_load);
                uint16_t simple_op = 0;
                switch (kind)
                {
                case ir::AtomicKind::add: simple_op = spv::OpAtomicIAdd; break;
                case ir::AtomicKind::sub: simple_op = spv::OpAtomicISub; break;
                case ir::AtomicKind::and_: simple_op = spv::OpAtomicAnd; break;
                case ir::AtomicKind::or_: simple_op = spv::OpAtomicOr; break;
                case ir::AtomicKind::xor_: simple_op = spv::OpAtomicXor; break;
                case ir::AtomicKind::umin: simple_op = spv::OpAtomicUMin; break;
                case ir::AtomicKind::umax: simple_op = spv::OpAtomicUMax; break;
                case ir::AtomicKind::smin: simple_op = spv::OpAtomicSMin; break;
                case ir::AtomicKind::smax: simple_op = spv::OpAtomicSMax; break;
                case ir::AtomicKind::swap: simple_op = spv::OpAtomicExchange; break;
                default: break;
                }
                if (simple_op != 0)
                {
                    const uint32_t old_val = allocId();
                    pushInst(body_, simple_op, {ty, old_val, ptr, c_scope, c_sem, val});
                    return old_val;
                }
                if (kind == ir::AtomicKind::cmpswap)
                {
                    const uint32_t old_val = allocId();
                    pushInst(body_, spv::OpAtomicCompareExchange,
                             {ty, old_val, ptr, c_scope, c_sem, c_sem_load, val, cmp});
                    return old_val;
                }

                const uint32_t header = allocId();
                const uint32_t body = allocId();
                const uint32_t cont = allocId();
                const uint32_t merge = allocId();
                pushInst(body_, spv::OpBranch, {header});
                pushInst(body_, spv::OpLabel, {header});
                pushInst(body_, spv::OpLoopMerge, {merge, cont, 0u});
                pushInst(body_, spv::OpBranch, {body});
                pushInst(body_, spv::OpLabel, {body});
                const uint32_t cur = allocId();
                pushInst(body_, spv::OpAtomicLoad, {ty, cur, ptr, c_scope, c_sem_load});
                uint32_t next = 0;
                switch (kind)
                {
                case ir::AtomicKind::inc:
                    next = emitSelect(ty, emitBinop(spv::OpUGreaterThanEqual, ty_bool_, cur, val), constUint(ty, 0u),
                                       emitBinop(spv::OpIAdd, ty, cur, constUint(ty, 1u)));
                    break;
                case ir::AtomicKind::dec:
                {
                    const uint32_t wrap = emitBinop(spv::OpLogicalOr, ty_bool_,
                                                     emitBinop(spv::OpIEqual, ty_bool_, cur, constUint(ty, 0u)),
                                                     emitBinop(spv::OpUGreaterThan, ty_bool_, cur, val));
                    next = emitSelect(ty, wrap, val, emitBinop(spv::OpISub, ty, cur, constUint(ty, 1u)));
                    break;
                }
                case ir::AtomicKind::csub:
                    next = emitSelect(ty, emitBinop(spv::OpUGreaterThanEqual, ty_bool_, cur, val),
                                       emitBinop(spv::OpISub, ty, cur, val), constUint(ty, 0u));
                    break;
                case ir::AtomicKind::fmin:
                case ir::AtomicKind::fmax:
                    next = emitFloatMinmaxBits(kind == ir::AtomicKind::fmin, ty, cur, val);
                    break;
                default: // fcmpswap
                    next = emitSelect(ty, emitFloatBitsEqual(ty, cur, cmp), val, cur);
                    break;
                }
                if (kind == ir::AtomicKind::fmin || kind == ir::AtomicKind::fmax)
                {
                    // Contended bounds updates mostly keep the value; the atomic load already linearizes those.
                    const uint32_t exchange = allocId();
                    pushInst(body_, spv::OpBranchConditional, {emitBinop(spv::OpIEqual, ty_bool_, next, cur), merge, exchange});
                    pushInst(body_, spv::OpLabel, {exchange});
                }
                const uint32_t seen = allocId();
                pushInst(body_, spv::OpAtomicCompareExchange, {ty, seen, ptr, c_scope, c_sem, c_sem_load, next, cur});
                const uint32_t done = emitBinop(spv::OpIEqual, ty_bool_, seen, cur);
                pushInst(body_, spv::OpBranchConditional, {done, merge, cont});
                pushInst(body_, spv::OpLabel, {cont});
                pushInst(body_, spv::OpBranch, {header});
                pushInst(body_, spv::OpLabel, {merge});
                return cur;
            }

            // Stores the low `bytes` bytes of `val` at byte address `byte_addr` inside the dword `ptr` without
            // disturbing neighbouring bytes written concurrently by other lanes.
            // Low `bytes` bytes of `raw`, zero- or sign-extended to 32 bits.
            uint32_t extendSubdword(uint32_t raw, uint32_t bytes, bool is_signed)
            {
                const uint32_t bits = bytes * 8u;
                uint32_t v = laneAnd(raw, (1u << bits) - 1u);
                if (is_signed)
                {
                    const uint32_t s = constU32(32u - bits);
                    v = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, s), s);
                }
                return v;
            }

            // Writes a sub-dword DS load result to VDST: whole register, or one half for the _d16[_hi] forms (the
            // other half is preserved). Callers are inside the EXEC guard.
            void storeDsResult(const ir::Instruction& ins, uint32_t value)
            {
                uint32_t v = value;
                if (ins.mem_d16)
                {
                    const uint32_t old_val = emitLoad(ty_u32_, v_regs_[ins.vdst]);
                    v = ins.mem_d16_hi
                            ? emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(old_val, 0x0000FFFFu),
                                         emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, constU32(16u)))
                            : emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(old_val, 0xFFFF0000u), laneAnd(v, 0xFFFFu));
                }
                emitStore(v_regs_[ins.vdst], v);
            }

            void emitSubdwordStore(uint32_t ptr, uint32_t scope, uint32_t byte_addr, uint32_t val, uint32_t bytes)
            {
                const uint32_t low_mask = (bytes == 1u) ? 0xFFu : 0xFFFFu;
                const uint32_t sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(byte_addr, 3u), constU32(3u));
                const uint32_t mask = emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(low_mask), sh);
                const uint32_t bits = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(val, low_mask), sh);
                const uint32_t c_scope = constU32(scope);
                const uint32_t c_sem = constU32(spv::MemorySemanticsMaskNone);
                const uint32_t r0 = allocId();
                pushInst(body_, spv::OpAtomicAnd, {ty_u32_, r0, ptr, c_scope, c_sem, emitUnop(spv::OpNot, ty_u32_, mask)});
                const uint32_t r1 = allocId();
                pushInst(body_, spv::OpAtomicOr, {ty_u32_, r1, ptr, c_scope, c_sem, bits});
            }

            // Reads `val` from `src_lane` with DPP/permlane bounds semantics: a source lane is invalid when out
            // of range or EXEC-inactive (unless fetch-inactive); invalid lanes read 0 when bound_ctrl is set,
            // otherwise the destination lane is left unwritten.
            std::pair<uint32_t, uint32_t> emitLaneFetch(uint32_t val, uint32_t src_lane, uint32_t in_range,
                                                          bool fi, bool bc)
            {
                const uint32_t lane_mask = constU32(opts_.wave32 ? 31u : 63u);
                const uint32_t safe_lane = emitBinop(spv::OpBitwiseAnd, ty_u32_, src_lane, lane_mask);
                const uint32_t fetched = emitShuffle(ty_u32_, val, safe_lane);
                uint32_t valid = in_range;
                if (!fi)
                {
                    const uint32_t src_active = emitShuffle(ty_bool_, emitLoad(ty_bool_, exec_var_), safe_lane);
                    valid = emitBinop(spv::OpLogicalAnd, ty_bool_, valid, src_active);
                }
                const uint32_t value = emitSelect(ty_u32_, valid, fetched, constU32(0u));
                uint32_t write_en = emitLoad(ty_bool_, exec_var_);
                if (!bc)
                {
                    write_en = emitBinop(spv::OpLogicalAnd, ty_bool_, write_en, valid);
                }
                return {value, write_en};
            }

            void emitLaneFetchWrite(uint16_t dst_reg, uint32_t val, uint32_t src_lane, uint32_t in_range, bool fi,
                                       bool bc)
            {
                const auto [value, write_en] = emitLaneFetch(val, src_lane, in_range, fi, bc);
                const uint32_t old_val = emitLoad(ty_u32_, v_regs_[dst_reg]);
                emitStore(v_regs_[dst_reg], emitSelect(ty_u32_, write_en, value, old_val));
            }

            uint32_t laneAnd(uint32_t lane, uint32_t mask) { return emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(mask)); }

            bool emitDppPrologue(const ir::Instruction& ins, std::string* error)
            {
                const uint32_t lane = emitWaveLaneId();
                uint32_t src_lane = 0;
                uint32_t in_range = const_true_;
                bool bc = false;
                if (ins.has_dpp8)
                {
                    // Verified on RDNA2: DPP8 has no bound_ctrl and writes 0 when the source lane is inactive.
                    bc = true;
                    const uint32_t sh = emitBinop(spv::OpIMul, ty_u32_, laneAnd(lane, 7u), constU32(3u));
                    const uint32_t sel = laneAnd(
                        emitBinop(spv::OpShiftRightLogical, ty_u32_, constU32(ins.dpp8_sel), sh), 7u);
                    src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(lane, 0xFFFFFFF8u), sel);
                }
                else
                {
                    const uint32_t ctrl = ins.dpp_ctrl;
                    const uint32_t n = ctrl & 0xFu;
                    const uint32_t row_base = laneAnd(lane, 0xFFFFFFF0u);
                    const uint32_t in_row = laneAnd(lane, 15u);
                    bc = ins.dpp_bound_ctrl;
                    if (ctrl <= 0xFFu) // quad_perm
                    {
                        const uint32_t sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(lane, 3u),
                                                       constU32(1u));
                        const uint32_t sel = laneAnd(
                            emitBinop(spv::OpShiftRightLogical, ty_u32_, constU32(ctrl), sh), 3u);
                        src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(lane, 0xFFFFFFFCu), sel);
                    }
                    else if (ctrl >= 0x101u && ctrl <= 0x10Fu) // row_shl
                    {
                        src_lane = emitBinop(spv::OpIAdd, ty_u32_, lane, constU32(n));
                        in_range = emitBinop(spv::OpULessThan, ty_bool_, in_row, constU32(16u - n));
                    }
                    else if (ctrl >= 0x111u && ctrl <= 0x11Fu) // row_shr
                    {
                        src_lane = emitBinop(spv::OpISub, ty_u32_, lane, constU32(n));
                        in_range = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, in_row, constU32(n));
                    }
                    else if (ctrl >= 0x121u && ctrl <= 0x12Fu) // row_ror
                    {
                        const uint32_t r = laneAnd(emitBinop(spv::OpISub, ty_u32_, in_row, constU32(n)), 15u);
                        src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, row_base, r);
                    }
                    else if (ctrl == 0x140u || ctrl == 0x141u) // row_mirror / row_half_mirror
                    {
                        const uint32_t m = (ctrl == 0x140u) ? 15u : 7u;
                        const uint32_t r = emitBinop(spv::OpISub, ty_u32_, constU32(m), laneAnd(lane, m));
                        src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(lane, 0xFFFFFFFFu ^ m), r);
                    }
                    else if (ctrl >= 0x150u && ctrl <= 0x15Fu) // row_share
                    {
                        src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, row_base, constU32(n));
                    }
                    else if (ctrl >= 0x160u && ctrl <= 0x16Fu) // row_xmask
                    {
                        src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, row_base,
                                              emitBinop(spv::OpBitwiseXor, ty_u32_, in_row, constU32(n)));
                    }
                    else
                    {
                        if (error != nullptr)
                        {
                            *error = "Unsupported DPP16 control " + std::to_string(ctrl);
                        }
                        return false;
                    }
                }

                auto [value, write_en] = emitLaneFetch(readU32(ins.src[0]), src_lane, in_range, ins.dpp_fi, bc);
                if (ins.has_dpp16 && (ins.dpp_row_mask != 0xFu || ins.dpp_bank_mask != 0xFu))
                {
                    // Row/bank masks only gate the destination write, not the source fetch.
                    const uint32_t row_bit = laneAnd(
                        emitBinop(spv::OpShiftRightLogical, ty_u32_, constU32(ins.dpp_row_mask),
                                   emitBinop(spv::OpShiftRightLogical, ty_u32_, lane, constU32(4u))),
                        1u);
                    const uint32_t bank_bit = laneAnd(
                        emitBinop(spv::OpShiftRightLogical, ty_u32_, constU32(ins.dpp_bank_mask),
                                   laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, lane, constU32(2u)), 3u)),
                        1u);
                    const uint32_t both = emitBinop(spv::OpBitwiseAnd, ty_u32_, row_bit, bank_bit);
                    write_en = emitBinop(spv::OpLogicalAnd, ty_bool_, write_en,
                                          emitBinop(spv::OpINotEqual, ty_bool_, both, constU32(0u)));
                }
                dpp_src_val_ = value;
                dpp_write_en_ = write_en;
                dpp_src_ref_ = &ins.src[0];
                return true;
            }

            static bool isLdsMemoryOp(ir::OpKind op) noexcept
            {
                using K = ir::OpKind;
                switch (op)
                {
                case K::ds_write_b32: case K::ds_read_b32: case K::ds_write2_b32: case K::ds_read2_b32:
                case K::ds_write2st64_b32: case K::ds_read2st64_b32: case K::ds_write_b64: case K::ds_read_b64:
                case K::ds_write_b128: case K::ds_read_b128: case K::ds_add_u32: case K::ds_add_rtn_u32:
                case K::ds_atomic: case K::ds_atomic_rtn: case K::ds_write_b16: case K::ds_write_b8:
                case K::ds_read_sub: case K::ds_write2_b64: case K::ds_write2st64_b64: case K::ds_read2_b64:
                case K::ds_read2st64_b64: case K::ds_cmpst_rtn_b32:
                    return true;
                default:
                    return false;
                }
            }

            static bool isGlobalMemOp(ir::OpKind op) noexcept
            {
                using K = ir::OpKind;
                switch (op)
                {
                case K::global_load: case K::global_store: case K::global_load_sub: case K::global_store_sub:
                case K::global_atomic:
                    return true;
                default:
                    return false;
                }
            }

            static bool isBufferMemOp(ir::OpKind op) noexcept
            {
                using K = ir::OpKind;
                switch (op)
                {
                case K::buffer_load: case K::buffer_store: case K::buffer_atomic_add: case K::buffer_atomic_sub:
                case K::buffer_atomic_and: case K::buffer_atomic_or: case K::buffer_atomic_xor:
                case K::buffer_atomic_umin: case K::buffer_atomic_umax: case K::buffer_atomic_smin:
                case K::buffer_atomic_smax: case K::buffer_atomic_swap: case K::buffer_atomic_cmpswap:
                case K::buffer_atomic_inc: case K::buffer_atomic_dec: case K::buffer_atomic:
                case K::buffer_load_sub: case K::buffer_store_sub: case K::buffer_load_format:
                case K::buffer_store_format:
                    return true;
                default:
                    return false;
                }
            }

            static bool isImageMemOp(ir::OpKind op) noexcept
            {
                using K = ir::OpKind;
                switch (op)
                {
                case K::image_load: case K::image_store: case K::image_load_mip: case K::image_store_mip:
                case K::image_sample: case K::image_gather4: case K::image_get_lod: case K::image_get_resinfo:
                case K::image_atomic: case K::image_bvh_intersect_ray:
                    return true;
                default:
                    return false;
                }
            }

            struct LaneShadow
            {
                uint32_t val_var{0};
                uint32_t valid_var{0};
            };

            static uint32_t laneKey(uint32_t vgpr, uint32_t lane) noexcept
            {
                return (vgpr << 6) | (lane & 63u);
            }

            // Pre-scans the program (!dual_ only) to identify:
            //  1. Pure SGPR spill VGPRs: VGPRs accessed exclusively via constant-lane scalar v_writelane_b32
            //     and constant-lane v_readlane_b32 (and not initialized by the stage prologue). Each written
            //     (vgpr, lane) gets a Function-scope uint32 OpVariable, making spills immune to wave32
            //     downgrading, partial waves and subgroup broadcasts, and promoting cleanly to SSA.
            //  2. Non-pure VGPR scalar shadows: for VGPRs that mix constant-lane v_writelane_b32 / v_readlane_b32
            //     with regular vector ops, each (vgpr, lane) both written and read gets a {val, valid} shadow
            //     invalidated whenever a non-v_writelane instruction may write that VGPR.
            void analyzeLaneSpills(uint32_t c0)
            {
                if (dual_)
                {
                    return;
                }
                using Op = ir::OpKind;
                using K = ir::ValueRef::Kind;
                bool any_lane_op = false;
                for (const auto& bb : prog_.blocks)
                {
                    for (const auto& ins : bb.insts)
                    {
                        if (ins.op == Op::v_writelane_b32 || ins.op == Op::v_readlane_b32)
                        {
                            any_lane_op = true;
                            break;
                        }
                    }
                    if (any_lane_op)
                    {
                        break;
                    }
                }
                if (!any_lane_op)
                {
                    return;
                }

                const uint32_t lane_mask = opts_.wave32 ? 31u : 63u;
                std::vector<uint8_t> non_pure(num_vgprs_, 0u);
                std::vector<uint64_t> writelane_lanes(num_vgprs_, 0ull);
                std::vector<uint64_t> readlane_lanes(num_vgprs_, 0ull);
                auto mark_non_pure = [&](uint32_t first, uint32_t count) {
                    for (uint32_t k = 0; k < count && first + k < num_vgprs_; ++k)
                    {
                        non_pure[first + k] = 1u;
                    }
                };
                auto mark_ref = [&](const ir::ValueRef& ref) {
                    if (ref.type == K::vgpr)
                    {
                        mark_non_pure(ref.reg, std::max<uint32_t>(1u, ref.dwords));
                    }
                };

                // Stage-prologue VGPRs hold hardware inputs, so they are never pure SGPR spill registers.
                switch (opts_.stage)
                {
                case ShaderStage::compute:
                    mark_non_pure(0u, 3u);
                    break;
                case ShaderStage::vertex:
                {
                    const auto& g = gfx();
                    mark_non_pure(g.legacy_es ? 5u : 0u, 1u);
                    mark_non_pure(g.legacy_es ? 8u : 3u, 1u);
                    for (const auto& a : g.vertex_attributes)
                    {
                        mark_non_pure(a.vgpr, std::min<uint32_t>(a.channels, 4u));
                    }
                    break;
                }
                case ShaderStage::pixel:
                {
                    static constexpr uint8_t kVgprs[16] = {2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1};
                    uint32_t reg = 0u;
                    const uint32_t addr = gfx().spi_ps_input_addr;
                    for (uint32_t bit = 0; bit < 16u; ++bit)
                    {
                        if (((addr >> bit) & 1u) != 0u)
                        {
                            reg += kVgprs[bit];
                        }
                    }
                    mark_non_pure(0u, reg);
                    break;
                }
                case ShaderStage::geometry:
                    mark_non_pure(0u, 5u);
                    break;
                case ShaderStage::mesh:
                    mark_non_pure(5u, 1u);
                    break;
                }

                for (const auto& bb : prog_.blocks)
                {
                    for (const auto& ins : bb.insts)
                    {
                        if (ins.op == Op::v_movrels_b32 || ins.op == Op::v_movreld_b32 ||
                            ins.op == Op::v_movrelsd_b32)
                        {
                            std::fill(non_pure.begin(), non_pure.end(), 1u);
                            continue;
                        }
                        if (ins.op == Op::v_writelane_b32)
                        {
                            const bool clean = ins.dst.type == K::vgpr && ins.dst.reg < num_vgprs_ &&
                                               ins.src_count >= 2u && ins.src[0].type != K::vgpr &&
                                               ins.src[1].type == K::imm_u32 && !ins.has_dpp16 && !ins.has_dpp8 &&
                                               !ins.has_sdwa;
                            if (clean)
                            {
                                const uint32_t lane = ins.src[1].imm & lane_mask;
                                writelane_lanes[ins.dst.reg] |= (uint64_t{1} << lane);
                            }
                            else
                            {
                                mark_ref(ins.dst);
                                for (uint8_t i = 0; i < ins.src_count; ++i)
                                {
                                    mark_ref(ins.src[i]);
                                }
                            }
                            continue;
                        }
                        if (ins.op == Op::v_readlane_b32)
                        {
                            const bool clean = ins.src_count >= 2u && ins.src[0].type == K::vgpr &&
                                               ins.src[0].reg < num_vgprs_ && ins.src[1].type == K::imm_u32 &&
                                               ins.dst.type != K::vgpr && !ins.has_dpp16 && !ins.has_dpp8 &&
                                               !ins.has_sdwa;
                            if (clean)
                            {
                                const uint32_t lane = ins.src[1].imm & lane_mask;
                                readlane_lanes[ins.src[0].reg] |= (uint64_t{1} << lane);
                            }
                            else
                            {
                                mark_ref(ins.dst);
                                for (uint8_t i = 0; i < ins.src_count; ++i)
                                {
                                    mark_ref(ins.src[i]);
                                }
                            }
                            continue;
                        }
                        if (ins.op == Op::s_swappc_b64 || ins.op == Op::s_setpc_b64)
                        {
                            // Vertex fetch attributes are already marked above; s_setpc_b64 writes no VGPRs.
                            continue;
                        }

                        mark_ref(ins.dst);
                        mark_ref(ins.sdst);
                        for (uint8_t i = 0; i < ins.src_count; ++i)
                        {
                            mark_ref(ins.src[i]);
                        }
                        if (ins.op == Op::exp_export)
                        {
                            for (uint32_t i = 0; i < 4u; ++i)
                            {
                                if (((ins.exp_en >> i) & 1u) != 0u)
                                {
                                    const uint32_t slot = ins.exp_compr ? i / 2u : i;
                                    mark_non_pure(ins.exp_vsrc[slot], 1u);
                                }
                            }
                        }
                        if (isGlobalMemOp(ins.op))
                        {
                            const uint32_t dw = std::max<uint32_t>(4u, static_cast<uint32_t>(ins.data_dwords));
                            mark_non_pure(ins.vaddr, ins.saddr >= 106u ? 2u : 1u);
                            mark_non_pure(ins.vdata, dw);
                            if (ins.op == Op::global_atomic)
                            {
                                mark_non_pure(ins.vdst, std::max<uint32_t>(2u, static_cast<uint32_t>(ins.data_dwords)));
                            }
                        }
                        if (isBufferMemOp(ins.op))
                        {
                            const uint32_t dw = std::max<uint32_t>({4u, static_cast<uint32_t>(ins.data_dwords),
                                                                    static_cast<uint32_t>(ins.fmt_channels)});
                            if (ins.mubuf_offen || ins.mubuf_idxen)
                            {
                                mark_non_pure(ins.vaddr, (ins.mubuf_offen && ins.mubuf_idxen) ? 2u : 1u);
                            }
                            mark_non_pure(ins.vdata, dw);
                        }
                        if (isImageMemOp(ins.op))
                        {
                            const uint32_t dw = std::max<uint32_t>(5u, static_cast<uint32_t>(ins.data_dwords));
                            mark_non_pure(ins.vdata, dw);
                            for (uint32_t c = 0; c < ins.mimg_addr_count && c < ins.mimg_addr_regs.size(); ++c)
                            {
                                mark_non_pure(ins.mimg_addr_regs[c], 1u);
                            }
                            if (ins.mimg_addr_count == 0u)
                            {
                                mark_non_pure(ins.vaddr, 4u);
                            }
                        }
                        if (isLdsMemoryOp(ins.op) || ins.op == Op::ds_swizzle_b32 || ins.op == Op::ds_permute_b32 ||
                            ins.op == Op::ds_bpermute_b32)
                        {
                            const uint32_t dw = std::max<uint32_t>(4u, static_cast<uint32_t>(ins.data_dwords));
                            mark_non_pure(ins.vaddr, 1u);
                            mark_non_pure(ins.vdata, dw);
                            mark_non_pure(ins.vdata1, dw);
                            mark_non_pure(ins.vdst, dw);
                        }
                    }
                }

                pure_spill_vgpr_.assign(num_vgprs_, 0u);
                vgpr_shadows_.assign(num_vgprs_, {});
                for (uint32_t v = 0; v < num_vgprs_; ++v)
                {
                    const uint64_t wl = writelane_lanes[v];
                    const uint64_t rl = readlane_lanes[v];
                    if (wl == 0ull && rl == 0ull)
                    {
                        continue;
                    }
                    if (non_pure[v] == 0u)
                    {
                        pure_spill_vgpr_[v] = 1u;
                        for (uint32_t lane = 0; lane < 64u; ++lane)
                        {
                            if (((wl >> lane) & 1ull) == 0ull)
                            {
                                continue;
                            }
                            const uint32_t var = allocId();
                            pushInst(func_vars_, spv::OpVariable,
                                     {ty_ptr_fn_u32_, var, spv::StorageClassFunction, c0});
                            pure_spill_vars_.emplace(laneKey(v, lane), var);
                        }
                    }
                    else
                    {
                        const uint64_t both = wl & rl;
                        if (both == 0ull)
                        {
                            continue;
                        }
                        shadowed_vgprs_.push_back(v);
                        for (uint32_t lane = 0; lane < 64u; ++lane)
                        {
                            if (((both >> lane) & 1ull) == 0ull)
                            {
                                continue;
                            }
                            LaneShadow s{};
                            s.val_var = allocId();
                            s.valid_var = allocId();
                            pushInst(func_vars_, spv::OpVariable,
                                     {ty_ptr_fn_u32_, s.val_var, spv::StorageClassFunction, c0});
                            pushInst(func_vars_, spv::OpVariable,
                                     {ty_ptr_fn_bool_, s.valid_var, spv::StorageClassFunction, const_false_});
                            lane_shadows_.emplace(laneKey(v, lane), s);
                            vgpr_shadows_[v].emplace_back(lane, s);
                        }
                    }
                }
            }

            void invalidateLaneShadows(const ir::Instruction& ins)
            {
                if (dual_ || shadowed_vgprs_.empty())
                {
                    return;
                }
                using Op = ir::OpKind;
                if (ins.op == Op::v_writelane_b32 || ins.op == Op::v_readlane_b32 || ins.op == Op::s_setpc_b64)
                {
                    return;
                }
                auto clear_vgpr = [&](uint32_t v) {
                    if (v >= vgpr_shadows_.size())
                    {
                        return;
                    }
                    for (const auto& [lane, s] : vgpr_shadows_[v])
                    {
                        (void)lane;
                        emitStore(s.valid_var, const_false_);
                    }
                };
                if (ins.op == Op::s_swappc_b64)
                {
                    if (opts_.stage == ShaderStage::vertex)
                    {
                        for (const auto& a : gfx().vertex_attributes)
                        {
                            const uint32_t ch = std::min<uint32_t>(a.channels, 4u);
                            for (uint32_t c = 0; c < ch; ++c)
                            {
                                clear_vgpr(a.vgpr + c);
                            }
                        }
                    }
                    return;
                }
                for (const uint32_t v : shadowed_vgprs_)
                {
                    bool writes = ir::mayWriteVgpr(ins, v);
                    if (!writes && ins.op == Op::global_atomic && ins.dst.type == ir::ValueRef::Kind::vgpr)
                    {
                        const uint32_t dw = std::max<uint32_t>(2u, ins.dst.dwords);
                        writes = v >= ins.vdst && v < ins.vdst + dw;
                    }
                    if (!writes && ins.op == Op::buffer_load_format)
                    {
                        const uint32_t dw = std::max<uint32_t>(static_cast<uint32_t>(ins.data_dwords),
                                                               static_cast<uint32_t>(ins.fmt_channels));
                        writes = v >= ins.vdata && v < ins.vdata + dw;
                    }
                    if (!writes && ins.op == Op::buffer_atomic && ins.mem_bytes == 8u)
                    {
                        const uint32_t dw = std::max<uint32_t>(2u, static_cast<uint32_t>(ins.data_dwords));
                        writes = v >= ins.vdata && v < ins.vdata + dw;
                    }
                    if (!writes && ins.op == Op::image_bvh_intersect_ray)
                    {
                        const uint32_t dw = std::max<uint32_t>(4u, static_cast<uint32_t>(ins.data_dwords));
                        writes = v >= ins.vdata && v < ins.vdata + dw;
                    }
                    if (writes)
                    {
                        clear_vgpr(v);
                    }
                }
            }

            bool emitInstruction(const ir::Instruction& ins, std::string* error)
            {
                if (!allowsDeferredVgprWrite(ins))
                {
                    flushAllPendingVgprs();
                }
                if (thread_)
                {
                    // EXEC is only known inside the instruction: branch conditions and block glue load it.
                    if (reduction_steps_.contains(&ins))
                    {
                        if (ins.op == ir::OpKind::v_permlanex16_b32 || ins.op == ir::OpKind::v_permlane16_b32)
                        {
                            writeVgprU32(ins.dst.reg, readU32(ins.src[0])); // the combine that follows is skipped
                        }
                        return true;
                    }
                    exec_known_ = exec_true_.contains(&ins);
                    exec_stored_ = false;
                    const bool ok = emitBankInstruction(ins, error);
                    exec_known_ = false;
                    if (ok && exec_stored_ && !writesExec(ins))
                    {
                        return failMsg(error, "EXEC written by an instruction the per-thread analysis took as keeping it");
                    }
                    return ok;
                }
                if (!dual_ || ins.op == ir::OpKind::barrier || ins.op == ir::OpKind::wait_vscnt)
                {
                    return emitBankInstruction(ins, error);
                }
                if (bankUniform(ins))
                {
                    if (!emitBankInstruction(ins, error))
                    {
                        return false;
                    }
                    copyScalarResults(ins);
                    return true;
                }
                const size_t start = body_.size();
                bank_prefix_.clear();
                in_bank_pass_ = true;
                for (uint32_t bank = 0; bank < 2u; ++bank)
                {
                    selectBank(bank);
                    if (!emitBankInstruction(ins, error))
                    {
                        in_bank_pass_ = false;
                        selectBank(0u);
                        return false;
                    }
                }
                in_bank_pass_ = false;
                selectBank(0u);
                body_.insert(body_.begin() + static_cast<std::ptrdiff_t>(start), bank_prefix_.begin(), bank_prefix_.end());
                emitBankMerges();
                return true;
            }

            bool emitBankInstruction(const ir::Instruction& ins, std::string* error)
            {
                if (!ins.has_dpp16 && !ins.has_dpp8)
                {
                    defer_vgpr_writes_ = allowsDeferredVgprWrite(ins);
                    const bool ok = emitInstructionImpl(ins, error);
                    defer_vgpr_writes_ = false;
                    if (!ok)
                    {
                        return false;
                    }
                    invalidateLaneShadows(ins);
                    return true;
                }
                flushPendingVgprs();
                if (!emitDppPrologue(ins, error))
                {
                    return false;
                }
                const bool ok = emitInstructionImpl(ins, error);
                dpp_src_ref_ = nullptr;
                dpp_src_val_ = 0u;
                dpp_write_en_ = 0u;
                if (ok)
                {
                    invalidateLaneShadows(ins);
                }
                return ok;
            }

            bool emitInstructionImpl(const ir::Instruction& ins, std::string* error)
            {
                using Op = ir::OpKind;
                if (isGraphics() && legacyRingStage() && isLdsMemoryOp(ins.op))
                {
                    return emitRingDs(ins, error);
                }

                switch (ins.op)
                {
                case Op::nop:
                case Op::endpgm:
                case Op::branch:
                case Op::cbranch_scc0:
                case Op::cbranch_scc1:
                case Op::cbranch_vccz:
                case Op::cbranch_vccnz:
                case Op::cbranch_execz:
                case Op::cbranch_execnz:
                    return true;

                case Op::exp_export:
                    return gfxExport(ins, error);
                case Op::interp_p1_f32:
                case Op::interp_p2_f32:
                case Op::interp_mov_f32:
                case Op::interp_p1ll_f16:
                case Op::interp_p1lv_f16:
                case Op::interp_p2_f16:
                    return gfxInterp(ins, error);
                case Op::s_swappc_b64:
                    if (opts_.stage != ShaderStage::vertex)
                    {
                        return failMsg(error, "Unsupported scalar instruction: s_swappc_b64 (subroutine call)");
                    }
                    // The only call in a hardware VS is to the fetch shader, which loads the attributes into their
                    // table VGPRs; the return address it leaves behind is never used.
                    gfxFetchAttributes();
                    if (ins.dst.type == ir::ValueRef::Kind::sgpr)
                    {
                        storeSgprInit(ins.dst.reg, constU32(0u));
                        storeSgprInit(ins.dst.reg + 1u, constU32(0u));
                    }
                    return true;
                case Op::s_sendmsg:
                    if (opts_.stage == ShaderStage::geometry)
                    {
                        return emitGsMessage(ins, error);
                    }
                    // GS_ALLOC_REQ: mesh output counts are declared up front (gfxProlog); other messages have no
                    // Vulkan-visible effect.
                    return true;
                case Op::s_setpc_b64:
                    // A legacy ES ends by jumping to the GS half of the merged wave (s6:s7); here the stages split.
                    if (isLegacyEs())
                    {
                        return true;
                    }
                    return failMsg(error, "Unsupported scalar instruction: s_setpc_b64 (indirect jump)");

                case Op::barrier:
                    // In a merged ES+GS wave the barrier orders ESGS ring writes before the GS reads them.
                    if (legacyRingStage())
                    {
                        return true;
                    }
                    if (isGraphics() && opts_.stage != ShaderStage::mesh)
                    {
                        return failMsg(error, "s_barrier in a vertex/pixel shader");
                    }
                    if (alloc_barriers_.contains(ins.source_offset))
                    {
                        return true;
                    }
                    pushInst(body_, spv::OpControlBarrier,
                              {constU32(spv::ScopeWorkgroup), constU32(spv::ScopeWorkgroup),
                               constU32(kMemSemAcquireReleaseWorkgroup)});
                    return true;

                case Op::wait_vscnt:
                    if (has_device_coherence_)
                    {
                        pushInst(body_, spv::OpMemoryBarrier,
                                 {constU32(spv::ScopeDevice), constU32(kMemSemAcquireReleaseDevice)});
                    }
                    return true;

                case Op::s_mov:
                {
                    const bool full_mask_op = opts_.wave32;
                    if (full_mask_op && ins.dst.isMaskSpecial())
                    {
                        writeMaskDst(ins.dst, readMask(ins.src[0]));
                    }
                    else
                    {
                        const uint32_t u = readU32(ins.src[0]);
                        uint32_t m = 0u;
                        if (full_mask_op &&
                            (ins.dst.type != ir::ValueRef::Kind::sgpr || needsSgprMask(ins.dst.reg)) &&
                            (ins.src[0].isMaskSpecial() || ins.src[0].type == ir::ValueRef::Kind::sgpr))
                        {
                            m = readMask(ins.src[0]);
                        }
                        writeSgprU32(ins.dst, u, m);
                    }
                    return true;
                }

                case Op::s_mov_b64:
                    if (ins.dst.isMaskSpecial())
                    {
                        writeMaskDst(ins.dst, readMask(ins.src[0]));
                    }
                    else if (ins.dst.type == ir::ValueRef::Kind::sgpr)
                    {
                        const uint32_t lo = readU32(ins.src[0]);
                        const uint32_t m =
                            (needsSgprMask(ins.dst.reg) &&
                             (ins.src[0].isMaskSpecial() || ins.src[0].type == ir::ValueRef::Kind::sgpr))
                                ? readMask(ins.src[0])
                                : 0u;
                        const uint32_t hi = readU32Hi(ins.src[0]);
                        writeSgprU32(ins.dst, lo, m);
                        if (ins.dst.reg + 1u < num_sgprs_)
                        {
                            emitStore(s_regs_[ins.dst.reg + 1u], hi);
                            if (m == 0u)
                            {
                                refreshSgprMask(ins.dst.reg + 1u);
                            }
                        }
                    }
                    return true;

                case Op::s_cmov:
                {
                    const uint32_t scc = emitLoad(ty_bool_, scc_var_);
                    const bool full_mask_op = opts_.wave32 || ins.dst.dwords >= 2u;
                    if (full_mask_op && ins.dst.isMaskSpecial())
                    {
                        const uint32_t sel = emitSelect(ty_bool_, scc, readMask(ins.src[0]), readMask(ins.dst));
                        writeMaskDst(ins.dst, sel);
                    }
                    else
                    {
                        const uint32_t sel_u = emitSelect(ty_u32_, scc, readU32(ins.src[0]), readU32(ins.dst));
                        uint32_t sel_m = 0u;
                        if (full_mask_op && (ins.dst.type != ir::ValueRef::Kind::sgpr || needsSgprMask(ins.dst.reg)))
                        {
                            sel_m = emitSelect(ty_bool_, scc, readMask(ins.src[0]), readMask(ins.dst));
                        }
                        writeSgprU32(ins.dst, sel_u, sel_m);
                        if (ins.dst.type == ir::ValueRef::Kind::sgpr && ins.dst.dwords == 2u &&
                            ins.dst.reg + 1u < num_sgprs_)
                        {
                            const uint32_t old_hi = emitLoad(ty_u32_, s_regs_[ins.dst.reg + 1u]);
                            const uint32_t new_hi = readU32Hi(ins.src[0]);
                            emitStore(s_regs_[ins.dst.reg + 1u], emitSelect(ty_u32_, scc, new_hi, old_hi));
                        }
                    }
                    return true;
                }

                case Op::s_cselect:
                {
                    const uint32_t scc = emitLoad(ty_bool_, scc_var_);
                    const bool full_mask_op = opts_.wave32 || ins.dst.dwords >= 2u;
                    if (full_mask_op && ins.dst.isMaskSpecial())
                    {
                        const uint32_t sel = emitSelect(ty_bool_, scc, readMask(ins.src[0]), readMask(ins.src[1]));
                        writeMaskDst(ins.dst, sel);
                    }
                    else
                    {
                        const uint32_t sel_u = emitSelect(ty_u32_, scc, readU32(ins.src[0]), readU32(ins.src[1]));
                        uint32_t sel_m = 0u;
                        if (full_mask_op && (ins.dst.type != ir::ValueRef::Kind::sgpr || needsSgprMask(ins.dst.reg)))
                        {
                            sel_m = emitSelect(ty_bool_, scc, readMask(ins.src[0]), readMask(ins.src[1]));
                        }
                        writeSgprU32(ins.dst, sel_u, sel_m);
                        if (ins.dst.type == ir::ValueRef::Kind::sgpr && ins.dst.dwords == 2u &&
                            ins.dst.reg + 1u < num_sgprs_)
                        {
                            const uint32_t hi0 = readU32Hi(ins.src[0]);
                            const uint32_t hi1 = readU32Hi(ins.src[1]);
                            emitStore(s_regs_[ins.dst.reg + 1u], emitSelect(ty_u32_, scc, hi0, hi1));
                        }
                    }
                    return true;
                }

                case Op::s_not:
                {
                    const bool full_mask_op = opts_.wave32 || ins.dst.dwords >= 2u;
                    if (full_mask_op && ins.dst.isMaskSpecial())
                    {
                        const uint32_t b = emitUnop(spv::OpLogicalNot, ty_bool_, readMask(ins.src[0]));
                        writeMaskDst(ins.dst, b);
                        storeSccAny(b);
                    }
                    else
                    {
                        const uint32_t u = emitUnop(spv::OpNot, ty_u32_, readU32(ins.src[0]));
                        uint32_t b = 0u;
                        if (full_mask_op && (ins.dst.type != ir::ValueRef::Kind::sgpr || needsSgprMask(ins.dst.reg)))
                        {
                            b = emitUnop(spv::OpLogicalNot, ty_bool_, readMask(ins.src[0]));
                        }
                        writeSgprU32(ins.dst, u, b);
                        uint32_t any_bits = u;
                        if (ins.dst.type == ir::ValueRef::Kind::sgpr && ins.dst.dwords == 2u &&
                            ins.dst.reg + 1u < num_sgprs_)
                        {
                            const uint32_t hi = emitUnop(spv::OpNot, ty_u32_, readU32Hi(ins.src[0]));
                            emitStore(s_regs_[ins.dst.reg + 1u], hi);
                            any_bits = emitBinop(spv::OpBitwiseOr, ty_u32_, u, hi);
                        }
                        emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, any_bits, constU32(0u)));
                    }
                    return true;
                }

                case Op::s_abs_i32:
                {
                    const uint32_t res = emitGlsl1(GLSLstd450SAbs, ty_u32_, readU32(ins.src[0]));
                    writeSgprU32(ins.dst, res);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, res, constU32(0u)));
                    return true;
                }

                case Op::s_brev:
                {
                    const uint32_t res = emitUnop(spv::OpBitReverse, ty_u32_, readU32(ins.src[0]));
                    writeSgprU32(ins.dst, res);
                    return true;
                }

                case Op::s_add_u32:
                {
                    const uint32_t pair = emitBinop(spv::OpIAddCarry, ty_u32_pair_, readU32(ins.src[0]), readU32(ins.src[1]));
                    const uint32_t sum = allocId();
                    const uint32_t carry = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, sum, pair, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, carry, pair, 1u});
                    writeSgprU32(ins.dst, sum);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, carry, constU32(0u)));
                    return true;
                }

                case Op::s_sub_u32:
                {
                    const uint32_t pair = emitBinop(spv::OpISubBorrow, ty_u32_pair_, readU32(ins.src[0]), readU32(ins.src[1]));
                    const uint32_t diff = allocId();
                    const uint32_t borrow = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, diff, pair, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, borrow, pair, 1u});
                    writeSgprU32(ins.dst, diff);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, borrow, constU32(0u)));
                    return true;
                }

                case Op::s_add_i32:
                {
                    const uint32_t a = readU32(ins.src[0]);
                    const uint32_t b = readU32(ins.src[1]);
                    const uint32_t sum = emitBinop(spv::OpIAdd, ty_u32_, a, b);
                    writeSgprU32(ins.dst, sum);
                    // Signed overflow: ((a ^ sum) & (b ^ sum)) < 0
                    const uint32_t ov = emitBinop(
                        spv::OpBitwiseAnd, ty_u32_, emitBinop(spv::OpBitwiseXor, ty_u32_, a, sum),
                        emitBinop(spv::OpBitwiseXor, ty_u32_, b, sum));
                    emitStore(scc_var_, emitBinop(spv::OpSLessThan, ty_bool_, ov, constU32(0u)));
                    return true;
                }

                case Op::s_sub_i32:
                {
                    const uint32_t a = readU32(ins.src[0]);
                    const uint32_t b = readU32(ins.src[1]);
                    const uint32_t diff = emitBinop(spv::OpISub, ty_u32_, a, b);
                    writeSgprU32(ins.dst, diff);
                    const uint32_t ov = emitBinop(
                        spv::OpBitwiseAnd, ty_u32_, emitBinop(spv::OpBitwiseXor, ty_u32_, a, b),
                        emitBinop(spv::OpBitwiseXor, ty_u32_, a, diff));
                    emitStore(scc_var_, emitBinop(spv::OpSLessThan, ty_bool_, ov, constU32(0u)));
                    return true;
                }

                case Op::s_addc_u32:
                {
                    const uint32_t cin = emitSelect(ty_u32_, emitLoad(ty_bool_, scc_var_), constU32(1u), constU32(0u));
                    const uint32_t p1 = emitBinop(spv::OpIAddCarry, ty_u32_pair_, readU32(ins.src[0]), readU32(ins.src[1]));
                    const uint32_t s1 = allocId(), c1 = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, s1, p1, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, c1, p1, 1u});
                    const uint32_t p2 = emitBinop(spv::OpIAddCarry, ty_u32_pair_, s1, cin);
                    const uint32_t s2 = allocId(), c2 = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, s2, p2, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, c2, p2, 1u});
                    writeSgprU32(ins.dst, s2);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_,
                                                    emitBinop(spv::OpBitwiseOr, ty_u32_, c1, c2), constU32(0u)));
                    return true;
                }

                case Op::s_subb_u32:
                {
                    const uint32_t bin = emitSelect(ty_u32_, emitLoad(ty_bool_, scc_var_), constU32(1u), constU32(0u));
                    const uint32_t p1 = emitBinop(spv::OpISubBorrow, ty_u32_pair_, readU32(ins.src[0]), readU32(ins.src[1]));
                    const uint32_t d1 = allocId(), b1 = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, d1, p1, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, b1, p1, 1u});
                    const uint32_t p2 = emitBinop(spv::OpISubBorrow, ty_u32_pair_, d1, bin);
                    const uint32_t d2 = allocId(), b2 = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, d2, p2, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, b2, p2, 1u});
                    writeSgprU32(ins.dst, d2);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_,
                                                    emitBinop(spv::OpBitwiseOr, ty_u32_, b1, b2), constU32(0u)));
                    return true;
                }

                case Op::s_mul_i32:
                    writeSgprU32(ins.dst, emitBinop(spv::OpIMul, ty_u32_, readU32(ins.src[0]), readU32(ins.src[1])));
                    return true;

                case Op::s_mul_hi_u32:
                {
                    const uint32_t pair = emitBinop(spv::OpUMulExtended, ty_u32_pair_, readU32(ins.src[0]), readU32(ins.src[1]));
                    const uint32_t hi = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, hi, pair, 1u});
                    writeSgprU32(ins.dst, hi);
                    return true;
                }

                case Op::s_mul_hi_i32:
                {
                    const uint32_t pair = emitBinop(spv::OpSMulExtended, ty_u32_pair_, readU32(ins.src[0]), readU32(ins.src[1]));
                    const uint32_t hi = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, hi, pair, 1u});
                    writeSgprU32(ins.dst, hi);
                    return true;
                }

                case Op::s_min_i32:
                case Op::s_min_u32:
                case Op::s_max_i32:
                case Op::s_max_u32:
                {
                    const uint32_t a = readU32(ins.src[0]);
                    const uint32_t b = readU32(ins.src[1]);
                    uint32_t glsl_op = GLSLstd450SMin;
                    uint16_t cmp_op = spv::OpSLessThan;
                    if (ins.op == Op::s_min_u32) { glsl_op = GLSLstd450UMin; cmp_op = spv::OpULessThan; }
                    else if (ins.op == Op::s_max_i32) { glsl_op = GLSLstd450SMax; cmp_op = spv::OpSGreaterThan; }
                    else if (ins.op == Op::s_max_u32) { glsl_op = GLSLstd450UMax; cmp_op = spv::OpUGreaterThan; }
                    writeSgprU32(ins.dst, emitGlsl2(glsl_op, ty_u32_, a, b));
                    emitStore(scc_var_, emitBinop(cmp_op, ty_bool_, a, b));
                    return true;
                }

                case Op::s_and:
                case Op::s_or:
                case Op::s_xor:
                case Op::s_andn2:
                case Op::s_orn2:
                case Op::s_nand:
                case Op::s_nor:
                case Op::s_xnor:
                {
                    const bool full_mask_op = opts_.wave32 || ins.dst.dwords >= 2u;
                    if (full_mask_op && ins.dst.isMaskSpecial())
                    {
                        const uint32_t b = emitBoolCombine(ins.op, readMask(ins.src[0]), readMask(ins.src[1]));
                        writeMaskDst(ins.dst, b);
                        storeSccAny(b);
                    }
                    else
                    {
                        const uint32_t u = emitU32BitwiseCombine(ins.op, readU32(ins.src[0]), readU32(ins.src[1]));
                        uint32_t b = 0u;
                        if (full_mask_op && (ins.dst.type != ir::ValueRef::Kind::sgpr || needsSgprMask(ins.dst.reg)))
                        {
                            b = emitBoolCombine(ins.op, readMask(ins.src[0]), readMask(ins.src[1]));
                        }
                        writeSgprU32(ins.dst, u, b);
                        uint32_t any_bits = u;
                        if (ins.dst.type == ir::ValueRef::Kind::sgpr && ins.dst.dwords == 2u &&
                            ins.dst.reg + 1u < num_sgprs_)
                        {
                            const uint32_t hi = emitU32BitwiseCombine(ins.op, readU32Hi(ins.src[0]),
                                                                         readU32Hi(ins.src[1]));
                            emitStore(s_regs_[ins.dst.reg + 1u], hi);
                            any_bits = emitBinop(spv::OpBitwiseOr, ty_u32_, u, hi);
                        }
                        emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, any_bits, constU32(0u)));
                    }
                    return true;
                }

                case Op::s_and_saveexec:
                case Op::s_or_saveexec:
                case Op::s_xor_saveexec:
                case Op::s_andn2_saveexec:
                case Op::s_orn2_saveexec:
                case Op::s_nand_saveexec:
                case Op::s_nor_saveexec:
                case Op::s_xnor_saveexec:
                case Op::s_andn1_saveexec:
                case Op::s_orn1_saveexec:
                {
                    if (!opts_.wave32 && ins.dst.dwords == 1u)
                    {
                        // 32-bit saveexec in wave64 touches EXEC_LO only and leaves EXEC_HI intact.
                        const uint32_t old_lo = readU32(ir::ValueRef::makeExec());
                        const uint32_t rhs = readU32(ins.src[0]);
                        uint32_t new_lo = 0;
                        switch (ins.op)
                        {
                        case Op::s_and_saveexec: new_lo = emitU32BitwiseCombine(Op::s_and, old_lo, rhs); break;
                        case Op::s_or_saveexec: new_lo = emitU32BitwiseCombine(Op::s_or, old_lo, rhs); break;
                        case Op::s_xor_saveexec: new_lo = emitU32BitwiseCombine(Op::s_xor, old_lo, rhs); break;
                        case Op::s_andn2_saveexec: new_lo = emitU32BitwiseCombine(Op::s_andn2, rhs, old_lo); break;
                        case Op::s_orn2_saveexec: new_lo = emitU32BitwiseCombine(Op::s_orn2, rhs, old_lo); break;
                        case Op::s_nand_saveexec: new_lo = emitU32BitwiseCombine(Op::s_nand, old_lo, rhs); break;
                        case Op::s_nor_saveexec: new_lo = emitU32BitwiseCombine(Op::s_nor, old_lo, rhs); break;
                        case Op::s_xnor_saveexec: new_lo = emitU32BitwiseCombine(Op::s_xnor, old_lo, rhs); break;
                        case Op::s_andn1_saveexec: new_lo = emitU32BitwiseCombine(Op::s_andn2, old_lo, rhs); break;
                        case Op::s_orn1_saveexec: new_lo = emitU32BitwiseCombine(Op::s_orn2, old_lo, rhs); break;
                        default: new_lo = old_lo; break;
                        }
                        writeSgprU32(ins.dst, old_lo, 0u);
                        writeSgprU32(ir::ValueRef::makeExec(), new_lo, 0u);
                        emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, new_lo, constU32(0u)));
                        return true;
                    }
                    const uint32_t old_exec = emitLoad(ty_bool_, exec_var_);
                    const uint32_t rhs = readMask(ins.src[0]);
                    writeMaskDst(ins.dst, old_exec);
                    // Note: AMD s_andn2_saveexec_b32 D, S0 sets EXEC = S0 & ~EXEC (src0 first, old_exec second!)
                    uint32_t new_exec = 0;
                    if (ins.op == Op::s_andn2_saveexec || ins.op == Op::s_orn2_saveexec ||
                        ins.op == Op::s_andn1_saveexec || ins.op == Op::s_orn1_saveexec)
                    {
                        new_exec = emitBoolCombine(ins.op, rhs, old_exec);
                    }
                    else
                    {
                        new_exec = emitBoolCombine(ins.op, old_exec, rhs);
                    }
                    emitStore(exec_var_, new_exec);
                    storeSccAny(new_exec);
                    return true;
                }

                case Op::s_lshl:
                case Op::s_lshr:
                case Op::s_ashr:
                {
                    const uint32_t a = readU32(ins.src[0]);
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(31u));
                    const uint16_t sop = (ins.op == Op::s_lshl)
                                             ? spv::OpShiftLeftLogical
                                             : (ins.op == Op::s_lshr ? spv::OpShiftRightLogical
                                                                     : spv::OpShiftRightArithmetic);
                    const uint32_t res = emitBinop(sop, ty_u32_, a, sh);
                    writeSgprU32(ins.dst, res);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, res, constU32(0u)));
                    return true;
                }

                case Op::s_lshl1_add_u32:
                case Op::s_lshl2_add_u32:
                case Op::s_lshl3_add_u32:
                case Op::s_lshl4_add_u32:
                {
                    const uint32_t sh = 1u + static_cast<uint32_t>(static_cast<uint16_t>(ins.op) -
                                                                   static_cast<uint16_t>(Op::s_lshl1_add_u32));
                    const uint32_t shifted = emitBinop(spv::OpShiftLeftLogical, ty_u32_, readU32(ins.src[0]), constU32(sh));
                    const uint32_t res = emitBinop(spv::OpIAdd, ty_u32_, shifted, readU32(ins.src[1]));
                    writeSgprU32(ins.dst, res);
                    return true;
                }

                case Op::s_bfe_u32:
                case Op::s_bfe_i32:
                {
                    const uint32_t packed = readU32(ins.src[1]);
                    const uint32_t width = emitBinop(spv::OpShiftRightLogical, ty_u32_, packed, constU32(16u));
                    const uint32_t res = emitBfe(readU32(ins.src[0]), packed, width, ins.op == Op::s_bfe_i32);
                    writeSgprU32(ins.dst, res);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, res, constU32(0u)));
                    return true;
                }

                case Op::s_bfm_b32:
                {
                    const uint32_t width = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[0]), constU32(31u));
                    const uint32_t offset = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(31u));
                    const uint32_t m =
                        emitBinop(spv::OpISub, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(1u), width),
                                   constU32(1u));
                    writeSgprU32(ins.dst, emitBinop(spv::OpShiftLeftLogical, ty_u32_, m, offset));
                    return true;
                }

                case Op::s_bfm_b64:
                {
                    // D.u64 = ((1 << S0[5:0]) - 1) << S1[5:0], in 32-bit halves (SPIR-V shifts >= 32 are undefined).
                    const uint32_t c31 = constU32(31u);
                    const uint32_t c32 = constU32(32u);
                    const uint32_t width = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[0]), constU32(63u));
                    const uint32_t offset = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(63u));
                    auto low_bits = [&](uint32_t n) {
                        // (1 << n) - 1 for n in [0, 32]
                        const uint32_t full = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, n, c32);
                        const uint32_t part = emitBinop(spv::OpISub, ty_u32_,
                                                         emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(1u),
                                                                    emitBinop(spv::OpBitwiseAnd, ty_u32_, n, c31)),
                                                         constU32(1u));
                        return emitSelect(ty_u32_, full, constU32(0xFFFFFFFFu), part);
                    };
                    const uint32_t w_ge32 = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, width, c32);
                    const uint32_t m_lo = low_bits(width);
                    const uint32_t m_hi = emitSelect(ty_u32_, w_ge32, low_bits(emitBinop(spv::OpISub, ty_u32_, width, c32)),
                                                      constU32(0u));
                    const uint32_t s = emitBinop(spv::OpBitwiseAnd, ty_u32_, offset, c31);
                    const uint32_t o_ge32 = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, offset, c32);
                    const uint32_t s_zero = emitBinop(spv::OpIEqual, ty_bool_, s, constU32(0u));
                    const uint32_t carry = emitSelect(ty_u32_, s_zero, constU32(0u),
                                                       emitBinop(spv::OpShiftRightLogical, ty_u32_, m_lo,
                                                                  emitBinop(spv::OpISub, ty_u32_, c32, s)));
                    const uint32_t lo_s = emitBinop(spv::OpShiftLeftLogical, ty_u32_, m_lo, s);
                    const uint32_t hi_s = emitBinop(spv::OpBitwiseOr, ty_u32_,
                                                     emitBinop(spv::OpShiftLeftLogical, ty_u32_, m_hi, s), carry);
                    const uint32_t out_lo = emitSelect(ty_u32_, o_ge32, constU32(0u), lo_s);
                    const uint32_t out_hi = emitSelect(ty_u32_, o_ge32, lo_s, hi_s);
                    ir::ValueRef dst = ins.dst;
                    dst.dwords = 2u;
                    if (dst.type == ir::ValueRef::Kind::sgpr)
                    {
                        emitStore(s_regs_[dst.reg], out_lo);
                        if (dst.reg + 1u < num_sgprs_)
                        {
                            emitStore(s_regs_[dst.reg + 1u], out_hi);
                            refreshSgprMask(dst.reg + 1u);
                        }
                        refreshSgprMask(dst.reg);
                    }
                    else
                    {
                        writeMaskWords(dst, out_lo, out_hi);
                    }
                    return true;
                }

                case Op::s_sext_i32_i8:
                case Op::s_sext_i32_i16:
                {
                    const uint32_t sh = constU32(ins.op == Op::s_sext_i32_i8 ? 24u : 16u);
                    const uint32_t res = emitBinop(spv::OpShiftRightArithmetic, ty_u32_,
                                                    emitBinop(spv::OpShiftLeftLogical, ty_u32_, readU32(ins.src[0]), sh),
                                                    sh);
                    writeSgprU32(ins.dst, res);
                    return true;
                }

                case Op::s_bcnt1_i32_b32:
                {
                    const uint32_t res = emitUnop(spv::OpBitCount, ty_u32_, readU32(ins.src[0]));
                    writeSgprU32(ins.dst, res);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, res, constU32(0u)));
                    return true;
                }

                case Op::s_ff1_i32_b32:
                    writeSgprU32(ins.dst, emitGlsl1(GLSLstd450FindILsb, ty_u32_, readU32(ins.src[0])));
                    return true;

                case Op::s_flbit_i32_b32:
                {
                    const uint32_t x = readU32(ins.src[0]);
                    const uint32_t msb = emitGlsl1(GLSLstd450FindUMsb, ty_u32_, x);
                    const uint32_t cnt = emitBinop(spv::OpISub, ty_u32_, constU32(31u), msb);
                    const uint32_t is_z = emitBinop(spv::OpIEqual, ty_bool_, x, constU32(0u));
                    writeSgprU32(ins.dst, emitSelect(ty_u32_, is_z, constU32(0xFFFFFFFFu), cnt));
                    return true;
                }

                case Op::s_cmp:
                {
                    const bool is64 = ins.ctype == ir::CmpType::u64 || ins.ctype == ir::CmpType::i64;
                    const uint32_t cmp =
                        is64 ? emitCmpInt64(ins.pred, ins.ctype == ir::CmpType::i64,
                                              readSrcU64(ins.src[0], ins.ctype == ir::CmpType::i64),
                                              readSrcU64(ins.src[1], ins.ctype == ir::CmpType::i64))
                             : emitCmpInt(ins.pred, ins.ctype == ir::CmpType::i32, readU32(ins.src[0]),
                                            readU32(ins.src[1]));
                    emitStore(scc_var_, cmp);
                    return true;
                }

                case Op::s_bitcmp0_b32:
                case Op::s_bitcmp1_b32:
                {
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(31u));
                    const uint32_t bit = emitBinop(
                        spv::OpBitwiseAnd, ty_u32_, emitBinop(spv::OpShiftRightLogical, ty_u32_, readU32(ins.src[0]), sh),
                        constU32(1u));
                    const uint32_t target = constU32(ins.op == Op::s_bitcmp1_b32 ? 1u : 0u);
                    emitStore(scc_var_, emitBinop(spv::OpIEqual, ty_bool_, bit, target));
                    return true;
                }

                case Op::s_bitset0_b32:
                case Op::s_bitset1_b32:
                {
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[0]), constU32(31u));
                    const uint32_t bit = emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(1u), sh);
                    const uint32_t old_val = readU32(ins.src[1]);
                    const uint32_t res =
                        (ins.op == Op::s_bitset1_b32)
                            ? emitBinop(spv::OpBitwiseOr, ty_u32_, old_val, bit)
                            : emitBinop(spv::OpBitwiseAnd, ty_u32_, old_val, emitUnop(spv::OpNot, ty_u32_, bit));
                    writeSgprU32(ins.dst, res);
                    return true;
                }

                case Op::s_wqm:
                {
                    auto wqm = [&](uint32_t w) {
                        uint32_t t = emitBinop(spv::OpBitwiseOr, ty_u32_, w,
                                                emitBinop(spv::OpShiftRightLogical, ty_u32_, w, constU32(1u)));
                        t = emitBinop(spv::OpBitwiseOr, ty_u32_, t,
                                       emitBinop(spv::OpShiftRightLogical, ty_u32_, t, constU32(2u)));
                        t = emitBinop(spv::OpBitwiseAnd, ty_u32_, t, constU32(0x11111111u));
                        return emitBinop(spv::OpIMul, ty_u32_, t, constU32(0xFu));
                    };
                    const uint32_t lo = wqm(readU32(ins.src[0]));
                    if (!opts_.wave32 && ins.dst.dwords == 1u)
                    {
                        writeSgprU32(ins.dst, lo, 0u);
                        emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, lo, constU32(0u)));
                        return true;
                    }
                    const bool is64 = ins.dst.dwords >= 2u;
                    const uint32_t hi = is64 ? wqm(readU32Hi(ins.src[0])) : constU32(0u);
                    writeMaskWords(ins.dst, lo, hi);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_,
                                                    emitBinop(spv::OpBitwiseOr, ty_u32_, lo, hi), constU32(0u)));
                    return true;
                }

                case Op::s_bcnt1_i32_b64:
                {
                    const uint32_t res = emitBinop(spv::OpIAdd, ty_u32_, emitUnop(spv::OpBitCount, ty_u32_, readU32(ins.src[0])),
                                                    emitUnop(spv::OpBitCount, ty_u32_, readU32Hi(ins.src[0])));
                    writeSgprU32(ins.dst, res);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, res, constU32(0u)));
                    return true;
                }

                case Op::s_ff1_i32_b64:
                {
                    const uint32_t lo = readU32(ins.src[0]);
                    const uint32_t hi = readU32Hi(ins.src[0]);
                    const uint32_t lo_idx = emitGlsl1(GLSLstd450FindILsb, ty_u32_, lo);
                    const uint32_t hi_idx = emitGlsl1(GLSLstd450FindILsb, ty_u32_, hi);
                    const uint32_t hi_res = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, hi, constU32(0u)),
                                                        constU32(0xFFFFFFFFu),
                                                        emitBinop(spv::OpIAdd, ty_u32_, hi_idx, constU32(32u)));
                    writeSgprU32(ins.dst, emitSelect(ty_u32_, emitBinop(spv::OpINotEqual, ty_bool_, lo, constU32(0u)),
                                                        lo_idx, hi_res));
                    return true;
                }

                case Op::s_andn2_wrexec:
                case Op::s_andn1_wrexec:
                {
                    // EXEC = S0 & ~EXEC (andn2) or ~S0 & EXEC (andn1); D = EXEC; SCC = EXEC != 0.
                    if (!opts_.wave32 && ins.dst.dwords == 1u)
                    {
                        const uint32_t old_lo = readU32(ir::ValueRef::makeExec());
                        const uint32_t s0 = readU32(ins.src[0]);
                        uint32_t new_lo = 0;
                        if (ins.op == Op::s_andn2_wrexec)
                        {
                            new_lo = emitU32BitwiseCombine(Op::s_andn2, s0, old_lo);
                        }
                        else
                        {
                            new_lo = emitU32BitwiseCombine(Op::s_andn2, old_lo, s0);
                        }
                        writeSgprU32(ir::ValueRef::makeExec(), new_lo, 0u);
                        writeSgprU32(ins.dst, new_lo, 0u);
                        emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, new_lo, constU32(0u)));
                        return true;
                    }
                    const uint32_t ex = emitLoad(ty_bool_, exec_var_);
                    const uint32_t s0 = readMask(ins.src[0]);
                    const uint32_t new_exec =
                        (ins.op == Op::s_andn2_wrexec)
                            ? emitBinop(spv::OpLogicalAnd, ty_bool_, s0, emitUnop(spv::OpLogicalNot, ty_bool_, ex))
                            : emitBinop(spv::OpLogicalAnd, ty_bool_, emitUnop(spv::OpLogicalNot, ty_bool_, s0), ex);
                    emitStore(exec_var_, new_exec);
                    writeMaskDst(ins.dst, new_exec);
                    storeSccAny(new_exec);
                    return true;
                }

                case Op::s_lshl_b64:
                case Op::s_lshr_b64:
                {
                    const uint32_t lo = readU32(ins.src[0]);
                    const uint32_t hi = readU32Hi(ins.src[0]);
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(63u));
                    const uint32_t ge32 = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, sh, constU32(32u));
                    const uint32_t s = emitBinop(spv::OpBitwiseAnd, ty_u32_, sh, constU32(31u));
                    const uint32_t inv = emitBinop(spv::OpISub, ty_u32_, constU32(32u), s);
                    const uint32_t s_zero = emitBinop(spv::OpIEqual, ty_bool_, s, constU32(0u));
                    uint32_t out_lo = 0;
                    uint32_t out_hi = 0;
                    if (ins.op == Op::s_lshl_b64)
                    {
                        const uint32_t carry = emitSelect(ty_u32_, s_zero, constU32(0u),
                                                           emitBinop(spv::OpShiftRightLogical, ty_u32_, lo, inv));
                        const uint32_t lo_s = emitBinop(spv::OpShiftLeftLogical, ty_u32_, lo, s);
                        const uint32_t hi_s = emitBinop(spv::OpBitwiseOr, ty_u32_,
                                                         emitBinop(spv::OpShiftLeftLogical, ty_u32_, hi, s), carry);
                        out_lo = emitSelect(ty_u32_, ge32, constU32(0u), lo_s);
                        out_hi = emitSelect(ty_u32_, ge32, lo_s, hi_s);
                    }
                    else
                    {
                        const uint32_t carry = emitSelect(ty_u32_, s_zero, constU32(0u),
                                                           emitBinop(spv::OpShiftLeftLogical, ty_u32_, hi, inv));
                        const uint32_t hi_s = emitBinop(spv::OpShiftRightLogical, ty_u32_, hi, s);
                        const uint32_t lo_s = emitBinop(spv::OpBitwiseOr, ty_u32_,
                                                         emitBinop(spv::OpShiftRightLogical, ty_u32_, lo, s), carry);
                        out_hi = emitSelect(ty_u32_, ge32, constU32(0u), hi_s);
                        out_lo = emitSelect(ty_u32_, ge32, hi_s, lo_s);
                    }
                    ir::ValueRef dst = ins.dst;
                    dst.dwords = 2u;
                    if (dst.type == ir::ValueRef::Kind::sgpr)
                    {
                        emitStore(s_regs_[dst.reg], out_lo);
                        if (dst.reg + 1u < num_sgprs_)
                        {
                            emitStore(s_regs_[dst.reg + 1u], out_hi);
                        }
                        refreshSgprMask(dst.reg + 1u);
                        refreshSgprMask(dst.reg);
                    }
                    else
                    {
                        writeMaskWords(dst, out_lo, out_hi);
                    }
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_,
                                                    emitBinop(spv::OpBitwiseOr, ty_u32_, out_lo, out_hi),
                                                    constU32(0u)));
                    return true;
                }

                case Op::v_mov:
                    if (ins.dst.type == ir::ValueRef::Kind::vgpr)
                    {
                        if (ins.src[0].abs || ins.src[0].neg || ins.omod != 0 || ins.clamp)
                        {
                            writeVgprF32(ins, readSrcF32(ins, 0));
                        }
                        else
                        {
                            writeVgprU32Inst(ins, readSrcU32(ins, 0));
                        }
                    }
                    return true;

                case Op::v_cndmask:
                {
                    // AMD ISA: D = (src2[lane] ? src1 : src0)
                    const uint32_t cond = readMask(ins.src[2]);
                    const uint32_t val = emitSelect(ty_u32_, cond, readSrcU32(ins, 1), readSrcU32(ins, 0));
                    writeVgprU32Inst(ins, val);
                    return true;
                }

                case Op::v_add_f32:
                    writeVgprF32(ins, emitBinop(spv::OpFAdd, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1)));
                    return true;

                case Op::v_sub_f32:
                    writeVgprF32(ins, emitBinop(spv::OpFSub, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1)));
                    return true;

                case Op::v_subrev_f32:
                    writeVgprF32(ins, emitBinop(spv::OpFSub, ty_f32_, readSrcF32(ins, 1), readSrcF32(ins, 0)));
                    return true;

                case Op::v_mul_f32:
                    writeVgprF32(ins, emitBinop(spv::OpFMul, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1)));
                    return true;

                case Op::v_mul_legacy_f32:
                    writeVgprF32(ins, emitMulLegacyF32(readSrcF32(ins, 0), readSrcF32(ins, 1)));
                    return true;

                case Op::v_fma_f32:
                    writeVgprF32(ins, emitGlsl3(GLSLstd450Fma, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1),
                                                   readSrcF32(ins, 2)));
                    return true;

                case Op::v_mad_f32:
                {
                    const uint32_t prod = emitBinop(spv::OpFMul, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1));
                    writeVgprF32(ins, emitBinop(spv::OpFAdd, ty_f32_, prod, readSrcF32(ins, 2)));
                    return true;
                }

                case Op::v_mad_legacy_f32:
                {
                    const uint32_t prod = emitMulLegacyF32(readSrcF32(ins, 0), readSrcF32(ins, 1));
                    writeVgprF32(ins, emitBinop(spv::OpFAdd, ty_f32_, prod, readSrcF32(ins, 2)));
                    return true;
                }

                case Op::v_fmac_f32:
                {
                    const uint32_t acc = bitcastU32ToF32(emitLoad(ty_u32_, v_regs_[ins.dst.reg]));
                    writeVgprF32(ins, emitGlsl3(GLSLstd450Fma, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1), acc));
                    return true;
                }

                case Op::v_mac_f32:
                {
                    const uint32_t acc = bitcastU32ToF32(emitLoad(ty_u32_, v_regs_[ins.dst.reg]));
                    const uint32_t prod = emitBinop(spv::OpFMul, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1));
                    writeVgprF32(ins, emitBinop(spv::OpFAdd, ty_f32_, prod, acc));
                    return true;
                }

                case Op::v_mac_legacy_f32:
                {
                    const uint32_t acc = bitcastU32ToF32(emitLoad(ty_u32_, v_regs_[ins.dst.reg]));
                    const uint32_t prod = emitMulLegacyF32(readSrcF32(ins, 0), readSrcF32(ins, 1));
                    writeVgprF32(ins, emitBinop(spv::OpFAdd, ty_f32_, prod, acc));
                    return true;
                }

                case Op::v_min_f32:
                    writeVgprF32(ins, emitGlsl2(GLSLstd450FMin, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1)));
                    return true;

                case Op::v_max_f32:
                    writeVgprF32(ins, emitGlsl2(GLSLstd450FMax, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1)));
                    return true;

                case Op::v_min3_f32:
                {
                    const uint32_t m = emitGlsl2(GLSLstd450FMin, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1));
                    writeVgprF32(ins, emitGlsl2(GLSLstd450FMin, ty_f32_, m, readSrcF32(ins, 2)));
                    return true;
                }

                case Op::v_max3_f32:
                {
                    const uint32_t m = emitGlsl2(GLSLstd450FMax, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1));
                    writeVgprF32(ins, emitGlsl2(GLSLstd450FMax, ty_f32_, m, readSrcF32(ins, 2)));
                    return true;
                }

                case Op::v_med3_f32:
                {
                    const uint32_t a = readSrcF32(ins, 0);
                    const uint32_t b = readSrcF32(ins, 1);
                    const uint32_t c = readSrcF32(ins, 2);
                    const uint32_t lo = emitGlsl2(GLSLstd450FMin, ty_f32_, a, b);
                    const uint32_t hi = emitGlsl2(GLSLstd450FMax, ty_f32_, a, b);
                    const uint32_t mid = emitGlsl2(GLSLstd450FMax, ty_f32_, lo, emitGlsl2(GLSLstd450FMin, ty_f32_, hi, c));
                    writeVgprF32(ins, mid);
                    return true;
                }

                case Op::v_trunc_f32:
                    writeVgprF32(ins, emitGlsl1(GLSLstd450Trunc, ty_f32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_ceil_f32:
                    writeVgprF32(ins, emitGlsl1(GLSLstd450Ceil, ty_f32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_floor_f32:
                    writeVgprF32(ins, emitGlsl1(GLSLstd450Floor, ty_f32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_rndne_f32:
                    writeVgprF32(ins, emitGlsl1(GLSLstd450RoundEven, ty_f32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_fract_f32:
                    writeVgprF32(ins, emitGlsl1(GLSLstd450Fract, ty_f32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_sqrt_f32:
                    writeVgprF32(ins, emitGlsl1(GLSLstd450Sqrt, ty_f32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_rcp_f32:
                    writeVgprF32(ins, emitBinop(spv::OpFDiv, ty_f32_, constF32(1.0f), readSrcF32(ins, 0)));
                    return true;
                case Op::v_rsq_f32:
                    writeVgprF32(ins, emitGlsl1(GLSLstd450InverseSqrt, ty_f32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_exp_f32:
                    writeVgprF32(ins, emitGlsl1(GLSLstd450Exp2, ty_f32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_log_f32:
                    writeVgprF32(ins, emitGlsl1(GLSLstd450Log2, ty_f32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_sin_f32:
                case Op::v_cos_f32:
                {
                    const uint32_t fr = emitGlsl1(GLSLstd450Fract, ty_f32_, readSrcF32(ins, 0));
                    const uint32_t rad = emitBinop(spv::OpFMul, ty_f32_, fr, constF32(6.28318530717958647692f));
                    writeVgprF32(ins, emitGlsl1(ins.op == Op::v_sin_f32 ? GLSLstd450Sin : GLSLstd450Cos, ty_f32_, rad));
                    return true;
                }
                case Op::v_ldexp_f32:
                {
                    const uint32_t exp_i32 = emitUnop(spv::OpBitcast, ty_i32_, readSrcU32(ins, 1));
                    writeVgprF32(ins, emitGlsl2(GLSLstd450Ldexp, ty_f32_, readSrcF32(ins, 0), exp_i32));
                    return true;
                }

                case Op::v_cvt_f32_i32:
                    writeVgprF32(ins, emitUnop(spv::OpConvertSToF, ty_f32_, readSrcU32(ins, 0)));
                    return true;
                case Op::v_cvt_f32_u32:
                    writeVgprF32(ins, emitUnop(spv::OpConvertUToF, ty_f32_, readSrcU32(ins, 0)));
                    return true;
                case Op::v_cvt_i32_f32:
                    writeVgprU32Inst(ins, emitUnop(spv::OpConvertFToS, ty_u32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_cvt_u32_f32:
                    writeVgprU32Inst(ins, emitUnop(spv::OpConvertFToU, ty_u32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_cvt_flr_i32_f32:
                    writeVgprU32Inst(ins, emitUnop(spv::OpConvertFToS, ty_u32_,
                                                       emitGlsl1(GLSLstd450Floor, ty_f32_, readSrcF32(ins, 0))));
                    return true;
                case Op::v_cvt_rpi_i32_f32:
                {
                    const uint32_t biased = emitBinop(spv::OpFAdd, ty_f32_, readSrcF32(ins, 0), constF32(0.5f));
                    writeVgprU32Inst(ins, emitUnop(spv::OpConvertFToS, ty_u32_,
                                                       emitGlsl1(GLSLstd450Floor, ty_f32_, biased)));
                    return true;
                }
                case Op::v_cvt_pkrtz_f16_f32:
                {
                    uint32_t a = readSrcF32(ins, 0);
                    uint32_t b = readSrcF32(ins, 1);
                    if (ins.clamp)
                    {
                        a = emitGlsl3(GLSLstd450FClamp, ty_f32_, a, constF32(0.0f), constF32(1.0f));
                        b = emitGlsl3(GLSLstd450FClamp, ty_f32_, b, constF32(0.0f), constF32(1.0f));
                    }
                    writeVgprU32Inst(ins, emitPackHalf2x16(a, b));
                    return true;
                }
                case Op::v_cvt_f16_f32:
                    writeVgprF16(ins, readSrcF32(ins, 0));
                    return true;
                case Op::v_cvt_f32_f16:
                    writeVgprF32(ins, readF16AsF32(ins, 0));
                    return true;
                case Op::v_pack_b32_f16:
                {
                    auto extract_half_bits = [&](uint8_t idx) -> uint32_t {
                        uint32_t raw = 0;
                        if (ins.src[idx].type == ir::ValueRef::Kind::imm_u32 && ins.src[idx].is_inline_flt)
                        {
                            raw = emitPackHalf2x16(constF32(std::bit_cast<float>(ins.src[idx].imm)), constF32(0.0f));
                        }
                        else
                        {
                            raw = readU32(ins.src[idx]);
                            if (((ins.vop3_opsel >> idx) & 1u) != 0u)
                            {
                                raw = emitBinop(spv::OpShiftRightLogical, ty_u32_, raw, constU32(16u));
                            }
                        }
                        uint32_t h = emitBinop(spv::OpBitwiseAnd, ty_u32_, raw, constU32(0xFFFFu));
                        if (ins.src[idx].abs)
                        {
                            h = emitBinop(spv::OpBitwiseAnd, ty_u32_, h, constU32(0x7FFFu));
                        }
                        if (ins.src[idx].neg)
                        {
                            h = emitBinop(spv::OpBitwiseXor, ty_u32_, h, constU32(0x8000u));
                        }
                        return h;
                    };
                    const uint32_t h0 = extract_half_bits(0);
                    const uint32_t h1 = extract_half_bits(1);
                    writeVgprU32(ins.dst.reg, packU16x2(h0, h1));
                    return true;
                }
                case Op::v_cvt_f32_ubyte0:
                case Op::v_cvt_f32_ubyte1:
                case Op::v_cvt_f32_ubyte2:
                case Op::v_cvt_f32_ubyte3:
                {
                    const uint32_t byte_idx = static_cast<uint32_t>(static_cast<uint16_t>(ins.op) -
                                                                    static_cast<uint16_t>(Op::v_cvt_f32_ubyte0));
                    uint32_t u = readSrcU32(ins, 0);
                    if (byte_idx != 0u)
                    {
                        u = emitBinop(spv::OpShiftRightLogical, ty_u32_, u, constU32(byte_idx * 8u));
                    }
                    u = emitBinop(spv::OpBitwiseAnd, ty_u32_, u, constU32(0xFFu));
                    writeVgprF32(ins, emitUnop(spv::OpConvertUToF, ty_f32_, u));
                    return true;
                }
                case Op::v_add_f16:
                    writeVgprF16(ins, emitBinop(spv::OpFAdd, ty_f32_, readF16AsF32(ins, 0), readF16AsF32(ins, 1)));
                    return true;
                case Op::v_sub_f16:
                    writeVgprF16(ins, emitBinop(spv::OpFSub, ty_f32_, readF16AsF32(ins, 0), readF16AsF32(ins, 1)));
                    return true;
                case Op::v_subrev_f16:
                    writeVgprF16(ins, emitBinop(spv::OpFSub, ty_f32_, readF16AsF32(ins, 1), readF16AsF32(ins, 0)));
                    return true;
                case Op::v_mul_f16:
                    writeVgprF16(ins, emitBinop(spv::OpFMul, ty_f32_, readF16AsF32(ins, 0), readF16AsF32(ins, 1)));
                    return true;
                case Op::v_min_f16:
                    writeVgprF16(ins, emitGlsl2(GLSLstd450FMin, ty_f32_, readF16AsF32(ins, 0), readF16AsF32(ins, 1)));
                    return true;
                case Op::v_max_f16:
                    writeVgprF16(ins, emitGlsl2(GLSLstd450FMax, ty_f32_, readF16AsF32(ins, 0), readF16AsF32(ins, 1)));
                    return true;
                // Fused multiply-adds round once, so they run in native f16 (an f32 fma would round twice).
                case Op::v_fma_f16:
                    writeVgprF16Native(ins, emitGlsl3(GLSLstd450Fma, tyF16(), readSrcF16(ins, 0),
                                                          readSrcF16(ins, 1), readSrcF16(ins, 2)));
                    return true;
                case Op::v_fmac_f16:
                {
                    const uint32_t t = tyF16();
                    const uint32_t acc = extract(t, emitUnop(spv::OpBitcast, ty_v2f16_, emitLoad(ty_u32_, v_regs_[ins.dst.reg])), 0u);
                    writeVgprF16Native(ins, emitGlsl3(GLSLstd450Fma, t, readSrcF16(ins, 0), readSrcF16(ins, 1), acc));
                    return true;
                }

                case Op::v_rcp_f16:
                    writeVgprF16Native(ins, emitBinop(spv::OpFDiv, tyF16(), constF16(0x3C00u), readSrcF16(ins, 0)));
                    return true;
                case Op::v_rsq_f16:
                    writeVgprF16Native(ins, emitGlsl1(GLSLstd450InverseSqrt, tyF16(), readSrcF16(ins, 0)));
                    return true;
                case Op::v_sqrt_f16:
                    writeVgprF16Native(ins, emitGlsl1(GLSLstd450Sqrt, tyF16(), readSrcF16(ins, 0)));
                    return true;
                case Op::v_exp_f16:
                    writeVgprF16Native(ins, emitGlsl1(GLSLstd450Exp2, tyF16(), readSrcF16(ins, 0)));
                    return true;
                case Op::v_log_f16:
                    writeVgprF16Native(ins, emitGlsl1(GLSLstd450Log2, tyF16(), readSrcF16(ins, 0)));
                    return true;
                case Op::v_trunc_f16:
                    writeVgprF16Native(ins, emitGlsl1(GLSLstd450Trunc, tyF16(), readSrcF16(ins, 0)));
                    return true;
                case Op::v_floor_f16:
                    writeVgprF16Native(ins, emitGlsl1(GLSLstd450Floor, tyF16(), readSrcF16(ins, 0)));
                    return true;
                case Op::v_ceil_f16:
                    writeVgprF16Native(ins, emitGlsl1(GLSLstd450Ceil, tyF16(), readSrcF16(ins, 0)));
                    return true;
                case Op::v_rndne_f16:
                    writeVgprF16Native(ins, emitGlsl1(GLSLstd450RoundEven, tyF16(), readSrcF16(ins, 0)));
                    return true;
                case Op::v_sin_f16:
                case Op::v_cos_f16:
                {
                    // sin(2*pi*x) has no SPIR-V form that compiles to the raw hardware op, so it is evaluated in f32
                    // like v_sin_f32 and rounded (within 1 ulp of v_sin_f16 / v_cos_f16).
                    const uint32_t x = emitUnop(spv::OpFConvert, ty_f32_, readSrcF16(ins, 0));
                    const uint32_t fr = emitGlsl1(GLSLstd450Fract, ty_f32_, x);
                    const uint32_t rad = emitBinop(spv::OpFMul, ty_f32_, fr, constF32(6.28318530717958647692f));
                    const uint32_t r = emitGlsl1(ins.op == Op::v_sin_f16 ? GLSLstd450Sin : GLSLstd450Cos, ty_f32_, rad);
                    writeVgprF16Native(ins, emitUnop(spv::OpFConvert, ty_f16_, r));
                    return true;
                }
                case Op::v_ldexp_f16:
                {
                    // D.f16 = S0.f16 * 2^S1.i16
                    const uint32_t e = emitUnop(spv::OpBitcast, ty_i32_, readSrcI16(ins, 1, true));
                    writeVgprF16Native(ins, emitGlsl2(GLSLstd450Ldexp, tyF16(), readSrcF16(ins, 0), e));
                    return true;
                }
                case Op::v_min3_f16:
                case Op::v_max3_f16:
                case Op::v_med3_f16:
                {
                    const uint32_t t = tyF16();
                    const uint32_t a = readSrcF16(ins, 0);
                    const uint32_t b = readSrcF16(ins, 1);
                    const uint32_t c = readSrcF16(ins, 2);
                    uint32_t r = 0;
                    if (ins.op == Op::v_min3_f16)
                    {
                        r = emitGlsl2(GLSLstd450FMin, t, emitGlsl2(GLSLstd450FMin, t, a, b), c);
                    }
                    else if (ins.op == Op::v_max3_f16)
                    {
                        r = emitGlsl2(GLSLstd450FMax, t, emitGlsl2(GLSLstd450FMax, t, a, b), c);
                    }
                    else
                    {
                        const uint32_t lo = emitGlsl2(GLSLstd450FMin, t, a, b);
                        const uint32_t hi = emitGlsl2(GLSLstd450FMax, t, a, b);
                        r = emitGlsl2(GLSLstd450FMax, t, lo, emitGlsl2(GLSLstd450FMin, t, hi, c));
                    }
                    writeVgprF16Native(ins, r);
                    return true;
                }

                case Op::v_lshlrev_b16:
                case Op::v_lshrrev_b16:
                case Op::v_ashrrev_i16:
                {
                    // Shift count is S0[3:0]; ashr sign-extends S1 from bit 15.
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcB16(ins, 0), constU32(15u));
                    const uint32_t v = readSrcI16(ins, 1, ins.op == Op::v_ashrrev_i16);
                    const uint32_t r = (ins.op == Op::v_lshlrev_b16)   ? emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, sh)
                                       : (ins.op == Op::v_lshrrev_b16) ? emitBinop(spv::OpShiftRightLogical, ty_u32_, v, sh)
                                                                       : emitBinop(spv::OpShiftRightArithmetic, ty_u32_, v, sh);
                    writeVgprHalf(ins, emitBinop(spv::OpBitwiseAnd, ty_u32_, r, constU32(0xFFFFu)));
                    return true;
                }
                case Op::v_add_nc_u16:
                case Op::v_sub_nc_u16:
                case Op::v_add_nc_i16:
                case Op::v_sub_nc_i16:
                case Op::v_mul_lo_u16:
                case Op::v_mad_u16:
                case Op::v_mad_i16:
                {
                    const bool is_signed = ins.op == Op::v_add_nc_i16 || ins.op == Op::v_sub_nc_i16 || ins.op == Op::v_mad_i16;
                    const uint32_t a = readSrcI16(ins, 0, is_signed);
                    const uint32_t b = readSrcI16(ins, 1, is_signed);
                    uint32_t r = 0;
                    switch (ins.op)
                    {
                    case Op::v_add_nc_u16:
                    case Op::v_add_nc_i16: r = emitBinop(spv::OpIAdd, ty_u32_, a, b); break;
                    case Op::v_sub_nc_u16:
                    case Op::v_sub_nc_i16: r = emitBinop(spv::OpISub, ty_u32_, a, b); break;
                    case Op::v_mul_lo_u16: r = emitBinop(spv::OpIMul, ty_u32_, a, b); break;
                    default:
                        r = emitBinop(spv::OpIAdd, ty_u32_, emitBinop(spv::OpIMul, ty_u32_, a, b),
                                       readSrcI16(ins, 2, is_signed));
                        break;
                    }
                    // The ISA lists saturation for v_mul_lo_u16 too, but the Radeon ignores CLAMP there.
                    if (ins.clamp && ins.op != Op::v_mul_lo_u16)
                    {
                        // Saturate to the 16-bit domain; the 32-bit intermediate cannot overflow for add/sub, and an
                        // unsigned multiply-add is clamped from above only.
                        if (is_signed)
                        {
                            r = emitGlsl2(GLSLstd450SMin, ty_u32_, emitGlsl2(GLSLstd450SMax, ty_u32_, r, constU32(0xFFFF8000u)),
                                           constU32(0x7FFFu));
                        }
                        else if (ins.op == Op::v_sub_nc_u16)
                        {
                            r = emitGlsl2(GLSLstd450SMax, ty_u32_, r, constU32(0u));
                        }
                        else
                        {
                            r = emitGlsl2(GLSLstd450UMin, ty_u32_, r, constU32(0xFFFFu));
                        }
                    }
                    // BitFieldUExtract rather than a 0xFFFF mask: the NVIDIA driver drops that mask after the signed
                    // add/sub saturation, leaving the sign extension in the preserved half.
                    const uint32_t r16 = allocId();
                    pushInst(body_, spv::OpBitFieldUExtract, {ty_u32_, r16, r, constU32(0u), constU32(16u)});
                    writeVgprHalf(ins, r16);
                    return true;
                }
                case Op::v_max_u16:
                case Op::v_max_i16:
                case Op::v_min_u16:
                case Op::v_min_i16:
                case Op::v_min3_i16:
                case Op::v_max3_i16:
                case Op::v_med3_i16:
                case Op::v_min3_u16:
                case Op::v_max3_u16:
                case Op::v_med3_u16:
                {
                    const bool is_signed = ins.op == Op::v_max_i16 || ins.op == Op::v_min_i16 || ins.op == Op::v_min3_i16 ||
                                           ins.op == Op::v_max3_i16 || ins.op == Op::v_med3_i16;
                    const uint32_t gmin = is_signed ? GLSLstd450SMin : GLSLstd450UMin;
                    const uint32_t gmax = is_signed ? GLSLstd450SMax : GLSLstd450UMax;
                    const uint32_t a = readSrcI16(ins, 0, is_signed);
                    const uint32_t b = readSrcI16(ins, 1, is_signed);
                    uint32_t r = 0;
                    switch (ins.op)
                    {
                    case Op::v_max_u16:
                    case Op::v_max_i16: r = emitGlsl2(gmax, ty_u32_, a, b); break;
                    case Op::v_min_u16:
                    case Op::v_min_i16: r = emitGlsl2(gmin, ty_u32_, a, b); break;
                    case Op::v_min3_i16:
                    case Op::v_min3_u16:
                        r = emitGlsl2(gmin, ty_u32_, emitGlsl2(gmin, ty_u32_, a, b), readSrcI16(ins, 2, is_signed));
                        break;
                    case Op::v_max3_i16:
                    case Op::v_max3_u16:
                        r = emitGlsl2(gmax, ty_u32_, emitGlsl2(gmax, ty_u32_, a, b), readSrcI16(ins, 2, is_signed));
                        break;
                    default:
                    {
                        const uint32_t lo = emitGlsl2(gmin, ty_u32_, a, b);
                        const uint32_t hi = emitGlsl2(gmax, ty_u32_, a, b);
                        r = emitGlsl2(gmax, ty_u32_, lo, emitGlsl2(gmin, ty_u32_, hi, readSrcI16(ins, 2, is_signed)));
                        break;
                    }
                    }
                    writeVgprHalf(ins, emitBinop(spv::OpBitwiseAnd, ty_u32_, r, constU32(0xFFFFu)));
                    return true;
                }

                case Op::v_pk_add_f16:
                {
                    const auto [a_lo, a_hi] = readVop3pF16(ins, 0);
                    const auto [b_lo, b_hi] = readVop3pF16(ins, 1);
                    writeVop3pF16(ins, emitBinop(spv::OpFAdd, ty_f32_, a_lo, b_lo),
                                    emitBinop(spv::OpFAdd, ty_f32_, a_hi, b_hi));
                    return true;
                }
                case Op::v_pk_mul_f16:
                {
                    const auto [a_lo, a_hi] = readVop3pF16(ins, 0);
                    const auto [b_lo, b_hi] = readVop3pF16(ins, 1);
                    writeVop3pF16(ins, emitBinop(spv::OpFMul, ty_f32_, a_lo, b_lo),
                                    emitBinop(spv::OpFMul, ty_f32_, a_hi, b_hi));
                    return true;
                }
                case Op::v_pk_fma_f16:
                {
                    const auto [a_lo, a_hi] = readVop3pF16(ins, 0);
                    const auto [b_lo, b_hi] = readVop3pF16(ins, 1);
                    const auto [c_lo, c_hi] = readVop3pF16(ins, 2);
                    writeVop3pF16(ins, emitFmaF16OfF32(a_lo, b_lo, c_lo), emitFmaF16OfF32(a_hi, b_hi, c_hi));
                    return true;
                }
                case Op::v_pk_fmac_f16:
                {
                    const auto [a_lo, a_hi] = readVop3pF16(ins, 0);
                    const auto [b_lo, b_hi] = readVop3pF16(ins, 1);
                    const auto [c_lo, c_hi] = emitUnpackHalf2x16(emitLoad(ty_u32_, v_regs_[ins.dst.reg]));
                    writeVop3pF16(ins, emitFmaF16OfF32(a_lo, b_lo, c_lo), emitFmaF16OfF32(a_hi, b_hi, c_hi));
                    return true;
                }
                case Op::v_pk_min_f16:
                {
                    const auto [a_lo, a_hi] = readVop3pF16(ins, 0);
                    const auto [b_lo, b_hi] = readVop3pF16(ins, 1);
                    writeVop3pF16(ins, emitGlsl2(GLSLstd450FMin, ty_f32_, a_lo, b_lo),
                                    emitGlsl2(GLSLstd450FMin, ty_f32_, a_hi, b_hi));
                    return true;
                }
                case Op::v_pk_max_f16:
                {
                    const auto [a_lo, a_hi] = readVop3pF16(ins, 0);
                    const auto [b_lo, b_hi] = readVop3pF16(ins, 1);
                    writeVop3pF16(ins, emitGlsl2(GLSLstd450FMax, ty_f32_, a_lo, b_lo),
                                    emitGlsl2(GLSLstd450FMax, ty_f32_, a_hi, b_hi));
                    return true;
                }
                case Op::v_pk_add_u16:
                case Op::v_pk_add_i16:
                {
                    const bool is_s = (ins.op == Op::v_pk_add_i16);
                    const auto [a_lo, a_hi] = readVop3pI16(ins, 0, is_s);
                    const auto [b_lo, b_hi] = readVop3pI16(ins, 1, is_s);
                    uint32_t r_lo = emitBinop(spv::OpIAdd, ty_u32_, a_lo, b_lo);
                    uint32_t r_hi = emitBinop(spv::OpIAdd, ty_u32_, a_hi, b_hi);
                    if (ins.clamp)
                    {
                        if (is_s)
                        {
                            r_lo = emitGlsl2(GLSLstd450SMin, ty_u32_,
                                              emitGlsl2(GLSLstd450SMax, ty_u32_, r_lo, constU32(0xFFFF8000u)),
                                              constU32(0x7FFFu));
                            r_hi = emitGlsl2(GLSLstd450SMin, ty_u32_,
                                              emitGlsl2(GLSLstd450SMax, ty_u32_, r_hi, constU32(0xFFFF8000u)),
                                              constU32(0x7FFFu));
                        }
                        else
                        {
                            r_lo = emitGlsl2(GLSLstd450UMin, ty_u32_, r_lo, constU32(0xFFFFu));
                            r_hi = emitGlsl2(GLSLstd450UMin, ty_u32_, r_hi, constU32(0xFFFFu));
                        }
                    }
                    writeVgprU32(ins.dst.reg, packU16x2(r_lo, r_hi));
                    return true;
                }
                case Op::v_pk_sub_u16:
                case Op::v_pk_sub_i16:
                {
                    const bool is_s = (ins.op == Op::v_pk_sub_i16);
                    const auto [a_lo, a_hi] = readVop3pI16(ins, 0, is_s);
                    const auto [b_lo, b_hi] = readVop3pI16(ins, 1, is_s);
                    uint32_t r_lo = emitBinop(spv::OpISub, ty_u32_, a_lo, b_lo);
                    uint32_t r_hi = emitBinop(spv::OpISub, ty_u32_, a_hi, b_hi);
                    if (ins.clamp)
                    {
                        if (is_s)
                        {
                            r_lo = emitGlsl2(GLSLstd450SMin, ty_u32_,
                                              emitGlsl2(GLSLstd450SMax, ty_u32_, r_lo, constU32(0xFFFF8000u)),
                                              constU32(0x7FFFu));
                            r_hi = emitGlsl2(GLSLstd450SMin, ty_u32_,
                                              emitGlsl2(GLSLstd450SMax, ty_u32_, r_hi, constU32(0xFFFF8000u)),
                                              constU32(0x7FFFu));
                        }
                        else
                        {
                            r_lo = emitSelect(ty_u32_, emitBinop(spv::OpULessThan, ty_bool_, a_lo, b_lo), constU32(0u), r_lo);
                            r_hi = emitSelect(ty_u32_, emitBinop(spv::OpULessThan, ty_bool_, a_hi, b_hi), constU32(0u), r_hi);
                        }
                    }
                    writeVgprU32(ins.dst.reg, packU16x2(r_lo, r_hi));
                    return true;
                }
                case Op::v_pk_mul_lo_u16:
                {
                    const auto [a_lo, a_hi] = readVop3pI16(ins, 0, false);
                    const auto [b_lo, b_hi] = readVop3pI16(ins, 1, false);
                    writeVgprU32(ins.dst.reg, packU16x2(emitBinop(spv::OpIMul, ty_u32_, a_lo, b_lo),
                                                           emitBinop(spv::OpIMul, ty_u32_, a_hi, b_hi)));
                    return true;
                }
                case Op::v_pk_mad_i16:
                case Op::v_pk_mad_u16:
                {
                    const bool is_s = (ins.op == Op::v_pk_mad_i16);
                    const auto [a_lo, a_hi] = readVop3pI16(ins, 0, is_s);
                    const auto [b_lo, b_hi] = readVop3pI16(ins, 1, is_s);
                    const auto [c_lo, c_hi] = readVop3pI16(ins, 2, is_s);
                    uint32_t r_lo = emitBinop(spv::OpIAdd, ty_u32_, emitBinop(spv::OpIMul, ty_u32_, a_lo, b_lo), c_lo);
                    uint32_t r_hi = emitBinop(spv::OpIAdd, ty_u32_, emitBinop(spv::OpIMul, ty_u32_, a_hi, b_hi), c_hi);
                    if (ins.clamp)
                    {
                        if (is_s)
                        {
                            r_lo = emitGlsl2(GLSLstd450SMin, ty_u32_,
                                              emitGlsl2(GLSLstd450SMax, ty_u32_, r_lo, constU32(0xFFFF8000u)),
                                              constU32(0x7FFFu));
                            r_hi = emitGlsl2(GLSLstd450SMin, ty_u32_,
                                              emitGlsl2(GLSLstd450SMax, ty_u32_, r_hi, constU32(0xFFFF8000u)),
                                              constU32(0x7FFFu));
                        }
                        else
                        {
                            r_lo = emitGlsl2(GLSLstd450UMin, ty_u32_, r_lo, constU32(0xFFFFu));
                            r_hi = emitGlsl2(GLSLstd450UMin, ty_u32_, r_hi, constU32(0xFFFFu));
                        }
                    }
                    writeVgprU32(ins.dst.reg, packU16x2(r_lo, r_hi));
                    return true;
                }
                case Op::v_dot2_i32_i16:
                case Op::v_dot2_u32_u16:
                case Op::v_dot4_i32_i8:
                case Op::v_dot4_u32_u8:
                case Op::v_dot8_i32_i4:
                case Op::v_dot8_u32_u4:
                case Op::v_dot4c_i32_i8:
                {
                    return emitIntegerDot(ins, error);
                }
                case Op::v_pk_min_u16:
                case Op::v_pk_max_u16:
                case Op::v_pk_min_i16:
                case Op::v_pk_max_i16:
                {
                    const bool is_s = (ins.op == Op::v_pk_min_i16 || ins.op == Op::v_pk_max_i16);
                    uint32_t glsl_op = GLSLstd450UMin;
                    if (ins.op == Op::v_pk_max_u16) glsl_op = GLSLstd450UMax;
                    else if (ins.op == Op::v_pk_min_i16) glsl_op = GLSLstd450SMin;
                    else if (ins.op == Op::v_pk_max_i16) glsl_op = GLSLstd450SMax;
                    const auto [a_lo, a_hi] = readVop3pI16(ins, 0, is_s);
                    const auto [b_lo, b_hi] = readVop3pI16(ins, 1, is_s);
                    writeVgprU32(ins.dst.reg, packU16x2(emitGlsl2(glsl_op, ty_u32_, a_lo, b_lo),
                                                           emitGlsl2(glsl_op, ty_u32_, a_hi, b_hi)));
                    return true;
                }
                case Op::v_pk_lshlrev_b16:
                case Op::v_pk_lshrrev_b16:
                case Op::v_pk_ashrrev_i16:
                {
                    const bool is_ashr = (ins.op == Op::v_pk_ashrrev_i16);
                    const auto [sh_lo_raw, sh_hi_raw] = readVop3pI16(ins, 0, false);
                    const auto [v_lo, v_hi] = readVop3pI16(ins, 1, is_ashr);
                    const uint32_t c15 = constU32(15u);
                    const uint32_t sh_lo = emitBinop(spv::OpBitwiseAnd, ty_u32_, sh_lo_raw, c15);
                    const uint32_t sh_hi = emitBinop(spv::OpBitwiseAnd, ty_u32_, sh_hi_raw, c15);
                    const uint16_t sop = (ins.op == Op::v_pk_lshlrev_b16)
                                             ? spv::OpShiftLeftLogical
                                             : (is_ashr ? spv::OpShiftRightArithmetic : spv::OpShiftRightLogical);
                    writeVgprU32(ins.dst.reg, packU16x2(emitBinop(sop, ty_u32_, v_lo, sh_lo),
                                                           emitBinop(sop, ty_u32_, v_hi, sh_hi)));
                    return true;
                }

                case Op::v_mbcnt_lo_u32_b32:
                {
                    const uint32_t lane = emitWaveLaneId();
                    const uint32_t lane_clamped = emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(31u));
                    const uint32_t lo_lt32 = emitBinop(
                        spv::OpISub, ty_u32_,
                        emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(1u), lane_clamped), constU32(1u));
                    const uint32_t is_lt32 = emitBinop(spv::OpULessThan, ty_bool_, lane, constU32(32u));
                    const uint32_t lo_bits = emitSelect(ty_u32_, is_lt32, lo_lt32, constU32(0xFFFFFFFFu));
                    const uint32_t masked = emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 0), lo_bits);
                    const uint32_t cnt = emitUnop(spv::OpBitCount, ty_u32_, masked);
                    writeVgprU32Inst(ins, emitBinop(spv::OpIAdd, ty_u32_, readSrcU32(ins, 1), cnt));
                    return true;
                }
                case Op::v_mbcnt_hi_u32_b32:
                {
                    const uint32_t lane = emitWaveLaneId();
                    const uint32_t is_ge32 = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, lane, constU32(32u));
                    const uint32_t hi_shift = emitBinop(
                        spv::OpBitwiseAnd, ty_u32_, emitBinop(spv::OpISub, ty_u32_, lane, constU32(32u)),
                        constU32(31u));
                    const uint32_t hi_ge32 = emitBinop(
                        spv::OpISub, ty_u32_,
                        emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(1u), hi_shift), constU32(1u));
                    const uint32_t hi_bits = emitSelect(ty_u32_, is_ge32, hi_ge32, constU32(0u));
                    const uint32_t masked = emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 0), hi_bits);
                    const uint32_t cnt = emitUnop(spv::OpBitCount, ty_u32_, masked);
                    writeVgprU32Inst(ins, emitBinop(spv::OpIAdd, ty_u32_, readSrcU32(ins, 1), cnt));
                    return true;
                }
                case Op::v_readfirstlane_b32:
                {
                    const uint32_t val = readSrcU32(ins, 0);
                    if (plan_.isWaterfallReadfirstlane(ins.source_offset))
                    {
                        // Waterfall head: every lane takes its own value, so the loop body runs exactly once with
                        // the full EXEC mask and the descriptor index becomes a NonUniform per-lane index.
                        writeSgprU32(ins.dst, val);
                        return true;
                    }
                    // All lanes are live invocations (EXEC is emulated), so pick the first EXEC lane explicitly.
                    const uint32_t other = dual_ ? otherBankValue([&] { return readSrcU32(ins, 0); }) : 0u;
                    writeSgprU32(ins.dst, readWaveLane(val, other, emitFirstActiveLane()));
                    return true;
                }

                case Op::v_readlane_b32:
                {
                    const uint32_t mask = opts_.wave32 ? 31u : 63u;
                    const bool const_lane = ins.src_count >= 2u && ins.src[1].type == ir::ValueRef::Kind::imm_u32;
                    if (!dual_ && const_lane && ins.src[0].type == ir::ValueRef::Kind::vgpr)
                    {
                        const uint32_t v = ins.src[0].reg;
                        if (v < pure_spill_vgpr_.size() && pure_spill_vgpr_[v] != 0u)
                        {
                            const uint32_t lane = ins.src[1].imm & mask;
                            const auto it = pure_spill_vars_.find(laneKey(v, lane));
                            const uint32_t val =
                                (it != pure_spill_vars_.end()) ? emitLoad(ty_u32_, it->second) : constU32(0u);
                            writeSgprU32(ins.dst, val);
                            return true;
                        }
                    }
                    uint32_t bcast = 0u;
                    if (!dual_ && !thread_ && !opts_.wave32 && !opts_.features.subgroup64)
                    {
                        // Wave64 shader running on 32-wide subgroups: never pass lane >= 32 to
                        // OpGroupNonUniformBroadcast.
                        if (const_lane)
                        {
                            const uint32_t lane = ins.src[1].imm & 63u;
                            bcast = (lane < 32u) ? emitBroadcast(readU32(ins.src[0]), constU32(lane)) : constU32(0u);
                        }
                        else
                        {
                            const uint32_t lane =
                                emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(63u));
                            const uint32_t in_bounds = emitBinop(spv::OpULessThan, ty_bool_, lane, constU32(32u));
                            const uint32_t safe_lane = emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(31u));
                            const uint32_t raw = emitBroadcast(readU32(ins.src[0]), safe_lane);
                            bcast = emitSelect(ty_u32_, in_bounds, raw, constU32(0u));
                        }
                    }
                    else
                    {
                        const uint32_t lane =
                            const_lane
                                ? constU32(ins.src[1].imm & mask)
                                : emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(mask));
                        const uint32_t other = dual_ ? otherBankValue([&] { return readU32(ins.src[0]); }) : 0u;
                        bcast = readWaveLane(readU32(ins.src[0]), other, lane);
                    }
                    if (!dual_ && const_lane && ins.src[0].type == ir::ValueRef::Kind::vgpr)
                    {
                        const uint32_t lane = ins.src[1].imm & mask;
                        if (const auto it = lane_shadows_.find(laneKey(ins.src[0].reg, lane));
                            it != lane_shadows_.end())
                        {
                            bcast = emitSelect(ty_u32_, emitLoad(ty_bool_, it->second.valid_var),
                                               emitLoad(ty_u32_, it->second.val_var), bcast);
                        }
                    }
                    writeSgprU32(ins.dst, bcast);
                    return true;
                }

                case Op::v_writelane_b32:
                {
                    // Writes exactly one lane regardless of EXEC.
                    if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                    {
                        return true;
                    }
                    const uint32_t v = ins.dst.reg;
                    const uint32_t mask = opts_.wave32 ? 31u : 63u;
                    const uint32_t src_val = readU32(ins.src[0]);
                    const bool const_lane = ins.src_count >= 2u && ins.src[1].type == ir::ValueRef::Kind::imm_u32;
                    if (!dual_ && const_lane && v < pure_spill_vgpr_.size() && pure_spill_vgpr_[v] != 0u)
                    {
                        const uint32_t lane = ins.src[1].imm & mask;
                        if (const auto it = pure_spill_vars_.find(laneKey(v, lane)); it != pure_spill_vars_.end())
                        {
                            emitStore(it->second, src_val);
                        }
                        return true;
                    }
                    const uint32_t sel =
                        const_lane ? constU32(ins.src[1].imm & mask)
                                   : emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(mask));
                    if (!dual_ && v < vgpr_shadows_.size() && !vgpr_shadows_[v].empty())
                    {
                        if (const_lane)
                        {
                            const uint32_t lane = ins.src[1].imm & mask;
                            if (const auto it = lane_shadows_.find(laneKey(v, lane)); it != lane_shadows_.end())
                            {
                                if (ins.src[0].type != ir::ValueRef::Kind::vgpr)
                                {
                                    emitStore(it->second.val_var, src_val);
                                    emitStore(it->second.valid_var, const_true_);
                                }
                                else
                                {
                                    emitStore(it->second.valid_var, const_false_);
                                }
                            }
                        }
                        else
                        {
                            for (const auto& [lane, s] : vgpr_shadows_[v])
                            {
                                const uint32_t keep = emitBinop(
                                    spv::OpLogicalAnd, ty_bool_, emitLoad(ty_bool_, s.valid_var),
                                    emitBinop(spv::OpINotEqual, ty_bool_, sel, constU32(lane)));
                                emitStore(s.valid_var, keep);
                            }
                        }
                    }
                    const uint32_t hit = emitBinop(spv::OpIEqual, ty_bool_, emitWaveLaneId(), sel);
                    const uint32_t old_val = emitLoad(ty_u32_, v_regs_[v]);
                    emitStore(v_regs_[v], emitSelect(ty_u32_, hit, src_val, old_val));
                    return true;
                }

                case Op::v_permlane16_b32:
                case Op::v_permlanex16_b32:
                {
                    if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                    {
                        return true;
                    }
                    const uint32_t lane = emitWaveLaneId();
                    const uint32_t i = emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(15u));
                    const uint32_t sel_lo = readU32(ins.src[1]);
                    const uint32_t sel_hi = readU32(ins.src[2]);
                    const uint32_t use_hi = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, i, constU32(8u));
                    const uint32_t word = emitSelect(ty_u32_, use_hi, sel_hi, sel_lo);
                    const uint32_t nib_sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                                                       emitBinop(spv::OpBitwiseAnd, ty_u32_, i, constU32(7u)),
                                                       constU32(2u));
                    const uint32_t sel = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                                    emitBinop(spv::OpShiftRightLogical, ty_u32_, word, nib_sh),
                                                    constU32(15u));
                    uint32_t row_base = emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(~15u));
                    if (ins.op == Op::v_permlanex16_b32)
                    {
                        row_base = emitBinop(spv::OpBitwiseXor, ty_u32_, row_base, constU32(16u));
                    }
                    const uint32_t src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, row_base, sel);
                    const bool fi = (ins.vop3_opsel & 1u) != 0u;
                    const bool bc = (ins.vop3_opsel & 2u) != 0u;
                    emitLaneFetchWrite(ins.dst.reg, readU32(ins.src[0]), src_lane, const_true_, fi, bc);
                    return true;
                }

                case Op::v_add_u32:
                    if (ins.has_carry_out)
                    {
                        const uint32_t pair = emitBinop(spv::OpIAddCarry, ty_u32_pair_, readSrcU32(ins, 0), readSrcU32(ins, 1));
                        const uint32_t sum = allocId(), carry = allocId();
                        pushInst(body_, spv::OpCompositeExtract, {ty_u32_, sum, pair, 0u});
                        pushInst(body_, spv::OpCompositeExtract, {ty_u32_, carry, pair, 1u});
                        writeVgprU32Inst(ins, sum);
                        const uint32_t cb = emitBinop(spv::OpLogicalAnd, ty_bool_, emitLoad(ty_bool_, exec_var_),
                                                       emitBinop(spv::OpINotEqual, ty_bool_, carry, constU32(0u)));
                        writeMaskDst(ins.sdst, cb);
                    }
                    else
                    {
                        writeVgprU32Inst(ins, emitBinop(spv::OpIAdd, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1)));
                    }
                    return true;

                case Op::v_sub_u32:
                case Op::v_subrev_u32:
                {
                    const uint32_t lhs = readSrcU32(ins, ins.op == Op::v_sub_u32 ? 0u : 1u);
                    const uint32_t rhs = readSrcU32(ins, ins.op == Op::v_sub_u32 ? 1u : 0u);
                    if (ins.has_carry_out)
                    {
                        const uint32_t pair = emitBinop(spv::OpISubBorrow, ty_u32_pair_, lhs, rhs);
                        const uint32_t diff = allocId(), borrow = allocId();
                        pushInst(body_, spv::OpCompositeExtract, {ty_u32_, diff, pair, 0u});
                        pushInst(body_, spv::OpCompositeExtract, {ty_u32_, borrow, pair, 1u});
                        writeVgprU32Inst(ins, diff);
                        const uint32_t bb = emitBinop(spv::OpLogicalAnd, ty_bool_, emitLoad(ty_bool_, exec_var_),
                                                       emitBinop(spv::OpINotEqual, ty_bool_, borrow, constU32(0u)));
                        writeMaskDst(ins.sdst, bb);
                    }
                    else
                    {
                        writeVgprU32Inst(ins, emitBinop(spv::OpISub, ty_u32_, lhs, rhs));
                    }
                    return true;
                }

                case Op::v_add_co_ci_u32:
                {
                    const uint32_t cin = emitSelect(ty_u32_, readMask(ins.src[2]), constU32(1u), constU32(0u));
                    const uint32_t p1 = emitBinop(spv::OpIAddCarry, ty_u32_pair_, readSrcU32(ins, 0), readSrcU32(ins, 1));
                    const uint32_t s1 = allocId(), c1 = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, s1, p1, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, c1, p1, 1u});
                    const uint32_t p2 = emitBinop(spv::OpIAddCarry, ty_u32_pair_, s1, cin);
                    const uint32_t s2 = allocId(), c2 = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, s2, p2, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, c2, p2, 1u});
                    writeVgprU32Inst(ins, s2);
                    const uint32_t cb = emitBinop(
                        spv::OpLogicalAnd, ty_bool_, emitLoad(ty_bool_, exec_var_),
                        emitBinop(spv::OpINotEqual, ty_bool_, emitBinop(spv::OpBitwiseOr, ty_u32_, c1, c2), constU32(0u)));
                    writeMaskDst(ins.sdst, cb);
                    return true;
                }

                case Op::v_sub_co_ci_u32:
                case Op::v_subrev_co_ci_u32:
                {
                    const uint32_t lhs = readSrcU32(ins, ins.op == Op::v_sub_co_ci_u32 ? 0u : 1u);
                    const uint32_t rhs = readSrcU32(ins, ins.op == Op::v_sub_co_ci_u32 ? 1u : 0u);
                    const uint32_t bin = emitSelect(ty_u32_, readMask(ins.src[2]), constU32(1u), constU32(0u));
                    const uint32_t p1 = emitBinop(spv::OpISubBorrow, ty_u32_pair_, lhs, rhs);
                    const uint32_t d1 = allocId(), b1 = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, d1, p1, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, b1, p1, 1u});
                    const uint32_t p2 = emitBinop(spv::OpISubBorrow, ty_u32_pair_, d1, bin);
                    const uint32_t d2 = allocId(), b2 = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, d2, p2, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, b2, p2, 1u});
                    writeVgprU32Inst(ins, d2);
                    const uint32_t bb = emitBinop(
                        spv::OpLogicalAnd, ty_bool_, emitLoad(ty_bool_, exec_var_),
                        emitBinop(spv::OpINotEqual, ty_bool_, emitBinop(spv::OpBitwiseOr, ty_u32_, b1, b2), constU32(0u)));
                    writeMaskDst(ins.sdst, bb);
                    return true;
                }

                case Op::v_min_i32:
                    writeVgprU32Inst(ins, emitGlsl2(GLSLstd450SMin, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1)));
                    return true;
                case Op::v_max_i32:
                    writeVgprU32Inst(ins, emitGlsl2(GLSLstd450SMax, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1)));
                    return true;
                case Op::v_min_u32:
                    writeVgprU32Inst(ins, emitGlsl2(GLSLstd450UMin, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1)));
                    return true;
                case Op::v_max_u32:
                    writeVgprU32Inst(ins, emitGlsl2(GLSLstd450UMax, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1)));
                    return true;

                case Op::v_min3_i32:
                case Op::v_max3_i32:
                case Op::v_min3_u32:
                case Op::v_max3_u32:
                {
                    uint32_t glsl_op = GLSLstd450SMin;
                    if (ins.op == Op::v_max3_i32) glsl_op = GLSLstd450SMax;
                    else if (ins.op == Op::v_min3_u32) glsl_op = GLSLstd450UMin;
                    else if (ins.op == Op::v_max3_u32) glsl_op = GLSLstd450UMax;
                    const uint32_t m = emitGlsl2(glsl_op, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1));
                    writeVgprU32Inst(ins, emitGlsl2(glsl_op, ty_u32_, m, readSrcU32(ins, 2)));
                    return true;
                }

                case Op::v_med3_i32:
                case Op::v_med3_u32:
                {
                    const uint32_t min_op = (ins.op == Op::v_med3_i32) ? GLSLstd450SMin : GLSLstd450UMin;
                    const uint32_t max_op = (ins.op == Op::v_med3_i32) ? GLSLstd450SMax : GLSLstd450UMax;
                    const uint32_t a = readSrcU32(ins, 0);
                    const uint32_t b = readSrcU32(ins, 1);
                    const uint32_t c = readSrcU32(ins, 2);
                    const uint32_t lo = emitGlsl2(min_op, ty_u32_, a, b);
                    const uint32_t hi = emitGlsl2(max_op, ty_u32_, a, b);
                    writeVgprU32Inst(ins, emitGlsl2(max_op, ty_u32_, lo, emitGlsl2(min_op, ty_u32_, hi, c)));
                    return true;
                }

                case Op::v_lshlrev_b32:
                case Op::v_lshrrev_b32:
                case Op::v_ashrrev_i32:
                {
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 0), constU32(31u));
                    const uint32_t val = readSrcU32(ins, 1);
                    const uint16_t sop = (ins.op == Op::v_lshlrev_b32)
                                             ? spv::OpShiftLeftLogical
                                             : (ins.op == Op::v_lshrrev_b32 ? spv::OpShiftRightLogical
                                                                            : spv::OpShiftRightArithmetic);
                    writeVgprU32Inst(ins, emitBinop(sop, ty_u32_, val, sh));
                    return true;
                }

                case Op::v_and_b32:
                    writeVgprU32Inst(ins, emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1)));
                    return true;
                case Op::v_or_b32:
                    writeVgprU32Inst(ins, emitBinop(spv::OpBitwiseOr, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1)));
                    return true;
                case Op::v_xor_b32:
                    writeVgprU32Inst(ins, emitBinop(spv::OpBitwiseXor, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1)));
                    return true;
                case Op::v_xnor_b32:
                    writeVgprU32Inst(ins,
                                        emitUnop(spv::OpNot, ty_u32_,
                                                  emitBinop(spv::OpBitwiseXor, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1))));
                    return true;
                case Op::v_not_b32:
                    writeVgprU32Inst(ins, emitUnop(spv::OpNot, ty_u32_, readSrcU32(ins, 0)));
                    return true;

                case Op::v_mul_lo_u32:
                    writeVgprU32Inst(ins, emitBinop(spv::OpIMul, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1)));
                    return true;

                case Op::v_mul_hi_u32:
                {
                    const uint32_t pair = emitBinop(spv::OpUMulExtended, ty_u32_pair_, readSrcU32(ins, 0), readSrcU32(ins, 1));
                    const uint32_t hi = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, hi, pair, 1u});
                    writeVgprU32Inst(ins, hi);
                    return true;
                }

                case Op::v_mad_u64_u32:
                case Op::v_mad_i64_i32:
                {
                    // {carry, D} = S0 * S1 + S2 over 64 bits. The signed form's carry is bit 64 of the sign-extended
                    // sum, i.e. sign(product) ^ sign(S2) ^ the unsigned carry (verified on the Radeon).
                    const bool is_signed = ins.op == Op::v_mad_i64_i32;
                    const uint32_t prod = emitBinop(is_signed ? spv::OpSMulExtended : spv::OpUMulExtended, ty_u32_pair_,
                                                     readSrcU32(ins, 0), readSrcU32(ins, 1));
                    const uint32_t p_lo = extract(ty_u32_, prod, 0u);
                    const uint32_t p_hi = extract(ty_u32_, prod, 1u);
                    const auto& c = ins.src[2];
                    const uint32_t c_lo = readU32(c);
                    const uint32_t c_hi = (c.type == ir::ValueRef::Kind::vgpr)
                                              ? emitLoad(ty_u32_, v_regs_[std::min<uint32_t>(c.reg + 1u, num_vgprs_ - 1u)])
                                              : readU32Hi(c);
                    const uint32_t s_lo = emitBinop(spv::OpIAddCarry, ty_u32_pair_, p_lo, c_lo);
                    const uint32_t lo = extract(ty_u32_, s_lo, 0u);
                    const uint32_t s_hi = emitBinop(spv::OpIAddCarry, ty_u32_pair_, p_hi, c_hi);
                    const uint32_t s_hi2 = emitBinop(spv::OpIAddCarry, ty_u32_pair_, extract(ty_u32_, s_hi, 0u),
                                                      extract(ty_u32_, s_lo, 1u));
                    const uint32_t hi = extract(ty_u32_, s_hi2, 0u);
                    uint32_t carry = emitBinop(spv::OpBitwiseOr, ty_u32_, extract(ty_u32_, s_hi, 1u), extract(ty_u32_, s_hi2, 1u));
                    if (is_signed)
                    {
                        const uint32_t signs = emitBinop(spv::OpShiftRightLogical, ty_u32_,
                                                          emitBinop(spv::OpBitwiseXor, ty_u32_, p_hi, c_hi), constU32(31u));
                        carry = emitBinop(spv::OpBitwiseXor, ty_u32_, carry, signs);
                    }
                    if (ins.dst.type == ir::ValueRef::Kind::vgpr)
                    {
                        writeVgprU32(ins.dst.reg, lo);
                        if (ins.dst.reg + 1u < num_vgprs_)
                        {
                            writeVgprU32(static_cast<uint16_t>(ins.dst.reg + 1u), hi);
                        }
                    }
                    writeMaskDst(ins.sdst, emitBinop(spv::OpLogicalAnd, ty_bool_, emitLoad(ty_bool_, exec_var_),
                                                        emitBinop(spv::OpINotEqual, ty_bool_, carry, constU32(0u))));
                    return true;
                }

                case Op::v_mul_hi_i32:
                {
                    const uint32_t pair = emitBinop(spv::OpSMulExtended, ty_u32_pair_, readSrcU32(ins, 0), readSrcU32(ins, 1));
                    const uint32_t hi = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, hi, pair, 1u});
                    writeVgprU32Inst(ins, hi);
                    return true;
                }

                case Op::v_mul_i32_i24:
                case Op::v_mad_i32_i24:
                {
                    const uint32_t c8 = constU32(8u);
                    const uint32_t a = emitBinop(spv::OpShiftRightArithmetic, ty_u32_,
                                                  emitBinop(spv::OpShiftLeftLogical, ty_u32_, readSrcU32(ins, 0), c8), c8);
                    const uint32_t b = emitBinop(spv::OpShiftRightArithmetic, ty_u32_,
                                                  emitBinop(spv::OpShiftLeftLogical, ty_u32_, readSrcU32(ins, 1), c8), c8);
                    uint32_t res = emitBinop(spv::OpIMul, ty_u32_, a, b);
                    if (ins.op == Op::v_mad_i32_i24)
                    {
                        res = emitBinop(spv::OpIAdd, ty_u32_, res, readSrcU32(ins, 2));
                    }
                    writeVgprU32Inst(ins, res);
                    return true;
                }

                case Op::v_mul_u32_u24:
                case Op::v_mad_u32_u24:
                {
                    const uint32_t m24 = constU32(0x00FFFFFFu);
                    const uint32_t a = emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 0), m24);
                    const uint32_t b = emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 1), m24);
                    uint32_t res = emitBinop(spv::OpIMul, ty_u32_, a, b);
                    if (ins.op == Op::v_mad_u32_u24)
                    {
                        res = emitBinop(spv::OpIAdd, ty_u32_, res, readSrcU32(ins, 2));
                    }
                    writeVgprU32Inst(ins, res);
                    return true;
                }

                case Op::v_bfe_u32:
                case Op::v_bfe_i32:
                    writeVgprU32Inst(ins,
                                        emitBfe(readSrcU32(ins, 0), readSrcU32(ins, 1), readSrcU32(ins, 2),
                                                 ins.op == Op::v_bfe_i32));
                    return true;

                case Op::v_cvt_pk_u8_f32:
                {
                    // D = (S2 & ~(0xFF << 8*S1[1:0])) | (u8(S0) << 8*S1[1:0]); u8 rounds to nearest even and
                    // saturates (NaN -> 0).
                    const uint32_t f = readSrcF32(ins, 0); // abs/neg apply to S0 (rdna2_oracle verified)
                    const uint32_t r = emitGlsl3(GLSLstd450FClamp, ty_f32_, emitGlsl1(GLSLstd450RoundEven, ty_f32_, f),
                                                  constF32(0.0f), constF32(255.0f));
                    const uint32_t is_nan = emitUnop(spv::OpIsNan, ty_bool_, f);
                    const uint32_t byte = emitSelect(ty_u32_, is_nan, constU32(0u), emitUnop(spv::OpConvertFToU, ty_u32_, r));
                    const uint32_t shift = emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                                                      emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 1), constU32(3u)),
                                                      constU32(3u));
                    const uint32_t keep = emitUnop(spv::OpNot, ty_u32_,
                                                    emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(0xFFu), shift));
                    writeVgprU32Inst(ins, emitBinop(spv::OpBitwiseOr, ty_u32_,
                                                        emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 2), keep),
                                                        emitBinop(spv::OpShiftLeftLogical, ty_u32_, byte, shift)));
                    return true;
                }

                case Op::v_bfi_b32:
                {
                    const uint32_t m = readSrcU32(ins, 0);
                    const uint32_t a = readSrcU32(ins, 1);
                    const uint32_t b = readSrcU32(ins, 2);
                    const uint32_t res = emitBinop(
                        spv::OpBitwiseOr, ty_u32_, emitBinop(spv::OpBitwiseAnd, ty_u32_, m, a),
                        emitBinop(spv::OpBitwiseAnd, ty_u32_, emitUnop(spv::OpNot, ty_u32_, m), b));
                    writeVgprU32Inst(ins, res);
                    return true;
                }

                case Op::v_bfm_b32:
                {
                    const uint32_t w = emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 0), constU32(31u));
                    const uint32_t o = emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 1), constU32(31u));
                    const uint32_t m = emitBinop(
                        spv::OpISub, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(1u), w), constU32(1u));
                    writeVgprU32Inst(ins, emitBinop(spv::OpShiftLeftLogical, ty_u32_, m, o));
                    return true;
                }

                case Op::v_bfrev_b32:
                    writeVgprU32Inst(ins, emitUnop(spv::OpBitReverse, ty_u32_, readSrcU32(ins, 0)));
                    return true;

                case Op::v_ffbh_u32:
                {
                    const uint32_t x = readSrcU32(ins, 0);
                    const uint32_t msb = emitGlsl1(GLSLstd450FindUMsb, ty_u32_, x);
                    const uint32_t cnt = emitBinop(spv::OpISub, ty_u32_, constU32(31u), msb);
                    const uint32_t is_z = emitBinop(spv::OpIEqual, ty_bool_, x, constU32(0u));
                    writeVgprU32Inst(ins, emitSelect(ty_u32_, is_z, constU32(0xFFFFFFFFu), cnt));
                    return true;
                }

                case Op::v_ffbh_i32:
                {
                    // Leading bits equal to the sign bit, -1 for 0 and -1 (FindSMsb returns -1 for both).
                    const uint32_t msb = emitGlsl1(GLSLstd450FindSMsb, ty_u32_, readSrcU32(ins, 0));
                    const uint32_t none = emitBinop(spv::OpIEqual, ty_bool_, msb, constU32(0xFFFFFFFFu));
                    writeVgprU32Inst(ins, emitSelect(ty_u32_, none, constU32(0xFFFFFFFFu),
                                                         emitBinop(spv::OpISub, ty_u32_, constU32(31u), msb)));
                    return true;
                }

                case Op::v_movrels_b32:
                case Op::v_movreld_b32:
                case Op::v_movrelsd_b32:
                {
                    // VGPR operands are register numbers offset by M0. An out-of-range source reads v0 and an
                    // out-of-range destination is not written (ISA 6.2.6); the range is the register file the
                    // program addresses.
                    if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                    {
                        return true;
                    }
                    const uint32_t m0 = emitLoad(ty_u32_, m0_var_);
                    uint32_t val = 0;
                    if (ins.op == Op::v_movreld_b32)
                    {
                        val = readSrcU32(ins, 0);
                    }
                    else
                    {
                        if (ins.src[0].type != ir::ValueRef::Kind::vgpr)
                        {
                            return failMsg(error, "v_movrels with a non-VGPR source");
                        }
                        const uint32_t idx = emitBinop(spv::OpIAdd, ty_u32_, constU32(ins.src[0].reg), m0);
                        val = emitLoad(ty_u32_, v_regs_[0]);
                        for (uint32_t r = ins.src[0].reg; r < num_vgprs_; ++r)
                        {
                            val = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, idx, constU32(r)),
                                              emitLoad(ty_u32_, v_regs_[r]), val);
                        }
                    }
                    if (ins.op == Op::v_movrels_b32)
                    {
                        writeVgprU32(ins.dst.reg, val);
                        return true;
                    }
                    const uint32_t didx = emitBinop(spv::OpIAdd, ty_u32_, constU32(ins.dst.reg), m0);
                    const uint32_t merge_lbl = allocId();
                    std::vector<uint32_t> ops{didx, merge_lbl};
                    std::vector<uint32_t> labels;
                    for (uint32_t r = ins.dst.reg; r < num_vgprs_; ++r)
                    {
                        labels.push_back(allocId());
                        ops.push_back(r);
                        ops.push_back(labels.back());
                    }
                    pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                    body_.push_back((static_cast<uint32_t>(1u + ops.size()) << 16) | spv::OpSwitch);
                    body_.insert(body_.end(), ops.begin(), ops.end());
                    for (uint32_t r = ins.dst.reg, k = 0; r < num_vgprs_; ++r, ++k)
                    {
                        pushInst(body_, spv::OpLabel, {labels[k]});
                        writeVgprU32(static_cast<uint16_t>(r), val);
                        pushInst(body_, spv::OpBranch, {merge_lbl});
                    }
                    pushInst(body_, spv::OpLabel, {merge_lbl});
                    return true;
                }

                case Op::v_swap_b32:
                {
                    if (ins.dst.type != ir::ValueRef::Kind::vgpr || ins.src[0].type != ir::ValueRef::Kind::vgpr)
                    {
                        return failMsg(error, "v_swap_b32 needs VGPR operands");
                    }
                    const uint32_t d = emitLoad(ty_u32_, v_regs_[ins.dst.reg]);
                    const uint32_t s = emitLoad(ty_u32_, v_regs_[ins.src[0].reg]);
                    writeVgprU32(ins.dst.reg, s);
                    writeVgprU32(ins.src[0].reg, d);
                    return true;
                }

                case Op::v_ffbl_b32:
                    writeVgprU32Inst(ins, emitGlsl1(GLSLstd450FindILsb, ty_u32_, readSrcU32(ins, 0)));
                    return true;

                case Op::v_bcnt_u32_b32:
                    writeVgprU32Inst(ins,
                                        emitBinop(spv::OpIAdd, ty_u32_,
                                                   emitUnop(spv::OpBitCount, ty_u32_, readSrcU32(ins, 0)),
                                                   readSrcU32(ins, 1)));
                    return true;

                case Op::v_alignbit_b32:
                case Op::v_alignbyte_b32:
                {
                    const uint32_t hi = readU32(ins.src[0]);
                    const uint32_t lo = readU32(ins.src[1]);
                    uint32_t sh = readU32(ins.src[2]);
                    if (ins.op == Op::v_alignbyte_b32)
                    {
                        sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                                        emitBinop(spv::OpBitwiseAnd, ty_u32_, sh, constU32(3u)), constU32(3u));
                    }
                    else
                    {
                        sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, sh, constU32(31u));
                    }
                    const uint32_t is_z = emitBinop(spv::OpIEqual, ty_bool_, sh, constU32(0u));
                    const uint32_t rsh = emitBinop(spv::OpShiftRightLogical, ty_u32_, lo, sh);
                    const uint32_t lamt = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                                     emitBinop(spv::OpISub, ty_u32_, constU32(32u), sh), constU32(31u));
                    const uint32_t lsh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, hi, lamt);
                    const uint32_t combined = emitBinop(spv::OpBitwiseOr, ty_u32_, rsh, lsh);
                    writeVgprU32(ins.dst.reg, emitSelect(ty_u32_, is_z, lo, combined));
                    return true;
                }

                case Op::v_perm_b32:
                {
                    const uint32_t s0 = readU32(ins.src[0]); // bytes 4..7
                    const uint32_t s1 = readU32(ins.src[1]); // bytes 0..3
                    const uint32_t sel_word = readU32(ins.src[2]);
                    const uint32_t sign0 = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                                      emitBinop(spv::OpShiftRightArithmetic, ty_u32_, s0, constU32(31u)),
                                                      constU32(0xFFu));
                    const uint32_t sign1 = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                                      emitBinop(spv::OpShiftRightArithmetic, ty_u32_, s1, constU32(31u)),
                                                      constU32(0xFFu));
                    uint32_t acc = constU32(0u);
                    for (uint32_t lane = 0; lane < 4u; ++lane)
                    {
                        const uint32_t c = emitBinop(
                            spv::OpBitwiseAnd, ty_u32_,
                            emitBinop(spv::OpShiftRightLogical, ty_u32_, sel_word, constU32(lane * 8u)),
                            constU32(0xFFu));
                        const uint32_t low2 = emitBinop(spv::OpBitwiseAnd, ty_u32_, c, constU32(3u));
                        const uint32_t bshift = emitBinop(spv::OpShiftLeftLogical, ty_u32_, low2, constU32(3u));
                        const uint32_t b_s1 = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                                         emitBinop(spv::OpShiftRightLogical, ty_u32_, s1, bshift),
                                                         constU32(0xFFu));
                        const uint32_t b_s0 = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                                         emitBinop(spv::OpShiftRightLogical, ty_u32_, s0, bshift),
                                                         constU32(0xFFu));
                        uint32_t chosen = constU32(0xFFu);
                        chosen = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, c, constU32(0xCu)), constU32(0u), chosen);
                        chosen = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, c, constU32(0xBu)), sign0, chosen);
                        chosen = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, c, constU32(0xAu)), sign0, chosen);
                        chosen = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, c, constU32(0x9u)), sign0, chosen);
                        chosen = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, c, constU32(0x8u)), sign1, chosen);
                        chosen = emitSelect(ty_u32_, emitBinop(spv::OpULessThan, ty_bool_, c, constU32(8u)), b_s0, chosen);
                        chosen = emitSelect(ty_u32_, emitBinop(spv::OpULessThan, ty_bool_, c, constU32(4u)), b_s1, chosen);
                        const uint32_t placed = emitBinop(spv::OpShiftLeftLogical, ty_u32_, chosen, constU32(lane * 8u));
                        acc = emitBinop(spv::OpBitwiseOr, ty_u32_, acc, placed);
                    }
                    writeVgprU32(ins.dst.reg, acc);
                    return true;
                }

                case Op::v_lshl_add_u32:
                {
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(31u));
                    const uint32_t s = emitBinop(spv::OpShiftLeftLogical, ty_u32_, readU32(ins.src[0]), sh);
                    writeVgprU32(ins.dst.reg, emitBinop(spv::OpIAdd, ty_u32_, s, readU32(ins.src[2])));
                    return true;
                }

                case Op::v_add_lshl_u32:
                {
                    const uint32_t sum = emitBinop(spv::OpIAdd, ty_u32_, readU32(ins.src[0]), readU32(ins.src[1]));
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[2]), constU32(31u));
                    writeVgprU32(ins.dst.reg, emitBinop(spv::OpShiftLeftLogical, ty_u32_, sum, sh));
                    return true;
                }

                case Op::v_lshl_or_b32:
                {
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(31u));
                    const uint32_t s = emitBinop(spv::OpShiftLeftLogical, ty_u32_, readU32(ins.src[0]), sh);
                    writeVgprU32(ins.dst.reg, emitBinop(spv::OpBitwiseOr, ty_u32_, s, readU32(ins.src[2])));
                    return true;
                }

                case Op::v_and_or_b32:
                {
                    const uint32_t a = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[0]), readU32(ins.src[1]));
                    writeVgprU32(ins.dst.reg, emitBinop(spv::OpBitwiseOr, ty_u32_, a, readU32(ins.src[2])));
                    return true;
                }

                case Op::v_or3_b32:
                {
                    const uint32_t a = emitBinop(spv::OpBitwiseOr, ty_u32_, readU32(ins.src[0]), readU32(ins.src[1]));
                    writeVgprU32(ins.dst.reg, emitBinop(spv::OpBitwiseOr, ty_u32_, a, readU32(ins.src[2])));
                    return true;
                }

                case Op::v_add3_u32:
                {
                    const uint32_t a = emitBinop(spv::OpIAdd, ty_u32_, readU32(ins.src[0]), readU32(ins.src[1]));
                    writeVgprU32(ins.dst.reg, emitBinop(spv::OpIAdd, ty_u32_, a, readU32(ins.src[2])));
                    return true;
                }

                case Op::v_xor3_b32:
                {
                    const uint32_t a = emitBinop(spv::OpBitwiseXor, ty_u32_, readU32(ins.src[0]), readU32(ins.src[1]));
                    writeVgprU32(ins.dst.reg, emitBinop(spv::OpBitwiseXor, ty_u32_, a, readU32(ins.src[2])));
                    return true;
                }

                case Op::v_xad_u32:
                {
                    const uint32_t x = emitBinop(spv::OpBitwiseXor, ty_u32_, readU32(ins.src[0]), readU32(ins.src[1]));
                    writeVgprU32(ins.dst.reg, emitBinop(spv::OpIAdd, ty_u32_, x, readU32(ins.src[2])));
                    return true;
                }

                case Op::v_cmp:
                {
                    uint32_t cmp = const_false_;
                    if (ins.ctype == ir::CmpType::f32)
                    {
                        cmp = emitCmpFloat(ins.pred, readSrcF32(ins, 0), readSrcF32(ins, 1));
                    }
                    else if (ins.ctype == ir::CmpType::f16)
                    {
                        cmp = emitCmpFloat(ins.pred, readF16AsF32(ins, 0), readF16AsF32(ins, 1));
                    }
                    else if (ins.ctype == ir::CmpType::f64)
                    {
                        cmp = emitCmpFloat(ins.pred, asF64(readSrcF64(ins, 0)), asF64(readSrcF64(ins, 1)));
                    }
                    else if (ins.ctype == ir::CmpType::i16 || ins.ctype == ir::CmpType::u16)
                    {
                        const bool is_s = (ins.ctype == ir::CmpType::i16);
                        auto read_i16 = [&](uint8_t idx) -> uint32_t {
                            uint32_t u = readSrcU32(ins, idx);
                            if (!ins.has_sdwa && (((ins.vop3_opsel >> idx) & 1u) != 0u))
                            {
                                u = emitBinop(spv::OpShiftRightLogical, ty_u32_, u, constU32(16u));
                            }
                            if (is_s)
                            {
                                const uint32_t c16 = constU32(16u);
                                return emitBinop(spv::OpShiftRightArithmetic, ty_u32_,
                                                  emitBinop(spv::OpShiftLeftLogical, ty_u32_, u, c16), c16);
                            }
                            return emitBinop(spv::OpBitwiseAnd, ty_u32_, u, constU32(0xFFFFu));
                        };
                        cmp = emitCmpInt(ins.pred, is_s, read_i16(0), read_i16(1));
                    }
                    else if (ins.ctype == ir::CmpType::i64 || ins.ctype == ir::CmpType::u64)
                    {
                        const bool is_s = (ins.ctype == ir::CmpType::i64);
                        cmp = emitCmpInt64(ins.pred, is_s, readSrcU64(ins.src[0], is_s), readSrcU64(ins.src[1], is_s));
                    }
                    else
                    {
                        cmp = emitCmpInt(ins.pred, ins.ctype == ir::CmpType::i32,
                                           readSrcU32(ins, 0), readSrcU32(ins, 1));
                    }
                    const uint32_t active = emitLoad(ty_bool_, exec_var_);
                    const uint32_t masked = emitBinop(spv::OpLogicalAnd, ty_bool_, active, cmp);
                    if (ins.updates_exec)
                    {
                        emitStore(exec_var_, masked);
                    }
                    else
                    {
                        writeMaskDst(ins.sdst, masked);
                    }
                    return true;
                }

                case Op::v_cmp_class:
                {
                    // Class bits: 0 sNaN, 1 qNaN, 2 -inf, 3 -normal, 4 -denorm, 5 -0, 6 +0, 7 +denorm, 8 +normal, 9 +inf.
                    uint32_t neg = 0;
                    uint32_t exp_all = 0;
                    uint32_t exp_zero = 0;
                    uint32_t mant_zero = 0;
                    uint32_t quiet = 0;
                    if (ins.ctype == ir::CmpType::f64)
                    {
                        const uint32_t b = readSrcF64(ins, 0);
                        const uint32_t exp = f64Exp(b);
                        neg = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, b, constU64(kF64Sign));
                        exp_all = emitBinop(spv::OpIEqual, ty_bool_, exp, constU32(0x7FFu));
                        exp_zero = emitBinop(spv::OpIEqual, ty_bool_, exp, constU32(0u));
                        mant_zero = u64Eq(u64And(b, 0xFFFFFFFFFFFFFull), 0u);
                        quiet = emitUnop(spv::OpLogicalNot, ty_bool_, u64Eq(u64And(b, kF64Quiet), 0u));
                    }
                    else
                    {
                        const bool f16 = (ins.ctype == ir::CmpType::f16);
                        uint32_t u = readSrcU32(ins, 0);
                        if (f16 && !ins.has_sdwa && (ins.vop3_opsel & 1u) != 0u)
                        {
                            u = emitBinop(spv::OpShiftRightLogical, ty_u32_, u, constU32(16u));
                        }
                        const uint32_t sign_bit = f16 ? 0x8000u : 0x80000000u;
                        if (ins.src[0].abs)
                        {
                            u = emitBinop(spv::OpBitwiseAnd, ty_u32_, u, constU32(~sign_bit));
                        }
                        if (ins.src[0].neg)
                        {
                            u = emitBinop(spv::OpBitwiseXor, ty_u32_, u, constU32(sign_bit));
                        }
                        const uint32_t mant_bits = f16 ? 10u : 23u;
                        const uint32_t exp_max = f16 ? 0x1Fu : 0xFFu;
                        const uint32_t exp = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                                        emitBinop(spv::OpShiftRightLogical, ty_u32_, u, constU32(mant_bits)),
                                                        constU32(exp_max));
                        const uint32_t mant = emitBinop(spv::OpBitwiseAnd, ty_u32_, u, constU32((1u << mant_bits) - 1u));
                        neg = emitBinop(spv::OpINotEqual, ty_bool_, emitBinop(spv::OpBitwiseAnd, ty_u32_, u, constU32(sign_bit)),
                                         constU32(0u));
                        exp_all = emitBinop(spv::OpIEqual, ty_bool_, exp, constU32(exp_max));
                        exp_zero = emitBinop(spv::OpIEqual, ty_bool_, exp, constU32(0u));
                        mant_zero = emitBinop(spv::OpIEqual, ty_bool_, mant, constU32(0u));
                        quiet = emitBinop(spv::OpINotEqual, ty_bool_,
                                           emitBinop(spv::OpBitwiseAnd, ty_u32_, mant, constU32(1u << (mant_bits - 1u))),
                                           constU32(0u));
                    }
                    auto pick = [&](uint32_t neg_idx, uint32_t pos_idx) {
                        return emitSelect(ty_u32_, neg, constU32(neg_idx), constU32(pos_idx));
                    };
                    uint32_t cls = pick(3u, 8u);                                                   // normal
                    cls = emitSelect(ty_u32_, exp_zero, emitSelect(ty_u32_, mant_zero, pick(5u, 6u), pick(4u, 7u)), cls);
                    const uint32_t special = emitSelect(ty_u32_, mant_zero, pick(2u, 9u),
                                                         emitSelect(ty_u32_, quiet, constU32(1u), constU32(0u)));
                    cls = emitSelect(ty_u32_, exp_all, special, cls);
                    const uint32_t mask = readSrcU32(ins, 1);
                    const uint32_t hit = emitBinop(spv::OpINotEqual, ty_bool_,
                                                    emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                                               emitBinop(spv::OpShiftRightLogical, ty_u32_, mask, cls),
                                                               constU32(1u)),
                                                    constU32(0u));
                    const uint32_t masked = emitBinop(spv::OpLogicalAnd, ty_bool_, emitLoad(ty_bool_, exec_var_), hit);
                    if (ins.updates_exec)
                    {
                        emitStore(exec_var_, masked);
                    }
                    else
                    {
                        writeMaskDst(ins.sdst, masked);
                    }
                    return true;
                }

                case Op::v_cubeid_f32:
                case Op::v_cubesc_f32:
                case Op::v_cubetc_f32:
                case Op::v_cubema_f32:
                {
                    const uint32_t x = readSrcF32(ins, 0);
                    const uint32_t y = readSrcF32(ins, 1);
                    const uint32_t z = readSrcF32(ins, 2);
                    const uint32_t ax = emitGlsl1(GLSLstd450FAbs, ty_f32_, x);
                    const uint32_t ay = emitGlsl1(GLSLstd450FAbs, ty_f32_, y);
                    const uint32_t az = emitGlsl1(GLSLstd450FAbs, ty_f32_, z);
                    const uint32_t z_major = emitBinop(spv::OpLogicalAnd, ty_bool_,
                                                        emitBinop(spv::OpFOrdGreaterThanEqual, ty_bool_, az, ax),
                                                        emitBinop(spv::OpFOrdGreaterThanEqual, ty_bool_, az, ay));
                    const uint32_t y_major = emitBinop(spv::OpFOrdGreaterThanEqual, ty_bool_, ay, ax);
                    const uint32_t zero = constF32(0.0f);
                    auto neg = [&](uint32_t v) { return emitUnop(spv::OpFNegate, ty_f32_, v); };
                    auto lt0 = [&](uint32_t v) { return emitBinop(spv::OpFOrdLessThan, ty_bool_, v, zero); };
                    auto pick = [&](uint32_t zv, uint32_t yv, uint32_t xv) {
                        return emitSelect(ty_f32_, z_major, zv, emitSelect(ty_f32_, y_major, yv, xv));
                    };
                    uint32_t r = 0;
                    switch (ins.op)
                    {
                    case Op::v_cubeid_f32:
                        r = pick(emitSelect(ty_f32_, lt0(z), constF32(5.0f), constF32(4.0f)),
                                 emitSelect(ty_f32_, lt0(y), constF32(3.0f), constF32(2.0f)),
                                 emitSelect(ty_f32_, lt0(x), constF32(1.0f), constF32(0.0f)));
                        break;
                    case Op::v_cubesc_f32:
                        r = pick(emitSelect(ty_f32_, lt0(z), neg(x), x), x, emitSelect(ty_f32_, lt0(x), z, neg(z)));
                        break;
                    case Op::v_cubetc_f32:
                        r = pick(neg(y), emitSelect(ty_f32_, lt0(y), neg(z), z), neg(y));
                        break;
                    default:
                    {
                        const uint32_t two = constF32(2.0f);
                        r = pick(emitBinop(spv::OpFMul, ty_f32_, two, z), emitBinop(spv::OpFMul, ty_f32_, two, y),
                                 emitBinop(spv::OpFMul, ty_f32_, two, x));
                        break;
                    }
                    }
                    writeVgprF32(ins, r);
                    return true;
                }

                case Op::v_add_f64:
                case Op::v_mul_f64:
                {
                    const uint32_t a = readSrcF64(ins, 0);
                    const uint32_t b = readSrcF64(ins, 1);
                    const uint32_t r = f64Native2(ins.op == Op::v_add_f64 ? spv::OpFAdd : spv::OpFMul, a, b);
                    writeVgprF64(ins, f64NanFixup(r, {a, b}));
                    return true;
                }

                case Op::v_fma_f64:
                case Op::v_div_fmas_f64:
                {
                    const uint32_t a = readSrcF64(ins, 0);
                    const uint32_t b = readSrcF64(ins, 1);
                    const uint32_t c = readSrcF64(ins, 2);
                    uint32_t r = f64Fma(a, b, c);
                    if (ins.op == Op::v_div_fmas_f64)
                    {
                        // With VCC: 2^128 * fma when src2's exponent is above 1023, else 2^-128 * fma, rounded once. Scaling the
                        // rounded FMA is exact while the result is normal; otherwise the scale moves into src2 and its factor.
                        const uint32_t up = emitBinop(spv::OpUGreaterThan, ty_bool_, f64Exp(c), constU32(1023u));
                        const uint32_t pow = selectU64(up, constU64(0x47F0000000000000ull), constU64(0x37F0000000000000ull));
                        const uint32_t mag = u64And(r, ~kF64Sign);
                        const uint32_t post_ok = emitSelect(
                            ty_bool_, up, emitBinop(spv::OpUGreaterThanEqual, ty_bool_, mag, constU64(0x0010000000000000ull)),
                            emitBinop(spv::OpLogicalAnd, ty_bool_,
                                       emitBinop(spv::OpUGreaterThanEqual, ty_bool_, mag, constU64(0x0810000000000000ull)),
                                       emitBinop(spv::OpULessThan, ty_bool_, mag, constU64(kF64Inf))));
                        const uint32_t scale_a = emitBinop(spv::OpLogicalNotEqual, ty_bool_, up,
                                                            emitBinop(spv::OpUGreaterThanEqual, ty_bool_, f64Exp(a), f64Exp(b)));
                        const uint32_t sa = selectU64(scale_a, f64Native2(spv::OpFMul, a, pow), a);
                        const uint32_t sb = selectU64(scale_a, b, f64Native2(spv::OpFMul, b, pow));
                        uint32_t scaled = f64Fma(sa, sb, f64Native2(spv::OpFMul, c, pow));
                        scaled = selectU64(f64IsZero(scaled), u64And(r, kF64Sign), scaled);
                        scaled = selectU64(post_ok, f64Native2(spv::OpFMul, r, pow), scaled);
                        r = selectU64(readMask(ir::ValueRef::makeVcc()), scaled, r);
                    }
                    writeVgprF64(ins, f64FmaNanFixup(a, b, c, r));
                    return true;
                }

                case Op::v_min_f64:
                case Op::v_max_f64:
                    writeVgprF64(ins, f64MinMax(readSrcF64(ins, 0), readSrcF64(ins, 1), ins.op == Op::v_max_f64));
                    return true;

                case Op::v_ldexp_f64:
                    writeVgprF64(ins, f64Ldexp(readSrcF64(ins, 0), readSrcU32(ins, 1)));
                    return true;

                case Op::v_trunc_f64:
                case Op::v_ceil_f64:
                case Op::v_floor_f64:
                case Op::v_rndne_f64:
                {
                    const uint32_t x = readSrcF64(ins, 0);
                    const uint32_t glsl_op = ins.op == Op::v_trunc_f64   ? GLSLstd450Trunc
                                             : ins.op == Op::v_ceil_f64  ? GLSLstd450Ceil
                                             : ins.op == Op::v_floor_f64 ? GLSLstd450Floor
                                                                         : GLSLstd450RoundEven;
                    writeVgprF64(ins, selectU64(f64IsNan(x), f64Quiet(x), f64Glsl1(glsl_op, x)));
                    return true;
                }

                case Op::v_fract_f64:
                {
                    // min(x - floor(x), the largest double below 1); infinities give the default NaN.
                    const uint32_t x = readSrcF64(ins, 0);
                    constexpr uint64_t kBelowOne = 0x3FEFFFFFFFFFFFFFull;
                    uint32_t f = f64Native2(spv::OpFSub, x, f64Glsl1(GLSLstd450Floor, x));
                    f = selectU64(emitBinop(spv::OpUGreaterThan, ty_bool_, f, constU64(kBelowOne)), constU64(kBelowOne), f);
                    f = selectU64(f64IsInf(x), constU64(kF64DefaultNan), f);
                    writeVgprF64(ins, selectU64(f64IsNan(x), f64Quiet(x), f));
                    return true;
                }

                case Op::v_frexp_mant_f64:
                case Op::v_frexp_exp_i32_f64:
                {
                    // Zero (signed), inf and NaN (quieted) are their own significand and have exponent 0.
                    const uint32_t x = readSrcF64(ins, 0);
                    const auto [m, e] = f64Frexp(x);
                    const uint32_t special = emitBinop(spv::OpLogicalOr, ty_bool_, f64IsZero(x),
                                                        emitBinop(spv::OpIEqual, ty_bool_, f64Exp(x), constU32(0x7FFu)));
                    if (ins.op == Op::v_frexp_exp_i32_f64)
                    {
                        writeVgprU32Inst(ins, selectU32(special, constU32(0u), e));
                    }
                    else
                    {
                        writeVgprF64(ins, selectU64(f64IsNan(x), f64Quiet(x), selectU64(special, x, m)));
                    }
                    return true;
                }

                case Op::v_rcp_f64:
                case Op::v_rsq_f64:
                case Op::v_sqrt_f64:
                {
                    // The hardware's approximations (ISA: 2^29 ULP; measured up to about 2^27) are not
                    // reproduced: the result is the driver's double-precision one. RADV gets zeros, infinities and
                    // negatives wrong and flushes denormal quotients, so those are selected here and denormal inputs
                    // and outputs are rescaled by powers of two.
                    const uint32_t x = readSrcF64(ins, 0);
                    const uint32_t one = constU64(kF64One);
                    const uint32_t sign = u64And(x, kF64Sign);
                    const uint32_t neg = emitBinop(spv::OpLogicalAnd, ty_bool_, emitUnop(spv::OpLogicalNot, ty_bool_, f64IsZero(x)),
                                                    emitBinop(spv::OpUGreaterThanEqual, ty_bool_, x, constU64(kF64Sign)));
                    const uint32_t denorm = emitBinop(spv::OpIEqual, ty_bool_, f64Exp(x), constU32(0u));
                    uint32_t r = 0;
                    if (ins.op == Op::v_rcp_f64)
                    {
                        // |x| > 2^1022 has a denormal reciprocal: 1 / (x / 2^64) / 2^64. Denormal x: 1 / (x * 2^64) * 2^64.
                        const uint32_t big = emitBinop(spv::OpUGreaterThan, ty_bool_, u64And(x, ~kF64Sign),
                                                        constU64(0x7FD0000000000000ull));
                        const uint32_t k = selectU64(big, constU64(0x3BF0000000000000ull),
                                                      selectU64(denorm, constU64(0x43F0000000000000ull), one));
                        r = f64Native2(spv::OpFMul, f64Native2(spv::OpFDiv, one, f64Native2(spv::OpFMul, x, k)), k);
                        r = selectU64(f64IsInf(x), sign, r);
                        r = selectU64(f64IsZero(x), u64Or(sign, kF64Inf), r);
                    }
                    else
                    {
                        // Denormal x: sqrt(x * 2^64) / 2^32.
                        const uint32_t xs = selectU64(denorm, f64Native2(spv::OpFMul, x, constU64(0x43F0000000000000ull)), x);
                        r = f64Glsl1(GLSLstd450Sqrt, xs);
                        if (ins.op == Op::v_rsq_f64)
                        {
                            r = f64Native2(spv::OpFDiv, one, r);
                            r = selectU64(denorm, f64Native2(spv::OpFMul, r, constU64(0x41F0000000000000ull)), r);
                            r = selectU64(u64Eq(x, kF64Inf), constU64(0u), r);
                            r = selectU64(f64IsZero(x), u64Or(sign, kF64Inf), r);
                        }
                        else
                        {
                            r = selectU64(denorm, f64Native2(spv::OpFMul, r, constU64(0x3DF0000000000000ull)), r);
                            r = selectU64(emitBinop(spv::OpLogicalOr, ty_bool_, f64IsZero(x), u64Eq(x, kF64Inf)), x, r);
                        }
                        r = selectU64(neg, constU64(kF64DefaultNan), r);
                    }
                    writeVgprF64(ins, selectU64(f64IsNan(x), f64Quiet(x), r));
                    return true;
                }

                case Op::v_cvt_f32_f64:
                {
                    uint32_t u = f64ToF32Bits(readSrcF64(ins, 0));
                    if (ins.clamp)
                    {
                        // Negative values (and -0, as unsigned) and NaN are above +inf's bits.
                        u = selectU32(emitBinop(spv::OpUGreaterThan, ty_bool_, u, constU32(0x7F800000u)), constU32(0u),
                                       emitGlsl2(GLSLstd450UMin, ty_u32_, u, constU32(0x3F800000u)));
                    }
                    writeVgprU32Inst(ins, u);
                    return true;
                }

                case Op::v_cvt_f64_f32:
                {
                    uint32_t u = readSrcU32(ins, 0);
                    if (ins.src[0].abs)
                    {
                        u = emitBinop(spv::OpBitwiseAnd, ty_u32_, u, constU32(0x7FFFFFFFu));
                    }
                    if (ins.src[0].neg)
                    {
                        u = emitBinop(spv::OpBitwiseXor, ty_u32_, u, constU32(0x80000000u));
                    }
                    writeVgprF64(ins, f32ToF64Bits(u));
                    return true;
                }

                case Op::v_cvt_f64_i32:
                case Op::v_cvt_f64_u32:
                    writeVgprF64(ins, f64Bits(emitUnop(ins.op == Op::v_cvt_f64_i32 ? spv::OpConvertSToF : spv::OpConvertUToF,
                                                           f64Type(), readSrcU32(ins, 0))));
                    return true;

                case Op::v_cvt_i32_f64:
                case Op::v_cvt_u32_f64:
                {
                    // Truncating and saturating (infinities too); NaN gives 0. CLAMP has no effect.
                    const bool is_signed = ins.op == Op::v_cvt_i32_f64;
                    const uint32_t x = readSrcF64(ins, 0);
                    const uint32_t lo = constU64(std::bit_cast<uint64_t>(is_signed ? -2147483648.0 : 0.0));
                    const uint32_t hi = constU64(std::bit_cast<uint64_t>(is_signed ? 2147483647.0 : 4294967295.0));
                    const uint32_t xf = asF64(selectU64(f64IsNan(x), constU64(0u), x));
                    const uint32_t cl = emitGlsl2(GLSLstd450FMax, f64Type(), emitGlsl2(GLSLstd450FMin, f64Type(), xf, asF64(hi)),
                                                   asF64(lo));
                    writeVgprU32Inst(ins, emitUnop(is_signed ? spv::OpConvertFToS : spv::OpConvertFToU, ty_u32_, cl));
                    return true;
                }

                case Op::v_div_scale_f64:
                {
                    const auto [d, flag] = f64DivScale(readSrcF64(ins, 0), readSrcF64(ins, 1), readSrcF64(ins, 2));
                    writeVgprF64(ins, d);
                    writeMaskDst(ins.sdst, emitBinop(spv::OpLogicalAnd, ty_bool_, emitLoad(ty_bool_, exec_var_), flag));
                    return true;
                }

                case Op::v_div_fixup_f64:
                    writeVgprF64(ins, f64DivFixup(readSrcF64(ins, 0), readSrcF64(ins, 1), readSrcF64(ins, 2)));
                    return true;

                case Op::v_trig_preop_f64:
                    writeVgprF64(ins, f64TrigPreop(readSrcF64(ins, 0), readSrcU32(ins, 1)));
                    return true;

                case Op::v_lshlrev_b64:
                case Op::v_lshrrev_b64:
                case Op::v_ashrrev_i64:
                {
                    if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                    {
                        return true;
                    }
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[0]), constU32(63u));
                    const auto& v = ins.src[1];
                    const uint32_t lo = readU32(v);
                    const uint32_t hi = (v.type == ir::ValueRef::Kind::vgpr)
                                            ? emitLoad(ty_u32_, v_regs_[std::min<uint32_t>(v.reg + 1u, num_vgprs_ - 1u)])
                                            : readU32Hi(v);
                    const uint32_t ge32 = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, sh, constU32(32u));
                    const uint32_t s = emitBinop(spv::OpBitwiseAnd, ty_u32_, sh, constU32(31u));
                    const uint32_t inv = emitBinop(spv::OpISub, ty_u32_, constU32(32u), s);
                    const uint32_t s_zero = emitBinop(spv::OpIEqual, ty_bool_, s, constU32(0u));
                    uint32_t out_lo = 0;
                    uint32_t out_hi = 0;
                    if (ins.op == Op::v_lshlrev_b64)
                    {
                        const uint32_t carry = emitSelect(ty_u32_, s_zero, constU32(0u),
                                                           emitBinop(spv::OpShiftRightLogical, ty_u32_, lo, inv));
                        const uint32_t lo_s = emitBinop(spv::OpShiftLeftLogical, ty_u32_, lo, s);
                        out_lo = emitSelect(ty_u32_, ge32, constU32(0u), lo_s);
                        out_hi = emitSelect(ty_u32_, ge32, lo_s,
                                             emitBinop(spv::OpBitwiseOr, ty_u32_,
                                                        emitBinop(spv::OpShiftLeftLogical, ty_u32_, hi, s), carry));
                    }
                    else
                    {
                        const bool arith = (ins.op == Op::v_ashrrev_i64);
                        const uint16_t shr = arith ? spv::OpShiftRightArithmetic : spv::OpShiftRightLogical;
                        const uint32_t carry = emitSelect(ty_u32_, s_zero, constU32(0u),
                                                           emitBinop(spv::OpShiftLeftLogical, ty_u32_, hi, inv));
                        const uint32_t hi_s = emitBinop(shr, ty_u32_, hi, s);
                        const uint32_t fill = arith ? emitBinop(spv::OpShiftRightArithmetic, ty_u32_, hi, constU32(31u))
                                                    : constU32(0u);
                        out_hi = emitSelect(ty_u32_, ge32, fill, hi_s);
                        out_lo = emitSelect(ty_u32_, ge32, hi_s,
                                             emitBinop(spv::OpBitwiseOr, ty_u32_,
                                                        emitBinop(spv::OpShiftRightLogical, ty_u32_, lo, s), carry));
                    }
                    writeVgprU32(ins.dst.reg, out_lo);
                    writeVgprU32(static_cast<uint16_t>(std::min<uint32_t>(ins.dst.reg + 1u, num_vgprs_ - 1u)), out_hi);
                    return true;
                }

                case Op::s_getpc_b64:
                {
                    // PC-relative addressing only ever targets constant tables embedded after the program; model
                    // the code as living at address (kCodeAddrHi << 32) | byte_offset.
                    if (ins.dst.type == ir::ValueRef::Kind::sgpr)
                    {
                        emitStore(s_regs_[ins.dst.reg], constU32(static_cast<uint32_t>(ins.simm)));
                        if (ins.dst.reg + 1u < num_sgprs_)
                        {
                            emitStore(s_regs_[ins.dst.reg + 1u], constU32(kCodeAddrHi));
                        }
                    }
                    return true;
                }

                case Op::v_fma_mix_f32:
                case Op::v_fma_mixlo_f16:
                case Op::v_fma_mixhi_f16:
                {
                    // op_sel_hi[i] selects an f16 source (half chosen by op_sel[i]); otherwise src i is f32.
                    std::array<uint32_t, 3> f{};
                    for (uint8_t i = 0; i < 3u; ++i)
                    {
                        const auto& ref = ins.src[i];
                        const bool is_f16 = ((ins.vop3p_opsel_hi >> i) & 1u) != 0u;
                        if (!is_f16)
                        {
                            f[i] = (ref.type == ir::ValueRef::Kind::imm_u32)
                                       ? constF32(std::bit_cast<float>(ref.imm))
                                       : bitcastU32ToF32(readU32(ref));
                        }
                        else if (ref.type == ir::ValueRef::Kind::imm_u32 && ref.is_inline_flt)
                        {
                            f[i] = constF32(std::bit_cast<float>(ref.imm));
                        }
                        else
                        {
                            const auto [lo, hi] = emitUnpackHalf2x16(readU32(ref));
                            f[i] = (((ins.vop3p_opsel >> i) & 1u) != 0u) ? hi : lo;
                        }
                        if (ref.abs)
                        {
                            f[i] = emitGlsl1(GLSLstd450FAbs, ty_f32_, f[i]);
                        }
                        if (ref.neg)
                        {
                            f[i] = emitUnop(spv::OpFNegate, ty_f32_, f[i]);
                        }
                    }
                    uint32_t r = emitGlsl3(GLSLstd450Fma, ty_f32_, f[0], f[1], f[2]);
                    if (ins.clamp)
                    {
                        r = emitGlsl3(GLSLstd450FClamp, ty_f32_, r, constF32(0.0f), constF32(1.0f));
                    }
                    if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                    {
                        return true;
                    }
                    if (ins.op == Op::v_fma_mix_f32)
                    {
                        writeVgprU32(ins.dst.reg, bitcastF32ToU32(r));
                        return true;
                    }
                    const uint32_t packed = emitPackF16Rne(r, constF32(0.0f));
                    const uint32_t old_val = emitLoad(ty_u32_, v_regs_[ins.dst.reg]);
                    const uint32_t merged =
                        (ins.op == Op::v_fma_mixlo_f16)
                            ? emitBinop(spv::OpBitwiseOr, ty_u32_,
                                         emitBinop(spv::OpBitwiseAnd, ty_u32_, old_val, constU32(0xFFFF0000u)), packed)
                            : emitBinop(spv::OpBitwiseOr, ty_u32_,
                                         emitBinop(spv::OpBitwiseAnd, ty_u32_, old_val, constU32(0x0000FFFFu)),
                                         emitBinop(spv::OpShiftLeftLogical, ty_u32_, packed, constU32(16u)));
                    writeVgprU32(ins.dst.reg, merged);
                    return true;
                }

                case Op::global_load:
                case Op::global_store:
                case Op::global_load_sub:
                case Op::global_store_sub:
                case Op::global_atomic:
                    return emitGlobal(ins, error);

                case Op::s_load:
                case Op::s_buffer_load:
                {
                    const auto* info = plan_.findInst(ins.source_offset);
                    if (info != nullptr && info->is_descriptor_fetch)
                    {
                        // Descriptor fetch from root table / heap: elided because Vulkan binds descriptors directly.
                        // For a bindless array, translate the guest descriptor VA into the interned pool slot through
                        // the bound heap's indirection SSBO (0 = permanent null descriptor).
                        if (info->indexed && ins.sdata < num_sgprs_)
                        {
                            const auto* b = plan_.findBinding(info->binding);
                            const bool is_sampler = b != nullptr && b->kind == ResourceKind::sampler;
                            const uint32_t indir_var = bindlessIndirVar(is_sampler);
                            if (b != nullptr && indir_var != 0u && user_data_var_ != 0u)
                            {
                                const uint32_t rel_byte_off =
                                    emitBinop(spv::OpIAdd, ty_u32_, readU32(ins.src[0]), smemByteOffset(ins));
                                const uint32_t ud_ptr = allocId();
                                pushInst(body_, spv::OpAccessChain,
                                         {ty_ptr_pc_u32_, ud_ptr, user_data_var_, constU32(0u),
                                          constU32(static_cast<uint32_t>(b->user_data_dword))});
                                const uint32_t table_va = emitLoad(ty_u32_, ud_ptr);
                                const uint32_t heap_base = addressTableWord(indir_var, constU32(0u));
                                const uint32_t heap_count = addressTableWord(indir_var, constU32(1u));
                                const uint32_t guest_va = emitBinop(spv::OpIAdd, ty_u32_, table_va, rel_byte_off);
                                const uint32_t heap_byte_off = emitBinop(spv::OpISub, ty_u32_, guest_va, heap_base);
                                const uint32_t slot_shift = is_sampler ? bindless_layout::kSamplerSlotShift
                                                                       : bindless_layout::kResourceSlotShift;
                                const uint32_t slot =
                                    emitBinop(spv::OpShiftRightLogical, ty_u32_, heap_byte_off, constU32(slot_shift));
                                const uint32_t has_table =
                                    emitBinop(spv::OpINotEqual, ty_bool_, table_va, constU32(0u));
                                const uint32_t slot_ok = emitBinop(spv::OpULessThan, ty_bool_, slot, heap_count);
                                const uint32_t in_bounds = emitBinop(spv::OpLogicalAnd, ty_bool_, has_table, slot_ok);
                                const uint32_t word_idx = emitSelect(
                                    ty_u32_, in_bounds,
                                    emitBinop(spv::OpIAdd, ty_u32_, slot,
                                              constU32(bindless_layout::kIndirHeaderWords)),
                                    constU32(0u));
                                const uint32_t raw_pool_slot = addressTableWord(indir_var, word_idx);
                                const uint32_t pool_slot = emitSelect(ty_u32_, in_bounds, raw_pool_slot, constU32(0u));
                                emitStore(s_regs_[ins.sdata], pool_slot);
                            }
                            else
                            {
                                emitStore(s_regs_[ins.sdata], constU32(0u));
                            }
                        }
                        else if (info->loads_descriptor_words)
                        {
                            emitSmemGuestLoad(ins, smemByteOffset(ins));
                        }
                        return true;
                    }

                    const bool guest = info != nullptr && info->raw_address;
                    BufRef buf_var{};
                    if (!guest)
                    {
                        buf_var = resolveBuffer(ins, 0u);
                        if (buf_var.var == 0u)
                        {
                            return failUnresolvedBuffer(ins, error);
                        }
                    }
                    const uint32_t byte_addr = smemByteOffset(ins);
                    uint32_t code_merge = 0;
                    if (ins.op == Op::s_load && code_var_ != 0u && ins.sbase + 1u < num_sgprs_)
                    {
                        // Pointer derived from s_getpc_b64: read the constant table embedded in the program.
                        const uint32_t base_hi = emitLoad(ty_u32_, s_regs_[ins.sbase + 1u]);
                        const uint32_t is_code = emitBinop(spv::OpIEqual, ty_bool_, base_hi, constU32(kCodeAddrHi));
                        const uint32_t code_lbl = allocId();
                        const uint32_t data_lbl = allocId();
                        code_merge = allocId();
                        pushInst(body_, spv::OpSelectionMerge, {code_merge, 0u});
                        pushInst(body_, spv::OpBranchConditional, {is_code, code_lbl, data_lbl});
                        pushInst(body_, spv::OpLabel, {code_lbl});
                        const uint32_t code_addr = emitBinop(spv::OpIAdd, ty_u32_, emitLoad(ty_u32_, s_regs_[ins.sbase]), byte_addr);
                        const uint32_t code_idx = emitBinop(spv::OpShiftRightLogical, ty_u32_, code_addr, constU32(2u));
                        for (uint32_t k = 0; k < ins.data_dwords; ++k)
                        {
                            const uint32_t word = emitBinop(spv::OpIAdd, ty_u32_, code_idx, constU32(k));
                            writeSgprU32(ir::ValueRef::makeSgpr(static_cast<uint16_t>(ins.sdata + k), 1u),
                                           loadCodeWord(word));
                        }
                        pushInst(body_, spv::OpBranch, {code_merge});
                        pushInst(body_, spv::OpLabel, {data_lbl});
                    }

                    if (guest)
                    {
                        emitSmemGuestLoad(ins, byte_addr);
                    }
                    else
                    {
                        const uint32_t base_idx = emitBinop(spv::OpShiftRightLogical, ty_u32_, byte_addr, constU32(2u));
                        for (uint32_t k = 0; k < ins.data_dwords; ++k)
                        {
                            const uint32_t idx =
                                (k == 0u) ? base_idx : emitBinop(spv::OpIAdd, ty_u32_, base_idx, constU32(k));
                            const uint32_t ptr = bufPtr(buf_var, idx);
                            const uint32_t val = emitLoad(ty_u32_, ptr);
                            writeSgprU32(ir::ValueRef::makeSgpr(static_cast<uint16_t>(ins.sdata + k), 1u), val);
                        }
                    }
                    if (code_merge != 0u)
                    {
                        pushInst(body_, spv::OpBranch, {code_merge});
                        pushInst(body_, spv::OpLabel, {code_merge});
                    }
                    return true;
                }

                case Op::buffer_load:
                {
                    const auto* info = plan_.findInst(ins.source_offset);
                    if (info != nullptr && info->raw_address)
                    {
                        return emitMubufGuest(ins, ir::AtomicKind::add, false, error);
                    }
                    const uint32_t stride = (info != nullptr) ? info->stride_bytes : 0u;
                    const BufRef buf_var = resolveBuffer(ins, 0u);
                    if (buf_var.var == 0u)
                    {
                        return failUnresolvedBuffer(ins, error);
                    }

                    const uint32_t active = emitLoad(ty_bool_, exec_var_);
                    const uint32_t then_lbl = allocId();
                    const uint32_t merge_lbl = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                    pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

                    pushInst(body_, spv::OpLabel, {then_lbl});
                    const uint32_t base_idx = emitMubufDwordIdx(ins, stride, buf_var);
                    for (uint32_t k = 0; k < ins.data_dwords; ++k)
                    {
                        const uint32_t idx = (k == 0u) ? base_idx : emitBinop(spv::OpIAdd, ty_u32_, base_idx, constU32(k));
                        const uint32_t ptr = bufPtr(buf_var, idx);
                        const uint32_t val = emitLoad(ty_u32_, ptr);
                        emitStore(v_regs_[ins.vdata + k], val);
                    }
                    pushInst(body_, spv::OpBranch, {merge_lbl});

                    pushInst(body_, spv::OpLabel, {merge_lbl});
                    return true;
                }

                case Op::buffer_store:
                {
                    const auto* info = plan_.findInst(ins.source_offset);
                    if (info != nullptr && info->raw_address)
                    {
                        return emitMubufGuest(ins, ir::AtomicKind::add, false, error);
                    }
                    const uint32_t stride = (info != nullptr) ? info->stride_bytes : 0u;
                    const BufRef buf_var = resolveBuffer(ins, 1u);
                    if (buf_var.var == 0u)
                    {
                        return failUnresolvedBuffer(ins, error);
                    }

                    const uint32_t active = emitLoad(ty_bool_, exec_var_);
                    const uint32_t then_lbl = allocId();
                    const uint32_t merge_lbl = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                    pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

                    pushInst(body_, spv::OpLabel, {then_lbl});
                    const uint32_t base_idx = emitMubufDwordIdx(ins, stride, buf_var);
                    for (uint32_t k = 0; k < ins.data_dwords; ++k)
                    {
                        const uint32_t idx = (k == 0u) ? base_idx : emitBinop(spv::OpIAdd, ty_u32_, base_idx, constU32(k));
                        const uint32_t ptr = bufPtr(buf_var, idx);
                        const uint32_t val = emitLoad(ty_u32_, v_regs_[ins.vdata + k]);
                        emitStore(ptr, val);
                    }
                    pushInst(body_, spv::OpBranch, {merge_lbl});

                    pushInst(body_, spv::OpLabel, {merge_lbl});
                    return true;
                }

                case Op::buffer_atomic_add:
                case Op::buffer_atomic_sub:
                case Op::buffer_atomic_and:
                case Op::buffer_atomic_or:
                case Op::buffer_atomic_xor:
                case Op::buffer_atomic_umin:
                case Op::buffer_atomic_umax:
                case Op::buffer_atomic_smin:
                case Op::buffer_atomic_smax:
                case Op::buffer_atomic_swap:
                case Op::buffer_atomic_cmpswap:
                case Op::buffer_atomic_inc:
                case Op::buffer_atomic_dec:
                {
                    const auto* info = plan_.findInst(ins.source_offset);
                    ir::AtomicKind kind = ir::AtomicKind::add;
                    switch (ins.op)
                    {
                    case Op::buffer_atomic_add: kind = ir::AtomicKind::add; break;
                    case Op::buffer_atomic_sub: kind = ir::AtomicKind::sub; break;
                    case Op::buffer_atomic_and: kind = ir::AtomicKind::and_; break;
                    case Op::buffer_atomic_or: kind = ir::AtomicKind::or_; break;
                    case Op::buffer_atomic_xor: kind = ir::AtomicKind::xor_; break;
                    case Op::buffer_atomic_umin: kind = ir::AtomicKind::umin; break;
                    case Op::buffer_atomic_umax: kind = ir::AtomicKind::umax; break;
                    case Op::buffer_atomic_smin: kind = ir::AtomicKind::smin; break;
                    case Op::buffer_atomic_smax: kind = ir::AtomicKind::smax; break;
                    case Op::buffer_atomic_swap: kind = ir::AtomicKind::swap; break;
                    case Op::buffer_atomic_cmpswap: kind = ir::AtomicKind::cmpswap; break;
                    case Op::buffer_atomic_inc: kind = ir::AtomicKind::inc; break;
                    case Op::buffer_atomic_dec: kind = ir::AtomicKind::dec; break;
                    default: break;
                    }
                    if (info != nullptr && info->raw_address)
                    {
                        return emitMubufGuest(ins, kind, true, error);
                    }
                    const uint32_t stride = (info != nullptr) ? info->stride_bytes : 0u;
                    const BufRef buf_var = resolveBuffer(ins, 1u);
                    if (buf_var.var == 0u)
                    {
                        return failUnresolvedBuffer(ins, error);
                    }

                    const uint32_t active = emitLoad(ty_bool_, exec_var_);
                    const uint32_t then_lbl = allocId();
                    const uint32_t merge_lbl = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                    pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

                    pushInst(body_, spv::OpLabel, {then_lbl});
                    const uint32_t idx = emitMubufDwordIdx(ins, stride, buf_var);
                    const uint32_t ptr = bufPtr(buf_var, idx);
                    const uint32_t val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
                    const uint32_t cmp = (kind == ir::AtomicKind::cmpswap)
                                             ? emitLoad(ty_u32_, v_regs_[ins.vdata + 1u])
                                             : 0u;
                    const uint32_t old_val = emitAtomicRmw(kind, ptr, spv::ScopeDevice, val, cmp);
                    if (ins.glc)
                    {
                        emitStore(v_regs_[ins.vdata], old_val);
                    }
                    pushInst(body_, spv::OpBranch, {merge_lbl});

                    pushInst(body_, spv::OpLabel, {merge_lbl});
                    return true;
                }

                case Op::buffer_atomic:
                {
                    // 64-bit, csub and float forms; the 32-bit integer ones above keep their direct lowering.
                    const auto* info = plan_.findInst(ins.source_offset);
                    if (info != nullptr && info->raw_address)
                    {
                        return emitMubufGuest(ins, ir::AtomicKind::add, false, error);
                    }
                    const uint32_t stride = (info != nullptr) ? info->stride_bytes : 0u;
                    MemTarget t{};
                    t.buf = resolveBuffer(ins, 1u);
                    if (t.buf.var == 0u)
                    {
                        return failUnresolvedBuffer(ins, error);
                    }
                    t.binding = (info != nullptr) ? info->binding : 1u;
                    uint32_t merge_lbl = 0;
                    beginExecGuard(merge_lbl);
                    t.byte_addr = emitMubufByteAddr(ins, stride, t.buf);
                    t.dword_idx = emitBinop(spv::OpShiftRightLogical, ty_u32_, t.byte_addr, constU32(2u));
                    const bool wide = ins.mem_bytes == 8u;
                    const auto [val, cmp] = atomicOperands(ins, ins.vdata, wide);
                    const uint32_t old_val = emitTargetAtomic(t, ins.atomic, wide, val, cmp);
                    if (old_val == 0u)
                    {
                        return failMsg(error, "64-bit or float atomic on a bindless buffer array");
                    }
                    if (ins.glc)
                    {
                        writeAtomicResult(ins.vdata, old_val, wide);
                    }
                    endExecGuard(merge_lbl);
                    return true;
                }

                case Op::buffer_load_sub:
                case Op::buffer_store_sub:
                    return emitBufferSub(ins, error);

                case Op::buffer_load_format:
                case Op::buffer_store_format:
                    return emitBufferTyped(ins, error);

                case Op::image_load:
                case Op::image_store:
                case Op::image_load_mip:
                case Op::image_store_mip:
                case Op::image_sample:
                case Op::image_gather4:
                case Op::image_get_lod:
                case Op::image_get_resinfo:
                case Op::image_atomic:
                    return emitImageOp(ins, error);
                case Op::image_bvh_intersect_ray:
                    return emitBvhIntersect(ins, error);

                case Op::ds_swizzle_b32:
                {
                    const uint32_t offset = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
                    const uint32_t lane = emitWaveLaneId();
                    uint32_t src_lane = 0;
                    if (offset >= 0xC000u)
                    {
                        if (error != nullptr)
                        {
                            *error = "Unsupported ds_swizzle_b32 FFT/rotate mode offset " + std::to_string(offset);
                        }
                        return false;
                    }
                    if ((offset & 0x8000u) != 0u)
                    {
                        // Quad permute: offset[2k+1:2k] selects the source for lane k of each quad.
                        const uint32_t sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(lane, 3u), constU32(1u));
                        const uint32_t sel = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, constU32(offset & 0xFFu), sh), 3u);
                        src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(lane, 0xFFFFFFFCu), sel);
                    }
                    else
                    {
                        // Bitmask permute within each group of 32 lanes.
                        const uint32_t and_mask = offset & 0x1Fu;
                        const uint32_t or_mask = (offset >> 5) & 0x1Fu;
                        const uint32_t xor_mask = (offset >> 10) & 0x1Fu;
                        uint32_t j = laneAnd(lane, and_mask);
                        j = emitBinop(spv::OpBitwiseOr, ty_u32_, j, constU32(or_mask));
                        j = emitBinop(spv::OpBitwiseXor, ty_u32_, j, constU32(xor_mask));
                        src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(lane, 0xFFFFFFE0u), j);
                    }
                    // Verified on RDNA2: an inactive source lane reads 0; inactive destination lanes are not written.
                    emitLaneFetchWrite(ins.vdst, emitLoad(ty_u32_, v_regs_[ins.vaddr]), src_lane, const_true_,
                                          false, true);
                    return true;
                }

                case Op::ds_bpermute_b32:
                {
                    const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
                    const uint32_t addr = emitBinop(spv::OpIAdd, ty_u32_, emitLoad(ty_u32_, v_regs_[ins.vaddr]),
                                                     constU32(byte_off));
                    // Verified on RDNA2: in wave64 the LDS crossbar only permutes within each 32-lane half.
                    const uint32_t half_base = laneAnd(emitWaveLaneId(), 32u);
                    const uint32_t src_lane = emitBinop(
                        spv::OpBitwiseOr, ty_u32_, half_base,
                        laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, addr, constU32(2u)), 31u));
                    const uint32_t data = emitLoad(ty_u32_, v_regs_[ins.vdata]);
                    const auto [value, write_en] = emitLaneFetch(data, src_lane, const_true_, false, true);
                    const uint32_t old_val = emitLoad(ty_u32_, v_regs_[ins.vdst]);
                    emitStore(v_regs_[ins.vdst], emitSelect(ty_u32_, write_en, value, old_val));
                    return true;
                }

                case Op::ds_permute_b32:
                {
                    // Forward permute: every active lane pushes its data to dst_lane within its 32-lane half; the
                    // highest-numbered writer wins and lanes nobody writes receive 0.
                    const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
                    const uint32_t addr = emitBinop(spv::OpIAdd, ty_u32_, emitLoad(ty_u32_, v_regs_[ins.vaddr]),
                                                     constU32(byte_off));
                    const uint32_t me = emitWaveLaneId();
                    const uint32_t half_base = laneAnd(me, 32u);
                    const uint32_t my_target = emitBinop(
                        spv::OpBitwiseOr, ty_u32_, half_base,
                        laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, addr, constU32(2u)), 31u));
                    const uint32_t data = emitLoad(ty_u32_, v_regs_[ins.vdata]);
                    const uint32_t ex = emitLoad(ty_bool_, exec_var_);
                    uint32_t result = constU32(0u);
                    for (uint32_t k = 0; k < 32u; ++k)
                    {
                        const uint32_t ck = emitBinop(spv::OpBitwiseOr, ty_u32_, half_base, constU32(k));
                        const uint32_t t = emitShuffle(ty_u32_, my_target, ck);
                        const uint32_t a = emitShuffle(ty_bool_, ex, ck);
                        const uint32_t v = emitShuffle(ty_u32_, data, ck);
                        const uint32_t hit = emitBinop(spv::OpLogicalAnd, ty_bool_, a,
                                                        emitBinop(spv::OpIEqual, ty_bool_, t, me));
                        result = emitSelect(ty_u32_, hit, v, result);
                    }
                    const uint32_t old_val = emitLoad(ty_u32_, v_regs_[ins.vdst]);
                    emitStore(v_regs_[ins.vdst], emitSelect(ty_u32_, ex, result, old_val));
                    return true;
                }

                case Op::ds_atomic:
                case Op::ds_atomic_rtn:
                {
                    const uint32_t active = emitLoad(ty_bool_, exec_var_);
                    const uint32_t then_lbl = allocId();
                    const uint32_t merge_lbl = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                    pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

                    pushInst(body_, spv::OpLabel, {then_lbl});
                    const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
                    const uint32_t idx = emitDsDwordIdx(ins.vaddr, byte_off);
                    const uint32_t ptr = allocId();
                    pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr, lds_var_, idx});
                    const uint32_t val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
                    const uint32_t old_val = emitAtomicRmw(ins.atomic, ptr, spv::ScopeWorkgroup, val, 0u);
                    if (ins.op == Op::ds_atomic_rtn)
                    {
                        emitStore(v_regs_[ins.vdst], old_val);
                    }
                    pushInst(body_, spv::OpBranch, {merge_lbl});
                    pushInst(body_, spv::OpLabel, {merge_lbl});
                    return true;
                }

                case Op::ds_write_b16:
                case Op::ds_write_b8:
                {
                    const uint32_t active = emitLoad(ty_bool_, exec_var_);
                    const uint32_t then_lbl = allocId();
                    const uint32_t merge_lbl = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                    pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

                    pushInst(body_, spv::OpLabel, {then_lbl});
                    const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
                    uint32_t byte_addr = emitLoad(ty_u32_, v_regs_[ins.vaddr]);
                    if (byte_off != 0u)
                    {
                        byte_addr = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, constU32(byte_off));
                    }
                    const uint32_t idx = emitBinop(spv::OpShiftRightLogical, ty_u32_, byte_addr, constU32(2u));
                    const uint32_t ptr = allocId();
                    pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr, lds_var_, idx});
                    uint32_t data = emitLoad(ty_u32_, v_regs_[ins.vdata]);
                    if (ins.mem_d16_hi)
                    {
                        data = emitBinop(spv::OpShiftRightLogical, ty_u32_, data, constU32(16u));
                    }
                    emitSubdwordStore(ptr, spv::ScopeWorkgroup, byte_addr, data, (ins.op == Op::ds_write_b16) ? 2u : 1u);
                    pushInst(body_, spv::OpBranch, {merge_lbl});
                    pushInst(body_, spv::OpLabel, {merge_lbl});
                    return true;
                }

                case Op::ds_read_sub:
                {
                    const uint32_t active = emitLoad(ty_bool_, exec_var_);
                    const uint32_t then_lbl = allocId();
                    const uint32_t merge_lbl = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                    pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

                    pushInst(body_, spv::OpLabel, {then_lbl});
                    const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
                    uint32_t byte_addr = emitLoad(ty_u32_, v_regs_[ins.vaddr]);
                    if (byte_off != 0u)
                    {
                        byte_addr = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, constU32(byte_off));
                    }
                    const uint32_t ptr = allocId();
                    pushInst(body_, spv::OpAccessChain,
                              {ty_ptr_wg_u32_, ptr, lds_var_,
                               emitBinop(spv::OpShiftRightLogical, ty_u32_, byte_addr, constU32(2u))});
                    const uint32_t sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(byte_addr, 3u), constU32(3u));
                    const uint32_t raw = emitBinop(spv::OpShiftRightLogical, ty_u32_, emitLoad(ty_u32_, ptr), sh);
                    const uint32_t value = extendSubdword(raw, ins.mem_bytes, ins.mem_signed);
                    storeDsResult(ins, value);
                    pushInst(body_, spv::OpBranch, {merge_lbl});
                    pushInst(body_, spv::OpLabel, {merge_lbl});
                    return true;
                }

                case Op::ds_write2_b64:
                case Op::ds_write2st64_b64:
                case Op::ds_read2_b64:
                case Op::ds_read2st64_b64:
                {
                    const bool is_read = ins.op == Op::ds_read2_b64 || ins.op == Op::ds_read2st64_b64;
                    const uint32_t active = emitLoad(ty_bool_, exec_var_);
                    const uint32_t then_lbl = allocId();
                    const uint32_t merge_lbl = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                    pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

                    pushInst(body_, spv::OpLabel, {then_lbl});
                    const uint32_t stride = (ins.op == Op::ds_write2st64_b64 || ins.op == Op::ds_read2st64_b64) ? 512u : 8u;
                    const std::array<uint32_t, 2> offs = {static_cast<uint32_t>(ins.ds_offset0) * stride,
                                                          static_cast<uint32_t>(ins.ds_offset1) * stride};
                    for (uint32_t q = 0; q < 2u; ++q)
                    {
                        const uint32_t base_idx = emitDsDwordIdx(ins.vaddr, offs[q]);
                        for (uint32_t k = 0; k < 2u; ++k)
                        {
                            const uint32_t idx = (k == 0u) ? base_idx : emitBinop(spv::OpIAdd, ty_u32_, base_idx, constU32(k));
                            const uint32_t ptr = allocId();
                            pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr, lds_var_, idx});
                            if (is_read)
                            {
                                emitStore(v_regs_[ins.vdst + 2u * q + k], emitLoad(ty_u32_, ptr));
                            }
                            else
                            {
                                emitStore(ptr, emitLoad(ty_u32_, v_regs_[(q == 0u ? ins.vdata : ins.vdata1) + k]));
                            }
                        }
                    }
                    pushInst(body_, spv::OpBranch, {merge_lbl});
                    pushInst(body_, spv::OpLabel, {merge_lbl});
                    return true;
                }

                case Op::ds_cmpst_rtn_b32:
                {
                    // tmp = LDS[A]; LDS[A] = (tmp == DATA) ? DATA2 : tmp; return tmp (operands swapped vs cmpswap).
                    const uint32_t active = emitLoad(ty_bool_, exec_var_);
                    const uint32_t then_lbl = allocId();
                    const uint32_t merge_lbl = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                    pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

                    pushInst(body_, spv::OpLabel, {then_lbl});
                    const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
                    const uint32_t ptr = allocId();
                    pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr, lds_var_, emitDsDwordIdx(ins.vaddr, byte_off)});
                    const uint32_t old_val = allocId();
                    const uint32_t c_sem = constU32(spv::MemorySemanticsMaskNone);
                    pushInst(body_, spv::OpAtomicCompareExchange,
                              {ty_u32_, old_val, ptr, constU32(spv::ScopeWorkgroup), c_sem, c_sem,
                               emitLoad(ty_u32_, v_regs_[ins.vdata1]), emitLoad(ty_u32_, v_regs_[ins.vdata])});
                    emitStore(v_regs_[ins.vdst], old_val);
                    pushInst(body_, spv::OpBranch, {merge_lbl});
                    pushInst(body_, spv::OpLabel, {merge_lbl});
                    return true;
                }

                case Op::ds_write_b32:
                case Op::ds_write_b64:
                case Op::ds_write_b128:
                {
                    const uint32_t active = emitLoad(ty_bool_, exec_var_);
                    const uint32_t then_lbl = allocId();
                    const uint32_t merge_lbl = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                    pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

                    pushInst(body_, spv::OpLabel, {then_lbl});
                    const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
                    const uint32_t base_idx = emitDsDwordIdx(ins.vaddr, byte_off);
                    const uint32_t dw = (ins.op == Op::ds_write_b128) ? 4u : ((ins.op == Op::ds_write_b64) ? 2u : 1u);
                    for (uint32_t k = 0; k < dw; ++k)
                    {
                        const uint32_t idx = (k == 0u) ? base_idx : emitBinop(spv::OpIAdd, ty_u32_, base_idx, constU32(k));
                        const uint32_t ptr = allocId();
                        pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr, lds_var_, idx});
                        const uint32_t val = emitLoad(ty_u32_, v_regs_[ins.vdata + k]);
                        emitStore(ptr, val);
                    }
                    pushInst(body_, spv::OpBranch, {merge_lbl});

                    pushInst(body_, spv::OpLabel, {merge_lbl});
                    return true;
                }

                case Op::ds_read_b32:
                case Op::ds_read_b64:
                case Op::ds_read_b128:
                {
                    const uint32_t active = emitLoad(ty_bool_, exec_var_);
                    const uint32_t then_lbl = allocId();
                    const uint32_t merge_lbl = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                    pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

                    pushInst(body_, spv::OpLabel, {then_lbl});
                    const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
                    const uint32_t base_idx = emitDsDwordIdx(ins.vaddr, byte_off);
                    const uint32_t dw = (ins.op == Op::ds_read_b128) ? 4u : ((ins.op == Op::ds_read_b64) ? 2u : 1u);
                    for (uint32_t k = 0; k < dw; ++k)
                    {
                        const uint32_t idx = (k == 0u) ? base_idx : emitBinop(spv::OpIAdd, ty_u32_, base_idx, constU32(k));
                        const uint32_t ptr = allocId();
                        pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr, lds_var_, idx});
                        const uint32_t val = emitLoad(ty_u32_, ptr);
                        emitStore(v_regs_[ins.vdst + k], val);
                    }
                    pushInst(body_, spv::OpBranch, {merge_lbl});

                    pushInst(body_, spv::OpLabel, {merge_lbl});
                    return true;
                }

                case Op::ds_write2_b32:
                case Op::ds_write2st64_b32:
                {
                    const uint32_t active = emitLoad(ty_bool_, exec_var_);
                    const uint32_t then_lbl = allocId();
                    const uint32_t merge_lbl = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                    pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

                    pushInst(body_, spv::OpLabel, {then_lbl});
                    const uint32_t stride = (ins.op == Op::ds_write2st64_b32) ? 256u : 4u;
                    const uint32_t idx0 = emitDsDwordIdx(ins.vaddr, static_cast<uint32_t>(ins.ds_offset0) * stride);
                    const uint32_t idx1 = emitDsDwordIdx(ins.vaddr, static_cast<uint32_t>(ins.ds_offset1) * stride);
                    const uint32_t ptr0 = allocId();
                    pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr0, lds_var_, idx0});
                    emitStore(ptr0, emitLoad(ty_u32_, v_regs_[ins.vdata]));
                    const uint32_t ptr1 = allocId();
                    pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr1, lds_var_, idx1});
                    emitStore(ptr1, emitLoad(ty_u32_, v_regs_[ins.vdata1]));
                    pushInst(body_, spv::OpBranch, {merge_lbl});

                    pushInst(body_, spv::OpLabel, {merge_lbl});
                    return true;
                }

                case Op::ds_read2_b32:
                case Op::ds_read2st64_b32:
                {
                    const uint32_t active = emitLoad(ty_bool_, exec_var_);
                    const uint32_t then_lbl = allocId();
                    const uint32_t merge_lbl = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                    pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

                    pushInst(body_, spv::OpLabel, {then_lbl});
                    const uint32_t stride = (ins.op == Op::ds_read2st64_b32) ? 256u : 4u;
                    const uint32_t idx0 = emitDsDwordIdx(ins.vaddr, static_cast<uint32_t>(ins.ds_offset0) * stride);
                    const uint32_t idx1 = emitDsDwordIdx(ins.vaddr, static_cast<uint32_t>(ins.ds_offset1) * stride);
                    const uint32_t ptr0 = allocId();
                    pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr0, lds_var_, idx0});
                    const uint32_t val0 = emitLoad(ty_u32_, ptr0);
                    const uint32_t ptr1 = allocId();
                    pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr1, lds_var_, idx1});
                    const uint32_t val1 = emitLoad(ty_u32_, ptr1);
                    emitStore(v_regs_[ins.vdst], val0);
                    emitStore(v_regs_[ins.vdst + 1u], val1);
                    pushInst(body_, spv::OpBranch, {merge_lbl});

                    pushInst(body_, spv::OpLabel, {merge_lbl});
                    return true;
                }

                case Op::ds_add_u32:
                case Op::ds_add_rtn_u32:
                {
                    const uint32_t active = emitLoad(ty_bool_, exec_var_);
                    const uint32_t then_lbl = allocId();
                    const uint32_t merge_lbl = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                    pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

                    pushInst(body_, spv::OpLabel, {then_lbl});
                    const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
                    const uint32_t idx = emitDsDwordIdx(ins.vaddr, byte_off);
                    const uint32_t ptr = allocId();
                    pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr, lds_var_, idx});
                    const uint32_t val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
                    const uint32_t old_val = allocId();
                    pushInst(body_, spv::OpAtomicIAdd,
                              {ty_u32_, old_val, ptr, constU32(spv::ScopeWorkgroup),
                               constU32(spv::MemorySemanticsMaskNone), val});
                    if (ins.op == Op::ds_add_rtn_u32)
                    {
                        emitStore(v_regs_[ins.vdst], old_val);
                    }
                    pushInst(body_, spv::OpBranch, {merge_lbl});

                    pushInst(body_, spv::OpLabel, {merge_lbl});
                    return true;
                }
                }

                if (error != nullptr)
                {
                    *error = "Unhandled IR op in SPIR-V emitter";
                }
                return false;
            }

            uint32_t emitBranchCond(ir::OpKind op)
            {
                switch (op)
                {
                case ir::OpKind::cbranch_scc0:
                    return emitUnop(spv::OpLogicalNot, ty_bool_, emitLoad(ty_bool_, scc_var_));
                case ir::OpKind::cbranch_scc1:
                    return emitLoad(ty_bool_, scc_var_);
                // VCCZ/EXECZ are wave-wide flags, which also keeps every branch wave-uniform so that all lanes
                // stay converged for subgroup operations.
                case ir::OpKind::cbranch_vccz:
                    return emitUnop(spv::OpLogicalNot, ty_bool_, waveAnyMask(true));
                case ir::OpKind::cbranch_vccnz:
                    return waveAnyMask(true);
                case ir::OpKind::cbranch_execz:
                    return emitUnop(spv::OpLogicalNot, ty_bool_, waveAnyMask(false));
                case ir::OpKind::cbranch_execnz:
                    return waveAnyMask(false);
                default:
                    return const_false_;
                }
            }

            bool isGraphics() const noexcept { return opts_.stage != ShaderStage::compute; }
            bool isLegacyEs() const noexcept { return opts_.stage == ShaderStage::vertex && gfx().legacy_es; }
            bool legacyRingStage() const noexcept { return isLegacyEs() || opts_.stage == ShaderStage::geometry; }
            bool hasWorkgroupBuiltins() const noexcept
            {
                return opts_.stage == ShaderStage::compute || opts_.stage == ShaderStage::mesh;
            }
            const GraphicsEmitConfig& gfx() const noexcept { return *opts_.graphics; }

            uint32_t execModel() const noexcept
            {
                switch (opts_.stage)
                {
                case ShaderStage::vertex: return spv::ExecutionModelVertex;
                case ShaderStage::pixel: return spv::ExecutionModelFragment;
                case ShaderStage::mesh: return spv::ExecutionModelMeshEXT;
                case ShaderStage::geometry: return spv::ExecutionModelGeometry;
                case ShaderStage::compute: break;
                }
                return spv::ExecutionModelGLCompute;
            }

            uint32_t gfxNewVar(uint32_t& slot)
            {
                slot = allocId();
                gfx_interface_.push_back(slot);
                return slot;
            }

            static uint32_t popcount8(uint32_t v) noexcept { return static_cast<uint32_t>(std::popcount(v & 0xFFu)); }

            // Allocates the ids of every interface variable so OpEntryPoint can list them; types and OpVariables
            // follow in gfxDeclareInterface once the base types exist.
            void gfxAllocInterface()
            {
                const auto& g = gfx();
                switch (opts_.stage)
                {
                case ShaderStage::vertex:
                    gfxNewVar(gfx_vertex_index_var_);
                    gfxNewVar(gfx_instance_index_var_);
                    if (!g.vertex_id_includes_base)
                    {
                        gfxNewVar(gfx_base_vertex_var_);
                        gfxNewVar(gfx_base_instance_var_);
                    }
                    for (size_t i = 0; i < g.vertex_attributes.size(); ++i)
                    {
                        uint32_t id = 0;
                        gfxNewVar(id);
                        gfx_attr_in_vars_.push_back(id);
                    }
                    if (g.legacy_es)
                    {
                        for (uint32_t k = 0; k < g.esgs_item_dwords / 4u; ++k) gfxNewVar(gfx_esgs_vars_[k]);
                        gfxNewVar(ring_var_);
                    }
                    break;
                case ShaderStage::geometry:
                    gfxNewVar(gfx_prim_id_var_);
                    gfxNewVar(gfx_invocation_id_var_);
                    for (uint32_t k = 0; k < g.esgs_item_dwords / 4u; ++k) gfxNewVar(gfx_esgs_vars_[k]);
                    if (g.gs_position_row != 0xFFFFFFFFu) gfxNewVar(gfx_position_var_);
                    for (size_t i = 0; i < g.gs_outputs.size(); ++i)
                    {
                        uint32_t id = 0;
                        gfxNewVar(id);
                        gfx_gs_out_vars_.push_back(id);
                    }
                    gfxNewVar(ring_var_);
                    gfxNewVar(gs_count_var_);
                    gfxNewVar(gs_cut_var_);
                    break;
                case ShaderStage::pixel:
                    gfxNewVar(gfx_frag_coord_var_);
                    gfxNewVar(gfx_front_facing_var_);
                    gfxNewVar(gfx_helper_var_);
                    gfxNewVar(gfx_sample_mask_in_var_);
                    if (g.uses_sample_id)
                    {
                        gfxNewVar(gfx_sample_id_var_);
                    }
                    if (g.barycentric_fallback)
                    {
                        for (uint32_t bit = 0; bit < 7u; ++bit)
                        {
                            if (bit != 3u && ((g.spi_ps_input_addr >> bit) & 1u) != 0u) gfxNewVar(gfx_bary_vars_[bit]);
                        }
                    }
                    for (uint32_t a = 0; a < GraphicsEmitConfig::kMaxParams; ++a)
                    {
                        if (g.attributes[a].used) gfxNewVar(gfx_ps_attr_vars_[a][0]);
                        if (g.attributes[a].high_used) gfxNewVar(gfx_ps_attr_vars_[a][1]);
                    }
                    for (uint32_t m = 0; m < 8u; ++m)
                    {
                        if (((g.mrts_written >> m) & 1u) != 0u) gfxNewVar(gfx_mrt_vars_[m]);
                    }
                    if ((g.mrtz_components & 1u) != 0u && (g.db_shader_control & 1u) != 0u) gfxNewVar(gfx_frag_depth_var_);
                    if ((g.mrtz_components & 2u) != 0u && (g.db_shader_control & 2u) != 0u) gfxNewVar(gfx_stencil_var_);
                    if ((g.mrtz_components & 4u) != 0u && ((g.db_shader_control >> 8) & 1u) != 0u)
                    {
                        gfxNewVar(gfx_sample_mask_out_var_);
                    }
                    break;
                case ShaderStage::mesh:
                    gfxNewVar(gfx_local_index_var_);
                    gfxNewVar(gfx_prim_indices_var_);
                    gfxNewVar(gfx_cull_prim_var_);
                    break;
                case ShaderStage::compute: break;
                }
                if (!hasWorkgroupBuiltins())
                {
                    gfxNewVar(gfx_subgroup_lane_var_);
                }
                if (opts_.stage == ShaderStage::vertex || opts_.stage == ShaderStage::mesh)
                {
                    if ((g.pos_written & 1u) != 0u) gfxNewVar(gfx_position_var_);
                    gfx_clip_mask_ = g.pa_cl_vs_out_cntl & 0xFFu;
                    gfx_cull_mask_ = (g.pa_cl_vs_out_cntl >> 8) & 0xFFu;
                    if ((g.pos_written & 0xEu) != 0u)
                    {
                        if (gfx_clip_mask_ != 0u) gfxNewVar(gfx_clip_var_);
                        if (gfx_cull_mask_ != 0u) gfxNewVar(gfx_cull_var_);
                    }
                    for (uint32_t p = 0; p < GraphicsEmitConfig::kMaxParams; ++p)
                    {
                        if (((g.params_written >> p) & 1u) == 0u) continue;
                        gfxNewVar(gfx_param_vars_[p][0]);
                        if (g.param_fp16[p] == 2u) gfxNewVar(gfx_param_vars_[p][1]);
                    }
                }
            }

            uint32_t ioScalarType(IoType t) const noexcept
            {
                return (t == IoType::u32) ? ty_u32_ : ((t == IoType::i32) ? ty_i32_ : ty_f32_);
            }

            uint32_t ioVec4Type(IoType t) const noexcept
            {
                return (t == IoType::u32) ? ty_uvec4_ : ((t == IoType::i32) ? ty_ivec4_ : ty_vec4_f32_);
            }

            uint32_t typeArray(uint32_t elem, uint32_t n)
            {
                const uint64_t key = (static_cast<uint64_t>(elem) << 32) | n;
                if (const auto it = gfx_array_types_.find(key); it != gfx_array_types_.end())
                {
                    return it->second;
                }
                const uint32_t id = allocId();
                pushInst(types_consts_, spv::OpTypeArray, {id, elem, constU32(n)});
                gfx_array_types_.emplace(key, id);
                return id;
            }

            void declareVar(uint32_t id, uint32_t storage, uint32_t pointee, std::string_view name)
            {
                pushInst(types_consts_, spv::OpVariable, {typePtr(storage, pointee), id, storage});
                emitName(id, name);
            }

            // Private variable starting as all zero bits.
            void declarePrivateZeroed(uint32_t id, uint32_t pointee, std::string_view name)
            {
                const uint32_t init = allocId();
                pushInst(types_consts_, spv::OpConstantNull, {pointee, init});
                pushInst(types_consts_, spv::OpVariable,
                          {typePtr(spv::StorageClassPrivate, pointee), id, spv::StorageClassPrivate, init});
                emitName(id, name);
            }

            void decorateBuiltin(uint32_t id, uint32_t builtin)
            {
                pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationBuiltIn, builtin});
            }

            void decorateLocation(uint32_t id, uint32_t location)
            {
                pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationLocation, location});
            }

            void gfxDeclareInterface()
            {
                const auto& g = gfx();
                const bool mesh = (opts_.stage == ShaderStage::mesh);
                const uint32_t nv = std::max<uint32_t>(1u, g.mesh_max_vertices);
                const uint32_t np = std::max<uint32_t>(1u, g.mesh_max_primitives);
                // Mesh outputs are arrays indexed by the NGG thread (vertex or primitive slot).
                auto per_vertex = [&](uint32_t t) { return mesh ? typeArray(t, nv) : t; };

                if (gfx_subgroup_lane_var_ != 0u)
                {
                    declareVar(gfx_subgroup_lane_var_, spv::StorageClassInput, ty_u32_, "gl_SubgroupInvocationID");
                    decorateBuiltin(gfx_subgroup_lane_var_, spv::BuiltInSubgroupLocalInvocationId);
                    requireCap(spv::CapabilityGroupNonUniform);
                    if (opts_.stage == ShaderStage::pixel)
                    {
                        pushInst(annotations_, spv::OpDecorate, {gfx_subgroup_lane_var_, spv::DecorationFlat});
                    }
                }
                switch (opts_.stage)
                {
                case ShaderStage::vertex:
                    declareVar(gfx_vertex_index_var_, spv::StorageClassInput, ty_i32_, "gl_VertexIndex");
                    decorateBuiltin(gfx_vertex_index_var_, spv::BuiltInVertexIndex);
                    declareVar(gfx_instance_index_var_, spv::StorageClassInput, ty_i32_, "gl_InstanceIndex");
                    decorateBuiltin(gfx_instance_index_var_, spv::BuiltInInstanceIndex);
                    if (gfx_base_vertex_var_ != 0u)
                    {
                        requireCap(spv::CapabilityDrawParameters);
                        declareVar(gfx_base_vertex_var_, spv::StorageClassInput, ty_i32_, "gl_BaseVertex");
                        decorateBuiltin(gfx_base_vertex_var_, spv::BuiltInBaseVertex);
                        declareVar(gfx_base_instance_var_, spv::StorageClassInput, ty_i32_, "gl_BaseInstance");
                        decorateBuiltin(gfx_base_instance_var_, spv::BuiltInBaseInstance);
                    }
                    for (size_t i = 0; i < g.vertex_attributes.size(); ++i)
                    {
                        const auto& a = g.vertex_attributes[i];
                        declareVar(gfx_attr_in_vars_[i], spv::StorageClassInput, ioVec4Type(a.type),
                                    "in_attr" + std::to_string(a.location));
                        decorateLocation(gfx_attr_in_vars_[i], a.location);
                    }
                    if (g.legacy_es)
                    {
                        for (uint32_t k = 0; k < g.esgs_item_dwords / 4u; ++k)
                        {
                            declareVar(gfx_esgs_vars_[k], spv::StorageClassOutput, ty_uvec4_, "esgs_out" + std::to_string(k));
                            decorateLocation(gfx_esgs_vars_[k], k);
                        }
                        ring_dwords_ = g.esgs_item_dwords;
                        declarePrivateZeroed(ring_var_, typeArray(ty_u32_, ring_dwords_), "esgs_item");
                    }
                    break;
                case ShaderStage::pixel:
                {
                    declareVar(gfx_frag_coord_var_, spv::StorageClassInput, ty_vec4_f32_, "gl_FragCoord");
                    decorateBuiltin(gfx_frag_coord_var_, spv::BuiltInFragCoord);
                    declareVar(gfx_front_facing_var_, spv::StorageClassInput, ty_bool_, "gl_FrontFacing");
                    decorateBuiltin(gfx_front_facing_var_, spv::BuiltInFrontFacing);
                    declareVar(gfx_helper_var_, spv::StorageClassInput, ty_bool_, "gl_HelperInvocation");
                    decorateBuiltin(gfx_helper_var_, spv::BuiltInHelperInvocation);
                    declareVar(gfx_sample_mask_in_var_, spv::StorageClassInput, typeArray(ty_i32_, 1u), "gl_SampleMaskIn");
                    decorateBuiltin(gfx_sample_mask_in_var_, spv::BuiltInSampleMask);
                    pushInst(annotations_, spv::OpDecorate, {gfx_sample_mask_in_var_, spv::DecorationFlat});
                    if (gfx_sample_id_var_ != 0u)
                    {
                        requireCap(spv::CapabilitySampleRateShading);
                        declareVar(gfx_sample_id_var_, spv::StorageClassInput, ty_i32_, "gl_SampleID");
                        decorateBuiltin(gfx_sample_id_var_, spv::BuiltInSampleId);
                        pushInst(annotations_, spv::OpDecorate, {gfx_sample_id_var_, spv::DecorationFlat});
                    }
                    for (uint32_t bit = 0; bit < 7u; ++bit)
                    {
                        const uint32_t id = gfx_bary_vars_[bit];
                        if (id == 0u) continue;
                        requireCap(spv::CapabilityFragmentBarycentricKHR);
                        extensions_.insert("SPV_KHR_fragment_shader_barycentric");
                        declareVar(id, spv::StorageClassInput, ty_vec3_f32_, "gl_BaryCoord" + std::to_string(bit));
                        decorateBuiltin(id, bit < 3u ? spv::BuiltInBaryCoordKHR : spv::BuiltInBaryCoordNoPerspKHR);
                        const uint32_t which = (bit < 3u) ? bit : bit - 4u;
                        if (which == 0u)
                        {
                            requireCap(spv::CapabilitySampleRateShading);
                            pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationSample});
                        }
                        else if (which == 2u)
                        {
                            pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationCentroid});
                        }
                    }
                    for (uint32_t a = 0; a < GraphicsEmitConfig::kMaxParams; ++a)
                    {
                        const auto& use = g.attributes[a];
                        for (uint32_t h = 0; h < 2u; ++h)
                        {
                            const uint32_t id = gfx_ps_attr_vars_[a][h];
                            if (id == 0u) continue;
                            const bool per_vertex_attr = g.barycentric_fallback && use.mode != InterpMode::flat;
                            declareVar(id, spv::StorageClassInput, per_vertex_attr ? typeArray(ty_vec4_f32_, 3u) : ty_vec4_f32_,
                                        "attr" + std::to_string(a) + (h != 0u ? "_hi" : ""));
                            decorateLocation(id, (h != 0u) ? g.attr_high_location[a] : g.attr_location[a]);
                            if (per_vertex_attr)
                            {
                                requireCap(spv::CapabilityFragmentBarycentricKHR);
                                extensions_.insert("SPV_KHR_fragment_shader_barycentric");
                                pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationPerVertexKHR});
                                continue;
                            }
                            if (use.mode == InterpMode::flat)
                            {
                                pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationFlat});
                                continue;
                            }
                            if (use.mode == InterpMode::linear)
                            {
                                pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationNoPerspective});
                            }
                            if (use.location == InterpLocation::centroid)
                            {
                                pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationCentroid});
                            }
                            else if (use.location == InterpLocation::sample)
                            {
                                requireCap(spv::CapabilitySampleRateShading);
                                pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationSample});
                            }
                        }
                    }
                    for (uint32_t m = 0; m < 8u; ++m)
                    {
                        if (gfx_mrt_vars_[m] == 0u) continue;
                        declareVar(gfx_mrt_vars_[m], spv::StorageClassOutput, ioVec4Type(g.rt_types[m]),
                                    "out_mrt" + std::to_string(m));
                        decorateLocation(gfx_mrt_vars_[m], m);
                    }
                    if (gfx_frag_depth_var_ != 0u)
                    {
                        declareVar(gfx_frag_depth_var_, spv::StorageClassOutput, ty_f32_, "gl_FragDepth");
                        decorateBuiltin(gfx_frag_depth_var_, spv::BuiltInFragDepth);
                        pushInst(entry_sec_, spv::OpExecutionMode, {main_fn_, spv::ExecutionModeDepthReplacing});
                    }
                    if (gfx_stencil_var_ != 0u)
                    {
                        requireCap(spv::CapabilityStencilExportEXT);
                        extensions_.insert("SPV_EXT_shader_stencil_export");
                        declareVar(gfx_stencil_var_, spv::StorageClassOutput, ty_i32_, "gl_FragStencilRefARB");
                        decorateBuiltin(gfx_stencil_var_, spv::BuiltInFragStencilRefEXT);
                    }
                    if (gfx_sample_mask_out_var_ != 0u)
                    {
                        declareVar(gfx_sample_mask_out_var_, spv::StorageClassOutput, typeArray(ty_i32_, 1u), "gl_SampleMask");
                        decorateBuiltin(gfx_sample_mask_out_var_, spv::BuiltInSampleMask);
                    }
                    pushInst(entry_sec_, spv::OpExecutionMode, {main_fn_, spv::ExecutionModeOriginUpperLeft});
                    // DEPTH_BEFORE_SHADER is D3D [earlydepthstencil]; it is never combined with a Z export.
                    if (((g.db_shader_control >> 12) & 1u) != 0u && gfx_frag_depth_var_ == 0u)
                    {
                        pushInst(entry_sec_, spv::OpExecutionMode, {main_fn_, spv::ExecutionModeEarlyFragmentTests});
                    }
                    break;
                }
                case ShaderStage::mesh:
                {
                    requireCap(spv::CapabilityMeshShadingEXT);
                    extensions_.insert("SPV_EXT_mesh_shader");
                    pushInst(entry_sec_, spv::OpExecutionMode, {main_fn_, spv::ExecutionModeOutputVertices, nv});
                    pushInst(entry_sec_, spv::OpExecutionMode, {main_fn_, spv::ExecutionModeOutputPrimitivesEXT, np});
                    pushInst(entry_sec_, spv::OpExecutionMode, {main_fn_, spv::ExecutionModeOutputTrianglesEXT});
                    declareVar(gfx_local_index_var_, spv::StorageClassInput, ty_u32_, "gl_LocalInvocationIndex");
                    decorateBuiltin(gfx_local_index_var_, spv::BuiltInLocalInvocationIndex);
                    declareVar(gfx_prim_indices_var_, spv::StorageClassOutput, typeArray(ty_uvec3_, np),
                                "gl_PrimitiveTriangleIndicesEXT");
                    decorateBuiltin(gfx_prim_indices_var_, spv::BuiltInPrimitiveTriangleIndicesEXT);
                    declareVar(gfx_cull_prim_var_, spv::StorageClassOutput, typeArray(ty_bool_, np), "gl_CullPrimitiveEXT");
                    decorateBuiltin(gfx_cull_prim_var_, spv::BuiltInCullPrimitiveEXT);
                    pushInst(annotations_, spv::OpDecorate, {gfx_cull_prim_var_, spv::DecorationPerPrimitiveEXT});
                    break;
                }
                case ShaderStage::geometry:
                {
                    requireCap(spv::CapabilityGeometry);
                    pushInst(entry_sec_, spv::OpExecutionMode, {main_fn_, g.gs_input_mode});
                    pushInst(entry_sec_, spv::OpExecutionMode, {main_fn_, spv::ExecutionModeInvocations, g.gs_instances});
                    pushInst(entry_sec_, spv::OpExecutionMode, {main_fn_, g.gs_output_mode});
                    pushInst(entry_sec_, spv::OpExecutionMode,
                              {main_fn_, spv::ExecutionModeOutputVertices, std::max<uint32_t>(1u, g.gs_max_vertices)});
                    declareVar(gfx_prim_id_var_, spv::StorageClassInput, ty_i32_, "gl_PrimitiveIDIn");
                    decorateBuiltin(gfx_prim_id_var_, spv::BuiltInPrimitiveId);
                    declareVar(gfx_invocation_id_var_, spv::StorageClassInput, ty_i32_, "gl_InvocationID");
                    decorateBuiltin(gfx_invocation_id_var_, spv::BuiltInInvocationId);
                    for (uint32_t k = 0; k < g.esgs_item_dwords / 4u; ++k)
                    {
                        declareVar(gfx_esgs_vars_[k], spv::StorageClassInput, typeArray(ty_uvec4_, g.gs_input_vertices),
                                    "esgs_in" + std::to_string(k));
                        decorateLocation(gfx_esgs_vars_[k], k);
                    }
                    for (size_t i = 0; i < g.gs_outputs.size(); ++i)
                    {
                        declareVar(gfx_gs_out_vars_[i], spv::StorageClassOutput, ty_vec4_f32_,
                                    "param" + std::to_string(g.gs_outputs[i].location));
                        decorateLocation(gfx_gs_out_vars_[i], g.gs_outputs[i].location);
                    }
                    ring_dwords_ = g.gs_max_vertices * g.gsvs_vertex_dwords;
                    declarePrivateZeroed(ring_var_, typeArray(ty_u32_, ring_dwords_), "gsvs_ring");
                    declarePrivateZeroed(gs_count_var_, ty_u32_, "gs_emitted");
                    declarePrivateZeroed(gs_cut_var_, typeArray(ty_u32_, (g.gs_max_vertices + 31u) / 32u), "gs_cut_after");
                    break;
                }
                case ShaderStage::compute: break;
                }

                if (gfx_position_var_ != 0u)
                {
                    declareVar(gfx_position_var_, spv::StorageClassOutput, per_vertex(ty_vec4_f32_), "gl_Position");
                    decorateBuiltin(gfx_position_var_, spv::BuiltInPosition);
                }
                if (gfx_clip_var_ != 0u)
                {
                    requireCap(spv::CapabilityClipDistance);
                    declareVar(gfx_clip_var_, spv::StorageClassOutput,
                                per_vertex(typeArray(ty_f32_, popcount8(gfx_clip_mask_))), "gl_ClipDistance");
                    decorateBuiltin(gfx_clip_var_, spv::BuiltInClipDistance);
                }
                if (gfx_cull_var_ != 0u)
                {
                    requireCap(spv::CapabilityCullDistance);
                    declareVar(gfx_cull_var_, spv::StorageClassOutput,
                                per_vertex(typeArray(ty_f32_, popcount8(gfx_cull_mask_))), "gl_CullDistance");
                    decorateBuiltin(gfx_cull_var_, spv::BuiltInCullDistance);
                }
                for (uint32_t p = 0; p < GraphicsEmitConfig::kMaxParams; ++p)
                {
                    for (uint32_t h = 0; h < 2u; ++h)
                    {
                        const uint32_t id = gfx_param_vars_[p][h];
                        if (id == 0u) continue;
                        declareVar(id, spv::StorageClassOutput, per_vertex(ty_vec4_f32_),
                                    "param" + std::to_string(p) + (h != 0u ? "_hi" : ""));
                        decorateLocation(id, (h != 0u) ? g.param_high_location[p] : g.param_location[p]);
                    }
                }
            }

            uint32_t loadBuiltinU32(uint32_t var, uint32_t ty)
            {
                const uint32_t v = emitLoad(ty, var);
                return (ty == ty_u32_) ? v : emitUnop(spv::OpBitcast, ty_u32_, v);
            }

            uint32_t access(uint32_t ptr_ty, uint32_t base, std::initializer_list<uint32_t> idx)
            {
                const uint32_t id = allocId();
                std::vector<uint32_t> ops{ptr_ty, id, base};
                ops.insert(ops.end(), idx.begin(), idx.end());
                body_.push_back((static_cast<uint32_t>(1u + ops.size()) << 16) | spv::OpAccessChain);
                body_.insert(body_.end(), ops.begin(), ops.end());
                return id;
            }

            void storeVgprInit(uint32_t reg, uint32_t value)
            {
                if (reg < num_vgprs_)
                {
                    emitStore(v_regs_[reg], value);
                }
            }

            void storeSgprInit(uint32_t reg, uint32_t value)
            {
                if (reg < num_sgprs_)
                {
                    emitStore(s_regs_[reg], value);
                    if (s_mask_[reg] != 0u)
                    {
                        emitStore(s_mask_[reg], emitBinop(spv::OpINotEqual, ty_bool_, value, constU32(0u)));
                    }
                }
            }

            // Initial wave state per hardware stage (RDNA2 ISA 3.12 for the SGPR order; VGPR layouts verified on the
            // shaders.rpf corpus by registers read before written).
            void gfxProlog()
            {
                const auto& g = gfx();
                switch (opts_.stage)
                {
                case ShaderStage::vertex:
                {
                    // v0 = vertex id, v3 = instance id (D3D excludes the draw's base vertex / instance), attributes
                    // pre-fetched into their table VGPRs.
                    uint32_t vid = loadBuiltinU32(gfx_vertex_index_var_, ty_i32_);
                    uint32_t iid = loadBuiltinU32(gfx_instance_index_var_, ty_i32_);
                    if (gfx_base_vertex_var_ != 0u)
                    {
                        vid = emitBinop(spv::OpISub, ty_u32_, vid, loadBuiltinU32(gfx_base_vertex_var_, ty_i32_));
                        iid = emitBinop(spv::OpISub, ty_u32_, iid, loadBuiltinU32(gfx_base_instance_var_, ty_i32_));
                    }
                    // A legacy ES runs as the first half of a merged ES+GS wave: the GS VGPRs v0-v4 come first,
                    // so the vertex id is v5 and the instance id v8. s3 (merged wave info) reports a full wave.
                    storeVgprInit(g.legacy_es ? 5u : 0u, vid);
                    storeVgprInit(g.legacy_es ? 8u : 3u, iid);
                    if (g.legacy_es)
                    {
                        storeSgprInit(3u, constU32(mergedWaveInfo()));
                    }
                    if (!prog_.uses_swappc)
                    {
                        gfxFetchAttributes();
                    }
                    break;
                }
                case ShaderStage::pixel:
                {
                    // EXEC starts as the covered (non-helper) lanes; s_wqm re-enables the helpers.
                    emitStore(exec_var_, emitUnop(spv::OpLogicalNot, ty_bool_, emitLoad(ty_bool_, gfx_helper_var_)));
                    // VGPRs packed in SPI_PS_INPUT_ADDR bit order. Barycentrics stay 0: v_interp_* is lowered to
                    // interpolated inputs, and the pre-scan rejects other reads of those VGPRs.
                    static constexpr uint8_t kVgprs[16] = {2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1};
                    const uint32_t coord = emitLoad(ty_vec4_f32_, gfx_frag_coord_var_);
                    uint32_t reg = 0;
                    for (uint32_t bit = 0; bit < 16u; ++bit)
                    {
                        if (((g.spi_ps_input_addr >> bit) & 1u) == 0u) continue;
                        uint32_t value = 0;
                        if (bit >= 8u && bit <= 11u)
                        {
                            value = bitcastF32ToU32(extract(ty_f32_, coord, bit - 8u));
                        }
                        else if (bit == 12u)
                        {
                            value = bitcastF32ToU32(emitSelect(ty_f32_, emitLoad(ty_bool_, gfx_front_facing_var_),
                                                                   constF32(1.0f), constF32(-1.0f)));
                        }
                        else if (bit == 13u)
                        {
                            value = (gfx_sample_id_var_ != 0u)
                                        ? emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                                                     loadBuiltinU32(gfx_sample_id_var_, ty_i32_), constU32(8u))
                                        : constU32(0u);
                        }
                        else if (bit == 14u)
                        {
                            const uint32_t ptr = access(typePtr(spv::StorageClassInput, ty_i32_), gfx_sample_mask_in_var_,
                                                        {constU32(0u)});
                            value = emitUnop(spv::OpBitcast, ty_u32_, emitLoad(ty_i32_, ptr));
                        }
                        else if (bit == 15u)
                        {
                            const uint32_t x = emitUnop(spv::OpConvertFToU, ty_u32_, extract(ty_f32_, coord, 0u));
                            const uint32_t y = emitUnop(spv::OpConvertFToU, ty_u32_, extract(ty_f32_, coord, 1u));
                            value = packU16x2(x, y);
                        }
                        if (bit < 7u && gfx_bary_vars_[bit] != 0u)
                        {
                            // Hardware I/J weight vertices 1 and 2 against P0 = vertex 0.
                            const uint32_t b = emitLoad(ty_vec3_f32_, gfx_bary_vars_[bit]);
                            storeVgprInit(reg, bitcastF32ToU32(extract(ty_f32_, b, 1u)));
                            storeVgprInit(reg + 1u, bitcastF32ToU32(extract(ty_f32_, b, 2u)));
                            reg += kVgprs[bit];
                            continue;
                        }
                        for (uint32_t k = 0; k < kVgprs[bit]; ++k)
                        {
                            storeVgprInit(reg + k, (bit < 8u) ? constU32(0u) : value);
                        }
                        reg += kVgprs[bit];
                    }
                    break;
                }
                case ShaderStage::geometry:
                {
                    // Merged ES+GS GS VGPRs: v0 = vtx0 | vtx1 << 16, v1 = vtx2 | vtx3 << 16, v2 = primitive id,
                    // v3 = invocation id, v4 = vtx4 | vtx5 << 16, the vtx fields being ESGS ring offsets in dwords.
                    // Vertex k's item is placed at k * item size, which ring loads decode back into (vertex, dword).
                    const uint32_t item = g.esgs_item_dwords;
                    auto pair = [&](uint32_t k) { return (k * item) | (((k + 1u) * item) << 16); };
                    storeVgprInit(0u, constU32(pair(0u)));
                    storeVgprInit(1u, constU32(pair(2u)));
                    storeVgprInit(4u, constU32(pair(4u)));
                    storeVgprInit(2u, loadBuiltinU32(gfx_prim_id_var_, ty_i32_));
                    storeVgprInit(3u, loadBuiltinU32(gfx_invocation_id_var_, ty_i32_));
                    storeSgprInit(3u, constU32(mergedWaveInfo()));
                    break;
                }
                case ShaderStage::mesh:
                {
                    // Every slot is declared up front and starts culled, so GS_ALLOC_REQ and partial primitive
                    // exports need no ordering against the output writes.
                    if (bank_ == 0u)
                    {
                        pushInst(body_, spv::OpSetMeshOutputsEXT,
                                  {constU32(g.mesh_max_vertices), constU32(g.mesh_max_primitives)});
                    }
                    const uint32_t local = emitLocalIndex();
                    const uint32_t max_prims = std::max<uint32_t>(1u, g.mesh_max_primitives);
                    const uint32_t group_lanes = std::max<uint32_t>(1u, g.mesh_group_lanes);
                    const uint32_t zero_tri = makeVector(ty_u32_, {constU32(0u), constU32(0u), constU32(0u)});
                    for (uint32_t base = 0u; base < max_prims; base += group_lanes)
                    {
                        const uint32_t idx = base == 0u ? local : emitBinop(spv::OpIAdd, ty_u32_, local, constU32(base));
                        const uint32_t slot = emitGlsl2(GLSLstd450UMin, ty_u32_, idx, constU32(max_prims - 1u));
                        emitStore(access(typePtr(spv::StorageClassOutput, ty_bool_), gfx_cull_prim_var_, {slot}),
                                  const_true_);
                        emitStore(access(typePtr(spv::StorageClassOutput, ty_uvec3_), gfx_prim_indices_var_, {slot}),
                                  zero_tri);
                    }

                    // s3 = {TGsize[31:28], WaveInSubgroup[27:24], ...}; v5 = the subgroup's first thread id plus the
                    // thread index (the D3D group id is v5 >> log2(group size)).
                    const uint32_t wave_bits = opts_.wave32 ? 5u : 6u;
                    const uint32_t waves = (g.mesh_group_lanes + (1u << wave_bits) - 1u) >> wave_bits;
                    const uint32_t wave_idx = emitBinop(spv::OpShiftRightLogical, ty_u32_, local, constU32(wave_bits));
                    const uint32_t s3 = emitBinop(spv::OpBitwiseOr, ty_u32_, constU32((waves & 0xFu) << 28),
                                                   emitBinop(spv::OpShiftLeftLogical, ty_u32_, wave_idx, constU32(24u)));
                    storeSgprInit(3u, s3);
                    const uint32_t wg = extract(ty_u32_, emitLoad(ty_uvec3_, workgroup_id_var_), 0u);
                    storeVgprInit(5u, emitBinop(spv::OpIAdd, ty_u32_,
                                                   emitBinop(spv::OpIMul, ty_u32_, wg, constU32(g.mesh_group_lanes)),
                                                   local));
                    break;
                }
                case ShaderStage::compute: break;
                }
            }

            // s3 of a merged ES+GS wave: ES thread count [7:0], GS thread count [15:8], GS wave id [23:16] and
            // wave in group [27:24]. A full wave of both keeps every lane active through the s_bfm_b64 prologue.
            uint32_t mergedWaveInfo() const noexcept
            {
                const uint32_t lanes = opts_.wave32 ? 32u : 64u;
                return lanes | (lanes << 8);
            }

            void gfxFetchAttributes()
            {
                const auto& g = gfx();
                for (size_t i = 0; i < g.vertex_attributes.size(); ++i)
                {
                    const auto& a = g.vertex_attributes[i];
                    const uint32_t vec = emitLoad(ioVec4Type(a.type), gfx_attr_in_vars_[i]);
                    for (uint32_t c = 0; c < std::min<uint32_t>(a.channels, 4u); ++c)
                    {
                        uint32_t comp = extract(ioScalarType(a.type), vec, c);
                        if (a.type != IoType::u32) comp = emitUnop(spv::OpBitcast, ty_u32_, comp);
                        if (a.vgpr + c < num_vgprs_) writeVgprU32(static_cast<uint16_t>(a.vgpr + c), comp);
                    }
                }
            }

            // (byte offset added to the address VGPR, data/destination VGPR) of each dword a DS ring access moves;
            // nullopt for DS operations that are not plain loads/stores.
            static std::optional<std::vector<std::pair<uint32_t, uint32_t>>> ringDwords(const ir::Instruction& ins,
                                                                                         bool& is_load)
            {
                using Op = ir::OpKind;
                std::vector<std::pair<uint32_t, uint32_t>> out;
                const uint32_t off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
                auto run = [&](uint32_t base, uint32_t reg, uint32_t n) {
                    for (uint32_t k = 0; k < n; ++k) out.emplace_back(base + 4u * k, reg + k);
                };
                is_load = false;
                switch (ins.op)
                {
                case Op::ds_read_b32: is_load = true; run(off, ins.vdst, 1u); break;
                case Op::ds_read_b64: is_load = true; run(off, ins.vdst, 2u); break;
                case Op::ds_read_b128: is_load = true; run(off, ins.vdst, 4u); break;
                case Op::ds_write_b32: run(off, ins.vdata, 1u); break;
                case Op::ds_write_b64: run(off, ins.vdata, 2u); break;
                case Op::ds_write_b128: run(off, ins.vdata, 4u); break;
                case Op::ds_read2_b32:
                case Op::ds_read2st64_b32:
                {
                    is_load = true;
                    const uint32_t st = (ins.op == Op::ds_read2st64_b32) ? 256u : 4u;
                    run(ins.ds_offset0 * st, ins.vdst, 1u);
                    run(ins.ds_offset1 * st, ins.vdst + 1u, 1u);
                    break;
                }
                case Op::ds_write2_b32:
                case Op::ds_write2st64_b32:
                {
                    const uint32_t st = (ins.op == Op::ds_write2st64_b32) ? 256u : 4u;
                    run(ins.ds_offset0 * st, ins.vdata, 1u);
                    run(ins.ds_offset1 * st, ins.vdata1, 1u);
                    break;
                }
                case Op::ds_read2_b64:
                case Op::ds_read2st64_b64:
                {
                    is_load = true;
                    const uint32_t st = (ins.op == Op::ds_read2st64_b64) ? 512u : 8u;
                    run(ins.ds_offset0 * st, ins.vdst, 2u);
                    run(ins.ds_offset1 * st, ins.vdst + 2u, 2u);
                    break;
                }
                case Op::ds_write2_b64:
                case Op::ds_write2st64_b64:
                {
                    const uint32_t st = (ins.op == Op::ds_write2st64_b64) ? 512u : 8u;
                    run(ins.ds_offset0 * st, ins.vdata, 2u);
                    run(ins.ds_offset1 * st, ins.vdata1, 2u);
                    break;
                }
                default: return std::nullopt;
                }
                return out;
            }

            // ES stores go to its own ESGS item (address modulo the item size: the ring base and the lane's slot are
            // whole items). GS loads decode the synthesized vertex offsets into (input vertex, ESGS dword); GS stores
            // land in the invocation's GSVS slice at the offset compileGraphicsStage resolved.
            bool emitRingDs(const ir::Instruction& ins, std::string* error)
            {
                const auto& g = gfx();
                bool is_load = false;
                const auto dwords = ringDwords(ins, is_load);
                if (!dwords)
                {
                    return failMsg(error, "Unsupported LDS operation on the legacy ES/GS rings");
                }
                if (isLegacyEs() && is_load)
                {
                    return failMsg(error, "legacy ES reads LDS");
                }
                const bool gsvs_store = !is_load && opts_.stage == ShaderStage::geometry;
                uint32_t gsvs_base = 0;
                if (gsvs_store)
                {
                    const auto it = std::find_if(g.gsvs_write_offsets.begin(), g.gsvs_write_offsets.end(),
                                                 [&](const auto& e) { return e.first == ins.source_offset; });
                    if (it == g.gsvs_write_offsets.end())
                    {
                        return failMsg(error, "GS LDS store without a resolved GSVS offset");
                    }
                    gsvs_base = it->second;
                    for (const auto& d : *dwords)
                    {
                        if (((gsvs_base + d.first) % 4u) != 0u || (gsvs_base + d.first) / 4u >= ring_dwords_)
                        {
                            return failMsg(error, "GS LDS store outside the GSVS ring slice");
                        }
                    }
                }
                const uint32_t ptr_priv = typePtr(spv::StorageClassPrivate, ty_u32_);
                const uint32_t ptr_in = typePtr(spv::StorageClassInput, ty_u32_);
                uint32_t merge_lbl = 0;
                beginExecGuard(merge_lbl);
                for (const auto& [byte_off, reg] : *dwords)
                {
                    if (gsvs_store)
                    {
                        emitStore(access(ptr_priv, ring_var_, {constU32((gsvs_base + byte_off) / 4u)}),
                                   emitLoad(ty_u32_, v_regs_[reg]));
                        continue;
                    }
                    uint32_t addr = emitLoad(ty_u32_, v_regs_[ins.vaddr]);
                    if (byte_off != 0u) addr = emitBinop(spv::OpIAdd, ty_u32_, addr, constU32(byte_off));
                    const uint32_t d = emitBinop(spv::OpShiftRightLogical, ty_u32_, addr, constU32(2u));
                    const uint32_t item = constU32(g.esgs_item_dwords);
                    if (!is_load)
                    {
                        emitStore(access(ptr_priv, ring_var_, {emitBinop(spv::OpUMod, ty_u32_, d, item)}),
                                   emitLoad(ty_u32_, v_regs_[reg]));
                        continue;
                    }
                    const uint32_t vtx = emitBinop(spv::OpUDiv, ty_u32_, d, item);
                    const uint32_t rem = emitBinop(spv::OpUMod, ty_u32_, d, item);
                    const uint32_t slot = emitBinop(spv::OpShiftRightLogical, ty_u32_, rem, constU32(2u));
                    const uint32_t comp = laneAnd(rem, 3u);
                    const uint32_t in_range = emitBinop(spv::OpULessThan, ty_bool_, vtx, constU32(g.gs_input_vertices));
                    const uint32_t vtx_c = emitGlsl2(GLSLstd450UMin, ty_u32_, vtx, constU32(g.gs_input_vertices - 1u));
                    uint32_t value = constU32(0u);
                    for (uint32_t k = 0; k < g.esgs_item_dwords / 4u; ++k)
                    {
                        const uint32_t v = emitLoad(ty_u32_, access(ptr_in, gfx_esgs_vars_[k], {vtx_c, comp}));
                        const uint32_t hit = emitBinop(spv::OpLogicalAnd, ty_bool_, in_range,
                                                        emitBinop(spv::OpIEqual, ty_bool_, slot, constU32(k)));
                        value = emitSelect(ty_u32_, hit, v, value);
                    }
                    emitStore(v_regs_[reg], value);
                }
                endExecGuard(merge_lbl);
                return true;
            }

            // s_sendmsg MSG_GS: CUT (op 1), EMIT (op 2) and EMIT_CUT (op 3) of stream SIMM16[9:8], for the lanes in
            // EXEC (ISA 12.5.1). Emits are counted per invocation and replayed from the GSVS slice at the end, as the
            // hardware's copy shader only reads the ring once the GS is done.
            bool emitGsMessage(const ir::Instruction& ins, std::string* error)
            {
                const uint32_t simm = ins.src[0].imm;
                if ((simm & 0xFu) != ir::sendmsg::gs)
                {
                    return true; // GS_DONE and the other messages have no Vulkan-visible effect
                }
                const uint32_t gs_op = (simm >> 4) & 7u;
                if (((simm >> 8) & 3u) != 0u)
                {
                    return failMsg(error, "GS emit to a stream other than 0");
                }
                if (gs_op == 0u)
                {
                    return true;
                }
                uint32_t merge_lbl = 0;
                beginExecGuard(merge_lbl);
                if (gs_op == 2u || gs_op == 3u)
                {
                    const uint32_t c = emitLoad(ty_u32_, gs_count_var_);
                    emitStore(gs_count_var_, emitGlsl2(GLSLstd450UMin, ty_u32_, emitBinop(spv::OpIAdd, ty_u32_, c, constU32(1u)),
                                                         constU32(gfx().gs_max_vertices)));
                }
                if (gs_op == 1u || gs_op == 3u)
                {
                    // The last emitted vertex ends its strip (a cut before the first emit has nothing to end).
                    const uint32_t c = emitLoad(ty_u32_, gs_count_var_);
                    const uint32_t none = emitBinop(spv::OpIEqual, ty_bool_, c, constU32(0u));
                    const uint32_t last = emitBinop(spv::OpISub, ty_u32_, c, constU32(1u));
                    const uint32_t word = emitSelect(ty_u32_, none, constU32(0u),
                                                      emitBinop(spv::OpShiftRightLogical, ty_u32_, last, constU32(5u)));
                    const uint32_t bit = emitSelect(ty_u32_, none, constU32(0u),
                                                     emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(1u), laneAnd(last, 31u)));
                    const uint32_t ptr = access(typePtr(spv::StorageClassPrivate, ty_u32_), gs_cut_var_, {word});
                    emitStore(ptr, emitBinop(spv::OpBitwiseOr, ty_u32_, emitLoad(ty_u32_, ptr), bit));
                }
                endExecGuard(merge_lbl);
                return true;
            }

            // ES: the ESGS item leaves through the slot outputs.
            void emitEsFlush()
            {
                const uint32_t ptr_priv = typePtr(spv::StorageClassPrivate, ty_u32_);
                for (uint32_t k = 0; k < gfx().esgs_item_dwords / 4u; ++k)
                {
                    std::array<uint32_t, 4> c{};
                    for (uint32_t i = 0; i < 4u; ++i) c[i] = emitLoad(ty_u32_, access(ptr_priv, ring_var_, {constU32(4u * k + i)}));
                    const uint32_t v = allocId();
                    pushInst(body_, spv::OpCompositeConstruct, {ty_uvec4_, v, c[0], c[1], c[2], c[3]});
                    emitStore(gfx_esgs_vars_[k], v);
                }
            }

            // GS: emit the recorded vertices in order from the GSVS slice (signature row r at dwords 4r..4r+3),
            // ending a strip after each vertex marked by CUT.
            void emitGsReplay()
            {
                const auto& g = gfx();
                const uint32_t ptr_priv = typePtr(spv::StorageClassPrivate, ty_u32_);
                const uint32_t i_var = allocId();
                pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_u32_, i_var, spv::StorageClassFunction, constU32(0u)});
                const uint32_t count = emitLoad(ty_u32_, gs_count_var_);
                const uint32_t header = allocId();
                const uint32_t check = allocId();
                const uint32_t body = allocId();
                const uint32_t cont = allocId();
                const uint32_t merge = allocId();
                pushInst(body_, spv::OpBranch, {header});
                pushInst(body_, spv::OpLabel, {header});
                pushInst(body_, spv::OpLoopMerge, {merge, cont, 0u});
                pushInst(body_, spv::OpBranch, {check});
                pushInst(body_, spv::OpLabel, {check});
                const uint32_t i = emitLoad(ty_u32_, i_var);
                pushInst(body_, spv::OpBranchConditional, {emitBinop(spv::OpULessThan, ty_bool_, i, count), body, merge});
                pushInst(body_, spv::OpLabel, {body});
                const uint32_t base = emitBinop(spv::OpIMul, ty_u32_, i, constU32(g.gsvs_vertex_dwords));
                auto row_vec4 = [&](uint32_t row) {
                    std::array<uint32_t, 4> c{};
                    for (uint32_t k = 0; k < 4u; ++k)
                    {
                        const uint32_t idx = emitBinop(spv::OpIAdd, ty_u32_, base, constU32(4u * row + k));
                        c[k] = bitcastU32ToF32(emitLoad(ty_u32_, access(ptr_priv, ring_var_, {idx})));
                    }
                    const uint32_t v = allocId();
                    pushInst(body_, spv::OpCompositeConstruct, {ty_vec4_f32_, v, c[0], c[1], c[2], c[3]});
                    return v;
                };
                if (gfx_position_var_ != 0u) emitStore(gfx_position_var_, row_vec4(g.gs_position_row));
                for (size_t k = 0; k < g.gs_outputs.size(); ++k) emitStore(gfx_gs_out_vars_[k], row_vec4(g.gs_outputs[k].row));
                pushInst(body_, spv::OpEmitVertex, {});
                const uint32_t word = emitLoad(ty_u32_, access(ptr_priv, gs_cut_var_,
                                                                {emitBinop(spv::OpShiftRightLogical, ty_u32_, i, constU32(5u))}));
                const uint32_t cut = emitBinop(spv::OpINotEqual, ty_bool_,
                                                laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, word, laneAnd(i, 31u)), 1u),
                                                constU32(0u));
                const uint32_t end_lbl = allocId();
                const uint32_t after = allocId();
                pushInst(body_, spv::OpSelectionMerge, {after, 0u});
                pushInst(body_, spv::OpBranchConditional, {cut, end_lbl, after});
                pushInst(body_, spv::OpLabel, {end_lbl});
                pushInst(body_, spv::OpEndPrimitive, {});
                pushInst(body_, spv::OpBranch, {after});
                pushInst(body_, spv::OpLabel, {after});
                pushInst(body_, spv::OpBranch, {cont});
                pushInst(body_, spv::OpLabel, {cont});
                emitStore(i_var, emitBinop(spv::OpIAdd, ty_u32_, i, constU32(1u)));
                pushInst(body_, spv::OpBranch, {header});
                pushInst(body_, spv::OpLabel, {merge});
            }

            // Lanes without a `done` export under EXEC are killed, which is how the hardware discards.
            void emitEpilogue()
            {
                if (isLegacyEs())
                {
                    emitEsFlush();
                }
                if (opts_.stage == ShaderStage::geometry)
                {
                    emitGsReplay();
                }
                if (ps_alive_var_ == 0u)
                {
                    return;
                }
                const uint32_t dead = emitUnop(spv::OpLogicalNot, ty_bool_, emitLoad(ty_bool_, ps_alive_var_));
                const uint32_t kill_lbl = allocId();
                const uint32_t merge_lbl = allocId();
                pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                pushInst(body_, spv::OpBranchConditional, {dead, kill_lbl, merge_lbl});
                pushInst(body_, spv::OpLabel, {kill_lbl});
                pushInst(body_, spv::OpKill, {});
                pushInst(body_, spv::OpLabel, {merge_lbl});
            }

            // Stores `value` to `ptr` only on EXEC-active lanes (exports never write inactive lanes).
            void storeActive(uint32_t ptr, uint32_t ty, uint32_t value, uint32_t active)
            {
                if (active == 0u)
                {
                    // Inside an EXEC guard (mesh outputs cannot be read back for a select).
                    emitStore(ptr, value);
                    return;
                }
                const uint32_t old = emitLoad(ty, ptr);
                emitStore(ptr, emitSelect(ty, active, value, old));
            }

            // Component c of an export as raw u32 bits; compressed exports carry f16 pairs (expanded to f32).
            uint32_t exportComponent(const ir::Instruction& ins, uint32_t c, bool as_f32_from_f16)
            {
                if (!ins.exp_compr)
                {
                    return emitLoad(ty_u32_, v_regs_[ins.exp_vsrc[c]]);
                }
                const uint32_t packed = emitLoad(ty_u32_, v_regs_[ins.exp_vsrc[c / 2u]]);
                if (as_f32_from_f16)
                {
                    const auto [lo, hi] = emitUnpackHalf2x16(packed);
                    return bitcastF32ToU32((c & 1u) != 0u ? hi : lo);
                }
                return (c & 1u) != 0u ? emitBinop(spv::OpShiftRightLogical, ty_u32_, packed, constU32(16u))
                                      : emitBinop(spv::OpBitwiseAnd, ty_u32_, packed, constU32(0xFFFFu));
            }

            uint32_t u32As(IoType t, uint32_t u)
            {
                return (t == IoType::u32) ? u : emitUnop(spv::OpBitcast, ioScalarType(t), u);
            }

            uint32_t vertexSlot()
            {
                return emitGlsl2(GLSLstd450UMin, ty_u32_, emitLocalIndex(),
                                  constU32(std::max<uint32_t>(1u, gfx().mesh_max_vertices) - 1u));
            }

            // Pointer to component `c` of a per-vertex output (mesh outputs are indexed by the vertex slot).
            uint32_t perVertexPtr(uint32_t var, uint32_t elem_ty, std::initializer_list<uint32_t> idx)
            {
                std::vector<uint32_t> chain;
                if (opts_.stage == ShaderStage::mesh) chain.push_back(vertexSlot());
                chain.insert(chain.end(), idx.begin(), idx.end());
                const uint32_t id = allocId();
                std::vector<uint32_t> ops{typePtr(spv::StorageClassOutput, elem_ty), id, var};
                ops.insert(ops.end(), chain.begin(), chain.end());
                body_.push_back((static_cast<uint32_t>(1u + ops.size()) << 16) | spv::OpAccessChain);
                body_.insert(body_.end(), ops.begin(), ops.end());
                return id;
            }

            bool gfxExport(const ir::Instruction& ins, std::string* error)
            {
                if (!isGraphics())
                {
                    return failMsg(error, "exp in a compute shader");
                }
                if (opts_.stage != ShaderStage::pixel)
                {
                    uint32_t merge_lbl = 0;
                    beginExecGuard(merge_lbl);
                    const bool ok = gfxExportGeometry(ins, error);
                    endExecGuard(merge_lbl);
                    return ok;
                }
                const auto& g = gfx();
                const uint32_t active = emitLoad(ty_bool_, exec_var_);
                const uint8_t tgt = ins.exp_tgt;
                auto enabled = [&](uint32_t c) { return ((ins.exp_en >> c) & 1u) != 0u; };

                if (opts_.stage == ShaderStage::pixel)
                {
                    if (tgt <= ir::exp_target::mrt7)
                    {
                        const IoType t = g.rt_types[tgt];
                        const bool alpha_only = ((g.rt_alpha_only >> tgt) & 1u) != 0u;
                        for (uint32_t c = 0; c < 4u; ++c)
                        {
                            if (!enabled(c) || (alpha_only && c != 3u)) continue;
                            const uint32_t raw = exportComponent(ins, c, t == IoType::f32);
                            uint32_t v = raw;
                            if (ins.exp_compr && t == IoType::i32)
                            {
                                v = emitBinop(spv::OpShiftRightArithmetic, ty_u32_,
                                               emitBinop(spv::OpShiftLeftLogical, ty_u32_, raw, constU32(16u)),
                                               constU32(16u));
                            }
                            const uint32_t ty = ioScalarType(t);
                            storeActive(access(typePtr(spv::StorageClassOutput, ty), gfx_mrt_vars_[tgt], {constU32(c)}), ty,
                                         u32As(t, v), active);
                            if (alpha_only)
                            {
                                // Alpha stays in .a too, for blend factors that read the source alpha.
                                storeActive(access(typePtr(spv::StorageClassOutput, ty), gfx_mrt_vars_[tgt], {constU32(0u)}),
                                             ty, u32As(t, v), active);
                            }
                        }
                    }
                    else if (tgt == ir::exp_target::mrtz)
                    {
                        // 32-bit Z export layout: x = depth, y = stencil reference, z = sample mask.
                        if (enabled(0) && gfx_frag_depth_var_ != 0u)
                        {
                            storeActive(gfx_frag_depth_var_, ty_f32_, bitcastU32ToF32(exportComponent(ins, 0u, true)),
                                         active);
                        }
                        if (enabled(1) && gfx_stencil_var_ != 0u)
                        {
                            storeActive(gfx_stencil_var_, ty_i32_,
                                         emitUnop(spv::OpBitcast, ty_i32_, exportComponent(ins, 1u, false)), active);
                        }
                        if (enabled(2) && gfx_sample_mask_out_var_ != 0u)
                        {
                            storeActive(access(typePtr(spv::StorageClassOutput, ty_i32_), gfx_sample_mask_out_var_,
                                                {constU32(0u)}),
                                         ty_i32_, emitUnop(spv::OpBitcast, ty_i32_, exportComponent(ins, 2u, false)),
                                         active);
                        }
                    }
                    else if (tgt != ir::exp_target::null_target)
                    {
                        return failMsg(error, "exp target " + std::to_string(tgt) + " in a pixel shader");
                    }
                    if (ins.exp_done && ps_alive_var_ != 0u)
                    {
                        emitStore(ps_alive_var_,
                                   emitBinop(spv::OpLogicalOr, ty_bool_, emitLoad(ty_bool_, ps_alive_var_), active));
                    }
                    return true;
                }
                return failMsg(error, "unreachable");
            }

            // VS / mesh exports, emitted under an EXEC guard.
            bool gfxExportGeometry(const ir::Instruction& ins, std::string* error)
            {
                const auto& g = gfx();
                const uint32_t active = 0u;
                const uint8_t tgt = ins.exp_tgt;
                auto enabled = [&](uint32_t c) { return ((ins.exp_en >> c) & 1u) != 0u; };

                if (tgt == ir::exp_target::pos0)
                {
                    for (uint32_t c = 0; c < 4u; ++c)
                    {
                        if (!enabled(c)) continue;
                        storeActive(perVertexPtr(gfx_position_var_, ty_f32_, {constU32(c)}), ty_f32_,
                                     bitcastU32ToF32(exportComponent(ins, c, true)), active);
                    }
                    return true;
                }
                if (tgt > ir::exp_target::pos0 && tgt <= ir::exp_target::pos3)
                {
                    if (((g.pa_cl_vs_out_cntl >> 21) & 1u) != 0u)
                    {
                        return failMsg(error, "Unsupported VS misc export vector (point size / layer / viewport)");
                    }
                    // pos1/pos2 hold clip/cull distances 0-3 / 4-7; each slot is clip or cull per PA_CL_VS_OUT_CNTL.
                    const uint32_t base = (tgt - ir::exp_target::pos0 - 1u) * 4u;
                    for (uint32_t c = 0; c < 4u; ++c)
                    {
                        const uint32_t d = base + c;
                        if (!enabled(c) || d >= 8u) continue;
                        const uint32_t value = bitcastU32ToF32(exportComponent(ins, c, true));
                        if (((gfx_clip_mask_ >> d) & 1u) != 0u && gfx_clip_var_ != 0u)
                        {
                            const uint32_t rank = popcount8(gfx_clip_mask_ & ((1u << d) - 1u));
                            storeActive(perVertexPtr(gfx_clip_var_, ty_f32_, {constU32(rank)}), ty_f32_, value, active);
                        }
                        if (((gfx_cull_mask_ >> d) & 1u) != 0u && gfx_cull_var_ != 0u)
                        {
                            const uint32_t rank = popcount8(gfx_cull_mask_ & ((1u << d) - 1u));
                            storeActive(perVertexPtr(gfx_cull_var_, ty_f32_, {constU32(rank)}), ty_f32_, value, active);
                        }
                    }
                    return true;
                }
                if (tgt >= ir::exp_target::param0 && tgt <= ir::exp_target::param31)
                {
                    const uint32_t p = tgt - ir::exp_target::param0;
                    const uint8_t fp16 = g.param_fp16[p];
                    for (uint32_t c = 0; c < 4u; ++c)
                    {
                        if (!enabled(c)) continue;
                        const uint32_t raw = exportComponent(ins, c, fp16 == 0u);
                        if (fp16 == 0u)
                        {
                            storeActive(perVertexPtr(gfx_param_vars_[p][0], ty_f32_, {constU32(c)}), ty_f32_,
                                         bitcastU32ToF32(raw), active);
                            continue;
                        }
                        // f16 parameters travel as f32 so the rasterizer interpolates them; packed pairs split the
                        // high halves into a second location.
                        const auto [lo, hi] = emitUnpackHalf2x16(raw);
                        storeActive(perVertexPtr(gfx_param_vars_[p][0], ty_f32_, {constU32(c)}), ty_f32_, lo, active);
                        if (fp16 == 2u)
                        {
                            storeActive(perVertexPtr(gfx_param_vars_[p][1], ty_f32_, {constU32(c)}), ty_f32_, hi,
                                         active);
                        }
                    }
                    return true;
                }
                if (tgt == ir::exp_target::prim && opts_.stage == ShaderStage::mesh)
                {
                    // {null[31], edge2[29], v2[28:20], edge1[19], v1[18:10], edge0[9], v0[8:0]}, one primitive per thread.
                    const uint32_t raw = emitLoad(ty_u32_, v_regs_[ins.exp_vsrc[0]]);
                    const uint32_t vmax = constU32(std::max<uint32_t>(1u, g.mesh_max_vertices) - 1u);
                    std::vector<uint32_t> idx;
                    for (uint32_t k = 0; k < 3u; ++k)
                    {
                        const uint32_t f = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                                      emitBinop(spv::OpShiftRightLogical, ty_u32_, raw, constU32(10u * k)),
                                                      constU32(0x1FFu));
                        idx.push_back(emitGlsl2(GLSLstd450UMin, ty_u32_, f, vmax));
                    }
                    const uint32_t slot = emitGlsl2(GLSLstd450UMin, ty_u32_, emitLocalIndex(),
                                                     constU32(std::max<uint32_t>(1u, g.mesh_max_primitives) - 1u));
                    storeActive(access(typePtr(spv::StorageClassOutput, ty_uvec3_), gfx_prim_indices_var_, {slot}), ty_uvec3_,
                                 makeVector(ty_u32_, idx), active);
                    const uint32_t culled = emitBinop(spv::OpINotEqual, ty_bool_,
                                                       emitBinop(spv::OpShiftRightLogical, ty_u32_, raw, constU32(31u)),
                                                       constU32(0u));
                    storeActive(access(typePtr(spv::StorageClassOutput, ty_bool_), gfx_cull_prim_var_, {slot}), ty_bool_,
                                 culled, active);
                    return true;
                }
                return failMsg(error, "exp target " + std::to_string(tgt) + " is not supported in this stage");
            }

            // Interpolated (or flat) attribute component; f16 attributes arrive widened to f32.
            uint32_t psAttrComponent(uint32_t attr, uint32_t chan, bool high)
            {
                const uint32_t var = gfx_ps_attr_vars_[attr][high ? 1u : 0u];
                if (gfx().barycentric_fallback && gfx().attributes[attr].mode != InterpMode::flat)
                {
                    return psVertexComponent(attr, chan, high, 0u);
                }
                return emitLoad(ty_f32_, access(typePtr(spv::StorageClassInput, ty_f32_), var, {constU32(chan)}));
            }

            uint32_t psVertexComponent(uint32_t attr, uint32_t chan, bool high, uint32_t vertex)
            {
                const uint32_t var = gfx_ps_attr_vars_[attr][high ? 1u : 0u];
                return emitLoad(ty_f32_,
                                 access(typePtr(spv::StorageClassInput, ty_f32_), var, {constU32(vertex), constU32(chan)}));
            }

            // Barycentric fallback: P0 + P10 * I (p1) and P20 * J + D (p2), as the hardware evaluates them.
            uint32_t psInterpArith(const ir::Instruction& ins, bool second)
            {
                const uint32_t a = ins.interp_attr;
                const uint32_t p0 = psVertexComponent(a, ins.interp_chan, ins.interp_high, 0u);
                const uint32_t pk = psVertexComponent(a, ins.interp_chan, ins.interp_high, second ? 2u : 1u);
                const uint32_t delta = emitBinop(spv::OpFSub, ty_f32_, pk, p0);
                const uint32_t w = bitcastU32ToF32(readU32(ins.src[0]));
                uint32_t acc = p0;
                if (second)
                {
                    // P2_F32 accumulates onto its destination, P2_F16 onto the P1LL result in src2.
                    acc = (ins.op == ir::OpKind::interp_p2_f32) ? bitcastU32ToF32(readU32(ins.dst))
                                                                 : bitcastU32ToF32(readU32(ins.src[1]));
                }
                return emitGlsl3(GLSLstd450Fma, ty_f32_, delta, w, acc);
            }

            bool gfxInterp(const ir::Instruction& ins, std::string* error)
            {
                if (opts_.stage != ShaderStage::pixel)
                {
                    return failMsg(error, "v_interp_* outside a pixel shader");
                }
                const auto& g = gfx();
                const uint32_t attr = ins.interp_attr;
                if (attr >= GraphicsEmitConfig::kMaxParams || gfx_ps_attr_vars_[attr][ins.interp_high ? 1u : 0u] == 0u)
                {
                    return failMsg(error, "v_interp_* attribute " + std::to_string(attr) + " has no input");
                }
                using Op = ir::OpKind;
                switch (ins.op)
                {
                case Op::interp_p1_f32:
                case Op::interp_p2_f32:
                case Op::interp_p1ll_f16:
                case Op::interp_p1lv_f16:
                    if (g.barycentric_fallback && g.attributes[attr].mode != InterpMode::flat)
                    {
                        writeVgprF32(ins, psInterpArith(ins, ins.op == Op::interp_p2_f32));
                        return true;
                    }
                    // The P1/P2 pair (or P1LL/P1LV + P2_F16) yields the attribute interpolated at the barycentric the
                    // pre-scan mapped to the input's decoration; both halves write the final value.
                    writeVgprF32(ins, psAttrComponent(attr, ins.interp_chan, ins.interp_high));
                    return true;
                case Op::interp_p2_f16:
                    if (g.barycentric_fallback && g.attributes[attr].mode != InterpMode::flat)
                    {
                        writeVgprF16(ins, psInterpArith(ins, true));
                        return true;
                    }
                    writeVgprF16(ins, psAttrComponent(attr, ins.interp_chan, ins.interp_high));
                    return true;
                case Op::interp_mov_f32:
                {
                    if (ins.src[0].imm != 2u)
                    {
                        if (!g.barycentric_fallback || g.attributes[attr].mode == InterpMode::flat || ins.src[0].imm > 2u)
                        {
                            return failMsg(error, "Unsupported v_interp_mov_f32 P10/P20 (per-vertex attribute deltas)");
                        }
                        const uint32_t p0 = psVertexComponent(attr, ins.interp_chan, false, 0u);
                        const uint32_t pk = psVertexComponent(attr, ins.interp_chan, false, ins.src[0].imm + 1u);
                        writeVgprU32Inst(ins, bitcastF32ToU32(emitBinop(spv::OpFSub, ty_f32_, pk, p0)));
                        return true;
                    }
                    const uint32_t lo = psAttrComponent(attr, ins.interp_chan, false);
                    uint32_t raw = 0;
                    if (g.attr_fp16[attr] == 0u)
                    {
                        raw = bitcastF32ToU32(lo);
                    }
                    else
                    {
                        const uint32_t hi = (g.attr_fp16[attr] == 2u && gfx_ps_attr_vars_[attr][1] != 0u)
                                                ? psAttrComponent(attr, ins.interp_chan, true)
                                                : constF32(0.0f);
                        raw = emitPackHalf2x16(lo, hi);
                    }
                    writeVgprU32Inst(ins, raw);
                    return true;
                }
                default:
                    break;
                }
                return failMsg(error, "unexpected interpolation op");
            }

            bool emitBody(std::string* error)
            {
                emitProlog();

                if (!prog_.has_branches)
                {
                    // Straight-line fast path: emit all blocks sequentially without dispatch loop.
                    for (const auto& bb : prog_.blocks)
                    {
                        for (const auto& ins : bb.insts)
                        {
                            if (ins.op == ir::OpKind::endpgm || (ins.op == ir::OpKind::s_setpc_b64 && isLegacyEs()))
                            {
                                flushAllPendingVgprs();
                                emitEpilogue();
                                pushInst(body_, spv::OpReturn, {});
                                pushInst(body_, spv::OpFunctionEnd, {});
                                return true;
                            }
                            if (!emitInstruction(ins, error))
                            {
                                return false;
                            }
                        }
                    }
                    flushAllPendingVgprs();
                    emitEpilogue();
                    pushInst(body_, spv::OpReturn, {});
                    pushInst(body_, spv::OpFunctionEnd, {});
                    return true;
                }

                if (structured_)
                {
                    return emitStructured(*structured_, error);
                }

                // Dispatch loop, for control flow the structurizer does not handle:
                //   OpLoopMerge %loop_merge %loop_continue None
                //   -> OpSelectionMerge %switch_merge None
                //   -> OpSwitch %pc %switch_default [0 %bb0, 1 %bb1, ...]
                const uint32_t loop_header = allocId();
                const uint32_t loop_body = allocId();
                const uint32_t switch_default = allocId();
                const uint32_t switch_merge = allocId();
                const uint32_t loop_continue = allocId();
                const uint32_t loop_merge = allocId();

                std::vector<uint32_t> bb_labels(prog_.blocks.size());
                for (size_t i = 0; i < prog_.blocks.size(); ++i)
                {
                    bb_labels[i] = allocId();
                }

                emitStore(pc_var_, constU32(0u));
                emitStore(running_var_, const_true_);
                pushInst(body_, spv::OpBranch, {loop_header});

                // Loop header
                pushInst(body_, spv::OpLabel, {loop_header});
                pushInst(body_, spv::OpLoopMerge, {loop_merge, loop_continue, 0u});
                pushInst(body_, spv::OpBranch, {loop_body});

                // Loop body: dispatch on %pc
                pushInst(body_, spv::OpLabel, {loop_body});
                const uint32_t pc_val = emitLoad(ty_u32_, pc_var_);
                pushInst(body_, spv::OpSelectionMerge, {switch_merge, 0u});
                {
                    const uint32_t wc = static_cast<uint32_t>(3 + prog_.blocks.size() * 2);
                    body_.push_back((wc << 16) | spv::OpSwitch);
                    body_.push_back(pc_val);
                    body_.push_back(switch_default);
                    for (size_t i = 0; i < prog_.blocks.size(); ++i)
                    {
                        body_.push_back(static_cast<uint32_t>(i));
                        body_.push_back(bb_labels[i]);
                    }
                }

                // Emit each basic block case
                for (size_t bi = 0; bi < prog_.blocks.size(); ++bi)
                {
                    const auto& bb = prog_.blocks[bi];
                    pushInst(body_, spv::OpLabel, {bb_labels[bi]});

                    bool terminated = false;
                    for (const auto& ins : bb.insts)
                    {
                        if (ins.op == ir::OpKind::endpgm || (ins.op == ir::OpKind::s_setpc_b64 && isLegacyEs()))
                        {
                            flushAllPendingVgprs();
                            emitStore(running_var_, const_false_);
                            pushInst(body_, spv::OpBranch, {switch_merge});
                            terminated = true;
                            break;
                        }
                        if (ins.op == ir::OpKind::branch)
                        {
                            flushAllPendingVgprs();
                            emitStore(pc_var_, constU32(ins.target_block));
                            pushInst(body_, spv::OpBranch, {switch_merge});
                            terminated = true;
                            break;
                        }
                        if (ins.op == ir::OpKind::cbranch_scc0 || ins.op == ir::OpKind::cbranch_scc1 ||
                            ins.op == ir::OpKind::cbranch_vccz || ins.op == ir::OpKind::cbranch_vccnz ||
                            ins.op == ir::OpKind::cbranch_execz || ins.op == ir::OpKind::cbranch_execnz)
                        {
                            flushAllPendingVgprs();
                            const uint32_t cond = emitBranchCond(ins.op);
                            if (bb.fallthrough_block.has_value())
                            {
                                const uint32_t next_pc = emitSelect(ty_u32_, cond, constU32(ins.target_block),
                                                                     constU32(*bb.fallthrough_block));
                                emitStore(pc_var_, next_pc);
                            }
                            else
                            {
                                emitStore(pc_var_, constU32(ins.target_block));
                                emitStore(running_var_, cond);
                            }
                            pushInst(body_, spv::OpBranch, {switch_merge});
                            terminated = true;
                            break;
                        }
                        if (!emitInstruction(ins, error))
                        {
                            return false;
                        }
                    }

                    if (!terminated)
                    {
                        flushAllPendingVgprs();
                        if (bb.fallthrough_block.has_value())
                        {
                            emitStore(pc_var_, constU32(*bb.fallthrough_block));
                        }
                        else
                        {
                            emitStore(running_var_, const_false_);
                        }
                        pushInst(body_, spv::OpBranch, {switch_merge});
                    }
                }

                // Default case
                pushInst(body_, spv::OpLabel, {switch_default});
                emitStore(running_var_, const_false_);
                pushInst(body_, spv::OpBranch, {switch_merge});

                // Switch merge -> branch to loop continue or loop merge
                pushInst(body_, spv::OpLabel, {switch_merge});
                const uint32_t still_running = emitLoad(ty_bool_, running_var_);
                pushInst(body_, spv::OpBranchConditional, {still_running, loop_continue, loop_merge});

                // Loop continue
                pushInst(body_, spv::OpLabel, {loop_continue});
                pushInst(body_, spv::OpBranch, {loop_header});

                // Loop merge
                pushInst(body_, spv::OpLabel, {loop_merge});
                emitEpilogue();
                pushInst(body_, spv::OpReturn, {});
                pushInst(body_, spv::OpFunctionEnd, {});
                return true;
            }

            // Plays back the structurizer's steps. Registers are emitted as Function variables and become SSA values
            // afterwards (promoteFunctionVariables in emitSpirv).
            bool emitStructured(const cfg::StructuredProgram& sp, std::string* error)
            {
                std::vector<uint32_t> labels(sp.labels);
                for (auto& l : labels) l = allocId();
                if (sp.uses_selector)
                {
                    selector_var_ = allocId();
                    pushInst(func_vars_, spv::OpVariable,
                              {ty_ptr_fn_u32_, selector_var_, spv::StorageClassFunction, constU32(0u)});
                }
                if (sp.uses_pending)
                {
                    pending_var_ = allocId();
                    pushInst(func_vars_, spv::OpVariable,
                              {ty_ptr_fn_u32_, pending_var_, spv::StorageClassFunction, constU32(0u)});
                }
                using Sop = cfg::Step::Op;
                uint32_t cond = 0;
                for (const cfg::Step& s : sp.steps)
                {
                    switch (s.kind)
                    {
                    case Sop::label:
                        pushInst(body_, spv::OpLabel, {labels[s.a]});
                        break;
                    case Sop::code:
                        for (const auto& ins : prog_.blocks[s.a].insts)
                        {
                            if (ins.op == ir::OpKind::endpgm || (ins.op == ir::OpKind::s_setpc_b64 && isLegacyEs()))
                            {
                                break;
                            }
                            if (!emitInstruction(ins, error))
                            {
                                return false;
                            }
                        }
                        flushAllPendingVgprs();
                        break;
                    case Sop::eval_cond:
                        switch (s.ck)
                        {
                        case cfg::CondKind::block_branch:
                            cond = emitBranchCond(prog_.blocks[s.a].insts.back().op);
                            break;
                        case cfg::CondKind::selector_is:
                            cond = emitBinop(spv::OpIEqual, ty_bool_, emitLoad(ty_u32_, selector_var_), constU32(s.a));
                            break;
                        case cfg::CondKind::pending_is:
                            cond = emitBinop(spv::OpIEqual, ty_bool_, emitLoad(ty_u32_, pending_var_), constU32(s.a));
                            break;
                        }
                        break;
                    case Sop::set_selector:
                    case Sop::set_pending:
                    {
                        const uint32_t var = (s.kind == Sop::set_selector) ? selector_var_ : pending_var_;
                        uint32_t value = constU32(s.a);
                        if (s.guard != 0u)
                        {
                            const uint32_t old = emitLoad(ty_u32_, var);
                            value = (s.guard == 1u) ? emitSelect(ty_u32_, cond, value, old)
                                                    : emitSelect(ty_u32_, cond, old, value);
                        }
                        emitStore(var, value);
                        break;
                    }
                    case Sop::branch:
                        pushInst(body_, spv::OpBranch, {labels[s.a]});
                        break;
                    case Sop::branch_cond:
                        pushInst(body_, spv::OpBranchConditional, {cond, labels[s.a], labels[s.b]});
                        break;
                    case Sop::selection_merge:
                        pushInst(body_, spv::OpSelectionMerge, {labels[s.a], 0u});
                        break;
                    case Sop::loop_merge:
                        pushInst(body_, spv::OpLoopMerge, {labels[s.a], labels[s.b], 0u});
                        break;
                    case Sop::switch_default:
                        pushInst(body_, spv::OpSwitch, {constU32(0u), labels[s.a]});
                        break;
                    case Sop::switch_pending:
                    {
                        const uint32_t pv = emitLoad(ty_u32_, pending_var_);
                        pushInst(body_, spv::OpSelectionMerge, {labels[s.c], 0u});
                        pushInst(body_, spv::OpSwitch, {pv, labels[s.c], s.a, labels[s.b]});
                        break;
                    }
                    case Sop::exit:
                        emitEpilogue();
                        pushInst(body_, spv::OpReturn, {});
                        break;
                    case Sop::unreachable:
                        pushInst(body_, spv::OpUnreachable, {});
                        break;
                    }
                }
                pushInst(body_, spv::OpFunctionEnd, {});
                return true;
            }

            void assemble(std::vector<uint32_t>& out) const
            {
                out.clear();
                out.reserve(5 + 2 * caps_.size() + header_sec_.size() + entry_sec_.size() + debug_names_.size() +
                            annotations_.size() + types_consts_.size() + func_header_.size() +
                            func_vars_.size() + body_.size() + extra_functions_.size());

                // 5-word SPIR-V 1.5 header
                out.push_back(kSpvMagic);
                out.push_back(kSpvVersion15);
                out.push_back(0u); // Generator magic
                out.push_back(next_id_);
                out.push_back(0u); // Schema

                auto append = [&](const std::vector<uint32_t>& sec) {
                    out.insert(out.end(), sec.begin(), sec.end());
                };
                for (const uint32_t cap : caps_)
                {
                    out.push_back((2u << 16) | spv::OpCapability);
                    out.push_back(cap);
                }
                for (const auto& ext : extensions_)
                {
                    std::vector<uint32_t> tmp;
                    pushString(tmp, ext);
                    out.push_back((static_cast<uint32_t>(1u + tmp.size()) << 16) | spv::OpExtension);
                    out.insert(out.end(), tmp.begin(), tmp.end());
                }
                append(header_sec_);
                append(entry_sec_);
                append(debug_names_);
                append(annotations_);
                append(types_consts_);
                append(func_header_);
                append(func_vars_);
                append(body_);
                append(extra_functions_);
            }

            const ir::Program& prog_;
            const CompileOptions& opts_;
            ResourcePlan plan_{};
            uint32_t next_id_{1u};

            // Sections in strict SPIR-V logical layout order
            std::set<uint32_t> caps_{};
            std::vector<uint32_t> header_sec_{};
            std::vector<uint32_t> entry_sec_{};
            std::vector<uint32_t> debug_names_{};
            std::vector<uint32_t> annotations_{};
            std::vector<uint32_t> types_consts_{};
            std::vector<uint32_t> func_header_{};
            std::vector<uint32_t> func_vars_{};
            std::vector<uint32_t> body_{};

            // Common IDs
            uint32_t glsl_ext_{0};
            uint32_t main_fn_{0};
            uint32_t in_buf_var_{0};
            uint32_t out_buf_var_{0};
            uint32_t push_const_var_{0};
            uint32_t user_data_var_{0};
            uint32_t heap_typed_table_var_{0};
            uint32_t local_id_var_{0};
            uint32_t workgroup_id_var_{0};
            std::unordered_map<uint32_t, uint32_t> binding_vars_{};
            struct DescriptorInfo
            {
                ResourceKind kind{ResourceKind::unknown};
                bool is_array{false};
                SampledType stype{SampledType::f32};
                ImageShape shape{};
                uint32_t storage{0};
                uint32_t elem_type{0};
                uint32_t elem_ptr_type{0};
                uint32_t var{0};
            };
            std::unordered_map<uint32_t, DescriptorInfo> descriptors_{};
            std::map<std::array<uint32_t, 6>, uint32_t> image_types_{};
            std::unordered_map<uint32_t, uint32_t> sampled_image_types_{};
            std::unordered_map<uint64_t, uint32_t> ptr_types_{};
            uint32_t ty_sampler_{0};
            uint32_t ty_ivec2_{0};
            uint32_t ty_ivec3_{0};
            uint32_t ty_ivec4_{0};
            uint32_t ty_vec3_f32_{0};
            bool need_lds_{false};
            std::set<size_t> alloc_barriers_{}; // source offsets of the mesh barriers findAllocBarriers drops

            // The NGG epilogue of the title's mesh shaders: when a group exports nothing, lane 0 of the first wave
            // sends GS_ALLOC_REQ, then (only in that wave) waits on s_barrier and exports a dummy primitive, before
            // the s_barrier every wave reaches. On the hardware the other waves end and release the extra barrier.
            // In a Vulkan mesh shader that barrier is in wave-divergent control flow, and the driver's own
            // barrier before its output allocation (RADV) then pairs with the wrong one: the first wave waits at
            // the driver's barrier while the others wait in their exports for its allocation, and the GPU hangs.
            // Output counts are declared up front (OpSetMeshOutputsEXT), so the barrier that follows GS_ALLOC_REQ
            // (only waits, scalar branches and nops between them) orders nothing here and is dropped.
            void findAllocBarriers()
            {
                using Op = ir::OpKind;
                bool after_alloc = false;
                for (const auto& block : prog_.blocks)
                {
                    for (const auto& ins : block.insts)
                    {
                        if (ins.op == Op::s_sendmsg)
                        {
                            after_alloc = (static_cast<uint32_t>(ins.simm) & 0xFu) == ir::sendmsg::gs_alloc_req;
                            continue;
                        }
                        if (!after_alloc)
                        {
                            continue;
                        }
                        switch (ins.op)
                        {
                        case Op::nop:
                        case Op::wait_vscnt:
                        case Op::branch:
                        case Op::cbranch_scc0:
                        case Op::cbranch_scc1:
                        case Op::cbranch_vccz:
                        case Op::cbranch_vccnz:
                        case Op::cbranch_execz:
                        case Op::cbranch_execnz: break;
                        case Op::barrier:
                            alloc_barriers_.insert(ins.source_offset);
                            after_alloc = false;
                            break;
                        default: after_alloc = false; break;
                        }
                    }
                }
            }
            uint32_t lds_dwords_{0};
            uint32_t lds_var_{0};

            uint32_t ty_void_{0};
            uint32_t ty_fn_void_{0};
            uint32_t ty_bool_{0};
            uint32_t ty_u32_{0};
            uint32_t ty_i32_{0};
            uint32_t ty_f32_{0};
            uint32_t ty_vec2_f32_{0};
            uint32_t ty_f16_{0};
            uint32_t ty_v2f16_{0};
            uint32_t ty_vec4_f32_{0};
            uint32_t ty_uvec2_{0};
            uint32_t ty_uvec3_{0};
            uint32_t ty_uvec4_{0};
            uint32_t ty_u32_pair_{0};
            uint32_t ty_rt_arr_u32_{0};
            uint32_t ty_in_struct_{0};
            uint32_t ty_out_struct_{0};
            uint32_t ty_coherent_in_struct_{0};
            uint32_t ty_coherent_out_struct_{0};
            bool has_device_coherence_{false};
            std::set<uint32_t> coherent_bindings_{};
            uint32_t ty_arr_u32_4_{0};
            uint32_t ty_pc_struct_{0};
            uint32_t ty_arr_lds_{0};
            uint32_t ty_ptr_sb_in_{0};
            uint32_t ty_ptr_sb_out_{0};
            uint32_t ty_ptr_sb_u32_{0};
            uint32_t ty_ptr_pc_struct_{0};
            uint32_t ty_ptr_pc_u32_{0};
            uint32_t ty_ptr_in_uvec3_{0};
            uint32_t ty_ptr_wg_arr_{0};
            uint32_t ty_ptr_wg_u32_{0};
            uint32_t ty_ptr_fn_u32_{0};
            uint32_t ty_ptr_fn_bool_{0};

            uint32_t const_true_{0};
            uint32_t const_false_{0};
            std::unordered_map<uint32_t, uint32_t> u32_consts_{};
            std::unordered_map<uint32_t, uint32_t> i32_consts_{};
            std::unordered_map<uint32_t, uint32_t> f32_consts_{};
            std::unordered_map<uint32_t, uint32_t> f16_consts_{};

            uint32_t num_vgprs_{0};
            uint32_t num_sgprs_{0};
            std::vector<uint32_t> v_regs_{};
            std::vector<uint32_t> s_regs_{};
            std::vector<uint32_t> s_mask_{};
            uint32_t vcc_var_{0};
            uint32_t exec_var_{0};
            uint32_t scc_var_{0};
            uint32_t m0_var_{0};
            uint32_t pc_var_{0};
            uint32_t running_var_{0};
            std::optional<cfg::StructuredProgram> structured_{};
            std::string cfg_fallback_{};
            uint32_t selector_var_{0};
            uint32_t pending_var_{0};

            bool texel_write_masked_{false};
            bool derivatives_enabled_{false};
            std::set<std::string> extensions_{};

            // Raw global addresses (PhysicalStorageBuffer64), set up on first use.
            bool uses_bda_{false};
            size_t addressing_model_word_{0};
            uint32_t ty_u64_{0};
            uint32_t ty_f64_{0};
            uint32_t two_over_pi_var_{0};
            uint32_t translate_fn_{0};
            size_t translate_control_word_{0};
            uint32_t translate_calls_{0};
            uint32_t bvh_fn_{0};
            size_t bvh_control_word_{0}; // FunctionControl word of bvh_intersect in extra_functions_
            uint32_t bvh_calls_{0};
            uint32_t typed_decode_fn_{0};
            uint32_t typed_encode_fn_{0};
            uint32_t typed_encode_ret_{0};
            std::vector<uint32_t> extra_functions_{}; // functions after main
            std::vector<size_t> helper_control_words_{}; // FunctionControl word of each typed helper in extra_functions_
            uint32_t helper_calls_{0};
            static constexpr uint32_t kHelperCallsNotInlined = 24;
            // bvh_intersect is a few thousand instructions; more than one inlined copy only grows the module.
            static constexpr uint32_t kBvhCallsNotInlined = 2;
            static constexpr uint32_t kTranslateCallsNotInlined = 128;
            std::unordered_map<uint64_t, uint32_t> u64_consts_{};
            // Storage-buffer variables aliasing a binding with another element type (64-bit and float atomics).
            std::map<std::pair<uint32_t, uint32_t>, uint32_t> buffer_views_{};

            // Graphics interface (0 = not declared)
            std::vector<uint32_t> gfx_interface_{};
            std::map<uint64_t, uint32_t> gfx_array_types_{};
            uint32_t gfx_subgroup_lane_var_{0};
            uint32_t gfx_vertex_index_var_{0};
            uint32_t gfx_instance_index_var_{0};
            uint32_t gfx_base_vertex_var_{0};
            uint32_t gfx_base_instance_var_{0};
            std::vector<uint32_t> gfx_attr_in_vars_{};
            uint32_t gfx_frag_coord_var_{0};
            std::array<uint32_t, 7> gfx_bary_vars_{};
            uint32_t gfx_front_facing_var_{0};
            uint32_t gfx_helper_var_{0};
            uint32_t gfx_sample_mask_in_var_{0};
            uint32_t gfx_sample_id_var_{0};
            std::array<std::array<uint32_t, 2>, GraphicsEmitConfig::kMaxParams> gfx_ps_attr_vars_{};
            std::array<uint32_t, 8> gfx_mrt_vars_{};
            uint32_t gfx_frag_depth_var_{0};
            uint32_t gfx_stencil_var_{0};
            uint32_t gfx_sample_mask_out_var_{0};
            uint32_t gfx_position_var_{0};
            uint32_t gfx_clip_var_{0};
            uint32_t gfx_cull_var_{0};
            uint32_t gfx_clip_mask_{0};
            uint32_t gfx_cull_mask_{0};
            std::array<std::array<uint32_t, 2>, GraphicsEmitConfig::kMaxParams> gfx_param_vars_{};
            uint32_t gfx_local_index_var_{0};
            uint32_t gfx_prim_indices_var_{0};
            uint32_t gfx_cull_prim_var_{0};
            uint32_t gfx_prim_id_var_{0};
            uint32_t gfx_invocation_id_var_{0};
            std::array<uint32_t, GraphicsEmitConfig::kMaxParams> gfx_esgs_vars_{};
            std::vector<uint32_t> gfx_gs_out_vars_{};
            uint32_t ring_var_{0};     // ES: its ESGS item; GS: its GSVS ring slice (Private u32 arrays)
            uint32_t ring_dwords_{0};
            uint32_t gs_count_var_{0}; // GS: vertices emitted
            uint32_t gs_cut_var_{0};   // GS: bit i = strip ends after vertex i
            uint32_t ps_alive_var_{0};

            // Program code words [code_base_words_, code_base_words_ + code_words_) exposed as a Private constant
            // array for s_getpc_b64-relative constant tables.
            static constexpr uint32_t kCodeAddrHi = 0xC0DE0000u;
            static constexpr uint32_t kMaxCompositeWords = 65532u;
            uint32_t code_var_{0};
            uint32_t code_words_{0};
            uint32_t code_base_words_{0};

            // Dual-bank wave64: the selected bank, the other bank's registers, and per instruction the prefix and
            // the cross-bank copies (SGPR, source bank) to emit after both passes.
            struct BankRegisters
            {
                std::vector<uint32_t> v{};
                std::vector<uint32_t> pending_vgpr_orig{};
                std::vector<uint16_t> pending_vgpr_list{};
                std::vector<uint32_t> s{};
                std::vector<uint32_t> smask{};
                uint32_t vcc{0};
                uint32_t exec{0};
                uint32_t scc{0};
                uint32_t m0{0};
            };
            std::vector<uint32_t> pending_vgpr_orig_{};
            std::vector<uint16_t> pending_vgpr_list_{};
            bool defer_vgpr_writes_{false};
            bool dual_{false};
            bool half_wave_{false}; // wave64 compute run as half waves on 32-wide subgroups (wave64LaneLocal)
            uint32_t thread_blockers_{0}; // lane_blocker bits: why lanes cannot each run alone
            // Compute program whose lanes cannot observe each other (laneBlockers): every invocation is a lane alone
            // in its wave, masks are its one bit and "any lane" is that bit, so nothing needs subgroups.
            bool thread_{false};
            std::unordered_set<const ir::Instruction*> exec_true_{}; // findExecTrue
            std::unordered_set<const ir::Instruction*> reduction_steps_{}; // findWaveReductions
            bool exec_known_{false};  // the instruction being emitted runs with EXEC set
            bool exec_stored_{false}; // it stored EXEC
            uint32_t bank_{0};
            BankRegisters other_{};
            bool in_bank_pass_{false};
            std::vector<uint32_t> bank_prefix_{};
            std::vector<std::pair<uint32_t, uint32_t>> bank_merges_{};
            bool merge_scc_{false};
            uint32_t dual_lane_var_{0};
            std::vector<bool> lane_sgprs_{}; // findLaneVaryingSgprs
            std::vector<bool> mask_read_sgprs_{}; // findMaskReadSgprs
            bool lane_scc_{false};
            uint32_t dual_wave_var_{0};
            // DPP source override for the instruction currently being emitted.
            const ir::ValueRef* dpp_src_ref_{nullptr};
            uint32_t dpp_src_val_{0};
            uint32_t dpp_write_en_{0};
            // Pure SGPR spill VGPRs and non-pure v_writelane / v_readlane scalar shadows (!dual_ only).
            std::vector<uint8_t> pure_spill_vgpr_{};
            std::unordered_map<uint32_t, uint32_t> pure_spill_vars_{};
            std::unordered_map<uint32_t, LaneShadow> lane_shadows_{};
            std::vector<std::vector<std::pair<uint32_t, LaneShadow>>> vgpr_shadows_{};
            std::vector<uint32_t> shadowed_vgprs_{};
        };
    } // namespace

    std::optional<std::vector<uint32_t>> emitSpirv(const ir::Program& prog,
                                                    const CompileOptions& opts,
                                                    std::string* error,
                                                    const ResourcePlan* resources,
                                                    EmitInfo* info)
    {
        // Waterfall loops that run once under the identity lowering lose their back edge (single_trip_branches).
        std::optional<ir::Program> single_trip;
        if (resources != nullptr && !resources->single_trip_branches.empty())
        {
            single_trip = prog;
            const auto& latches = resources->single_trip_branches;
            for (auto& bb : single_trip->blocks)
            {
                if (!bb.insts.empty() && bb.insts.back().op == ir::OpKind::cbranch_execnz &&
                    std::find(latches.begin(), latches.end(), bb.insts.back().source_offset) != latches.end())
                {
                    bb.insts.pop_back();
                    bb.branch_target_block.reset();
                }
            }
        }
        SpirvEmitter emitter(single_trip ? *single_trip : prog, opts, resources);
        std::vector<uint32_t> words;
        if (!emitter.build(words, error))
        {
            return std::nullopt;
        }
        if ((!prog.has_branches || emitter.structured()) && ssaPromotionEnabled())
        {
            auto promoted = promoteFunctionVariables(words, error);
            if (!promoted)
            {
                return std::nullopt;
            }
            words = std::move(*promoted);
        }
        if (info != nullptr)
        {
            info->dispatch_blocks = emitter.dispatchBlocks();
            info->form = !prog.has_branches  ? CfgForm::linear
                         : emitter.structured() ? CfgForm::structured
                                                : CfgForm::dispatch_loop;
            info->cfg_fallback = emitter.cfgFallbackReason();
            info->subgroup_size = emitter.subgroupSize();
            info->local_size = emitter.localSize();
            info->dual_bank = emitter.dualBank();
            info->half_wave = emitter.halfWave();
            info->thread_blockers = emitter.threadBlockers();
            info->per_thread = emitter.perThread();
        }
        return words;
    }
} // namespace ame::shader
