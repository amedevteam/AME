#include "shader/spirv_module.hpp"

#include "common/config.hpp"

#include <spirv/unified1/GLSL.std.450.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace ame::shader
{
    namespace
    {
        // SPIR-V 1.5 binary constants (Khronos SPIR-V specification)
        constexpr uint32_t kSpvMagic = 0x07230203u;
        constexpr uint32_t kSpvVersion15 = 0x00010500u;
    } // namespace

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

    void pushInst(std::vector<uint32_t>& out, uint32_t opcode, std::initializer_list<uint32_t> operands)
    {
        out.push_back((static_cast<uint32_t>(1u + operands.size()) << 16) | opcode);
        out.insert(out.end(), operands.begin(), operands.end());
    }

    void pushInst(std::vector<uint32_t>& out, uint32_t opcode, const std::vector<uint32_t>& operands)
    {
        out.push_back((static_cast<uint32_t>(1u + operands.size()) << 16) | opcode);
        out.insert(out.end(), operands.begin(), operands.end());
    }

    uint32_t SpirvModule::emitLoad(uint32_t ty, uint32_t ptr)
    {
        const uint32_t id = allocId();
        pushInst(body_, spv::OpLoad, {ty, id, ptr});
        return id;
    }

    void SpirvModule::emitStore(uint32_t ptr, uint32_t val) { pushInst(body_, spv::OpStore, {ptr, val}); }

    uint32_t SpirvModule::constU32(uint32_t v)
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

    uint32_t SpirvModule::constF32(float f)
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

    void SpirvModule::emitName(uint32_t id, std::string_view name)
    {
        std::vector<uint32_t> tmp;
        tmp.push_back(id);
        pushString(tmp, name);
        const uint32_t wc = static_cast<uint32_t>(1 + tmp.size());
        debug_names_.push_back((wc << 16) | spv::OpName);
        debug_names_.insert(debug_names_.end(), tmp.begin(), tmp.end());
    }

    void SpirvModule::emitMemberName(uint32_t struct_id, uint32_t member, std::string_view name)
    {
        std::vector<uint32_t> tmp;
        tmp.push_back(struct_id);
        tmp.push_back(member);
        pushString(tmp, name);
        const uint32_t wc = static_cast<uint32_t>(1 + tmp.size());
        debug_names_.push_back((wc << 16) | spv::OpMemberName);
        debug_names_.insert(debug_names_.end(), tmp.begin(), tmp.end());
    }

    uint32_t SpirvModule::typeImage(uint32_t sampled_ty, uint32_t dim, bool arrayed, bool ms, uint32_t sampled, uint32_t fmt)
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

    uint32_t SpirvModule::typeSampledImage(uint32_t image_ty)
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
    uint32_t SpirvModule::typePtr(uint32_t storage, uint32_t pointee)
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

    void SpirvModule::emitCommonVectorTypes()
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

    void SpirvModule::findCoherentBindings()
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

    uint32_t SpirvModule::coherentSsboStruct(bool read_only)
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

    // DescriptorSet and Binding of the variable of plan binding `binding`: set 0 at the binding, or the bindless
    // array of its kind.
    void SpirvModule::decorateDescriptor(uint32_t var, uint32_t binding, ResourceKind kind, bool is_array)
    {
        const uint32_t desc_set =
            is_array ? (kind == ResourceKind::sampler ? bindless_layout::kSamplerSet : bindless_layout::kResourceSet)
                     : 0u;
        const uint32_t desc_binding = is_array ? bindless_layout::bindingForKind(kind) : binding;
        pushInst(annotations_, spv::OpDecorate, {var, spv::DecorationDescriptorSet, desc_set});
        pushInst(annotations_, spv::OpDecorate, {var, spv::DecorationBinding, desc_binding});
    }

    // Declares the per-binding descriptor type (OpTypeImage / OpTypeSampler / SSBO block, optionally as a
    // bindless runtime array) and its module-scope variable.
    void SpirvModule::emitDescriptorVariables()
    {
        for (const auto& b : plan_.bindings)
        {
            const uint32_t var_id = binding_vars_[b.binding];
            DescriptorInfo di{};
            di.kind = b.kind;
            di.is_array = b.is_array;
            di.stype = b.stype;
            di.atomic64 = b.atomic64;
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
                uint32_t sampled_ty = scalarTypeOf(b.stype);
                if (storage_img && b.atomic64)
                {
                    requireCap(spv::CapabilityInt64ImageEXT);
                    extensions_.insert("SPV_EXT_shader_image_int64");
                    fmt = spv::ImageFormatR64ui;
                    sampled_ty = u64Type();
                }
                else if (storage_img && b.atomic_image)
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
                di.elem_type = typeImage(sampled_ty, di.shape.spv_dim, di.shape.arrayed, di.shape.ms,
                                          storage_img ? 2u : 1u, fmt);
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
            decorateDescriptor(var_id, b.binding, b.kind, b.is_array);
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

    uint32_t SpirvModule::emitUnop(uint16_t op, uint32_t ty, uint32_t a)
    {
        const uint32_t id = allocId();
        pushInst(body_, op, {ty, id, a});
        return id;
    }

    uint32_t SpirvModule::emitBinop(uint16_t op, uint32_t ty, uint32_t a, uint32_t b)
    {
        if (op == spv::OpLogicalAnd && (a == const_true_ || b == const_true_))
        {
            return (a == const_true_) ? b : a;
        }
        const uint32_t id = allocId();
        pushInst(body_, op, {ty, id, a, b});
        return id;
    }

    uint32_t SpirvModule::emitSelect(uint32_t ty, uint32_t cond, uint32_t t_val, uint32_t f_val)
    {
        if (cond == const_true_)
        {
            return t_val;
        }
        const uint32_t id = allocId();
        pushInst(body_, spv::OpSelect, {ty, id, cond, t_val, f_val});
        return id;
    }

    uint32_t SpirvModule::emitGlsl1(uint32_t glsl_op, uint32_t ty, uint32_t a)
    {
        const uint32_t id = allocId();
        pushInst(body_, spv::OpExtInst, {ty, id, glsl_ext_, glsl_op, a});
        return id;
    }

    uint32_t SpirvModule::emitGlsl2(uint32_t glsl_op, uint32_t ty, uint32_t a, uint32_t b)
    {
        const uint32_t id = allocId();
        pushInst(body_, spv::OpExtInst, {ty, id, glsl_ext_, glsl_op, a, b});
        return id;
    }

    uint32_t SpirvModule::emitGlsl3(uint32_t glsl_op, uint32_t ty, uint32_t a, uint32_t b, uint32_t c)
    {
        const uint32_t id = allocId();
        pushInst(body_, spv::OpExtInst, {ty, id, glsl_ext_, glsl_op, a, b, c});
        return id;
    }

    // Index of the 1 << `shift` byte element holding `byte_addr`, as OpBitFieldUExtract(a, shift, 32 - shift)
    // rather than a >> shift. RADV lowers an access to element i of a uint[] / uvec2[] array to byte offset
    // i << shift, and nir_opt_algebraic rewrites ishl(ushr(a, 2), 2) when is_unsigned_multiple_of_4(a)
    // holds, a query that walks a's whole phi/bcsel web at every site. On the NVIDIA form of
    // RTShadowTrace32TemporalHQ_OneOver2RPP (b1ff265b9d060f84, drm-shim RADV, 2026-11-30) that query and the
    // one alignDown() avoids took 57-77% of compile time; rewriting both cut it from 81.5 s to 31.1 s for
    // +0.8% ISA. Do not turn this back into a shift.
    uint32_t SpirvModule::elemIndex(uint32_t byte_addr, uint32_t shift)
    {
        const uint32_t id = allocId();
        pushInst(body_, spv::OpBitFieldUExtract, {ty_u32_, id, byte_addr, constU32(shift), constU32(32u - shift)});
        return id;
    }

    // The runtime's user-data dwords, read as the SGPRs' initial values (ResourcePlan::userData):
    // PushConstant UserData { uint data[n]; } at byte offset 4 * user_data_offset_dwords.
    void SpirvModule::declareUserDataBlock()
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

    uint32_t SpirvModule::bindlessIndirVar(bool is_sampler) const
    {
        const auto* b = is_sampler ? plan_.bindlessSamplerIndir() : plan_.bindlessResourceIndir();
        if (b == nullptr)
        {
            return 0u;
        }
        const auto it = descriptors_.find(b->binding);
        return it != descriptors_.end() ? it->second.var : 0u;
    }

    void SpirvModule::decorateNonUniform(uint32_t id)
    {
        requireCap(spv::CapabilityShaderNonUniform);
        pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationNonUniform});
    }

    void SpirvModule::requireNonUniformCap(ResourceKind k)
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

    uint32_t SpirvModule::bufPtr(const BufRef& b, uint32_t dword_idx)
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

    uint32_t SpirvModule::bufferView(uint32_t binding, uint32_t elem_ty, uint32_t elem_bytes)
    {
        const auto key = std::make_pair(binding, elem_ty);
        if (const auto it = buffer_views_.find(key); it != buffer_views_.end())
        {
            return it->second;
        }
        const auto d = descriptors_.find(binding);
        if (d == descriptors_.end() || d->second.storage != spv::StorageClassStorageBuffer)
        {
            return 0u;
        }
        const uint32_t arr = allocId();
        const uint32_t st = allocId();
        const uint32_t var = allocId();
        pushInst(types_consts_, spv::OpTypeRuntimeArray, {arr, elem_ty});
        pushInst(types_consts_, spv::OpTypeStruct, {st, arr});
        uint32_t var_ty = st;
        if (d->second.is_array)
        {
            var_ty = allocId();
            pushInst(types_consts_, spv::OpTypeRuntimeArray, {var_ty, st});
        }
        pushInst(types_consts_, spv::OpVariable, {typePtr(spv::StorageClassStorageBuffer, var_ty), var,
                                                   spv::StorageClassStorageBuffer});
        pushInst(annotations_, spv::OpDecorate, {arr, spv::DecorationArrayStride, elem_bytes});
        pushInst(annotations_, spv::OpMemberDecorate, {st, 0u, spv::DecorationOffset, 0u});
        if (coherent_bindings_.contains(binding))
        {
            pushInst(annotations_, spv::OpMemberDecorate, {st, 0u, spv::DecorationCoherent});
        }
        pushInst(annotations_, spv::OpDecorate, {st, spv::DecorationBlock});
        decorateDescriptor(var, binding, d->second.kind, d->second.is_array);
        addEntryInterface(var);
        buffer_views_.emplace(key, var);
        return var;
    }

    uint32_t SpirvModule::u64Type()
    {
        if (ty_u64_ == 0u)
        {
            requireCap(spv::CapabilityInt64);
            ty_u64_ = allocId();
            pushInst(types_consts_, spv::OpTypeInt, {ty_u64_, 64u, 0u});
        }
        return ty_u64_;
    }

    uint32_t SpirvModule::f64Type()
    {
        if (ty_f64_ == 0u)
        {
            requireCap(spv::CapabilityFloat64);
            ty_f64_ = allocId();
            pushInst(types_consts_, spv::OpTypeFloat, {ty_f64_, 64u});
        }
        return ty_f64_;
    }

    uint32_t SpirvModule::constU64(uint64_t v)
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
    uint32_t SpirvModule::constUint(uint32_t ty, uint64_t v)
    {
        return (ty == ty_u32_) ? constU32(static_cast<uint32_t>(v)) : constU64(v);
    }

    uint32_t SpirvModule::makeU64(uint32_t lo, uint32_t hi)
    {
        const uint32_t vec = allocId();
        pushInst(body_, spv::OpCompositeConstruct, {ty_uvec2_, vec, lo, hi});
        return emitUnop(spv::OpBitcast, u64Type(), vec);
    }

    std::pair<uint32_t, uint32_t> SpirvModule::splitU64(uint32_t v)
    {
        const uint32_t vec = emitUnop(spv::OpBitcast, ty_uvec2_, v);
        return {extract(ty_u32_, vec, 0u), extract(ty_u32_, vec, 1u)};
    }

    // Adds a module-scope variable declared after OpEntryPoint to its interface list (SPIR-V 1.4+).
    void SpirvModule::addEntryInterface(uint32_t var)
    {
        const uint32_t wc = entry_sec_[0] >> 16;
        entry_sec_.insert(entry_sec_.begin() + wc, var);
        entry_sec_[0] = ((wc + 1u) << 16) | (entry_sec_[0] & 0xFFFFu);
    }

    // u32 word `idx` of the address table.
    uint32_t SpirvModule::addressTableWord(uint32_t table_var, uint32_t idx)
    {
        return emitLoad(ty_u32_, access(ty_ptr_sb_u32_, table_var, {constU32(0u), idx}));
    }

    // translate_guest_address(u64 va, u64 bytes) -> u64 device address, 0 unless one table entry covers all of
    // [va, va + bytes): a binary search over the address table (address_table_layout), emitted once as its
    // own function. Callers add offsets within `bytes` to the result, and the entry after this one need not
    // follow it on the device (an access running past the end of a buffer reads mapped memory on the
    // console, here it would fault): a span that misses as a whole goes dword by dword
    // (emitTranslateGuestDword).
    uint32_t SpirvModule::emitTranslateGuestAddress(uint32_t va, uint32_t bytes)
    {
        if (translate_fn_ == 0u)
        {
            uses_bda_ = true;
            requireCap(spv::CapabilityPhysicalStorageBufferAddresses);
            const bool count_misses = ame::config().shader.address_misses;
            translate_fn_ = emitAddressLookup(plan_.addressTable()->binding, "translate_guest_address", count_misses,
                                              true, &translate_control_word_);
        }
        ++translate_calls_;
        const uint32_t id = allocId();
        pushInst(body_, spv::OpFunctionCall, {u64Type(), id, translate_fn_, va, constU64(std::max(bytes, 1u))});
        return id;
    }

    // The lookup function over a table binding in address_table_layout (translate_guest_address above), with the
    // miss log when `count_misses`; `control_word` gets the index of its function control word in extra_functions_.
    // `cached`: the invocation remembers the last two entries that held an address and tries them before the search.
    // With the title's 8-10K ranges the search is about 13 dependent table loads, and code reads a few structures
    // over and over (a ray query's any-hit code alternates between the TLAS and BLAS shadow tables per candidate).
    // A table does not change during a dispatch and its entries are disjoint, so a cached entry that holds the
    // span is the one the search finds.
    uint32_t SpirvModule::emitAddressLookup(uint32_t binding, const char* name, bool count_misses, bool cached,
                                            size_t* control_word)
    {
        const uint32_t u64 = u64Type();
        if (lookup_fn_ty_ == 0u)
        {
            lookup_fn_ty_ = allocId();
            pushInst(types_consts_, spv::OpTypeFunction, {lookup_fn_ty_, u64, u64, u64});
        }
        const uint32_t fn_ty = lookup_fn_ty_;
        const uint32_t table = descriptors_.at(binding).var;
        const uint32_t fn_id = allocId();
        emitName(fn_id, name);

        std::vector<uint32_t> main_body;
        std::swap(main_body, body_);
        const uint32_t addr = allocId();
        pushInst(body_, spv::OpFunction, {u64, fn_id, spv::FunctionControlMaskNone, fn_ty});
        size_t control = body_.size() - 2u;
        const uint32_t span = allocId();
        pushInst(body_, spv::OpFunctionParameter, {u64, addr});
        pushInst(body_, spv::OpFunctionParameter, {u64, span});
        pushInst(body_, spv::OpLabel, {allocId()});
        const uint32_t lo_var = allocId();
        const uint32_t hi_var = allocId();
        pushInst(body_, spv::OpVariable, {ty_ptr_fn_u32_, lo_var, spv::StorageClassFunction});
        pushInst(body_, spv::OpVariable, {ty_ptr_fn_u32_, hi_var, spv::StorageClassFunction});
        const uint32_t probe_var = count_misses ? allocId() : 0u;
        if (count_misses)
        {
            pushInst(body_, spv::OpVariable, {ty_ptr_fn_u32_, probe_var, spv::StorageClassFunction});
        }
        // The span's end; an address within it of 2^64 (a null pointer minus a little, sign-extended) wraps, and
        // then no entry holds it.
        const uint32_t span_end = emitBinop(spv::OpIAdd, u64, addr, span);
        const uint32_t no_wrap = emitBinop(spv::OpULessThanEqual, ty_bool_, addr, span_end);
        using namespace address_table_layout;
        auto qword = [&](uint32_t entry, uint32_t field) {
            const uint32_t w = emitBinop(spv::OpIAdd, ty_u32_,
                                          emitBinop(spv::OpIMul, ty_u32_, entry, constU32(kEntryWords)),
                                          constU32(kHeaderWords + 2u * field));
            return makeU64(addressTableWord(table, w),
                            addressTableWord(table, emitBinop(spv::OpIAdd, ty_u32_, w, constU32(1u))));
        };
        uint32_t cache[2] = {0u, 0u};
        uint32_t cached_idx[2] = {0u, 0u};
        if (cached)
        {
            for (uint32_t k = 0; k < 2u; ++k)
            {
                cache[k] = allocId();
                declarePrivateZeroed(cache[k], ty_u32_, k == 0u ? "address_cache_mru" : "address_cache_lru");
                addEntryInterface(cache[k]);
            }
        }
        if (cached)
        {
            // Entry 0 stands in before anything was cached: it is always readable, and a real entry if it holds
            // the span.
            uint32_t hit[2] = {0u, 0u};
            for (uint32_t k = 0; k < 2u; ++k)
            {
                cached_idx[k] = emitLoad(ty_u32_, cache[k]);
                hit[k] = emitBinop(spv::OpLogicalAnd, ty_bool_,
                                   emitBinop(spv::OpULessThanEqual, ty_bool_, qword(cached_idx[k], 0u), addr),
                                   emitBinop(spv::OpULessThanEqual, ty_bool_, span_end, qword(cached_idx[k], 1u)));
            }
            // A hit starts the search with lo == hi == the entry + 1: it ends at once with that entry.
            const uint32_t any_hit = emitBinop(spv::OpLogicalOr, ty_bool_, hit[0], hit[1]);
            const uint32_t start = emitSelect(
                ty_u32_, any_hit,
                emitBinop(spv::OpIAdd, ty_u32_, emitSelect(ty_u32_, hit[0], cached_idx[0], cached_idx[1]), constU32(1u)),
                constU32(0u));
            emitStore(lo_var, start);
            emitStore(hi_var, emitSelect(ty_u32_, any_hit, start, addressTableWord(table, constU32(0u))));
        }
        else
        {
            emitStore(lo_var, constU32(0u));
            emitStore(hi_var, addressTableWord(table, constU32(0u)));
        }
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
        const uint32_t inside =
            emitBinop(spv::OpLogicalAnd, ty_bool_, emitBinop(spv::OpLogicalAnd, ty_bool_, any, no_wrap),
                      emitBinop(spv::OpULessThanEqual, ty_bool_, span_end, qword(idx, 1u)));
        const uint32_t result = emitSelect(u64, inside, emitBinop(spv::OpIAdd, u64, addr, qword(idx, 2u)),
                                            constU64(0u));
        if (cached)
        {
            const uint32_t moved = emitBinop(spv::OpLogicalAnd, ty_bool_, inside,
                                             emitBinop(spv::OpINotEqual, ty_bool_, idx, cached_idx[0]));
            emitStore(cache[0], emitSelect(ty_u32_, inside, idx, cached_idx[0]));
            emitStore(cache[1], emitSelect(ty_u32_, moved, cached_idx[0], cached_idx[1]));
        }
        if (count_misses)
        {
            // A miss counts itself in the log the table points at, in total and in its program's bucket. Only
            // its first dword decides: a span across entries goes dword by dword next, and those lookups count
            // the dwords outside every entry.
            const uint32_t log = makeU64(addressTableWord(table, constU32(2u)), addressTableWord(table, constU32(3u)));
            const uint32_t first_inside =
                emitBinop(spv::OpLogicalAnd, ty_bool_, any,
                          emitBinop(spv::OpULessThanEqual, ty_bool_, emitBinop(spv::OpIAdd, u64, addr, constU64(4u)),
                                    qword(idx, 1u)));
            const uint32_t miss = emitBinop(
                spv::OpLogicalAnd, ty_bool_, emitUnop(spv::OpLogicalNot, ty_bool_, first_inside),
                emitBinop(spv::OpLogicalAnd, ty_bool_, emitBinop(spv::OpINotEqual, ty_bool_, addr, constU64(0u)),
                          emitBinop(spv::OpINotEqual, ty_bool_, log, constU64(0u))));
            const uint32_t ptr_ty = typePtr(spv::StorageClassPhysicalStorageBuffer, ty_u32_);
            auto word_at = [&](uint32_t base, uint32_t byte_offset) {
                return emitUnop(spv::OpConvertUToPtr, ptr_ty,
                                emitBinop(spv::OpIAdd, u64, base, byte_offset));
            };
            auto count = [&](uint32_t ptr) {
                pushInst(body_, spv::OpAtomicIAdd,
                         {ty_u32_, allocId(), ptr, constU32(spv::ScopeDevice), constU32(0u), constU32(1u)});
            };
            auto store = [&](uint32_t ptr, uint32_t value) {
                pushInst(body_, spv::OpStore, {ptr, value, spv::MemoryAccessAlignedMask, 4u});
            };
            const uint64_t tag = opts_.program_tag;
            const uint32_t key = missKey(tag);
            const uint32_t then_lbl = allocId();
            const uint32_t merge_lbl = allocId();
            pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
            pushInst(body_, spv::OpBranchConditional, {miss, then_lbl, merge_lbl});
            pushInst(body_, spv::OpLabel, {then_lbl});
            const uint32_t null_base = emitBinop(spv::OpULessThan, ty_bool_, addr, constU64(0x10000u));
            count(word_at(log, emitSelect(u64, null_base, constU64(4u), constU64(0u))));
            emitStore(probe_var, constU32(0u));
            // Probe for the bucket; probe_var ends at kMissProbes + 1 once one is taken.
            const uint32_t loop_header = allocId();
            const uint32_t loop_body = allocId();
            const uint32_t loop_cont = allocId();
            const uint32_t loop_merge = allocId();
            pushInst(body_, spv::OpBranch, {loop_header});
            pushInst(body_, spv::OpLabel, {loop_header});
            const uint32_t probe = emitLoad(ty_u32_, probe_var);
            const uint32_t probing = emitBinop(spv::OpULessThan, ty_bool_, probe, constU32(kMissProbes));
            pushInst(body_, spv::OpLoopMerge, {loop_merge, loop_cont, 0u});
            pushInst(body_, spv::OpBranchConditional, {probing, loop_body, loop_merge});
            pushInst(body_, spv::OpLabel, {loop_body});
            const uint32_t index =
                emitBinop(spv::OpBitwiseAnd, ty_u32_, emitBinop(spv::OpIAdd, ty_u32_, constU32(key), probe),
                          constU32(kMissPrograms - 1u));
            const uint32_t bucket = emitBinop(
                spv::OpIAdd, u64, log,
                emitBinop(spv::OpIAdd, u64, constU64(16u),
                          emitBinop(spv::OpIMul, u64, emitUnop(spv::OpUConvert, u64, index),
                                    constU64(sizeof(MissBucket)))));
            const uint32_t old = allocId();
            pushInst(body_, spv::OpAtomicCompareExchange,
                     {ty_u32_, old, word_at(bucket, constU64(offsetof(MissBucket, key))), constU32(spv::ScopeDevice),
                      constU32(0u), constU32(0u), constU32(key), constU32(0u)});
            const uint32_t mine =
                emitBinop(spv::OpLogicalOr, ty_bool_, emitBinop(spv::OpIEqual, ty_bool_, old, constU32(0u)),
                          emitBinop(spv::OpIEqual, ty_bool_, old, constU32(key)));
            const uint32_t claim_lbl = allocId();
            const uint32_t claim_merge = allocId();
            pushInst(body_, spv::OpSelectionMerge, {claim_merge, 0u});
            pushInst(body_, spv::OpBranchConditional, {mine, claim_lbl, claim_merge});
            pushInst(body_, spv::OpLabel, {claim_lbl});
            count(word_at(bucket, emitSelect(u64, null_base, constU64(offsetof(MissBucket, null_bases)),
                                             constU64(offsetof(MissBucket, misses)))));
            store(word_at(bucket, constU64(offsetof(MissBucket, program_lo))), constU32(static_cast<uint32_t>(tag)));
            store(word_at(bucket, constU64(offsetof(MissBucket, program_hi))),
                  constU32(static_cast<uint32_t>(tag >> 32)));
            const uint32_t sample_lbl = allocId();
            const uint32_t sample_merge = allocId();
            pushInst(body_, spv::OpSelectionMerge, {sample_merge, 0u});
            pushInst(body_, spv::OpBranchConditional, {null_base, sample_merge, sample_lbl});
            pushInst(body_, spv::OpLabel, {sample_lbl});
            store(word_at(bucket, constU64(offsetof(MissBucket, sample_lo))), emitUnop(spv::OpUConvert, ty_u32_, addr));
            store(word_at(bucket, constU64(offsetof(MissBucket, sample_hi))),
                  emitUnop(spv::OpUConvert, ty_u32_, emitBinop(spv::OpShiftRightLogical, u64, addr, constU64(32u))));
            pushInst(body_, spv::OpBranch, {sample_merge});
            pushInst(body_, spv::OpLabel, {sample_merge});
            pushInst(body_, spv::OpBranch, {claim_merge});
            pushInst(body_, spv::OpLabel, {claim_merge});
            emitStore(probe_var, emitSelect(ty_u32_, mine, constU32(kMissProbes + 1u),
                                            emitBinop(spv::OpIAdd, ty_u32_, probe, constU32(1u))));
            pushInst(body_, spv::OpBranch, {loop_cont});
            pushInst(body_, spv::OpLabel, {loop_cont});
            pushInst(body_, spv::OpBranch, {loop_header});
            pushInst(body_, spv::OpLabel, {loop_merge});
            const uint32_t lost = emitBinop(spv::OpIEqual, ty_bool_, emitLoad(ty_u32_, probe_var), constU32(kMissProbes));
            const uint32_t lost_lbl = allocId();
            const uint32_t lost_merge = allocId();
            pushInst(body_, spv::OpSelectionMerge, {lost_merge, 0u});
            pushInst(body_, spv::OpBranchConditional, {lost, lost_lbl, lost_merge});
            pushInst(body_, spv::OpLabel, {lost_lbl});
            count(word_at(log, constU64(8u)));
            pushInst(body_, spv::OpBranch, {lost_merge});
            pushInst(body_, spv::OpLabel, {lost_merge});
            pushInst(body_, spv::OpBranch, {merge_lbl});
            pushInst(body_, spv::OpLabel, {merge_lbl});
        }
        pushInst(body_, spv::OpReturnValue, {result});
        pushInst(body_, spv::OpFunctionEnd, {});
        control += extra_functions_.size();
        extra_functions_.insert(extra_functions_.end(), body_.begin(), body_.end());
        std::swap(main_body, body_);
        if (control_word != nullptr) *control_word = control;
        return fn_id;
    }

    // as_lookup(u64 tlas_va, u64 1) -> u64: the device address of the acceleration structure whose XDXR header the
    // guest keeps at `tlas_va`, through the plan's is_as_table binding (address_table_layout, the delta mapping the
    // header address to the acceleration structure); 0 when no entry holds it.
    uint32_t SpirvModule::emitAccelerationStructureAddress(uint32_t va)
    {
        if (as_lookup_fn_ == 0u)
        {
            as_lookup_fn_ = emitAddressLookup(plan_.asTable()->binding, "as_lookup", false, false, nullptr);
        }
        const uint32_t id = allocId();
        pushInst(body_, spv::OpFunctionCall, {u64Type(), id, as_lookup_fn_, va, constU64(1u)});
        return id;
    }

    // translate_guest_dword(u64 va) -> translate_guest_address(va, 4), as a function of its own that is never
    // inlined (but in mesh shaders, as translate_guest_address). It serves the slow path of multi-dword accesses
    // whose span missed the table as a whole: physical pages are entries of their own, so a span across the end of
    // one entry may continue in the next somewhere else on the device. Such spans are rare, and a call per dword
    // keeps their slow paths from adding a lookup loop each.
    uint32_t SpirvModule::emitTranslateGuestDword(uint32_t va)
    {
        const uint32_t u64 = u64Type();
        if (dword_fn_ == 0u)
        {
            const uint32_t fn_ty = allocId();
            pushInst(types_consts_, spv::OpTypeFunction, {fn_ty, u64, u64});
            dword_fn_ = allocId();
            emitName(dword_fn_, "translate_guest_dword");
            std::vector<uint32_t> main_body;
            std::swap(main_body, body_);
            pushInst(body_, spv::OpFunction, {u64, dword_fn_, spv::FunctionControlMaskNone, fn_ty});
            const size_t control_word = body_.size() - 2u;
            const uint32_t addr = allocId();
            pushInst(body_, spv::OpFunctionParameter, {u64, addr});
            pushInst(body_, spv::OpLabel, {allocId()});
            pushInst(body_, spv::OpReturnValue, {emitTranslateGuestAddress(addr, 4u)});
            pushInst(body_, spv::OpFunctionEnd, {});
            dword_control_word_ = control_word + extra_functions_.size();
            extra_functions_.insert(extra_functions_.end(), body_.begin(), body_.end());
            std::swap(main_body, body_);
        }
        const uint32_t id = allocId();
        pushInst(body_, spv::OpFunctionCall, {u64, id, dword_fn_, va});
        return id;
    }

    // The functions, verified on the Radeon with MODE.IEEE clear, as the title runs (rdna2_oracle
    // f32_nan_inf_semantics). NaN payloads and signs may differ from the hardware's where noted.
    // - min / max: the other operand of a NaN, signalling or not, and -0 below +0: NMin / NMax, one instruction
    //   inline (numbers order the zeros on the Radeon and the RTX). Two NaNs give a NaN (the hardware: src1).
    // - med3: min3 when an operand is NaN, the middle value otherwise.
    // - fract: below 1 (Fract of a tiny negative number rounds to 1); a NaN comes back unchanged, an infinity as -NaN.
    // - cvt_flr / cvt_rpi: NaN becomes INT_MAX, or INT_MIN with the sign set; rpi rounds x + 0.5 down exactly (the f32
    //   sum rounds 8388609.5 to even). Out-of-range numbers saturate in OpConvertFToS on both drivers.
    // - mul_legacy / fma_legacy: a zero factor makes the product +0, even against an infinity or NaN (so fma_legacy
    //   gives c + 0); otherwise fma_legacy returns a NaN operand unchanged, the first in operand order, where NVIDIA
    //   would give its own 0x7FFFFFFF. mul_legacy leaves NaNs to the multiply: their payload and sign are the
    //   driver's (NVIDIA 0x7FFFFFFF; RADV may commute the operands), which the title does not rely on, and selecting
    //   the operand cost a sixth of the RTX code of heavy kernels. fma_legacy is fused (GFX10.3 has no unfused
    //   v_mad_legacy / v_mac_legacy).
    // The drivers inline them; a call is no larger than the instruction it replaces.
    uint32_t SpirvModule::emitRdnaF32(RdnaF32 op, std::initializer_list<uint32_t> args)
    {
        static constexpr const char* kNames[] = {"rdna_min_f32",         "rdna_max_f32",         "rdna_med3_f32",
                                                  "rdna_fract_f32",       "rdna_cvt_flr_i32_f32", "rdna_cvt_rpi_i32_f32",
                                                  "rdna_mul_legacy_f32",  "rdna_fma_legacy_f32"};
        if (op == RdnaF32::min || op == RdnaF32::max)
        {
            return emitGlsl2(op == RdnaF32::max ? GLSLstd450NMax : GLSLstd450NMin, ty_f32_, *args.begin(), *(args.begin() + 1));
        }
        const bool to_int = op == RdnaF32::cvt_flr_i32 || op == RdnaF32::cvt_rpi_i32;
        const uint32_t ret = to_int ? ty_u32_ : ty_f32_;
        uint32_t& fn = rdna_f32_fns_[static_cast<size_t>(op)];
        if (fn == 0u)
        {
            std::vector<uint32_t> p;
            std::vector<uint32_t> saved;
            fn = beginHelperFunction(kNames[static_cast<size_t>(op)], ret, static_cast<uint32_t>(args.size()), p, saved,
                                     ty_f32_);
            auto is_nan = [&](uint32_t f) { return emitUnop(spv::OpIsNan, ty_bool_, f); };
            uint32_t r = 0;
            switch (op)
            {
            case RdnaF32::min:
            case RdnaF32::max:
                break;
            case RdnaF32::med3:
            {
                const uint32_t any_nan = emitBinop(spv::OpLogicalOr, ty_bool_,
                                                    emitBinop(spv::OpLogicalOr, ty_bool_, is_nan(p[0]), is_nan(p[1])),
                                                    is_nan(p[2]));
                const uint32_t lo = emitGlsl2(GLSLstd450FMin, ty_f32_, p[0], p[1]);
                const uint32_t hi = emitGlsl2(GLSLstd450FMax, ty_f32_, p[0], p[1]);
                const uint32_t mid = emitGlsl2(GLSLstd450FMax, ty_f32_, lo, emitGlsl2(GLSLstd450FMin, ty_f32_, hi, p[2]));
                const uint32_t min3 = emitRdnaF32(RdnaF32::min, {emitRdnaF32(RdnaF32::min, {p[0], p[1]}), p[2]});
                r = emitSelect(ty_f32_, any_nan, min3, mid);
                break;
            }
            case RdnaF32::fract:
            {
                // NVIDIA's Fract caps a NaN to the largest value below 1 as well, so non-finite inputs are chosen by
                // their bits: infinities give the negative default NaN.
                const uint32_t below_one = constF32(std::bit_cast<float>(0x3F7FFFFFu));
                r = emitGlsl1(GLSLstd450Fract, ty_f32_, p[0]);
                r = emitSelect(ty_f32_, emitBinop(spv::OpFOrdGreaterThanEqual, ty_bool_, r, below_one), below_one, r);
                const uint32_t bits = bitcastF32ToU32(p[0]);
                const uint32_t mag = laneAnd(bits, 0x7FFFFFFFu);
                const uint32_t special = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, mag, constU32(0x7F800000u)),
                                                    constU32(0xFFC00000u), bits);
                r = emitSelect(ty_f32_, emitBinop(spv::OpUGreaterThanEqual, ty_bool_, mag, constU32(0x7F800000u)),
                               bitcastU32ToF32(special), r);
                break;
            }
            case RdnaF32::cvt_flr_i32:
            case RdnaF32::cvt_rpi_i32:
            {
                uint32_t t = emitGlsl1(GLSLstd450Floor, ty_f32_, p[0]);
                if (op == RdnaF32::cvt_rpi_i32)
                {
                    const uint32_t up = emitBinop(spv::OpFOrdGreaterThanEqual, ty_bool_,
                                                   emitBinop(spv::OpFSub, ty_f32_, p[0], t), constF32(0.5f));
                    t = emitSelect(ty_f32_, up, emitBinop(spv::OpFAdd, ty_f32_, t, constF32(1.0f)), t);
                }
                const uint32_t negative = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, bitcastF32ToU32(p[0]),
                                                     constU32(0x80000000u));
                const uint32_t nan_int = emitSelect(ty_u32_, negative, constU32(0x80000000u), constU32(0x7FFFFFFFu));
                r = emitSelect(ty_u32_, is_nan(p[0]), nan_int, emitUnop(spv::OpConvertFToS, ty_u32_, t));
                break;
            }
            case RdnaF32::mul_legacy:
            case RdnaF32::fma_legacy:
            {
                const uint32_t zero = constF32(0.0f);
                const uint32_t zero_factor =
                    emitBinop(spv::OpLogicalOr, ty_bool_, emitBinop(spv::OpFOrdEqual, ty_bool_, p[0], zero),
                               emitBinop(spv::OpFOrdEqual, ty_bool_, p[1], zero));
                if (op == RdnaF32::mul_legacy)
                {
                    // NoContraction: v_mul_legacy_f32 rounds its product (a driver fusing it into an add moves
                    // results by an ulp).
                    const uint32_t product = emitBinop(spv::OpFMul, ty_f32_, p[0], p[1]);
                    pushInst(annotations_, spv::OpDecorate, {product, spv::DecorationNoContraction});
                    r = emitSelect(ty_f32_, zero_factor, zero, product);
                    break;
                }
                // c + (+0): -0 becomes +0.
                const uint32_t c_plus_zero =
                    emitSelect(ty_f32_, emitBinop(spv::OpFOrdEqual, ty_bool_, p[2], zero), zero, p[2]);
                // NoContraction: RADV splits an undecorated Fma into a multiply and an add.
                const uint32_t fused = emitGlsl3(GLSLstd450Fma, ty_f32_, p[0], p[1], p[2]);
                pushInst(annotations_, spv::OpDecorate, {fused, spv::DecorationNoContraction});
                r = emitSelect(ty_f32_, zero_factor, c_plus_zero, fused);
                r = emitSelect(ty_f32_, is_nan(p[2]), p[2], r);
                const uint32_t factors = emitUnop(spv::OpLogicalNot, ty_bool_, zero_factor);
                for (const uint32_t k : {1u, 0u})
                {
                    r = emitSelect(ty_f32_, emitBinop(spv::OpLogicalAnd, ty_bool_, factors, is_nan(p[k])), p[k], r);
                }
                break;
            }
            }
            pushInst(body_, spv::OpReturnValue, {r});
            endHelperFunction(saved, true);
        }
        const uint32_t id = allocId();
        std::vector<uint32_t> ops{ret, id, fn};
        ops.insert(ops.end(), args.begin(), args.end());
        body_.push_back((static_cast<uint32_t>(1u + ops.size()) << 16) | spv::OpFunctionCall);
        body_.insert(body_.end(), ops.begin(), ops.end());
        return id;
    }

    uint32_t SpirvModule::makeVector(uint32_t scalar_ty, const std::vector<uint32_t>& comps)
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

    uint32_t SpirvModule::extract(uint32_t ty, uint32_t composite, uint32_t index)
    {
        const uint32_t id = allocId();
        pushInst(body_, spv::OpCompositeExtract, {ty, id, composite, index});
        return id;
    }

    std::optional<BufFormat> decodeBufFormat(uint32_t fmt) noexcept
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
    uint32_t SpirvModule::emitExactDiv(uint32_t x, float d)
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
    uint32_t SpirvModule::emitSmallFloatToF32(uint32_t raw, uint32_t mbits, bool has_sign)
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
    uint32_t SpirvModule::emitChannelToReg(uint32_t raw, uint32_t bits, NumKind k)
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
    uint32_t SpirvModule::emitF32ToF16Rtz(uint32_t u)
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

    // Converts a 32-bit register value to a raw `bits`-wide channel for typed stores.
    std::optional<uint32_t> SpirvModule::emitRegToChannel(uint32_t reg_val, uint32_t bits, NumKind k)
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

    // Bit f % 32 of word f / 32: GFX10 buffer format f converts to and from floats (D16 forms pack halves).
    std::array<uint32_t, 4> SpirvModule::floatFormatMask() noexcept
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

    uint32_t SpirvModule::emitIsFloatFormat(uint32_t fmt)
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

    // Opens a function `name` returning `ret` with `params` parameters of type `param_ty` (u32 when 0; ids in
    // `args`); body_ collects its code until endHelperFunction moves it to extra_functions_ and restores the
    // caller's body.
    uint32_t SpirvModule::beginHelperFunction(const char* name, uint32_t ret, uint32_t params, std::vector<uint32_t>& args,
                                   std::vector<uint32_t>& saved_body, uint32_t param_ty)
    {
        if (param_ty == 0u) param_ty = ty_u32_;
        uint32_t& fn_ty =
            helper_fn_types_[(static_cast<uint64_t>(ret) << 32) | (static_cast<uint64_t>(param_ty) << 4) | params];
        if (fn_ty == 0u)
        {
            fn_ty = allocId();
            std::vector<uint32_t> fn_ty_ops{fn_ty, ret};
            fn_ty_ops.insert(fn_ty_ops.end(), params, param_ty);
            types_consts_.push_back((static_cast<uint32_t>(1u + fn_ty_ops.size()) << 16) | spv::OpTypeFunction);
            types_consts_.insert(types_consts_.end(), fn_ty_ops.begin(), fn_ty_ops.end());
        }
        const uint32_t fn = allocId();
        emitName(fn, name);
        std::swap(saved_body, body_);
        pushInst(body_, spv::OpFunction, {ret, fn, spv::FunctionControlMaskNone, fn_ty});
        args.clear();
        for (uint32_t i = 0; i < params; ++i)
        {
            args.push_back(allocId());
            pushInst(body_, spv::OpFunctionParameter, {param_ty, args.back()});
        }
        pushInst(body_, spv::OpLabel, {allocId()});
        return fn;
    }

    void SpirvModule::endHelperFunction(std::vector<uint32_t>& saved_body, bool always_inline)
    {
        if (!always_inline) helper_control_words_.push_back(extra_functions_.size() + 3u);
        pushInst(body_, spv::OpFunctionEnd, {});
        extra_functions_.insert(extra_functions_.end(), body_.begin(), body_.end());
        std::swap(saved_body, body_);
    }

    // OpSwitch on `selector` over typed_buffer_table_layout::kFormats; other formats take the empty default.
    // Formats whose channels all have the same width and kind (8_UNORM, 8_8_UNORM, 8_8_8_8_UNORM, ...) share
    // one case, which keeps the module and the driver's work small: `each(widest, channels)` emits the body
    // for the widest of them, with `channels` the run-time channel count (0 when the case has one format).
    template <class Each>
    void SpirvModule::emitFormatSwitch(uint32_t selector, Each&& each)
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
    uint32_t SpirvModule::emitTypedDecodeCall(uint32_t fmt, uint32_t sel, uint32_t sub_shift, const std::array<uint32_t, 4>& w)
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
    uint32_t SpirvModule::emitTypedEncodeCall(uint32_t fmt, const std::array<uint32_t, 4>& vals)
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

    // typed_load(entry, array_index, index, off) -> uvec4 register values of one element of a lowered typed
    // buffer: the load half of emitBufferTypedRuntime as one function per buffer variable, so a program with
    // thousands of typed loads carries the V# decoding and the bounds logic once. Out-of-bounds elements
    // read 0, which also makes the call safe for a lane that is not active.
    uint32_t SpirvModule::emitTypedLoadCall(const BufRef& buf, uint32_t table, uint32_t entry, uint32_t array_index,
                                 uint32_t index, uint32_t off)
    {
        const uint64_t key = (static_cast<uint64_t>(buf.var) << 32) | table;
        auto it = typed_load_fns_.find(key);
        if (it == typed_load_fns_.end())
        {
            std::vector<uint32_t> saved;
            std::vector<uint32_t> a;
            const uint32_t fn = beginHelperFunction("typed_load", ty_uvec4_, 4u, a, saved);
            const uint32_t result_var = allocId();
            pushInst(body_, spv::OpVariable,
                      {typePtr(spv::StorageClassFunction, ty_uvec4_), result_var, spv::StorageClassFunction});
            const uint32_t c0 = constU32(0u);
            emitStore(result_var, makeVector(ty_u32_, {c0, c0, c0, c0}));
            BufRef b = buf;
            b.array_index = buf.array_index != 0u ? a[1] : 0u;
            const uint32_t base =
                emitBinop(spv::OpIMul, ty_u32_, a[0], constU32(typed_buffer_table_layout::kEntryWords));
            auto table_word = [&](uint32_t k) {
                return addressTableWord(table, k == 0u ? base : emitBinop(spv::OpIAdd, ty_u32_, base, constU32(k)));
            };
            const uint32_t vw1 = table_word(0u);
            const uint32_t num_records = table_word(1u);
            const uint32_t vw3 = table_word(2u);
            const uint32_t delta = table_word(3u);
            const uint32_t stride =
                laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw1, constU32(16u)), 0x3FFFu);
            const uint32_t fmt = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw3, constU32(12u)), 0x7Fu);
            const uint32_t sel = laneAnd(vw3, 0xFFFu);
            const uint32_t oob_raw = emitBinop(
                spv::OpIEqual, ty_bool_,
                laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw3, constU32(28u)), 3u), constU32(3u));
            const uint32_t raw = emitBinop(spv::OpLogicalOr, ty_bool_, oob_raw,
                                            emitBinop(spv::OpIEqual, ty_bool_, stride, c0));
            const uint32_t byte_addr =
                emitBinop(spv::OpIAdd, ty_u32_, emitBinop(spv::OpIMul, ty_u32_, a[2], stride), a[3]);
            const uint32_t in_bounds =
                emitSelect(ty_bool_, raw, emitBinop(spv::OpULessThan, ty_bool_, byte_addr, num_records),
                            emitBinop(spv::OpULessThan, ty_bool_, a[2], num_records));
            const uint32_t limit =
                emitSelect(ty_u32_, raw, num_records, emitBinop(spv::OpIMul, ty_u32_, num_records, stride));
            const uint32_t last_dw = emitBinop(
                spv::OpShiftRightLogical, ty_u32_,
                emitBinop(spv::OpISub, ty_u32_, emitBinop(spv::OpIAdd, ty_u32_, limit, delta), constU32(1u)),
                constU32(2u));
            const uint32_t addr = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, delta);
            const uint32_t dw = elemIndex(addr);
            const uint32_t then_lbl = allocId();
            const uint32_t merge = allocId();
            pushInst(body_, spv::OpSelectionMerge, {merge, 0u});
            pushInst(body_, spv::OpBranchConditional, {in_bounds, then_lbl, merge});
            pushInst(body_, spv::OpLabel, {then_lbl});
            std::array<uint32_t, 4> words{};
            for (uint32_t k = 0; k < 4u; ++k)
            {
                const uint32_t at = k == 0u ? dw : emitBinop(spv::OpIAdd, ty_u32_, dw, constU32(k));
                words[k] = emitLoad(ty_u32_, bufPtr(b, emitGlsl2(GLSLstd450UMin, ty_u32_, at, last_dw)));
            }
            const uint32_t sub_shift = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(addr, 3u), constU32(3u));
            emitStore(result_var, emitTypedDecodeCall(fmt, sel, sub_shift, words));
            pushInst(body_, spv::OpBranch, {merge});
            pushInst(body_, spv::OpLabel, {merge});
            pushInst(body_, spv::OpReturnValue, {emitLoad(ty_uvec4_, result_var)});
            endHelperFunction(saved);
            it = typed_load_fns_.emplace(key, fn).first;
        }
        ++helper_calls_;
        const uint32_t id = allocId();
        pushInst(body_, spv::OpFunctionCall,
                  {ty_uvec4_, id, it->second, entry, array_index != 0u ? array_index : constU32(0u), index, off});
        return id;
    }

    uint32_t SpirvModule::execModel() const noexcept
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

    uint32_t SpirvModule::gfxNewVar(uint32_t& slot)
    {
        slot = allocId();
        gfx_interface_.push_back(slot);
        return slot;
    }

    // Allocates the ids of every interface variable so OpEntryPoint can list them; types and OpVariables
    // follow in gfxDeclareInterface once the base types exist. `subgroup_lane`: the program reads its lane index
    // (gl_SubgroupInvocationID) because its lanes do not each run alone.
    void SpirvModule::gfxAllocInterface(bool subgroup_lane)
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
        if (!hasWorkgroupBuiltins() && subgroup_lane)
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

    uint32_t SpirvModule::typeArray(uint32_t elem, uint32_t n)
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

    void SpirvModule::declareVar(uint32_t id, uint32_t storage, uint32_t pointee, std::string_view name)
    {
        pushInst(types_consts_, spv::OpVariable, {typePtr(storage, pointee), id, storage});
        emitName(id, name);
    }

    // Private variable starting as all zero bits.
    void SpirvModule::declarePrivateZeroed(uint32_t id, uint32_t pointee, std::string_view name)
    {
        const uint32_t init = allocId();
        pushInst(types_consts_, spv::OpConstantNull, {pointee, init});
        pushInst(types_consts_, spv::OpVariable,
                  {typePtr(spv::StorageClassPrivate, pointee), id, spv::StorageClassPrivate, init});
        emitName(id, name);
    }

    void SpirvModule::gfxDeclareInterface()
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

    uint32_t SpirvModule::access(uint32_t ptr_ty, uint32_t base, std::initializer_list<uint32_t> idx)
    {
        const uint32_t id = allocId();
        std::vector<uint32_t> ops{ptr_ty, id, base};
        ops.insert(ops.end(), idx.begin(), idx.end());
        body_.push_back((static_cast<uint32_t>(1u + ops.size()) << 16) | spv::OpAccessChain);
        body_.insert(body_.end(), ops.begin(), ops.end());
        return id;
    }

    void SpirvModule::assemble(std::vector<uint32_t>& out) const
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
    void SpirvModule::beginModule()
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
    }

    // The types, constants and pointer types every module starts with, in the emitter's order.
    void SpirvModule::declareCoreTypes()
    {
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
    }

    void SpirvModule::decorateCoreTypes()
    {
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
    }

    void SpirvModule::nameCoreTypes()
    {
            // Debug names
            emitName(main_fn_, "main");
            emitName(ty_in_struct_, "InBuffer");
            emitMemberName(ty_in_struct_, 0u, "data");
            emitName(ty_out_struct_, "OutBuffer");
            emitMemberName(ty_out_struct_, 0u, "data");
            emitName(ty_pc_struct_, "PushConstants");
            emitMemberName(ty_pc_struct_, 0u, "params");
    }

        bool SpirvModule::inlineTranslate() noexcept
    {
        return ame::config().shader.inline_lookup;
    }

    void SpirvModule::emitSubdwordStore(uint32_t ptr, uint32_t scope, uint32_t byte_addr, uint32_t val, uint32_t bytes)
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

    void SpirvModule::emitNarrowStore(uint32_t addr_ty, uint32_t addr, uint32_t val, uint32_t bytes,
                                      const std::function<uint32_t(uint32_t, uint32_t)>& ptr)
    {
        // Storage-only types: StorageBuffer8BitAccess / StorageBuffer16BitAccess (which also cover
        // PhysicalStorageBuffer) allow converting to them and storing them without Int8 / Int16.
        if (ty_u8_ == 0u)
        {
            ty_u8_ = allocId();
            pushInst(types_consts_, spv::OpTypeInt, {ty_u8_, 8u, 0u});
        }
        requireCap(spv::CapabilityStorageBuffer8BitAccess);
        const auto store = [&](uint32_t ty, uint32_t at, uint32_t v, uint32_t align) {
            pushInst(body_, spv::OpStore, {ptr(ty, at), emitUnop(spv::OpUConvert, ty, v), spv::MemoryAccessAlignedMask,
                                           align});
        };
        if (bytes == 1u)
        {
            store(ty_u8_, addr, val, 1u);
            return;
        }
        if (ty_u16_ == 0u)
        {
            ty_u16_ = allocId();
            pushInst(types_consts_, spv::OpTypeInt, {ty_u16_, 16u, 0u});
        }
        requireCap(spv::CapabilityStorageBuffer16BitAccess);
        const uint32_t one = constUint(addr_ty, 1u);
        const uint32_t odd = emitBinop(spv::OpINotEqual, ty_bool_, emitBinop(spv::OpBitwiseAnd, addr_ty, addr, one),
                                       constUint(addr_ty, 0u));
        const uint32_t odd_lbl = allocId();
        const uint32_t even_lbl = allocId();
        const uint32_t merge = allocId();
        pushInst(body_, spv::OpSelectionMerge, {merge, 0u});
        pushInst(body_, spv::OpBranchConditional, {odd, odd_lbl, even_lbl});
        pushInst(body_, spv::OpLabel, {odd_lbl});
        store(ty_u8_, addr, val, 1u);
        store(ty_u8_, emitBinop(spv::OpIAdd, addr_ty, addr, one), emitBinop(spv::OpShiftRightLogical, ty_u32_, val,
                                                                             constU32(8u)), 1u);
        pushInst(body_, spv::OpBranch, {merge});
        pushInst(body_, spv::OpLabel, {even_lbl});
        store(ty_u16_, addr, val, 2u);
        pushInst(body_, spv::OpBranch, {merge});
        pushInst(body_, spv::OpLabel, {merge});
    }

    void SpirvModule::emitBufferSubdwordStore(const BufRef& b, uint32_t byte_addr, uint32_t dword_idx, uint32_t val,
                                              uint32_t bytes)
    {
        const auto d = descriptors_.find(b.binding);
        const bool narrow = opts_.features.narrow_stores && d != descriptors_.end() && d->second.var == b.var &&
                            d->second.storage == spv::StorageClassStorageBuffer &&
                            d->second.is_array == (b.array_index != 0u);
        if (!narrow)
        {
            emitSubdwordStore(bufPtr(b, dword_idx), spv::ScopeDevice, byte_addr, val, bytes);
            return;
        }
        emitNarrowStore(ty_u32_, byte_addr, val, bytes, [&](uint32_t ty, uint32_t at) {
            const uint32_t elem_bytes = ty == ty_u8_ ? 1u : 2u;
            const uint32_t view = bufferView(b.binding, ty, elem_bytes);
            const uint32_t idx = elem_bytes == 1u ? at : elemIndex(at, 1u);
            const uint32_t p = allocId();
            const uint32_t ptr_ty = typePtr(spv::StorageClassStorageBuffer, ty);
            if (b.array_index != 0u)
            {
                pushInst(body_, spv::OpAccessChain, {ptr_ty, p, view, b.array_index, constU32(0u), idx});
                if (b.non_uniform)
                {
                    decorateNonUniform(p);
                }
            }
            else
            {
                pushInst(body_, spv::OpAccessChain, {ptr_ty, p, view, constU32(0u), idx});
            }
            return p;
        });
    }

    uint32_t SpirvModule::openIf(uint32_t cond)
    {
        const uint32_t then_lbl = allocId();
        const uint32_t merge = allocId();
        pushInst(body_, spv::OpSelectionMerge, {merge, 0u});
        pushInst(body_, spv::OpBranchConditional, {cond, then_lbl, merge});
        pushInst(body_, spv::OpLabel, {then_lbl});
        return merge;
    }

    void SpirvModule::closeIf(uint32_t merge)
    {
        pushInst(body_, spv::OpBranch, {merge});
        pushInst(body_, spv::OpLabel, {merge});
    }

    SpirvModule::TypedElement SpirvModule::typedRuntimeElement(uint32_t table, uint32_t entry, uint32_t active,
                                                               const std::function<uint32_t(uint32_t)>& byte_addr_of,
                                                               const std::function<uint32_t()>& index_of)
    {
        const uint32_t base = emitBinop(spv::OpIMul, ty_u32_, entry, constU32(typed_buffer_table_layout::kEntryWords));
        auto table_word = [&](uint32_t k) {
            return addressTableWord(table, k == 0u ? base : emitBinop(spv::OpIAdd, ty_u32_, base, constU32(k)));
        };
        const uint32_t vw1 = table_word(0u);
        const uint32_t num_records = table_word(1u);
        const uint32_t vw3 = table_word(2u);
        const uint32_t delta = table_word(3u);
        const uint32_t stride = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw1, constU32(16u)), 0x3FFFu);
        TypedElement el{};
        el.fmt = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw3, constU32(12u)), 0x7Fu);
        el.sel = laneAnd(vw3, 0xFFFu);
        const uint32_t oob_raw =
            emitBinop(spv::OpIEqual, ty_bool_,
                      laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw3, constU32(28u)), 3u), constU32(3u));
        const uint32_t raw = emitBinop(spv::OpLogicalOr, ty_bool_, oob_raw,
                                       emitBinop(spv::OpIEqual, ty_bool_, stride, constU32(0u)));
        const uint32_t byte_addr = byte_addr_of(stride);
        const uint32_t index = index_of();
        el.in_bounds = emitBinop(
            spv::OpLogicalAnd, ty_bool_, active,
            emitSelect(ty_bool_, raw, emitBinop(spv::OpULessThan, ty_bool_, byte_addr, num_records),
                       emitBinop(spv::OpULessThan, ty_bool_, index, num_records)));
        // Last dword of the V#'s range in the bound storage buffer (nonempty whenever inBounds holds).
        const uint32_t limit = emitSelect(ty_u32_, raw, num_records, emitBinop(spv::OpIMul, ty_u32_, num_records, stride));
        el.last_dw = emitBinop(
            spv::OpShiftRightLogical, ty_u32_,
            emitBinop(spv::OpISub, ty_u32_, emitBinop(spv::OpIAdd, ty_u32_, limit, delta), constU32(1u)), constU32(2u));
        el.addr = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, delta);
        el.dw = elemIndex(el.addr);
        el.is_float = emitIsFloatFormat(el.fmt);
        return el;
    }

    void SpirvModule::typedRuntimeStore(const BufRef& buf, const TypedElement& el, const std::array<uint32_t, 4>& vals)
    {
        const uint32_t enc = emitTypedEncodeCall(el.fmt, vals);
        const uint32_t words = extract(ty_uvec4_, enc, 0u);
        const uint32_t bytes = extract(ty_u32_, enc, 1u);
        const uint32_t m = openIf(el.in_bounds);
        const uint32_t w0 = extract(ty_u32_, words, 0u);
        for (const uint32_t n : {1u, 2u})
        {
            const uint32_t mn = openIf(emitBinop(spv::OpIEqual, ty_bool_, bytes, constU32(n)));
            emitBufferSubdwordStore(buf, el.addr, el.dw, w0, n);
            closeIf(mn);
        }
        for (uint32_t k = 0; k < 4u; ++k)
        {
            const uint32_t idx = el.dwordAt(*this, k);
            const uint32_t cond = emitBinop(spv::OpLogicalAnd, ty_bool_,
                                            emitBinop(spv::OpUGreaterThan, ty_bool_, bytes, constU32(4u * k + 3u)),
                                            emitBinop(spv::OpULessThanEqual, ty_bool_, idx, el.last_dw));
            const uint32_t mk = openIf(cond);
            emitStore(bufPtr(buf, idx), k == 0u ? w0 : extract(ty_u32_, words, k));
            closeIf(mk);
        }
        closeIf(m);
    }

    uint32_t SpirvModule::loopBudget() noexcept
    {
        return ame::config().shader.loop_budget;
    }

    // After the body: raw addresses switch the addressing model, and helper functions called often enough are kept
    // out of line.
    void SpirvModule::finishHelpers()
    {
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
            // Mesh shaders keep it inline: every RTX device fault of the title so far (driver 610, Aftermath)
            // was MS_VS_TransformD reading through its out-of-line lookup at the guest address plus 4 GiB, an
            // address no table entry produces. The one run with the lookup inlined (AME_SHADER_INLINE=1) did not hit
            // it, though it ended early on another fault; this is the test of that hypothesis.
            if (translate_calls_ >= kTranslateCallsNotInlined && !inlineTranslate() &&
                opts_.stage != ShaderStage::mesh)
            {
                extra_functions_[translate_control_word_] = spv::FunctionControlDontInlineMask;
            }
            if (dword_fn_ != 0u && !inlineTranslate() && opts_.stage != ShaderStage::mesh)
            {
                extra_functions_[dword_control_word_] = spv::FunctionControlDontInlineMask;
            }
    }

    // A 48-bit GPU virtual address (V# / T# base) as a canonical 64-bit one: bit 47 extends upwards.
    uint32_t SpirvModule::emitSext48(uint32_t va)
    {
        const uint32_t u64 = u64Type();
        return emitBinop(spv::OpShiftRightArithmetic, u64, emitBinop(spv::OpShiftLeftLogical, u64, va, constU32(16u)),
                          constU32(16u));
    }

    std::pair<uint32_t, uint32_t> SpirvModule::emitUnpackHalf2x16(uint32_t packed_u32)
    {
        const uint32_t vec = emitGlsl1(GLSLstd450UnpackHalf2x16, ty_vec2_f32_, packed_u32);
        const uint32_t lo = allocId();
        const uint32_t hi = allocId();
        pushInst(body_, spv::OpCompositeExtract, {ty_f32_, lo, vec, 0u});
        pushInst(body_, spv::OpCompositeExtract, {ty_f32_, hi, vec, 1u});
        return {lo, hi};
    }
} // namespace ame::shader
