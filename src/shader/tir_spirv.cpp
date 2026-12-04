#include "shader/spirv_emit.hpp"
#include "shader/spirv_module.hpp"
#include "shader/spirv_ssa.hpp"
#include "shader/structurize.hpp"
#include "shader/tir.hpp"

#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// TIR -> SPIR-V. Values are SPIR-V ids; a value used in another block than its own, and every phi, goes through a
// Function variable, and promoteFunctionVariables (as for the emitter) turns those back into SSA over the
// structurized CFG. That keeps this backend independent of how cfg::structurize duplicates and orders blocks.
//
// The module around the function (types, descriptor variables, the user-data block, the VS / PS interface, the typed
// buffer helpers, final assembly) is SpirvModule's, so both backends declare the same interface.
namespace ame::shader::tir
{
    namespace
    {
        class Backend : private SpirvModule
        {
        public:
            Backend(const Function& fn, const ir::Program& prog, const CompileOptions& opts, const ResourcePlan& plan)
                : SpirvModule(prog, opts), fn_(fn), g_(opts.graphics != nullptr ? *opts.graphics : kNoGraphics)
            {
                plan_ = plan;
            }

            std::optional<std::vector<uint32_t>> run(Decline* decline)
            {
                decline_ = decline;
                std::optional<cfg::StructuredProgram> sp;
                if (prog_.has_branches)
                {
                    std::string why;
                    sp = cfg::structurize(prog_, &why);
                    if (!sp)
                    {
                        if (decline_ != nullptr) decline_->reason = "structurize: " + why;
                        return std::nullopt;
                    }
                }
                findCoherentBindings();
                if (opts_.stage == ShaderStage::compute) initComputeModule();
                else initModule();
                planVariables();
                if (!emitBody(sp ? &*sp : nullptr)) return std::nullopt;
                finishHelpers();
                if (bvh_calls_ >= kBvhCallsNotInlined) extra_functions_[bvh_control_word_] = spv::FunctionControlDontInlineMask;
                std::vector<uint32_t> out;
                assemble(out);
                return out;
            }

        private:
            // ---- Types and constants ----

            uint32_t typeId(Type t)
            {
                const uint32_t key = (static_cast<uint32_t>(t.lanes) << 8) | static_cast<uint32_t>(t.scalar);
                if (const auto it = types_.find(key); it != types_.end()) return it->second;
                uint32_t id = 0;
                if (t.lanes > 1u)
                {
                    const uint32_t n = t.lanes;
                    switch (t.scalar)
                    {
                    case Scalar::u32: id = n == 2u ? ty_uvec2_ : (n == 3u ? ty_uvec3_ : ty_uvec4_); break;
                    case Scalar::i32: id = n == 2u ? ty_ivec2_ : (n == 3u ? ty_ivec3_ : ty_ivec4_); break;
                    case Scalar::f32: id = n == 2u ? ty_vec2_f32_ : (n == 3u ? ty_vec3_f32_ : ty_vec4_f32_); break;
                    default: break;
                    }
                    if (id == 0u)
                    {
                        const uint32_t elem = typeId(t.element());
                        id = allocId();
                        pushInst(types_consts_, spv::OpTypeVector, {id, elem, t.lanes});
                    }
                }
                else
                {
                    switch (t.scalar)
                    {
                    case Scalar::none: id = ty_void_; break;
                    case Scalar::b1: id = ty_bool_; break;
                    case Scalar::u32: id = ty_u32_; break;
                    case Scalar::i32: id = ty_i32_; break;
                    case Scalar::f32: id = ty_f32_; break;
                    case Scalar::f16:
                        requireCap(spv::CapabilityFloat16);
                        id = allocId();
                        pushInst(types_consts_, spv::OpTypeFloat, {id, 16u});
                        break;
                    case Scalar::u32pair: id = ty_u32_pair_; break;
                    }
                }
                types_.emplace(key, id);
                return id;
            }

            uint32_t constBits(Type t, uint32_t bits)
            {
                if (t == kU32) return constU32(bits);
                if (t == kF32) return constF32(std::bit_cast<float>(bits));
                if (t == kB1) return bits != 0u ? const_true_ : const_false_;
                const uint64_t key = (static_cast<uint64_t>((static_cast<uint32_t>(t.lanes) << 8) |
                                                            static_cast<uint32_t>(t.scalar))
                                      << 32) |
                                     bits;
                if (const auto it = consts_.find(key); it != consts_.end()) return it->second;
                const uint32_t ty = typeId(t);
                const uint32_t id = allocId();
                pushInst(types_consts_, spv::OpConstant, {ty, id, t == kF16 ? (bits & 0xFFFFu) : bits});
                consts_.emplace(key, id);
                return id;
            }

            // Module-scope ids of TIR values that belong to no block (constants, composites, undefs).
            uint32_t globalValue(uint32_t v)
            {
                if (const auto it = global_values_.find(v); it != global_values_.end()) return it->second;
                const Inst& in = fn_.at(v);
                uint32_t id = 0;
                switch (in.op)
                {
                case Op::constant: id = constBits(in.type, in.a); break;
                case Op::composite:
                {
                    std::vector<uint32_t> ops{typeId(in.type), 0u};
                    for (const uint32_t o : in.operands) ops.push_back(globalValue(o));
                    id = allocId();
                    ops[1] = id;
                    pushInst(types_consts_, spv::OpConstantComposite, ops);
                    break;
                }
                default:
                    id = allocId();
                    pushInst(types_consts_, spv::OpUndef, {typeId(in.type), id});
                    break;
                }
                global_values_.emplace(v, id);
                return id;
            }

            void decorate(uint32_t id, uint32_t decoration, std::initializer_list<uint32_t> extra = {})
            {
                std::vector<uint32_t> ops{id, decoration};
                ops.insert(ops.end(), extra.begin(), extra.end());
                pushInst(annotations_, spv::OpDecorate, ops);
            }

            // ---- Module scaffolding ----

            // The program words from the lowest table address on, as a Private array (the emitter's program_code:
            // RADV copy-propagates the initializer in time quadratic in its length, and one OpConstantComposite holds
            // at most 65532 elements, so larger windows keep their tail where the constant pool is).
            void declareCode()
            {
                constexpr uint32_t kMaxCompositeWords = 65532u;
                const auto total = static_cast<uint32_t>(prog_.code_words.size());
                code_base_words_ = std::min(prog_.code_min_word, total - 1u);
                code_words_ = total - code_base_words_;
                if (code_words_ > kMaxCompositeWords)
                {
                    code_base_words_ = total - kMaxCompositeWords;
                    code_words_ = kMaxCompositeWords;
                }
                const uint32_t arr_ty = typeArray(ty_u32_, code_words_);
                std::vector<uint32_t> ops{arr_ty, 0u};
                for (size_t w = code_base_words_; w < prog_.code_words.size(); ++w) ops.push_back(constU32(prog_.code_words[w]));
                const uint32_t init = allocId();
                ops[1] = init;
                pushInst(types_consts_, spv::OpConstantComposite, ops);
                code_var_ = allocId();
                pushInst(types_consts_, spv::OpVariable,
                         {typePtr(spv::StorageClassPrivate, arr_ty), code_var_, spv::StorageClassPrivate, init});
                emitName(code_var_, "program_code");
                addEntryInterface(code_var_);
            }

            // The emitter's initModule for a per-thread VS / PS: no register file, LDS or workgroup built-ins.
            void initModule()
            {
                beginModule();
                main_fn_ = allocId();
                for (const auto& b : plan_.bindings) binding_vars_.emplace(b.binding, allocId());
                if (!plan_.user_data.empty() || plan_.hasBindlessResources() || plan_.hasBindlessSamplers())
                {
                    user_data_var_ = allocId();
                }
                if (plan_.usesHeapTypedTable()) heap_typed_table_var_ = allocId();
                gfxAllocInterface(false);
                {
                    std::vector<uint32_t> tmp{execModel(), main_fn_};
                    pushString(tmp, "main");
                    for (const auto& b : plan_.bindings) tmp.push_back(binding_vars_.at(b.binding));
                    if (heap_typed_table_var_ != 0u) tmp.push_back(heap_typed_table_var_);
                    if (user_data_var_ != 0u) tmp.push_back(user_data_var_);
                    tmp.insert(tmp.end(), gfx_interface_.begin(), gfx_interface_.end());
                    pushInst(entry_sec_, spv::OpEntryPoint, tmp);
                }
                declareCoreTypes();
                emitDescriptorVariables();
                if (user_data_var_ != 0u) declareUserDataBlock();
                decorateCoreTypes();
                nameCoreTypes();
                gfxDeclareInterface();
            }

            // ---- Function body ----

            // Which values live past their block, and the Function variables carrying them.
            void planVariables()
            {
                auto need = [&](uint32_t v, uint32_t at_block) {
                    const Inst& in = fn_.at(v);
                    if (in.block == kNone || in.op == Op::constant || in.op == Op::composite || in.op == Op::undef) return;
                    if (in.block != at_block && !home_.contains(v)) home_.emplace(v, 0u);
                };
                for (uint32_t b = 0; b < fn_.blocks.size(); ++b)
                {
                    const Block& blk = fn_.blocks[b];
                    if (!blk.reachable) continue;
                    for (const uint32_t v : blk.insts)
                    {
                        const Inst& in = fn_.at(v);
                        if (in.op == Op::phi)
                        {
                            phi_vars_.emplace(v, 0u);
                            for (size_t i = 0; i < in.operands.size(); ++i) need(in.operands[i], blk.preds[i]);
                            continue;
                        }
                        for (const uint32_t o : in.operands) need(o, b);
                    }
                    if (blk.succ[1] != kNone && blk.cond != 0u) need(blk.cond, b);
                }
                for (auto& [v, var] : home_) var = functionVar(fn_.at(v).type);
                for (auto& [v, var] : phi_vars_) var = functionVar(fn_.at(v).type);
                for (uint32_t b = 0; b < fn_.blocks.size(); ++b)
                {
                    const Block& blk = fn_.blocks[b];
                    if (blk.reachable && blk.succ[1] != kNone && !fn_.isConstant(blk.cond))
                    {
                        cond_vars_.emplace(b, functionVar(kB1));
                    }
                }
            }

            // Every variable starts as zero: the structurized CFG has paths (loop exits funnelled through headers,
            // dispatch selectors) on which a value never reaches the variable although it dominates its uses in
            // TIR, and promoteFunctionVariables needs a definition on each of them, as the emitter's registers have.
            uint32_t functionVar(Type t, uint32_t init = 0u)
            {
                const uint32_t id = allocId();
                if (init == 0u) init = t.lanes > 1u || t.scalar == Scalar::u32pair ? nullComposite(t) : constBits(t, 0u);
                pushInst(func_vars_, spv::OpVariable, {typePtr(spv::StorageClassFunction, typeId(t)), id, spv::StorageClassFunction, init});
                return id;
            }

            uint32_t accelerationStructureType()
            {
                if (ty_accel_ == 0u)
                {
                    requireCap(spv::CapabilityRayQueryKHR);
                    extensions_.insert("SPV_KHR_ray_query");
                    ty_accel_ = allocId();
                    pushInst(types_consts_, spv::OpTypeAccelerationStructureKHR, {ty_accel_});
                }
                return ty_accel_;
            }

            // The Private OpTypeRayQueryKHR variable of a query slot (rq_trace / rq_get `a`).
            uint32_t rayQueryVar(uint32_t slot)
            {
                if (const auto it = ray_queries_.find(slot); it != ray_queries_.end()) return it->second;
                accelerationStructureType();
                if (ty_ray_query_ == 0u)
                {
                    ty_ray_query_ = allocId();
                    pushInst(types_consts_, spv::OpTypeRayQueryKHR, {ty_ray_query_});
                }
                const uint32_t id = allocId();
                declareVar(id, spv::StorageClassPrivate, ty_ray_query_, "ray_query");
                addEntryInterface(id);
                ray_queries_.emplace(slot, id);
                return id;
            }

            // Private bool of a query slot: rq_trace / rq_init initialized it (their predicate held and the TLAS
            // address was in the acceleration structure table). Every other query op is skipped while it is false,
            // since OpConvertUToAccelerationStructureKHR of 0 need not be a structure a query can trace.
            uint32_t rayQueryValidVar(uint32_t slot)
            {
                if (const auto it = ray_query_valid_.find(slot); it != ray_query_valid_.end()) return it->second;
                const uint32_t id = allocId();
                pushInst(types_consts_, spv::OpVariable,
                         {typePtr(spv::StorageClassPrivate, ty_bool_), id, spv::StorageClassPrivate, const_false_});
                emitName(id, "ray_query_valid");
                addEntryInterface(id);
                ray_query_valid_.emplace(slot, id);
                return id;
            }

            // The condition under which query op `in` (operand 0 its predicate) runs.
            uint32_t rayQueryActive(const Inst& in)
            {
                const uint32_t pred = isTrue(in.operands[0]) ? 0u : value(in.operands[0]);
                const uint32_t valid = emitLoad(ty_bool_, rayQueryValidVar(in.a));
                return pred == 0u ? valid : emitBinop(spv::OpLogicalAnd, ty_bool_, pred, valid);
            }

            // The SPIR-V id of `v` in the code being emitted.
            uint32_t value(uint32_t v)
            {
                const Inst& in = fn_.at(v);
                if (in.block == kNone) return globalValue(v);
                if (const auto it = local_.find(v); it != local_.end()) return it->second;
                const auto h = home_.find(v);
                if (h == home_.end())
                {
                    fail("value used before its definition");
                    return globalValue(v);
                }
                const uint32_t id = emitLoad(typeId(in.type), h->second);
                local_.emplace(v, id);
                return id;
            }

            void define(uint32_t v, uint32_t id)
            {
                local_[v] = id;
                if (const auto h = home_.find(v); h != home_.end()) emitStore(h->second, id);
            }

            bool fail(std::string why)
            {
                if (decline_ != nullptr && decline_->reason.empty()) decline_->reason = std::move(why);
                failed_ = true;
                return false;
            }

            uint32_t nullComposite(Type t)
            {
                const uint32_t id = allocId();
                pushInst(types_consts_, spv::OpConstantNull, {typeId(t), id});
                return id;
            }

            uint32_t loadDescriptor(uint32_t binding, uint32_t index, bool non_uniform)
            {
                const DescriptorInfo& d = descriptors_.at(binding);
                uint32_t ptr = d.var;
                if (d.is_array)
                {
                    ptr = access(typePtr(d.storage, d.elem_type), d.var, {index});
                    if (non_uniform)
                    {
                        requireNonUniformCap(d.kind);
                        decorateNonUniform(ptr);
                    }
                }
                const uint32_t val = emitLoad(d.elem_type, ptr);
                if (d.is_array && non_uniform) decorateNonUniform(val);
                return val;
            }

            uint32_t bufPtr(const Inst& in, uint32_t dword_idx, size_t array_operand)
            {
                const uint32_t ptr_ty = typePtr(spv::StorageClassStorageBuffer, typeId(kU32));
                if (in.a == kHeapTypedTableBinding) return access(ptr_ty, heap_typed_table_var_, {constU32(0u), dword_idx});
                const DescriptorInfo& d = descriptors_.at(in.a);
                const bool non_uniform = (in.d & kNonUniform) != 0u;
                if (d.is_array)
                {
                    const uint32_t idx = array_operand < in.operands.size() ? value(in.operands[array_operand]) : constU32(0u);
                    const uint32_t ptr = access(ptr_ty, d.var, {idx, constU32(0u), dword_idx});
                    if (non_uniform)
                    {
                        requireNonUniformCap(d.kind);
                        decorateNonUniform(ptr);
                    }
                    return ptr;
                }
                return access(ptr_ty, d.var, {constU32(0u), dword_idx});
            }

            bool isTrue(uint32_t v) const { return fn_.constBits(v) == 1u; }

            // Operands of a guarded instruction are loaded before the guard opens: a load inside it would be
            // reused after the merge, where it does not dominate.
            void prefetch(const Inst& in)
            {
                for (const uint32_t o : in.operands) value(o);
            }

            struct Guard
            {
                uint32_t merge{0};
                uint32_t result_var{0}; // the value computed inside, 0 where it was skipped
                Type type{};
            };

            // Opens a guard on `pred` unless it is constant true; returns whether one is open. A result goes through a
            // Function variable (zeroed first) rather than a phi, as everything else promoteFunctionVariables sees.
            bool openGuard(uint32_t pred, Guard& g, Type result_type = kVoid)
            {
                if (isTrue(pred)) return false;
                openGuardId(value(pred), g, result_type);
                return true;
            }

            // openGuard on a SPIR-V condition.
            void openGuardId(uint32_t cond, Guard& g, Type result_type)
            {
                const uint32_t then_lbl = allocId();
                g.merge = allocId();
                g.type = result_type;
                if (result_type != kVoid)
                {
                    g.result_var = functionVar(result_type);
                    emitStore(g.result_var, result_type.lanes > 1u ? nullComposite(result_type) : constBits(result_type, 0u));
                }
                const uint32_t merge_lbl = g.merge;
                pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                pushInst(body_, spv::OpBranchConditional, {cond, then_lbl, merge_lbl});
                pushInst(body_, spv::OpLabel, {then_lbl});
                current_label_ = then_lbl;
            }

            uint32_t closeGuard(const Guard& g, uint32_t result)
            {
                if (g.result_var != 0u) emitStore(g.result_var, result);
                pushInst(body_, spv::OpBranch, {g.merge});
                pushInst(body_, spv::OpLabel, {g.merge});
                current_label_ = g.merge;
                return g.result_var != 0u ? emitLoad(typeId(g.type), g.result_var) : 0u;
            }

            // The emitter's emitAtomicRmw for kinds that are one instruction: device scope, acquire / release on
            // buffer memory, relaxed on image memory.
            uint32_t atomicRmw(uint32_t kind, uint32_t ptr, bool image_mem, uint32_t val, uint32_t cmp, uint32_t ity = 0u)
            {
                const uint32_t u32 = ity != 0u ? ity : typeId(kU32);
                const uint32_t scope = constU32(spv::ScopeDevice);
                const uint32_t sem = constU32(image_mem ? 0u : (spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsUniformMemoryMask));
                const uint32_t sem_load = constU32(image_mem ? 0u : (spv::MemorySemanticsAcquireMask | spv::MemorySemanticsUniformMemoryMask));
                const uint32_t id = allocId();
                uint32_t opcode = 0;
                switch (static_cast<ir::AtomicKind>(kind))
                {
                case ir::AtomicKind::add: opcode = spv::OpAtomicIAdd; break;
                case ir::AtomicKind::sub: opcode = spv::OpAtomicISub; break;
                case ir::AtomicKind::and_: opcode = spv::OpAtomicAnd; break;
                case ir::AtomicKind::or_: opcode = spv::OpAtomicOr; break;
                case ir::AtomicKind::xor_: opcode = spv::OpAtomicXor; break;
                case ir::AtomicKind::umin: opcode = spv::OpAtomicUMin; break;
                case ir::AtomicKind::umax: opcode = spv::OpAtomicUMax; break;
                case ir::AtomicKind::smin: opcode = spv::OpAtomicSMin; break;
                case ir::AtomicKind::smax: opcode = spv::OpAtomicSMax; break;
                case ir::AtomicKind::swap: opcode = spv::OpAtomicExchange; break;
                case ir::AtomicKind::cmpswap:
                    pushInst(body_, spv::OpAtomicCompareExchange, {u32, id, ptr, scope, sem, sem_load, val, cmp});
                    return id;
                default:
                    fail("atomic kind");
                    return constU32(0u);
                }
                pushInst(body_, opcode, {u32, id, ptr, scope, sem, val});
                return id;
            }

            bool emitInst(uint32_t v)
            {
                const Inst& in = fn_.at(v);
                const uint32_t ty = in.type == kVoid ? 0u : typeId(in.type);
                switch (in.op)
                {
                case Op::nop:
                case Op::constant:
                case Op::composite:
                case Op::undef:
                    return true;
                case Op::phi:
                    define(v, emitLoad(ty, phi_vars_.at(v)));
                    return true;
                case Op::retype:
                    return fail("retype after construction");
                case Op::spv:
                {
                    std::vector<uint32_t> ops{ty, allocId()};
                    for (const uint32_t o : in.operands) ops.push_back(value(o));
                    ops.insert(ops.end(), in.lits.begin(), in.lits.end());
                    if (in.a == spv::OpDPdxFine || in.a == spv::OpDPdyFine || in.a == spv::OpDPdxCoarse ||
                        in.a == spv::OpDPdyCoarse || in.a == spv::OpFwidthFine)
                    {
                        requireCap(spv::CapabilityDerivativeControl);
                    }
                    pushInst(body_, in.a, ops);
                    if ((in.d & kNonUniform) != 0u) decorateNonUniform(ops[1]);
                    if ((in.d & kNoContraction) != 0u) decorate(ops[1], spv::DecorationNoContraction);
                    define(v, ops[1]);
                    return true;
                }
                case Op::glsl:
                {
                    std::vector<uint32_t> ops{ty, allocId(), glsl_ext_, in.a};
                    for (const uint32_t o : in.operands) ops.push_back(value(o));
                    pushInst(body_, spv::OpExtInst, ops);
                    if ((in.d & kNonUniform) != 0u) decorateNonUniform(ops[1]);
                    if ((in.d & kNoContraction) != 0u) decorate(ops[1], spv::DecorationNoContraction);
                    define(v, ops[1]);
                    return true;
                }
                case Op::rdna_f32:
                {
                    std::array<uint32_t, 3> a{};
                    for (size_t i = 0; i < in.operands.size(); ++i) a[i] = value(in.operands[i]);
                    const auto op = static_cast<RdnaF32>(in.a);
                    if (in.operands.size() == 1u) define(v, emitRdnaF32(op, {a[0]}));
                    else if (in.operands.size() == 2u) define(v, emitRdnaF32(op, {a[0], a[1]}));
                    else define(v, emitRdnaF32(op, {a[0], a[1], a[2]}));
                    return true;
                }
                case Op::mul_legacy:
                {
                    // A constant zero factor makes it +0; otherwise the emitter's rdna_mul_legacy_f32.
                    for (const uint32_t o : in.operands)
                    {
                        if (const auto k = fn_.constBits(o); k && (*k & 0x7FFFFFFFu) == 0u)
                        {
                            define(v, constBits(kF32, 0u));
                            return true;
                        }
                    }
                    define(v, emitRdnaF32(RdnaF32::mul_legacy, {value(in.operands[0]), value(in.operands[1])}));
                    return true;
                }
                case Op::user_data:
                {
                    const uint32_t ptr = access(typePtr(spv::StorageClassPushConstant, typeId(kU32)), user_data_var_,
                                                     {constU32(0u), constU32(in.a)});
                    define(v, emitLoad(ty, ptr));
                    return true;
                }
                case Op::vertex_id:
                case Op::instance_id:
                {
                    const bool vid = in.op == Op::vertex_id;
                    const uint32_t i32 = typeId(kI32);
                    const uint32_t u32 = typeId(kU32);
                    auto as_u32 = [&](uint32_t var) {
                        const uint32_t id = allocId();
                        pushInst(body_, spv::OpBitcast, {u32, id, emitLoad(i32, var)});
                        return id;
                    };
                    uint32_t r = as_u32(vid ? gfx_vertex_index_var_ : gfx_instance_index_var_);
                    if (gfx_base_vertex_var_ != 0u) r = emitBinop(spv::OpISub, u32, r, as_u32(vid ? gfx_base_vertex_var_ : gfx_base_instance_var_));
                    define(v, r);
                    return true;
                }
                case Op::vertex_attr:
                {
                    const auto& a = g_.vertex_attributes[in.a];
                    const uint32_t vec4 = emitLoad(ioVec4Type(a.type), gfx_attr_in_vars_[in.a]);
                    const uint32_t id = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty, id, vec4, in.b});
                    define(v, id);
                    return true;
                }
                case Op::frag_coord:
                {
                    const uint32_t c = emitLoad(typeId(vec(kF32, 4)), gfx_frag_coord_var_);
                    const uint32_t id = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty, id, c, in.a});
                    define(v, id);
                    return true;
                }
                case Op::front_facing: define(v, emitLoad(ty, gfx_front_facing_var_)); return true;
                case Op::helper: define(v, emitLoad(ty, gfx_helper_var_)); return true;
                case Op::quad_any:
                {
                    // The fragment's own bit or those of its horizontal, vertical and diagonal neighbours.
                    requireCap(spv::CapabilityGroupNonUniformQuad);
                    const uint32_t x = value(in.operands[0]);
                    uint32_t any = x;
                    for (uint32_t dir = 0; dir < 3u; ++dir)
                    {
                        const uint32_t swapped = allocId();
                        pushInst(body_, spv::OpGroupNonUniformQuadSwap, {ty, swapped, constU32(spv::ScopeSubgroup), x, constU32(dir)});
                        any = emitBinop(spv::OpLogicalOr, ty, any, swapped);
                    }
                    define(v, any);
                    return true;
                }
                case Op::sample_id:
                {
                    const uint32_t id = allocId();
                    pushInst(body_, spv::OpBitcast, {ty, id, emitLoad(typeId(kI32), gfx_sample_id_var_)});
                    define(v, id);
                    return true;
                }
                case Op::sample_mask_in:
                {
                    const uint32_t ptr = access(typePtr(spv::StorageClassInput, typeId(kI32)), gfx_sample_mask_in_var_, {constU32(0u)});
                    const uint32_t id = allocId();
                    pushInst(body_, spv::OpBitcast, {ty, id, emitLoad(typeId(kI32), ptr)});
                    define(v, id);
                    return true;
                }
                case Op::bary:
                {
                    const uint32_t b = emitLoad(typeId(vec(kF32, 3)), gfx_bary_vars_[in.a]);
                    const uint32_t id = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty, id, b, in.b});
                    define(v, id);
                    return true;
                }
                case Op::attr:
                {
                    const uint32_t ptr = access(typePtr(spv::StorageClassInput, typeId(kF32)), gfx_ps_attr_vars_[in.a][in.c & 1u],
                                                     {constU32(in.b)});
                    define(v, emitLoad(ty, ptr));
                    return true;
                }
                case Op::attr_vertex:
                {
                    const uint32_t ptr = access(typePtr(spv::StorageClassInput, typeId(kF32)), gfx_ps_attr_vars_[in.a][in.c & 1u],
                                                     {constU32(in.c >> 1), constU32(in.b)});
                    define(v, emitLoad(ty, ptr));
                    return true;
                }
                case Op::code_word:
                {
                    // Program word `word`, clamped into the embedded window (the emitter's loadCodeWord).
                    if (code_var_ == 0u) declareCode();
                    const uint32_t u32 = typeId(kU32);
                    uint32_t word = value(in.operands[0]);
                    if (code_base_words_ != 0u)
                    {
                        const uint32_t mx = allocId();
                        pushInst(body_, spv::OpExtInst, {u32, mx, glsl_ext_, GLSLstd450UMax, word, constU32(code_base_words_)});
                        word = emitBinop(spv::OpISub, u32, mx, constU32(code_base_words_));
                    }
                    const uint32_t idx = allocId();
                    pushInst(body_, spv::OpExtInst, {u32, idx, glsl_ext_, GLSLstd450UMin, word, constU32(code_words_ - 1u)});
                    define(v, emitLoad(u32, access(typePtr(spv::StorageClassPrivate, u32), code_var_, {idx})));
                    return true;
                }
                case Op::buf_load:
                {
                    prefetch(in);
                    Guard guard{};
                    const bool g = openGuard(in.operands[0], guard, in.type);
                    const uint32_t r = emitLoad(ty, bufPtr(in, value(in.operands[1]), 2u));
                    define(v, g ? closeGuard(guard, r) : r);
                    return true;
                }
                case Op::buf_store:
                {
                    prefetch(in);
                    Guard guard{};
                    const bool g = openGuard(in.operands[0], guard);
                    const uint32_t ptr = bufPtr(in, value(in.operands[1]), 3u);
                    emitStore(ptr, value(in.operands[2]));
                    if (g) closeGuard(guard, 0u);
                    return true;
                }
                case Op::buf_atomic:
                {
                    prefetch(in);
                    Guard guard{};
                    const bool g = openGuard(in.operands[0], guard, kU32);
                    const uint32_t ptr = bufPtr(in, value(in.operands[1]), 4u);
                    const uint32_t old = atomicRmw(in.b, ptr, false, value(in.operands[2]), value(in.operands[3]));
                    define(v, g ? closeGuard(guard, old) : old);
                    return true;
                }
                case Op::typed_load:
                case Op::typed_store:
                {
                    const DescriptorInfo& d = descriptors_.at(in.a);
                    BufRef buf{};
                    buf.var = d.var;
                    buf.binding = in.a;
                    buf.non_uniform = (in.d & kNonUniform) != 0u;
                    const size_t array_operand = in.op == Op::typed_load ? 4u : 8u;
                    const uint32_t array_index = in.operands.size() > array_operand ? value(in.operands[array_operand]) : 0u;
                    buf.array_index = array_index;
                    uint32_t table = heap_typed_table_var_;
                    if (in.b == 0u)
                    {
                        const auto* tb = plan_.typedBufferTable();
                        if (tb == nullptr) return fail("typed_load without a typed buffer table");
                        table = descriptors_.at(tb->binding).var;
                    }
                    if (table == 0u) return fail("typed_load without a typed buffer table");
                    if (in.op == Op::typed_store)
                    {
                        const uint32_t index = value(in.operands[2]);
                        const uint32_t off = value(in.operands[3]);
                        const std::array<uint32_t, 4> vals{value(in.operands[4]), value(in.operands[5]), value(in.operands[6]),
                                                           value(in.operands[7])};
                        const TypedElement el = typedRuntimeElement(
                            table, value(in.operands[1]), value(in.operands[0]),
                            [&](uint32_t stride) { return emitBinop(spv::OpIAdd, ty_u32_, emitBinop(spv::OpIMul, ty_u32_, index, stride), off); },
                            [&]() { return index; });
                        typedRuntimeStore(buf, el, vals);
                        return true;
                    }
                    define(v, emitTypedLoadCall(buf, table, value(in.operands[1]), array_index, value(in.operands[2]),
                                                value(in.operands[3])));
                    return true;
                }
                case Op::memory_barrier:
                    pushInst(body_, spv::OpMemoryBarrier,
                             {constU32(spv::ScopeDevice),
                              constU32(spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsUniformMemoryMask)});
                    return true;
                case Op::image:
                    return emitImage(v);
                case Op::output:
                    return emitOutput(v);
                case Op::kill_unless:
                {
                    if (const auto k = fn_.constBits(in.operands[0]))
                    {
                        // A done export ran (nothing to do) or none could have: the fragment is discarded.
                        if (*k == 0u)
                        {
                            const uint32_t after = allocId();
                            pushInst(body_, spv::OpKill, {});
                            pushInst(body_, spv::OpLabel, {after});
                            current_label_ = after;
                        }
                        return true;
                    }
                    const uint32_t dead = allocId();
                    pushInst(body_, spv::OpLogicalNot, {typeId(kB1), dead, value(in.operands[0])});
                    const uint32_t kill_lbl = allocId();
                    const uint32_t merge_lbl = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                    pushInst(body_, spv::OpBranchConditional, {dead, kill_lbl, merge_lbl});
                    pushInst(body_, spv::OpLabel, {kill_lbl});
                    pushInst(body_, spv::OpKill, {});
                    pushInst(body_, spv::OpLabel, {merge_lbl});
                    current_label_ = merge_lbl;
                    return true;
                }
                default:
                    break;
                }
                return emitComputeInst(v);
            }

            // ---- Compute ----

            // The emitter's initModule for compute: workgroup built-ins and LDS are declared on first use.
            void initComputeModule()
            {
                beginModule();
                main_fn_ = allocId();
                for (const auto& b : plan_.bindings) binding_vars_.emplace(b.binding, allocId());
                if (!plan_.user_data.empty() || plan_.hasBindlessResources() || plan_.hasBindlessSamplers() ||
                    hasComputeDispatchLimits())
                {
                    user_data_var_ = allocId();
                }
                if (plan_.usesHeapTypedTable()) heap_typed_table_var_ = allocId();
                {
                    std::vector<uint32_t> tmp{execModel(), main_fn_};
                    pushString(tmp, "main");
                    for (const auto& b : plan_.bindings) tmp.push_back(binding_vars_.at(b.binding));
                    if (heap_typed_table_var_ != 0u) tmp.push_back(heap_typed_table_var_);
                    if (user_data_var_ != 0u) tmp.push_back(user_data_var_);
                    pushInst(entry_sec_, spv::OpEntryPoint, tmp);
                }
                pushInst(entry_sec_, spv::OpExecutionMode,
                         {main_fn_, spv::ExecutionModeLocalSize, std::max<uint32_t>(1u, opts_.workgroup_size[0]),
                          std::max<uint32_t>(1u, opts_.workgroup_size[1]), std::max<uint32_t>(1u, opts_.workgroup_size[2])});
                if (fn_.subgroup)
                {
                    // The invocations active at a subgroup operation are the lanes that run there, as EXEC has them.
                    extensions_.insert("SPV_KHR_maximal_reconvergence");
                    pushInst(entry_sec_, spv::OpExecutionMode, {main_fn_, spv::ExecutionModeMaximallyReconvergesKHR});
                }
                if (fn_.derivatives)
                {
                    requireCap(spv::CapabilityComputeDerivativeGroupLinearKHR);
                    extensions_.insert("SPV_KHR_compute_shader_derivatives");
                    pushInst(entry_sec_, spv::OpExecutionMode, {main_fn_, spv::ExecutionModeDerivativeGroupLinearKHR});
                }
                declareCoreTypes();
                emitDescriptorVariables();
                if (user_data_var_ != 0u) declareUserDataBlock();
                decorateCoreTypes();
                nameCoreTypes();
            }

            uint32_t builtinVar(uint32_t& var, uint32_t builtin, Type t, const char* name)
            {
                if (var != 0u) return var;
                var = allocId();
                pushInst(types_consts_, spv::OpVariable, {typePtr(spv::StorageClassInput, typeId(t)), var, spv::StorageClassInput});
                decorateBuiltin(var, builtin);
                emitName(var, name);
                addEntryInterface(var);
                return var;
            }

            uint32_t laneId()
            {
                const uint32_t var = builtinVar(local_index_var_, spv::BuiltInLocalInvocationIndex, kU32, "gl_LocalInvocationIndex");
                return emitBinop(spv::OpBitwiseAnd, typeId(kU32), emitLoad(typeId(kU32), var),
                                 constU32(opts_.wave32 ? 31u : 63u));
            }

            uint32_t ldsVar()
            {
                if (lds_var_ != 0u) return lds_var_;
                lds_dwords_ = (std::max<uint32_t>(opts_.lds_bytes, 4096u) + 3u) / 4u;
                // Two dwords past the allocation take the out-of-range accesses: writes the first, reads the second.
                const uint32_t arr = typeArray(typeId(kU32), lds_dwords_ + 2u);
                lds_var_ = allocId();
                pushInst(types_consts_, spv::OpVariable, {typePtr(spv::StorageClassWorkgroup, arr), lds_var_, spv::StorageClassWorkgroup});
                emitName(lds_var_, "lds");
                addEntryInterface(lds_var_);
                return lds_var_;
            }

            // The hardware drops LDS accesses past the workgroup's allocation (reads return 0); NVIDIA faults on
            // them, so they go to the spare dwords.
            uint32_t ldsPtr(uint32_t idx, bool write)
            {
                const uint32_t var = ldsVar();
                const uint32_t u32 = typeId(kU32);
                const uint32_t oob = emitBinop(spv::OpUGreaterThanEqual, typeId(kB1), idx, constU32(lds_dwords_));
                const uint32_t safe = emitSelect(u32, oob, constU32(write ? lds_dwords_ : lds_dwords_ + 1u), idx);
                return access(typePtr(spv::StorageClassWorkgroup, u32), var, {safe});
            }

            // What an access at dword `idx` reads: `value` in range, 0 past the allocation. Nothing zeroes the spare
            // dwords (Workgroup memory starts undefined) and every out-of-range access of the workgroup shares them.
            uint32_t ldsReadResult(uint32_t idx, uint32_t value)
            {
                const uint32_t oob = emitBinop(spv::OpUGreaterThanEqual, typeId(kB1), idx, constU32(lds_dwords_));
                return emitSelect(typeId(kU32), oob, constU32(0u), value);
            }

            uint32_t composite(Type t, const std::vector<uint32_t>& comps)
            {
                if (comps.size() == 1u) return comps[0];
                std::vector<uint32_t> ops{typeId(t), allocId()};
                ops.insert(ops.end(), comps.begin(), comps.end());
                pushInst(body_, spv::OpCompositeConstruct, ops);
                return ops[1];
            }

            void workgroupBarrier()
            {
                pushInst(body_, spv::OpControlBarrier,
                         {constU32(spv::ScopeWorkgroup), constU32(spv::ScopeWorkgroup),
                          constU32(spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsWorkgroupMemoryMask)});
            }

            // The slots of Op::xchg: two sets of one per invocation of the workgroup (whole waves).
            uint32_t xchgSlots() const
            {
                const uint32_t n = std::max<uint32_t>(1u, opts_.workgroup_size[0]) *
                                   std::max<uint32_t>(1u, opts_.workgroup_size[1]) *
                                   std::max<uint32_t>(1u, opts_.workgroup_size[2]);
                return (n + 63u) & ~63u;
            }
            // The most exchanges one barrier serves: adjacent ones in a block, as far as 8 KiB of slots allow.
            uint32_t xchgGroup()
            {
                if (xchg_group_ != 0u) return xchg_group_;
                uint32_t longest = 1u;
                for (const Block& blk : fn_.blocks)
                {
                    if (!blk.reachable) continue;
                    uint32_t run = 0u;
                    for (const uint32_t v : blk.insts)
                    {
                        run = fn_.at(v).op == Op::xchg ? run + 1u : 0u;
                        longest = std::max(longest, run);
                    }
                }
                xchg_group_ = std::clamp<uint32_t>(std::min<uint32_t>(longest, 8192u / (8u * xchgSlots())), 1u, 8u);
                return xchg_group_;
            }
            uint32_t xchgVar()
            {
                if (xchg_var_ != 0u) return xchg_var_;
                const uint32_t arr = typeArray(typeId(kU32), 2u * xchgGroup() * xchgSlots());
                xchg_var_ = allocId();
                pushInst(types_consts_, spv::OpVariable, {typePtr(spv::StorageClassWorkgroup, arr), xchg_var_, spv::StorageClassWorkgroup});
                emitName(xchg_var_, "wave_xchg");
                addEntryInterface(xchg_var_);
                xchg_turn_var_ = functionVar(kU32);
                return xchg_var_;
            }

            uint32_t subgroupScope()
            {
                requireCap(spv::CapabilityGroupNonUniform);
                return constU32(spv::ScopeSubgroup);
            }

            bool emitComputeInst(uint32_t v)
            {
                const Inst& in = fn_.at(v);
                const uint32_t ty = in.type == kVoid ? 0u : typeId(in.type);
                const uint32_t u32 = typeId(kU32);
                const uint32_t bty = typeId(kB1);
                switch (in.op)
                {
                case Op::local_id:
                case Op::workgroup_id:
                {
                    const bool local = in.op == Op::local_id;
                    const uint32_t var = local ? builtinVar(local_id_var_, spv::BuiltInLocalInvocationId, vec(kU32, 3), "gl_LocalInvocationID")
                                               : builtinVar(workgroup_id_var_, spv::BuiltInWorkgroupId, vec(kU32, 3), "gl_WorkGroupID");
                    define(v, extract(u32, emitLoad(typeId(vec(kU32, 3)), var), in.a));
                    return true;
                }
                case Op::lane_id: define(v, laneId()); return true;
                case Op::lds_load:
                {
                    prefetch(in);
                    Guard guard{};
                    const bool g = openGuard(in.operands[0], guard, in.type);
                    std::vector<uint32_t> comps;
                    for (size_t i = 1; i < in.operands.size(); ++i)
                    {
                        const uint32_t idx = value(in.operands[i]);
                        comps.push_back(ldsReadResult(idx, emitLoad(u32, ldsPtr(idx, false))));
                    }
                    const uint32_t r = composite(in.type, comps);
                    define(v, g ? closeGuard(guard, r) : r);
                    return true;
                }
                case Op::lds_store:
                {
                    prefetch(in);
                    Guard guard{};
                    const bool g = openGuard(in.operands[0], guard);
                    for (size_t i = 1; i + 1u < in.operands.size(); i += 2u)
                    {
                        emitStore(ldsPtr(value(in.operands[i]), true), value(in.operands[i + 1u]));
                    }
                    if (g) closeGuard(guard, 0u);
                    return true;
                }
                case Op::lds_atomic:
                {
                    prefetch(in);
                    Guard guard{};
                    const bool g = openGuard(in.operands[0], guard, kU32);
                    const uint32_t idx = value(in.operands[1]);
                    const uint32_t ptr = ldsPtr(idx, true);
                    const uint32_t scope = constU32(spv::ScopeWorkgroup);
                    const uint32_t none = constU32(spv::MemorySemanticsMaskNone);
                    const uint32_t id = allocId();
                    uint32_t opcode = 0;
                    switch (static_cast<ir::AtomicKind>(in.b))
                    {
                    case ir::AtomicKind::add: opcode = spv::OpAtomicIAdd; break;
                    case ir::AtomicKind::sub: opcode = spv::OpAtomicISub; break;
                    case ir::AtomicKind::and_: opcode = spv::OpAtomicAnd; break;
                    case ir::AtomicKind::or_: opcode = spv::OpAtomicOr; break;
                    case ir::AtomicKind::xor_: opcode = spv::OpAtomicXor; break;
                    case ir::AtomicKind::umin: opcode = spv::OpAtomicUMin; break;
                    case ir::AtomicKind::umax: opcode = spv::OpAtomicUMax; break;
                    case ir::AtomicKind::smin: opcode = spv::OpAtomicSMin; break;
                    case ir::AtomicKind::smax: opcode = spv::OpAtomicSMax; break;
                    case ir::AtomicKind::swap: opcode = spv::OpAtomicExchange; break;
                    case ir::AtomicKind::cmpswap: break;
                    default: return fail("LDS atomic kind");
                    }
                    if (opcode == 0u)
                    {
                        pushInst(body_, spv::OpAtomicCompareExchange,
                                 {u32, id, ptr, scope, none, none, value(in.operands[2]), value(in.operands[3])});
                    }
                    else
                    {
                        pushInst(body_, opcode, {u32, id, ptr, scope, none, value(in.operands[2])});
                    }
                    const uint32_t old_val = ldsReadResult(idx, id);
                    define(v, g ? closeGuard(guard, old_val) : old_val);
                    return true;
                }
                case Op::exit_unless:
                {
                    if (isTrue(in.operands[0])) return true;
                    const uint32_t exit_lbl = allocId();
                    const uint32_t merge_lbl = allocId();
                    pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                    pushInst(body_, spv::OpBranchConditional, {value(in.operands[0]), merge_lbl, exit_lbl});
                    pushInst(body_, spv::OpLabel, {exit_lbl});
                    pushInst(body_, spv::OpReturn, {});
                    pushInst(body_, spv::OpLabel, {merge_lbl});
                    current_label_ = merge_lbl;
                    return true;
                }
                case Op::barrier: workgroupBarrier(); return true;
                case Op::xchg:
                {
                    // Adjacent exchanges (tir::splitWave64 groups those that do not depend on one another) publish
                    // their values together, around one barrier, each in a slot set of its own. Two groups of sets
                    // used in turn: a subgroup writing exchange k's has passed the barrier of exchange k - 1, which
                    // the other one reached after reading exchange k - 2's from the same group.
                    if (xchg_done_.contains(v)) return true;
                    const auto& list = fn_.blocks[in.block].insts;
                    auto at = std::find(list.begin(), list.end(), v);
                    std::vector<uint32_t> group;
                    for (; at != list.end() && fn_.at(*at).op == Op::xchg && group.size() < xchgGroup(); ++at)
                    {
                        const Inst& x = fn_.at(*at);
                        if (std::find(group.begin(), group.end(), x.operands[0]) != group.end() ||
                            std::find(group.begin(), group.end(), x.operands[1]) != group.end())
                        {
                            break;
                        }
                        group.push_back(*at);
                    }
                    const uint32_t var = xchgVar();
                    const uint32_t ptr_u32 = typePtr(spv::StorageClassWorkgroup, u32);
                    const uint32_t turn = emitLoad(u32, xchg_turn_var_);
                    const uint32_t index = emitLoad(u32, builtinVar(local_index_var_, spv::BuiltInLocalInvocationIndex, kU32,
                                                                    "gl_LocalInvocationIndex"));
                    const uint32_t base = emitBinop(spv::OpIMul, u32, turn, constU32(xchgGroup() * xchgSlots()));
                    for (size_t k = 0; k < group.size(); ++k)
                    {
                        const uint32_t set = emitBinop(spv::OpIAdd, u32, base, constU32(static_cast<uint32_t>(k) * xchgSlots()));
                        emitStore(access(ptr_u32, var, {emitBinop(spv::OpIAdd, u32, set, index)}),
                                  value(fn_.at(group[k]).operands[0]));
                    }
                    workgroupBarrier();
                    const uint32_t wave = emitBinop(spv::OpBitwiseAnd, u32, index, constU32(~63u));
                    for (size_t k = 0; k < group.size(); ++k)
                    {
                        const uint32_t set = emitBinop(spv::OpIAdd, u32, base, constU32(static_cast<uint32_t>(k) * xchgSlots()));
                        const uint32_t lane = emitBinop(spv::OpBitwiseAnd, u32, value(fn_.at(group[k]).operands[1]), constU32(63u));
                        const uint32_t src = emitBinop(spv::OpIAdd, u32, set, emitBinop(spv::OpBitwiseOr, u32, wave, lane));
                        define(group[k], emitLoad(u32, access(ptr_u32, var, {src})));
                        xchg_done_.insert(group[k]);
                    }
                    emitStore(xchg_turn_var_, emitBinop(spv::OpBitwiseXor, u32, turn, constU32(1u)));
                    return true;
                }
                case Op::lds_sync:
                    // A split wave64's other subgroup is no part of this one's lockstep: both must meet.
                    if (fn_.wave64_split)
                    {
                        workgroupBarrier();
                        return true;
                    }
                    // Wave-synchronous LDS code reads what other lanes just wrote, without s_barrier. The lanes run
                    // together (maximal reconvergence); this keeps the compiler from moving the reads above the
                    // writes. A control barrier would have to be reached by the whole subgroup, which per-thread
                    // control flow does not promise.
                    pushInst(body_, spv::OpMemoryBarrier,
                             {constU32(spv::ScopeSubgroup),
                              constU32(spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsWorkgroupMemoryMask)});
                    return true;
                case Op::guest_load:
                case Op::guest_store:
                    return emitGuestAccess(v);
                case Op::bvh:
                {
                    prefetch(in);
                    const uint32_t fn = emitBvhFunction();
                    const uint32_t u64 = u64Type();
                    const uint32_t node = (in.a & 1u) != 0u ? makeU64(value(in.operands[5]), value(in.operands[6]))
                                                            : emitUnop(spv::OpUConvert, u64, value(in.operands[5]));
                    auto vec3 = [&](size_t first) {
                        return composite(vec(kF32, 3), {value(in.operands[first]), value(in.operands[first + 1u]), value(in.operands[first + 2u])});
                    };
                    const uint32_t t = composite(vec(kU32, 4), {value(in.operands[1]), value(in.operands[2]), value(in.operands[3]), value(in.operands[4])});
                    const uint32_t org = vec3(8u);
                    const uint32_t dir = vec3(11u);
                    const uint32_t inv = vec3(14u);
                    Guard guard{};
                    const bool g = openGuard(in.operands[0], guard, in.type);
                    const uint32_t r = allocId();
                    pushInst(body_, spv::OpFunctionCall, {ty, r, fn, t, node, value(in.operands[7]), org, dir, inv});
                    ++bvh_calls_;
                    define(v, g ? closeGuard(guard, r) : r);
                    return true;
                }
                case Op::rq_trace:
                case Op::rq_init:
                {
                    prefetch(in);
                    const uint32_t q = rayQueryVar(in.a);
                    const uint32_t as_ty = accelerationStructureType();
                    auto vec3 = [&](size_t first) {
                        return composite(vec(kF32, 3), {value(in.operands[first]), value(in.operands[first + 1u]), value(in.operands[first + 2u])});
                    };
                    const uint32_t origin = vec3(5u);
                    const uint32_t dir = vec3(9u);
                    const uint32_t addr =
                        emitAccelerationStructureAddress(makeU64(value(in.operands[1]), value(in.operands[2])));
                    uint32_t valid = emitBinop(spv::OpINotEqual, ty_bool_, addr, constU64(0u));
                    if (!isTrue(in.operands[0]))
                    {
                        valid = emitBinop(spv::OpLogicalAnd, ty_bool_, value(in.operands[0]), valid);
                    }
                    emitStore(rayQueryValidVar(in.a), valid);
                    Guard guard{};
                    openGuardId(valid, guard, kVoid);
                    const uint32_t as = allocId();
                    pushInst(body_, spv::OpConvertUToAccelerationStructureKHR, {as_ty, as, addr});
                    pushInst(body_, spv::OpRayQueryInitializeKHR,
                             {q, as, value(in.operands[3]), value(in.operands[4]), origin, value(in.operands[8]), dir,
                              value(in.operands[12])});
                    if (in.op == Op::rq_trace)
                    {
                        // while (rayQueryProceedEXT(q)) rayQueryConfirmIntersectionEXT(q);
                        const uint32_t header = allocId();
                        const uint32_t body = allocId();
                        const uint32_t cont = allocId();
                        const uint32_t merge = allocId();
                        pushInst(body_, spv::OpBranch, {header});
                        pushInst(body_, spv::OpLabel, {header});
                        pushInst(body_, spv::OpLoopMerge, {merge, cont, 0u});
                        pushInst(body_, spv::OpBranch, {body});
                        pushInst(body_, spv::OpLabel, {body});
                        const uint32_t more = allocId();
                        pushInst(body_, spv::OpRayQueryProceedKHR, {ty_bool_, more, q});
                        pushInst(body_, spv::OpBranchConditional, {more, cont, merge});
                        pushInst(body_, spv::OpLabel, {cont});
                        pushInst(body_, spv::OpRayQueryConfirmIntersectionKHR, {q});
                        pushInst(body_, spv::OpBranch, {header});
                        pushInst(body_, spv::OpLabel, {merge});
                        current_label_ = merge;
                    }
                    closeGuard(guard, 0u);
                    return true;
                }
                case Op::rq_proceed:
                {
                    const uint32_t q = rayQueryVar(in.a);
                    Guard guard{};
                    openGuardId(rayQueryActive(in), guard, kB1);
                    const uint32_t more = allocId();
                    pushInst(body_, spv::OpRayQueryProceedKHR, {ty_bool_, more, q});
                    define(v, closeGuard(guard, more));
                    return true;
                }
                case Op::rq_confirm:
                case Op::rq_terminate:
                {
                    const uint32_t q = rayQueryVar(in.a);
                    Guard guard{};
                    openGuardId(rayQueryActive(in), guard, kVoid);
                    pushInst(body_,
                             in.op == Op::rq_confirm ? spv::OpRayQueryConfirmIntersectionKHR : spv::OpRayQueryTerminateKHR,
                             {q});
                    closeGuard(guard, 0u);
                    return true;
                }
                case Op::rq_get:
                {
                    const uint32_t q = rayQueryVar(in.a);
                    const uint32_t which = constU32(in.c != 0u ? 1u : 0u);
                    // A query that was never initialized reads as one without an intersection: type 0, the rest 0.
                    Guard guard{};
                    openGuardId(rayQueryActive(in), guard, in.type);
                    uint32_t r = allocId();
                    switch (static_cast<RqGet>(in.b))
                    {
                    case RqGet::type:
                        pushInst(body_, spv::OpRayQueryGetIntersectionTypeKHR, {ty, r, q, which});
                        break;
                    case RqGet::t:
                        pushInst(body_, spv::OpRayQueryGetIntersectionTKHR, {ty, r, q, which});
                        break;
                    case RqGet::instance_custom_index:
                        pushInst(body_, spv::OpRayQueryGetIntersectionInstanceCustomIndexKHR, {ty_i32_, r, q, which});
                        r = emitUnop(spv::OpBitcast, ty, r);
                        break;
                    case RqGet::instance_id:
                        pushInst(body_, spv::OpRayQueryGetIntersectionInstanceIdKHR, {ty_i32_, r, q, which});
                        r = emitUnop(spv::OpBitcast, ty, r);
                        break;
                    case RqGet::geometry_index:
                        pushInst(body_, spv::OpRayQueryGetIntersectionGeometryIndexKHR, {ty_i32_, r, q, which});
                        r = emitUnop(spv::OpBitcast, ty, r);
                        break;
                    case RqGet::primitive_index:
                        pushInst(body_, spv::OpRayQueryGetIntersectionPrimitiveIndexKHR, {ty_i32_, r, q, which});
                        r = emitUnop(spv::OpBitcast, ty, r);
                        break;
                    case RqGet::bary_u:
                    case RqGet::bary_v:
                        pushInst(body_, spv::OpRayQueryGetIntersectionBarycentricsKHR, {ty_vec2_f32_, r, q, which});
                        r = extract(ty, r, static_cast<RqGet>(in.b) == RqGet::bary_u ? 0u : 1u);
                        break;
                    case RqGet::front_face:
                        pushInst(body_, spv::OpRayQueryGetIntersectionFrontFaceKHR, {ty, r, q, which});
                        break;
                    }
                    define(v, closeGuard(guard, r));
                    return true;
                }
                case Op::ballot:
                {
                    requireCap(spv::CapabilityGroupNonUniformBallot);
                    const uint32_t id = allocId();
                    pushInst(body_, spv::OpGroupNonUniformBallot, {typeId(vec(kU32, 4)), id, subgroupScope(), value(in.operands[0])});
                    define(v, extract(u32, id, in.a));
                    return true;
                }
                case Op::any:
                {
                    requireCap(spv::CapabilityGroupNonUniformVote);
                    const uint32_t id = allocId();
                    pushInst(body_, spv::OpGroupNonUniformAny, {bty, id, subgroupScope(), value(in.operands[0])});
                    define(v, id);
                    return true;
                }
                case Op::mask_bit:
                {
                    const uint32_t bit = emitBinop(spv::OpBitwiseAnd, u32,
                                                   emitBinop(spv::OpShiftRightLogical, u32, value(in.operands[0]), value(in.operands[1])),
                                                   constU32(1u));
                    define(v, emitBinop(spv::OpINotEqual, bty, bit, constU32(0u)));
                    return true;
                }
                case Op::first_lane:
                {
                    requireCap(spv::CapabilityGroupNonUniformBallot);
                    const uint32_t id = allocId();
                    pushInst(body_, spv::OpGroupNonUniformBroadcastFirst, {ty, id, subgroupScope(), value(in.operands[0])});
                    define(v, id);
                    return true;
                }
                case Op::shuffle:
                {
                    requireCap(spv::CapabilityGroupNonUniformShuffle);
                    const uint32_t id = allocId();
                    pushInst(body_, spv::OpGroupNonUniformShuffle,
                             {ty, id, subgroupScope(), value(in.operands[0]), value(in.operands[1])});
                    define(v, id);
                    return true;
                }
                case Op::reduce:
                {
                    requireCap(spv::CapabilityGroupNonUniformArithmetic);
                    const uint32_t id = allocId();
                    pushInst(body_, in.a, {ty, id, subgroupScope(), spv::GroupOperationReduce, value(in.operands[0])});
                    define(v, id);
                    return true;
                }
                default:
                    return fail("unknown TIR op");
                }
            }

            // The emitter's emitSmemGuestLoad / emitMubufGuest / emitGlobal through the address table: the guest
            // address translated, then dword loads through PhysicalStorageBuffer pointers where it is mapped (and in
            // bounds); 0 elsewhere.
            bool emitGuestAccess(uint32_t v)
            {
                const Inst& in = fn_.at(v);
                const bool store = in.op == Op::guest_store;
                prefetch(in);
                const uint32_t u32 = typeId(kU32);
                const uint32_t bty = typeId(kB1);
                const uint32_t u64 = u64Type();
                Guard outer{};
                const bool g = openGuard(in.operands[0], outer, in.type);
                uint32_t va = 0;
                if ((in.b & kGuestSext48) != 0u)
                {
                    va = emitSext48(makeU64(value(in.operands[1]), emitBinop(spv::OpBitwiseAnd, u32, value(in.operands[2]), constU32(0xFFFFu))));
                }
                else
                {
                    va = makeU64(value(in.operands[1]), value(in.operands[2]));
                }
                if (const auto k = fn_.constBits(in.operands[3]); !k || *k != 0u)
                {
                    va = emitBinop(spv::OpIAdd, u64, va, emitUnop(spv::OpUConvert, u64, value(in.operands[3])));
                }
                if (in.c != 0u)
                {
                    va = emitBinop(spv::OpIAdd, u64, va, constU64(static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(in.c)))));
                }
                auto align4 = [&](uint32_t x) {
                    return emitBinop(spv::OpISub, u64, x, emitBinop(spv::OpBitwiseAnd, u64, x, constU64(3u)));
                };
                if ((in.b & kGuestAlign) != 0u) va = align4(va);
                // A load of more than four dwords is split; each part translates the whole access (d: first dword
                // << 8 | dwords) as the emitter does once.
                const uint32_t first = store ? 0u : (in.d >> 8);
                const uint32_t total = store ? in.a : std::max<uint32_t>(in.a, in.d & 0xFFu);
                const uint32_t device = emitTranslateGuestAddress(va, 4u * total);
                const uint32_t mapped = emitBinop(spv::OpINotEqual, bty, device, constU64(0u));
                uint32_t hit = mapped;
                if (!isTrue(in.operands[4])) hit = emitBinop(spv::OpLogicalAnd, bty, value(in.operands[4]), hit);
                Guard inner{};
                openGuardId(hit, inner, in.type);
                const uint32_t base = (in.b & kGuestAlign) != 0u ? device : align4(device);
                const uint32_t ptr_ty = typePtr(spv::StorageClassPhysicalStorageBuffer, u32);
                const bool coherent = (in.b & kGuestCoherent) != 0u;
                // Dword k at `at`: the loaded value, 0 for a store.
                auto access = [&](uint32_t k, uint32_t at) -> uint32_t {
                    const uint32_t ptr = emitUnop(spv::OpConvertUToPtr, ptr_ty, at);
                    if (store)
                    {
                        if (coherent)
                        {
                            pushInst(body_, spv::OpAtomicStore,
                                     {ptr, constU32(spv::ScopeDevice),
                                      constU32(spv::MemorySemanticsReleaseMask | spv::MemorySemanticsUniformMemoryMask),
                                      value(in.operands[5u + k])});
                        }
                        else
                        {
                            pushInst(body_, spv::OpStore, {ptr, value(in.operands[5u + k]), spv::MemoryAccessAlignedMask, 4u});
                        }
                        return 0u;
                    }
                    const uint32_t val = allocId();
                    if (coherent)
                    {
                        pushInst(body_, spv::OpAtomicLoad,
                                 {u32, val, ptr, constU32(spv::ScopeDevice),
                                  constU32(spv::MemorySemanticsAcquireMask | spv::MemorySemanticsUniformMemoryMask)});
                    }
                    else
                    {
                        pushInst(body_, spv::OpLoad, {u32, val, ptr, spv::MemoryAccessAlignedMask, 4u});
                    }
                    return val;
                };
                std::vector<uint32_t> comps;
                if (!coherent && in.a > 1u)
                {
                    // The dwords are consecutive: one vector access, aligned to 4 as each of them is.
                    const Type vt = vec(kU32, static_cast<uint8_t>(in.a));
                    const uint32_t at = first == 0u ? base : emitBinop(spv::OpIAdd, u64, base, constU64(4u * first));
                    const uint32_t ptr = emitUnop(spv::OpConvertUToPtr, typePtr(spv::StorageClassPhysicalStorageBuffer, typeId(vt)), at);
                    if (store)
                    {
                        std::vector<uint32_t> vals;
                        for (uint32_t k = 0; k < in.a; ++k) vals.push_back(value(in.operands[5u + k]));
                        pushInst(body_, spv::OpStore, {ptr, composite(vt, vals), spv::MemoryAccessAlignedMask, 4u});
                    }
                    else
                    {
                        comps.push_back(allocId());
                        pushInst(body_, spv::OpLoad, {typeId(vt), comps.back(), ptr, spv::MemoryAccessAlignedMask, 4u});
                    }
                }
                else
                {
                    for (uint32_t k = 0; k < in.a; ++k)
                    {
                        const uint32_t at = (first + k) == 0u ? base : emitBinop(spv::OpIAdd, u64, base, constU64(4u * (first + k)));
                        const uint32_t val = access(k, at);
                        if (!store) comps.push_back(val);
                    }
                }
                uint32_t r = closeGuard(inner, store ? 0u : composite(in.type, comps));
                if (total > 1u)
                {
                    // A span that missed the table as a whole may straddle two entries: its dwords then go one by
                    // one (emitTranslateGuestDword), the loaded ones into the same result.
                    uint32_t straddle = emitUnop(spv::OpLogicalNot, bty, mapped);
                    if (!isTrue(in.operands[4])) straddle = emitBinop(spv::OpLogicalAnd, bty, value(in.operands[4]), straddle);
                    Guard split{};
                    openGuardId(straddle, split, kVoid);
                    split.result_var = inner.result_var;
                    split.type = inner.type;
                    const uint32_t va_dw = (in.b & kGuestAlign) != 0u ? va : align4(va);
                    comps.clear();
                    for (uint32_t k = 0; k < in.a; ++k)
                    {
                        const uint32_t at = (first + k) == 0u ? va_dw : emitBinop(spv::OpIAdd, u64, va_dw, constU64(4u * (first + k)));
                        const uint32_t dword = emitTranslateGuestDword(at);
                        Guard dw{};
                        openGuardId(emitBinop(spv::OpINotEqual, bty, dword, constU64(0u)), dw, store ? kVoid : kU32);
                        const uint32_t val = access(k, dword);
                        if (!store) comps.push_back(closeGuard(dw, val));
                        else closeGuard(dw, 0u);
                    }
                    r = closeGuard(split, store ? 0u : composite(in.type, comps));
                }
                if (store)
                {
                    if (g) closeGuard(outer, 0u);
                    return true;
                }
                if (g) r = closeGuard(outer, r);
                define(v, r);
                return true;
            }

            bool emitImage(uint32_t v)
            {
                const Inst& in = fn_.at(v);
                const ImageInfo& ii = fn_.images[in.a];
                prefetch(in);
                size_t k = 1;
                const uint32_t res_index = ii.indexed ? in.operands[k++] : 0u;
                const uint32_t smp_index = ii.sampler_indexed ? in.operands[k++] : 0u;
                Guard guard{};
                const bool g = !ii.implicit_lod && openGuard(in.operands[0], guard, ii.writes ? kVoid : in.type);
                if (ii.atomic)
                {
                    const DescriptorInfo& d = descriptors_.at(ii.binding);
                    uint32_t img_ptr = d.var;
                    if (d.is_array)
                    {
                        img_ptr = access(typePtr(d.storage, d.elem_type), d.var, {value(res_index)});
                        if (ii.non_uniform)
                        {
                            requireNonUniformCap(d.kind);
                            decorateNonUniform(img_ptr);
                        }
                    }
                    const uint32_t ity = ii.atomic64 ? u64Type() : typeId(kU32);
                    if (ii.atomic64) requireCap(spv::CapabilityInt64Atomics);
                    const uint32_t texel_ptr = allocId();
                    pushInst(body_, spv::OpImageTexelPointer, {typePtr(spv::StorageClassImage, ity), texel_ptr, img_ptr,
                                                               value(in.operands[k]), value(in.operands[k + 1u])});
                    if (ii.non_uniform) decorateNonUniform(texel_ptr);
                    uint32_t old = 0u;
                    if (ii.atomic64)
                    {
                        const uint32_t val = makeU64(value(in.operands[k + 2u]), value(in.operands[k + 3u]));
                        const uint32_t cmp =
                            static_cast<ir::AtomicKind>(ii.atomic_kind) == ir::AtomicKind::cmpswap
                                ? makeU64(value(in.operands[k + 4u]), value(in.operands[k + 5u]))
                                : 0u;
                        old = emitUnop(spv::OpBitcast, typeId(in.type),
                                       atomicRmw(ii.atomic_kind, texel_ptr, true, val, cmp, ity));
                    }
                    else
                    {
                        old = atomicRmw(ii.atomic_kind, texel_ptr, true, value(in.operands[k + 2u]),
                                        value(in.operands[k + 3u]));
                    }
                    if (g) old = closeGuard(guard, old);
                    define(v, old);
                    return true;
                }
                const uint32_t img = loadDescriptor(ii.binding, ii.indexed ? value(res_index) : 0u, ii.non_uniform);
                uint32_t handle = img;
                if (ii.sampled)
                {
                    const uint32_t smp =
                        loadDescriptor(ii.sampler_binding, ii.sampler_indexed ? value(smp_index) : 0u, ii.non_uniform);
                    const DescriptorInfo& d = descriptors_.at(ii.binding);
                    const uint32_t sit = typeSampledImage(d.elem_type);
                    handle = allocId();
                    pushInst(body_, spv::OpSampledImage, {sit, handle, img, smp});
                    if (ii.non_uniform) decorateNonUniform(handle);
                }
                switch (ii.opcode)
                {
                case spv::OpImageQuerySize:
                case spv::OpImageQuerySizeLod:
                case spv::OpImageQueryLevels:
                case spv::OpImageQueryLod:
                    requireCap(spv::CapabilityImageQuery);
                    break;
                default:
                    break;
                }
                if ((ii.operand_mask & spv::ImageOperandsMinLodMask) != 0u) requireCap(spv::CapabilityMinLod);
                if ((ii.operand_mask & spv::ImageOperandsOffsetMask) != 0u) requireCap(spv::CapabilityImageGatherExtended);
                if (ii.amd_gather_lod)
                {
                    requireCap(spv::CapabilityImageGatherBiasLodAMD);
                    extensions_.insert("SPV_AMD_texture_gather_bias_lod");
                }
                std::vector<uint32_t> ops;
                uint32_t result = 0;
                if (!ii.writes)
                {
                    result = allocId();
                    ops = {typeId(in.type), result};
                }
                ops.push_back(handle);
                for (uint8_t i = 0; i < ii.direct_operands; ++i) ops.push_back(value(in.operands[k++]));
                if (ii.operand_mask != 0u)
                {
                    ops.push_back(ii.operand_mask);
                    for (; k < in.operands.size(); ++k) ops.push_back(value(in.operands[k]));
                }
                pushInst(body_, ii.opcode, ops);
                if (ii.decorate && result != 0u) decorateNonUniform(result);
                if (g) result = closeGuard(guard, result);
                if (!ii.writes) define(v, result);
                return true;
            }

            bool emitOutput(uint32_t v)
            {
                const Inst& in = fn_.at(v);
                prefetch(in);
                const uint32_t val = value(in.operands[1]);
                const uint32_t pred = in.operands[0];
                const auto kind = static_cast<OutputKind>(in.a);
                const Type vt = fn_.at(in.operands[1]).type;
                const uint32_t ety = typeId(vt);
                const uint32_t optr_ty = typePtr(spv::StorageClassOutput, ety);
                uint32_t ptr = 0;
                switch (kind)
                {
                case OutputKind::mrt: ptr = access(optr_ty, gfx_mrt_vars_[in.b], {constU32(in.c)}); break;
                case OutputKind::frag_depth: ptr = gfx_frag_depth_var_; break;
                case OutputKind::stencil: ptr = gfx_stencil_var_; break;
                case OutputKind::sample_mask: ptr = access(optr_ty, gfx_sample_mask_out_var_, {constU32(0u)}); break;
                case OutputKind::position: ptr = access(optr_ty, gfx_position_var_, {constU32(in.c)}); break;
                case OutputKind::clip:
                    if (gfx_clip_var_ == 0u) return true;
                    ptr = access(optr_ty, gfx_clip_var_, {constU32(in.c)});
                    break;
                case OutputKind::cull:
                    if (gfx_cull_var_ == 0u) return true;
                    ptr = access(optr_ty, gfx_cull_var_, {constU32(in.c)});
                    break;
                case OutputKind::param: ptr = access(optr_ty, gfx_param_vars_[in.b][in.d & 1u], {constU32(in.c)}); break;
                }
                if (ptr == 0u) return fail("output without a variable");
                if (isTrue(pred))
                {
                    emitStore(ptr, val);
                    return true;
                }
                if (opts_.stage == ShaderStage::pixel)
                {
                    // Exports never write inactive lanes: keep what the output holds.
                    const uint32_t old = emitLoad(ety, ptr);
                    const uint32_t id = allocId();
                    pushInst(body_, spv::OpSelect, {ety, id, value(pred), val, old});
                    emitStore(ptr, id);
                    return true;
                }
                Guard guard{};
                openGuard(pred, guard);
                emitStore(ptr, val);
                closeGuard(guard, 0u);
                return true;
            }

            // Code of block b, then the copies into its successors' phis and its branch condition.
            bool emitCode(uint32_t b)
            {
                local_.clear();
                xchg_done_.clear();
                const Block& blk = fn_.blocks[b];
                for (const uint32_t v : blk.insts)
                {
                    if (!emitInst(v) || failed_) return false;
                }
                for (const uint32_t s : blk.succ)
                {
                    if (s == kNone) continue;
                    const auto& preds = fn_.blocks[s].preds;
                    const size_t i = static_cast<size_t>(std::find(preds.begin(), preds.end(), b) - preds.begin());
                    if (i >= preds.size()) continue;
                    for (const uint32_t p : fn_.blocks[s].insts)
                    {
                        const Inst& pi = fn_.at(p);
                        if (pi.op != Op::phi) break;
                        emitStore(phi_vars_.at(p), value(pi.operands[i]));
                    }
                }
                if (const auto it = cond_vars_.find(b); it != cond_vars_.end()) emitStore(it->second, value(blk.cond));
                return !failed_;
            }

            uint32_t blockCond(uint32_t b)
            {
                const Block& blk = fn_.blocks[b];
                if (const auto k = fn_.constBits(blk.cond)) return constBits(kB1, *k);
                if (const auto it = cond_vars_.find(b); it != cond_vars_.end()) return emitLoad(typeId(kB1), it->second);
                // A block whose branch the passes resolved: structurize sees the folded edge, never asks.
                return constBits(kB1, 0u);
            }

            bool emitBody(const cfg::StructuredProgram* sp)
            {
                pushInst(func_header_, spv::OpFunction, {ty_void_, main_fn_, 0u, ty_fn_void_});
                current_label_ = allocId();
                pushInst(func_header_, spv::OpLabel, {current_label_});
                if (sp == nullptr)
                {
                    for (uint32_t b = 0; b < fn_.blocks.size(); ++b)
                    {
                        if (fn_.blocks[b].reachable && !emitCode(b)) return false;
                    }
                    pushInst(body_, spv::OpReturn, {});
                    pushInst(body_, spv::OpFunctionEnd, {});
                    return true;
                }
                std::vector<uint32_t> labels(sp->labels);
                for (auto& l : labels) l = allocId();
                const uint32_t u32 = typeId(kU32);
                const uint32_t ptr_fn_u32 = typePtr(spv::StorageClassFunction, u32);
                uint32_t selector_var = 0;
                uint32_t pending_var = 0;
                if (sp->uses_selector) selector_var = functionVar(kU32, constU32(0u));
                if (sp->uses_pending) pending_var = functionVar(kU32, constU32(0u));
                (void)ptr_fn_u32;
                using Sop = cfg::Step::Op;
                const uint32_t budget = loopBudget();
                uint32_t budget_var = 0;
                uint32_t cond = 0;
                uint32_t loop_bail = 0;
                uint32_t loop_bail_cond = 0;
                const uint32_t bty = typeId(kB1);
                // The branch ending each block (by label), for the loops whose back edge takes the budget check.
                std::vector<const cfg::Step*> block_end(sp->labels, nullptr);
                for (size_t i = 0, cur = SIZE_MAX; i < sp->steps.size(); ++i)
                {
                    const cfg::Step& s = sp->steps[i];
                    if (s.kind == Sop::label) cur = s.a;
                    else if (cur != SIZE_MAX && (s.kind == Sop::branch || s.kind == Sop::branch_cond ||
                                                 s.kind == Sop::switch_default || s.kind == Sop::switch_pending ||
                                                 s.kind == Sop::exit || s.kind == Sop::unreachable))
                    {
                        block_end[cur] = &s;
                        cur = SIZE_MAX;
                    }
                }
                // Continue label -> {header, merge} of the loops whose back edge leaves at the budget.
                std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> latch_bail;
                uint32_t current = 0;
                for (const cfg::Step& s : sp->steps)
                {
                    switch (s.kind)
                    {
                    case Sop::label:
                        pushInst(body_, spv::OpLabel, {labels[s.a]});
                        current_label_ = labels[s.a];
                        current = s.a;
                        break;
                    case Sop::code:
                        if (!emitCode(s.a)) return false;
                        break;
                    case Sop::eval_cond:
                        switch (s.ck)
                        {
                        case cfg::CondKind::block_branch: cond = blockCond(s.a); break;
                        case cfg::CondKind::selector_is: cond = emitBinop(spv::OpIEqual, bty, emitLoad(u32, selector_var), constU32(s.a)); break;
                        case cfg::CondKind::pending_is: cond = emitBinop(spv::OpIEqual, bty, emitLoad(u32, pending_var), constU32(s.a)); break;
                        }
                        break;
                    case Sop::set_selector:
                    case Sop::set_pending:
                    {
                        const uint32_t var = (s.kind == Sop::set_selector) ? selector_var : pending_var;
                        uint32_t val = constU32(s.a);
                        if (s.guard != 0u)
                        {
                            const uint32_t old = emitLoad(u32, var);
                            const uint32_t id = allocId();
                            if (s.guard == 1u) pushInst(body_, spv::OpSelect, {u32, id, cond, val, old});
                            else pushInst(body_, spv::OpSelect, {u32, id, cond, old, val});
                            val = id;
                        }
                        emitStore(var, val);
                        break;
                    }
                    case Sop::branch:
                        if (loop_bail != 0u)
                        {
                            pushInst(body_, spv::OpBranchConditional, {loop_bail_cond, labels[s.a], loop_bail});
                            loop_bail = 0u;
                            break;
                        }
                        if (const auto it = latch_bail.find(current);
                            it != latch_bail.end() && it->second.first == s.a)
                        {
                            const uint32_t ok = emitBinop(spv::OpULessThan, bty, emitLoad(u32, budget_var),
                                                          constU32(budget));
                            pushInst(body_, spv::OpBranchConditional, {ok, labels[s.a], labels[it->second.second]});
                            break;
                        }
                        pushInst(body_, spv::OpBranch, {labels[s.a]});
                        break;
                    case Sop::branch_cond:
                        pushInst(body_, spv::OpBranchConditional, {cond, labels[s.a], labels[s.b]});
                        break;
                    case Sop::selection_merge:
                        pushInst(body_, spv::OpSelectionMerge, {labels[s.a], 0u});
                        break;
                    case Sop::loop_merge:
                        // The emitter's loop budget: past it, every loop is left after at most one more turn.
                        if (budget != 0u && cfg::loopMergeReachable(*sp, s.a))
                        {
                            if (budget_var == 0u) budget_var = functionVar(kU32, constU32(0u));
                            const uint32_t turns = emitLoad(u32, budget_var);
                            emitStore(budget_var, emitBinop(spv::OpIAdd, u32, turns, constU32(1u)));
                            // Left at the back edge where it is a plain branch to the header: a bail-out at the
                            // header would be a path around the whole body to the merge, on which every value the
                            // body defines for use after the loop keeps the one from before it, so each of them
                            // would be carried around the loop (and every enclosing one) as a phi. At the back
                            // edge the body has run, as it has on the loop's own exits.
                            const cfg::Step* back = block_end[s.b];
                            if (back != nullptr && back->kind == Sop::branch && back->a == current)
                            {
                                latch_bail.emplace(s.b, std::pair{current, s.a});
                            }
                            else
                            {
                                loop_bail_cond = emitBinop(spv::OpULessThan, bty, turns, constU32(budget));
                                loop_bail = labels[s.a];
                            }
                        }
                        pushInst(body_, spv::OpLoopMerge, {labels[s.a], labels[s.b], 0u});
                        break;
                    case Sop::switch_default:
                        pushInst(body_, spv::OpSwitch, {constU32(0u), labels[s.a]});
                        break;
                    case Sop::switch_pending:
                    {
                        const uint32_t pv = emitLoad(u32, pending_var);
                        pushInst(body_, spv::OpSelectionMerge, {labels[s.c], 0u});
                        pushInst(body_, spv::OpSwitch, {pv, labels[s.c], s.a, labels[s.b]});
                        break;
                    }
                    case Sop::exit:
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

            const Function& fn_;
            const GraphicsEmitConfig& g_;
            Decline* decline_{nullptr};
            bool failed_{false};
            std::unordered_map<uint32_t, uint32_t> types_{};
            std::unordered_map<uint64_t, uint32_t> consts_{};
            std::unordered_map<uint32_t, uint32_t> global_values_{};
            std::unordered_map<uint32_t, uint32_t> home_{};
            std::unordered_map<uint32_t, uint32_t> phi_vars_{};
            std::unordered_map<uint32_t, uint32_t> cond_vars_{};
            std::unordered_map<uint32_t, uint32_t> local_{};
            uint32_t current_label_{0};
            uint32_t local_id_var_{0};
            uint32_t workgroup_id_var_{0};
            uint32_t local_index_var_{0};
            uint32_t lds_var_{0};
            uint32_t xchg_var_{0};
            uint32_t xchg_turn_var_{0}; // the slot set the next xchg uses
            uint32_t xchg_group_{0};    // xchgGroup()
            std::unordered_set<uint32_t> xchg_done_{}; // exchanges published with an earlier one of their group
            uint32_t lds_dwords_{0};
            inline static const GraphicsEmitConfig kNoGraphics{};
            uint32_t code_var_{0};
            uint32_t code_base_words_{0};
            uint32_t code_words_{0};
            uint32_t ty_accel_{0};
            uint32_t ty_ray_query_{0};
            std::unordered_map<uint32_t, uint32_t> ray_queries_{};
            std::unordered_map<uint32_t, uint32_t> ray_query_valid_{};
        };
    } // namespace

    std::optional<std::vector<uint32_t>> emitSpirv(const Function& fn, const ir::Program& prog, const CompileOptions& opts,
                                                    const ResourcePlan& plan, Decline* decline)
    {
        Backend b(fn, prog, opts, plan);
        return b.run(decline);
    }

    std::optional<std::vector<uint32_t>> compileGraphics(const ir::Program& prog, const CompileOptions& opts,
                                                          const ResourcePlan& plan, EmitInfo* info, Decline* decline)
    {
        return compileCompute(prog, opts, plan, info, decline);
    }

    std::optional<std::vector<uint32_t>> compileCompute(const ir::Program& prog, const CompileOptions& opts,
                                                         const ResourcePlan& plan, EmitInfo* info, Decline* decline)
    {
        // Waterfall loops that run once under the identity lowering lose their back edge (as in emitSpirv).
        ir::Program work = prog;
        if (!plan.single_trip_branches.empty())
        {
            const auto& latches = plan.single_trip_branches;
            for (auto& bb : work.blocks)
            {
                if (!bb.insts.empty() && bb.insts.back().op == ir::OpKind::cbranch_execnz &&
                    std::find(latches.begin(), latches.end(), bb.insts.back().source_offset) != latches.end())
                {
                    bb.insts.pop_back();
                    bb.branch_target_block.reset();
                }
            }
        }
        // Lowers and optimizes `w`, takes the traversal census into `rt` and, with `rewrite`, replaces the traversals
        // (rt_cut_measure, rt_native); returns the function and the traversals replaced.
        Wave64Hints wave64_hints;
        auto build = [&](const LowerConfig& cfg, ir::Program& w, RtCoverage& rt, bool rewrite,
                         uint32_t& replaced) -> std::optional<Function> {
            // The hints are about this lowering's value ids.
            wave64_hints = {};
            auto fn = lower(w, cfg, decline);
            if (!fn) return std::nullopt;
            optimize(*fn);
            const std::vector<Traversal> traversals = findTraversals(*fn);
            for (const Traversal& t : traversals)
            {
                ++rt.traversals;
                if (t.shape == TraversalShape::short_stack) ++rt.short_stack;
                if (traversalExit(*fn, t) != kNone) ++rt.one_exit;
                if (t.resource_reads != 0u) ++rt.any_hit;
                uint32_t unknown = 0u;
                for (const LiveOut& lo : classifyLiveOuts(*fn, t, traversals))
                {
                    if (lo.kind == LiveOutKind::dead) continue;
                    ++rt.live_outs;
                    if (lo.kind == LiveOutKind::unknown) ++unknown;
                }
                rt.live_outs_unknown += unknown;
                if (unknown == 0u) ++rt.classified;
            }
            for (const Block& blk : fn->blocks)
            {
                if (!blk.reachable) continue;
                for (const uint32_t v : blk.insts)
                {
                    if (fn->at(v).op != Op::bvh) continue;
                    ++rt.tir_sites;
                    bool inside = false;
                    for (const Traversal& t : traversals)
                        inside = inside || std::find(t.sites.begin(), t.sites.end(), v) != t.sites.end();
                    if (!inside) ++rt.sites_outside;
                }
            }
            if (opts.features.rt_ray_log && rt.traversals != 0u && plan.addressTable() != nullptr)
            {
                logTraversalRays(*fn, opts.workgroup_size);
            }
            replaced = 0u;
            if (!rewrite || rt.traversals == 0u) return fn;
            if (opts.features.rt_cut_measure)
            {
                replaced = cutTraversalsForMeasurement(*fn, w);
                optimize(*fn);
            }
            else
            {
                std::string why;
                rt.lifted = liftTraversals(*fn, w, &why, &rt.order_dependent);
                rt.lift_decline = std::move(why);
                replaced = rt.lifted;
                if (rt.lifted != 0u) optimize(*fn);
            }
            return fn;
        };
        // The traversal rewrites read each walk as per-lane loops: they take a lowering whose branches in and around
        // the traversal loops stay per thread (LowerConfig::walk_blocks), the others, around them included, decided for
        // the wave where the hardware needs it. When nothing is replaced, the program is lowered again with the
        // hardware's branches everywhere.
        // Native ray queries read the acceleration structure table, which the caller appends to its own plan the
        // same way when info->as_table says so.
        LowerConfig cfg{&opts, &plan};
        cfg.wave64 = &wave64_hints;
        RtCoverage rt{};
        uint32_t replaced = 0u;
        std::optional<Function> fn;
        const bool intersects = std::any_of(work.blocks.begin(), work.blocks.end(), [](const ir::BasicBlock& bb) {
            return std::any_of(bb.insts.begin(), bb.insts.end(), [](const ir::Instruction& ins) {
                return ins.op == ir::OpKind::image_bvh_intersect_ray;
            });
        });
        if ((opts.features.rt_cut_measure || opts.features.rt_native) && intersects)
        {
            // The walks' blocks, from a lowering whose branches all stay per thread.
            std::vector<uint8_t> walks(work.blocks.size(), 0u);
            cfg.wave_branches = false;
            auto per_thread = lower(work, cfg, decline);
            if (!per_thread) return std::nullopt;
            optimize(*per_thread);
            for (const Traversal& t : findTraversals(*per_thread))
            {
                for (const uint32_t b : t.blocks)
                {
                    if (b < walks.size()) walks[b] = 1u;
                }
            }
            ir::Program lifted = work;
            cfg.wave_branches = true;
            cfg.walk_blocks = &walks;
            fn = build(cfg, lifted, rt, true, replaced);
            cfg.walk_blocks = nullptr;
            if (!fn) return std::nullopt;
            if (replaced != 0u) work = std::move(lifted);
            else fn.reset();
        }
        if (!fn)
        {
            RtCoverage again{};
            fn = build(cfg, work, rt.traversals != 0u ? again : rt, false, replaced);
            if (!fn) return std::nullopt;
        }
        ResourcePlan rq_plan{};
        if (replaced != 0u)
        {
            rq_plan = plan;
            addAsTableBinding(rq_plan);
        }
        if (const std::string bad = verify(*fn); !bad.empty())
        {
            if (decline != nullptr) decline->reason = "verify: " + bad;
            return std::nullopt;
        }
        if (fn->wave64_split)
        {
            std::string why;
            const uint32_t invocations = std::max<uint32_t>(1u, opts.workgroup_size[0]) *
                                         std::max<uint32_t>(1u, opts.workgroup_size[1]) *
                                         std::max<uint32_t>(1u, opts.workgroup_size[2]);
            // A lifted traversal has rebuilt the code the hints are about.
            if (replaced != 0u) wave64_hints = {};
            if (!splitWave64(*fn, invocations, wave64_hints, &why))
            {
                if (decline != nullptr) decline->reason = std::move(why);
                return std::nullopt;
            }
            // The exchanges and the subgroups' parts the split built repeat values it could not see.
            optimize(*fn);
        }
        // The structurizer sees the branches the passes resolved as jumps.
        for (uint32_t b = 0; b < fn->blocks.size(); ++b)
        {
            const Block& blk = fn->blocks[b];
            auto& bb = work.blocks[b];
            if (!blk.reachable || bb.insts.empty() || blk.succ[1] != kNone || blk.succ[0] == kNone) continue;
            auto& last = bb.insts.back();
            const bool cbranch = last.op == ir::OpKind::cbranch_scc0 || last.op == ir::OpKind::cbranch_scc1 ||
                                 last.op == ir::OpKind::cbranch_vccz || last.op == ir::OpKind::cbranch_vccnz ||
                                 last.op == ir::OpKind::cbranch_execz || last.op == ir::OpKind::cbranch_execnz;
            if (cbranch)
            {
                last.op = ir::OpKind::branch;
                last.target_block = blk.succ[0];
            }
        }
        auto words = emitSpirv(*fn, work, opts, replaced != 0u ? rq_plan : plan, decline);
        if (!words) return std::nullopt;
        if (ssaPromotionEnabled())
        {
            std::string err;
            auto promoted = promoteFunctionVariables(*words, &err);
            if (!promoted)
            {
                if (decline != nullptr) decline->reason = "SSA promotion: " + err;
                return std::nullopt;
            }
            words = std::move(*promoted);
        }
        if (info != nullptr)
        {
            info->dispatch_blocks = 0;
            info->form = !work.has_branches ? CfgForm::linear : CfgForm::structured;
            info->cfg_fallback.clear();
            info->subgroup_size = (opts.wave32 || !opts.features.subgroup64) ? 32u : 64u;
            info->local_size = {std::max<uint32_t>(1u, opts.workgroup_size[0]), std::max<uint32_t>(1u, opts.workgroup_size[1]),
                                std::max<uint32_t>(1u, opts.workgroup_size[2])};
            info->dual_bank = false;
            info->half_wave = false;
            info->thread_blockers = fn->thread_blockers;
            info->per_thread = !fn->subgroup;
            info->simt = fn->subgroup;
            info->rt = rt;
            info->as_table = replaced != 0u;
        }
        return words;
    }
} // namespace ame::shader::tir
