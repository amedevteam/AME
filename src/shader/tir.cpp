#include "shader/tir.hpp"

#include "common/config.hpp"

#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ame::shader::tir
{
    namespace
    {
        uint64_t constKey(Type type, uint32_t bits) noexcept
        {
            return (static_cast<uint64_t>(type.scalar) << 40) | (static_cast<uint64_t>(type.lanes) << 32) | bits;
        }

        const char* scalarName(Scalar s) noexcept
        {
            switch (s)
            {
            case Scalar::none: return "void";
            case Scalar::b1: return "b1";
            case Scalar::u32: return "u32";
            case Scalar::i32: return "i32";
            case Scalar::f32: return "f32";
            case Scalar::f16: return "f16";
            case Scalar::u32pair: return "u32pair";
            }
            return "?";
        }

        const char* opName(Op op) noexcept
        {
            switch (op)
            {
            case Op::nop: return "nop";
            case Op::constant: return "const";
            case Op::composite: return "composite";
            case Op::undef: return "undef";
            case Op::phi: return "phi";
            case Op::retype: return "retype";
            case Op::spv: return "spv";
            case Op::glsl: return "glsl";
            case Op::mul_legacy: return "mul_legacy";
            case Op::rdna_f32: return "rdna_f32";
            case Op::user_data: return "user_data";
            case Op::vertex_id: return "vertex_id";
            case Op::instance_id: return "instance_id";
            case Op::vertex_attr: return "vertex_attr";
            case Op::frag_coord: return "frag_coord";
            case Op::front_facing: return "front_facing";
            case Op::helper: return "helper";
            case Op::quad_any: return "quad_any";
            case Op::sample_id: return "sample_id";
            case Op::sample_mask_in: return "sample_mask_in";
            case Op::bary: return "bary";
            case Op::attr: return "attr";
            case Op::attr_vertex: return "attr_vertex";
            case Op::code_word: return "code_word";
            case Op::buf_load: return "buf_load";
            case Op::buf_store: return "buf_store";
            case Op::buf_atomic: return "buf_atomic";
            case Op::typed_load: return "typed_load";
            case Op::typed_store: return "typed_store";
            case Op::memory_barrier: return "memory_barrier";
            case Op::image: return "image";
            case Op::output: return "output";
            case Op::kill_unless: return "kill_unless";
            case Op::local_id: return "local_id";
            case Op::workgroup_id: return "workgroup_id";
            case Op::lds_load: return "lds_load";
            case Op::lds_store: return "lds_store";
            case Op::lds_atomic: return "lds_atomic";
            case Op::barrier: return "barrier";
            case Op::exit_unless: return "exit_unless";
            case Op::lds_sync: return "lds_sync";
            case Op::guest_load: return "guest_load";
            case Op::guest_store: return "guest_store";
            case Op::bvh: return "bvh";
            case Op::rq_trace: return "rq_trace";
            case Op::rq_init: return "rq_init";
            case Op::rq_proceed: return "rq_proceed";
            case Op::rq_confirm: return "rq_confirm";
            case Op::rq_terminate: return "rq_terminate";
            case Op::rq_get: return "rq_get";
            case Op::lane_id: return "lane_id";
            case Op::ballot: return "ballot";
            case Op::any: return "any";
            case Op::mask_bit: return "mask_bit";
            case Op::first_lane: return "first_lane";
            case Op::shuffle: return "shuffle";
            case Op::reduce: return "reduce";
            case Op::xchg: return "xchg";
            }
            return "?";
        }

        bool isRayQueryOp(Op op) noexcept
        {
            switch (op)
            {
            case Op::rq_trace:
            case Op::rq_init:
            case Op::rq_proceed:
            case Op::rq_confirm:
            case Op::rq_terminate:
            case Op::rq_get:
                return true;
            default:
                return false;
            }
        }

        // Operand and result types of a ray query op (tir.hpp); nullptr when they fit.
        const char* checkRayQuery(const Function& fn, const Inst& in)
        {
            auto type_of = [&](size_t i) { return fn.insts[in.operands[i]].type; };
            const bool init = in.op == Op::rq_trace || in.op == Op::rq_init;
            if (in.operands.size() != (init ? 13u : 1u)) return "operand count";
            if (type_of(0) != kB1) return "predicate is not b1";
            if (init)
            {
                for (size_t i = 1; i < 5; ++i)
                {
                    if (type_of(i) != kU32 && type_of(i) != kI32) return "TLAS address, flags or mask is not an integer";
                }
                for (size_t i = 5; i < 13; ++i)
                {
                    if (type_of(i) != kF32) return "ray component is not f32";
                }
            }
            Type want = kVoid;
            if (in.op == Op::rq_proceed) want = kB1;
            if (in.op == Op::rq_get)
            {
                switch (static_cast<RqGet>(in.b))
                {
                case RqGet::t:
                case RqGet::bary_u:
                case RqGet::bary_v:
                    want = kF32;
                    break;
                case RqGet::front_face: want = kB1; break;
                default: want = kU32; break;
                }
            }
            return in.type == want ? nullptr : "result type";
        }
    } // namespace

    uint32_t Function::add(Op op, Type type, uint32_t block, std::vector<uint32_t> operands, uint32_t a, uint32_t b,
                           uint32_t c)
    {
        const auto id = static_cast<uint32_t>(insts.size());
        Inst inst{};
        inst.op = op;
        inst.type = type;
        inst.block = block;
        inst.a = a;
        inst.b = b;
        inst.c = c;
        inst.operands = std::move(operands);
        insts.push_back(std::move(inst));
        if (block != kNone) blocks[block].insts.push_back(id);
        return id;
    }

    uint32_t Function::constant(Type type, uint32_t bits)
    {
        const uint64_t key = constKey(type, bits);
        if (const auto it = const_ids.find(key); it != const_ids.end()) return it->second;
        const uint32_t id = add(Op::constant, type, kNone, {}, bits);
        const_ids.emplace(key, id);
        return id;
    }

    uint32_t Function::constF32(float f) { return constant(kF32, std::bit_cast<uint32_t>(f)); }

    void Function::addEdge(uint32_t from, uint32_t to)
    {
        blocks[to].preds.push_back(from);
    }

    void Function::removeEdge(uint32_t from, uint32_t to)
    {
        Block& b = blocks[to];
        for (size_t i = 0; i < b.preds.size(); ++i)
        {
            if (b.preds[i] != from) continue;
            b.preds.erase(b.preds.begin() + static_cast<std::ptrdiff_t>(i));
            for (const uint32_t v : b.insts)
            {
                Inst& in = insts[v];
                if (in.op == Op::phi && i < in.operands.size())
                {
                    in.operands.erase(in.operands.begin() + static_cast<std::ptrdiff_t>(i));
                }
            }
            break;
        }
        Block& f = blocks[from];
        if (f.succ[0] == to && f.succ[1] != kNone)
        {
            f.succ[0] = f.succ[1];
            f.succ[1] = kNone;
            f.cond = 0;
        }
        else if (f.succ[1] == to)
        {
            f.succ[1] = kNone;
            f.cond = 0;
        }
        else if (f.succ[0] == to)
        {
            f.succ[0] = kNone;
        }
    }

    void Function::replaceAllUses(uint32_t from, uint32_t to)
    {
        if (from == to) return;
        for (Inst& in : insts)
        {
            for (uint32_t& o : in.operands)
            {
                if (o == from) o = to;
            }
        }
        for (Block& b : blocks)
        {
            if (b.cond == from) b.cond = to;
        }
    }

    void Function::compact()
    {
        for (Block& b : blocks)
        {
            std::erase_if(b.insts, [&](uint32_t v) { return insts[v].op == Op::nop; });
        }
    }

    bool isPureSpvOp(uint32_t opcode) noexcept
    {
        switch (opcode)
        {
        case spv::OpIAdd:
        case spv::OpISub:
        case spv::OpIMul:
        case spv::OpUDiv:
        case spv::OpSDiv:
        case spv::OpUMod:
        case spv::OpSRem:
        case spv::OpSMod:
        case spv::OpFAdd:
        case spv::OpFSub:
        case spv::OpFMul:
        case spv::OpFDiv:
        case spv::OpFRem:
        case spv::OpFMod:
        case spv::OpFNegate:
        case spv::OpSNegate:
        case spv::OpShiftLeftLogical:
        case spv::OpShiftRightLogical:
        case spv::OpShiftRightArithmetic:
        case spv::OpBitwiseAnd:
        case spv::OpBitwiseOr:
        case spv::OpBitwiseXor:
        case spv::OpNot:
        case spv::OpBitCount:
        case spv::OpBitReverse:
        case spv::OpBitFieldInsert:
        case spv::OpBitFieldSExtract:
        case spv::OpBitFieldUExtract:
        case spv::OpLogicalAnd:
        case spv::OpLogicalOr:
        case spv::OpLogicalNot:
        case spv::OpLogicalEqual:
        case spv::OpLogicalNotEqual:
        case spv::OpSelect:
        case spv::OpIEqual:
        case spv::OpINotEqual:
        case spv::OpUGreaterThan:
        case spv::OpSGreaterThan:
        case spv::OpUGreaterThanEqual:
        case spv::OpSGreaterThanEqual:
        case spv::OpULessThan:
        case spv::OpSLessThan:
        case spv::OpULessThanEqual:
        case spv::OpSLessThanEqual:
        case spv::OpFOrdEqual:
        case spv::OpFUnordEqual:
        case spv::OpFOrdNotEqual:
        case spv::OpFUnordNotEqual:
        case spv::OpFOrdLessThan:
        case spv::OpFUnordLessThan:
        case spv::OpFOrdGreaterThan:
        case spv::OpFUnordGreaterThan:
        case spv::OpFOrdLessThanEqual:
        case spv::OpFUnordLessThanEqual:
        case spv::OpFOrdGreaterThanEqual:
        case spv::OpFUnordGreaterThanEqual:
        case spv::OpIsNan:
        case spv::OpIsInf:
        case spv::OpOrdered:
        case spv::OpUnordered:
        case spv::OpConvertFToU:
        case spv::OpConvertFToS:
        case spv::OpConvertSToF:
        case spv::OpConvertUToF:
        case spv::OpFConvert:
        case spv::OpBitcast:
        case spv::OpCompositeConstruct:
        case spv::OpCompositeExtract:
        case spv::OpCompositeInsert:
        case spv::OpVectorShuffle:
        case spv::OpUMulExtended:
        case spv::OpSMulExtended:
        case spv::OpIAddCarry:
        case spv::OpISubBorrow:
        case spv::OpSDot:
        case spv::OpUDot:
        case spv::OpSUDot:
        case spv::OpSDotAccSat:
        case spv::OpUDotAccSat:
        case spv::OpSUDotAccSat:
            return true;
        default:
            return false;
        }
    }

    Dominators::Dominators(const Function& fn)
    {
        const auto n = static_cast<uint32_t>(fn.blocks.size());
        rpo_index.assign(n, kNone);
        idom.assign(n, kNone);
        children.assign(n, {});
        if (n == 0u) return;
        std::vector<uint8_t> seen(n, 0u);
        std::vector<std::pair<uint32_t, uint32_t>> stack{{0u, 0u}};
        seen[0] = 1u;
        std::vector<uint32_t> post;
        while (!stack.empty())
        {
            auto& [u, i] = stack.back();
            if (i < 2u)
            {
                const uint32_t s = fn.blocks[u].succ[i++];
                if (s != kNone && seen[s] == 0u)
                {
                    seen[s] = 1u;
                    stack.emplace_back(s, 0u);
                }
                continue;
            }
            post.push_back(u);
            stack.pop_back();
        }
        rpo.assign(post.rbegin(), post.rend());
        for (uint32_t i = 0; i < rpo.size(); ++i) rpo_index[rpo[i]] = i;
        idom[0] = 0;
        bool changed = true;
        while (changed)
        {
            changed = false;
            for (size_t k = 1; k < rpo.size(); ++k)
            {
                const uint32_t b = rpo[k];
                uint32_t nd = kNone;
                for (const uint32_t p : fn.blocks[b].preds)
                {
                    if (rpo_index[p] == kNone || idom[p] == kNone) continue;
                    nd = (nd == kNone) ? p : intersect(p, nd);
                }
                if (nd != idom[b])
                {
                    idom[b] = nd;
                    changed = true;
                }
            }
        }
        for (size_t k = 1; k < rpo.size(); ++k)
        {
            const uint32_t b = rpo[k];
            if (idom[b] != kNone) children[idom[b]].push_back(b);
        }
    }

    uint32_t Dominators::intersect(uint32_t a, uint32_t b) const
    {
        while (a != b)
        {
            while (rpo_index[a] > rpo_index[b]) a = idom[a];
            while (rpo_index[b] > rpo_index[a]) b = idom[b];
        }
        return a;
    }

    bool Dominators::dominates(uint32_t a, uint32_t b) const
    {
        if (rpo_index[a] == kNone || rpo_index[b] == kNone) return false;
        while (rpo_index[b] > rpo_index[a]) b = idom[b];
        return a == b;
    }

    bool hasSideEffects(const Inst& inst) noexcept
    {
        switch (inst.op)
        {
        case Op::buf_store:
        case Op::buf_atomic:
        case Op::typed_store:
        case Op::output:
        case Op::kill_unless:
        case Op::memory_barrier:
        case Op::lds_store:
        case Op::lds_atomic:
        case Op::barrier:
        case Op::exit_unless:
        case Op::lds_sync:
        case Op::xchg:
        case Op::guest_store:
        case Op::rq_trace:
        case Op::rq_init:
        case Op::rq_proceed:
        case Op::rq_confirm:
        case Op::rq_terminate:
            return true;
        case Op::image:
            return (inst.d & kWritesMemory) != 0u;
        default:
            return false;
        }
    }

    std::string dump(const Function& fn)
    {
        std::string out;
        auto val = [&](uint32_t v) {
            if (v == 0u) return std::string("-");
            const Inst& in = fn.insts[v];
            if (in.op == Op::constant)
            {
                std::string s = scalarName(in.type.scalar);
                s += '(';
                if (in.type == kF32)
                {
                    char buf[32];
                    std::snprintf(buf, sizeof(buf), "%g", static_cast<double>(std::bit_cast<float>(in.a)));
                    s += buf;
                }
                else
                {
                    s += std::to_string(in.a);
                }
                return s + ')';
            }
            return "%" + std::to_string(v);
        };
        for (size_t bi = 0; bi < fn.blocks.size(); ++bi)
        {
            const Block& b = fn.blocks[bi];
            if (!b.reachable) continue;
            out += "b" + std::to_string(bi) + ":";
            if (!b.preds.empty())
            {
                out += " <-";
                for (const uint32_t p : b.preds) out += " b" + std::to_string(p);
            }
            out += '\n';
            for (const uint32_t v : b.insts)
            {
                const Inst& in = fn.insts[v];
                if (in.op == Op::nop) continue;
                out += "  ";
                if (in.type != kVoid)
                {
                    out += "%" + std::to_string(v) + " = ";
                }
                out += opName(in.op);
                if (in.type != kVoid)
                {
                    out += '.';
                    out += scalarName(in.type.scalar);
                    if (in.type.lanes > 1u) out += "x" + std::to_string(in.type.lanes);
                }
                if (in.op == Op::spv || in.op == Op::glsl || in.op == Op::rdna_f32 || in.op == Op::user_data ||
                    in.op == Op::output ||
                    in.op == Op::buf_load || in.op == Op::buf_store || in.op == Op::typed_load ||
                    in.op == Op::typed_store || in.op == Op::attr ||
                    in.op == Op::frag_coord || isRayQueryOp(in.op))
                {
                    out += " #" + std::to_string(in.a);
                }
                if (in.op == Op::rq_get) out += " " + std::to_string(in.b) + (in.c != 0u ? " committed" : " candidate");
                for (const uint32_t o : in.operands) out += " " + val(o);
                for (const uint32_t l : in.lits) out += " !" + std::to_string(l);
                out += '\n';
            }
            if (b.succ[1] != kNone)
            {
                out += "  br " + val(b.cond) + " b" + std::to_string(b.succ[0]) + " b" + std::to_string(b.succ[1]) + '\n';
            }
            else if (b.succ[0] != kNone)
            {
                out += "  br b" + std::to_string(b.succ[0]) + '\n';
            }
            else
            {
                out += "  ret\n";
            }
        }
        return out;
    }

    std::string verify(const Function& fn)
    {
        const auto n = static_cast<uint32_t>(fn.insts.size());
        for (size_t bi = 0; bi < fn.blocks.size(); ++bi)
        {
            const Block& b = fn.blocks[bi];
            if (!b.reachable) continue;
            bool past_phis = false;
            for (const uint32_t v : b.insts)
            {
                const Inst& in = fn.insts[v];
                if (in.op == Op::nop) continue;
                if (in.block != bi) return "%" + std::to_string(v) + " listed in the wrong block";
                // Passes find a block's phis as its leading instructions.
                if (in.op == Op::phi && past_phis) return "phi %" + std::to_string(v) + " after a non-phi";
                past_phis = past_phis || in.op != Op::phi;
                for (const uint32_t o : in.operands)
                {
                    if (o == 0u || o >= n || fn.insts[o].op == Op::nop)
                    {
                        return "%" + std::to_string(v) + " has a dangling operand";
                    }
                }
                if (in.op == Op::phi && in.operands.size() != b.preds.size())
                {
                    return "phi %" + std::to_string(v) + " arity differs from its block's predecessors";
                }
                if (in.op == Op::retype) return "retype %" + std::to_string(v) + " left after construction";
                if (in.op == Op::phi)
                {
                    for (const uint32_t o : in.operands)
                    {
                        if (fn.insts[o].type != in.type) return "phi %" + std::to_string(v) + " operand type mismatch";
                    }
                }
                if (isRayQueryOp(in.op))
                {
                    if (const char* bad = checkRayQuery(fn, in); bad != nullptr)
                    {
                        return std::string(opName(in.op)) + " %" + std::to_string(v) + ": " + bad;
                    }
                }
                if (in.op == Op::spv && in.a == spv::OpSelect && in.operands.size() == 3u &&
                    (fn.insts[in.operands[1]].type != in.type || fn.insts[in.operands[2]].type != in.type))
                {
                    return "select %" + std::to_string(v) + " operand type mismatch";
                }
            }
            if (b.succ[1] != kNone && (b.cond == 0u || fn.insts[b.cond].type != kB1))
            {
                return "b" + std::to_string(bi) + " branches without a b1 condition";
            }
        }
        return {};
    }

    bool isWaveOp(Op op) noexcept
    {
        switch (op)
        {
        case Op::ballot:
        case Op::any:
        case Op::first_lane:
        case Op::shuffle:
        case Op::reduce:
        case Op::xchg:
            return true;
        default:
            return false;
        }
    }

    uint32_t reduceIdentity(uint32_t op) noexcept
    {
        switch (op)
        {
        case spv::OpGroupNonUniformBitwiseAnd:
        case spv::OpGroupNonUniformUMin: return 0xFFFFFFFFu;
        case spv::OpGroupNonUniformSMin: return 0x7FFFFFFFu;
        case spv::OpGroupNonUniformSMax:
        case spv::OpGroupNonUniformFAdd: return 0x80000000u; // -0.0f
        case spv::OpGroupNonUniformFMin: return 0x7F800000u;
        case spv::OpGroupNonUniformFMax: return 0xFF800000u;
        default: return 0u;
        }
    }

    bool computeByEnvironment()
    {
        return ame::config().shader.ir_cs;
    }

    bool quadControlFlowByEnvironment()
    {
        return ame::config().shader.ir_quad;
    }

    bool enabledByEnvironment()
    {
        return ame::config().shader.ir;
    }
} // namespace ame::shader::tir
