#include "shader/spirv_ssa.hpp"

#include "common/config.hpp"
#include "common/hash.hpp"

#include <spirv-tools/libspirv.h>
#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace ame::shader
{
    namespace
    {
        constexpr uint32_t kNone = UINT32_MAX;
        constexpr size_t kHeaderWords = 5;
        // Widest phi a variable may get (see promoteFunctionVariables). The corpus' if/else and loop merges stay
        // below it (RaytracingResolve at most 7; 15 corpus programs pass 16).
        constexpr uint32_t kMaxPhiOperands = 16;

        struct Instruction
        {
            uint32_t offset{0};   // first word in the module
            uint16_t opcode{0};
            uint16_t num_words{0};
            uint32_t result_id{0};
            uint32_t type_id{0};
            uint32_t ids_begin{0}; // id operands (positions in the module, result and type ids excluded)
            uint32_t ids_end{0};
        };

        struct ParsedModule
        {
            std::vector<Instruction> insts{};
            std::vector<uint32_t> id_positions{};
            const uint32_t* base{nullptr};
        };

        spv_result_t onInstruction(void* user, const spv_parsed_instruction_t* p)
        {
            auto& m = *static_cast<ParsedModule*>(user);
            Instruction ins{};
            ins.offset = static_cast<uint32_t>(p->words - m.base);
            ins.opcode = p->opcode;
            ins.num_words = p->num_words;
            ins.result_id = p->result_id;
            ins.type_id = p->type_id;
            ins.ids_begin = static_cast<uint32_t>(m.id_positions.size());
            for (uint16_t k = 0; k < p->num_operands; ++k)
            {
                const spv_parsed_operand_t& o = p->operands[k];
                if (o.type == SPV_OPERAND_TYPE_ID || o.type == SPV_OPERAND_TYPE_SCOPE_ID ||
                    o.type == SPV_OPERAND_TYPE_MEMORY_SEMANTICS_ID)
                {
                    m.id_positions.push_back(ins.offset + o.offset);
                }
            }
            ins.ids_end = static_cast<uint32_t>(m.id_positions.size());
            m.insts.push_back(ins);
            return SPV_SUCCESS;
        }

        bool isTerminator(uint16_t op)
        {
            switch (op)
            {
            case spv::OpBranch:
            case spv::OpBranchConditional:
            case spv::OpSwitch:
            case spv::OpReturn:
            case spv::OpReturnValue:
            case spv::OpKill:
            case spv::OpUnreachable:
            case spv::OpTerminateInvocation:
            case spv::OpIgnoreIntersectionKHR:
            case spv::OpTerminateRayKHR:
            case spv::OpEmitMeshTasksEXT:
                return true;
            default:
                return false;
            }
        }

        // How an instruction without side effects may be shared (value numbering) and removed when unused.
        enum class PureKind : uint8_t
        {
            effect,    // side effects, control flow or memory order: always kept
            removable, // removed when unused, never shared (results depend on helper lanes or memory)
            block,     // shared within its block (subgroup ops: results depend on the active lanes)
            global,    // shared by every block it dominates
        };

        PureKind classify(uint16_t op)
        {
            if ((op >= spv::OpConvertFToU && op <= spv::OpBitcast) || (op >= spv::OpSNegate && op <= spv::OpSMulExtended) ||
                (op >= spv::OpAny && op <= spv::OpFUnordGreaterThanEqual) ||
                (op >= spv::OpShiftRightLogical && op <= spv::OpBitCount))
            {
                return PureKind::global;
            }
            if (op >= spv::OpGroupNonUniformElect && op <= spv::OpGroupNonUniformQuadSwap)
            {
                return PureKind::block;
            }
            switch (op)
            {
            case spv::OpVectorExtractDynamic:
            case spv::OpVectorInsertDynamic:
            case spv::OpVectorShuffle:
            case spv::OpCompositeConstruct:
            case spv::OpCompositeExtract:
            case spv::OpCompositeInsert:
            case spv::OpCopyObject:
            case spv::OpAccessChain:
            case spv::OpInBoundsAccessChain:
            case spv::OpPtrAccessChain:
            case spv::OpExtInst: // only GLSL.std.450 sets; checked by purity()
                return PureKind::global;
            case spv::OpSampledImage: // must stay in the block of its users
            case spv::OpImage:
                return PureKind::block;
            case spv::OpLoad: // shared only from read-only storage, see purity()
            case spv::OpPhi:
            case spv::OpUndef:
            case spv::OpImageSampleImplicitLod:
            case spv::OpImageSampleExplicitLod:
            case spv::OpImageSampleDrefImplicitLod:
            case spv::OpImageSampleDrefExplicitLod:
            case spv::OpImageFetch:
            case spv::OpImageGather:
            case spv::OpImageDrefGather:
            case spv::OpImageRead:
            case spv::OpImageQuerySizeLod:
            case spv::OpImageQuerySize:
            case spv::OpImageQueryLod:
            case spv::OpImageQueryLevels:
            case spv::OpImageQuerySamples:
            case spv::OpArrayLength:
            case spv::OpDPdx:
            case spv::OpDPdy:
            case spv::OpFwidth:
            case spv::OpDPdxFine:
            case spv::OpDPdyFine:
            case spv::OpFwidthFine:
            case spv::OpDPdxCoarse:
            case spv::OpDPdyCoarse:
            case spv::OpFwidthCoarse:
                return PureKind::removable;
            default:
                return PureKind::effect;
            }
        }

        // Compressed adjacency lists.
        struct Csr
        {
            std::vector<uint32_t> begin{};
            std::vector<uint32_t> items{};
            uint32_t size(uint32_t n) const { return begin[n + 1] - begin[n]; }
            const uint32_t* at(uint32_t n) const { return items.data() + begin[n]; }
        };

        Csr buildCsr(uint32_t n, std::vector<std::pair<uint32_t, uint32_t>>& edges)
        {
            std::stable_sort(edges.begin(), edges.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
            Csr c;
            c.begin.assign(n + 1u, 0u);
            for (const auto& e : edges) ++c.begin[e.first + 1u];
            for (uint32_t i = 0; i < n; ++i) c.begin[i + 1u] += c.begin[i];
            c.items.reserve(edges.size());
            for (const auto& e : edges) c.items.push_back(e.second);
            return c;
        }

        class Promoter
        {
        public:
            // keep: Function variables (result ids, sorted) left in memory regardless of their uses.
            Promoter(std::span<const uint32_t> words, const ParsedModule& m, std::span<const uint32_t> keep = {})
                : words_(words), m_(m), keep_(keep)
            {
                bound_ = words[3];
                repl_.assign(bound_, 0u);
                var_of_id_.assign(bound_, kNone);
                phi_of_id_.assign(bound_, kNone);
                def_inst_.assign(bound_, kNone);
                in_function_.assign(m.insts.size(), 0u);
                dead_store_.assign(m.insts.size(), 0u);
                std::unordered_set<uint32_t> int32_types;
                bool inside = false;
                for (uint32_t i = 0; i < m.insts.size(); ++i)
                {
                    const auto& ins = m.insts[i];
                    if (ins.result_id != 0u) def_inst_[ins.result_id] = i;
                    if (ins.opcode == spv::OpFunction) inside = true;
                    else if (ins.opcode == spv::OpFunctionEnd) inside = false;
                    else if (inside) in_function_[i] = 1u;
                    if (ins.opcode == spv::OpTypePointer) pointer_class_.emplace(ins.result_id, word(ins, 2));
                    else if (ins.opcode == spv::OpTypeBool && bool_type_id_ == 0u)
                    {
                        bool_type_id_ = ins.result_id;
                    }
                    else if (ins.opcode == spv::OpTypeInt && ins.num_words >= 4u && word(ins, 2) == 32u)
                    {
                        int32_types.insert(ins.result_id);
                    }
                    else if (ins.opcode == spv::OpConstantTrue && const_true_id_ == 0u)
                    {
                        const_true_id_ = ins.result_id;
                    }
                    else if (ins.opcode == spv::OpConstantFalse && const_false_id_ == 0u)
                    {
                        const_false_id_ = ins.result_id;
                    }
                    else if (ins.opcode == spv::OpConstant && ins.num_words == 4u &&
                             int32_types.count(ins.type_id) != 0u)
                    {
                        const_u32_.emplace(ins.result_id, word(ins, 3));
                    }
                }
                // Decorations such as NonUniform belong to one instruction, so decorated values are never shared.
                decorated_.assign(bound_, 0u);
                for (const auto& ins : m.insts)
                {
                    if (ins.opcode == spv::OpDecorate || ins.opcode == spv::OpDecorateId ||
                        ins.opcode == spv::OpDecorateString)
                    {
                        decorated_[word(ins, 1)] = 1u;
                        if (ins.opcode == spv::OpDecorate && word(ins, 2) == spv::DecorationVolatile)
                        {
                            volatile_.push_back(word(ins, 1));
                        }
                    }
                }
            }

            bool run(std::vector<uint32_t>& out, SsaPromoteStats* stats)
            {
                findVariables();
                for (size_t i = 0; i < m_.insts.size();)
                {
                    if (m_.insts[i].opcode != spv::OpFunction)
                    {
                        ++i;
                        continue;
                    }
                    size_t end = i;
                    while (end < m_.insts.size() && m_.insts[end].opcode != spv::OpFunctionEnd) ++end;
                    processFunction(i, end);
                    i = end + 1u;
                }
                removeTrivialPhis();
                mergeCongruentPhis();
                markLive();
                emit(out);
                if (stats != nullptr)
                {
                    for (const auto& v : vars_) (v.promoted ? stats->promoted : stats->kept)++;
                    for (const auto& p : phis_) stats->phis += (p.live && !p.removed) ? 1u : 0u;
                    stats->shared = shared_;
                    stats->removed = removed_;
                }
                return true;
            }

            // After run(): the promoted variables with an emitted phi of more than max_operands operands, sorted.
            std::vector<uint32_t> widePhiVariables(uint32_t max_operands) const
            {
                std::vector<uint32_t> out;
                for (const auto& p : phis_)
                {
                    if (p.live && !p.removed && p.num_ops > max_operands) out.push_back(vars_[p.var].id);
                }
                std::sort(out.begin(), out.end());
                out.erase(std::unique(out.begin(), out.end()), out.end());
                return out;
            }

        private:
            struct Variable
            {
                uint32_t id{0};
                uint32_t type{0}; // pointee
                uint32_t init{0}; // 0 without an initializer
                bool promoted{true};
                bool scalar_mem{true}; // only plain OpLoad/OpStore (no address-taking), safe for local forwarding
                bool global{false};    // loaded in some block before being stored there
            };

            struct Phi
            {
                uint32_t id{0};
                uint32_t var{0};
                uint32_t block{0}; // function-local block index
                uint32_t ops{0};   // into phi_ops_ / phi_preds_, one per predecessor
                uint32_t num_ops{0};
                bool removed{false};
                bool live{false};
            };

            struct VnEntry
            {
                uint64_t hash;
                uint32_t inst;
            };

            uint32_t word(const Instruction& ins, uint32_t k) const { return words_[ins.offset + k]; }

            uint32_t newId()
            {
                const uint32_t id = bound_++;
                repl_.push_back(0u);
                var_of_id_.push_back(kNone);
                phi_of_id_.push_back(kNone);
                def_inst_.push_back(kNone);
                decorated_.push_back(0u);
                return id;
            }

            uint32_t resolve(uint32_t id)
            {
                uint32_t r = id;
                while (repl_[r] != 0u) r = repl_[r];
                while (repl_[id] != 0u && repl_[id] != r)
                {
                    const uint32_t next = repl_[id];
                    repl_[id] = r;
                    id = next;
                }
                return r;
            }

            uint32_t undef(uint32_t type)
            {
                auto [it, inserted] = undefs_.try_emplace(type, 0u);
                if (inserted)
                {
                    it->second = newId();
                    undef_order_.push_back(type);
                }
                return it->second;
            }

            bool isPointerUse(const Instruction& ins, uint32_t pos) const
            {
                const uint32_t rel = pos - ins.offset;
                return (ins.opcode == spv::OpLoad && rel == 3u && ins.num_words == 4u) ||
                       (ins.opcode == spv::OpStore && rel == 1u && ins.num_words == 3u);
            }

            static bool isAnnotation(uint16_t op)
            {
                return op == spv::OpName || op == spv::OpDecorate || op == spv::OpDecorateString ||
                       op == spv::OpDecorateId;
            }

            void findVariables()
            {
                std::unordered_map<uint32_t, uint32_t> pointee;
                for (const auto& ins : m_.insts)
                {
                    if (ins.opcode == spv::OpTypePointer)
                    {
                        pointee[ins.result_id] = word(ins, 3);
                    }
                    else if (ins.opcode == spv::OpVariable && word(ins, 3) == spv::StorageClassFunction)
                    {
                        Variable v;
                        v.id = ins.result_id;
                        v.type = pointee[ins.type_id];
                        v.init = (ins.num_words > 4u) ? word(ins, 4) : 0u;
                        v.promoted = !std::binary_search(keep_.begin(), keep_.end(), v.id);
                        var_of_id_[v.id] = static_cast<uint32_t>(vars_.size());
                        vars_.push_back(v);
                    }
                }
                for (const auto& ins : m_.insts)
                {
                    for (uint32_t k = ins.ids_begin; k < ins.ids_end; ++k)
                    {
                        const uint32_t pos = m_.id_positions[k];
                        const uint32_t v = var_of_id_[words_[pos]];
                        if (v != kNone && !isPointerUse(ins, pos) && !isAnnotation(ins.opcode))
                        {
                            vars_[v].promoted = false;
                            vars_[v].scalar_mem = false;
                        }
                    }
                }
            }

            uint32_t promotedVar(uint32_t ptr) const
            {
                const uint32_t v = var_of_id_[ptr];
                return (v != kNone && vars_[v].promoted) ? v : kNone;
            }

            uint32_t keptScalarVar(uint32_t ptr) const
            {
                const uint32_t v = var_of_id_[ptr];
                return (v != kNone && !vars_[v].promoted && vars_[v].scalar_mem) ? v : kNone;
            }

            // Per function: blocks, CFG, dominators, phi placement and renaming.
            void processFunction(size_t fbeg, size_t fend)
            {
                std::vector<uint32_t> block_first; // instruction index of each OpLabel
                std::vector<uint32_t> block_last;  // its terminator
                std::unordered_map<uint32_t, uint32_t> block_of_label;
                for (size_t i = fbeg; i < fend; ++i)
                {
                    const auto& ins = m_.insts[i];
                    if (ins.opcode == spv::OpLabel)
                    {
                        block_of_label.emplace(ins.result_id, static_cast<uint32_t>(block_first.size()));
                        block_first.push_back(static_cast<uint32_t>(i));
                        block_last.push_back(static_cast<uint32_t>(i));
                    }
                    else if (isTerminator(ins.opcode) && !block_first.empty())
                    {
                        block_last.back() = static_cast<uint32_t>(i);
                    }
                }
                const auto nb = static_cast<uint32_t>(block_first.size());
                if (nb == 0u) return;

                // Successors (each target once per block) and predecessors.
                std::vector<std::pair<uint32_t, uint32_t>> edges;
                for (uint32_t b = 0; b < nb; ++b)
                {
                    const auto& t = m_.insts[block_last[b]];
                    const size_t first_edge = edges.size();
                    const auto add = [&](uint32_t label) {
                        const auto it = block_of_label.find(label);
                        if (it == block_of_label.end()) return;
                        for (size_t e = first_edge; e < edges.size(); ++e)
                        {
                            if (edges[e].second == it->second) return;
                        }
                        edges.emplace_back(b, it->second);
                    };
                    if (t.opcode == spv::OpBranch)
                    {
                        add(word(t, 1));
                    }
                    else if (t.opcode == spv::OpBranchConditional)
                    {
                        add(word(t, 2));
                        add(word(t, 3));
                    }
                    else if (t.opcode == spv::OpSwitch)
                    {
                        // Every id operand after the selector is a label.
                        for (uint32_t k = t.ids_begin + 1u; k < t.ids_end; ++k) add(words_[m_.id_positions[k]]);
                    }
                }
                std::vector<std::pair<uint32_t, uint32_t>> rev;
                rev.reserve(edges.size());
                for (const auto& e : edges) rev.emplace_back(e.second, e.first);
                const Csr succ = buildCsr(nb, edges);
                const Csr pred = buildCsr(nb, rev);

                // Reverse postorder from the entry block.
                std::vector<uint32_t> rpo_num(nb, kNone);
                std::vector<uint32_t> order;
                order.reserve(nb);
                {
                    std::vector<uint8_t> seen(nb, 0u);
                    std::vector<std::pair<uint32_t, uint32_t>> stack{{0u, 0u}};
                    seen[0] = 1u;
                    while (!stack.empty())
                    {
                        auto& [b, k] = stack.back();
                        if (k < succ.size(b))
                        {
                            const uint32_t s = succ.at(b)[k++];
                            if (!seen[s])
                            {
                                seen[s] = 1u;
                                stack.emplace_back(s, 0u);
                            }
                            continue;
                        }
                        order.push_back(b);
                        stack.pop_back();
                    }
                    std::reverse(order.begin(), order.end());
                    for (uint32_t i = 0; i < order.size(); ++i) rpo_num[order[i]] = i;
                }

                // Dominators (Cooper, Harvey, Kennedy).
                std::vector<uint32_t> idom(nb, kNone);
                idom[0] = 0u;
                const auto intersect = [&](uint32_t a, uint32_t b) {
                    while (a != b)
                    {
                        while (rpo_num[a] > rpo_num[b]) a = idom[a];
                        while (rpo_num[b] > rpo_num[a]) b = idom[b];
                    }
                    return a;
                };
                for (bool changed = true; changed;)
                {
                    changed = false;
                    for (size_t i = 1; i < order.size(); ++i)
                    {
                        const uint32_t b = order[i];
                        uint32_t nd = kNone;
                        for (uint32_t k = 0; k < pred.size(b); ++k)
                        {
                            const uint32_t p = pred.at(b)[k];
                            if (idom[p] == kNone) continue;
                            nd = (nd == kNone) ? p : intersect(p, nd);
                        }
                        if (nd != idom[b])
                        {
                            idom[b] = nd;
                            changed = true;
                        }
                    }
                }
                const auto reachable = [&](uint32_t b) { return rpo_num[b] != kNone; };

                // Dominance frontiers.
                std::vector<std::vector<uint32_t>> df(nb);
                for (uint32_t b : order)
                {
                    uint32_t reachable_preds = 0;
                    for (uint32_t k = 0; k < pred.size(b); ++k) reachable_preds += reachable(pred.at(b)[k]) ? 1u : 0u;
                    if (reachable_preds < 2u) continue;
                    for (uint32_t k = 0; k < pred.size(b); ++k)
                    {
                        uint32_t r = pred.at(b)[k];
                        if (!reachable(r)) continue;
                        while (r != idom[b])
                        {
                            if (df[r].empty() || df[r].back() != b) df[r].push_back(b);
                            r = idom[r];
                        }
                    }
                }

                // Def blocks and upward-exposed loads of the promoted variables.
                std::vector<uint32_t> fn_vars;
                std::vector<std::pair<uint32_t, uint32_t>> defs; // (var, block)
                {
                    std::vector<uint32_t> stored_in(vars_.size(), kNone);
                    for (uint32_t j = block_first[0]; j <= block_last[0]; ++j)
                    {
                        const auto& ins = m_.insts[j];
                        if (ins.opcode == spv::OpVariable && promotedVar(ins.result_id) != kNone)
                        {
                            fn_vars.push_back(var_of_id_[ins.result_id]);
                        }
                    }
                    for (uint32_t b : order)
                    {
                        for (uint32_t j = block_first[b]; j <= block_last[b]; ++j)
                        {
                            const auto& ins = m_.insts[j];
                            if (ins.opcode == spv::OpLoad)
                            {
                                const uint32_t v = promotedVar(word(ins, 3));
                                if (v != kNone && stored_in[v] != b) vars_[v].global = true;
                            }
                            else if (ins.opcode == spv::OpStore)
                            {
                                const uint32_t v = promotedVar(word(ins, 1));
                                if (v != kNone && stored_in[v] != b)
                                {
                                    stored_in[v] = b;
                                    defs.emplace_back(v, b);
                                }
                            }
                        }
                    }
                }

                // Phi placement on the iterated dominance frontiers of each variable's stores.
                std::vector<uint32_t> phi_first(nb + 1u, 0u);
                std::vector<std::pair<uint32_t, uint32_t>> block_phi_list; // (block, phi index)
                {
                    std::stable_sort(defs.begin(), defs.end(),
                                     [](const auto& a, const auto& b) { return a.first < b.first; });
                    std::vector<uint32_t> has_phi(nb, kNone), queued(nb, kNone), work;
                    for (size_t d = 0; d < defs.size();)
                    {
                        const uint32_t v = defs[d].first;
                        size_t e = d;
                        work.clear();
                        for (; e < defs.size() && defs[e].first == v; ++e)
                        {
                            queued[defs[e].second] = v;
                            work.push_back(defs[e].second);
                        }
                        d = e;
                        if (!vars_[v].global) continue;
                        while (!work.empty())
                        {
                            const uint32_t x = work.back();
                            work.pop_back();
                            for (uint32_t y : df[x])
                            {
                                if (has_phi[y] == v) continue;
                                has_phi[y] = v;
                                block_phi_list.emplace_back(y, static_cast<uint32_t>(phis_.size()));
                                Phi p;
                                p.id = newId();
                                p.var = v;
                                p.block = y;
                                p.ops = static_cast<uint32_t>(phi_ops_.size());
                                p.num_ops = pred.size(y);
                                const uint32_t u = undef(vars_[v].type);
                                for (uint32_t k = 0; k < p.num_ops; ++k)
                                {
                                    phi_ops_.push_back(u);
                                    phi_preds_.push_back(m_.insts[block_first[pred.at(y)[k]]].result_id);
                                }
                                phi_of_id_[p.id] = static_cast<uint32_t>(phis_.size());
                                phis_.push_back(p);
                                if (queued[y] != v)
                                {
                                    queued[y] = v;
                                    work.push_back(y);
                                }
                            }
                        }
                    }
                }
                const Csr block_phis = buildCsr(nb, block_phi_list);

                // Renaming over the dominator tree.
                std::vector<std::pair<uint32_t, uint32_t>> tree_edges;
                for (uint32_t b : order)
                {
                    if (b != 0u) tree_edges.emplace_back(idom[b], b);
                }
                const Csr children = buildCsr(nb, tree_edges);
                std::vector<uint32_t> cur(vars_.size(), 0u);
                for (uint32_t v : fn_vars) cur[v] = vars_[v].init != 0u ? vars_[v].init : undef(vars_[v].type);
                std::vector<std::pair<uint32_t, uint32_t>> undo;
                struct Visit
                {
                    uint32_t block;
                    bool leave;
                    size_t undo_mark;
                    size_t vn_mark;
                };
                std::vector<Visit> stack{{0u, false, 0u, 0u}};
                const auto set_cur = [&](uint32_t v, uint32_t value) {
                    undo.emplace_back(v, cur[v]);
                    cur[v] = value;
                };
                std::vector<uint32_t> local_val(vars_.size(), 0u);
                std::vector<uint32_t> local_last_store(vars_.size(), kNone);
                std::vector<uint32_t> local_touched;
                const auto touch_local = [&](uint32_t v) {
                    if (local_val[v] == 0u && local_last_store[v] == kNone) local_touched.push_back(v);
                };
                vn_.clear();
                vn_undo_.clear();
                while (!stack.empty())
                {
                    const Visit at = stack.back();
                    const uint32_t b = at.block;
                    stack.pop_back();
                    if (at.leave)
                    {
                        while (undo.size() > at.undo_mark)
                        {
                            cur[undo.back().first] = undo.back().second;
                            undo.pop_back();
                        }
                        vnUnwind(at.vn_mark);
                        continue;
                    }
                    stack.push_back({b, true, undo.size(), vn_undo_.size()});
                    block_vn_.clear();
                    for (const uint32_t v : local_touched)
                    {
                        local_val[v] = 0u;
                        local_last_store[v] = kNone;
                    }
                    local_touched.clear();
                    if (b == 0u)
                    {
                        for (uint32_t v : fn_vars)
                        {
                            if (!vars_[v].promoted && vars_[v].scalar_mem && vars_[v].init != 0u)
                            {
                                touch_local(v);
                                local_val[v] = vars_[v].init;
                            }
                        }
                    }
                    for (uint32_t k = 0; k < block_phis.size(b); ++k)
                    {
                        const Phi& p = phis_[block_phis.at(b)[k]];
                        set_cur(p.var, p.id);
                    }
                    for (uint32_t j = block_first[b]; j <= block_last[b]; ++j)
                    {
                        const auto& ins = m_.insts[j];
                        if (ins.opcode == spv::OpLoad && ins.num_words == 4u)
                        {
                            if (const uint32_t v = promotedVar(word(ins, 3)); v != kNone)
                            {
                                repl_[ins.result_id] = cur[v];
                            }
                            else if (const uint32_t kv = keptScalarVar(word(ins, 3)); kv != kNone)
                            {
                                if (local_val[kv] != 0u)
                                {
                                    repl_[ins.result_id] = local_val[kv];
                                }
                                else
                                {
                                    touch_local(kv);
                                    local_val[kv] = ins.result_id;
                                }
                            }
                        }
                        else if (ins.opcode == spv::OpStore && ins.num_words == 3u)
                        {
                            if (const uint32_t v = promotedVar(word(ins, 1)); v != kNone)
                            {
                                set_cur(v, resolve(word(ins, 2)));
                            }
                            else if (const uint32_t kv = keptScalarVar(word(ins, 1)); kv != kNone)
                            {
                                const uint32_t val = resolve(word(ins, 2));
                                if (local_val[kv] == val)
                                {
                                    dead_store_[j] = 1u;
                                }
                                else
                                {
                                    if (local_last_store[kv] != kNone)
                                    {
                                        dead_store_[local_last_store[kv]] = 1u;
                                    }
                                    touch_local(kv);
                                    local_val[kv] = val;
                                    local_last_store[kv] = j;
                                }
                            }
                        }
                        if (ins.result_id != 0u && repl_[ins.result_id] == 0u)
                        {
                            if (!simplifyInst(j)) valueNumber(j);
                        }
                    }
                    for (const auto& e : block_vn_) vnErase(e);
                    const uint32_t label = m_.insts[block_first[b]].result_id;
                    for (uint32_t k = 0; k < succ.size(b); ++k)
                    {
                        const uint32_t s = succ.at(b)[k];
                        for (uint32_t q = 0; q < block_phis.size(s); ++q)
                        {
                            const Phi& p = phis_[block_phis.at(s)[q]];
                            for (uint32_t o = 0; o < p.num_ops; ++o)
                            {
                                if (phi_preds_[p.ops + o] == label) phi_ops_[p.ops + o] = cur[p.var];
                            }
                        }
                    }
                    for (uint32_t k = 0; k < children.size(b); ++k) stack.push_back({children.at(b)[k], false, 0u, 0u});
                }

                // Loads in unreachable blocks never execute.
                for (uint32_t b = 0; b < nb; ++b)
                {
                    if (reachable(b)) continue;
                    for (uint32_t j = block_first[b]; j <= block_last[b]; ++j)
                    {
                        const auto& ins = m_.insts[j];
                        if (ins.opcode == spv::OpLoad)
                        {
                            if (const uint32_t v = promotedVar(word(ins, 3)); v != kNone)
                            {
                                repl_[ins.result_id] = undef(vars_[v].type);
                            }
                        }
                    }
                }
                for (uint32_t b = 0; b < nb; ++b)
                {
                    for (uint32_t k = 0; k < block_phis.size(b); ++k)
                    {
                        block_phis_by_label_.emplace(m_.insts[block_first[b]].result_id, block_phis.at(b)[k]);
                    }
                }
            }

            // A phi whose operands are itself or one other value (undefined operands, from unreachable
            // predecessors, may take that value) is that value.
            void removeTrivialPhis()
            {
                std::vector<uint8_t> undef_id(bound_, 0u);
                for (const auto& [type, u] : undefs_) undef_id[u] = 1u;
                std::vector<std::pair<uint32_t, uint32_t>> uses; // (used phi, user phi)
                for (uint32_t i = 0; i < phis_.size(); ++i)
                {
                    const Phi& p = phis_[i];
                    for (uint32_t o = 0; o < p.num_ops; ++o)
                    {
                        const uint32_t r = resolve(phi_ops_[p.ops + o]);
                        if (phi_of_id_[r] != kNone && r != p.id) uses.emplace_back(phi_of_id_[r], i);
                    }
                }
                const Csr users = buildCsr(static_cast<uint32_t>(phis_.size()), uses);
                std::vector<uint32_t> work(phis_.size());
                for (uint32_t i = 0; i < work.size(); ++i) work[i] = static_cast<uint32_t>(work.size()) - 1u - i;
                while (!work.empty())
                {
                    const uint32_t i = work.back();
                    work.pop_back();
                    Phi& p = phis_[i];
                    if (p.removed) continue;
                    uint32_t same = 0u;
                    bool trivial = true;
                    for (uint32_t o = 0; o < p.num_ops; ++o)
                    {
                        const uint32_t r = resolve(phi_ops_[p.ops + o]);
                        if (r == p.id || r == same || undef_id[r] != 0u) continue;
                        if (same != 0u)
                        {
                            trivial = false;
                            break;
                        }
                        same = r;
                    }
                    if (!trivial) continue;
                    p.removed = true;
                    repl_[p.id] = (same != 0u) ? same : undef(vars_[p.var].type);
                    for (uint32_t k = 0; k < users.size(i); ++k) work.push_back(users.at(i)[k]);
                }
            }

            // Phis of one block whose operands agree on every edge, values or phis of one class, are one value
            // (two registers carrying a copy around a loop). Classes start optimistic, by block and type, and split
            // until stable; a split re-examines only the classes of the phis using the moved ones. RADV keeps each
            // copy live in its own register: in the RT shadow traces that was most of the VGPR spilling.
            void mergeCongruentPhis()
            {
                // Initial classes: block, type and predecessor list.
                std::vector<uint32_t> order;
                for (uint32_t i = 0; i < phis_.size(); ++i)
                {
                    if (!phis_[i].removed) order.push_back(i);
                }
                const auto initial_less = [&](uint32_t x, uint32_t y) {
                    const Phi& a = phis_[x];
                    const Phi& b = phis_[y];
                    if (a.block != b.block) return a.block < b.block;
                    if (vars_[a.var].type != vars_[b.var].type) return vars_[a.var].type < vars_[b.var].type;
                    if (a.num_ops != b.num_ops) return a.num_ops < b.num_ops;
                    return std::lexicographical_compare(phi_preds_.begin() + a.ops, phi_preds_.begin() + a.ops + a.num_ops,
                                                        phi_preds_.begin() + b.ops, phi_preds_.begin() + b.ops + b.num_ops);
                };
                std::stable_sort(order.begin(), order.end(), initial_less);
                std::vector<uint32_t> cls(phis_.size(), kNone);
                std::vector<std::vector<uint32_t>> members;
                for (size_t k = 0; k < order.size();)
                {
                    size_t e = k + 1u;
                    while (e < order.size() && !initial_less(order[k], order[e])) ++e;
                    // Only phis sharing a block and type with another can merge; the rest stand for themselves.
                    if (e - k >= 2u)
                    {
                        const auto c = static_cast<uint32_t>(members.size());
                        members.emplace_back(order.begin() + static_cast<std::ptrdiff_t>(k),
                                             order.begin() + static_cast<std::ptrdiff_t>(e));
                        for (size_t m = k; m < e; ++m) cls[order[m]] = c;
                    }
                    k = e;
                }
                if (members.empty()) return;

                // An operand as the refinement sees it: a candidate phi by its class, anything else by its id.
                constexpr uint32_t kPhiClass = 0x80000000u;
                const auto operand = [&](uint32_t i, uint32_t o) {
                    const uint32_t r = resolve(phi_ops_[phis_[i].ops + o]);
                    const uint32_t q = phi_of_id_[r];
                    return q != kNone && cls[q] != kNone ? kPhiClass | cls[q] : r;
                };
                std::vector<std::pair<uint32_t, uint32_t>> uses; // (used candidate, user candidate)
                for (const auto& ms : members)
                {
                    for (const uint32_t i : ms)
                    {
                        for (uint32_t o = 0; o < phis_[i].num_ops; ++o)
                        {
                            const uint32_t q = phi_of_id_[resolve(phi_ops_[phis_[i].ops + o])];
                            if (q != kNone && cls[q] != kNone && q != i) uses.emplace_back(q, i);
                        }
                    }
                }
                const Csr users = buildCsr(static_cast<uint32_t>(phis_.size()), uses);
                std::vector<uint32_t> work(members.size());
                std::vector<uint8_t> queued(members.size(), 1u);
                for (uint32_t c = 0; c < work.size(); ++c) work[c] = c;
                const auto ops_less = [&](uint32_t x, uint32_t y) {
                    for (uint32_t o = 0; o < phis_[x].num_ops; ++o)
                    {
                        const uint32_t a = operand(x, o);
                        const uint32_t b = operand(y, o);
                        if (a != b) return a < b;
                    }
                    return false;
                };
                while (!work.empty())
                {
                    const uint32_t c = work.back();
                    work.pop_back();
                    queued[c] = 0u;
                    std::vector<uint32_t>& ms = members[c];
                    if (ms.size() < 2u) continue;
                    std::stable_sort(ms.begin(), ms.end(), ops_less);
                    size_t first_end = 1u;
                    while (first_end < ms.size() && !ops_less(ms[0], ms[first_end])) ++first_end;
                    if (first_end == ms.size()) continue;
                    // Split: the first group keeps the class, every other group takes a new one.
                    std::vector<uint32_t> moved(ms.begin() + static_cast<std::ptrdiff_t>(first_end), ms.end());
                    ms.resize(first_end);
                    for (size_t k = 0; k < moved.size();)
                    {
                        size_t e = k + 1u;
                        while (e < moved.size() && !ops_less(moved[k], moved[e])) ++e;
                        const auto nc = static_cast<uint32_t>(members.size());
                        members.emplace_back(moved.begin() + static_cast<std::ptrdiff_t>(k),
                                             moved.begin() + static_cast<std::ptrdiff_t>(e));
                        queued.push_back(0u);
                        for (size_t m = k; m < e; ++m) cls[moved[m]] = nc;
                        k = e;
                    }
                    // Users of either side now see different operands.
                    const auto requeue = [&](uint32_t i) {
                        for (uint32_t u = 0; u < users.size(i); ++u)
                        {
                            const uint32_t uc = cls[users.at(i)[u]];
                            if (queued[uc] == 0u)
                            {
                                queued[uc] = 1u;
                                work.push_back(uc);
                            }
                        }
                    };
                    for (const uint32_t i : members[c]) requeue(i);
                    for (const uint32_t i : moved) requeue(i);
                }
                for (const auto& ms : members)
                {
                    for (size_t k = 1; k < ms.size(); ++k)
                    {
                        Phi& p = phis_[ms[k]];
                        p.removed = true;
                        repl_[p.id] = phis_[ms[0]].id;
                        ++shared_;
                    }
                }
            }

            PureKind purity(const Instruction& ins) const
            {
                PureKind k = classify(ins.opcode);
                if (ins.opcode == spv::OpLoad)
                {
                    if (ins.num_words != 4u) return PureKind::effect; // memory operands (Volatile, ...)
                    // Input, push constant and descriptor reads cannot change during an invocation, except
                    // Volatile builtins (HelperInvocation after a demote).
                    const uint32_t ptr = word(ins, 3);
                    const uint32_t d = def_inst_[ptr];
                    const auto cls = (d != kNone) ? pointer_class_.find(m_.insts[d].type_id) : pointer_class_.end();
                    if (cls != pointer_class_.end() &&
                        std::find(volatile_.begin(), volatile_.end(), ptr) == volatile_.end() &&
                        (cls->second == spv::StorageClassInput || cls->second == spv::StorageClassPushConstant ||
                         cls->second == spv::StorageClassUniformConstant))
                    {
                        k = PureKind::global;
                    }
                }
                if (ins.opcode == spv::OpExtInst)
                {
                    const uint32_t d = def_inst_[word(ins, 3)];
                    if (d == kNone || !glslImport(m_.insts[d])) return PureKind::effect;
                }
                return k;
            }

            bool glslImport(const Instruction& ins) const
            {
                if (ins.opcode != spv::OpExtInstImport) return false;
                const char* name = reinterpret_cast<const char*>(&words_[ins.offset + 2u]);
                const size_t max = (ins.num_words - 2u) * sizeof(uint32_t);
                return std::string_view(name, strnlen(name, max)) == "GLSL.std.450";
            }

            // Words that identify an instruction's value: opcode, type and operands (ids resolved), no result id.
            void valueKey(const Instruction& ins, std::vector<uint32_t>& key)
            {
                key.assign(words_.begin() + ins.offset, words_.begin() + ins.offset + ins.num_words);
                for (uint32_t k = ins.ids_begin; k < ins.ids_end; ++k)
                {
                    const uint32_t pos = m_.id_positions[k];
                    key[pos - ins.offset] = resolve(words_[pos]);
                }
                key[ins.type_id != 0u ? 2u : 1u] = 0u;
            }

            bool simplifyInst(uint32_t j)
            {
                const auto& ins = m_.insts[j];
                if (decorated_[ins.result_id]) return false;
                uint32_t r = 0u;
                switch (ins.opcode)
                {
                case spv::OpSelect:
                {
                    if (ins.num_words != 6u) break;
                    const uint32_t c = resolve(word(ins, 3));
                    const uint32_t t = resolve(word(ins, 4));
                    const uint32_t f = resolve(word(ins, 5));
                    if (c == const_true_id_ && const_true_id_ != 0u) r = t;
                    else if (c == const_false_id_ && const_false_id_ != 0u) r = f;
                    else if (t == f) r = t;
                    break;
                }
                case spv::OpLogicalNot:
                {
                    if (ins.num_words != 4u) break;
                    const uint32_t x = resolve(word(ins, 3));
                    if (x == const_true_id_ && const_false_id_ != 0u) r = const_false_id_;
                    else if (x == const_false_id_ && const_true_id_ != 0u) r = const_true_id_;
                    else if (def_inst_[x] != kNone && m_.insts[def_inst_[x]].opcode == spv::OpLogicalNot &&
                             m_.insts[def_inst_[x]].num_words == 4u)
                    {
                        r = resolve(word(m_.insts[def_inst_[x]], 3));
                    }
                    break;
                }
                case spv::OpLogicalAnd:
                {
                    if (ins.num_words != 5u) break;
                    const uint32_t a = resolve(word(ins, 3));
                    const uint32_t b = resolve(word(ins, 4));
                    if (a == const_true_id_ && const_true_id_ != 0u) r = b;
                    else if (b == const_true_id_ && const_true_id_ != 0u) r = a;
                    else if ((a == const_false_id_ || b == const_false_id_) && const_false_id_ != 0u)
                    {
                        r = const_false_id_;
                    }
                    else if (a == b) r = a;
                    break;
                }
                case spv::OpLogicalOr:
                {
                    if (ins.num_words != 5u) break;
                    const uint32_t a = resolve(word(ins, 3));
                    const uint32_t b = resolve(word(ins, 4));
                    if (a == const_false_id_ && const_false_id_ != 0u) r = b;
                    else if (b == const_false_id_ && const_false_id_ != 0u) r = a;
                    else if ((a == const_true_id_ || b == const_true_id_) && const_true_id_ != 0u) r = const_true_id_;
                    else if (a == b) r = a;
                    break;
                }
                case spv::OpIEqual:
                case spv::OpINotEqual:
                {
                    if (ins.num_words != 5u || ins.type_id != bool_type_id_ || const_true_id_ == 0u ||
                        const_false_id_ == 0u)
                    {
                        break;
                    }
                    const uint32_t a = resolve(word(ins, 3));
                    const uint32_t b = resolve(word(ins, 4));
                    const bool is_eq = (ins.opcode == spv::OpIEqual);
                    if (a == b)
                    {
                        r = is_eq ? const_true_id_ : const_false_id_;
                    }
                    else
                    {
                        const auto ca = const_u32_.find(a);
                        const auto cb = const_u32_.find(b);
                        if (ca != const_u32_.end() && cb != const_u32_.end())
                        {
                            const bool eq = (ca->second == cb->second);
                            r = (eq == is_eq) ? const_true_id_ : const_false_id_;
                        }
                    }
                    break;
                }
                case spv::OpBitcast:
                {
                    if (ins.num_words != 4u) break;
                    const uint32_t x = resolve(word(ins, 3));
                    const uint32_t dx = def_inst_[x];
                    if (dx != kNone)
                    {
                        const auto& di = m_.insts[dx];
                        if (di.type_id == ins.type_id)
                        {
                            r = x;
                        }
                        else if (di.opcode == spv::OpBitcast && di.num_words == 4u)
                        {
                            const uint32_t orig = resolve(word(di, 3));
                            if (def_inst_[orig] != kNone && m_.insts[def_inst_[orig]].type_id == ins.type_id)
                            {
                                r = orig;
                            }
                        }
                    }
                    break;
                }
                case spv::OpGroupNonUniformAny:
                {
                    if (ins.num_words != 5u) break;
                    const uint32_t pred = resolve(word(ins, 4));
                    if (pred == const_true_id_ && const_true_id_ != 0u) r = const_true_id_;
                    else if (pred == const_false_id_ && const_false_id_ != 0u) r = const_false_id_;
                    break;
                }
                default:
                    break;
                }
                if (r == 0u) return false;
                repl_[ins.result_id] = r;
                ++shared_;
                return true;
            }

            void valueNumber(uint32_t j)
            {
                const auto& ins = m_.insts[j];
                const PureKind k = purity(ins);
                if ((k != PureKind::global && k != PureKind::block) || decorated_[ins.result_id]) return;
                valueKey(ins, key_);
                const uint64_t h = fnv1a(key_);
                const auto [lo, hi] = vn_.equal_range(h);
                for (auto it = lo; it != hi; ++it)
                {
                    valueKey(m_.insts[it->second], other_key_);
                    if (other_key_ == key_)
                    {
                        repl_[ins.result_id] = m_.insts[it->second].result_id;
                        ++shared_;
                        return;
                    }
                }
                vn_.emplace(h, j);
                (k == PureKind::block ? block_vn_ : vn_undo_).push_back({h, j});
            }

            void vnErase(const VnEntry& e)
            {
                const auto [lo, hi] = vn_.equal_range(e.hash);
                for (auto it = lo; it != hi; ++it)
                {
                    if (it->second == e.inst)
                    {
                        vn_.erase(it);
                        return;
                    }
                }
            }

            void vnUnwind(size_t mark)
            {
                while (vn_undo_.size() > mark)
                {
                    vnErase(vn_undo_.back());
                    vn_undo_.pop_back();
                }
            }

            bool promotedAccess(const Instruction& ins) const
            {
                if (ins.opcode == spv::OpVariable) return promotedVar(ins.result_id) != kNone;
                if (ins.opcode == spv::OpLoad && ins.num_words == 4u) return promotedVar(word(ins, 3)) != kNone;
                if (ins.opcode == spv::OpStore && ins.num_words == 3u) return promotedVar(word(ins, 1)) != kNone;
                return false;
            }

            bool dropped(uint32_t i) const
            {
                const auto& ins = m_.insts[i];
                if (isAnnotation(ins.opcode))
                {
                    const uint32_t d = def_inst_[word(ins, 1)];
                    return promotedVar(word(ins, 1)) != kNone || (d != kNone && in_function_[d] && !live_[d]);
                }
                return in_function_[i] && !live_[i];
            }

            // Keeps what has effects and what it uses; promoted accesses, shared values and unused pure instructions
            // go.
            void markLive()
            {
                live_.assign(m_.insts.size(), 0u);
                std::vector<uint32_t> work, phi_work;
                const auto use = [&](uint32_t id) {
                    const uint32_t r = resolve(id);
                    if (const uint32_t p = phi_of_id_[r]; p != kNone)
                    {
                        if (!phis_[p].live)
                        {
                            phis_[p].live = true;
                            phi_work.push_back(p);
                        }
                        return;
                    }
                    const uint32_t d = def_inst_[r];
                    if (d != kNone && in_function_[d] && !live_[d])
                    {
                        live_[d] = 1u;
                        work.push_back(d);
                    }
                };
                const auto replaced = [&](const Instruction& ins) {
                    return ins.result_id != 0u && repl_[ins.result_id] != 0u;
                };
                const auto kept_scalar_load = [&](const Instruction& ins) {
                    return ins.opcode == spv::OpLoad && ins.num_words == 4u && keptScalarVar(word(ins, 3)) != kNone;
                };
                for (uint32_t i = 0; i < m_.insts.size(); ++i)
                {
                    const auto& ins = m_.insts[i];
                    if (!in_function_[i] || promotedAccess(ins) || dead_store_[i] != 0u || replaced(ins)) continue;
                    if (ins.opcode == spv::OpLabel || ins.opcode == spv::OpFunctionParameter ||
                        ins.opcode == spv::OpVariable ||
                        (purity(ins) == PureKind::effect && !kept_scalar_load(ins)))
                    {
                        live_[i] = 1u;
                        work.push_back(i);
                    }
                }
                while (!work.empty() || !phi_work.empty())
                {
                    if (!work.empty())
                    {
                        const auto& ins = m_.insts[work.back()];
                        work.pop_back();
                        for (uint32_t k = ins.ids_begin; k < ins.ids_end; ++k) use(words_[m_.id_positions[k]]);
                        continue;
                    }
                    const Phi& p = phis_[phi_work.back()];
                    phi_work.pop_back();
                    for (uint32_t o = 0; o < p.num_ops; ++o) use(phi_ops_[p.ops + o]);
                }
                for (uint32_t i = 0; i < m_.insts.size(); ++i)
                {
                    const auto& ins = m_.insts[i];
                    if (in_function_[i] && !live_[i] && !promotedAccess(ins) && !replaced(ins)) ++removed_;
                }
            }

            void emit(std::vector<uint32_t>& out)
            {
                out.clear();
                out.reserve(words_.size());
                out.insert(out.end(), words_.begin(), words_.begin() + kHeaderWords);
                bool undefs_done = false;
                for (uint32_t i = 0; i < m_.insts.size(); ++i)
                {
                    const auto& ins = m_.insts[i];
                    if (ins.opcode == spv::OpFunction && !undefs_done)
                    {
                        undefs_done = true;
                        for (const uint32_t type : undef_order_)
                        {
                            out.insert(out.end(), {(3u << 16) | spv::OpUndef, type, undefs_.at(type)});
                        }
                    }
                    if (dropped(i)) continue;
                    const size_t at = out.size();
                    out.insert(out.end(), words_.begin() + ins.offset, words_.begin() + ins.offset + ins.num_words);
                    for (uint32_t k = ins.ids_begin; k < ins.ids_end; ++k)
                    {
                        const uint32_t pos = m_.id_positions[k];
                        out[at + (pos - ins.offset)] = resolve(words_[pos]);
                    }
                    if (ins.opcode == spv::OpLabel)
                    {
                        const auto [lo, hi] = block_phis_by_label_.equal_range(ins.result_id);
                        for (auto it = lo; it != hi; ++it)
                        {
                            const Phi& p = phis_[it->second];
                            if (p.removed || !p.live) continue;
                            out.push_back(((3u + 2u * p.num_ops) << 16) | spv::OpPhi);
                            out.push_back(vars_[p.var].type);
                            out.push_back(p.id);
                            for (uint32_t o = 0; o < p.num_ops; ++o)
                            {
                                out.push_back(resolve(phi_ops_[p.ops + o]));
                                out.push_back(phi_preds_[p.ops + o]);
                            }
                        }
                    }
                }
                out[3] = bound_;
            }

            std::span<const uint32_t> words_;
            const ParsedModule& m_;
            std::span<const uint32_t> keep_;
            uint32_t bound_{0};
            std::vector<uint32_t> repl_{};      // id -> the value it stands for (0: itself)
            std::vector<uint32_t> var_of_id_{}; // id -> index into vars_
            std::vector<uint32_t> phi_of_id_{}; // id -> index into phis_
            std::vector<uint32_t> def_inst_{};   // id -> defining instruction
            std::vector<uint8_t> in_function_{}; // instruction inside a function body
            std::vector<uint8_t> dead_store_{};  // overwritten/redundant stores on unpromoted Function variables
            std::vector<uint8_t> live_{};
            std::vector<uint8_t> decorated_{};
            std::vector<uint32_t> volatile_{}; // ids decorated Volatile
            uint32_t bool_type_id_{0};
            uint32_t const_true_id_{0};
            uint32_t const_false_id_{0};
            std::unordered_map<uint32_t, uint32_t> const_u32_{};
            std::unordered_map<uint32_t, uint32_t> pointer_class_{}; // pointer type -> storage class
            std::unordered_multimap<uint64_t, uint32_t> vn_{};      // value key hash -> instruction
            std::vector<VnEntry> vn_undo_{};
            std::vector<VnEntry> block_vn_{};
            std::vector<uint32_t> key_{}, other_key_{};
            uint32_t shared_{0};
            uint32_t removed_{0};
            std::vector<Variable> vars_{};
            std::vector<Phi> phis_{};
            std::vector<uint32_t> phi_ops_{};
            std::vector<uint32_t> phi_preds_{};
            std::unordered_multimap<uint32_t, uint32_t> block_phis_by_label_{};
            std::unordered_map<uint32_t, uint32_t> undefs_{}; // type -> OpUndef id
            std::vector<uint32_t> undef_order_{};
        };
    } // namespace

    std::optional<std::vector<uint32_t>> promoteFunctionVariables(std::span<const uint32_t> words,
                                                                    std::string* error, SsaPromoteStats* stats)
    {
        if (words.size() < kHeaderWords)
        {
            if (error) *error = "not a SPIR-V module";
            return std::nullopt;
        }
        ParsedModule m;
        m.base = words.data();
        m.insts.reserve(words.size() / 4u);
        m.id_positions.reserve(words.size() / 2u);
        spv_context ctx = spvContextCreate(SPV_ENV_UNIVERSAL_1_6);
        spv_diagnostic diag = nullptr;
        const spv_result_t res =
            spvBinaryParse(ctx, &m, words.data(), words.size(), nullptr, onInstruction, &diag);
        if (res != SPV_SUCCESS)
        {
            if (error) *error = diag != nullptr ? diag->error : "SPIR-V parse failed";
            spvDiagnosticDestroy(diag);
            spvContextDestroy(ctx);
            return std::nullopt;
        }
        spvContextDestroy(ctx);
        std::vector<uint32_t> out;
        Promoter p(words, m);
        p.run(out, stats);
        // A phi joining many predecessors (the merge of a breakable block that a cascade of breaks leaves) costs
        // RADV far more than the variable it replaces; Mesa's SPIR-V front end turns every OpPhi back into a
        // variable stored in each predecessor. ScreenProbes_ActivateRays, with phis of up to 466 operands, ran out
        // of 12 GiB in RADV promoted and took 1.2 GiB with variables. Variables with such a phi stay in memory and
        // the rest is promoted as before, at the cost of a second run of the pass.
        const std::vector<uint32_t> keep = p.widePhiVariables(kMaxPhiOperands);
        if (!keep.empty())
        {
            SsaPromoteStats again{};
            Promoter q(words, m, keep);
            q.run(out, &again);
            again.kept_wide = static_cast<uint32_t>(keep.size());
            if (stats != nullptr) *stats = again;
        }
        return out;
    }

    bool ssaPromotionEnabled()
    {
        return ame::config().shader.ssa;
    }
} // namespace ame::shader
