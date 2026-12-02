#include "shader/structurize.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <utility>

// Structured control flow for the native CFG (Ramsey, "Beyond Relooper", ICFP 2022).
// Each node is placed under its immediate dominator; merge nodes become breakable block labels.
// Irreducible cycles get a synthetic dispatch header. Loops normalize to one exit node, used as the
// merge. Branches that leave several constructs cascade through their merges. Small join blocks are
// duplicated when needed to keep nesting flat.

namespace ame::shader::cfg
{
    namespace
    {
        constexpr uint32_t kNone = UINT32_MAX;
        constexpr uint32_t kExit = UINT32_MAX - 1u;

        // Deeper construct nesting is left to the dispatch loop; drivers walk structured control flow recursively.
        constexpr uint32_t kMaxDepth = 1024u;

        bool fail(std::string* why, const char* msg)
        {
            if (why != nullptr) *why = msg;
            return false;
        }

        bool isCbranch(ir::OpKind op) noexcept
        {
            switch (op)
            {
            case ir::OpKind::cbranch_scc0:
            case ir::OpKind::cbranch_scc1:
            case ir::OpKind::cbranch_vccz:
            case ir::OpKind::cbranch_vccnz:
            case ir::OpKind::cbranch_execz:
            case ir::OpKind::cbranch_execnz:
                return true;
            default:
                return false;
            }
        }

        // A selector store on an edge always feeds the dispatch node the edge leads to, so one variable serves
        // all dispatch nodes.
        struct Edge
        {
            uint32_t to{kExit};
            int32_t store{-1}; // selector value set on this edge

            bool operator==(const Edge&) const = default;
        };

        struct Gnode
        {
            uint32_t block{kNone}; // IR block; kNone for a synthetic node
            bool cond{false};      // s_cbranch with two distinct successors: [taken, not taken]
            bool dispatch{false};  // synthetic node choosing among succ by the selector
            std::vector<Edge> succ{};
            std::vector<uint32_t> preds{};
        };

        struct LoopInfo
        {
            uint32_t header{0};
            uint32_t parent{kNone};
            uint32_t depth{0};
            uint32_t exit{kNone}; // the merge node
            std::vector<uint32_t> body{};
        };

        // Small set of block labels; past its capacity it only remembers that it is large, and answers queries
        // conservatively (contains everything, never a single element).
        struct LabelSet
        {
            std::array<uint32_t, 8> v{};
            uint8_t n{0};
            bool many{false};

            void insert(uint32_t x)
            {
                if (many) return;
                for (uint8_t i = 0; i < n; ++i)
                {
                    if (v[i] == x) return;
                }
                if (n == v.size())
                {
                    many = true;
                    return;
                }
                v[n++] = x;
            }
            void merge(const LabelSet& o)
            {
                if (o.many) many = true;
                for (uint8_t i = 0; i < o.n && !many; ++i) insert(o.v[i]);
            }
            void erase(uint32_t x)
            {
                if (many) return;
                for (uint8_t i = 0; i < n; ++i)
                {
                    if (v[i] == x)
                    {
                        v[i] = v[--n];
                        return;
                    }
                }
            }
            bool contains(uint32_t x) const
            {
                if (many) return true;
                for (uint8_t i = 0; i < n; ++i)
                {
                    if (v[i] == x) return true;
                }
                return false;
            }
            bool isSingle(uint32_t& x) const
            {
                if (many || n != 1) return false;
                x = v[0];
                return true;
            }
            bool empty() const { return !many && n == 0; }
        };

        enum class Ak : uint8_t
        {
            seq,
            code,
            if_,
            block,
            flat,
            loop,
            br,
            exit,
            set, // selector = value, on an edge into an inlined dispatch node
        };

        enum class BrKind : uint8_t
        {
            label,      // to a block label (merge node)
            loop_break, // to the exit node of the enclosing loop
            cont,       // back edge to the enclosing loop's header
        };

        enum class IfMode : uint8_t
        {
            both_pure, // both arms are plain branches: one conditional branch, no construct
            fwd,       // the arms reconverge at the merge, which branches on to `fwd`
            hoist,     // one arm is placed after the selection
        };

        struct Anode
        {
            Ak kind{Ak::seq};
            uint32_t node{kNone}; // code / if_: graph node; block: label node; loop: loop index
            uint32_t value{0};    // if_ on a dispatch node: the selector value of the then arm
            uint32_t a{kNone};    // if_: then arm; block / loop / flat: body
            uint32_t b{kNone};    // if_: else arm
            uint32_t target{kNone};
            BrKind bk{BrKind::label};
            int32_t store{-1};
            std::vector<uint32_t> items{};
            std::vector<uint32_t> flat_targets{}; // flat: merge nodes in ascending RPO, parallel to `items`

            IfMode mode{IfMode::both_pure};
            bool hoist_then{false};
            uint32_t fwd{kNone};
            bool merge_is_target{false};
            bool elide{false};
            bool has_block{false};         // contains a non-elided Ak::block (bottom-up, for flatten mode)
            bool flat_item_reached{false}; // flat: whether any branch in the current item reached its merge
            uint32_t flat_current_idx{0};  // flat: 0 for body, 1..k for items[idx-1]
            std::vector<uint32_t> pending{};

            LabelSet esc{}; // block labels branched to from inside and not caught there
            LabelSet opq{}; // the subset whose branches sit inside a selection that does not forward them
            uint64_t size{1};
        };

        class Structurizer
        {
        public:
            Structurizer(const ir::Program& prog, const std::vector<bool>& split, bool flatten = false)
                : prog_(prog), split_(split), flatten_(flatten)
            {
            }

            bool run(StructuredProgram& out, std::string* why)
            {
                return buildGraph(why) && analyze(why, false) && splitNodes() && analyze(why, false) &&
                       makeReducible(why) && analyze(why, true) &&
                       findLoops(why) && normalizeLoops(why) && analyze(why, true) && verifyLoops(why) &&
                       buildAst(why) && decide(why) && (!flatten_ || flattenAst()) && emit(out, why);
            }

        private:
            bool buildGraph(std::string* why)
            {
                const auto& blocks = prog_.blocks;
                if (blocks.empty()) return fail(why, "empty program");
                nodes_.resize(blocks.size());
                for (size_t i = 0; i < blocks.size(); ++i)
                {
                    const auto& bb = blocks[i];
                    Gnode& g = nodes_[i];
                    g.block = static_cast<uint32_t>(i);
                    if (bb.insts.empty()) return fail(why, "empty basic block");
                    const auto& last = bb.insts.back();
                    const uint32_t fall = bb.fallthrough_block.value_or(kExit);
                    if (bb.ends_with_endpgm)
                    {
                        g.succ.push_back({kExit});
                    }
                    else if (last.op == ir::OpKind::branch)
                    {
                        g.succ.push_back({last.target_block});
                    }
                    else if (isCbranch(last.op))
                    {
                        if (last.target_block == fall)
                        {
                            g.succ.push_back({fall});
                        }
                        else
                        {
                            g.cond = true;
                            g.succ.push_back({last.target_block});
                            g.succ.push_back({fall});
                        }
                    }
                    else
                    {
                        g.succ.push_back({fall});
                    }
                    for (const Edge& e : g.succ)
                    {
                        if (e.to != kExit && e.to >= blocks.size()) return fail(why, "branch target out of range");
                    }
                }
                return true;
            }

            void computePreds()
            {
                for (auto& g : nodes_) g.preds.clear();
                for (uint32_t u = 0; u < nodes_.size(); ++u)
                {
                    if (!reachable_[u]) continue;
                    for (const Edge& e : nodes_[u].succ)
                    {
                        if (e.to != kExit) nodes_[e.to].preds.push_back(u);
                    }
                }
            }

            // Reachability, reverse postorder, dominators and their pre/post numbering.
            bool analyze(std::string* why, bool require_reducible)
            {
                const uint32_t n = static_cast<uint32_t>(nodes_.size());
                reachable_.assign(n, false);
                rpo_.clear();
                rpo_index_.assign(n, kNone);
                {
                    std::vector<uint32_t> post;
                    post.reserve(n);
                    std::vector<std::pair<uint32_t, uint32_t>> stack;
                    stack.emplace_back(0u, 0u);
                    reachable_[0] = true;
                    while (!stack.empty())
                    {
                        auto& [u, i] = stack.back();
                        if (i < nodes_[u].succ.size())
                        {
                            const uint32_t s = nodes_[u].succ[i++].to;
                            if (s != kExit && !reachable_[s])
                            {
                                reachable_[s] = true;
                                stack.emplace_back(s, 0u);
                            }
                            continue;
                        }
                        post.push_back(u);
                        stack.pop_back();
                    }
                    rpo_.assign(post.rbegin(), post.rend());
                    for (uint32_t i = 0; i < rpo_.size(); ++i) rpo_index_[rpo_[i]] = i;
                }
                computePreds();

                // Cooper, Harvey and Kennedy.
                idom_.assign(n, kNone);
                idom_[0] = 0;
                bool changed = true;
                while (changed)
                {
                    changed = false;
                    for (size_t k = 1; k < rpo_.size(); ++k)
                    {
                        const uint32_t u = rpo_[k];
                        uint32_t d = kNone;
                        for (const uint32_t p : nodes_[u].preds)
                        {
                            if (idom_[p] == kNone) continue;
                            if (d == kNone)
                            {
                                d = p;
                                continue;
                            }
                            uint32_t x = p;
                            uint32_t y = d;
                            while (x != y)
                            {
                                while (rpo_index_[x] > rpo_index_[y]) x = idom_[x];
                                while (rpo_index_[y] > rpo_index_[x]) y = idom_[y];
                            }
                            d = x;
                        }
                        if (d != idom_[u])
                        {
                            idom_[u] = d;
                            changed = true;
                        }
                    }
                }

                dom_children_.assign(n, {});
                for (const uint32_t u : rpo_)
                {
                    if (u != 0) dom_children_[idom_[u]].push_back(u);
                }
                dom_pre_.assign(n, 0);
                dom_post_.assign(n, 0);
                uint32_t clock = 0;
                std::vector<std::pair<uint32_t, uint32_t>> stack;
                stack.emplace_back(0u, 0u);
                dom_pre_[0] = clock++;
                while (!stack.empty())
                {
                    auto& [u, i] = stack.back();
                    if (i < dom_children_[u].size())
                    {
                        const uint32_t c = dom_children_[u][i++];
                        dom_pre_[c] = clock++;
                        stack.emplace_back(c, 0u);
                        continue;
                    }
                    dom_post_[u] = clock++;
                    stack.pop_back();
                }

                // A retreating edge must be a back edge (to a dominator), otherwise the CFG is irreducible.
                if (!require_reducible) return true;
                for (const uint32_t u : rpo_)
                {
                    for (const Edge& e : nodes_[u].succ)
                    {
                        if (e.to == kExit || rpo_index_[e.to] > rpo_index_[u]) continue;
                        if (!dominates(e.to, u)) return fail(why, "irreducible control flow");
                    }
                }
                return true;
            }

            uint32_t addNode(Gnode g)
            {
                nodes_.push_back(std::move(g));
                reachable_.push_back(true);
                return static_cast<uint32_t>(nodes_.size() - 1u);
            }

            // Moves edge succ[i] of u to node x, keeping x's preds in step (t's are fixed up by the caller).
            void redirect(uint32_t u, uint32_t i, uint32_t x, int32_t store)
            {
                Edge& e = nodes_[u].succ[i];
                auto& tp = nodes_[e.to].preds;
                if (const auto it = std::find(tp.begin(), tp.end(), u); it != tp.end()) tp.erase(it);
                e.to = x;
                e.store = store;
                nodes_[x].preds.push_back(u);
            }

            // Duplicates the IR blocks marked in split_ once per incoming edge (tail duplication), within a budget of
            // a quarter of the program's instructions. Targets of retreating edges are kept whole.
            bool splitNodes()
            {
                if (split_.empty()) return true;
                std::vector<bool> keep(prog_.blocks.size(), false);
                size_t budget = 64u;
                for (const uint32_t u : rpo_)
                {
                    budget += prog_.blocks[nodes_[u].block].insts.size() / 4u;
                    for (const Edge& e : nodes_[u].succ)
                    {
                        if (e.to != kExit && rpo_index_[e.to] <= rpo_index_[u]) keep[nodes_[e.to].block] = true;
                    }
                }
                const auto splittable = [&](uint32_t n) {
                    const uint32_t b = nodes_[n].block;
                    return b != kNone && split_[b] && !keep[b] && nodes_[n].preds.size() >= 2u;
                };
                std::vector<uint32_t> work;
                for (const uint32_t u : rpo_)
                {
                    if (splittable(u)) work.push_back(u);
                }
                std::reverse(work.begin(), work.end());
                while (!work.empty())
                {
                    const uint32_t n = work.back();
                    work.pop_back();
                    if (!splittable(n)) continue;
                    const size_t cost = prog_.blocks[nodes_[n].block].insts.size();
                    const std::vector<uint32_t> preds = nodes_[n].preds;
                    for (size_t k = 1; k < preds.size(); ++k)
                    {
                        if (budget < cost) return true;
                        budget -= cost;
                        const uint32_t p = preds[k];
                        uint32_t i = 0;
                        while (nodes_[p].succ[i].to != n) ++i;
                        Gnode copy = nodes_[n];
                        copy.preds.clear();
                        const uint32_t c = addNode(std::move(copy));
                        redirect(p, i, c, nodes_[p].succ[i].store);
                        for (const Edge& e : nodes_[c].succ)
                        {
                            if (e.to == kExit) continue;
                            nodes_[e.to].preds.push_back(c);
                            if (splittable(e.to)) work.push_back(e.to);
                        }
                    }
                }
                return true;
            }

            // Gives every cycle entered at more than one node a dispatching header, innermost cycles last: the SCCs of
            // each region are found, a cycle's single entry (or new header) is removed, and its rest is a new region.
            bool makeReducible(std::string* why)
            {
                const auto is_entry_pred = [&](uint32_t p, const std::vector<uint32_t>& scc_of, uint32_t id) {
                    return scc_of[p] != id;
                };
                std::vector<std::vector<uint32_t>> regions;
                regions.push_back(rpo_);
                std::vector<uint32_t> region_of(nodes_.size(), kNone);
                std::vector<uint32_t> scc_of(nodes_.size(), kNone);
                std::vector<uint32_t> index(nodes_.size(), kNone);
                std::vector<uint32_t> low(nodes_.size(), 0u);
                std::vector<bool> on_stack(nodes_.size(), false);
                uint32_t region_id = 0;
                uint32_t scc_id = 0;
                while (!regions.empty())
                {
                    const std::vector<uint32_t> region = std::move(regions.back());
                    regions.pop_back();
                    ++region_id;
                    for (const uint32_t u : region) region_of[u] = region_id;
                    const auto inside = [&](uint32_t s) { return s != kExit && region_of[s] == region_id; };

                    // Iterative Tarjan over the region's edges.
                    std::vector<std::vector<uint32_t>> sccs;
                    std::vector<uint32_t> tstack;
                    uint32_t clock = 0;
                    for (const uint32_t u : region) index[u] = kNone;
                    for (const uint32_t root : region)
                    {
                        if (index[root] != kNone) continue;
                        std::vector<std::pair<uint32_t, uint32_t>> dfs;
                        dfs.emplace_back(root, 0u);
                        index[root] = low[root] = clock++;
                        tstack.push_back(root);
                        on_stack[root] = true;
                        while (!dfs.empty())
                        {
                            auto& [u, i] = dfs.back();
                            if (i < nodes_[u].succ.size())
                            {
                                const uint32_t s = nodes_[u].succ[i++].to;
                                if (!inside(s)) continue;
                                if (index[s] == kNone)
                                {
                                    index[s] = low[s] = clock++;
                                    tstack.push_back(s);
                                    on_stack[s] = true;
                                    dfs.emplace_back(s, 0u);
                                }
                                else if (on_stack[s])
                                {
                                    low[u] = std::min(low[u], index[s]);
                                }
                                continue;
                            }
                            const uint32_t done = u;
                            dfs.pop_back();
                            if (!dfs.empty()) low[dfs.back().first] = std::min(low[dfs.back().first], low[done]);
                            if (low[done] != index[done]) continue;
                            std::vector<uint32_t> scc;
                            uint32_t w = kNone;
                            do
                            {
                                w = tstack.back();
                                tstack.pop_back();
                                on_stack[w] = false;
                                scc.push_back(w);
                            } while (w != done);
                            sccs.push_back(std::move(scc));
                        }
                    }

                    for (auto& scc : sccs)
                    {
                        const uint32_t id = scc_id++;
                        for (const uint32_t u : scc) scc_of[u] = id;
                        if (scc.size() == 1u) continue; // a self-loop has one entry
                        std::vector<uint32_t> entries;
                        for (const uint32_t u : scc)
                        {
                            bool entry = (u == 0u);
                            for (const uint32_t p : nodes_[u].preds) entry = entry || is_entry_pred(p, scc_of, id);
                            if (entry) entries.push_back(u);
                        }
                        // Keep the original block order among the entries, for deterministic output.
                        std::sort(entries.begin(), entries.end());
                        if (entries.size() == 1u)
                        {
                            scc.erase(std::find(scc.begin(), scc.end(), entries[0]));
                            regions.push_back(std::move(scc));
                            continue;
                        }
                        if (entries[0] == 0u) return fail(why, "irreducible cycle through the entry");

                        Gnode dn{};
                        dn.dispatch = true;
                        for (const uint32_t e : entries) dn.succ.push_back({e});
                        const uint32_t d = addNode(std::move(dn));
                        region_of.push_back(kNone);
                        scc_of.push_back(id);
                        index.push_back(kNone);
                        low.push_back(0u);
                        on_stack.push_back(false);
                        for (uint32_t k = 0; k < entries.size(); ++k)
                        {
                            const uint32_t e = entries[k];
                            const std::vector<uint32_t> preds = nodes_[e].preds;
                            for (const uint32_t p : preds)
                            {
                                for (uint32_t i = 0; i < nodes_[p].succ.size(); ++i)
                                {
                                    if (nodes_[p].succ[i].to == e) redirect(p, i, d, static_cast<int32_t>(k));
                                }
                            }
                            nodes_[e].preds.push_back(d);
                        }
                        // A node now reaching d twice through one conditional loses nothing: both edges keep their
                        // selector values.
                        ++entry_dispatches_;
                        regions.push_back(std::move(scc));
                    }
                }
                return true;
            }

            bool dominates(uint32_t a, uint32_t b) const
            {
                return dom_pre_[a] <= dom_pre_[b] && dom_post_[b] <= dom_post_[a];
            }

            bool isBackEdge(uint32_t u, uint32_t s) const
            {
                return s != kExit && rpo_index_[s] <= rpo_index_[u];
            }

            bool findLoops(std::string* why)
            {
                const uint32_t n = static_cast<uint32_t>(nodes_.size());
                header_loop_.assign(n, kNone);
                for (const uint32_t u : rpo_)
                {
                    for (const Edge& e : nodes_[u].succ)
                    {
                        if (!isBackEdge(u, e.to) || header_loop_[e.to] != kNone) continue;
                        header_loop_[e.to] = static_cast<uint32_t>(loops_.size());
                        loops_.push_back({e.to});
                    }
                }

                std::vector<uint32_t> mark(n, kNone);
                for (uint32_t li = 0; li < loops_.size(); ++li)
                {
                    LoopInfo& L = loops_[li];
                    std::vector<uint32_t> work;
                    mark[L.header] = li;
                    L.body.push_back(L.header);
                    for (const uint32_t p : nodes_[L.header].preds)
                    {
                        if (isBackEdge(p, L.header) && mark[p] != li)
                        {
                            mark[p] = li;
                            L.body.push_back(p);
                            work.push_back(p);
                        }
                    }
                    while (!work.empty())
                    {
                        const uint32_t u = work.back();
                        work.pop_back();
                        for (const uint32_t p : nodes_[u].preds)
                        {
                            if (mark[p] == li) continue;
                            mark[p] = li;
                            L.body.push_back(p);
                            work.push_back(p);
                        }
                    }
                }

                // Outer loops first, so each loop sees its parent as the innermost loop already holding its header.
                std::vector<uint32_t> order(loops_.size());
                for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
                std::stable_sort(order.begin(), order.end(),
                                 [&](uint32_t x, uint32_t y) { return loops_[x].body.size() > loops_[y].body.size(); });
                loop_of_.assign(n, kNone);
                for (const uint32_t li : order)
                {
                    LoopInfo& L = loops_[li];
                    L.parent = loop_of_[L.header];
                    L.depth = (L.parent == kNone) ? 0u : loops_[L.parent].depth + 1u;
                    for (const uint32_t u : L.body)
                    {
                        if (loop_of_[u] != L.parent) return fail(why, "overlapping loops");
                        loop_of_[u] = li;
                    }
                }
                return true;
            }

            bool inLoop(uint32_t u, uint32_t li) const
            {
                uint32_t l = loop_of_[u];
                while (l != kNone && loops_[l].depth > loops_[li].depth) l = loops_[l].parent;
                return l == li;
            }

            bool normalizeLoops(std::string* why)
            {
                std::vector<uint32_t> order(loops_.size());
                for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
                std::stable_sort(order.begin(), order.end(),
                                 [&](uint32_t x, uint32_t y) { return loops_[x].depth > loops_[y].depth; });
                for (const uint32_t li : order)
                {
                    std::vector<std::pair<uint32_t, uint32_t>> exits; // (node, succ index)
                    std::vector<Edge> targets;                        // an exit edge's selector store moves along
                    for (const uint32_t u : loops_[li].body)
                    {
                        for (uint32_t i = 0; i < nodes_[u].succ.size(); ++i)
                        {
                            const Edge& e = nodes_[u].succ[i];
                            if (e.to == kExit || inLoop(e.to, li)) continue;
                            exits.emplace_back(u, i);
                            if (std::find(targets.begin(), targets.end(), e) == targets.end()) targets.push_back(e);
                        }
                    }
                    if (targets.empty()) continue;

                    const uint32_t parent = loops_[li].parent;
                    if (targets.size() == 1u)
                    {
                        const uint32_t t = targets[0].to;
                        bool exclusive = header_loop_[t] == kNone && (parent == kNone || inLoop(t, parent));
                        for (const uint32_t p : nodes_[t].preds)
                        {
                            exclusive = exclusive && inLoop(p, li);
                        }
                        if (exclusive)
                        {
                            loops_[li].exit = t;
                            continue;
                        }
                    }

                    Gnode xn{};
                    xn.dispatch = targets.size() > 1u;
                    xn.succ = targets;
                    const uint32_t x = addNode(std::move(xn));
                    loop_of_.push_back(parent);
                    header_loop_.push_back(kNone);
                    for (const auto& [u, i] : exits)
                    {
                        const Edge e = nodes_[u].succ[i];
                        const auto k = std::find(targets.begin(), targets.end(), e) - targets.begin();
                        redirect(u, i, x, targets.size() > 1u ? static_cast<int32_t>(k) : -1);
                    }
                    for (const Edge& t : targets) nodes_[t.to].preds.push_back(x);
                    for (uint32_t l = parent; l != kNone; l = loops_[l].parent) loops_[l].body.push_back(x);
                    loops_[li].exit = x;
                    ++exit_dispatches_;
                }
                return true;
            }

            // After normalization: every back edge continues its own loop from inside it, and every edge leaving a
            // loop goes to that loop's exit node, which lies in the parent loop.
            bool verifyLoops(std::string* why)
            {
                for (const uint32_t u : rpo_)
                {
                    for (const Edge& e : nodes_[u].succ)
                    {
                        if (e.to == kExit) continue;
                        if (isBackEdge(u, e.to))
                        {
                            const uint32_t h = header_loop_[e.to];
                            if (h == kNone || !inLoop(u, h)) return fail(why, "back edge into a non-header");
                            continue;
                        }
                        const uint32_t l = loop_of_[u];
                        if (l == kNone || inLoop(e.to, l)) continue;
                        if (e.to != loops_[l].exit) return fail(why, "loop exit not normalized");
                        const uint32_t parent = loops_[l].parent;
                        if (parent != kNone && !inLoop(e.to, parent)) return fail(why, "loop exit leaves two loops");
                    }
                }
                exit_of_.assign(nodes_.size(), kNone);
                for (uint32_t li = 0; li < loops_.size(); ++li)
                {
                    const uint32_t x = loops_[li].exit;
                    if (x == kNone) continue;
                    if (!reachable_[x] || !dominates(loops_[li].header, x) || exit_of_[x] != kNone)
                    {
                        return fail(why, "loop exit not dominated by its header");
                    }
                    exit_of_[x] = li;
                }

                // Merge nodes: two or more forward in-edges (loop exits are placed by their loop instead).
                merge_.assign(nodes_.size(), false);
                std::vector<uint32_t> fwd_in(nodes_.size(), 0u);
                for (const uint32_t u : rpo_)
                {
                    for (const Edge& e : nodes_[u].succ)
                    {
                        if (e.to != kExit && !isBackEdge(u, e.to)) ++fwd_in[e.to];
                    }
                }
                merge_children_.assign(nodes_.size(), {});
                for (const uint32_t u : rpo_)
                {
                    if (u == 0 || exit_of_[u] != kNone || fwd_in[u] < 2u) continue;
                    merge_[u] = true;
                    merge_children_[idom_[u]].push_back(u);
                }
                // Outermost (latest in reverse postorder) first.
                for (auto& mc : merge_children_)
                {
                    std::sort(mc.begin(), mc.end(), [&](uint32_t x, uint32_t y) { return rpo_index_[x] > rpo_index_[y]; });
                }
                return true;
            }

            uint32_t newAst(Ak kind)
            {
                ast_.emplace_back();
                ast_.back().kind = kind;
                return static_cast<uint32_t>(ast_.size() - 1u);
            }

            uint32_t append(uint32_t seq, Ak kind)
            {
                const uint32_t id = newAst(kind);
                ast_[seq].items.push_back(id);
                return id;
            }

            enum class WorkKind : uint8_t
            {
                tree,
                nest,
                edge,
            };

            struct Work
            {
                WorkKind kind{WorkKind::tree};
                uint32_t node{0};
                uint32_t idx{0}; // nest: merge child index; edge: successor index
                uint32_t seq{0};
            };

            bool buildAst(std::string* why)
            {
                placed_.assign(nodes_.size(), 0u);
                const uint32_t root = newAst(Ak::seq);
                std::vector<Work> stack;
                stack.push_back({WorkKind::tree, 0u, 0u, root});
                while (!stack.empty())
                {
                    const Work w = stack.back();
                    stack.pop_back();
                    switch (w.kind)
                    {
                    case WorkKind::tree:
                    {
                        if (placed_[w.node]++ != 0u) return fail(why, "node placed twice");
                        const uint32_t li = header_loop_[w.node];
                        if (li == kNone)
                        {
                            stack.push_back({WorkKind::nest, w.node, 0u, w.seq});
                            break;
                        }
                        const uint32_t lp = append(w.seq, Ak::loop);
                        const uint32_t body = newAst(Ak::seq);
                        ast_[lp].node = li;
                        ast_[lp].a = body;
                        for (const uint32_t m : merge_children_[w.node])
                        {
                            if (!inLoop(m, li)) return fail(why, "merge node outside its loop");
                        }
                        if (loops_[li].exit != kNone) stack.push_back({WorkKind::tree, loops_[li].exit, 0u, w.seq});
                        stack.push_back({WorkKind::nest, w.node, 0u, body});
                        break;
                    }
                    case WorkKind::nest:
                    {
                        const auto& mc = merge_children_[w.node];
                        if (w.idx < mc.size())
                        {
                            const uint32_t y = mc[w.idx];
                            const uint32_t blk = append(w.seq, Ak::block);
                            const uint32_t body = newAst(Ak::seq);
                            ast_[blk].node = y;
                            ast_[blk].a = body;
                            stack.push_back({WorkKind::tree, y, 0u, w.seq});
                            stack.push_back({WorkKind::nest, w.node, w.idx + 1u, body});
                            break;
                        }
                        const Gnode& g = nodes_[w.node];
                        if (g.block != kNone) ast_[append(w.seq, Ak::code)].node = w.node;
                        if (g.cond)
                        {
                            const uint32_t i = append(w.seq, Ak::if_);
                            ast_[i].node = w.node;
                            ast_[i].a = newAst(Ak::seq);
                            ast_[i].b = newAst(Ak::seq);
                            stack.push_back({WorkKind::edge, w.node, 1u, ast_[i].b});
                            stack.push_back({WorkKind::edge, w.node, 0u, ast_[i].a});
                        }
                        else if (g.dispatch)
                        {
                            // if (sel == 0) T0 else if (sel == 1) T1 ... else Tn-1
                            uint32_t seq = w.seq;
                            for (uint32_t k = 0; k + 1u < g.succ.size(); ++k)
                            {
                                const uint32_t i = append(seq, Ak::if_);
                                ast_[i].node = w.node;
                                ast_[i].value = k;
                                ast_[i].a = newAst(Ak::seq);
                                ast_[i].b = newAst(Ak::seq);
                                stack.push_back({WorkKind::edge, w.node, k, ast_[i].a});
                                seq = ast_[i].b;
                            }
                            stack.push_back({WorkKind::edge, w.node, static_cast<uint32_t>(g.succ.size() - 1u), seq});
                        }
                        else
                        {
                            stack.push_back({WorkKind::edge, w.node, 0u, w.seq});
                        }
                        break;
                    }
                    case WorkKind::edge:
                    {
                        const Edge e = nodes_[w.node].succ[w.idx];
                        if (e.to == kExit)
                        {
                            append(w.seq, Ak::exit);
                            break;
                        }
                        BrKind bk{};
                        if (isBackEdge(w.node, e.to))
                        {
                            bk = BrKind::cont;
                        }
                        else if (exit_of_[e.to] != kNone)
                        {
                            bk = BrKind::loop_break;
                        }
                        else if (merge_[e.to])
                        {
                            bk = BrKind::label;
                        }
                        else
                        {
                            if (e.store >= 0) ast_[append(w.seq, Ak::set)].value = static_cast<uint32_t>(e.store);
                            stack.push_back({WorkKind::tree, e.to, 0u, w.seq});
                            break;
                        }
                        const uint32_t br = append(w.seq, Ak::br);
                        ast_[br].target = e.to;
                        ast_[br].bk = bk;
                        ast_[br].store = e.store;
                        break;
                    }
                    }
                }
                for (const uint32_t u : rpo_)
                {
                    if (placed_[u] != 1u) return fail(why, "node not placed");
                }
                return true;
            }

            bool isPure(uint32_t seq) const
            {
                const auto& it = ast_[seq].items;
                return it.size() == 1u && ast_[it[0]].kind == Ak::br;
            }

            bool decide(std::string* why)
            {
                for (size_t k = ast_.size(); k-- > 0;)
                {
                    Anode& n = ast_[k];
                    switch (n.kind)
                    {
                    case Ak::code:
                        n.size = prog_.blocks[nodes_[n.node].block].insts.size();
                        break;
                    case Ak::exit:
                    case Ak::set:
                        break;
                    case Ak::br:
                        if (n.bk == BrKind::label) n.esc.insert(n.target);
                        break;
                    case Ak::seq:
                        n.size = 0;
                        for (const uint32_t c : n.items)
                        {
                            n.esc.merge(ast_[c].esc);
                            n.opq.merge(ast_[c].opq);
                            n.size += ast_[c].size;
                            n.has_block = n.has_block || ast_[c].has_block;
                        }
                        break;
                    case Ak::loop:
                        // Normalization leaves no label branch out of a loop (resolution checks it again).
                        n.size = ast_[n.a].size + 1u;
                        break;
                    case Ak::block:
                        decideBlock(n);
                        break;
                    case Ak::flat:
                        break;
                    case Ak::if_:
                        decideIf(n);
                        break;
                    }
                }
                return true;
            }

            void decideIf(Anode& n)
            {
                const Anode& A = ast_[n.a];
                const Anode& B = ast_[n.b];
                const bool pure_a = isPure(n.a);
                const bool pure_b = isPure(n.b);
                LabelSet e = A.esc;
                e.merge(B.esc);
                LabelSet p = A.opq;
                p.merge(B.opq);
                n.size = A.size + B.size + 1u;
                n.has_block = A.has_block || B.has_block;
                uint32_t t = kNone;
                if (pure_a && pure_b)
                {
                    n.mode = IfMode::both_pure;
                }
                else if (e.isSingle(t) && !p.contains(t))
                {
                    n.mode = IfMode::fwd;
                    n.fwd = t;
                }
                else
                {
                    n.mode = IfMode::hoist;
                    n.hoist_then = pure_b || (!pure_a && A.size > B.size);
                    const uint32_t other = n.hoist_then ? n.b : n.a;
                    if (!isPure(other)) p.merge(ast_[other].esc);
                }
                n.esc = e;
                n.opq = p;
            }

            void decideBlock(Anode& n)
            {
                const Anode& body = ast_[n.a];
                n.size = body.size + 1u;
                n.esc = body.esc;
                n.esc.erase(n.node);
                n.opq = body.opq;
                n.opq.erase(n.node);

                // A block ending in a selection that reconverges at the block's label needs no construct of its
                // own when nothing before that selection branches to the label.
                LabelSet before{};
                uint32_t seq = n.a;
                for (int guard = 0; guard < 64; ++guard)
                {
                    const auto& items = ast_[seq].items;
                    if (items.empty()) break;
                    bool saw_block = false;
                    for (size_t i = 0; i + 1u < items.size(); ++i)
                    {
                        before.merge(ast_[items[i]].esc);
                        saw_block = saw_block || ast_[items[i]].has_block;
                    }
                    // When flattening non-elided blocks, don't elide a block whose body already contains a
                    // non-elided block before the trailing selection (its tail moves into the flat sibling seq).
                    if (flatten_ && saw_block) break;
                    Anode& last = ast_[items.back()];
                    if (last.kind != Ak::if_) break;
                    if (last.mode == IfMode::hoist)
                    {
                        const uint32_t other_seq = last.hoist_then ? last.b : last.a;
                        before.merge(ast_[other_seq].esc);
                        seq = last.hoist_then ? last.a : last.b;
                        continue;
                    }
                    if (last.mode == IfMode::fwd && last.fwd == n.node && !before.contains(n.node))
                    {
                        last.merge_is_target = true;
                        n.elide = true;
                    }
                    break;
                }
                n.has_block = !n.elide || ast_[n.a].has_block;
            }

            // Replaces spines of non-elided Ak::block nodes with flat RPO sibling sequences (Ak::flat), eliminating
            // deep OpSwitch nesting and O(k^2) cascade ladders.
            bool flattenAst()
            {
                std::vector<uint32_t> work{0u};
                while (!work.empty())
                {
                    const uint32_t id = work.back();
                    work.pop_back();
                    const Ak kind = ast_[id].kind;
                    if (kind == Ak::if_)
                    {
                        work.push_back(ast_[id].a);
                        work.push_back(ast_[id].b);
                        continue;
                    }
                    if (kind == Ak::loop || kind == Ak::block)
                    {
                        work.push_back(ast_[id].a);
                        continue;
                    }
                    if (kind != Ak::seq) continue;

                    size_t blk_idx = ast_[id].items.size();
                    for (size_t i = 0; i < ast_[id].items.size(); ++i)
                    {
                        const uint32_t cid = ast_[id].items[i];
                        if (ast_[cid].kind == Ak::block && !ast_[cid].elide)
                        {
                            blk_idx = i;
                            break;
                        }
                    }

                    if (blk_idx == ast_[id].items.size())
                    {
                        for (const uint32_t cid : ast_[id].items) work.push_back(cid);
                        continue;
                    }

                    // Only flatten multi-block spines (length >= 2); a single Ak::block already has depth 1 and
                    // avoids a redundant pending == y + 1 guard and extra pending store for its own target.
                    size_t chain_len = 0u;
                    for (uint32_t s = id, idx = static_cast<uint32_t>(blk_idx); idx < ast_[s].items.size();)
                    {
                        const uint32_t cid = ast_[s].items[idx];
                        if (ast_[cid].kind != Ak::block || ast_[cid].elide) break;
                        ++chain_len;
                        s = ast_[cid].a;
                        idx = 0u;
                    }
                    if (chain_len < 2u)
                    {
                        for (const uint32_t cid : ast_[id].items) work.push_back(cid);
                        continue;
                    }

                    for (size_t i = 0; i < blk_idx; ++i) work.push_back(ast_[id].items[i]);

                    std::vector<std::pair<uint32_t, uint32_t>> siblings; // (target_node, rest_seq), descending RPO
                    uint32_t cur_seq = id;
                    size_t cur_idx = blk_idx;
                    while (cur_idx < ast_[cur_seq].items.size())
                    {
                        const uint32_t cid = ast_[cur_seq].items[cur_idx];
                        if (ast_[cid].kind != Ak::block || ast_[cid].elide) break;
                        const uint32_t target_node = ast_[cid].node;
                        const uint32_t body_seq = ast_[cid].a;
                        const uint32_t rest_seq = newAst(Ak::seq);
                        auto& items = ast_[cur_seq].items;
                        ast_[rest_seq].items.assign(items.begin() + static_cast<std::ptrdiff_t>(cur_idx + 1u),
                                                    items.end());
                        items.resize(cur_idx + 1u);
                        siblings.emplace_back(target_node, rest_seq);
                        cur_seq = body_seq;
                        cur_idx = 0u;
                    }

                    std::reverse(siblings.begin(), siblings.end());
                    const uint32_t flat_id = newAst(Ak::flat);
                    ast_[flat_id].a = cur_seq;
                    ast_[flat_id].items.reserve(siblings.size());
                    ast_[flat_id].flat_targets.reserve(siblings.size());
                    for (const auto& [target_node, rest_seq] : siblings)
                    {
                        ast_[flat_id].flat_targets.push_back(target_node);
                        ast_[flat_id].items.push_back(rest_seq);
                        work.push_back(rest_seq);
                    }
                    work.push_back(cur_seq);
                    ast_[id].items[blk_idx] = flat_id;
                }
                return true;
            }

            struct Ctx
            {
                enum class Type : uint8_t
                {
                    sel,
                    block,
                    flat,
                    loop,
                };
                Type t{Type::sel};
                uint32_t node{kNone}; // sel: forwarded label; block: its label node; loop: header
                uint32_t exit{kNone}; // loop: exit node
                uint32_t merge{0};
                uint32_t cont{0};
                uint32_t ast{kNone};  // block/flat: where escapes/cascades are recorded
            };

            struct Resolved
            {
                bool ok{false};
                uint32_t label{0};
                uint32_t pending{0}; // nonzero: set the pending target to this before branching
            };

            Resolved resolve(BrKind bk, uint32_t target)
            {
                if (bk == BrKind::cont)
                {
                    for (size_t i = ctx_.size(); i-- > 0;)
                    {
                        if (ctx_[i].t != Ctx::Type::loop) continue;
                        if (ctx_[i].node != target) return {};
                        return {true, ctx_[i].cont, 0u};
                    }
                    return {};
                }
                bool crossed_sel = false;
                for (size_t i = ctx_.size(); i-- > 0;)
                {
                    const Ctx& c = ctx_[i];
                    switch (c.t)
                    {
                    case Ctx::Type::sel:
                        if (c.node == target)
                        {
                            if (crossed_sel) return {};
                            return {true, c.merge, 0u};
                        }
                        crossed_sel = true;
                        break;
                    case Ctx::Type::block:
                    {
                        if (c.node == target) return {true, c.merge, 0u};
                        auto& pend = ast_[c.ast].pending;
                        if (std::find(pend.begin(), pend.end(), target) == pend.end()) pend.push_back(target);
                        ++cascades_;
                        if (nodes_[target].block != kNone) cascade_blocks_.push_back(nodes_[target].block);
                        return {true, c.merge, target + 1u};
                    }
                    case Ctx::Type::flat:
                    {
                        Anode& f = ast_[c.ast];
                        f.flat_item_reached = true;
                        const auto it = std::find(f.flat_targets.begin(), f.flat_targets.end(), target);
                        if (it != f.flat_targets.end())
                        {
                            const uint32_t pos = static_cast<uint32_t>(it - f.flat_targets.begin());
                            if (pos < f.flat_current_idx) return {};
                        }
                        else if (std::find(f.pending.begin(), f.pending.end(), target) == f.pending.end())
                        {
                            f.pending.push_back(target);
                        }
                        return {true, c.merge, target + 1u};
                    }
                    case Ctx::Type::loop:
                        if (c.exit == target) return {true, c.merge, 0u};
                        return {};
                    }
                }
                return {};
            }

            uint32_t newLabel() { return labels_++; }

            void put(Step::Op k, uint32_t a = 0, uint32_t b = 0, uint32_t c = 0)
            {
                Step s{};
                s.kind = k;
                s.a = a;
                s.b = b;
                s.c = c;
                steps_.push_back(s);
            }

            void putCond(CondKind ck, uint32_t a)
            {
                Step s{};
                s.kind = Step::Op::eval_cond;
                s.ck = ck;
                s.a = a;
                steps_.push_back(s);
            }

            void putSet(Step::Op k, uint32_t value, uint8_t guard)
            {
                Step s{};
                s.kind = k;
                s.a = value;
                s.guard = guard;
                steps_.push_back(s);
                if (k == Step::Op::set_selector) uses_selector_ = true;
                if (k == Step::Op::set_pending) uses_pending_ = true;
            }

            // A branch at the end of its own block.
            bool emitBr(BrKind bk, uint32_t target, int32_t store, std::string* why)
            {
                const Resolved r = resolve(bk, target);
                if (!r.ok) return fail(why, "unstructured branch");
                if (store >= 0) putSet(Step::Op::set_selector, static_cast<uint32_t>(store), 0u);
                if (r.pending != 0u) putSet(Step::Op::set_pending, r.pending, 0u);
                put(Step::Op::branch, r.label);
                return true;
            }

            // Resolves a plain-branch arm whose stores happen in the selection header, guarded by the condition.
            bool pureArm(uint32_t seq, uint8_t guard, uint32_t& label, std::string* why)
            {
                const Anode& br = ast_[ast_[seq].items[0]];
                const Resolved r = resolve(br.bk, br.target);
                if (!r.ok) return fail(why, "unstructured branch");
                if (br.store >= 0) putSet(Step::Op::set_selector, static_cast<uint32_t>(br.store), guard);
                if (r.pending != 0u) putSet(Step::Op::set_pending, r.pending, guard);
                label = r.label;
                return true;
            }

            void evalIfCond(const Anode& n)
            {
                if (nodes_[n.node].dispatch)
                {
                    putCond(CondKind::selector_is, n.value);
                }
                else
                {
                    putCond(CondKind::block_branch, nodes_[n.node].block);
                }
            }

            struct Frame
            {
                uint32_t ast{0};
                uint32_t phase{0};
                uint32_t idx{0}; // flat: sibling index
                uint32_t m{0};   // merge label
                uint32_t l{0};   // arm label / loop continue / flat after-if merge
                uint32_t h{0};   // loop header label
            };

            bool emit(StructuredProgram& out, std::string* why)
            {
                std::vector<Frame> stack;
                stack.push_back({0u});
                while (!stack.empty())
                {
                    if (ctx_.size() > max_depth_) max_depth_ = static_cast<uint32_t>(ctx_.size());
                    if (ctx_.size() > kMaxDepth) return fail(why, "control flow nested too deeply");
                    Frame& f = stack.back();
                    Anode& n = ast_[f.ast];
                    switch (n.kind)
                    {
                    case Ak::seq:
                        if (f.phase < n.items.size())
                        {
                            const uint32_t c = n.items[f.phase++];
                            stack.push_back({c});
                        }
                        else
                        {
                            stack.pop_back();
                        }
                        break;
                    case Ak::code:
                        put(Step::Op::code, nodes_[n.node].block);
                        stack.pop_back();
                        break;
                    case Ak::exit:
                        put(Step::Op::exit);
                        stack.pop_back();
                        break;
                    case Ak::set:
                        putSet(Step::Op::set_selector, n.value, 0u);
                        stack.pop_back();
                        break;
                    case Ak::br:
                    {
                        const uint32_t target = n.target;
                        const BrKind bk = n.bk;
                        const int32_t store = n.store;
                        stack.pop_back();
                        if (!emitBr(bk, target, store, why)) return false;
                        break;
                    }
                    case Ak::loop:
                        if (f.phase == 0u)
                        {
                            const LoopInfo& L = loops_[n.node];
                            f.h = newLabel();
                            f.l = newLabel();
                            f.m = newLabel();
                            const uint32_t body = newLabel();
                            put(Step::Op::branch, f.h);
                            put(Step::Op::label, f.h);
                            put(Step::Op::loop_merge, f.m, f.l);
                            put(Step::Op::branch, body);
                            put(Step::Op::label, body);
                            ctx_.push_back({Ctx::Type::loop, L.header, L.exit, f.m, f.l, kNone});
                            f.phase = 1u;
                            ++loops_emitted_;
                            stack.push_back({n.a});
                        }
                        else
                        {
                            const bool has_exit = loops_[n.node].exit != kNone;
                            const Frame done = f;
                            stack.pop_back();
                            ctx_.pop_back();
                            put(Step::Op::label, done.l);
                            put(Step::Op::branch, done.h);
                            put(Step::Op::label, done.m);
                            if (!has_exit) put(Step::Op::unreachable);
                        }
                        break;
                    case Ak::block:
                        if (n.elide)
                        {
                            const uint32_t body = n.a;
                            stack.pop_back();
                            stack.push_back({body});
                        }
                        else if (f.phase == 0u)
                        {
                            f.m = newLabel();
                            ctx_.push_back({Ctx::Type::block, n.node, kNone, f.m, 0u, f.ast});
                            f.phase = 1u;
                            uint32_t hoisted = kNone;
                            bool failed = false;
                            if (!tryEmitBodyAsIf(n.a, f.m, hoisted, failed, why))
                            {
                                if (failed) return false;
                                const uint32_t body = newLabel();
                                put(Step::Op::selection_merge, f.m);
                                put(Step::Op::switch_default, body);
                                put(Step::Op::label, body);
                                ++switch_blocks_;
                                stack.push_back({n.a});
                            }
                            else
                            {
                                stack.push_back({hoisted});
                            }
                        }
                        else
                        {
                            const uint32_t merge = f.m;
                            const std::vector<uint32_t> pending = n.pending;
                            stack.pop_back();
                            ctx_.pop_back();
                            put(Step::Op::label, merge);
                            for (const uint32_t t : pending)
                            {
                                putCond(CondKind::pending_is, t + 1u);
                                const BrKind bk = (exit_of_[t] != kNone) ? BrKind::loop_break : BrKind::label;
                                const Resolved r = resolve(bk, t);
                                if (!r.ok) return fail(why, "unstructured cascade");
                                if (r.pending == 0u) putSet(Step::Op::set_pending, 0u, 1u);
                                const uint32_t next = newLabel();
                                put(Step::Op::branch_cond, r.label, next);
                                put(Step::Op::label, next);
                            }
                        }
                        break;
                    case Ak::flat:
                        if (!emitFlat(stack, why)) return false;
                        break;
                    case Ak::if_:
                        if (!emitIf(stack, why)) return false;
                        break;
                    }
                }
                out.steps = std::move(steps_);
                out.labels = labels_;
                out.uses_selector = uses_selector_;
                out.uses_pending = uses_pending_;
                out.loops = loops_emitted_;
                out.exit_dispatches = exit_dispatches_;
                out.entry_dispatches = entry_dispatches_;
                out.switch_blocks = switch_blocks_;
                out.cascades = cascades_;
                out.max_depth = max_depth_;
                return checkBlocks(out.steps, why);
            }

            // True if `root` contains a branch that resolves to the enclosing Ak::flat merge from inside a nested
            // OpSelectionMerge construct (which SPIR-V only permits when the enclosing construct is an OpSwitch).
            bool flatItemNeedsSwitch(uint32_t root) const
            {
                struct Item
                {
                    uint32_t id;
                    uint32_t sel_depth;
                    uint32_t fwd_target;
                };
                std::vector<Item> st{{root, 0u, kNone}};
                while (!st.empty())
                {
                    const auto [id, depth, fwd] = st.back();
                    st.pop_back();
                    const Anode& a = ast_[id];
                    switch (a.kind)
                    {
                    case Ak::seq:
                        for (const uint32_t c : a.items) st.push_back({c, depth, fwd});
                        break;
                    case Ak::if_:
                        if (a.mode == IfMode::both_pure)
                        {
                            st.push_back({a.a, depth, fwd});
                            st.push_back({a.b, depth, fwd});
                        }
                        else if (a.mode == IfMode::fwd)
                        {
                            if (depth > 0u && !a.merge_is_target && a.fwd != fwd) return true;
                            st.push_back({a.a, depth + 1u, a.fwd});
                            st.push_back({a.b, depth + 1u, a.fwd});
                        }
                        else if (a.mode == IfMode::hoist)
                        {
                            const uint32_t other = a.hoist_then ? a.b : a.a;
                            const uint32_t hoisted = a.hoist_then ? a.a : a.b;
                            if (isPure(other))
                            {
                                st.push_back({other, depth, fwd});
                            }
                            else
                            {
                                st.push_back({other, depth + 1u, kNone});
                            }
                            st.push_back({hoisted, depth, fwd});
                        }
                        break;
                    case Ak::block:
                        if (a.elide)
                        {
                            st.push_back({a.a, depth, fwd});
                        }
                        else if (depth > 0u)
                        {
                            return true;
                        }
                        break;
                    case Ak::flat:
                    case Ak::loop:
                        if (depth > 0u) return true;
                        break;
                    case Ak::br:
                        if (depth > 0u && a.bk != BrKind::cont && a.target != fwd) return true;
                        break;
                    case Ak::code:
                    case Ak::exit:
                    case Ak::set:
                        break;
                    }
                }
                return false;
            }

            // When an Ak::block or Ak::flat header body starts with straight-line code followed by a pure-arm
            // IfMode::hoist and has no inner-selection breaks to `merge`, emit a plain OpSelectionMerge +
            // OpBranchConditional directly instead of an OpSwitch wrapper (which drivers lower as a loop).
            bool tryEmitBodyAsIf(uint32_t root, uint32_t merge, uint32_t& hoisted_out, bool& failed, std::string* why)
            {
                std::vector<uint32_t> prefix;
                uint32_t cur = root;
                uint32_t if_id = kNone;
                for (int guard = 0; guard < 64; ++guard)
                {
                    const Anode& a = ast_[cur];
                    if (a.kind == Ak::block && a.elide)
                    {
                        cur = a.a;
                        continue;
                    }
                    if (a.kind == Ak::seq)
                    {
                        if (a.items.empty()) return false;
                        for (size_t i = 0; i + 1u < a.items.size(); ++i)
                        {
                            const Ak k = ast_[a.items[i]].kind;
                            if (k != Ak::code && k != Ak::set) return false;
                            prefix.push_back(a.items[i]);
                        }
                        cur = a.items.back();
                        continue;
                    }
                    if (a.kind == Ak::if_ && a.mode == IfMode::hoist)
                    {
                        const uint32_t other = a.hoist_then ? a.b : a.a;
                        const uint32_t hoisted = a.hoist_then ? a.a : a.b;
                        if (!isPure(other)) return false;
                        if (ast_[ast_[other].items[0]].bk == BrKind::cont) return false;
                        if (flatItemNeedsSwitch(hoisted)) return false;
                        if_id = cur;
                        break;
                    }
                    return false;
                }
                if (if_id == kNone) return false;

                for (const uint32_t p : prefix)
                {
                    if (ast_[p].kind == Ak::code)
                    {
                        put(Step::Op::code, nodes_[ast_[p].node].block);
                    }
                    else
                    {
                        putSet(Step::Op::set_selector, ast_[p].value, 0u);
                    }
                }
                const Anode& hi = ast_[if_id];
                const uint32_t other = hi.hoist_then ? hi.b : hi.a;
                const uint32_t hoisted = hi.hoist_then ? hi.a : hi.b;
                evalIfCond(hi);
                uint32_t lo = 0u;
                if (!pureArm(other, hi.hoist_then ? 2u : 1u, lo, why))
                {
                    failed = true;
                    return false;
                }
                if (lo != merge)
                {
                    failed = true;
                    return fail(why, "unexpected hoist merge target");
                }
                const uint32_t next = newLabel();
                put(Step::Op::selection_merge, merge);
                put(Step::Op::branch_cond, hi.hoist_then ? next : merge, hi.hoist_then ? merge : next);
                put(Step::Op::label, next);
                hoisted_out = hoisted;
                return true;
            }

            bool emitFlat(std::vector<Frame>& stack, std::string* why)
            {
                Frame& f = stack.back();
                const uint32_t id = f.ast;
                Anode& n = ast_[id];
                if (f.phase == 0u)
                {
                    f.m = newLabel();
                    n.flat_item_reached = false;
                    n.flat_current_idx = 0u;
                    ctx_.push_back({Ctx::Type::flat, kNone, kNone, f.m, 0u, id});
                    f.phase = 1u;
                    uint32_t hoisted = kNone;
                    bool failed = false;
                    if (!tryEmitBodyAsIf(n.a, f.m, hoisted, failed, why))
                    {
                        if (failed) return false;
                        const uint32_t body_lbl = newLabel();
                        put(Step::Op::selection_merge, f.m);
                        put(Step::Op::switch_default, body_lbl);
                        put(Step::Op::label, body_lbl);
                        ++switch_blocks_;
                        stack.push_back({n.a});
                    }
                    else
                    {
                        stack.push_back({hoisted});
                    }
                    return true;
                }
                if (f.phase == 1u)
                {
                    const uint32_t merge = f.m;
                    const bool reached = n.flat_item_reached;
                    ctx_.pop_back();
                    put(Step::Op::label, merge);
                    if (!reached)
                    {
                        stack.pop_back();
                        put(Step::Op::unreachable);
                        return true;
                    }
                    f.idx = 0u;
                    f.phase = 2u;
                    return true;
                }
                if (f.phase == 2u)
                {
                    if (f.idx < n.items.size())
                    {
                        const uint32_t y = n.flat_targets[f.idx];
                        const uint32_t rest = n.items[f.idx];
                        const uint32_t l_run = newLabel();
                        const uint32_t l_after = newLabel();
                        const bool need_sw = flatItemNeedsSwitch(rest);
                        if (need_sw)
                        {
                            uses_pending_ = true;
                            put(Step::Op::switch_pending, y + 1u, l_run, l_after);
                            ++switch_blocks_;
                        }
                        else
                        {
                            putCond(CondKind::pending_is, y + 1u);
                            put(Step::Op::selection_merge, l_after);
                            put(Step::Op::branch_cond, l_run, l_after);
                        }
                        put(Step::Op::label, l_run);
                        // Clear pending upon consuming y + 1 so inner Ak::block cascades or enclosing loop back-edges
                        // never observe a stale pending token. Straight-line siblings that immediately overwrite
                        // pending have this store eliminated during SSA promotion.
                        putSet(Step::Op::set_pending, 0u, 0u);
                        n.flat_item_reached = false;
                        n.flat_current_idx = f.idx + 1u;
                        f.l = l_after;
                        f.m = l_after;
                        ctx_.push_back({Ctx::Type::flat, kNone, kNone, l_after, 0u, id});
                        if (ctx_.size() > max_depth_) max_depth_ = static_cast<uint32_t>(ctx_.size());
                        f.phase = 3u;
                        stack.push_back({rest});
                        return true;
                    }

                    const std::vector<uint32_t> outer = n.pending;
                    stack.pop_back();
                    if (outer.empty())
                    {
                        put(Step::Op::unreachable);
                        return true;
                    }
                    std::vector<Resolved> resolved;
                    resolved.reserve(outer.size());
                    for (const uint32_t t : outer)
                    {
                        const BrKind bk = (exit_of_[t] != kNone) ? BrKind::loop_break : BrKind::label;
                        const Resolved r = resolve(bk, t);
                        if (!r.ok) return fail(why, "unstructured flat exit");
                        resolved.push_back(r);
                    }
                    // If every escaping target resolves to the same enclosing merge with `pending` already holding
                    // its target token, branch directly without emitting any redundant checks.
                    bool all_same_passthrough = true;
                    const uint32_t common_label = resolved[0].label;
                    for (size_t i = 0; i < outer.size(); ++i)
                    {
                        if (resolved[i].label != common_label || resolved[i].pending != outer[i] + 1u)
                        {
                            all_same_passthrough = false;
                            break;
                        }
                    }
                    if (all_same_passthrough)
                    {
                        put(Step::Op::branch, common_label);
                        return true;
                    }
                    // Group any passthrough targets (same label, pending already == target + 1) at the end so they
                    // share one unconditional else branch, and test the remaining targets first.
                    std::vector<size_t> test_order;
                    std::vector<size_t> tail_same;
                    uint32_t tail_label = UINT32_MAX;
                    for (size_t i = 0; i < outer.size(); ++i)
                    {
                        if (resolved[i].pending == outer[i] + 1u)
                        {
                            if (tail_label == UINT32_MAX) tail_label = resolved[i].label;
                            if (resolved[i].label == tail_label)
                            {
                                tail_same.push_back(i);
                                continue;
                            }
                        }
                        test_order.push_back(i);
                    }
                    if (!tail_same.empty())
                    {
                        for (const size_t i : test_order)
                        {
                            putCond(CondKind::pending_is, outer[i] + 1u);
                            if (resolved[i].pending == 0u) putSet(Step::Op::set_pending, 0u, 1u);
                            const uint32_t next = newLabel();
                            put(Step::Op::branch_cond, resolved[i].label, next);
                            put(Step::Op::label, next);
                        }
                        put(Step::Op::branch, tail_label);
                        return true;
                    }
                    for (size_t i = 0; i < outer.size(); ++i)
                    {
                        if (i + 1u < outer.size())
                        {
                            putCond(CondKind::pending_is, outer[i] + 1u);
                            if (resolved[i].pending == 0u) putSet(Step::Op::set_pending, 0u, 1u);
                            const uint32_t next = newLabel();
                            put(Step::Op::branch_cond, resolved[i].label, next);
                            put(Step::Op::label, next);
                        }
                        else
                        {
                            if (resolved[i].pending == 0u) putSet(Step::Op::set_pending, 0u, 0u);
                            put(Step::Op::branch, resolved[i].label);
                        }
                    }
                    return true;
                }
                // phase 3: finish sibling f.idx
                const uint32_t after = f.l;
                ctx_.pop_back();
                put(Step::Op::label, after);
                ++f.idx;
                f.phase = 2u;
                return true;
            }

            bool emitIf(std::vector<Frame>& stack, std::string* why)
            {
                Frame& f = stack.back();
                const uint32_t id = f.ast;
                const Anode& n = ast_[id];
                switch (n.mode)
                {
                case IfMode::both_pure:
                {
                    stack.pop_back();
                    evalIfCond(n);
                    uint32_t la = 0;
                    uint32_t lb = 0;
                    if (!pureArm(n.a, 1u, la, why) || !pureArm(n.b, 2u, lb, why)) return false;
                    if (la == lb)
                    {
                        put(Step::Op::branch, la);
                    }
                    else
                    {
                        put(Step::Op::branch_cond, la, lb);
                    }
                    return true;
                }
                case IfMode::fwd:
                    if (f.phase == 0u)
                    {
                        f.m = newLabel();
                        ctx_.push_back({Ctx::Type::sel, n.fwd, kNone, f.m, 0u, kNone});
                        evalIfCond(n);
                        uint32_t la = 0;
                        uint32_t lb = 0;
                        const bool pure_a = isPure(n.a);
                        const bool pure_b = isPure(n.b);
                        if (pure_a && !pureArm(n.a, 1u, la, why)) return false;
                        if (pure_b && !pureArm(n.b, 2u, lb, why)) return false;
                        if (!pure_a) la = newLabel();
                        if (!pure_b) lb = newLabel();
                        put(Step::Op::selection_merge, f.m);
                        put(Step::Op::branch_cond, la, lb);
                        f.l = lb;
                        f.phase = 1u;
                        if (!pure_a)
                        {
                            put(Step::Op::label, la);
                            stack.push_back({n.a});
                        }
                        return true;
                    }
                    if (f.phase == 1u)
                    {
                        f.phase = 2u;
                        if (!isPure(n.b))
                        {
                            const uint32_t lb = f.l;
                            const uint32_t b = n.b;
                            put(Step::Op::label, lb);
                            stack.push_back({b});
                        }
                        return true;
                    }
                    {
                        const uint32_t merge = f.m;
                        const uint32_t fwd = n.fwd;
                        const bool merge_is_target = n.merge_is_target;
                        stack.pop_back();
                        ctx_.pop_back();
                        put(Step::Op::label, merge);
                        if (merge_is_target) return true;
                        const BrKind bk = (exit_of_[fwd] != kNone) ? BrKind::loop_break : BrKind::label;
                        return emitBr(bk, fwd, -1, why);
                    }
                case IfMode::hoist:
                {
                    const uint32_t other = n.hoist_then ? n.b : n.a;
                    const uint32_t hoisted = n.hoist_then ? n.a : n.b;
                    if (f.phase == 0u)
                    {
                        f.m = newLabel();
                        if (isPure(other))
                        {
                            const uint32_t merge = f.m;
                            stack.pop_back();
                            evalIfCond(n);
                            uint32_t lo = 0;
                            if (!pureArm(other, n.hoist_then ? 2u : 1u, lo, why)) return false;
                            put(Step::Op::branch_cond, n.hoist_then ? merge : lo, n.hoist_then ? lo : merge);
                            put(Step::Op::label, merge);
                            stack.push_back({hoisted});
                            return true;
                        }
                        ctx_.push_back({Ctx::Type::sel, kNone, kNone, f.m, 0u, kNone});
                        evalIfCond(n);
                        const uint32_t lo = newLabel();
                        put(Step::Op::selection_merge, f.m);
                        put(Step::Op::branch_cond, n.hoist_then ? f.m : lo, n.hoist_then ? lo : f.m);
                        put(Step::Op::label, lo);
                        f.phase = 1u;
                        stack.push_back({other});
                        return true;
                    }
                    const uint32_t merge = f.m;
                    stack.pop_back();
                    ctx_.pop_back();
                    put(Step::Op::label, merge);
                    stack.push_back({hoisted});
                    return true;
                }
                }
                return fail(why, "bad selection mode");
            }

            // Every block is opened by a label and closed by exactly one terminator.
            static bool checkBlocks(const std::vector<Step>& steps, std::string* why)
            {
                bool open = true;
                for (const Step& s : steps)
                {
                    switch (s.kind)
                    {
                    case Step::Op::label:
                        if (open) return fail(why, "label inside an open block");
                        open = true;
                        break;
                    case Step::Op::branch:
                    case Step::Op::branch_cond:
                    case Step::Op::switch_default:
                    case Step::Op::switch_pending:
                    case Step::Op::exit:
                    case Step::Op::unreachable:
                        if (!open) return fail(why, "terminator outside a block");
                        open = false;
                        break;
                    default:
                        if (!open) return fail(why, "instruction outside a block");
                        break;
                    }
                }
                if (open) return fail(why, "function falls off its end");
                return true;
            }

        public:
            std::vector<uint32_t> cascade_blocks_{}; // IR blocks reached through a cascade

        private:
            const ir::Program& prog_;
            const std::vector<bool>& split_;
            bool flatten_{false};
            std::vector<Gnode> nodes_{};
            std::vector<bool> reachable_{};
            std::vector<uint32_t> rpo_{};
            std::vector<uint32_t> rpo_index_{};
            std::vector<uint32_t> idom_{};
            std::vector<std::vector<uint32_t>> dom_children_{};
            std::vector<uint32_t> dom_pre_{};
            std::vector<uint32_t> dom_post_{};
            std::vector<LoopInfo> loops_{};
            std::vector<uint32_t> header_loop_{};
            std::vector<uint32_t> loop_of_{};
            std::vector<uint32_t> exit_of_{};
            std::vector<bool> merge_{};
            std::vector<std::vector<uint32_t>> merge_children_{};
            std::vector<uint32_t> placed_{};
            std::vector<Anode> ast_{};

            std::vector<Ctx> ctx_{};
            std::vector<Step> steps_{};
            uint32_t labels_{0};
            bool uses_selector_{false};
            bool uses_pending_{false};
            uint32_t loops_emitted_{0};
            uint32_t exit_dispatches_{0};
            uint32_t entry_dispatches_{0};
            uint32_t switch_blocks_{0};
            uint32_t cascades_{0};
            uint32_t max_depth_{0};
        };
    } // namespace

    bool dispatchLoopForced()
    {
        static const bool forced = [] {
            const char* v = std::getenv("AME_SHADER_CFG");
            return v != nullptr && std::string_view(v) == "dispatch";
        }();
        return forced;
    }

    bool loopMergeReachable(const StructuredProgram& sp, uint32_t merge) noexcept
    {
        for (size_t i = 0; i + 1u < sp.steps.size(); ++i)
        {
            if (sp.steps[i].kind == Step::Op::label && sp.steps[i].a == merge)
            {
                return sp.steps[i + 1u].kind != Step::Op::unreachable;
            }
        }
        return false;
    }

    std::optional<StructuredProgram> structurize(const ir::Program& prog, std::string* why)
    {
        // Cascades come mostly from small join blocks reached from many nesting levels; duplicating those per
        // predecessor and structuring again removes most of them (each cascade costs the driver a selector phi and
        // a check at every construct it passes).
        constexpr size_t kSplitInsts = 8;
        constexpr int kSplitRounds = 4;
        std::vector<bool> split;
        std::optional<StructuredProgram> best;
        for (int round = 0; round <= kSplitRounds; ++round)
        {
            StructuredProgram out{};
            Structurizer s(prog, split);
            if (!s.run(out, why))
            {
                if (!best) return std::nullopt;
                break;
            }
            const bool better = !best || out.cascades < best->cascades;
            if (better) best = std::move(out);
            if (!better || best->cascades == 0u) break;
            bool grew = false;
            split.resize(prog.blocks.size(), false);
            for (const uint32_t b : s.cascade_blocks_)
            {
                if (!split[b] && prog.blocks[b].insts.size() <= kSplitInsts)
                {
                    split[b] = true;
                    grew = true;
                }
            }
            if (!grew) break;
        }
        // When nested Ak::block constructs still create deep towers or heavy cascade ladders, re-run with flat RPO
        // sibling sequences so nesting stays shallow and cascade blocks collapse.
        constexpr uint32_t kFlattenCascades = 16u;
        constexpr uint32_t kFlattenDepth = 32u;
        if (!best || best->cascades > kFlattenCascades || best->max_depth > kFlattenDepth)
        {
            const std::vector<bool> no_split;
            StructuredProgram flat_out{};
            Structurizer fs(prog, no_split, true);
            if (fs.run(flat_out, why))
            {
                if (!best || flat_out.max_depth < best->max_depth ||
                    (flat_out.max_depth == best->max_depth && flat_out.steps.size() < best->steps.size()))
                {
                    best = std::move(flat_out);
                }
            }
        }
        return best;
    }
} // namespace ame::shader::cfg
