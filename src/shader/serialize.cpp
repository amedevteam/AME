#include "shader/serialize.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace ame::shader
{
    namespace
    {
        // Counts an aggregate's fields: the most initializers that convert to anything which T{...} accepts.
        struct AnyField
        {
            template <class T>
            operator T() const;
        };

        template <class T, class... F>
        consteval size_t fieldCount()
        {
            if constexpr (requires { T{F{}..., AnyField{}}; })
            {
                return fieldCount<T, F..., AnyField>();
            }
            else
            {
                return sizeof...(F);
            }
        }

        // A field added to one of these structs must be added to its io() below as well (then update the count).
        static_assert(fieldCount<ResourceBinding>() == 30, "update io(resource_binding)");
        static_assert(fieldCount<InstResourceInfo>() == 19, "update io(inst_resource_info)");
        static_assert(fieldCount<UserDataRead>() == 2, "update io(user_data_read)");
        static_assert(fieldCount<ResourcePlan>() == 8, "update io(resource_plan)");
        static_assert(fieldCount<InterfaceSemantic>() == 4, "update io(interface_semantic)");
        static_assert(fieldCount<InterfaceLocation>() == 7, "update io(interface_location)");
        static_assert(fieldCount<RenderTargetOutput>() == 3, "update io(render_target_output)");
        static_assert(fieldCount<GraphicsInterface>() == 25, "update io(graphics_interface)");
        static_assert(fieldCount<CompiledGraphicsStage>() == 11, "update io(compiled_graphics_stage)");
        static_assert(fieldCount<CompiledSpirv>() == 19, "update io(compiled_spirv)");
        static_assert(fieldCount<RtCoverage>() == 13, "update io(rt_coverage)");

        struct Writer
        {
            static constexpr bool reading = false;
            std::vector<uint8_t>& out;

            void raw(const void* p, size_t n)
            {
                const auto* b = static_cast<const uint8_t*>(p);
                out.insert(out.end(), b, b + n);
            }
            bool size(uint64_t& n)
            {
                raw(&n, sizeof(n));
                return true;
            }
        };

        struct Reader
        {
            static constexpr bool reading = true;
            std::span<const uint8_t> in;
            bool failed{false};

            void raw(void* p, size_t n)
            {
                if (failed || in.size() < n)
                {
                    failed = true;
                    return;
                }
                std::memcpy(p, in.data(), n);
                in = in.subspan(n);
            }
            // A count of elements that take at least one byte each, so damaged data cannot ask for a huge resize.
            bool size(uint64_t& n)
            {
                raw(&n, sizeof(n));
                if (n > in.size())
                {
                    failed = true;
                }
                return !failed;
            }
        };

        // Declared up front: the container overloads below reach these through unqualified calls.
        template <class A> void io(A& a, ResourceBinding& b);
        template <class A> void io(A& a, InstResourceInfo& i);
        template <class A> void io(A& a, UserDataRead& u);
        template <class A> void io(A& a, InterfaceSemantic& s);
        template <class A> void io(A& a, InterfaceLocation& l);
        template <class A> void io(A& a, RenderTargetOutput& r);

        template <class A, class T>
            requires std::is_arithmetic_v<T> || std::is_enum_v<T>
        void io(A& a, T& v)
        {
            a.raw(&v, sizeof(v));
        }

        template <class A, class T, size_t N>
        void io(A& a, std::array<T, N>& v)
        {
            for (auto& e : v)
            {
                io(a, e);
            }
        }

        template <class A>
        void io(A& a, std::string& s)
        {
            uint64_t n = s.size();
            if (!a.size(n))
            {
                return;
            }
            s.resize(n);
            a.raw(s.data(), n);
        }

        template <class A, class T>
        void io(A& a, std::vector<T>& v)
        {
            uint64_t n = v.size();
            if (!a.size(n))
            {
                return;
            }
            v.resize(n);
            if constexpr (std::is_arithmetic_v<T>)
            {
                a.raw(v.data(), n * sizeof(T));
            }
            else
            {
                for (auto& e : v)
                {
                    io(a, e);
                }
            }
        }

        template <class A, class F, class S>
        void io(A& a, std::pair<F, S>& p)
        {
            io(a, p.first);
            io(a, p.second);
        }

        // Written in key order, so equal plans encode to equal bytes.
        template <class A, class K, class V>
        void io(A& a, std::unordered_map<K, V>& m)
        {
            std::vector<std::pair<K, V>> items;
            if constexpr (!A::reading)
            {
                items.assign(m.begin(), m.end());
                std::sort(items.begin(), items.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
            }
            io(a, items);
            if constexpr (A::reading)
            {
                m.clear();
                m.insert(items.begin(), items.end());
            }
        }

        template <class A, class... T>
        void fields(A& a, T&... v)
        {
            (io(a, v), ...);
        }

        template <class A>
        void io(A& a, ResourceBinding& b)
        {
            fields(a, b.binding, b.kind, b.stride_bytes, b.user_data_dword, b.table_offset_bytes, b.descriptor_dwords,
                   b.is_oracle_builtin, b.is_fallback, b.fallback, b.is_root_descriptor, b.dim, b.stype, b.atomic_image, b.atomic64,
                   b.depth_compare, b.is_array, b.array_stride_bytes, b.is_address_table, b.is_as_table, b.typed_table_slot, b.words_table_slot,
                   b.runtime_stride, b.offset_entry, b.is_typed_buffer_table, b.is_bindless_resource_indir,
                   b.is_bindless_sampler_indir, b.uses_heap_typed_table, b.has_inline_desc, b.inline_desc,
                   b.debug_name);
        }

        template <class A>
        void io(A& a, InstResourceInfo& i)
        {
            fields(a, i.binding, i.kind, i.stride_bytes, i.is_descriptor_fetch, i.loads_descriptor_words, i.resolved,
                   i.raw_address, i.code_address, i.has_sampler, i.sampler_binding, i.buf_word3_known, i.buf_word3,
                   i.indexed, i.index_sgpr, i.index_shift, i.index_non_uniform, i.sampler_indexed,
                   i.sampler_index_sgpr, i.sampler_index_shift);
        }

        template <class A>
        void io(A& a, UserDataRead& u)
        {
            fields(a, u.sgpr, u.dword);
        }

        template <class A>
        void io(A& a, ResourcePlan& p)
        {
            fields(a, p.oracle_abi, p.tgid_y_en, p.tgid_z_en, p.bindings, p.user_data, p.inst_map,
                   p.waterfall_readfirstlanes, p.single_trip_branches);
        }

        template <class A>
        void io(A& a, InterfaceSemantic& s)
        {
            fields(a, s.name, s.index, s.mask, s.system_value);
        }

        template <class A>
        void io(A& a, InterfaceLocation& l)
        {
            fields(a, l.location, l.hw_slot, l.high_half, l.type, l.mode, l.sampling, l.semantics);
        }

        template <class A>
        void io(A& a, RenderTargetOutput& r)
        {
            fields(a, r.index, r.type, r.write_mask);
        }

        template <class A>
        void io(A& a, GraphicsInterface& g)
        {
            fields(a, g.stage, g.wave32, g.subgroup_size, g.inputs, g.outputs, g.render_targets, g.writes_position,
                   g.writes_depth, g.writes_stencil, g.writes_sample_mask, g.may_discard, g.early_fragment_tests,
                   g.clip_distances, g.cull_distances, g.mesh_workgroup_size, g.mesh_max_vertices,
                   g.mesh_max_primitives, g.legacy_es, g.esgs_slots, g.gs_input_vertices, g.gs_max_output_vertices,
                   g.gs_invocations, g.gs_output_topology, g.required_features, g.spirv_extensions);
        }

        template <class A>
        void io(A& a, CompiledGraphicsStage& s)
        {
            fields(a, s.spirv, s.interface, s.resources, s.dispatch_blocks, s.cfg, s.cfg_fallback, s.per_thread,
                   s.thread_blockers, s.tir, s.tir_decline);
        }

        template <class A>
        void io(A& a, RtCoverage& r)
        {
            fields(a, r.sites, r.traversals, r.short_stack, r.one_exit, r.any_hit, r.live_outs, r.live_outs_unknown,
                   r.classified, r.tir_sites, r.sites_outside, r.lifted, r.lift_decline, r.order_dependent);
        }

        template <class A>
        void io(A& a, CompiledSpirv& s)
        {
            fields(a, s.words, s.dispatch_blocks, s.cfg, s.cfg_fallback, s.address_table_binding,
                   s.typed_buffer_table_binding, s.typed_table_entries, s.as_table_binding, s.subgroup_size,
                   s.local_size, s.dual_bank, s.half_wave, s.thread_blockers, s.per_thread, s.simt, s.tir,
                   s.tir_decline, s.rt);
        }

        template <class A>
        void io(A& a, CompiledCompute& c)
        {
            fields(a, c.spirv, c.plan);
        }

        template <class T>
        void encode(const T& value, std::vector<uint8_t>& out)
        {
            Writer w{out};
            // The writer only reads through the reference.
            io(w, const_cast<T&>(value));
        }

        template <class T>
        bool decode(std::span<const uint8_t> data, T& out)
        {
            Reader r{data};
            T value{};
            io(r, value);
            if (r.failed || !r.in.empty())
            {
                return false;
            }
            out = std::move(value);
            return true;
        }
    } // namespace

    void serialize(const CompiledGraphicsStage& stage, std::vector<uint8_t>& out)
    {
        encode(stage, out);
    }

    bool deserialize(std::span<const uint8_t> data, CompiledGraphicsStage& out)
    {
        return decode(data, out);
    }

    void serialize(const CompiledCompute& compute, std::vector<uint8_t>& out)
    {
        encode(compute, out);
    }

    bool deserialize(std::span<const uint8_t> data, CompiledCompute& out)
    {
        return decode(data, out);
    }
} // namespace ame::shader
