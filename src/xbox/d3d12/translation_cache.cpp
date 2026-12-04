#include "xbox/d3d12/translation_cache.hpp"

#include "common/config.hpp"
#include "common/file_util.hpp"
#include "common/log.hpp"
#include "shader/compiler.hpp"
#include "xbox/d3d12/compile_counts.hpp"

#include <zlib.h>

#include <cstring>
#include <string>
#include <type_traits>

namespace ame::xbox::d3d12
{
    namespace
    {
        constexpr char kMagic[8] = {'A', 'M', 'E', 'X', 'L', 'A', 'T', '1'};

        struct EntryHeader
        {
            char magic[8];
            Md5Digest build_id;
            Md5Digest key;
            uint64_t payload_size; // before compression
        };
        static_assert(sizeof(EntryHeader) == 48 && std::is_trivially_copyable_v<EntryHeader>);

        // Hashed as raw bytes, so a new feature flag changes every key.
        static_assert(std::has_unique_object_representations_v<shader::TargetFeatures>);
    } // namespace

    void TranslationCache::open(std::filesystem::path dir, std::string_view build_id)
    {
        if (dir.empty())
        {
            return;
        }
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec)
        {
            AME_LOG_WARN("d3d12_xs", "translation cache: cannot create %s (%s); disabled", dir.string().c_str(),
                         ec.message().c_str());
            return;
        }
        dir_ = std::move(dir);
        build_id_ = Md5::of(build_id.data(), build_id.size());
        AME_LOG_INFO("d3d12_xs", "translation cache: %s (translator build %.*s)", dir_.string().c_str(),
                     static_cast<int>(build_id.size()), build_id.data());
    }

    Md5 TranslationCache::keyBase(std::string_view kind, const shader::TargetFeatures& features)
    {
        Md5 h;
        // The settings flagged kConfigTranslation change what the translator emits (or print only while
        // translating), so each value is its own key space.
        const std::string env = translationSettings(ame::config());
        const uint64_t sizes[2] = {kind.size(), env.size()};
        h.updateValue(sizes).update(kind).update(env).updateValue(features);
        return h;
    }

    void TranslationCache::hashProgram(Md5& h, const shader::NativeProgram& p)
    {
        const uint32_t header[10] = {
            static_cast<uint32_t>(p.stage),
            p.wave32 ? 1u : 0u,
            p.vgpr_count,
            p.sgpr_count,
            p.lds_bytes,
            p.compute_pgm_rsrc2,
            p.threadgroup_size[0],
            p.threadgroup_size[1],
            p.threadgroup_size[2],
            static_cast<uint32_t>(p.code.size()),
        };
        h.updateValue(header);
        if (!p.code.empty())
        {
            h.update(p.code.data(), p.code.size() * sizeof(uint32_t));
        }

        const uint32_t rl_count = static_cast<uint32_t>(p.root_layout.size());
        h.updateValue(rl_count);
        for (const shader::RootLayoutEntry& rl : p.root_layout)
        {
            const uint32_t fields[6] = {
                rl.root_type, rl.table_offset_dwords, rl.user_sgprs, rl.base_register, rl.first_user_data_dword,
                rl.root_slot,
            };
            h.updateValue(fields);
        }

        const uint32_t ur_count = static_cast<uint32_t>(p.used_resources.size());
        h.updateValue(ur_count);
        for (const shader::UsedResourceEntry& ur : p.used_resources)
        {
            const uint32_t fields[8] = {
                ur.resource_type, ur.root_type, ur.table_offset_dwords, ur.lower_bound, ur.stride,
                ur.descriptor_dwords, ur.first_user_data_dword, ur.root_slot,
            };
            h.updateValue(fields);
        }

        const shader::GraphicsMetadata& g = p.graphics;
        const uint32_t g_hdr[21] = {
            g.d3d_shader_kind,
            g.spi_ps_input_addr,
            g.db_shader_control,
            g.cb_shader_mask,
            g.export_patch_dwords,
            g.spi_vs_out_config,
            g.spi_shader_pos_format,
            g.pa_cl_vs_out_cntl,
            g.mesh_group_lanes,
            g.mesh_max_vertices,
            g.mesh_max_primitives,
            g.mesh_output_topology,
            g.esgs_item_dwords,
            g.gsvs_vertex_dwords,
            g.gsvs_prim_dwords,
            g.gs_max_vertices,
            g.gs_instances,
            g.gs_input_primitive,
            g.gs_output_topology,
            g.gs_output_stream_mask,
            g.gs_max_vertex_count,
        };
        h.updateValue(g_hdr);

        const uint32_t ps_in_count = static_cast<uint32_t>(g.ps_inputs.size());
        h.updateValue(ps_in_count);
        for (const shader::PsInputEntry& e : g.ps_inputs)
        {
            const uint8_t fields[8] = {e.usage, e.sig_row, e.mask, e.attr, e.default_value, e.sig_row2, e.param, e.flags};
            h.updateValue(fields);
        }

        for (const shader::PsExportPatch& mp : g.mrt_patches)
        {
            h.updateValue(mp.offset_dwords);
            if (mp.offset_dwords != 0xFFFFFFFFu)
            {
                h.updateValue(mp.variants);
            }
        }

        const uint32_t vs_in_count = static_cast<uint32_t>(g.vs_inputs.size());
        h.updateValue(vs_in_count);
        for (const shader::VsInputEntry& e : g.vs_inputs)
        {
            const uint8_t fields[5] = {e.usage, e.sig_row, e.mask, e.vgpr, e.last_channel};
            h.updateValue(fields);
        }

        const uint32_t out_count = static_cast<uint32_t>(g.outputs.size());
        h.updateValue(out_count);
        for (const shader::VsOutputEntry& e : g.outputs)
        {
            const uint8_t fields[6] = {e.usage, e.sig_row, e.param, e.sig_row2, e.slot, e.flags};
            h.updateValue(fields);
        }

        auto hash_sig = [&](const std::vector<shader::SignatureElement>& sig) {
            const uint32_t n = static_cast<uint32_t>(sig.size());
            h.updateValue(n);
            for (const shader::SignatureElement& s : sig)
            {
                const uint32_t name_len = static_cast<uint32_t>(s.semantic_name.size());
                h.updateValue(name_len);
                if (name_len != 0)
                {
                    h.update(s.semantic_name.data(), name_len);
                }
                const uint32_t fields[8] = {
                    s.semantic_index, s.stream, s.system_value, s.component_type, s.register_index,
                    s.mask, s.rw_mask, s.min_precision,
                };
                h.updateValue(fields);
            }
        };
        hash_sig(g.input_signature);
        hash_sig(g.output_signature);
        hash_sig(g.primitive_signature);
    }

    std::filesystem::path TranslationCache::pathOf(const Md5Digest& key) const
    {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string name;
        for (const uint8_t b : key)
        {
            name += kHex[b >> 4];
            name += kHex[b & 15];
        }
        return dir_ / (name + ".xlat");
    }

    std::optional<std::vector<uint8_t>> TranslationCache::load(const Md5Digest& key) const
    {
        if (!enabled())
        {
            return std::nullopt;
        }
        const auto file = readFile(pathOf(key));
        EntryHeader h{};
        if (!file || file->size() < sizeof(h))
        {
            return std::nullopt;
        }
        std::memcpy(&h, file->data(), sizeof(h));
        std::optional<std::vector<uint8_t>> out;
        if (std::memcmp(h.magic, kMagic, sizeof(kMagic)) == 0 && h.build_id == build_id_ && h.key == key &&
            h.payload_size <= (uint64_t{1} << 32))
        {
            // zlib checks the stream's Adler-32, so a damaged entry fails here.
            std::vector<uint8_t> payload(h.payload_size);
            uLongf size = static_cast<uLongf>(payload.size());
            if (uncompress(payload.data(), &size, file->data() + sizeof(h),
                           static_cast<uLong>(file->size() - sizeof(h))) == Z_OK &&
                size == payload.size())
            {
                out = std::move(payload);
            }
        }
        return out;
    }

    void TranslationCache::store(const Md5Digest& key, std::span<const uint8_t> payload) const
    {
        if (!enabled())
        {
            return;
        }
        EntryHeader h{};
        std::memcpy(h.magic, kMagic, sizeof(kMagic));
        h.build_id = build_id_;
        h.key = key;
        h.payload_size = payload.size();
        uLongf packed = compressBound(static_cast<uLong>(payload.size()));
        std::vector<uint8_t> file(sizeof(h) + packed);
        // Level 1: GTA 6 translations still shrink about 3x, and the cold boot that fills the cache stays cheap.
        if (compress2(file.data() + sizeof(h), &packed, payload.data(), static_cast<uLong>(payload.size()), 1) != Z_OK)
        {
            return;
        }
        std::memcpy(file.data(), &h, sizeof(h));
        file.resize(sizeof(h) + packed);
        if (writeFileAtomic(pathOf(key), file, uniqueTempSuffix()))
        {
            stores_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void TranslationCache::count(bool hit) const
    {
        noteTranslationCacheResult(hit);
        (hit ? hits_ : misses_).fetch_add(1, std::memory_order_relaxed);
        if (lookups_.fetch_add(1, std::memory_order_relaxed) % 5000 == 4999)
        {
            const Counts c = stats();
            AME_LOG_INFO("d3d12_xs", "translation cache: %llu hits, %llu misses, %llu stored",
                         static_cast<unsigned long long>(c.hits), static_cast<unsigned long long>(c.misses),
                         static_cast<unsigned long long>(c.stores));
        }
    }

    TranslationCache::Counts TranslationCache::stats() const noexcept
    {
        return {hits_.load(std::memory_order_relaxed), misses_.load(std::memory_order_relaxed),
                stores_.load(std::memory_order_relaxed)};
    }
} // namespace ame::xbox::d3d12
