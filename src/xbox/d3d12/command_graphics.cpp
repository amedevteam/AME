// Graphics dynamic rendering, pipeline state binding, draws, indirect execution, clears, and draw tracing.

#include "xbox/d3d12/command_execute_internal.hpp"
#include "platform/host_vm.hpp"
#include "xbox/d3d12/texture_layout.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <utility>

namespace ame::xbox::d3d12
{
    namespace
    {
        VkPrimitiveTopology vkTopology(uint32_t t) noexcept
        {
            switch (t)
            {
            case 1: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
            case 2: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
            case 3: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
            case 5: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
            case kTopologyTriangleFan: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
            case 10: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
            case 11: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
            case 12: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
            case 13: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
            default: return t >= 33 && t <= 64 ? VK_PRIMITIVE_TOPOLOGY_PATCH_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            }
        }

        bool stripTopology(VkPrimitiveTopology t) noexcept
        {
            return t == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP || t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ||
                   t == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY ||
                   t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
        }

        VkBlendFactor vkBlend(uint32_t b) noexcept
        {
            switch (b)
            {
            case 1: return VK_BLEND_FACTOR_ZERO;
            case 3: return VK_BLEND_FACTOR_SRC_COLOR;
            case 4: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
            case 5: return VK_BLEND_FACTOR_SRC_ALPHA;
            case 6: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            case 7: return VK_BLEND_FACTOR_DST_ALPHA;
            case 8: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
            case 9: return VK_BLEND_FACTOR_DST_COLOR;
            case 10: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
            case 11: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
            case 14: return VK_BLEND_FACTOR_CONSTANT_COLOR;
            case 15: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
            case 16: return VK_BLEND_FACTOR_SRC1_COLOR;
            case 17: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
            case 18: return VK_BLEND_FACTOR_SRC1_ALPHA;
            case 19: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
            case 20: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
            case 21: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
            default: return VK_BLEND_FACTOR_ONE;
            }
        }

        // An A8_UNORM target is backed by R8_UNORM (the PS exports alpha into both .r and .a). When moving the alpha
        // blend equation into the color slot, destination alpha lives in .r (attachment alpha is always 1) and
        // D3D12_BLEND_BLEND_FACTOR / SRC_ALPHA_SATURATE keep their alpha-slot semantics.
        VkBlendFactor a8ColorBlendFactor(VkBlendFactor f) noexcept
        {
            switch (f)
            {
            case VK_BLEND_FACTOR_DST_ALPHA: return VK_BLEND_FACTOR_DST_COLOR;
            case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
            case VK_BLEND_FACTOR_CONSTANT_COLOR: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
            case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
            case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE: return VK_BLEND_FACTOR_ONE;
            default: return f;
            }
        }

        VkBlendOp vkBlendOp(uint32_t op) noexcept
        {
            switch (op)
            {
            case 2: return VK_BLEND_OP_SUBTRACT;
            case 3: return VK_BLEND_OP_REVERSE_SUBTRACT;
            case 4: return VK_BLEND_OP_MIN;
            case 5: return VK_BLEND_OP_MAX;
            default: return VK_BLEND_OP_ADD;
            }
        }

        // D3D12_COMPARISON_FUNC (1 never .. 8 always) and D3D12_STENCIL_OP (1 keep .. 8 decr) are VkCompareOp /
        // VkStencilOp + 1. The Xbox-only stencil ops (9-16) have no Vulkan equivalent.
        VkCompareOp vkCompare(uint32_t f) noexcept
        {
            return f >= 1 && f <= 8 ? static_cast<VkCompareOp>(f - 1) : VK_COMPARE_OP_ALWAYS;
        }

        VkStencilOp vkStencilOp(uint32_t op) noexcept
        {
            return op >= 1 && op <= 8 ? static_cast<VkStencilOp>(op - 1) : VK_STENCIL_OP_KEEP;
        }
    } // namespace

    void Translation::traceDraw(const GraphicsPipeline& p, const std::vector<const GraphicsShader*>& shaders,
                                const Cmd& c, const GraphicsState& g)
    {
        endRendering();
        const uint32_t index = traced_draws++;
        std::string desc;
        for (const GraphicsShader* sh : shaders)
        {
            char part[64];
            std::snprintf(part, sizeof(part), " %s %016llx",
                          sh->stage == VK_SHADER_STAGE_FRAGMENT_BIT   ? "PS"
                          : sh->stage == VK_SHADER_STAGE_GEOMETRY_BIT ? "GS"
                          : sh->stage == VK_SHADER_STAGE_MESH_BIT_EXT ? "MS"
                                                                      : "VS",
                          static_cast<unsigned long long>(shader::programCodeHash(sh->program.code)));
            desc += part;
        }
        for (size_t i = 0; i < colors.size(); ++i)
        {
            const Attachment& a = colors[i];
            if (!a.image)
            {
                continue;
            }
            char part[96];
            std::snprintf(part, sizeof(part), " RT%zu %011llx %ux%u f%d", i,
                          static_cast<unsigned long long>(a.image->desc.va), a.width, a.height, a.format);
            desc += part;
            const VkImageDesc& d = a.image->desc;
            if (d.type != VK_IMAGE_TYPE_2D || d.samples != VK_SAMPLE_COUNT_1_BIT || !frameDumpSupported(d.format))
            {
                continue;
            }
            if (auto rb = recordReadback(vk, cb, a.image->image, d.format, d.width, d.height))
            {
                char name[64];
                std::snprintf(name, sizeof(name), "d%03u_rt%zu_%011llx.png", index, i,
                              static_cast<unsigned long long>(d.va));
                rb->name = name;
                rb->what = "draw target";
                draw_readbacks.push_back(std::move(rb));
            }
        }
        // Images: VA, size, format, and G when the GPU produced the contents (C: uploaded from guest memory).
        for (const VkGuestImage* img : std::exchange(traced_images, {}))
        {
            char part[96];
            std::snprintf(part, sizeof(part), " tex %011llx %ux%u f%d %s",
                          static_cast<unsigned long long>(img->desc.va), img->desc.width, img->desc.height,
                          img->desc.format, img->gpu_written ? "G" : "C");
            desc += part;
        }
        // Vertex inputs: location, Vulkan format, offset, slot, the slot's stride and its first vertex.
        for (const auto& a : p.attributes)
        {
            const VertexBufferView& v = g.vertex_buffers[a.binding];
            char part[160];
            int n = std::snprintf(part, sizeof(part), " in%u f%d +%u slot%u stride %u size %u", a.location, a.format,
                                  a.offset, a.binding, v.stride_in_bytes, v.size_in_bytes);
            if (v.buffer_location && a.offset + 16 <= v.size_in_bytes)
            {
                const auto* b = reinterpret_cast<const uint8_t*>(v.buffer_location + a.offset);
                n += std::snprintf(part + n, sizeof(part) - n, " [%02x%02x%02x%02x %02x%02x%02x%02x]", b[0], b[1],
                                   b[2], b[3], b[4], b[5], b[6], b[7]);
            }
            desc += part;
        }
        AME_LOG_INFO("d3d12_xs", "frame dump: draw %u op %u topology %u pso %p:%s", index,
                     static_cast<unsigned>(c.op), st_topology, static_cast<const void*>(&p), desc.c_str());
    }

    // AME_PRESENT_DUMP ...,drawlog: one line per draw of the dumped frame with its stages, counts, targets, blend and
    // depth/stencil state, then a line per root parameter (table address, constants, root VA) and per table entry a
    // stage reads (descriptor words; for a CBV also its first 16 dwords).
    void Translation::logDraw(const ExecState& st, const GraphicsPipeline& p,
                              const std::vector<const GraphicsShader*>& shaders, const Cmd& c)
    {
        const uint32_t index = logged_draws++;
        std::string desc;
        char part[192];
        for (const GraphicsShader* sh : shaders)
        {
            std::snprintf(part, sizeof(part), " %s %016llx", sh->stage == VK_SHADER_STAGE_FRAGMENT_BIT ? "PS" : "VS",
                          static_cast<unsigned long long>(shader::programCodeHash(sh->program.code)));
            desc += part;
        }
        for (size_t i = 0; i < colors.size(); ++i)
        {
            if (colors[i].image)
            {
                std::snprintf(part, sizeof(part), " RT%zu %011llx %ux%u f%d", i,
                              static_cast<unsigned long long>(colors[i].image->desc.va), colors[i].width,
                              colors[i].height, colors[i].format);
                desc += part;
            }
        }
        if (depth.image)
        {
            std::snprintf(part, sizeof(part), " DS %011llx %ux%u f%d", static_cast<unsigned long long>(depth.image->desc.va),
                          depth.width, depth.height, depth.format);
            desc += part;
        }
        const RenderTargetBlendDesc& b = p.blend.render_target[0];
        const DepthStencilDesc1& ds = p.depth_stencil;
        AME_LOG_INFO("d3d12_xs",
                     "draw log: %u op %u args %u/%u/%u topo %u%s | blend0 en%u %u/%u/%u a %u/%u/%u wm%x | depth en%u "
                     "w%u f%u | stencil en%u rm%02x wm%02x ref %u front %u/%u/%u f%u back %u/%u/%u f%u",
                     index, static_cast<unsigned>(c.op), mark_args[0], mark_args[1], mark_args[2], st.gfx.topology,
                     desc.c_str(), b.blend_enable, b.src_blend, b.dest_blend, b.blend_op, b.src_blend_alpha,
                     b.dest_blend_alpha, b.blend_op_alpha, b.render_target_write_mask, ds.depth_enable,
                     ds.depth_write_mask, ds.depth_func, ds.stencil_enable, ds.stencil_read_mask, ds.stencil_write_mask,
                     st.gfx.stencil_ref, ds.front_face.stencil_fail_op, ds.front_face.stencil_depth_fail_op,
                     ds.front_face.stencil_pass_op, ds.front_face.stencil_func, ds.back_face.stencil_fail_op,
                     ds.back_face.stencil_depth_fail_op, ds.back_face.stencil_pass_op, ds.back_face.stencil_func);

        const RootState& roots = st.graphics;
        const RootSignatureObj* rs = roots.root_signature.get();
        for (size_t i = 0; rs && i < rs->layout.parameters.size() && i < roots.params.size(); ++i)
        {
            const auto& prm = rs->layout.parameters[i];
            const RootParamState& v = roots.params[i];
            std::string vals;
            if (prm.type == 1) // 32-bit constants
            {
                for (uint32_t k = 0; k < std::min<uint32_t>(prm.num_32bit_values, 16u); ++k)
                {
                    std::snprintf(part, sizeof(part), " %08x", v.constants[k]);
                    vals += part;
                }
            }
            std::array<uint32_t, 48> t{};
            if (prm.type == 0 && v.table && platform::vmRead(v.table, t.data(), sizeof(t)))
            {
                for (size_t e = 0; e < t.size(); e += 8)
                {
                    std::snprintf(part, sizeof(part), " [%08x %08x %08x %08x]", t[e], t[e + 1], t[e + 2], t[e + 3]);
                    vals += part;
                }
            }
            AME_LOG_INFO("d3d12_xs", "draw log: %u   p%zu type %u table %011llx va %011llx%s", index, i, prm.type,
                         static_cast<unsigned long long>(v.table), static_cast<unsigned long long>(v.va), vals.c_str());
        }
        for (const GraphicsShader* sh : shaders)
        {
            for (const auto& u : sh->program.used_resources)
            {
                if (u.root_type != shader::root_entry::table || u.root_slot >= roots.params.size())
                {
                    continue;
                }
                const uint64_t at = roots.params[u.root_slot].table + u.table_offset_dwords * 4ull;
                std::array<uint32_t, 8> w{};
                const bool ok = roots.params[u.root_slot].table != 0 && platform::vmRead(at, w.data(), sizeof(w));
                std::string words;
                for (uint32_t x : w)
                {
                    std::snprintf(part, sizeof(part), " %08x", x);
                    words += part;
                }
                std::string cb;
                // SRV T# of a small image (gradient ramps, dither tables): its first texels in guest memory.
                const uint32_t tex_w = (w[2] & 0x3FFFu) + 1u;
                const uint32_t tex_h = ((w[2] >> 14) & 0x3FFFu) + 1u;
                if (ok && u.resource_type == 0 && (w[3] >> 28) >= 8u && tex_w * tex_h <= 4096u)
                {
                    const uint64_t base = (w[0] | (uint64_t(w[1] & 0xFFu) << 32)) << 8;
                    std::array<uint32_t, 16> data{};
                    if (base && platform::vmRead(base, data.data(), sizeof(data)))
                    {
                        std::snprintf(part, sizeof(part), " tex %ux%u fmt%u mem", tex_w, tex_h, (w[1] >> 20) & 0x1FFu);
                        cb = part;
                        for (uint32_t x : data)
                        {
                            std::snprintf(part, sizeof(part), " %08x", x);
                            cb += part;
                        }
                    }
                }
                if (ok && u.resource_type == 2) // CBV: a V#, base in words 0-1
                {
                    const uint64_t base = w[0] | (uint64_t(w[1] & 0xFFFFu) << 32);
                    std::array<uint32_t, 16> data{};
                    if (base && platform::vmRead(base, data.data(), sizeof(data)))
                    {
                        cb = " cb";
                        for (uint32_t x : data)
                        {
                            std::snprintf(part, sizeof(part), " %08x", x);
                            cb += part;
                        }
                    }
                }
                AME_LOG_INFO("d3d12_xs", "draw log: %u   %s s%u+%uB t%u r%u:%s%s%s", index,
                             sh->stage == VK_SHADER_STAGE_FRAGMENT_BIT ? "PS" : "VS", u.root_slot,
                             u.table_offset_dwords * 4u, u.resource_type, u.lower_bound, ok ? "" : " (unreadable)",
                             words.c_str(), cb.c_str());
            }
        }
    }


    // While the AME_TRACE_DUMP clock window is open, an ExecuteIndirect draw dumps its screen-sized colour targets
    // before and after it (`tag`), once the submission has completed.
    template <typename Shaders>
    void Translation::dumpWindowTargets(const Shaders& shaders, const Cmd& c, const char* tag)
    {
        const auto dir = traceWindowDir();
        if (!dir)
        {
            return;
        }
        uint64_t ps = 0;
        for (const auto& sh : shaders)
        {
            if (sh->stage == VK_SHADER_STAGE_FRAGMENT_BIT)
            {
                ps = shader::programCodeHash(sh->program.code);
            }
        }
        // AME_TRACE_DRAW_PS=<hash>[,...]: only these pixel shaders' draws, since every readback holds host memory
        // until its submission completes (dumping all indirect G-buffer draws ran a title past its memory limit).
        static const std::string only = [] {
            const char* env = std::getenv("AME_TRACE_DRAW_PS");
            return std::string(env ? env : "");
        }();
        char hex[17];
        std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(ps));
        if (!only.empty() && only.find(hex) == std::string::npos)
        {
            return;
        }
        endRendering();
        static std::atomic<uint32_t> seq{0};
        const uint32_t n = seq++;
        std::array<uint32_t, 5> rec{};
        platform::vmRead(c.b, rec.data(), sizeof(rec));
        AME_LOG_INFO("d3d12_xs", "trace: window indirect draw %u %s args %llx PS %016llx record [%u %u %u %u %u]", n, tag,
                     static_cast<unsigned long long>(c.b), static_cast<unsigned long long>(ps), rec[0], rec[1], rec[2],
                     rec[3], rec[4]);
        std::vector<std::pair<const VkGuestImage*, bool>> dumps; // image, is a colour target
        for (const Attachment& a : colors)
        {
            if (a.image && a.width >= 1280u && a.width <= 1920u && a.height <= 1080u)
            {
                dumps.emplace_back(a.image, true);
            }
        }
        if (std::strcmp(tag, "pre") == 0)
        {
            std::string srvs;
            for (const VkGuestImage* img : window_srvs)
            {
                char part[64];
                std::snprintf(part, sizeof(part), " %011llx %ux%u f%d%s", static_cast<unsigned long long>(img->desc.va),
                              img->desc.width, img->desc.height, img->desc.format,
                              img->rgb9e5_as_b10g11r11 ? " sub9e5" : "");
                srvs += part;
                if (img->desc.width <= 1920u && img->desc.height <= 1080u)
                {
                    dumps.emplace_back(img, false);
                }
            }
            if (window_pipeline)
            {
                const auto& b = window_pipeline->blend.render_target[0];
                srvs += " | blend0 en " + std::to_string(b.blend_enable) + " src " + std::to_string(b.src_blend) +
                        " dst " + std::to_string(b.dest_blend) + " op " + std::to_string(b.blend_op) + " mask " +
                        std::to_string(b.render_target_write_mask);
            }
            AME_LOG_INFO("d3d12_xs", "trace: window indirect draw %u images:%s", n, srvs.c_str());
            for (const std::string& r : recent_root_cmds)
            {
                AME_LOG_INFO("d3d12_xs", "trace: window indirect draw %u recent root call: %s", n, r.c_str());
            }
        }
        for (size_t i = 0; i < dumps.size(); ++i)
        {
            const VkGuestImage* img = dumps[i].first;
            const VkImageDesc& d = img->desc;
            if (d.type != VK_IMAGE_TYPE_2D || d.samples != VK_SAMPLE_COUNT_1_BIT || !frameDumpSupported(d.format))
            {
                continue;
            }
            std::shared_ptr<ImageReadback> rb = recordReadback(vk, cb, img->image, d.format, d.width, d.height);
            if (!rb)
            {
                continue;
            }
            char name[128];
            std::snprintf(name, sizeof(name), "draw%05u_%s_%016llx_%s%zu_%011llx_%ux%u_f%d_m0.png", n, tag,
                          static_cast<unsigned long long>(ps), dumps[i].second ? "rt" : "srv", i,
                          static_cast<unsigned long long>(d.va), d.width, d.height, d.format);
            completions.push_back([rb, path = *dir / name] {
                std::error_code ec;
                std::filesystem::create_directories(path.parent_path(), ec);
                if (const uint32_t bpp = vkFormatBytes(rb->format); bpp != 0u && rb->mapped)
                {
                    std::filesystem::path raw = path;
                    raw.replace_extension(".bin");
                    if (FILE* f = std::fopen(raw.string().c_str(), "wb"))
                    {
                        std::fwrite(rb->mapped, 1, size_t{rb->width} * rb->height * bpp, f);
                        std::fclose(f);
                    }
                }
                writeDump(path, finishReadback(*rb), "traced draw target");
            });
        }
    }

    // With AME_TRACE_PROGRAMS set, each distinct ExecuteIndirect draw (argument address, shaders) is logged once
    // with its argument records, topology and colour targets.
    void Translation::traceIndirectDraw(const std::vector<const GraphicsShader*>& shaders, const Cmd& c,
                                        const GraphicsState& g)
    {
        static const bool enabled = [] {
            const char* env = std::getenv("AME_TRACE_PROGRAMS");
            return env && *env;
        }();
        if (!enabled)
        {
            return;
        }
        std::string desc;
        uint64_t ps = 0;
        for (const GraphicsShader* sh : shaders)
        {
            const uint64_t h = shader::programCodeHash(sh->program.code);
            if (sh->stage == VK_SHADER_STAGE_FRAGMENT_BIT)
            {
                ps = h;
            }
            char part[64];
            std::snprintf(part, sizeof(part), " %s %016llx",
                          sh->stage == VK_SHADER_STAGE_FRAGMENT_BIT   ? "PS"
                          : sh->stage == VK_SHADER_STAGE_GEOMETRY_BIT ? "GS"
                          : sh->stage == VK_SHADER_STAGE_MESH_BIT_EXT ? "MS"
                                                                      : "VS",
                          static_cast<unsigned long long>(h));
            desc += part;
        }
        static std::mutex mutex;
        static std::set<std::tuple<uint64_t, uint64_t>> seen;
        {
            std::lock_guard lock(mutex);
            if (seen.size() >= 8192 || !seen.emplace(c.b, ps).second)
            {
                return;
            }
        }
        for (size_t i = 0; i < colors.size(); ++i)
        {
            if (colors[i].image)
            {
                char part[64];
                std::snprintf(part, sizeof(part), " RT%zu %011llx %ux%u f%d", i,
                              static_cast<unsigned long long>(colors[i].image->desc.va), colors[i].width,
                              colors[i].height, colors[i].format);
                desc += part;
            }
        }
        const auto* sig = reinterpret_cast<const CommandSignatureObj*>(c.a);
        std::array<uint32_t, 5> rec{};
        platform::vmRead(c.b, rec.data(), sizeof(rec));
        AME_LOG_INFO("d3d12_xs",
                     "trace: indirect draw args %llx count %u stride %u type %u topology %u record [%u %u %u %u %u]:%s",
                     static_cast<unsigned long long>(c.b), c.count, sig->byte_stride,
                     sig->arguments.empty() ? 0u : sig->arguments.back().type, g.topology, rec[0], rec[1], rec[2],
                     rec[3], rec[4], desc.c_str());
    }

    namespace
    {
        std::string rootSignatureText(const RootSignatureObj* rs)
        {
            if (!rs)
            {
                return " (none)";
            }
            std::string out;
            const RootSignatureLayout& l = rs->layout;
            for (size_t i = 0; i < l.parameters.size(); ++i)
            {
                const auto& prm = l.parameters[i];
                out += " [p" + std::to_string(i) + " t" + std::to_string(prm.type) + " vis" + std::to_string(prm.visibility);
                for (const auto& r : prm.ranges)
                {
                    out += " (rt" + std::to_string(r.type) + " n" + std::to_string(r.num_descriptors) + " r" +
                           std::to_string(r.base_register) + " sp" + std::to_string(r.space) + " off" +
                           std::to_string(static_cast<int32_t>(r.offset)) + ")";
                }
                out += "]";
            }
            return out;
        }
    } // namespace

    // AME_TRACE_ROOT_TABLES=1: each distinct (PSO root signature, bound root signature) pair of a draw whose two
    // differ is logged once with both layouts and the stages' code hashes.
    void Translation::traceBoundRootSignature(const PipelineStateObj& pso, const RootSignatureObj* bound)
    {
        static const bool enabled = [] {
            const char* v = std::getenv("AME_TRACE_ROOT_TABLES");
            return v && v[0] == '1';
        }();
        if (!enabled || pso.root_signature == bound)
        {
            return;
        }
        static std::mutex mutex;
        static std::set<std::pair<const void*, const void*>> seen;
        {
            std::lock_guard lock(mutex);
            if (seen.size() >= 4096 || !seen.emplace(pso.root_signature, bound).second)
            {
                return;
            }
        }
        std::string stages;
        for (const auto& sh : pso.graphics->shaders)
        {
            char part[32];
            std::snprintf(part, sizeof(part), " %016llx",
                          static_cast<unsigned long long>(shader::programCodeHash(sh->program.code)));
            stages += part;
        }
        AME_LOG_INFO("d3d12_xs", "root tables: draw with PSO root signature %p:%s | bound %p:%s | stages%s",
                     static_cast<const void*>(pso.root_signature), rootSignatureText(pso.root_signature).c_str(),
                     static_cast<const void*>(bound), rootSignatureText(bound).c_str(), stages.c_str());
    }

    void Translation::endRendering()
    {
        if (rendering)
        {
            vkCmdEndRendering(cb);
            rendering = false;
            attachments_written = true;
        }
    }

    void Translation::orderAttachments()
    {
        if (!attachments_written)
        {
            return;
        }
        attachments_written = false;
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = kAttachmentStages | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = kAttachmentStages;
        mb.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        VkDependencyInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cb, &di);
    }

    Attachment Translation::target(const TargetViewDescriptor& v, bool depth_view)
    {
        Attachment a{};
        if (v.magic != kTargetViewMagic || v.va == 0)
        {
            return a;
        }

        // Prefer the RTV/DSV's own snapshotted ResourceDesc over `dev.textures[v.va]`: placed transient render
        // targets frequently alias the same VA with different formats, dimensions, layer counts, or MSAA sample counts.
        VkImageDesc want{};
        if (v.resource.dimension != 0 && v.resource.dimension != kResourceDimensionBuffer && v.resource.width != 0)
        {
            want = dev.imageDescFromResource(v.va, v.resource, nullptr, false);
        }
        else
        {
            want = dev.imageDescAt(v.va, nullptr);
        }

        if (depth_view)
        {
            want.format = depthFormatFor(v.resource.format);
            if (want.format == VK_FORMAT_UNDEFINED)
            {
                want.format = depthFormatFor(v.format);
            }
        }

        a.image = dev.images->acquire(want, ImageRole::target);
        if (!a.image)
        {
            return a;
        }

        if (depth_view)
        {
            a.format = a.image->desc.format;
        }
        else
        {
            a.format = VkImageCache::viewFormat(*a.image, dxgiFormat(v.format).vk);
            if (vkFormatBytes(a.format) != vkFormatBytes(a.image->desc.format))
            {
                a.format = a.image->desc.format;
            }
        }

        const uint32_t mip = std::min(v.mip, a.image->desc.mips - 1u);
        uint32_t total_slices = a.image->desc.layers;
        if (a.image->desc.type == VK_IMAGE_TYPE_3D)
        {
            total_slices = std::max(1u, a.image->desc.depth >> mip);
        }

        const uint32_t first_slice = std::min(v.first_slice, total_slices - 1u);
        const uint32_t slices = std::clamp(v.slices, 1u, total_slices - first_slice);

        VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
        if (slices > 1u || first_slice > 0u || a.image->desc.type == VK_IMAGE_TYPE_3D)
        {
            view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        }

        VkImageAspectFlags aspects = VK_IMAGE_ASPECT_COLOR_BIT;
        VkImageUsageFlags required_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        if (depth_view)
        {
            aspects = a.image->aspects;
            required_usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        }

        a.view = dev.images->view(*a.image, view_type, a.format, aspects, VkComponentMapping{}, mip, 1, first_slice,
                                  slices, required_usage);
        if (a.view == VK_NULL_HANDLE)
        {
            a.image = nullptr;
            return a;
        }

        a.width = std::max(1u, a.image->desc.width >> std::min(mip, 15u));
        a.height = std::max(1u, a.image->desc.height >> std::min(mip, 15u));
        a.slices = slices;
        return a;
    }

    // Opens a rendering scope over the bound targets (reusing the open one when it matches).
    bool Translation::beginRendering(const GraphicsState& g)
    {
        std::vector<Attachment> want_colors;
        for (const auto& v : g.rtvs)
        {
            want_colors.push_back(target(v, false));
        }

        const Attachment want_depth = target(g.dsv, true);
        if (rendering && want_colors == colors && want_depth == depth)
        {
            return true;
        }

        endRendering();

        bool prepared = false;
        if (want_depth.image && dev.images->needsPrepare(*want_depth.image, false))
        {
            dev.images->prepare(cb, *want_depth.image, false);
            prepared = true;
        }
        for (auto& a : want_colors)
        {
            if (a.image && dev.images->needsPrepare(*a.image, false))
            {
                dev.images->prepare(cb, *a.image, false);
                prepared = true;
            }
        }
        if (prepared)
        {
            recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        }

        colors = want_colors;
        depth = want_depth;

        uint32_t w = UINT32_MAX;
        uint32_t h = UINT32_MAX;
        uint32_t layers = UINT32_MAX;

        std::vector<VkRenderingAttachmentInfo> ca(colors.size());
        for (size_t i = 0; i < colors.size(); ++i)
        {
            ca[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            ca[i].imageView = colors[i].view;
            ca[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            ca[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;

            if (colors[i].view != VK_NULL_HANDLE)
            {
                w = std::min(w, colors[i].width);
                h = std::min(h, colors[i].height);
                layers = std::min(layers, std::max(1u, colors[i].slices));
                colors[i].image->loaded = colors[i].image->gpu_written = true;
                touched.push_back(colors[i].image);
            }
        }

        VkRenderingAttachmentInfo da{};
        da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da.imageView = depth.view;
        da.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        if (depth.view != VK_NULL_HANDLE)
        {
            w = std::min(w, depth.width);
            h = std::min(h, depth.height);
            layers = std::min(layers, std::max(1u, depth.slices));
            depth.image->gpu_written = true;
            touched.push_back(depth.image);
        }

        if (w == UINT32_MAX)
        {
            // No targets (e.g. a UAV-only pass): a render area still has to exist.
            w = 1;
            h = 1;
            if (!g.viewports.empty())
            {
                w = std::max(1u, static_cast<uint32_t>(g.viewports[0].width));
                h = std::max(1u, static_cast<uint32_t>(g.viewports[0].height));
            }
        }

        render_width = w;
        render_height = h;

        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {w, h}};
        ri.layerCount = layers == UINT32_MAX ? 1u : std::max(1u, layers);
        ri.colorAttachmentCount = static_cast<uint32_t>(ca.size());
        ri.pColorAttachments = ca.data();

        const bool has_depth = depth.view != VK_NULL_HANDLE;
        if (has_depth && (depth.image->aspects & VK_IMAGE_ASPECT_DEPTH_BIT))
        {
            ri.pDepthAttachment = &da;
        }
        if (has_depth && (depth.image->aspects & VK_IMAGE_ASPECT_STENCIL_BIT))
        {
            ri.pStencilAttachment = &da;
        }

        orderAttachments();
        vkCmdBeginRendering(cb, &ri);
        rendering = true;
        return true;
    }

    void Translation::setGraphicsState(const ExecState& st, const GraphicsPipeline& p)
    {
        const GraphicsState& g = st.gfx;

        // D3D's viewport y grows down with clip-space y up: flip with a negative-height Vulkan viewport.
        std::vector<VkViewport> vps;
        for (const Viewport& v : g.viewports)
        {
            vps.push_back({v.top_left_x, v.top_left_y + v.height, v.width, -v.height, v.min_depth, v.max_depth});
        }
        if (vps.empty())
        {
            vps.push_back({0, 1, 1, -1, 0, 1});
        }
        vkCmdSetViewportWithCount(cb, static_cast<uint32_t>(vps.size()), vps.data());

        const int32_t rw = static_cast<int32_t>(std::max(1u, render_width));
        const int32_t rh = static_cast<int32_t>(std::max(1u, render_height));

        std::vector<VkRect2D> sc;
        for (const Rect& r : g.scissors)
        {
            const int32_t x0 = std::clamp(r.left, 0, rw);
            const int32_t y0 = std::clamp(r.top, 0, rh);
            const int32_t x1 = std::clamp(r.right, x0, rw);
            const int32_t y1 = std::clamp(r.bottom, y0, rh);
            sc.push_back({{x0, y0}, {static_cast<uint32_t>(x1 - x0), static_cast<uint32_t>(y1 - y0)}});
        }
        while (sc.size() < vps.size())
        {
            sc.push_back({{0, 0}, {static_cast<uint32_t>(rw), static_cast<uint32_t>(rh)}});
        }
        sc.resize(vps.size());
        vkCmdSetScissorWithCount(cb, static_cast<uint32_t>(sc.size()), sc.data());

        const RasterizerDesc& r = p.rasterizer;
        vkCmdSetRasterizerDiscardEnable(cb, VK_FALSE);
        vk.vkCmdSetPolygonModeEXT(cb, r.fill_mode == 2 ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL);
        vkCmdSetCullMode(cb, r.cull_mode == 2 ? VK_CULL_MODE_FRONT_BIT
                             : r.cull_mode == 3 ? VK_CULL_MODE_BACK_BIT
                                                : VK_CULL_MODE_NONE);
        vkCmdSetFrontFace(cb, r.front_counter_clockwise ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE);

        const bool bias = r.depth_bias != 0 || r.slope_scaled_depth_bias != 0.0f;
        vkCmdSetDepthBiasEnable(cb, bias ? VK_TRUE : VK_FALSE);
        if (bias)
        {
            vkCmdSetDepthBias(cb, static_cast<float>(r.depth_bias), r.depth_bias_clamp, r.slope_scaled_depth_bias);
        }

        vk.vkCmdSetDepthClampEnableEXT(cb, r.depth_clip_enable ? VK_FALSE : VK_TRUE);
        if (vk.depthClipControl())
        {
            vk.vkCmdSetDepthClipEnableEXT(cb, r.depth_clip_enable ? VK_TRUE : VK_FALSE);
        }
        vkCmdSetLineWidth(cb, 1.0f);

        // Ensure rasterization sample count agrees with the bound attachments so a mismatched PSO never causes
        // CB/DB to write multi-sample tiles into a 1x attachment allocation.
        VkSampleCountFlagBits samples =
            static_cast<VkSampleCountFlagBits>(std::clamp<uint32_t>(p.sample.count, 1, 16));
        VkSampleCountFlagBits bound_samples = static_cast<VkSampleCountFlagBits>(0);

        for (const Attachment& c : colors)
        {
            if (c.view != VK_NULL_HANDLE && c.image)
            {
                bound_samples = c.image->desc.samples;
                break;
            }
        }
        if (bound_samples == 0 && depth.view != VK_NULL_HANDLE && depth.image)
        {
            bound_samples = depth.image->desc.samples;
        }
        if (bound_samples != 0 && samples != bound_samples)
        {
            samples = bound_samples;
        }

        vk.vkCmdSetRasterizationSamplesEXT(cb, samples);
        const VkSampleMask mask = p.sample_mask;
        vk.vkCmdSetSampleMaskEXT(cb, samples, &mask);
        vk.vkCmdSetAlphaToCoverageEnableEXT(cb, p.blend.alpha_to_coverage_enable ? VK_TRUE : VK_FALSE);
        vk.vkCmdSetAlphaToOneEnableEXT(cb, VK_FALSE);

        const DepthStencilDesc1& ds = p.depth_stencil;
        const bool has_depth = depth.view != VK_NULL_HANDLE;
        vkCmdSetDepthTestEnable(cb, has_depth && ds.depth_enable ? VK_TRUE : VK_FALSE);
        vkCmdSetDepthWriteEnable(cb, has_depth && ds.depth_enable && ds.depth_write_mask ? VK_TRUE : VK_FALSE);
        vkCmdSetDepthCompareOp(cb, vkCompare(ds.depth_func));
        vkCmdSetDepthBoundsTestEnable(cb, has_depth && ds.depth_bounds_test_enable ? VK_TRUE : VK_FALSE);
        vkCmdSetDepthBounds(cb, std::clamp(g.depth_bounds[0], 0.0f, 1.0f), std::clamp(g.depth_bounds[1], 0.0f, 1.0f));
        vkCmdSetStencilTestEnable(cb, has_depth && ds.stencil_enable ? VK_TRUE : VK_FALSE);
        vkCmdSetStencilOp(cb, VK_STENCIL_FACE_FRONT_BIT, vkStencilOp(ds.front_face.stencil_fail_op),
                          vkStencilOp(ds.front_face.stencil_pass_op), vkStencilOp(ds.front_face.stencil_depth_fail_op),
                          vkCompare(ds.front_face.stencil_func));
        vkCmdSetStencilOp(cb, VK_STENCIL_FACE_BACK_BIT, vkStencilOp(ds.back_face.stencil_fail_op),
                          vkStencilOp(ds.back_face.stencil_pass_op), vkStencilOp(ds.back_face.stencil_depth_fail_op),
                          vkCompare(ds.back_face.stencil_func));
        vkCmdSetStencilCompareMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, ds.stencil_read_mask);
        vkCmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, ds.stencil_write_mask);
        vkCmdSetStencilReference(cb, VK_STENCIL_FACE_FRONT_AND_BACK, g.stencil_ref);

        const VkPrimitiveTopology topo = vkTopology(g.topology);
        vkCmdSetPrimitiveTopology(cb, topo);
        // D3D12 restarts strips at the cut value only; list restart is not a D3D12 feature.
        vkCmdSetPrimitiveRestartEnable(cb, p.ib_strip_cut != 0 && stripTopology(topo) ? VK_TRUE : VK_FALSE);

        const uint32_t count = static_cast<uint32_t>(colors.size());
        if (count)
        {
            std::vector<VkBool32> enables(count);
            std::vector<VkColorBlendEquationEXT> eqs(count);
            std::vector<VkColorComponentFlags> masks(count);
            for (uint32_t i = 0; i < count; ++i)
            {
                const RenderTargetBlendDesc& b = p.blend.render_target[std::min(i, kMaxRenderTargets - 1)];
                // Integer targets cannot blend.
                const bool integer = dxgiFormat(p.rt_formats.formats[std::min(i, kMaxRenderTargets - 1)]).cls !=
                                     FormatClass::fp;
                enables[i] = b.blend_enable && !integer ? VK_TRUE : VK_FALSE;
                eqs[i] = {vkBlend(b.src_blend), vkBlend(b.dest_blend), vkBlendOp(b.blend_op),
                          vkBlend(b.src_blend_alpha), vkBlend(b.dest_blend_alpha), vkBlendOp(b.blend_op_alpha)};
                masks[i] = b.render_target_write_mask & 0xFu;
                if (p.rt_formats.formats[std::min(i, kMaxRenderTargets - 1)] == kDxgiFormatA8Unorm)
                {
                    // The alpha channel lives in the attachment's red channel (the PS exports it there).
                    eqs[i].srcColorBlendFactor = a8ColorBlendFactor(eqs[i].srcAlphaBlendFactor);
                    eqs[i].dstColorBlendFactor = a8ColorBlendFactor(eqs[i].dstAlphaBlendFactor);
                    eqs[i].colorBlendOp = eqs[i].alphaBlendOp;
                    masks[i] = (masks[i] & VK_COLOR_COMPONENT_A_BIT) ? VK_COLOR_COMPONENT_R_BIT : 0u;
                }
                if (colors[i].view == VK_NULL_HANDLE)
                {
                    masks[i] = 0;
                }
            }
            vk.vkCmdSetColorBlendEnableEXT(cb, 0, count, enables.data());
            vk.vkCmdSetColorBlendEquationEXT(cb, 0, count, eqs.data());
            vk.vkCmdSetColorWriteMaskEXT(cb, 0, count, masks.data());
        }
        vk.vkCmdSetLogicOpEnableEXT(cb, VK_FALSE);
        vkCmdSetBlendConstants(cb, g.blend_factor);

        if (!p.mesh)
        {
            std::vector<VkVertexInputBindingDescription2EXT> bindings;
            for (uint32_t slot = 0; slot < kMaxVertexBuffers; ++slot)
            {
                if (!(p.slots_used & (1u << slot)))
                {
                    continue;
                }
                VkVertexInputBindingDescription2EXT b{};
                b.sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT;
                b.binding = slot;
                b.stride = g.vertex_buffers[slot].stride_in_bytes;
                b.inputRate = p.slot_divisor[slot] ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX;
                b.divisor = 1;
                if (p.slot_divisor[slot] > 1)
                {
                    static std::atomic<bool> logged{false};
                    logOnce(logged, "instance step rate %u treated as 1", p.slot_divisor[slot]);
                }
                bindings.push_back(b);
            }
            vk.vkCmdSetVertexInputEXT(cb, static_cast<uint32_t>(bindings.size()), bindings.data(),
                                      static_cast<uint32_t>(p.attributes.size()), p.attributes.data());
            for (const auto& b : bindings)
            {
                const VertexBufferView& v = g.vertex_buffers[b.binding];
                // D3D12: a zero-size vertex buffer view is empty/null (BufferLocation need not be valid).
                auto range = (v.buffer_location && v.size_in_bytes > 0) ? vk.resolve(v.buffer_location, v.size_in_bytes)
                                                                        : std::nullopt;
                if (range)
                {
                    const VkDeviceSize size = v.size_in_bytes;
                    vkCmdBindVertexBuffers2(cb, b.binding, 1, &range->buffer, &range->offset, &size, nullptr);
                }
            }
        }
    }

    void Translation::draw(const ExecState& st, const Cmd& c, const CommandListStream* list)
    {
        PipelineStateObj* pso = st.gfx_pso;
        if (!pso || !pso->graphics || pso->graphics->shaders.empty())
        {
            ++dev.draws_skipped;
            static std::atomic<bool> logged{false};
            logOnce(logged, "draw skipped: pipeline %p has no translated graphics shaders", static_cast<void*>(pso));
            return;
        }
        const GraphicsPipeline& p = *pso->graphics;
        traceBoundRootSignature(*pso, st.graphics.root_signature.get());
        const bool mesh_draw = c.op == Cmd::Kind::dispatch_mesh || (c.op == Cmd::Kind::execute_indirect && p.mesh);
        if (mesh_draw != p.mesh)
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "draw skipped: %s PSO used with the other draw kind", p.mesh ? "mesh" : "vertex");
            return;
        }
        std::lock_guard il(dev.images->mutex());
        if ((p.has_bindless_resources || p.has_bindless_samplers) &&
            !prepareBindless(st, p.has_bindless_resources, p.has_bindless_samplers, p.has_bindless_storage_images))
        {
            pending.clear();
            written.clear();
            return;
        }
        std::array<std::pair<VkDeviceSize, VkDeviceSize>, kGraphicsStageSets> set_sizes{};
        size_t set_count = 0;
        for (const auto& sh : p.shaders)
        {
            set_sizes[set_count++] = {std::max<VkDeviceSize>(sh->set_extent, 1), sh->set_layout_size};
        }
        if (!reserveDescriptors(std::span(set_sizes.data(), set_count)))
        {
            pending.clear();
            written.clear();
            return;
        }
        std::array<VkDeviceSize, kGraphicsSets> offsets{};
        std::array<uint32_t, kGraphicsUserDataDwords * 2> user{};
        trace_dispatch = c.op == Cmd::Kind::execute_indirect && traceWindowDir().has_value();
        if (trace_dispatch)
        {
            traced_images.clear();
        }
        for (const auto& sh : p.shaders)
        {
            table_remaps = sh == p.shaders.front() && !p.geo_table_remap.empty() ? &p.geo_table_remap : nullptr;
            const bool set_written = writeSet(st, st.graphics, sh->program, sh->plan, sh->set_extent,
                                              sh->set_layout_size, sh->binding_offsets, sh->binding_counts,
                                              offsets[sh->set]);
            table_remaps = nullptr;
            if (!set_written)
            {
                pending.clear();
                written.clear();
                return;
            }
            const uint32_t base = shader::graphicsUserDataOffsetDwords(sh->iface.stage);
            userData(st, st.graphics, sh->program, user.data() + base, kGraphicsUserDataDwords);
        }
        flushPending();
        if (c.op == Cmd::Kind::execute_indirect && mark_queue)
        {
            // The argument record the draw consumes, copied before the draw for the device-loss report.
            if (auto args = vk.resolve(c.b, 16))
            {
                endRendering();
                mark_snapshot = vk.snapshotIndirect(cb, args->buffer, args->offset);
            }
        }
        beginRendering(st.gfx);
        if (std::exchange(trace_dispatch, false))
        {
            window_srvs = std::exchange(traced_images, {});
            window_pipeline = &p;
        }
        if (c.op == Cmd::Kind::execute_indirect && traceWindowDir())
        {
            dumpWindowTargets(pso->graphics->shaders, c, "pre");
            beginRendering(st.gfx);
        }
        ++dev.draws;
        ++dev.draws_total;
        setGraphicsState(st, p);

        // Sets 0..2 are per-stage sets in the descriptor arena (buffer 0). Sets 3 and 4 always use the device-wide
        // bindless set layouts in the pipeline layout so shaders share one compatible layout array; bind each set
        // only when used by this draw (keeps unused sets out of the 1 MiB arena bounds check 08126).
        const std::array<uint32_t, kGraphicsStageSets> stage_buffers{0u, 0u, 0u};
        vk.vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout, 0, kGraphicsStageSets,
                                              stage_buffers.data(), offsets.data());
        if (p.has_bindless_resources)
        {
            const VkDeviceSize zero = 0;
            vk.vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout,
                                                  kGraphicsSetResourceHeap, 1, &res_pool_buf_index, &zero);
        }
        if (p.has_bindless_samplers)
        {
            const VkDeviceSize zero = 0;
            vk.vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout,
                                                  kGraphicsSetSamplerHeap, 1, &smp_pool_buf_index, &zero);
        }
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_MESH_BIT_EXT, 0,
                           kGraphicsPushBytes, user.data());

        std::vector<VkShaderStageFlagBits> stages = {VK_SHADER_STAGE_VERTEX_BIT,
                                                     VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                                                     VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                                                     VK_SHADER_STAGE_GEOMETRY_BIT, VK_SHADER_STAGE_FRAGMENT_BIT};
        if (vk.meshShaders())
        {
            stages.push_back(VK_SHADER_STAGE_TASK_BIT_EXT);
            stages.push_back(VK_SHADER_STAGE_MESH_BIT_EXT);
        }
        std::vector<VkShaderEXT> shaders(stages.size(), VK_NULL_HANDLE);
        // RECTLIST: the VS variant feeding the rectangle geometry shader, over a triangle list.
        const bool rect_list = st.gfx.topology == kTopologyRectList && p.rect_gs;
        if (st.gfx.topology == kTopologyRectList && !p.rect_gs)
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "draw: RECTLIST with a PSO of topology type %u draws triangles", p.topology_type);
        }
        std::vector<const GraphicsShader*> bound;
        for (const auto& sh : p.shaders)
        {
            bound.push_back(rect_list && sh->stage == VK_SHADER_STAGE_VERTEX_BIT ? p.rect_vs.get() : sh.get());
        }
        if (rect_list)
        {
            bound.push_back(p.rect_gs.get());
        }
        for (const GraphicsShader* sh : bound)
        {
            const VkShaderEXT handle = sh->handle();
            if (handle == VK_NULL_HANDLE)
            {
                static std::atomic<bool> logged{false};
                logOnce(logged, "draw skipped: the driver failed to compile a stage 0x%X shader",
                        static_cast<uint32_t>(sh->stage));
                return;
            }
            for (size_t i = 0; i < stages.size(); ++i)
            {
                if (stages[i] == sh->stage)
                {
                    shaders[i] = handle;
                }
            }
        }
        vk.vkCmdBindShadersEXT(cb, static_cast<uint32_t>(stages.size()), stages.data(), shaders.data());

        switch (c.op)
        {
        case Cmd::Kind::draw: {
            DrawArguments a{};
            std::memcpy(&a, list->data.data() + c.data_offset, sizeof(a));
            vkCmdDraw(cb, a.vertex_count_per_instance, a.instance_count, a.start_vertex_location,
                      a.start_instance_location);
            mark_args = {a.vertex_count_per_instance, a.instance_count, 0};
            break;
        }
        case Cmd::Kind::draw_indexed: {
            DrawIndexedArguments a{};
            std::memcpy(&a, list->data.data() + c.data_offset, sizeof(a));
            if (bindIndexBuffer(st.gfx))
            {
                vkCmdDrawIndexed(cb, a.index_count_per_instance, a.instance_count, a.start_index_location,
                                 a.base_vertex_location, a.start_instance_location);
                mark_args = {a.index_count_per_instance, a.instance_count, 0};
            }
            break;
        }
        case Cmd::Kind::dispatch_mesh:
            vk.vkCmdDrawMeshTasksEXT(cb, c.xyz[0], c.xyz[1], c.xyz[2]);
            mark_args = {c.xyz[0], c.xyz[1], c.xyz[2]};
            break;
        default: drawIndirect(st, c); break;
        }
        if (c.op == Cmd::Kind::execute_indirect)
        {
            traceIndirectDraw(bound, c, st.gfx);
            dumpWindowTargets(bound, c, "post");
        }
        if (trace_draws)
        {
            st_topology = st.gfx.topology;
            traceDraw(p, bound, c, st.gfx);
        }
        if (log_draws)
        {
            logDraw(st, p, bound, c);
        }
    }

    bool Translation::bindIndexBuffer(const GraphicsState& g)
    {
        const IndexBufferView& ib = g.index_buffer;
        if (!ib.buffer_location || !ib.size_in_bytes)
        {
            return false;
        }
        auto range = vk.resolve(ib.buffer_location, ib.size_in_bytes);
        if (!range)
        {
            return false;
        }
        vkCmdBindIndexBuffer(cb, range->buffer, range->offset,
                             ib.format == 42 ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16);
        return true;
    }

    void Translation::drawIndirect(const ExecState& st, const Cmd& c)
    {
        const auto* sig = reinterpret_cast<const CommandSignatureObj*>(c.a);
        const uint32_t type = sig->arguments.empty() ? 0u : sig->arguments.back().type;
        auto args = vk.resolve(c.b, uint64_t(sig->byte_stride) * c.count);
        auto count = c.size ? vk.resolve(c.size, 4) : std::nullopt;
        if (!args)
        {
            return;
        }
        switch (type)
        {
        case kIndirectArgumentDraw:
            if (count)
                vkCmdDrawIndirectCount(cb, args->buffer, args->offset, count->buffer, count->offset, c.count,
                                       sig->byte_stride);
            else
                vkCmdDrawIndirect(cb, args->buffer, args->offset, c.count, sig->byte_stride);
            break;
        case kIndirectArgumentDrawIndexed:
            if (!bindIndexBuffer(st.gfx))
                break;
            if (count)
                vkCmdDrawIndexedIndirectCount(cb, args->buffer, args->offset, count->buffer, count->offset, c.count,
                                              sig->byte_stride);
            else
                vkCmdDrawIndexedIndirect(cb, args->buffer, args->offset, c.count, sig->byte_stride);
            break;
        case kIndirectArgumentDispatchMesh:
            if (count)
                vk.vkCmdDrawMeshTasksIndirectCountEXT(cb, args->buffer, args->offset, count->buffer, count->offset,
                                                      c.count, sig->byte_stride);
            else
                vk.vkCmdDrawMeshTasksIndirectEXT(cb, args->buffer, args->offset, c.count, sig->byte_stride);
            break;
        default: break;
        }
    }

    void Translation::executeIndirect(const ExecState& st, const Cmd& c)
    {
        const auto* sig = reinterpret_cast<const CommandSignatureObj*>(c.a);
        if (sig->arguments.size() != 1)
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "ExecuteIndirect with %zu arguments per command is not supported", sig->arguments.size());
            return;
        }
        switch (sig->arguments[0].type)
        {
        case kIndirectArgumentDispatch:
        case kIndirectArgumentXboxDispatchX:
        case kIndirectArgumentXboxDispatchSingle: {
            if (sig->arguments[0].type == kIndirectArgumentXboxDispatchX &&
                (sig->arguments[0].words[0] & kDispatchFlagUseThreadDimensions) != 0u)
            {
                static std::atomic<bool> logged{false};
                logOnce(logged,
                        "ExecuteIndirect DispatchX with USE_THREAD_DIMENSIONS (flags=0x%X) is not yet supported",
                        sig->arguments[0].words[0]);
            }
            if (c.size != 0)
            {
                // Do not read GPU-written count buffers on the CPU at translate time (P11).
                static std::atomic<bool> logged{false};
                logOnce(logged, "ExecuteIndirect dispatch count buffer 0x%llX ignored; running max_count",
                        static_cast<unsigned long long>(c.size));
            }
            for (uint32_t i = 0; i < c.count; ++i)
            {
                Cmd one = c;
                one.b = c.b + uint64_t(i) * sig->byte_stride;
                dispatch(st, one);
            }
            break;
        }
        case kIndirectArgumentDraw:
        case kIndirectArgumentDrawIndexed:
        case kIndirectArgumentDispatchMesh: draw(st, c, nullptr); break;
        default: {
            static std::atomic<bool> logged{false};
            logOnce(logged, "ExecuteIndirect argument type %u is not supported", sig->arguments[0].type);
            break;
        }
        }
    }

    void Translation::clearRtv(const Cmd& c, const CommandListStream& list)
    {
        TargetViewDescriptor v{};
        float color[4]{};
        std::memcpy(&v, list.data.data() + c.data_offset, sizeof(v));
        std::memcpy(color, list.data.data() + c.data_offset + sizeof(v), sizeof(color));
        endRendering();
        std::lock_guard il(dev.images->mutex());
        Attachment a = target(v, false);
        if (!a.image || a.view == VK_NULL_HANDLE || (a.image->aspects & VK_IMAGE_ASPECT_COLOR_BIT) == 0)
        {
            return;
        }
        dev.images->prepare(cb, *a.image, false);
        VkClearColorValue value{};
        if (v.format == kDxgiFormatA8Unorm)
        {
            std::fill_n(value.float32, 4, color[3]);
        }
        else
        {
            std::copy(color, color + 4, value.float32);
            if (dxgiFormat(v.format).cls != FormatClass::fp)
            {
                for (int i = 0; i < 4; ++i)
                {
                    value.uint32[i] = static_cast<uint32_t>(color[i]);
                }
            }
        }
        const uint32_t mip = std::min(v.mip, a.image->desc.mips - 1u);
        const bool is_3d = a.image->desc.type == VK_IMAGE_TYPE_3D;

        uint32_t total_slices = a.image->desc.layers;
        if (is_3d)
        {
            total_slices = std::max(1u, a.image->desc.depth >> mip);
        }

        const uint32_t first_slice = std::min(v.first_slice, total_slices - 1u);
        const uint32_t slices = std::clamp(v.slices, 1u, total_slices - first_slice);

        recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

        if (c.count == 0 && (!is_3d || (first_slice == 0u && slices == total_slices)))
        {
            // Vulkan requires baseArrayLayer=0, layerCount=1 for 3D images in vkCmdClearColorImage.
            VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, mip, 1u, first_slice, slices};
            if (is_3d)
            {
                range.baseArrayLayer = 0u;
                range.layerCount = 1u;
            }

            vkCmdClearColorImage(cb, a.image->image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
            attachments_written = true;
        }
        else
        {
            clearRects(a, nullptr, value, {}, c, list, sizeof(v) + sizeof(color));
        }

        a.image->loaded = a.image->gpu_written = true;
        touched.push_back(a.image);
    }

    void Translation::clearDsv(const Cmd& c, const CommandListStream& list)
    {
        TargetViewDescriptor v{};
        float values[4]{};
        std::memcpy(&v, list.data.data() + c.data_offset, sizeof(v));
        std::memcpy(values, list.data.data() + c.data_offset + sizeof(v), sizeof(values));

        endRendering();

        std::lock_guard il(dev.images->mutex());
        Attachment a = target(v, true);
        if (!a.image || a.view == VK_NULL_HANDLE)
        {
            return;
        }

        dev.images->prepare(cb, *a.image, false);

        VkImageAspectFlags aspects = 0;
        if (c.index & kClearFlagDepth)
        {
            aspects |= VK_IMAGE_ASPECT_DEPTH_BIT;
        }
        if (c.index & kClearFlagStencil)
        {
            aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;
        }
        aspects &= a.image->aspects;
        if (!aspects)
        {
            return;
        }

        const VkClearDepthStencilValue value{values[0], static_cast<uint32_t>(values[1])};
        const uint32_t mip = std::min(v.mip, a.image->desc.mips - 1u);
        const uint32_t first_slice = std::min(v.first_slice, a.image->desc.layers - 1u);
        const uint32_t slices = std::clamp(v.slices, 1u, a.image->desc.layers - first_slice);

        recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

        if (c.count == 0)
        {
            const VkImageSubresourceRange range{aspects, mip, 1u, first_slice, slices};
            vkCmdClearDepthStencilImage(cb, a.image->image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
            attachments_written = true;
        }
        else
        {
            clearRects(a, &aspects, {}, value, c, list, sizeof(v) + sizeof(values));
        }

        a.image->gpu_written = true;
        touched.push_back(a.image);
    }

    void Translation::clearUav(const Cmd& c, const CommandListStream& list)
    {
        ClearUavPayload p{};
        std::memcpy(&p, list.data.data() + c.data_offset, sizeof(p));
        endRendering();
        if (p.resource_desc.dimension == kResourceDimensionBuffer)
        {
            BufferDescriptor bd{};
            uint64_t va = p.resource_va;
            uint64_t bytes = p.resource_size;
            if (isPlausibleBufferDescriptor(p.descriptor, bd))
            {
                va = bd.va;
                bytes = bd.bytes;
            }
            auto dst = vk.resolve(va, bytes);
            if (!dst || bytes < 4u || (dst->offset & 3u) != 0u)
            {
                return;
            }
            const uint64_t fill_bytes = bytes & ~uint64_t{3};
            recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            copies_written = true;
            const bool uniform =
                p.values[0] == p.values[1] && p.values[1] == p.values[2] && p.values[2] == p.values[3];
            const uint32_t stride_dwords =
                (!uniform && bd.stride >= 8u && bd.stride <= 16u && (bd.stride & 3u) == 0u) ? (bd.stride / 4u) : 1u;
            if (uniform || stride_dwords == 1u)
            {
                vkCmdFillBuffer(cb, dst->buffer, dst->offset, fill_bytes, p.values[0]);
            }
            else
            {
                constexpr uint64_t kMaxUpdate = 65536u;
                const uint64_t chunk_bytes = std::min(fill_bytes, kMaxUpdate);
                std::vector<uint32_t> pattern(chunk_bytes / 4u);
                for (size_t i = 0; i < pattern.size(); ++i)
                {
                    pattern[i] = p.values[i % stride_dwords];
                }
                for (uint64_t off = 0; off < fill_bytes; off += chunk_bytes)
                {
                    const uint64_t n = std::min(chunk_bytes, fill_bytes - off);
                    vkCmdUpdateBuffer(cb, dst->buffer, dst->offset + off, n, pattern.data());
                }
            }
            return;
        }
        std::lock_guard il(dev.images->mutex());
        TextureDescriptor t{};
        const bool have_tsharp = isPlausibleTextureDescriptor(p.descriptor, t);
        const VkImageDesc want =
            dev.imageDescFromResource(p.resource_va, p.resource_desc, have_tsharp ? &t : nullptr, false);
        VkGuestImage* img = dev.images->acquire(want, ImageRole::storage);
        if (!img || (img->aspects & VK_IMAGE_ASPECT_COLOR_BIT) == 0)
        {
            return;
        }
        dev.images->prepare(cb, *img, false);
        const uint32_t mip = have_tsharp ? std::min(t.base_level, img->desc.mips - 1u) : 0u;
        const bool layered = img->desc.type != VK_IMAGE_TYPE_3D;
        const uint32_t first_layer = (layered && have_tsharp) ? std::min(t.base_array, img->desc.layers - 1u) : 0u;
        const uint32_t layer_count =
            layered ? (have_tsharp ? std::min(t.depth - std::min(t.depth, first_layer) + 1u, img->desc.layers - first_layer)
                                   : img->desc.layers)
                    : 1u;
        VkClearColorValue value{};
        if (p.is_float)
        {
            std::memcpy(value.float32, p.values, sizeof(value.float32));
        }
        else
        {
            std::memcpy(value.uint32, p.values, sizeof(value.uint32));
        }
        if (rgb9e5Trace() && (img->rgb9e5_as_b10g11r11 || img->desc.format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32))
        {
            // vkCmdClearColorImage reads the value as floats for both encodings, so a substitute clears alike.
            AME_LOG_INFO("d3d12_xs", "rgb9e5: clear UAV 0x%llX (format %d%s) %s %08X %08X %08X %08X",
                         static_cast<unsigned long long>(img->desc.va), static_cast<int>(img->desc.format),
                         img->rgb9e5_as_b10g11r11 ? " substitute" : "", p.is_float ? "float" : "uint", p.values[0],
                         p.values[1], p.values[2], p.values[3]);
        }
        recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        if (c.count == 0)
        {
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, mip, 1u, first_layer, layer_count};
            vkCmdClearColorImage(cb, img->image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
            attachments_written = true;
        }
        else
        {
            const VkFormat fmt =
                have_tsharp && textureViewFormat(t) != VK_FORMAT_UNDEFINED ? textureViewFormat(t) : img->desc.format;
            const VkImageViewType vt = layer_count > 1u ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
            const VkImageView view = dev.images->view(*img, vt, fmt, VK_IMAGE_ASPECT_COLOR_BIT, VkComponentMapping{},
                                                      mip, 1u, first_layer, layer_count,
                                                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
            if (view != VK_NULL_HANDLE)
            {
                Attachment a{img, view, fmt, std::max(1u, img->desc.width >> mip), std::max(1u, img->desc.height >> mip),
                             layer_count};
                clearRects(a, nullptr, value, {}, c, list, sizeof(p));
            }
        }
        img->loaded = img->gpu_written = true;
        touched.push_back(img);
    }

    // Rect clears run inside a one-attachment rendering scope with vkCmdClearAttachments.
    void Translation::clearRects(const Attachment& a, const VkImageAspectFlags* depth_aspects, VkClearColorValue color,
                                 VkClearDepthStencilValue ds, const Cmd& c, const CommandListStream& list, size_t skip)
    {
        if (a.view == VK_NULL_HANDLE || !a.image)
        {
            return;
        }
        const uint32_t layers = std::max(1u, a.slices);
        VkRenderingAttachmentInfo at{};
        at.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        at.imageView = a.view;
        at.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        at.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        at.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {a.width, a.height}};
        ri.layerCount = layers;
        if (depth_aspects)
        {
            ri.pDepthAttachment = (a.image->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ? &at : nullptr;
            ri.pStencilAttachment = (a.image->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) ? &at : nullptr;
        }
        else
        {
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &at;
        }
        recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        vkCmdBeginRendering(cb, &ri);
        VkClearAttachment ca{};
        ca.aspectMask = depth_aspects ? *depth_aspects : VK_IMAGE_ASPECT_COLOR_BIT;
        ca.colorAttachment = 0;
        if (depth_aspects)
        {
            ca.clearValue.depthStencil = ds;
        }
        else
        {
            ca.clearValue.color = color;
        }
        std::vector<VkClearRect> rects;
        if (c.count == 0)
        {
            rects.push_back({{{0, 0}, {a.width, a.height}}, 0, layers});
        }
        for (uint32_t i = 0; i < c.count; ++i)
        {
            Rect r{};
            std::memcpy(&r, list.data.data() + c.data_offset + skip + i * sizeof(Rect), sizeof(r));
            const int32_t x0 = std::clamp(r.left, 0, static_cast<int32_t>(a.width));
            const int32_t y0 = std::clamp(r.top, 0, static_cast<int32_t>(a.height));
            const int32_t x1 = std::clamp(r.right, x0, static_cast<int32_t>(a.width));
            const int32_t y1 = std::clamp(r.bottom, y0, static_cast<int32_t>(a.height));
            if (x1 > x0 && y1 > y0)
            {
                rects.push_back({{{x0, y0}, {static_cast<uint32_t>(x1 - x0), static_cast<uint32_t>(y1 - y0)}}, 0,
                                 layers});
            }
        }
        if (!rects.empty())
        {
            vkCmdClearAttachments(cb, 1, &ca, static_cast<uint32_t>(rects.size()), rects.data());
        }
        vkCmdEndRendering(cb);
        attachments_written = true;
    }
} // namespace ame::xbox::d3d12
