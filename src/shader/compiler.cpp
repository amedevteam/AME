#include "shader/compiler.hpp"

#include "shader/gfx10_isa.hpp"
#include "shader/image_class_inference.hpp"
#include "shader/ir.hpp"
#include "shader/resource_tracker.hpp"
#include "shader/spirv_emit.hpp"
#include "shader/spirv_optimize.hpp"
#include "shader/tir.hpp"
#include "shader/xbox_container.hpp"

#include <algorithm>
#include <cstdlib>

namespace ame::shader
{
    void lowerPlanForTarget(ResourcePlan& plan, const TargetFeatures& features)
    {
        if (!features.texel_buffers)
        {
            lowerTypedBuffersToStorage(plan);
        }
        if (features.ssbo_offset_entries)
        {
            assignOffsetEntries(plan);
        }
    }

    std::optional<CompiledSpirv> compileGfx10Compute(std::span<const uint32_t> code,
                                                        const CompileOptions& opts,
                                                        std::string* error)
    {
        auto decoded = gfx10::decodeProgram(code, error);
        if (!decoded.has_value())
        {
            return std::nullopt;
        }

        const ResourcePlan resources = analyzeResources(*decoded);

        auto lifted = ir::liftProgram(*decoded, error);
        if (!lifted.has_value())
        {
            return std::nullopt;
        }
        if (lifted->uses_getpc)
        {
            lifted->code_words.assign(code.begin(), code.end());
        }

        EmitInfo info{};
        auto spirv_words = emitSpirv(*lifted, opts, error, &resources, &info);
        if (!spirv_words.has_value())
        {
            return std::nullopt;
        }
        optimizeForDriver(*spirv_words);

        CompiledSpirv out{};
        out.words = std::move(*spirv_words);
        out.disassembly = gfx10::disassembleProgram(*decoded);
        out.dispatch_blocks = info.dispatch_blocks;
        out.cfg = info.form;
        out.cfg_fallback = std::move(info.cfg_fallback);
        out.subgroup_size = info.subgroup_size;
        out.local_size = info.local_size;
        out.dual_bank = info.dual_bank;
        out.half_wave = info.half_wave;
        out.thread_blockers = info.thread_blockers;
        out.per_thread = info.per_thread;
        out.simt = info.simt;
        if (const auto* table = resources.addressTable())
        {
            out.address_table_binding = table->binding;
        }
        return out;
    }

    namespace
    {
        std::optional<CompiledSpirv> compileXboxComputeInternal(const NativeProgram& program, std::string* error,
                                                                const TargetFeatures& features,
                                                                bool dispatch_thread_limits, ResourcePlan* out_plan,
                                                                const ImageClasses& image_classes)
        {
            if (program.stage != HwStage::cs)
            {
                if (error != nullptr)
                {
                    *error = std::string("compile_xbox_program only supports compute shaders (got ") +
                             hwStageName(program.stage) + ")";
                }
                return std::nullopt;
            }

            auto decoded = gfx10::decodeProgram(program.code, error);
            if (!decoded.has_value())
            {
                return std::nullopt;
            }

            ResourcePlan resources =
                analyzeResources(*decoded, program.root_layout, program.used_resources, program.compute_pgm_rsrc2);
            lowerPlanForTarget(resources, features);

            auto lifted = ir::liftProgram(*decoded, error);
            if (!lifted.has_value())
            {
                return std::nullopt;
            }
            applyImageClasses(resources, overrideImageClasses(inferImageClasses(*lifted, resources), image_classes));
            if (lifted->uses_getpc)
            {
                lifted->code_words = program.code;
            }

            CompileOptions opts{};
            opts.features = features;
            opts.program_tag = programCodeHash(program.code);
            opts.workgroup_size = {
                std::max<uint32_t>(1u, program.threadgroup_size[0]),
                std::max<uint32_t>(1u, program.threadgroup_size[1]),
                std::max<uint32_t>(1u, program.threadgroup_size[2]),
            };
            opts.wave32 = program.wave32;
            opts.lds_bytes = program.lds_bytes;
            opts.compute_dispatch_thread_limits = dispatch_thread_limits;
            if (program.compute_pgm_rsrc2 != 0u)
            {
                opts.user_sgprs = (program.compute_pgm_rsrc2 >> 1) & 0x1Fu;
                opts.tgid_x_en = ((program.compute_pgm_rsrc2 >> 7) & 1u) != 0u;
            }

            EmitInfo info{};
            std::optional<std::vector<uint32_t>> spirv_words;
            CompiledSpirv out{};
            for (const auto& bb : lifted->blocks)
            {
                for (const auto& ins : bb.insts)
                {
                    if (ins.op == ir::OpKind::image_bvh_intersect_ray) ++out.rt.sites;
                }
            }
            if (features.compute_ir == kShaderIrOn ||
                (features.compute_ir == kShaderIrEnvironment && tir::computeByEnvironment()))
            {
                tir::Decline decline{};
                spirv_words = tir::compileCompute(*lifted, opts, resources, &info, &decline);
                out.tir = spirv_words.has_value();
                if (out.tir)
                {
                    const uint32_t sites = out.rt.sites;
                    out.rt = info.rt;
                    out.rt.sites = sites;
                    // The module reads the table tir::compileCompute added to its copy of the plan.
                    if (info.as_table) addAsTableBinding(resources);
                }
                if (!out.tir)
                {
                    out.tir_decline = decline.reason;
                    const auto it = std::find_if(decoded->begin(), decoded->end(), [&](const gfx10::Instruction& i) {
                        return i.offset_bytes == decline.source_offset;
                    });
                    if (it != decoded->end()) out.tir_decline += std::string(": ") + std::string(it->name);
                }
            }
            if (!spirv_words) spirv_words = emitSpirv(*lifted, opts, error, &resources, &info);
            if (!spirv_words.has_value())
            {
                return std::nullopt;
            }
            optimizeForDriver(*spirv_words);

            out.words = std::move(*spirv_words);
            out.disassembly = gfx10::disassembleProgram(*decoded);
            out.dispatch_blocks = info.dispatch_blocks;
            out.cfg = info.form;
            out.cfg_fallback = std::move(info.cfg_fallback);
            out.subgroup_size = info.subgroup_size;
            out.local_size = info.local_size;
            out.dual_bank = info.dual_bank;
            out.half_wave = info.half_wave;
            out.thread_blockers = info.thread_blockers;
            out.per_thread = info.per_thread;
            out.simt = info.simt;
            if (const auto* table = resources.addressTable())
            {
                out.address_table_binding = table->binding;
            }
            if (const auto* table = resources.asTable())
            {
                out.as_table_binding = table->binding;
            }
            if (const auto* table = resources.typedBufferTable())
            {
                out.typed_buffer_table_binding = table->binding;
                out.typed_table_entries = resources.typedTableEntries();
            }
            if (out_plan != nullptr)
            {
                *out_plan = std::move(resources);
            }
            return out;
        }
    } // namespace

    std::optional<CompiledSpirv> compileXboxProgram(const NativeProgram& program, std::string* error,
                                                    const TargetFeatures& features)
    {
        return compileXboxComputeInternal(program, error, features, false, nullptr, {});
    }

    std::optional<CompiledCompute> compileXboxCompute(const NativeProgram& program, std::string* error,
                                                      const TargetFeatures& features, const ImageClasses& image_classes)
    {
        CompiledCompute out{};
        auto spirv = compileXboxComputeInternal(program, error, features, true, &out.plan, image_classes);
        if (!spirv)
        {
            return std::nullopt;
        }
        out.spirv = std::move(*spirv);
        return out;
    }
} // namespace ame::shader
