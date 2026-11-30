#include "shader/compiler.hpp"

#include "shader/gfx10_isa.hpp"
#include "shader/ir.hpp"
#include "shader/resource_tracker.hpp"
#include "shader/spirv_emit.hpp"
#include "shader/spirv_optimize.hpp"

#include <algorithm>
#include <cstdlib>

namespace ame::shader
{
    std::span<const std::string_view> translatorEnvironmentVariables() noexcept
    {
        static constexpr std::string_view kNames[] = {"AME_SHADER_CFG", "AME_SHADER_SSA", "AME_SPIRV_OPT",
                                                      "AME_SHADER_PER_THREAD"};
        return kNames;
    }

    std::string translatorEnvironment()
    {
        std::string out;
        for (const std::string_view name : translatorEnvironmentVariables())
        {
            out += name;
            if (const char* v = std::getenv(std::string(name).c_str()))
            {
                out += '=';
                out += v;
            }
            out += '\n';
        }
        return out;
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
                                                                bool dispatch_thread_limits, ResourcePlan* out_plan)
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
            if (!features.texel_buffers)
            {
                lowerTypedBuffersToStorage(resources);
            }

            auto lifted = ir::liftProgram(*decoded, error);
            if (!lifted.has_value())
            {
                return std::nullopt;
            }
            if (lifted->uses_getpc)
            {
                lifted->code_words = program.code;
            }

            CompileOptions opts{};
            opts.features = features;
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
            if (const auto* table = resources.addressTable())
            {
                out.address_table_binding = table->binding;
            }
            if (const auto* table = resources.typedBufferTable())
            {
                out.typed_buffer_table_binding = table->binding;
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
        return compileXboxComputeInternal(program, error, features, false, nullptr);
    }

    std::optional<CompiledCompute> compileXboxCompute(const NativeProgram& program, std::string* error,
                                                      const TargetFeatures& features)
    {
        CompiledCompute out{};
        auto spirv = compileXboxComputeInternal(program, error, features, true, &out.plan);
        if (!spirv)
        {
            return std::nullopt;
        }
        out.spirv = std::move(*spirv);
        return out;
    }
} // namespace ame::shader
