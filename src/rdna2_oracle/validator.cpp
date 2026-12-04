#include "rdna2_oracle/validator.hpp"

#include "common/config.hpp"
#include "rdna2_oracle/amdgpu_umd.hpp"
#include "rdna2_oracle/vk_runner.hpp"
#include "shader/resource_tracker.hpp"

#include <algorithm>
#include <iomanip>
#include <optional>
#include <sstream>

namespace ame::rdna2_oracle
{
    ValidationResult validateComputeShader(const DispatchSpec& spec, std::string_view preferred_vk_device)
    {
        ValidationResult result{};
        const uint32_t effective_lds_bytes = std::max(spec.lds_bytes, spec.compile_opts.lds_bytes);

        // 1. Run raw GFX10.3 machine code directly on Radeon via libdrm_amdgpu.
        {
            std::string hw_err;
            auto gpu = AmdgpuComputeDevice::openFirstAmdGpu(&hw_err);
            if (!gpu.has_value())
            {
                result.error = "RDNA2 HW open failed: " + hw_err;
                return result;
            }

            ComputeDispatchParams hw_params{};
            hw_params.code = spec.gfx10_code;
            hw_params.workgroup_size = spec.compile_opts.workgroup_size;
            hw_params.grid_size = spec.grid_size;
            hw_params.params = spec.params;
            hw_params.input_dwords = spec.input_dwords;
            hw_params.vsharp_input_dword = spec.vsharp_input_dword;
            hw_params.output_dword_count = spec.output_dword_count;
            hw_params.vgpr_count = spec.vgpr_count;
            hw_params.sgpr_count = spec.sgpr_count;
            hw_params.user_sgprs = spec.compile_opts.user_sgprs;
            hw_params.lds_bytes = effective_lds_bytes;
            hw_params.wave32 = spec.compile_opts.wave32;
            hw_params.tgid_x_en = spec.compile_opts.tgid_x_en;
            hw_params.ieee_mode = spec.ieee_mode;

            if (!gpu->dispatchCompute(hw_params, result.hw_output, &hw_err))
            {
                result.error = "RDNA2 HW dispatch failed: " + hw_err;
                return result;
            }
            result.hw_ok = true;
        }

        std::string vk_err;
        auto vk = VkComputeRunner::create(preferred_vk_device, &vk_err);
        if (!vk.has_value())
        {
            result.error = "Vulkan runner init failed: " + vk_err;
            return result;
        }

        // 2. Translate GFX10.3 machine code to SPIR-V; wave64 is dual-banked where 64-wide subgroups are missing.
        std::string compile_err;
        shader::CompileOptions compile_opts = spec.compile_opts;
        compile_opts.lds_bytes = effective_lds_bytes;
        if (vk->info().max_subgroup_size < 64u || !vk->info().subgroup_size_control_active)
        {
            compile_opts.features.subgroup64 = false;
        }
        if (!vk->info().maximal_reconvergence) compile_opts.features.maximal_reconvergence = false;
        // A forced storage buffer alignment translates with offset entries, as the runtime then does.
        if (ame::config().vk.min_ssbo_align != 0u) compile_opts.features.ssbo_offset_entries = true;
        std::optional<shader::CompiledSpirv> compiled;
        if (spec.root_layout.empty())
        {
            compiled = shader::compileGfx10Compute(spec.gfx10_code, compile_opts, &compile_err);
        }
        else
        {
            shader::NativeProgram program{};
            program.stage = shader::HwStage::cs;
            program.wave32 = compile_opts.wave32;
            program.lds_bytes = compile_opts.lds_bytes;
            program.threadgroup_size = compile_opts.workgroup_size;
            // COMPUTE_PGM_RSRC2: USER_SGPR [5:1], TGID_X_EN [7].
            program.compute_pgm_rsrc2 = ((compile_opts.user_sgprs & 0x1Fu) << 1) | (compile_opts.tgid_x_en ? 1u << 7 : 0u);
            program.root_layout = spec.root_layout;
            program.used_resources = spec.used_resources;
            program.code = spec.gfx10_code;
            compiled = shader::compileXboxProgram(program, &compile_err, compile_opts.features);
        }
        if (!compiled.has_value())
        {
            result.error = "GFX10->SPIR-V compilation failed: " + compile_err;
            return result;
        }

        result.tir = compiled->tir;
        result.tir_decline = compiled->tir_decline;
        result.wave_layout = compiled->per_thread ? "per-thread" : compiled->dual_bank ? "dual-bank" : compiled->half_wave ? "half-wave" : "";

        // 3. Execute translated SPIR-V via Vulkan compute runner.
        {
            VkComputeDispatch vk_params{};
            vk_params.spirv_words = compiled->words;
            vk_params.grid_size = spec.grid_size;
            vk_params.params = spec.params;
            vk_params.params_offset_dwords = spec.root_layout.empty() ? 0u : 4u;
            vk_params.input_dwords = spec.input_dwords;
            vk_params.output_dword_count = spec.output_dword_count;
            vk_params.required_subgroup_size = compiled->subgroup_size;
            vk_params.full_subgroups = compiled->local_size[0] % compiled->subgroup_size == 0u;
            vk_params.address_table_binding = compiled->address_table_binding;
            vk_params.typed_buffer_table_binding = compiled->typed_buffer_table_binding;
            // The runner binds every buffer at its start, so offset entries (TargetFeatures::ssbo_offset_entries)
            // stay 0.
            std::vector<uint32_t> typed_table(
                std::max(compiled->typed_table_entries, 1u) * shader::typed_buffer_table_layout::kEntryWords, 0u);
            if (spec.vsharp_input_dword != UINT32_MAX && spec.vsharp_input_dword + 4u <= spec.input_dwords.size())
            {
                std::copy_n(spec.input_dwords.begin() + spec.vsharp_input_dword + 1, 3, typed_table.begin());
            }
            vk_params.typed_buffer_table = typed_table;

            if (!vk->dispatch(vk_params, result.vk_output, &vk_err))
            {
                result.error = "Vulkan dispatch failed (" + vk->deviceName() + "): " + vk_err;
                return result;
            }
            result.vk_ok = true;
        }

        // 4. Bit-for-bit output comparison.
        if (result.hw_output.size() != result.vk_output.size())
        {
            std::ostringstream oss;
            oss << "Output size mismatch for '" << spec.name << "': hw=" << result.hw_output.size()
                << " vk=" << result.vk_output.size();
            result.error = oss.str();
            return result;
        }

        for (size_t i = 0; i < result.hw_output.size(); ++i)
        {
            if (result.hw_output[i] != result.vk_output[i])
            {
                if (result.mismatch_count == 0)
                {
                    result.first_mismatch_index = i;
                    result.hw_first_mismatch = result.hw_output[i];
                    result.vk_first_mismatch = result.vk_output[i];
                }
                ++result.mismatch_count;
            }
        }

        result.exact_match = (result.mismatch_count == 0);
        if (!result.exact_match)
        {
            std::ostringstream oss;
            oss << "Bit mismatch in '" << spec.name << "': " << result.mismatch_count << "/"
                << result.hw_output.size() << " dwords differ (first at [" << result.first_mismatch_index
                << "]: hw=0x" << std::hex << std::setw(8) << std::setfill('0') << result.hw_first_mismatch
                << " vk=0x" << std::setw(8) << std::setfill('0') << result.vk_first_mismatch << ")";
            result.error = oss.str();
        }

        return result;
    }
} // namespace ame::rdna2_oracle
