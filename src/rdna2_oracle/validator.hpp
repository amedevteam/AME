#pragma once

#include "shader/compiler.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace ame::rdna2_oracle
{
    struct DispatchSpec
    {
        std::string name{};
        std::vector<uint32_t> gfx10_code{};
        shader::CompileOptions compile_opts{};
        std::array<uint32_t, 3> grid_size{1, 1, 1};
        std::array<uint32_t, 4> params{0, 0, 0, 0};
        std::vector<uint32_t> input_dwords{};
        size_t output_dword_count{32};
        uint32_t vgpr_count{16};
        uint32_t sgpr_count{16};
        uint32_t lds_bytes{0};
        // Non-empty: translate in FSSM mode (shader::compileXboxProgram) with this root layout over the UMD's user
        // SGPRs (s[0:1] input VA, s[2:3] output VA, s4..s7 params); the input / output bindings must come out as 0 / 1.
        std::vector<shader::RootLayoutEntry> root_layout{};
        std::vector<shader::UsedResourceEntry> used_resources{};
        // Input dwords [k, k + 4) hold a V# over the input buffer, its base a byte offset from the buffer's start
        // (0 for the Vulkan run, which binds the whole buffer): the Radeon run adds the buffer's VA, and the Vulkan
        // run copies V# words 1-3 into typed buffer table entry 0.
        uint32_t vsharp_input_dword{UINT32_MAX};
        // MODE.IEEE of the Radeon run (the translation follows the title, which runs with it clear).
        bool ieee_mode{true};
    };

    struct ValidationResult
    {
        bool hw_ok{false};
        bool vk_ok{false};
        bool exact_match{false};
        size_t mismatch_count{0};
        size_t first_mismatch_index{0};
        uint32_t hw_first_mismatch{0};
        uint32_t vk_first_mismatch{0};
        std::vector<uint32_t> hw_output{};
        std::vector<uint32_t> vk_output{};
        std::string error{};
        // How the translation laid out a wave64 program: "" native, "dual-bank" or "half-wave" (32-wide subgroups).
        std::string wave_layout{};
        bool tir{false};           // translated through TIR (CompiledSpirv::tir)
        std::string tir_decline{}; // why not, when TIR was tried
    };

    // Runs raw GFX10.3 machine code natively on the Radeon via libdrm_amdgpu AND runs
    // the translated SPIR-V via Vulkan, comparing output buffers bit-for-bit.
    ValidationResult validateComputeShader(const DispatchSpec& spec,
                                              std::string_view preferred_vk_device = "");
} // namespace ame::rdna2_oracle
