// GFX10.3 shaders on Radeon silicon against the CPU reference and Vulkan translation. AME_ORACLE_CASES filters
// cases by name; AME_ORACLE_DUMP=<dir> writes Radeon, reference and Vulkan outputs.

#include "rdna2_oracle/amdgpu_umd.hpp"
#include "rdna2_oracle/validator.hpp"
#include "rdna2_oracle/vk_runner.hpp"
#include "shader/resource_tracker.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace ame::bvh_probe
{
    using VerifyFn = bool (*)(const ame::rdna2_oracle::DispatchSpec&, const std::vector<uint32_t>&, std::string_view);
    int runSweep(int argc, char** argv);
    bool runOracleCases(VerifyFn verify, std::string_view preferred_vk, bool wave64);
    bool runSmemGuestCase(VerifyFn verify, std::string_view preferred_vk);
} // namespace ame::bvh_probe

namespace
{
    using ame::rdna2_oracle::DispatchSpec;
    using ame::rdna2_oracle::validateComputeShader;

    uint32_t f32ToU32(float v) noexcept
    {
        return std::bit_cast<uint32_t>(v);
    }

    float u32ToF32(uint32_t bits) noexcept
    {
        return std::bit_cast<float>(bits);
    }

    uint32_t mulLegacyF32Bits(uint32_t a_bits, uint32_t b_bits) noexcept
    {
        if ((a_bits & 0x7FFFFFFFu) == 0u || (b_bits & 0x7FFFFFFFu) == 0u)
        {
            return 0x00000000u; // DX9 / RDNA2 v_mul_legacy_f32: 0 * anything == +0.0
        }
        const float a = u32ToF32(a_bits);
        const float b = u32ToF32(b_bits);
        if (std::isnan(a) || std::isnan(b))
        {
            return 0x7FC00000u;
        }
        return f32ToU32(a * b);
    }

    // Exact IEEE-754 binary32 -> binary16 conversion (round toward zero, matching v_cvt_pkrtz_f16_f32).
    uint16_t f32ToF16Rtz(float v) noexcept
    {
        const uint32_t bits = f32ToU32(v);
        const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
        const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
        const uint32_t frac = bits & 0x7FFFFFu;

        if (exp == 128)
        {
            return (frac == 0u) ? static_cast<uint16_t>(sign | 0x7C00u) : static_cast<uint16_t>(sign | 0x7E00u);
        }
        if (exp < -24)
        {
            return sign;
        }
        if (exp < -14)
        {
            const uint32_t mant = 0x800000u | frac;
            const int32_t shift = -exp - 1;
            return static_cast<uint16_t>(sign | (mant >> shift));
        }
        if (exp > 15)
        {
            return static_cast<uint16_t>(sign | 0x7BFFu); // RTZ clamps overflow to max finite fp16
        }
        const uint16_t h_exp = static_cast<uint16_t>((exp + 15) << 10);
        const uint16_t h_frac = static_cast<uint16_t>(frac >> 13);
        return static_cast<uint16_t>(sign | h_exp | h_frac);
    }

    uint32_t packF16x2(float lo, float hi) noexcept
    {
        return static_cast<uint32_t>(f32ToF16Rtz(lo)) | (static_cast<uint32_t>(f32ToF16Rtz(hi)) << 16);
    }

    float med3F32(float a, float b, float c) noexcept
    {
        return std::max(std::min(a, b), std::min(std::max(a, b), c));
    }

    std::set<std::string> g_case_names;

    // Also run wave64 cases on 32-wide subgroups (dual-bank or half-wave).
    bool g_dual_bank_too = false;

    // f64 cases: an f64 high dword can look like an f32 NaN, so the cross-vendor NaN allowance is off.
    bool g_exact_nans = false;
    // The 32-dword rows of the output (bit k: dwords 32k to 32k + 31) whose NaNs may differ in sign and payload from
    // the hardware's on any device: v_mul_legacy_f32 returns the driver's multiply NaN (rdna_mul_legacy_f32).
    uint64_t g_nan_payload_rows = 0;

    bool verifyOne(const DispatchSpec& spec,
                    const std::vector<uint32_t>& expected,
                    std::string_view preferred_vk_device, bool tir_only = false);
    bool verifyCaseWithRootDescriptors(DispatchSpec spec, const std::vector<uint32_t>& expected,
                                       std::string_view preferred_vk);

    // The case as one thread: the Radeon runs it as a wave with a single lane launched, which is what per-thread
    // compute with per_thread_wave_ops emulates for every thread. There is no CPU reference for this form, so
    // only the Radeon and the translation are compared.
    bool verifyLaneAlone(const DispatchSpec& spec, std::string_view preferred_vk_device)
    {
        DispatchSpec one = spec;
        one.name += "@lane1";
        if (const char* filter = std::getenv("AME_ORACLE_CASES");
            filter != nullptr && one.name.find(filter) == std::string::npos)
        {
            return true;
        }
        // Opt-in (AME_ORACLE_LANE1=1): a case that hangs the Radeon in this form ends in a GPU reset, which every
        // other context on the device loses. The cases known to hang (they wait on lanes that were not launched)
        // are never run this way.
        static constexpr std::string_view kHangs[] = {"dpp16_dpp8_exec",          "lane_permute_wave32",
                                                      "wave64_lane_and_mask_ops", "wave64_half_mask_prefix_sum",
                                                      "wave64_cross_lane_sweep",  "ssa_loop_partial_exec_wave64"};
        const char* enabled = std::getenv("AME_ORACLE_LANE1");
        if (enabled == nullptr || enabled[0] != '1' ||
            std::find(std::begin(kHangs), std::end(kHangs), spec.name) != std::end(kHangs))
        {
            return true;
        }
        if (spec.lds_bytes != 0u || spec.compile_opts.lds_bytes != 0u || spec.name.find("ds_") != std::string::npos)
        {
            return true; // LDS the other lanes would have written is uninitialized memory on the Radeon
        }
        one.compile_opts.workgroup_size = {1u, 1u, 1u};
        one.grid_size = {1u, 1u, 1u};
        one.compile_opts.features.per_thread_wave_ops = true;
        const auto res = validateComputeShader(one, preferred_vk_device);
        if (!res.hw_ok)
        {
            // Cases that wait for or loop over lanes that were not launched.
            std::cout << "[SKIP] " << one.name << ": " << res.error << "\n";
            return true;
        }
        if (!res.vk_ok)
        {
            std::cerr << "[FAIL] " << one.name << ": " << res.error << "\n";
            return false;
        }
        if (res.wave_layout != "per-thread")
        {
            return true; // lane shuffles: the wave emulation is checked on full waves
        }
        size_t ignored = 0;
        if (!res.exact_match)
        {
            // What a case reads from lanes that were not launched is whatever their registers held: only dwords
            // the Radeon reproduces are compared.
            const auto again = validateComputeShader(one, preferred_vk_device);
            if (!again.hw_ok || again.hw_output.size() != res.hw_output.size() || res.vk_output.size() != res.hw_output.size())
            {
                std::cerr << "[FAIL] " << one.name << ": " << again.error << "\n";
                return false;
            }
            for (size_t i = 0; i < res.hw_output.size(); ++i)
            {
                if (res.hw_output[i] != again.hw_output[i])
                {
                    ++ignored;
                }
                else if (res.hw_output[i] != res.vk_output[i])
                {
                    std::cerr << "[FAIL] " << one.name << " (HW vs VK, " << res.wave_layout << "): dword " << i << std::hex
                              << " hw=0x" << res.hw_output[i] << " vk=0x" << res.vk_output[i] << std::dec << "\n";
                    return false;
                }
            }
        }
        std::cout << "[PASS] " << one.name << " (Radeon HW == Vulkan SPIR-V"
                  << (res.wave_layout.empty() ? "" : ", " + res.wave_layout);
        if (ignored != 0) std::cout << ", " << ignored << " unreproducible dwords ignored";
        std::cout << ")\n";
        return true;
    }

    // A wave64 case through TIR, on one 64-wide subgroup where the device has them (@tir64) or on 32-wide
    // subgroups, the wave split over two (@tir32, tir::splitWave64). TIR does not take the oracle ABI, so such a
    // case gets the root layout that puts the same values in the same SGPRs: the input VA in s[0:1], the output VA
    // in s[2:3] and the params in s4..s7.
    DispatchSpec tirVariant(const DispatchSpec& spec, bool subgroup64)
    {
        namespace sh = ame::shader;
        DispatchSpec t = spec;
        t.name += subgroup64 ? "@tir64" : "@tir32";
        t.compile_opts.features.compute_ir = sh::kShaderIrOn;
        t.compile_opts.features.maximal_reconvergence = true;
        t.compile_opts.features.subgroup64 = subgroup64;
        if (!t.root_layout.empty()) return t;
        auto entry = [](uint32_t type, uint8_t dword, uint32_t count, uint8_t slot) {
            sh::RootLayoutEntry e{};
            e.root_type = type;
            e.first_user_data_dword = dword;
            e.user_sgprs = count;
            e.root_slot = slot;
            return e;
        };
        t.root_layout = {entry(sh::root_entry::descriptor, 0, 2, 0), entry(sh::root_entry::descriptor, 2, 2, 1),
                         entry(sh::root_entry::constants, 4, 4, 2)};
        t.used_resources.resize(2);
        t.used_resources[0].root_type = sh::root_entry::descriptor;
        t.used_resources[0].resource_type = 0; // SRV
        t.used_resources[0].first_user_data_dword = 0;
        t.used_resources[1].root_type = sh::root_entry::descriptor;
        t.used_resources[1].resource_type = 3; // UAV
        t.used_resources[1].first_user_data_dword = 2;
        return t;
    }

    bool verifyCase(const DispatchSpec& spec,
                     const std::vector<uint32_t>& expected,
                     std::string_view preferred_vk_device)
    {
        bool ok = verifyOne(spec, expected, preferred_vk_device);
        if (g_dual_bank_too && !spec.compile_opts.wave32 && spec.compile_opts.features.subgroup64)
        {
            DispatchSpec dual = spec;
            dual.name += "@subgroup32";
            dual.compile_opts.features.subgroup64 = false;
            ok &= verifyOne(dual, expected, preferred_vk_device);
        }
        if (!spec.compile_opts.wave32)
        {
            if (spec.compile_opts.features.subgroup64)
            {
                ok &= verifyOne(tirVariant(spec, true), expected, preferred_vk_device, true);
            }
            ok &= verifyOne(tirVariant(spec, false), expected, preferred_vk_device, true);
        }
        ok &= verifyLaneAlone(spec, preferred_vk_device);
        return ok;
    }

    // AME_ORACLE_CASES=<substring> runs only the cases whose name contains it; AME_ORACLE_DUMP=<dir> writes each
    // case's Radeon output, expected values and Vulkan output there (<name>.hw / .ref / .vk, one hex dword per line).
    void dumpWords(const std::string& path, const std::vector<uint32_t>& words)
    {
        std::ofstream out(path);
        for (const uint32_t w : words)
        {
            out << std::hex << std::setw(8) << std::setfill('0') << w << "\n";
        }
    }

    // `tir_only`: the case only checks the TIR translation, and is skipped when TIR declines the program.
    bool verifyOne(const DispatchSpec& spec,
                    const std::vector<uint32_t>& expected,
                    std::string_view preferred_vk_device, bool tir_only)
    {
        if (const char* filter = std::getenv("AME_ORACLE_CASES");
            filter != nullptr && spec.name.find(filter) == std::string::npos)
        {
            return true;
        }
        g_case_names.insert(spec.name);
        const auto res = validateComputeShader(spec, preferred_vk_device);
        if (const char* dir = std::getenv("AME_ORACLE_DUMP"); dir != nullptr && res.hw_ok)
        {
            dumpWords(std::string(dir) + "/" + spec.name + ".hw", res.hw_output);
            dumpWords(std::string(dir) + "/" + spec.name + ".ref", expected);
            if (res.vk_ok)
            {
                dumpWords(std::string(dir) + "/" + spec.name + ".vk", res.vk_output);
            }
        }
        if (!res.hw_ok)
        {
            std::cerr << "[FAIL] " << spec.name << " (HW): " << res.error << "\n";
            return false;
        }

        // First verify bare-metal Radeon silicon matched the CPU ground-truth reference.
        size_t hw_ref_mismatches = 0;
        size_t first_ref_idx = 0;
        if (res.hw_output.size() != expected.size())
        {
            std::cerr << "[FAIL] " << spec.name << ": HW output size " << res.hw_output.size()
                      << " != expected " << expected.size() << "\n";
            return false;
        }
        for (size_t i = 0; i < expected.size(); ++i)
        {
            if (res.hw_output[i] != expected[i])
            {
                if (hw_ref_mismatches == 0)
                {
                    first_ref_idx = i;
                }
                ++hw_ref_mismatches;
            }
        }
        if (hw_ref_mismatches > 0)
        {
            std::cerr << "[FAIL] " << spec.name << ": Radeon HW diverged from CPU reference ("
                      << hw_ref_mismatches << "/" << expected.size() << " mismatches, first at [" << first_ref_idx
                      << "]: hw=0x" << std::hex << std::setw(8) << std::setfill('0') << res.hw_output[first_ref_idx]
                      << " expected=0x" << std::setw(8) << std::setfill('0') << expected[first_ref_idx] << std::dec
                      << ")\n";
            return false;
        }

        auto is_f32_nan = [](uint32_t bits) noexcept {
            return (bits & 0x7FFFFFFFu) > 0x7F800000u;
        };
        // Each 16-bit half the same or an f16 NaN in both (16-bit results preserve the upper half).
        auto is_f16_nan_pair = [](uint32_t a, uint32_t b) noexcept {
            for (const uint32_t sh : {0u, 16u})
            {
                const uint32_t x = (a >> sh) & 0xFFFFu;
                const uint32_t y = (b >> sh) & 0xFFFFu;
                if (x != y && !((x & 0x7FFFu) > 0x7C00u && (y & 0x7FFFu) > 0x7C00u)) return false;
            }
            return true;
        };
        const bool cross_vendor = (preferred_vk_device == "NVIDIA");

        if (!res.vk_ok)
        {
            std::cerr << "[FAIL] " << spec.name << " (HW vs VK): " << res.error << "\n";
            return false;
        }
        if (tir_only && !res.tir)
        {
            std::cout << "[SKIP] " << spec.name << ": TIR declined (" << res.tir_decline << ")\n";
            return true;
        }
        if (!res.exact_match)
        {
            const bool vendor_nans = cross_vendor && !g_exact_nans;
            bool only_nan_payload_diff =
                (vendor_nans || g_nan_payload_rows != 0u) && res.hw_output.size() == res.vk_output.size();
            if (only_nan_payload_diff)
            {
                for (size_t i = 0; i < res.hw_output.size(); ++i)
                {
                    const bool payload_free =
                        vendor_nans || (i / 32u < 64u && ((g_nan_payload_rows >> (i / 32u)) & 1u) != 0u);
                    if (res.hw_output[i] != res.vk_output[i] &&
                        !(payload_free && is_f32_nan(res.hw_output[i]) && is_f32_nan(res.vk_output[i])) &&
                        !((vendor_nans || payload_free) && is_f16_nan_pair(res.hw_output[i], res.vk_output[i])))
                    {
                        only_nan_payload_diff = false;
                        break;
                    }
                }
            }
            if (!only_nan_payload_diff)
            {
                std::cerr << "[FAIL] " << spec.name << " (HW vs VK): " << res.error << "\n";
                return false;
            }
            std::cout << "[PASS] " << spec.name << " (" << expected.size()
                      << " dwords match across Radeon HW == Vulkan SPIR-V, modulo qNaN payload)\n";
            return true;
        }

        std::cout << "[PASS] " << spec.name << " (" << expected.size()
                  << " dwords bit-exact across CPU ref == Radeon HW == Vulkan SPIR-V"
                  << (res.wave_layout.empty() ? "" : ", " + res.wave_layout) << (res.tir ? ", TIR" : "") << ")\n";
        return true;
    }

    // All GFX10.3 Wave32 encodings below are verified with:
    //   llvm-mc -triple=amdgcn -mcpu=gfx1036 -mattr=+wavefrontsize32 -show-encoding

    // Test 1: out[tid] = tid + param0
    bool testGlobalStoreTidParam(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "global_store_tid_param";
        spec.gfx10_code = {
            0x34020082u,             // v_lshlrev_b32_e32 v1, 2, v0
            0x4A040004u,             // v_add_nc_u32_e32  v2, s4, v0
            0xDC708000u, 0x00020201u, // global_store_dword v1, v2, s[2:3]
            0xBF810000u,             // s_endpgm
        };
        spec.params = {0x13370000u, 0u, 0u, 0u};
        spec.output_dword_count = 32;

        std::vector<uint32_t> expected(32);
        for (uint32_t i = 0; i < 32; ++i)
        {
            expected[i] = i + spec.params[0];
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 2: out[tid] = ((in[tid] ^ in[tid + 32]) + param0) * param1
    bool testGlobalLoadIntAlu(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "global_load_int_alu";
        spec.gfx10_code = {
            0x34020082u,             // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword v2, v1, s[0:1]
            0xDC308080u, 0x03000001u, // global_load_dword v3, v1, s[0:1] offset:128
            0xBF8C3F70u,             // s_waitcnt vmcnt(0)
            0x3A080702u,             // v_xor_b32_e32     v4, v2, v3
            0x4A080804u,             // v_add_nc_u32_e32  v4, s4, v4
            0xD5690005u, 0x00000B04u, // v_mul_lo_u32      v5, v4, s5
            0xDC708000u, 0x00020501u, // global_store_dword v1, v5, s[2:3]
            0xBF810000u,             // s_endpgm
        };
        spec.params = {0x00001234u, 0x0000001Du, 0u, 0u};
        spec.input_dwords.resize(64);
        spec.output_dword_count = 32;

        std::vector<uint32_t> expected(32);
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t a = 0xA5A50000u | (i * 17u + 3u);
            const uint32_t b = 0x5A0F0000u | ((31u - i) * 29u + 7u);
            spec.input_dwords[i] = a;
            spec.input_dwords[i + 32] = b;
            expected[i] = ((a ^ b) + spec.params[0]) * spec.params[1];
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 3: FP32 FMA + VOP3 neg/abs modifiers + add + med3
    //   t = fma(x, p0, -y)
    //   u = abs(t) * p1 + p2
    //   out = med3(u, 0.0f, p3)
    bool testFp32FmaMed3(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "fp32_fma_med3";
        spec.gfx10_code = {
            0x34020082u,             // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword v2, v1, s[0:1]
            0xDC308080u, 0x03000001u, // global_load_dword v3, v1, s[0:1] offset:128
            0xBF8C3F70u,             // s_waitcnt vmcnt(0)
            0xD54B0004u, 0x840C0902u, // v_fma_f32         v4, v2, s4, -v3
            0xD5080105u, 0x00000B04u, // v_mul_f32_e64     v5, |v4|, s5
            0x060A0A06u,             // v_add_f32_e32     v5, s6, v5
            0xD5570006u, 0x001D0105u, // v_med3_f32        v6, v5, 0, s7
            0xDC708000u, 0x00020601u, // global_store_dword v1, v6, s[2:3]
            0xBF810000u,             // s_endpgm
        };
        const float p0 = 1.5f;
        const float p1 = 2.0f;
        const float p2 = -1.25f;
        const float p3 = 18.5f;
        spec.params = {f32ToU32(p0), f32ToU32(p1), f32ToU32(p2), f32ToU32(p3)};
        spec.input_dwords.resize(64);
        spec.output_dword_count = 32;

        std::vector<uint32_t> expected(32);
        for (uint32_t i = 0; i < 32; ++i)
        {
            const float x = (static_cast<float>(static_cast<int32_t>(i) - 16)) * 0.5f;
            const float y = static_cast<float>(i) * 0.25f - 2.0f;
            spec.input_dwords[i] = f32ToU32(x);
            spec.input_dwords[i + 32] = f32ToU32(y);

            const float t = std::fmaf(x, p0, -y);
            const float u = std::fabs(t) * p1 + p2;
            const float r = med3F32(u, 0.0f, p3);
            expected[i] = f32ToU32(r);
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 4: Comparison (v_cmp_lt_u32) + conditional select (v_cndmask_b32)
    //   out[tid] = (in[tid] > param0) ? (in[tid] + param1) : (in[tid] ^ param2)
    bool testCmpCndmask(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "cmp_cndmask";
        spec.gfx10_code = {
            0x34020082u,             // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword v2, v1, s[0:1]
            0xBF8C3F70u,             // s_waitcnt vmcnt(0)
            0x7D820404u,             // v_cmp_lt_u32_e32  vcc_lo, s4, v2   (v2 > s4)
            0x4A060405u,             // v_add_nc_u32_e32  v3, s5, v2
            0x3A080406u,             // v_xor_b32_e32     v4, s6, v2
            0x020A0704u,             // v_cndmask_b32_e32 v5, v4, v3, vcc_lo
            0xDC708000u, 0x00020501u, // global_store_dword v1, v5, s[2:3]
            0xBF810000u,             // s_endpgm
        };
        spec.params = {100u, 0x00010000u, 0xDEADBEEFu, 0u};
        spec.input_dwords.resize(32);
        spec.output_dword_count = 32;

        std::vector<uint32_t> expected(32);
        for (uint32_t i = 0; i < 32; ++i)
        {
            // Mix values below, equal to, and above threshold 100.
            const uint32_t x = (i % 3 == 0) ? (80u + i) : ((i % 3 == 1) ? 100u : (101u + i * 7u));
            spec.input_dwords[i] = x;
            expected[i] = (x > spec.params[0]) ? (x + spec.params[1]) : (x ^ spec.params[2]);
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 5: Divergent EXEC masking (s_and_saveexec_b32 / s_xor_b32 exec_lo / s_mov_b32 exec_lo)
    //   lanes [0..15]:  out[tid] = in[tid] + param0
    //   lanes [16..31]: out[tid] = in[tid] ^ param1
    bool testExecMaskDiverge(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "exec_mask_diverge";
        spec.gfx10_code = {
            0x34020082u,             // v_lshlrev_b32_e32  v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword  v2, v1, s[0:1]
            0xBF8C3F70u,             // s_waitcnt vmcnt(0)
            0x7D880090u,             // v_cmp_gt_u32_e32   vcc_lo, 16, v0   (v0 < 16)
            0xBE893C6Au,             // s_and_saveexec_b32 s9, vcc_lo
            0x4A060404u,             // v_add_nc_u32_e32   v3, s4, v2
            0x897E097Eu,             // s_xor_b32          exec_lo, exec_lo, s9
            0x3A060405u,             // v_xor_b32_e32      v3, s5, v2
            0xBEFE0309u,             // s_mov_b32          exec_lo, s9
            0xDC708000u, 0x00020301u, // global_store_dword v1, v3, s[2:3]
            0xBF810000u,             // s_endpgm
        };
        spec.params = {0x00C0FFEEu, 0xCAFEBABEu, 0u, 0u};
        spec.input_dwords.resize(32);
        spec.output_dword_count = 32;

        std::vector<uint32_t> expected(32);
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t x = 0x10000000u + i * 0x01010101u;
            spec.input_dwords[i] = x;
            expected[i] = (i < 16u) ? (x + spec.params[0]) : (x ^ spec.params[1]);
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 6: Multi-workgroup dispatch using WorkgroupId.x in s8
    //   gid = s8 * 32 + v0
    //   out[gid] = in[gid] + gid + param0
    bool testMultiWorkgroupTgid(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "multi_workgroup_tgid";
        spec.gfx10_code = {
            0x8F098508u,             // s_lshl_b32         s9, s8, 5
            0x4A020009u,             // v_add_nc_u32_e32   v1, s9, v0
            0x34040282u,             // v_lshlrev_b32_e32  v2, 2, v1
            0xDC308000u, 0x03000002u, // global_load_dword  v3, v2, s[0:1]
            0xBF8C3F70u,             // s_waitcnt vmcnt(0)
            0x4A080303u,             // v_add_nc_u32_e32   v4, v3, v1
            0x4A080804u,             // v_add_nc_u32_e32   v4, s4, v4
            0xDC708000u, 0x00020402u, // global_store_dword v2, v4, s[2:3]
            0xBF810000u,             // s_endpgm
        };
        spec.grid_size = {4u, 1u, 1u};
        spec.params = {0x42420000u, 0u, 0u, 0u};
        spec.input_dwords.resize(128);
        spec.output_dword_count = 128;

        std::vector<uint32_t> expected(128);
        for (uint32_t gid = 0; gid < 128; ++gid)
        {
            const uint32_t x = gid * 0x101u + 0x55u;
            spec.input_dwords[gid] = x;
            expected[gid] = x + gid + spec.params[0];
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 7: v_mul_legacy_f32 DX9 zero*NaN / zero*Inf rules (Wave32)
    //   v_mul_legacy_f32(0, NaN/Inf/neg) == +0.0
    bool testVMulLegacyF32NanZero(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "v_mul_legacy_f32_nan_zero";
        spec.gfx10_code = {
            0x34020082u,             // v_lshlrev_b32_e32     v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword     v2, v1, s[0:1]
            0xDC308080u, 0x03000001u, // global_load_dword     v3, v1, s[0:1] offset:128
            0xBF8C3F70u,             // s_waitcnt vmcnt(0)
            0x0E080702u,             // v_mul_legacy_f32_e32  v4, v2, v3
            0xDC708000u, 0x00020401u, // global_store_dword    v1, v4, s[2:3]
            0xBF810000u,             // s_endpgm
        };
        spec.input_dwords.resize(64);
        spec.output_dword_count = 32;

        constexpr uint32_t kPosZero = 0x00000000u;
        constexpr uint32_t kNegZero = 0x80000000u;
        constexpr uint32_t kPosInf = 0x7F800000u;
        constexpr uint32_t kNegInf = 0xFF800000u;
        constexpr uint32_t kQNaN = 0x7FC00000u;

        const std::pair<uint32_t, uint32_t> edge_cases[] = {
            {kPosZero, kQNaN},             // 0.0 * NaN  == +0.0
            {kNegZero, kPosInf},           // -0.0 * +Inf == +0.0
            {kPosZero, kNegInf},           // 0.0 * -Inf == +0.0
            {f32ToU32(2.5f), f32ToU32(4.0f)},
            {f32ToU32(-3.0f), kPosZero}, // -3.0 * 0.0 == +0.0
            {kQNaN, f32ToU32(1.0f)},     // NaN * 1.0  == qNaN
            {kQNaN, kPosZero},             // NaN * 0.0  == +0.0
            {kPosInf, kNegZero},           // +Inf * -0.0 == +0.0
            {kNegInf, kPosZero},           // -Inf * 0.0 == +0.0
            {kNegZero, f32ToU32(-3.0f)}, // -0.0 * -3.0 == +0.0
            {kPosZero, kNegZero},          // +0.0 * -0.0 == +0.0
            {f32ToU32(-2.5f), f32ToU32(4.0f)},
        };

        std::vector<uint32_t> expected(32);
        for (uint32_t i = 0; i < 32; ++i)
        {
            uint32_t a = 0;
            uint32_t b = 0;
            if (i < std::size(edge_cases))
            {
                a = edge_cases[i].first;
                b = edge_cases[i].second;
            }
            else
            {
                const float fa = static_cast<float>(static_cast<int32_t>(i) - 20) * 0.5f;
                const float fb = static_cast<float>(static_cast<int32_t>(31 - i) - 10) * 0.25f;
                a = f32ToU32(fa);
                b = f32ToU32(fb);
            }
            spec.input_dwords[i] = a;
            spec.input_dwords[i + 32] = b;
            expected[i] = mulLegacyF32Bits(a, b);
        }
        // NaN results are the driver's multiply's.
        g_nan_payload_rows = 1u;
        const bool ok = verifyCase(spec, expected, preferred_vk);
        g_nan_payload_rows = 0u;
        return ok;
    }

    // Test 8: SDWA byte/word extraction, sign extension, and UNUSED_PAD (Wave32)
    //   v4 = sext(byte1(in0))
    //   v5 = zext(word1(in0))                                 [dst_sel:WORD_0 dst_unused:UNUSED_PAD]
    //   out[tid]      = v4 + zext(byte1(in1))
    //   out[tid + 32] = (v5 + sext(word1(in1))) & 0xFFFF      [dst_sel:WORD_0 dst_unused:UNUSED_PAD]
    bool testSdwaByteWordOps(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "sdwa_byte_word_ops";
        spec.gfx10_code = {
            0x34020082u,             // v_lshlrev_b32_e32  v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword  v2, v1, s[0:1]
            0xDC308080u, 0x03000001u, // global_load_dword  v3, v1, s[0:1] offset:128
            0xBF8C3F70u,             // s_waitcnt vmcnt(0)
            0x7E0802F9u, 0x00090602u, // v_mov_b32_sdwa     v4, sext(v2) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1
            0x7E0A02F9u, 0x00050402u, // v_mov_b32_sdwa     v5, v2 dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:WORD_1
            0x4A0C06F9u, 0x01060604u, // v_add_nc_u32_sdwa  v6, v4, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_1
            0x4A0E06F9u, 0x0D040405u, // v_add_nc_u32_sdwa  v7, v5, sext(v3) dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:WORD_1
            0xDC708000u, 0x00020601u, // global_store_dword v1, v6, s[2:3]
            0xDC708080u, 0x00020701u, // global_store_dword v1, v7, s[2:3] offset:128
            0xBF810000u,             // s_endpgm
        };
        spec.input_dwords.resize(64);
        spec.output_dword_count = 64;

        std::vector<uint32_t> expected(64);
        for (uint32_t i = 0; i < 32; ++i)
        {
            // Alternate sign bits in BYTE_1 and WORD_1 to thoroughly test sext vs zext.
            const uint32_t a = ((0x7FF0u + i * 0x0103u) << 16) | (((0x78u + i * 5u) & 0xFFu) << 8) | (0xA0u + i);
            const uint32_t b = ((0x8005u + i * 0x0211u) << 16) | (((0x90u + i * 7u) & 0xFFu) << 8) | (0x11u + i);
            spec.input_dwords[i] = a;
            spec.input_dwords[i + 32] = b;

            const uint32_t v4 = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>((a >> 8) & 0xFFu)));
            const uint32_t v5 = (a >> 16) & 0xFFFFu;
            const uint32_t v6 = v4 + ((b >> 8) & 0xFFu);
            const uint32_t b_w1_sext =
                static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>((b >> 16) & 0xFFFFu)));
            const uint32_t v7 = (v5 + b_w1_sext) & 0xFFFFu;

            expected[i] = v6;
            expected[i + 32] = v7;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 9: Packed FP16 VOP3P (v_cvt_pkrtz_f16_f32, v_pk_add_f16, v_pk_mul_f16, v_pk_fma_f16) (Wave32)
    bool testFp16Vop3pPacked(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "fp16_vop3p_packed";
        spec.gfx10_code = {
            0x34020082u,             // v_lshlrev_b32_e32       v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword       v2, v1, s[0:1]
            0xDC308080u, 0x03000001u, // global_load_dword       v3, v1, s[0:1] offset:128
            0xDC308100u, 0x04000001u, // global_load_dword       v4, v1, s[0:1] offset:256
            0xDC308180u, 0x05000001u, // global_load_dword       v5, v1, s[0:1] offset:384
            0xBF8C3F70u,             // s_waitcnt vmcnt(0)
            0x5E0C0702u,             // v_cvt_pkrtz_f16_f32_e32 v6, v2, v3
            0x5E0E0B04u,             // v_cvt_pkrtz_f16_f32_e32 v7, v4, v5
            0xCC0F4008u, 0x18020F06u, // v_pk_add_f16            v8, v6, v7
            0xCC104009u, 0x18020F08u, // v_pk_mul_f16            v9, v8, v7
            0xCC0E400Au, 0x18120D09u, // v_pk_fma_f16            v10, v9, v6, s4
            0xDC708000u, 0x00020601u, // global_store_dword      v1, v6, s[2:3]
            0xDC708080u, 0x00020801u, // global_store_dword      v1, v8, s[2:3] offset:128
            0xDC708100u, 0x00020901u, // global_store_dword      v1, v9, s[2:3] offset:256
            0xDC708180u, 0x00020A01u, // global_store_dword      v1, v10, s[2:3] offset:384
            0xBF810000u,             // s_endpgm
        };
        const float c_lo = 0.5f;
        const float c_hi = -1.0f;
        spec.params = {packF16x2(c_lo, c_hi), 0u, 0u, 0u};
        spec.input_dwords.resize(128);
        spec.output_dword_count = 128;

        // All multiples of 0.5 in [-3.0, 4.0] => every intermediate & final op is exact in binary16!
        constexpr float kExactVals[] = {0.5f, 1.0f, 1.5f, 2.0f, -3.0f, 4.0f, -0.5f, -1.5f, -2.0f, -1.0f};
        constexpr size_t kNumVals = std::size(kExactVals);

        std::vector<uint32_t> expected(128);
        for (uint32_t i = 0; i < 32; ++i)
        {
            const float a0 = kExactVals[i % kNumVals];
            const float a1 = kExactVals[(i * 3u + 1u) % kNumVals];
            const float b0 = kExactVals[(i * 5u + 2u) % kNumVals];
            const float b1 = kExactVals[(i * 7u + 3u) % kNumVals];

            spec.input_dwords[i] = f32ToU32(a0);
            spec.input_dwords[i + 32] = f32ToU32(a1);
            spec.input_dwords[i + 64] = f32ToU32(b0);
            spec.input_dwords[i + 96] = f32ToU32(b1);

            const float add0 = a0 + b0;
            const float add1 = a1 + b1;
            const float mul0 = add0 * b0;
            const float mul1 = add1 * b1;
            const float fma0 = std::fmaf(mul0, a0, c_lo);
            const float fma1 = std::fmaf(mul1, a1, c_hi);

            expected[i] = packF16x2(a0, a1);
            expected[i + 32] = packF16x2(add0, add1);
            expected[i + 64] = packF16x2(mul0, mul1);
            expected[i + 96] = packF16x2(fma0, fma1);
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 10: LDS ds_write_b32 + s_barrier + ds_read_b32 reversal (Wave32, lds_bytes=256)
    //   lds[tid * 4] = in[tid]; barrier(); out[tid] = lds[(31 - tid) * 4];
    bool testLdsDsReadWriteBarrier(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "lds_ds_read_write_barrier";
        spec.lds_bytes = 256u;
        spec.compile_opts.lds_bytes = 256u;
        spec.gfx10_code = {
            0x34020082u,             // v_lshlrev_b32_e32  v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword  v2, v1, s[0:1]
            0xBF8C3F70u,             // s_waitcnt vmcnt(0)
            0xD8340000u, 0x00000201u, // ds_write_b32       v1, v2
            0xBF8CC07Fu,             // s_waitcnt lgkmcnt(0)
            0xBF8A0000u,             // s_barrier
            0x4C06009Fu,             // v_sub_nc_u32_e32   v3, 31, v0
            0x34080682u,             // v_lshlrev_b32_e32  v4, 2, v3
            0xD8D80000u, 0x05000004u, // ds_read_b32        v5, v4
            0xBF8CC07Fu,             // s_waitcnt lgkmcnt(0)
            0xDC708000u, 0x00020501u, // global_store_dword v1, v5, s[2:3]
            0xBF810000u,             // s_endpgm
        };
        spec.input_dwords.resize(32);
        spec.output_dword_count = 32;

        for (uint32_t i = 0; i < 32; ++i)
        {
            spec.input_dwords[i] = 0x51500000u | (i * 0x101u + 0x2Au);
        }
        std::vector<uint32_t> expected(32);
        for (uint32_t i = 0; i < 32; ++i)
        {
            expected[i] = spec.input_dwords[31u - i];
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // LDS accesses past the allocation: a returning atomic and a read give 0, the atomic and the write change
    // nothing the read could see. Every lane hits the same dwords, so a translation that parks them in shared
    // spare slots returns what the other lanes left there.
    bool testLdsOutOfRange(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "lds_out_of_range";
        spec.lds_bytes = 256u;
        spec.compile_opts.lds_bytes = 256u;
        spec.gfx10_code = {
            0x34020082u,                          // v_lshlrev_b32_e32 v1, 2, v0
            // The TIR variant's runner binds the output second, so the input must be used.
            0xDC308000u, 0x09000001u,             // global_load_dword v9, v1, s[0:1]
            0xBF8C3F70u,                          // s_waitcnt vmcnt(0)
            0x4A0402FFu, 0x00010000u,             // v_add_nc_u32_e32 v2, 0x10000, v1
            0x4A0A0081u,                          // v_add_nc_u32_e32 v5, 1, v0
            0xD8800000u, 0x03000502u,             // ds_add_rtn_u32 v3, v2, v5
            0xD8340004u, 0x00000502u,             // ds_write_b32 v2, v5 offset:4
            0xD8D80008u, 0x04000002u,             // ds_read_b32 v4, v2 offset:8
            0xBF8CC07Fu,                          // s_waitcnt lgkmcnt(0)
            0xDC708000u, 0x00020301u,             // global_store_dword v1, v3, s[2:3]
            0xDC708080u, 0x00020401u,             // global_store_dword v1, v4, s[2:3] offset:128
            0xBF810000u,                          // s_endpgm
        };
        spec.output_dword_count = 64;
        const std::vector<uint32_t> expected(64, 0u);
        bool ok = verifyCase(spec, expected, preferred_vk);
        ok &= verifyOne(tirVariant(spec, false), expected, preferred_vk, true);
        return ok;
    }

    // v_cndmask_b32 takes the float input modifiers as sign-bit operations on either source (the compiler's
    // conditional negate and abs), NaNs and integers included.
    bool testCndmaskModifiers(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "cndmask_modifiers";
        spec.gfx10_code = {
            0x34020082u,                          // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u,             // global_load_dword v2, v1, s[0:1]
            0x7D880090u,                          // v_cmp_gt_u32_e32 vcc_lo, 16, v0
            0xBF8C3F70u,                          // s_waitcnt vmcnt(0)
            0xD5010003u, 0x41AA0502u,             // v_cndmask_b32_e64 v3, v2, -v2, vcc_lo
            0xD5010104u, 0x21AA0502u,             // v_cndmask_b32_e64 v4, -|v2|, v2, vcc_lo
            0xD5010105u, 0x41A80902u,             // v_cndmask_b32_e64 v5, |v2|, -s4, vcc_lo
            0xDC708000u, 0x00020301u,             // global_store_dword v1, v3, s[2:3]
            0xDC708080u, 0x00020401u,             // global_store_dword v1, v4, s[2:3] offset:128
            0xDC708100u, 0x00020501u,             // global_store_dword v1, v5, s[2:3] offset:256
            0xBF810000u,                          // s_endpgm
        };
        const uint32_t kIn[8] = {0x3F800000u, 0xBF800000u, 0x00000000u, 0x80000000u,
                                 0x7FC00001u, 0xFFC00000u, 0x00000005u, 0x7F800000u};
        spec.input_dwords.resize(32);
        for (uint32_t i = 0; i < 32; ++i) spec.input_dwords[i] = kIn[i % 8u] ^ (i < 8u ? 0u : (i << 8));
        spec.params = {0x40490FDBu, 0u, 0u, 0u};
        spec.output_dword_count = 96;
        std::vector<uint32_t> expected(96);
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t v = spec.input_dwords[i];
            const bool vcc = i < 16u;
            expected[i] = vcc ? (v ^ 0x80000000u) : v;
            expected[32 + i] = vcc ? v : (v | 0x80000000u);
            expected[64 + i] = vcc ? (spec.params[0] ^ 0x80000000u) : (v & 0x7FFFFFFFu);
        }
        bool ok = verifyCase(spec, expected, preferred_vk);
        ok &= verifyOne(tirVariant(spec, false), expected, preferred_vk, true);
        return ok;
    }

    // VOP3P operand selection: inline float constants, neg_lo / neg_hi, op_sel / op_sel_hi.
    // Every value and result is exact in f16.
    bool testVop3pOperands(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "vop3p_operands";
        spec.gfx10_code = {
            0x34020082u,                          // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u,             // global_load_dword v2, v1, s[0:1]
            0xBF8C3F70u,                          // s_waitcnt vmcnt(0)
            0xCC0E4003u, 0x1BCDE902u,             // v_pk_fma_f16 v3, v2, 2.0, -1.0
            0xCC0F4204u, 0x5A020502u,             // v_pk_add_f16 v4, v2, v2 neg_lo:[0,1] neg_hi:[0,1]
            0xCC0F4005u, 0x1A01E102u,             // v_pk_add_f16 v5, v2, 0.5
            0xCC0F4006u, 0x0A01E502u,             // v_pk_add_f16 v6, v2, 1.0 op_sel_hi:[1,0]
            0xCC0F4007u, 0x5A020502u,             // v_pk_add_f16 v7, v2, v2 neg_lo:[0,1]
            0xCC105008u, 0x0A000902u,             // v_pk_mul_f16 v8, v2, s4 op_sel:[0,1] op_sel_hi:[1,0]
            0xDC708000u, 0x00020301u,             // global_store_dword v1, v3, s[2:3]
            0xDC708080u, 0x00020401u,             // global_store_dword v1, v4, s[2:3] offset:128
            0xDC708100u, 0x00020501u,             // global_store_dword v1, v5, s[2:3] offset:256
            0xDC708180u, 0x00020601u,             // global_store_dword v1, v6, s[2:3] offset:384
            0xDC708200u, 0x00020701u,             // global_store_dword v1, v7, s[2:3] offset:512
            0xDC708280u, 0x00020801u,             // global_store_dword v1, v8, s[2:3] offset:640
            0xBF810000u,                          // s_endpgm
        };
        const float kX[8] = {1.5f, -3.0f, 0.25f, 2.0f, -0.5f, 4.0f, 0.75f, -1.25f};
        spec.input_dwords.resize(32);
        std::vector<std::pair<float, float>> x(32);
        for (uint32_t i = 0; i < 32; ++i)
        {
            x[i] = {kX[i % 8u], kX[(i / 4u) % 8u]};
            spec.input_dwords[i] = packF16x2(x[i].first, x[i].second);
        }
        spec.params = {packF16x2(2.0f, 0.5f), 0u, 0u, 0u};
        spec.output_dword_count = 192;
        std::vector<uint32_t> expected(192);
        for (uint32_t i = 0; i < 32; ++i)
        {
            const auto [lo, hi] = x[i];
            // An inline constant is the f16 value in the low half and 0 in the high one (op_sel_hi picks 0).
            expected[i] = packF16x2(2.0f * lo - 1.0f, 0.0f);
            expected[32 + i] = packF16x2(0.0f, 0.0f);
            expected[64 + i] = packF16x2(lo + 0.5f, hi);
            expected[96 + i] = packF16x2(lo + 1.0f, hi + 1.0f);
            expected[128 + i] = packF16x2(0.0f, hi + hi);
            expected[160 + i] = packF16x2(lo * 0.5f, hi * 2.0f);
        }
        bool ok = verifyCase(spec, expected, preferred_vk);
        ok &= verifyOne(tirVariant(spec, false), expected, preferred_vk, true);
        return ok;
    }

    // Input modifiers together with DPP and SDWA: the permuted or selected source takes neg / abs.
    bool testDppSdwaModifiers(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "dpp_sdwa_modifiers";
        spec.gfx10_code = {
            0x34020082u,                          // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u,             // global_load_dword v2, v1, s[0:1]
            0x7D880090u,                          // v_cmp_gt_u32_e32 vcc_lo, 16, v0
            0xBF8C3F70u,                          // s_waitcnt vmcnt(0)
            0x060604FAu, 0xFF90B102u,             // v_add_f32_dpp v3, -v2, |v2| quad_perm:[1,0,3,2]
            0x020804FAu, 0xFF40B102u,             // v_cndmask_b32_dpp v4, v2, -v2, vcc_lo quad_perm:[1,0,3,2]
            0x020A04F9u, 0x26150602u,             // v_cndmask_b32_sdwa v5, -v2, |v2|, vcc_lo src0_sel:WORD_1
            0x100C04F9u, 0x26160502u,             // v_mul_f32_sdwa v6, -v2, |v2| dst_sel:WORD_1 dst_unused:UNUSED_PAD
            0xDC708000u, 0x00020301u,             // global_store_dword v1, v3, s[2:3]
            0xDC708080u, 0x00020401u,             // global_store_dword v1, v4, s[2:3] offset:128
            0xDC708100u, 0x00020501u,             // global_store_dword v1, v5, s[2:3] offset:256
            0xDC708180u, 0x00020601u,             // global_store_dword v1, v6, s[2:3] offset:384
            0xBF810000u,                          // s_endpgm
        };
        const float kX[8] = {1.5f, -3.0f, 0.25f, 2.0f, -0.5f, 4.0f, 0.75f, -1.25f};
        spec.input_dwords.resize(32);
        for (uint32_t i = 0; i < 32; ++i) spec.input_dwords[i] = f32ToU32(kX[(i * 3u) % 8u] * static_cast<float>(1u + i / 8u));
        spec.output_dword_count = 128;
        std::vector<uint32_t> expected(128);
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t v = spec.input_dwords[i];
            const uint32_t p = spec.input_dwords[i ^ 1u];
            const bool vcc = i < 16u;
            expected[i] = f32ToU32(-u32ToF32(p) + std::fabs(u32ToF32(v)));
            expected[32 + i] = vcc ? (v ^ 0x80000000u) : p;
            expected[64 + i] = vcc ? (v & 0x7FFFFFFFu) : ((v >> 16) ^ 0x80000000u);
            expected[96 + i] = (f32ToU32(-u32ToF32(v) * std::fabs(u32ToF32(v))) & 0xFFFFu) << 16;
        }
        bool ok = verifyCase(spec, expected, preferred_vk);
        ok &= verifyOne(tirVariant(spec, false), expected, preferred_vk, true);
        return ok;
    }

    // Bit field extracts at the edges: v_bfe width is S2[4:0] (32 is 0), a field reaching past bit 31 is the shifted
    // source (sign-extended from bit 31 for the signed forms), and s_bfe takes widths up to 127.
    bool testBfeEdges(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "bfe_edges";
        spec.gfx10_code = {
            0x34020082u,                          // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u,             // global_load_dword v2, v1, s[0:1]
            0x16060087u,                          // v_mul_u32_u24_e32 v3, 7, v0
            0x3606069Fu,                          // v_and_b32_e32 v3, 31, v3
            0x1608008Du,                          // v_mul_u32_u24_e32 v4, 13, v0
            0x4A080883u,                          // v_add_nc_u32_e32 v4, 3, v4
            0x360808BFu,                          // v_and_b32_e32 v4, 63, v4
            0x9406FF04u, 0x00180010u,             // s_bfe_i32 s6, s4, 0x180010
            0x9387FF04u, 0x00400004u,             // s_bfe_u32 s7, s4, 0x400004
            0xBF8C3F70u,                          // s_waitcnt vmcnt(0)
            0xD5480005u, 0x04120702u,             // v_bfe_u32 v5, v2, v3, v4
            0xD5490006u, 0x04120702u,             // v_bfe_i32 v6, v2, v3, v4
            0x7E0E0206u,                          // v_mov_b32_e32 v7, s6
            0x7E100207u,                          // v_mov_b32_e32 v8, s7
            0xDC708000u, 0x00020501u,             // global_store_dword v1, v5, s[2:3]
            0xDC708080u, 0x00020601u,             // global_store_dword v1, v6, s[2:3] offset:128
            0xDC708100u, 0x00020701u,             // global_store_dword v1, v7, s[2:3] offset:256
            0xDC708180u, 0x00020801u,             // global_store_dword v1, v8, s[2:3] offset:384
            0xBF810000u,                          // s_endpgm
        };
        spec.input_dwords.resize(32);
        for (uint32_t i = 0; i < 32; ++i) spec.input_dwords[i] = (i & 1u) ? 0x80000000u | (i * 0x01234567u) : 0x7654321Fu ^ (i << 20);
        spec.params = {0x80001234u, 0u, 0u, 0u};
        spec.output_dword_count = 128;
        auto bfe = [](uint32_t x, uint32_t off, uint32_t w, bool sgn) -> uint32_t {
            if (w == 0u) return 0u;
            if (off + w >= 32u) return sgn ? static_cast<uint32_t>(static_cast<int32_t>(x) >> off) : x >> off;
            const uint32_t f = (x >> off) & ((1u << w) - 1u);
            return sgn ? static_cast<uint32_t>(static_cast<int32_t>(f << (32u - w)) >> (32u - w)) : f;
        };
        std::vector<uint32_t> expected(128);
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t off = (i * 7u) & 31u;
            const uint32_t w = (i * 13u + 3u) & 31u;
            expected[i] = bfe(spec.input_dwords[i], off, w, false);
            expected[32 + i] = bfe(spec.input_dwords[i], off, w, true);
            expected[64 + i] = bfe(spec.params[0], 16u, 24u, true);
            expected[96 + i] = bfe(spec.params[0], 4u, 64u, false);
        }
        bool ok = verifyCase(spec, expected, preferred_vk);
        ok &= verifyOne(tirVariant(spec, false), expected, preferred_vk, true);
        return ok;
    }

    // v_perm_b32 selectors 8-11 (the top bit of bytes 1, 3, 5, 7 of {S0, S1}), 12 (0x00), 13+ (0xFF) and bytes.
    bool testPermSelectors(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "perm_selectors";
        spec.gfx10_code = {
            0x34020082u,                          // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u,             // global_load_dword v2, v1, s[0:1]
            0xBF8C3F70u,                          // s_waitcnt vmcnt(0)
            0xD7440003u, 0x03FC0902u, 0x0B0A0908u, // v_perm_b32 v3, v2, s4, 0x0b0a0908
            0xD7440004u, 0x03FC0902u, 0x0D0C0603u, // v_perm_b32 v4, v2, s4, 0x0d0c0603
            0xDC708000u, 0x00020301u,             // global_store_dword v1, v3, s[2:3]
            0xDC708080u, 0x00020401u,             // global_store_dword v1, v4, s[2:3] offset:128
            0xBF810000u,                          // s_endpgm
        };
        spec.input_dwords.resize(32);
        for (uint32_t i = 0; i < 32; ++i) spec.input_dwords[i] = ((i & 1u) << 31) | ((i & 2u) << 14) | (i * 0x00110101u);
        spec.params = {0x12348765u, 0u, 0u, 0u};
        spec.output_dword_count = 64;
        auto perm = [](uint32_t s0, uint32_t s1, uint32_t sel) {
            const uint64_t in = (static_cast<uint64_t>(s0) << 32) | s1;
            uint32_t d = 0;
            for (uint32_t k = 0; k < 4u; ++k)
            {
                const uint32_t c = (sel >> (8u * k)) & 0xFFu;
                uint32_t b = 0xFFu;
                if (c < 8u) b = static_cast<uint32_t>(in >> (8u * c)) & 0xFFu;
                else if (c < 12u) b = ((in >> (8u * (2u * (c - 8u) + 1u) + 7u)) & 1u) ? 0xFFu : 0u;
                else if (c == 12u) b = 0u;
                d |= b << (8u * k);
            }
            return d;
        };
        std::vector<uint32_t> expected(64);
        for (uint32_t i = 0; i < 32; ++i)
        {
            expected[i] = perm(spec.input_dwords[i], spec.params[0], 0x0B0A0908u);
            expected[32 + i] = perm(spec.input_dwords[i], spec.params[0], 0x0D0C0603u);
        }
        bool ok = verifyCase(spec, expected, preferred_vk);
        ok &= verifyOne(tirVariant(spec, false), expected, preferred_vk, true);
        return ok;
    }

    // s_lshl{1..4}_add_u32 set SCC when (S0 << N) + S1 overflows 32 bits, through the shift or through the add.
    bool testLshlAddScc(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "lshl_add_scc";
        spec.gfx10_code = {
            0x34020082u,                          // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x09000001u,             // global_load_dword v9, v1, s[0:1] (see lds_out_of_range)
            0xBF8C3F70u,                          // s_waitcnt vmcnt(0)
            0x97900504u,                          // s_lshl2_add_u32 s16, s4, s5
            0x85118081u,                          // s_cselect_b32 s17, 1, 0
            0x98120405u,                          // s_lshl3_add_u32 s18, s5, s4
            0x85138081u,                          // s_cselect_b32 s19, 1, 0
            0x97140404u,                          // s_lshl1_add_u32 s20, s4, s4
            0x85158081u,                          // s_cselect_b32 s21, 1, 0
            0x7E040210u,                          // v_mov_b32_e32 v2, s16
            0x7E060211u,                          // v_mov_b32_e32 v3, s17
            0x7E080212u,                          // v_mov_b32_e32 v4, s18
            0x7E0A0213u,                          // v_mov_b32_e32 v5, s19
            0x7E0C0214u,                          // v_mov_b32_e32 v6, s20
            0x7E0E0215u,                          // v_mov_b32_e32 v7, s21
            0xDC708000u, 0x00020201u,             // global_store_dword v1, v2, s[2:3]
            0xDC708080u, 0x00020301u,             // global_store_dword v1, v3, s[2:3] offset:128
            0xDC708100u, 0x00020401u,             // global_store_dword v1, v4, s[2:3] offset:256
            0xDC708180u, 0x00020501u,             // global_store_dword v1, v5, s[2:3] offset:384
            0xDC708200u, 0x00020601u,             // global_store_dword v1, v6, s[2:3] offset:512
            0xDC708280u, 0x00020701u,             // global_store_dword v1, v7, s[2:3] offset:640
            0xBF810000u,                          // s_endpgm
        };
        spec.input_dwords.assign(32, 0u);
        const uint32_t s4 = 0x30000001u;
        const uint32_t s5 = 0xF0000000u;
        spec.params = {s4, s5, 0u, 0u};
        spec.output_dword_count = 192;
        auto lshl_add = [](uint32_t a, uint32_t b, uint32_t n) { return (static_cast<uint64_t>(a) << n) + b; };
        const uint64_t r[3] = {lshl_add(s4, s5, 2u), lshl_add(s5, s4, 3u), lshl_add(s4, s4, 1u)};
        std::vector<uint32_t> expected(192);
        for (uint32_t i = 0; i < 32; ++i)
        {
            for (uint32_t k = 0; k < 3u; ++k)
            {
                expected[64u * k + i] = static_cast<uint32_t>(r[k]);
                expected[64u * k + 32u + i] = r[k] >= 0x100000000ull ? 1u : 0u;
            }
        }
        bool ok = verifyCase(spec, expected, preferred_vk);
        ok &= verifyOne(tirVariant(spec, false), expected, preferred_vk, true);
        return ok;
    }

    // A raw V# the program builds from s[0:1] (NUM_RECORDS 40 bytes, OOB_SELECT 3): dwordx2/x4 loads and stores
    // range-check each dword, so a load straddling the end returns its leading dwords and zeros, and a store writes
    // its leading dwords only.
    bool testRuntimeVsharpPerDword(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "runtime_vsharp_per_dword";
        spec.gfx10_code = {
            0x34020082u,                          // v_lshlrev_b32_e32 v1, 2, v0
            0x340E0084u,                          // v_lshlrev_b32_e32 v7, 4, v0
            0x340C0083u,                          // v_lshlrev_b32_e32 v6, 3, v0
            0xBE880300u,                          // s_mov_b32 s8, s0
            0xBE890301u,                          // s_mov_b32 s9, s1
            0xB00A0028u,                          // s_movk_i32 s10, 0x28
            0xBE8B03FFu, 0x31014FACu,             // s_mov_b32 s11, 0x31014fac
            0xE0381000u, 0x80020201u,             // buffer_load_dwordx4 v[2:5], v1, s[8:11], 0 offen
            0xE0341004u, 0x80020801u,             // buffer_load_dwordx2 v[8:9], v1, s[8:11], 0 offen offset:4
            0xBF8C3F70u,                          // s_waitcnt vmcnt(0)
            0xDC788000u, 0x00020207u,             // global_store_dwordx4 v7, v[2:5], s[2:3]
            0xDC748200u, 0x00020806u,             // global_store_dwordx2 v6, v[8:9], s[2:3] offset:512
            0x800CFF02u, 0x00000400u,             // s_add_u32 s12, s2, 0x400
            0x820D8003u,                          // s_addc_u32 s13, s3, 0
            0xB00E0058u,                          // s_movk_i32 s14, 0x58
            0xBE8F03FFu, 0x31014FACu,             // s_mov_b32 s15, 0x31014fac
            0xE0781000u, 0x80030207u,             // buffer_store_dwordx4 v[2:5], v7, s[12:15], 0 offen
            0xBF810000u,                          // s_endpgm
        };
        // FSSM with the buffer addresses as root constants: the V# base has no known binding, so the access goes
        // through the address table with the V#'s own bounds.
        namespace sh = ame::shader;
        auto entry = [](uint32_t type, uint8_t dword, uint32_t count, uint8_t slot) {
            sh::RootLayoutEntry e{};
            e.root_type = type;
            e.first_user_data_dword = dword;
            e.user_sgprs = count;
            e.root_slot = slot;
            return e;
        };
        spec.root_layout = {entry(sh::root_entry::constants, 0, 4, 0), entry(sh::root_entry::constants, 4, 4, 1)};
        spec.input_dwords.resize(64);
        for (uint32_t i = 0; i < 64; ++i) spec.input_dwords[i] = 0x51ED2700u + i * 0x01010101u;
        spec.output_dword_count = 384;
        std::vector<uint32_t> expected(384);
        auto at = [&](uint32_t byte) { return byte + 4u <= 40u ? spec.input_dwords[byte / 4u] : 0u; };
        // The x4 store through a V# of 88 bytes at output byte 1024: lane 5 writes its first two dwords only.
        for (uint32_t lane = 0; lane < 32; ++lane)
        {
            for (uint32_t k = 0; k < 4u; ++k)
            {
                if (lane * 16u + 4u * k + 4u <= 88u) expected[256u + lane * 4u + k] = at(lane * 4u + 4u * k);
            }
        }
        for (uint32_t lane = 0; lane < 32; ++lane)
        {
            for (uint32_t k = 0; k < 4u; ++k) expected[lane * 4u + k] = at(lane * 4u + 4u * k);
            for (uint32_t k = 0; k < 2u; ++k) expected[128u + lane * 2u + k] = at(lane * 4u + 4u + 4u * k);
        }
        bool ok = verifyCase(spec, expected, preferred_vk);
        ok &= verifyOne(tirVariant(spec, false), expected, preferred_vk, true);
        return ok;
    }

    // D16 format loads write only the 16-bit halves they load: d16_x and the odd last channel of d16_xyz keep the
    // high half of the VGPR, d16_hi_x keeps the low half.
    bool testD16FormatHalves(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "d16_format_halves";
        spec.gfx10_code = {
            0x340C0082u,                          // v_lshlrev_b32_e32 v6, 2, v0
            0x7E0402FFu, 0xDEADBEEFu,             // v_mov_b32_e32 v2, 0xdeadbeef
            0x7E0602FFu, 0xDEADBEEFu,             // v_mov_b32_e32 v3, 0xdeadbeef
            0x7E0802FFu, 0xDEADBEEFu,             // v_mov_b32_e32 v4, 0xdeadbeef
            0x7E0A02FFu, 0xDEADBEEFu,             // v_mov_b32_e32 v5, 0xdeadbeef
            0xBE880300u,                          // s_mov_b32 s8, s0
            0x8809FF01u, 0x00100000u,             // s_or_b32 s9, s1, 0x100000 (stride 16)
            0xB00A0020u,                          // s_movk_i32 s10, 0x20
            0xBE8B03FFu, 0x3004DFACu,             // s_mov_b32 s11, 0x3004dfac (32_32_32_32_FLOAT)
            0xE2002000u, 0x80020200u,             // buffer_load_format_d16_x v2, v0, s[8:11], 0 idxen
            0xE2082000u, 0x80020300u,             // buffer_load_format_d16_xyz v[3:4], v0, s[8:11], 0 idxen
            0xE0982000u, 0x80020500u,             // buffer_load_format_d16_hi_x v5, v0, s[8:11], 0 idxen
            0xBF8C3F70u,                          // s_waitcnt vmcnt(0)
            0xDC708000u, 0x00020206u,             // global_store_dword v6, v2, s[2:3]
            0xDC708080u, 0x00020306u,             // global_store_dword v6, v3, s[2:3] offset:128
            0xDC708100u, 0x00020406u,             // global_store_dword v6, v4, s[2:3] offset:256
            0xDC708180u, 0x00020506u,             // global_store_dword v6, v5, s[2:3] offset:384
            0xBF810000u,                          // s_endpgm
        };
        const float kX[8] = {1.5f, -3.0f, 0.25f, 2.0f, -0.5f, 4.0f, 0.75f, -1.25f};
        spec.input_dwords.resize(128);
        for (uint32_t i = 0; i < 128; ++i) spec.input_dwords[i] = f32ToU32(kX[i % 8u] * static_cast<float>(1u + i / 8u));
        spec.output_dword_count = 128;
        std::vector<uint32_t> expected(128);
        for (uint32_t i = 0; i < 32; ++i)
        {
            auto h = [&](uint32_t c) { return packF16x2(u32ToF32(spec.input_dwords[4u * i + c]), 0.0f); };
            expected[i] = 0xDEAD0000u | h(0);
            expected[32 + i] = (h(1) << 16) | h(0);
            expected[64 + i] = 0xDEAD0000u | h(2);
            expected[96 + i] = (h(0) << 16) | 0xBEEFu;
        }
        bool ok = verifyCase(spec, expected, preferred_vk);
        ok &= verifyOne(tirVariant(spec, false), expected, preferred_vk, true);
        return ok;
    }

    // src_vccz / src_execz as SALU operands: whether the whole mask is zero, the same in every lane.
    bool testMaskZeroOperands(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "mask_zero_operands";
        spec.gfx10_code = {
            0x34020082u,                          // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x09000001u,             // global_load_dword v9, v1, s[0:1] (see lds_out_of_range)
            0xBF8C3F70u,                          // s_waitcnt vmcnt(0)
            0x7D880090u,                          // v_cmp_gt_u32_e32 vcc_lo, 16, v0
            0xBE8603FBu,                          // s_mov_b32 s6, src_vccz
            0x7D8200FFu, 0x00000064u,             // v_cmp_lt_u32_e32 vcc_lo, 0x64, v0
            0xBE8703FBu,                          // s_mov_b32 s7, src_vccz
            0xBE8803FCu,                          // s_mov_b32 s8, src_execz
            0x7E040206u,                          // v_mov_b32_e32 v2, s6
            0x7E060207u,                          // v_mov_b32_e32 v3, s7
            0x7E080208u,                          // v_mov_b32_e32 v4, s8
            0xDC708000u, 0x00020201u,             // global_store_dword v1, v2, s[2:3]
            0xDC708080u, 0x00020301u,             // global_store_dword v1, v3, s[2:3] offset:128
            0xDC708100u, 0x00020401u,             // global_store_dword v1, v4, s[2:3] offset:256
            0xBF810000u,                          // s_endpgm
        };
        spec.input_dwords.assign(32, 0u);
        spec.output_dword_count = 96;
        std::vector<uint32_t> expected(96, 0u);
        for (uint32_t i = 0; i < 32; ++i) expected[32 + i] = 1u;
        bool ok = verifyCase(spec, expected, preferred_vk);
        ok &= verifyOne(tirVariant(spec, false), expected, preferred_vk, true);
        ok &= verifyOne(tirVariant(spec, true), expected, preferred_vk, true);
        return ok;
    }

    // Test 11: Wave64 64-bit EXEC masking + v_mbcnt_lo/hi lane index (Wave64, workgroup_size={64,1,1})
    //   lane = v_mbcnt_hi(-1, v_mbcnt_lo(-1, 0)) == tid (0..63)
    //   tid < param0:  out[tid] = (in[tid] + param1) + lane
    //   tid >= param0: out[tid] = (in[tid] ^ param2) + lane
    // Verified with: llvm-mc -triple=amdgcn -mcpu=gfx1036 -mattr=+wavefrontsize64 -show-encoding
    bool testWave64ExecAndMbcnt(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "wave64_exec_and_mbcnt";
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {64u, 1u, 1u};
        spec.gfx10_code = {
            0xD7650006u, 0x000100C1u, // v_mbcnt_lo_u32_b32 v6, -1, 0
            0xD7660006u, 0x00020CC1u, // v_mbcnt_hi_u32_b32 v6, -1, v6
            0x34020082u,             // v_lshlrev_b32_e32  v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword  v2, v1, s[0:1]
            0xBF8C3F70u,             // s_waitcnt vmcnt(0)
            0xD4C1006Au, 0x00000900u, // v_cmp_lt_u32_e64   vcc, v0, s4
            0xBE8C246Au,             // s_and_saveexec_b64 s[12:13], vcc
            0x4A060405u,             // v_add_nc_u32_e32   v3, s5, v2
            0x4A060D03u,             // v_add_nc_u32_e32   v3, v3, v6
            0x89FE0C7Eu,             // s_xor_b64          exec, exec, s[12:13]
            0x3A060406u,             // v_xor_b32_e32      v3, s6, v2
            0x4A060D03u,             // v_add_nc_u32_e32   v3, v3, v6
            0xBEFE040Cu,             // s_mov_b64          exec, s[12:13]
            0xDC708000u, 0x00020301u, // global_store_dword v1, v3, s[2:3]
            0xBF810000u,             // s_endpgm
        };
        // Split at lane 37 so both low (0..31) and high (32..63) halves of 64-bit EXEC diverge.
        spec.params = {37u, 0x00100000u, 0xA5A50000u, 0u};
        spec.input_dwords.resize(64);
        spec.output_dword_count = 64;

        std::vector<uint32_t> expected(64);
        for (uint32_t i = 0; i < 64; ++i)
        {
            const uint32_t x = 0x20000000u + i * 0x00010101u;
            spec.input_dwords[i] = x;
            expected[i] = (i < spec.params[0]) ? ((x + spec.params[1]) + i) : ((x ^ spec.params[2]) + i);
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 12: SMEM s_load_dwordx4 from s[0:1] + inline GFX10.3 V# descriptor in s[12:15] + s_buffer_load_dword
    // Verified with: llvm-mc -triple=amdgcn -mcpu=gfx1036 -mattr=+wavefrontsize32 -show-encoding
    bool testSmemSLoadAndSBufferLoad(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "smem_s_load_and_s_buffer_load";
        spec.sgpr_count = 32u;
        spec.gfx10_code = {
            0xF4080400u, 0xFA000000u, // s_load_dwordx4 s[16:19], s[0:1], 0x0
            0xBE8C0300u,              // s_mov_b32 s12, s0
            0x870DFF01u, 0x0000FFFFu, // s_and_b32 s13, s1, 0xffff
            0xBE8E03FFu, 0x00000100u, // s_mov_b32 s14, 0x100 (NUM_RECORDS = 256 bytes)
            0xBE8F03FFu, 0x31014000u, // s_mov_b32 s15, 0x31014000 (GFX10.3 SQ_BUF_RSRC_WORD3)
            0xF4200506u, 0x08000000u, // s_buffer_load_dword s20, s[12:15], s4
            0xF4200546u, 0xFA000040u, // s_buffer_load_dword s21, s[12:15], 0x40
            0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
            0x80161110u,              // s_add_u32 s22, s16, s17
            0x89161216u,              // s_xor_b32 s22, s22, s18
            0x80161316u,              // s_add_u32 s22, s22, s19
            0x80161416u,              // s_add_u32 s22, s22, s20
            0x89161516u,              // s_xor_b32 s22, s22, s21
            0x34020082u,              // v_lshlrev_b32_e32 v1, 2, v0
            0x4A040016u,              // v_add_nc_u32_e32 v2, s22, v0
            0xDC708000u, 0x00020201u, // global_store_dword v1, v2, s[2:3]
            0xBF810000u,              // s_endpgm
        };
        spec.params = {0x20u, 0u, 0u, 0u}; // byte offset 0x20 => dword 8
        spec.input_dwords.resize(64);
        spec.output_dword_count = 32;

        for (uint32_t i = 0; i < 64; ++i)
        {
            spec.input_dwords[i] = 0x10000000u + i * 0x01020305u;
        }
        const uint32_t s16 = spec.input_dwords[0];
        const uint32_t s17 = spec.input_dwords[1];
        const uint32_t s18 = spec.input_dwords[2];
        const uint32_t s19 = spec.input_dwords[3];
        const uint32_t s20 = spec.input_dwords[spec.params[0] / 4u];
        const uint32_t s21 = spec.input_dwords[0x40u / 4u];
        const uint32_t s22 = ((((s16 + s17) ^ s18) + s19) + s20) ^ s21;

        std::vector<uint32_t> expected(32);
        for (uint32_t tid = 0; tid < 32; ++tid)
        {
            expected[tid] = s22 + tid;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 13: MUBUF buffer_load_dword + ALU + buffer_store_dword via inline GFX10.3 V# descriptors
    // Verified with: llvm-mc -triple=amdgcn -mcpu=gfx1036 -mattr=+wavefrontsize32 -show-encoding
    bool testMubufBufferLoadStore(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "mubuf_buffer_load_store";
        spec.sgpr_count = 32u;
        spec.gfx10_code = {
            0xBE8C0300u,              // s_mov_b32 s12, s0
            0x870DFF01u, 0x0000FFFFu, // s_and_b32 s13, s1, 0xffff
            0xBE8E03FFu, 0x00000100u, // s_mov_b32 s14, 0x100 (NUM_RECORDS = 256 bytes)
            0xBE8F03FFu, 0x31014000u, // s_mov_b32 s15, 0x31014000 (GFX10.3 SQ_BUF_RSRC_WORD3)
            0xBE900302u,              // s_mov_b32 s16, s2
            0x8711FF03u, 0x0000FFFFu, // s_and_b32 s17, s3, 0xffff
            0xBE9203FFu, 0x00000100u, // s_mov_b32 s18, 0x100 (NUM_RECORDS = 256 bytes)
            0xBE9303FFu, 0x31014000u, // s_mov_b32 s19, 0x31014000 (GFX10.3 SQ_BUF_RSRC_WORD3)
            0x34020082u,              // v_lshlrev_b32_e32 v1, 2, v0
            0xE0301000u, 0x80030201u, // buffer_load_dword v2, v1, s[12:15], 0 offen
            0xE0301080u, 0x80030301u, // buffer_load_dword v3, v1, s[12:15], 0 offen offset:128
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0x4A080702u,              // v_add_nc_u32_e32 v4, v2, v3
            0x4A080804u,              // v_add_nc_u32_e32 v4, s4, v4
            0x3A080805u,              // v_xor_b32_e32 v4, s5, v4
            0xE0701000u, 0x80040401u, // buffer_store_dword v4, v1, s[16:19], 0 offen
            0xBF810000u,              // s_endpgm
        };
        spec.params = {0x00123456u, 0xA5A55A5Au, 0u, 0u};
        spec.input_dwords.resize(64);
        spec.output_dword_count = 32;

        std::vector<uint32_t> expected(32);
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t a = 0x30000000u | (i * 0x111u + 7u);
            const uint32_t b = 0x40000000u | ((31u - i) * 0x223u + 19u);
            spec.input_dwords[i] = a;
            spec.input_dwords[i + 32] = b;
            expected[i] = ((a + b) + spec.params[0]) ^ spec.params[1];
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Cross-lane, typed-buffer and waterfall cases
    // Encodings below: llvm-mc -triple=amdgcn -mcpu=gfx1030 -mattr=+wavefrontsize32|64 -show-encoding

    uint32_t hashInput(uint32_t i) noexcept
    {
        return (i * 0x9E3779B9u) ^ 0x5A5A0F0Fu;
    }

    constexpr uint32_t kDead = 0xDEAD0000u;

    bool laneOn(uint64_t mask, uint32_t lane) noexcept
    {
        return ((mask >> lane) & 1u) != 0u;
    }

    // RDNA2 DPP/permlane source fetch: invalid (out of range, or inactive without FI) lanes read 0 when
    // bound_ctrl is set and are left unwritten otherwise.
    void laneFetchRef(std::vector<uint32_t>& dst, const std::vector<uint32_t>& src, uint64_t exec, uint32_t lane,
                        uint32_t src_lane, bool in_range, bool fi, bool bc, bool write_mask = true,
                        uint32_t add = 0u)
    {
        if (!laneOn(exec, lane) || !write_mask)
        {
            return;
        }
        const bool valid = in_range && (fi || laneOn(exec, src_lane));
        if (!valid && !bc)
        {
            return;
        }
        dst[lane] = (valid ? src[src_lane] : 0u) + add;
    }

    // Test 14: DPP16 (row_shr/row_shl/quad_perm/row_ror/row_mirror/row_share, bound_ctrl, fetch-inactive,
    // row/bank masks) and DPP8 under a partial EXEC mask.
    bool testDpp16Dpp8Exec(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "dpp16_dpp8_exec";
        spec.gfx10_code = {
            0x34020082u,                 // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u,    // global_load_dword v2, v1, s[0:1]
            0xBF8C3F70u,                 // s_waitcnt vmcnt(0)
            0x7E0602FFu, 0xDEAD0000u,    // v_mov_b32_e32 v3, 0xdead0000
            0x7E0802FFu, 0xDEAD0000u,    // v_mov_b32_e32 v4, 0xdead0000
            0x7E0A02FFu, 0xDEAD0000u,    // v_mov_b32_e32 v5, 0xdead0000
            0x7E0C02FFu, 0xDEAD0000u,    // v_mov_b32_e32 v6, 0xdead0000
            0x7E0E02FFu, 0xDEAD0000u,    // v_mov_b32_e32 v7, 0xdead0000
            0x7E1002FFu, 0xDEAD0000u,    // v_mov_b32_e32 v8, 0xdead0000
            0x7E1202FFu, 0xDEAD0000u,    // v_mov_b32_e32 v9, 0xdead0000
            0x7E1402FFu, 0xDEAD0000u,    // v_mov_b32_e32 v10, 0xdead0000
            0xBEFE03FFu, 0xB5F7EDDFu,    // s_mov_b32 exec_lo, 0xb5f7eddf
            0x7E0602FAu, 0xFF011102u,    // v_mov_b32_dpp v3, v2 row_shr:1 row_mask:0xf bank_mask:0xf
            0x7E0802FAu, 0xFF090302u,    // v_mov_b32_dpp v4, v2 row_shl:3 row_mask:0xf bank_mask:0xf bound_ctrl:1
            0x4A0A04FAu, 0xF5001B02u,    // v_add_nc_u32_dpp v5, v2, v2 quad_perm:[3,2,1,0] row_mask:0xf bank_mask:0x5
            0x7E0C02FAu, 0xFF052502u,    // v_mov_b32_dpp v6, v2 row_ror:5 row_mask:0xf bank_mask:0xf fi:1
            0x7E0E02FAu, 0xFF094002u,    // v_mov_b32_dpp v7, v2 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1
            0x7E1002FAu, 0xFF0D1202u,    // v_mov_b32_dpp v8, v2 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1 fi:1
            0x7E1202FAu, 0xAF015702u,    // v_mov_b32_dpp v9, v2 row_share:7 row_mask:0xa bank_mask:0xf
            0x7E1402E9u, 0x05397702u,    // v_mov_b32_dpp v10, v2 dpp8:[7,6,5,4,3,2,1,0]
            0xBEFE03C1u,                 // s_mov_b32 exec_lo, -1
            0xDC708000u, 0x00020301u,    // global_store_dword v1, v3, s[2:3]
            0xDC708080u, 0x00020401u,    // global_store_dword v1, v4, s[2:3] offset:128
            0xDC708100u, 0x00020501u,    // global_store_dword v1, v5, s[2:3] offset:256
            0xDC708180u, 0x00020601u,    // global_store_dword v1, v6, s[2:3] offset:384
            0xDC708200u, 0x00020701u,    // global_store_dword v1, v7, s[2:3] offset:512
            0xDC708280u, 0x00020801u,    // global_store_dword v1, v8, s[2:3] offset:640
            0xDC708300u, 0x00020901u,    // global_store_dword v1, v9, s[2:3] offset:768
            0xDC708380u, 0x00020A01u,    // global_store_dword v1, v10, s[2:3] offset:896
            0xBF810000u,                 // s_endpgm
        };
        spec.input_dwords.resize(32);
        spec.output_dword_count = 256;
        for (uint32_t i = 0; i < 32; ++i)
        {
            spec.input_dwords[i] = hashInput(i);
        }
        const uint64_t exec = 0xB5F7EDDFu;
        const std::vector<uint32_t>& v2 = spec.input_dwords;
        std::vector<std::vector<uint32_t>> r(8, std::vector<uint32_t>(32, kDead));
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t row = i & ~15u;
            const uint32_t n = i & 15u;
            laneFetchRef(r[0], v2, exec, i, i - 1u, n >= 1u, false, false);
            laneFetchRef(r[1], v2, exec, i, i + 3u, n < 13u, false, true);
            const uint32_t qsel = (0x1Bu >> (2u * (i & 3u))) & 3u; // quad_perm:[3,2,1,0]
            laneFetchRef(r[2], v2, exec, i, (i & ~3u) | qsel, true, false, false, (0x5u >> ((i >> 2) & 3u)) & 1u,
                           v2[i]);
            laneFetchRef(r[3], v2, exec, i, row | ((n - 5u) & 15u), true, true, false);
            laneFetchRef(r[4], v2, exec, i, row | (15u - n), true, false, true);
            laneFetchRef(r[5], v2, exec, i, i - 2u, n >= 2u, true, true);
            laneFetchRef(r[6], v2, exec, i, row | 7u, true, false, false, (0xAu >> (i >> 4)) & 1u);
            laneFetchRef(r[7], v2, exec, i, (i & ~7u) | (7u - (i & 7u)), true, false, true); // DPP8
        }
        std::vector<uint32_t> expected;
        for (const auto& row : r)
        {
            expected.insert(expected.end(), row.begin(), row.end());
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 15: ds_swizzle (quad + bitmask), ds_bpermute, ds_permute, v_permlane16/x16, v_readfirstlane,
    // v_readlane and v_writelane under a partial EXEC mask (Wave32).
    bool testLanePermuteWave32(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "lane_permute_wave32";
        spec.gfx10_code = {
            0x34020082u,                 // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u,    // global_load_dword v2, v1, s[0:1]
            0xBF8C3F70u,                 // s_waitcnt vmcnt(0)
            0x7E0602FFu, 0xDEAD0000u,    // v_mov_b32_e32 v3, 0xdead0000
            0x7E0802FFu, 0xDEAD0000u,    // v_mov_b32_e32 v4, 0xdead0000
            0x7E0A02FFu, 0xDEAD0000u,    // v_mov_b32_e32 v5, 0xdead0000
            0x7E0C02FFu, 0xDEAD0000u,    // v_mov_b32_e32 v6, 0xdead0000
            0x7E0E02FFu, 0xDEAD0000u,    // v_mov_b32_e32 v7, 0xdead0000
            0x7E1002FFu, 0xDEAD0000u,    // v_mov_b32_e32 v8, 0xdead0000
            0x7E1202FFu, 0xDEAD0000u,    // v_mov_b32_e32 v9, 0xdead0000
            0x7E1402FFu, 0xDEAD0000u,    // v_mov_b32_e32 v10, 0xdead0000
            0x16160087u,                 // v_mul_u32_u24_e32 v11, 7, v0
            0x4A161683u,                 // v_add_nc_u32_e32 v11, 3, v11
            0x34161682u,                 // v_lshlrev_b32_e32 v11, 2, v11
            0xBE9403FFu, 0x87654321u,    // s_mov_b32 s20, 0x87654321
            0xBE9503FFu, 0x0FEDCBA9u,    // s_mov_b32 s21, 0xfedcba9
            0xBEFE03FFu, 0xB5F7EDDCu,    // s_mov_b32 exec_lo, 0xb5f7eddc
            0xD8D48027u, 0x03000002u,    // ds_swizzle_b32 v3, v2 offset:swizzle(QUAD_PERM,3,1,2,0)
            0xD8D40906u, 0x04000002u,    // ds_swizzle_b32 v4, v2 offset:swizzle(BITMASK_PERM,"01pi0")
            0xDACC0000u, 0x0500020Bu,    // ds_bpermute_b32 v5, v11, v2
            0xDAC80000u, 0x0600020Bu,    // ds_permute_b32 v6, v11, v2
            0xBF8CC07Fu,                 // s_waitcnt lgkmcnt(0)
            0xD7770007u, 0x00542902u,    // v_permlane16_b32 v7, v2, s20, s21
            0xD7780808u, 0x00542902u,    // v_permlanex16_b32 v8, v2, s20, s21 op_sel:[1,0]
            0x7E2C0502u,                 // v_readfirstlane_b32 s22, v2
            0xD7600017u, 0x00012302u,    // v_readlane_b32 s23, v2, 17
            0x7E120216u,                 // v_mov_b32_e32 v9, s22
            0x4A121217u,                 // v_add_nc_u32_e32 v9, s23, v9
            0xD761000Au, 0x00010A16u,    // v_writelane_b32 v10, s22, 5
            0xD761000Au, 0x00010017u,    // v_writelane_b32 v10, s23, 0
            0xBEFE03C1u,                 // s_mov_b32 exec_lo, -1
            0xDC708000u, 0x00020301u,    // global_store_dword v1, v3, s[2:3]
            0xDC708080u, 0x00020401u,    // global_store_dword v1, v4, s[2:3] offset:128
            0xDC708100u, 0x00020501u,    // global_store_dword v1, v5, s[2:3] offset:256
            0xDC708180u, 0x00020601u,    // global_store_dword v1, v6, s[2:3] offset:384
            0xDC708200u, 0x00020701u,    // global_store_dword v1, v7, s[2:3] offset:512
            0xDC708280u, 0x00020801u,    // global_store_dword v1, v8, s[2:3] offset:640
            0xDC708300u, 0x00020901u,    // global_store_dword v1, v9, s[2:3] offset:768
            0xDC708380u, 0x00020A01u,    // global_store_dword v1, v10, s[2:3] offset:896
            0xBF810000u,                 // s_endpgm
        };
        spec.input_dwords.resize(32);
        spec.output_dword_count = 256;
        for (uint32_t i = 0; i < 32; ++i)
        {
            spec.input_dwords[i] = hashInput(i);
        }
        const uint64_t exec = 0xB5F7EDDCu;
        const uint64_t lanesel = (static_cast<uint64_t>(0x0FEDCBA9u) << 32) | 0x87654321u;
        const std::vector<uint32_t>& v2 = spec.input_dwords;
        std::vector<std::vector<uint32_t>> r(8, std::vector<uint32_t>(32, kDead));
        uint32_t first = 0;
        while (first < 32 && !laneOn(exec, first))
        {
            ++first;
        }
        const uint32_t s22 = v2[first];
        const uint32_t s23 = v2[17];
        std::vector<uint32_t> permute_tmp(32, 0u);
        for (uint32_t i = 0; i < 32; ++i)
        {
            if (laneOn(exec, i))
            {
                permute_tmp[(7u * i + 3u) & 31u] = v2[i];
            }
        }
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t quad_sel = (0x27u >> (2u * (i & 3u))) & 3u; // swizzle(QUAD_PERM,3,1,2,0)
            laneFetchRef(r[0], v2, exec, i, (i & ~3u) | quad_sel, true, false, true);
            laneFetchRef(r[1], v2, exec, i, ((i & 0x06u) | 0x08u) ^ 0x02u, true, false, true); // "01pi0"
            laneFetchRef(r[2], v2, exec, i, (7u * i + 3u) & 31u, true, false, true);
            if (laneOn(exec, i))
            {
                r[3][i] = permute_tmp[i];
            }
            const uint32_t sel = static_cast<uint32_t>((lanesel >> (4u * (i & 15u))) & 15u);
            laneFetchRef(r[4], v2, exec, i, (i & 16u) | sel, true, false, false);
            laneFetchRef(r[5], v2, exec, i, ((i & 16u) ^ 16u) | sel, true, true, false);
            if (laneOn(exec, i))
            {
                r[6][i] = s22 + s23;
            }
        }
        r[7][5] = s22;
        r[7][0] = s23;
        std::vector<uint32_t> expected;
        for (const auto& row : r)
        {
            expected.insert(expected.end(), row.begin(), row.end());
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 16: Wave64 cross-lane + full-mask SALU: ds_bpermute (half-local in wave64), v_permlanex16,
    // DPP row_mask, readfirstlane/readlane, s_wqm/s_bcnt1/s_ff1/s_lshl/s_lshr_b64, v_mbcnt, s_andn2_wrexec_b64.
    bool testWave64LaneAndMaskOps(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "wave64_lane_and_mask_ops";
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {64u, 1u, 1u};
        spec.sgpr_count = 48u;
        spec.gfx10_code = {
            0x34020082u,                 // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u,    // global_load_dword v2, v1, s[0:1]
            0xBF8C3F70u,                 // s_waitcnt vmcnt(0)
            0x7E0602FFu, 0xDEAD0000u,    // v_mov_b32_e32 v3, 0xdead0000
            0x7E0802FFu, 0xDEAD0000u,    // v_mov_b32_e32 v4, 0xdead0000
            0x7E0A02FFu, 0xDEAD0000u,    // v_mov_b32_e32 v5, 0xdead0000
            0x7E0C02FFu, 0xDEAD0000u,    // v_mov_b32_e32 v6, 0xdead0000
            0x7E0E02FFu, 0xDEAD0000u,    // v_mov_b32_e32 v7, 0xdead0000
            0x7E1402FFu, 0xDEAD0000u,    // v_mov_b32_e32 v10, 0xdead0000
            0x161600A5u,                 // v_mul_u32_u24_e32 v11, 37, v0
            0x4A161685u,                 // v_add_nc_u32_e32 v11, 5, v11
            0x34161682u,                 // v_lshlrev_b32_e32 v11, 2, v11
            0xBE9403FFu, 0x87654321u,    // s_mov_b32 s20, 0x87654321
            0xBE9503FFu, 0x0FEDCBA9u,    // s_mov_b32 s21, 0xfedcba9
            0xBE9803FFu, 0xB5F7EDDCu,    // s_mov_b32 s24, 0xb5f7eddc
            0xBE9903FFu, 0x7EDCB5F3u,    // s_mov_b32 s25, 0x7edcb5f3
            0xBEFE0418u,                 // s_mov_b64 exec, s[24:25]
            0xDACC0000u, 0x0300020Bu,    // ds_bpermute_b32 v3, v11, v2
            0xBF8CC07Fu,                 // s_waitcnt lgkmcnt(0)
            0xD7780004u, 0x00542902u,    // v_permlanex16_b32 v4, v2, s20, s21
            0x7E0A02FAu, 0x9F011302u,    // v_mov_b32_dpp v5, v2 row_shr:3 row_mask:0x9 bank_mask:0xf
            0x7E2C0502u,                 // v_readfirstlane_b32 s22, v2
            0xD7600017u, 0x00015B02u,    // v_readlane_b32 s23, v2, 45
            0xD5250006u, 0x00002E16u,    // v_add_nc_u32_e64 v6, s22, s23
            0xBE9A0A18u,                 // s_wqm_b64 s[26:27], s[24:25]
            0xBE9C101Au,                 // s_bcnt1_i32_b64 s28, s[26:27]
            0xBE9D141Au,                 // s_ff1_i32_b64 s29, s[26:27]
            0x8F9E8718u,                 // s_lshl_b64 s[30:31], s[24:25], 7
            0x90A0A518u,                 // s_lshr_b64 s[32:33], s[24:25], 37
            0xBEFE04C1u,                 // s_mov_b64 exec, -1
            0x7E0E021Cu,                 // v_mov_b32_e32 v7, s28
            0x4A0E0E1Du,                 // v_add_nc_u32_e32 v7, s29, v7
            0x3A0E0E1Au,                 // v_xor_b32_e32 v7, s26, v7
            0x3A0E0E1Bu,                 // v_xor_b32_e32 v7, s27, v7
            0x3A0E0E1Eu,                 // v_xor_b32_e32 v7, s30, v7
            0x3A0E0E1Fu,                 // v_xor_b32_e32 v7, s31, v7
            0x3A0E0E20u,                 // v_xor_b32_e32 v7, s32, v7
            0x3A0E0E21u,                 // v_xor_b32_e32 v7, s33, v7
            0xD7650008u, 0x00010018u,    // v_mbcnt_lo_u32_b32 v8, s24, 0
            0xD7660008u, 0x00021019u,    // v_mbcnt_hi_u32_b32 v8, s25, v8
            0x7D8800A8u,                 // v_cmp_gt_u32_e32 vcc, 40, v0
            0x7E120215u,                 // v_mov_b32_e32 v9, s21
            0x02121214u,                 // v_cndmask_b32_e32 v9, s20, v9, vcc
            0xBEFE0418u,                 // s_mov_b64 exec, s[24:25]
            0xBEA23A6Au,                 // s_andn2_wrexec_b64 s[34:35], vcc
            0x7E140222u,                 // v_mov_b32_e32 v10, s34
            0x4A141423u,                 // v_add_nc_u32_e32 v10, s35, v10
            0xBEFE04C1u,                 // s_mov_b64 exec, -1
            0xDC708000u, 0x00020301u,    // global_store_dword v1, v3, s[2:3]
            0xDC708100u, 0x00020401u,    // global_store_dword v1, v4, s[2:3] offset:256
            0xDC708200u, 0x00020501u,    // global_store_dword v1, v5, s[2:3] offset:512
            0xDC708300u, 0x00020601u,    // global_store_dword v1, v6, s[2:3] offset:768
            0xDC708400u, 0x00020701u,    // global_store_dword v1, v7, s[2:3] offset:1024
            0xDC708500u, 0x00020801u,    // global_store_dword v1, v8, s[2:3] offset:1280
            0xDC708600u, 0x00020901u,    // global_store_dword v1, v9, s[2:3] offset:1536
            0xDC708700u, 0x00020A01u,    // global_store_dword v1, v10, s[2:3] offset:1792
            0xBF810000u,                 // s_endpgm
        };
        spec.input_dwords.resize(64);
        spec.output_dword_count = 512;
        for (uint32_t i = 0; i < 64; ++i)
        {
            spec.input_dwords[i] = hashInput(i);
        }
        const uint64_t exec = (static_cast<uint64_t>(0x7EDCB5F3u) << 32) | 0xB5F7EDDCu;
        const uint64_t lanesel = (static_cast<uint64_t>(0x0FEDCBA9u) << 32) | 0x87654321u;
        const std::vector<uint32_t>& v2 = spec.input_dwords;
        std::vector<std::vector<uint32_t>> r(8, std::vector<uint32_t>(64, kDead));

        uint64_t wqm = 0;
        for (uint32_t q = 0; q < 64; q += 4)
        {
            if (((exec >> q) & 0xFu) != 0u)
            {
                wqm |= 0xFull << q;
            }
        }
        const uint32_t s28 = static_cast<uint32_t>(std::popcount(wqm));
        const uint32_t s29 = static_cast<uint32_t>(std::countr_zero(wqm));
        const uint64_t shl = exec << 7;
        const uint64_t shr = exec >> 37;
        const uint32_t v7 = (s28 + s29) ^ static_cast<uint32_t>(wqm) ^ static_cast<uint32_t>(wqm >> 32) ^
                            static_cast<uint32_t>(shl) ^ static_cast<uint32_t>(shl >> 32) ^
                            static_cast<uint32_t>(shr) ^ static_cast<uint32_t>(shr >> 32);
        const uint32_t s22 = v2[static_cast<uint32_t>(std::countr_zero(exec))];
        const uint32_t s23 = v2[45];
        uint64_t vcc = 0;
        for (uint32_t i = 0; i < 40; ++i)
        {
            vcc |= 1ull << i;
        }
        const uint64_t wrexec = vcc & ~exec;

        for (uint32_t i = 0; i < 64; ++i)
        {
            laneFetchRef(r[0], v2, exec, i, (i & 32u) | ((37u * i + 5u) & 31u), true, false, true);
            const uint32_t sel = static_cast<uint32_t>((lanesel >> (4u * (i & 15u))) & 15u);
            laneFetchRef(r[1], v2, exec, i, ((i & ~15u) ^ 16u) | sel, true, false, false);
            laneFetchRef(r[2], v2, exec, i, i - 3u, (i & 15u) >= 3u, false, false, (0x9u >> (i >> 4)) & 1u);
            if (laneOn(exec, i))
            {
                r[3][i] = s22 + s23;
            }
            r[4][i] = v7;
            r[5][i] = static_cast<uint32_t>(std::popcount(exec & ((1ull << i) - 1ull)));
            r[6][i] = (i < 40u) ? 0x0FEDCBA9u : 0x87654321u;
            if (laneOn(wrexec, i))
            {
                r[7][i] = static_cast<uint32_t>(wrexec) + static_cast<uint32_t>(wrexec >> 32);
            }
        }
        std::vector<uint32_t> expected;
        for (const auto& row : r)
        {
            expected.insert(expected.end(), row.begin(), row.end());
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Wave64 32-bit half-mask writes (exec_lo / exec_hi via s_mov_b32, s_not_b32, s_and_saveexec_b32) plus
    // 32-bit SGPR mask pair updates: mirrors XboxBvhBuilder's 64-lane inclusive prefix sum.
    bool testWave64HalfMaskPrefixSum(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "wave64_half_mask_prefix_sum";
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {64u, 1u, 1u};
        spec.sgpr_count = 48u;
        spec.gfx10_code = {
            0x34020082u,              // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword v2, v1, s[0:1]
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            // Intra-row 16-lane inclusive scan via DPP16 row_shr:{1,2,4,8}
            0x4A0404FAu, 0xFF011102u, // v_add_nc_u32_dpp v2, v2, v2 row_shr:1 row_mask:0xf bank_mask:0xf
            0x4A0404FAu, 0xFF011202u, // v_add_nc_u32_dpp v2, v2, v2 row_shr:2 row_mask:0xf bank_mask:0xf
            0x4A0404FAu, 0xFF011402u, // v_add_nc_u32_dpp v2, v2, v2 row_shr:4 row_mask:0xf bank_mask:0xf
            0x4A0404FAu, 0xFF011802u, // v_add_nc_u32_dpp v2, v2, v2 row_shr:8 row_mask:0xf bank_mask:0xf
            // Cross-16-lane scan within each 32-lane half using 32-bit exec_lo / exec_hi writes
            0xBE9403C1u,              // s_mov_b32 s20, -1 (0xffffffff -> all nibbles select lane 15)
            0xBEFE03FFu, 0xFFFF0000u, // s_mov_b32 exec_lo, 0xffff0000
            0xBEFF03FFu, 0xFFFF0000u, // s_mov_b32 exec_hi, 0xffff0000
            0xD7780803u, 0x00502902u, // v_permlanex16_b32 v3, v2, s20, s20 fi:1
            0x4A040503u,              // v_add_nc_u32_e32 v2, v3, v2
            // Cross-32-lane scan: broadcast lane 31 to lanes 32..63 via exec_lo=0, exec_hi=-1
            0xBEFE0380u,              // s_mov_b32 exec_lo, 0
            0xBEFF03C1u,              // s_mov_b32 exec_hi, -1
            0xD7600015u, 0x00013F02u, // v_readlane_b32 s21, v2, 31
            0x4A040415u,              // v_add_nc_u32_e32 v2, s21, v2
            0xBEFE03C1u,              // s_mov_b32 exec_lo, -1
            // 32-bit SGPR mask pair refresh + s_not_b32 exec_hi + s_and_saveexec_b32 (must preserve exec_hi)
            0xBE9803FFu, 0xA5A55A5Au, // s_mov_b32 s24, 0xa5a55a5a
            0xBE9903FFu, 0x3C3CC3C3u, // s_mov_b32 s25, 0x3c3cc3c3
            0x7E0802FFu, 0x11111111u, // v_mov_b32_e32 v4, 0x11111111
            0x7E0A02FFu, 0x22222222u, // v_mov_b32_e32 v5, 0x22222222
            0xD5010006u, 0x00620B04u, // v_cndmask_b32_e64 v6, v4, v5, s[24:25]
            0x7E0E02FFu, 0xDEAD0000u, // v_mov_b32_e32 v7, 0xdead0000
            0xBEFF0719u,              // s_not_b32 exec_hi, s25
            0xBE9A3C18u,              // s_and_saveexec_b32 s26, s24
            0x7E0E02FFu, 0xCAFEBABEu, // v_mov_b32_e32 v7, 0xcafebabe
            0xBEFE04C1u,              // s_mov_b64 exec, -1
            0x7E10021Au,              // v_mov_b32_e32 v8, s26
            0xDC708000u, 0x00020201u, // global_store_dword v1, v2, s[2:3]
            0xDC708100u, 0x00020601u, // global_store_dword v1, v6, s[2:3] offset:256
            0xDC708200u, 0x00020701u, // global_store_dword v1, v7, s[2:3] offset:512
            0xDC708300u, 0x00020801u, // global_store_dword v1, v8, s[2:3] offset:768
            0xBF810000u,              // s_endpgm
        };
        spec.input_dwords.resize(64);
        spec.output_dword_count = 256;
        for (uint32_t i = 0; i < 64; ++i)
        {
            spec.input_dwords[i] = (i * 3u + 1u) & 0x3Fu;
        }
        std::vector<uint32_t> expected(256, 0u);
        uint32_t running = 0u;
        const uint64_t pair_mask = (static_cast<uint64_t>(0x3C3CC3C3u) << 32) | 0xA5A55A5Au;
        const uint64_t half_exec = (static_cast<uint64_t>(~0x3C3CC3C3u) << 32) | 0xA5A55A5Au;
        for (uint32_t i = 0; i < 64; ++i)
        {
            running += spec.input_dwords[i];
            expected[i] = running;
            expected[64 + i] = laneOn(pair_mask, i) ? 0x22222222u : 0x11111111u;
            expected[128 + i] = laneOn(half_exec, i) ? 0xCAFEBABEu : 0xDEAD0000u;
            expected[192 + i] = 0xFFFFFFFFu;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Wave64 sweep masks: empty, full and lone halves, lanes around 31/32, alternating and random.
    std::vector<uint64_t> wave64SweepMasks(size_t count)
    {
        std::vector<uint64_t> masks = {
            0ull,
            ~0ull,
            0x00000000FFFFFFFFull,
            0xFFFFFFFF00000000ull,
            1ull << 31,
            1ull << 32,
            (1ull << 31) | (1ull << 32),
            1ull,
            1ull << 63,
            0x5555555555555555ull,
            0xAAAAAAAAAAAAAAAAull,
            0x0000FFFFFFFF0000ull,
            0xFFFF00000000FFFFull,
            0x8000000000000001ull,
            0x7FFFFFFFFFFFFFFEull,
            0xF0F0F0F00F0F0F0Full,
        };
        uint64_t s = 0x9E3779B97F4A7C15ull;
        while (masks.size() < count)
        {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // Mix dense, sparse and half-empty masks.
            uint64_t m = s;
            switch (masks.size() % 4u)
            {
            case 1: m &= s >> 3; break;
            case 2: m |= s << 5; break;
            case 3: m &= (masks.size() & 8u) ? 0xFFFFFFFF00000000ull : 0x00000000FFFFFFFFull; break;
            default: break;
            }
            masks.push_back(m);
        }
        return masks;
    }

    // Test 16b: wave64 cross-lane points over 64 workgroups, each with its own EXEC mask and lane data.
    // `permlanex16`: v6 from v_permlanex16_b32 instead of ds_permute_b32 (which TIR does not take).
    bool testWave64CrossLaneSweep(std::string_view preferred_vk, bool permlanex16)
    {
        constexpr uint32_t kGroups = 64u;
        constexpr uint32_t kSlots = 9u; // dwords per lane and workgroup: v3..v10, v12
        DispatchSpec spec{};
        spec.name = permlanex16 ? "wave64_cross_lane_sweep_permlanex16" : "wave64_cross_lane_sweep";
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {64u, 1u, 1u};
        spec.grid_size = {kGroups, 1u, 1u};
        spec.sgpr_count = 32u;
        spec.params = {0x80000000u, 0u, 0u, 0u};
        spec.gfx10_code = {
            0x8F098308u,                  // [  0] s_lshl_b32 s9, s8, 3
            0xF4040280u, 0x12000000u,     // [  1] s_load_dwordx2 s[10:11], s[0:1], s9
            0x8F0C8608u,                  // [  3] s_lshl_b32 s12, s8, 6
            0x4A02000Cu,                  // [  4] v_add_nc_u32_e32 v1, s12, v0
            0x34020282u,                  // [  5] v_lshlrev_b32_e32 v1, 2, v1
            0x4A1A02FFu, 0x00000200u,     // [  6] v_add_nc_u32_e32 v13, 0x200, v1
            0xDC308000u, 0x0200000Du,     // [  8] global_load_dword v2, v13, s[0:1]
            0x930DFF08u, 0x00000900u,     // [ 10] s_mul_i32 s13, s8, 0x900
            0x341C0082u,                  // [ 12] v_lshlrev_b32_e32 v14, 2, v0
            0x4A1C1C0Du,                  // [ 13] v_add_nc_u32_e32 v14, s13, v14
            0x4A1E1CFFu, 0x00000800u,     // [ 14] v_add_nc_u32_e32 v15, 0x800, v14
            0x7E0602FFu, 0xDEAD0000u,     // [ 16] v_mov_b32_e32 v3, 0xdead0000
            0x7E0802FFu, 0xDEAD0000u,     // [ 18] v_mov_b32_e32 v4, 0xdead0000
            0x7E0A02FFu, 0xDEAD0000u,     // [ 20] v_mov_b32_e32 v5, 0xdead0000
            0x7E0C02FFu, 0xDEAD0000u,     // [ 22] v_mov_b32_e32 v6, 0xdead0000
            0x7E0E02FFu, 0xDEAD0000u,     // [ 24] v_mov_b32_e32 v7, 0xdead0000
            0x7E1002FFu, 0xDEAD0000u,     // [ 26] v_mov_b32_e32 v8, 0xdead0000
            0x7E1202FFu, 0xDEAD0000u,     // [ 28] v_mov_b32_e32 v9, 0xdead0000
            0x7E1402FFu, 0xDEAD0000u,     // [ 30] v_mov_b32_e32 v10, 0xdead0000
            0x4A160008u,                  // [ 32] v_add_nc_u32_e32 v11, s8, v0
            0x34161682u,                  // [ 33] v_lshlrev_b32_e32 v11, 2, v11
            0x8915AA08u,                  // [ 34] s_xor_b32 s21, s8, 42
            0x8715BF15u,                  // [ 35] s_and_b32 s21, s21, 63
            0xBF8C0070u,                  // [ 36] s_waitcnt vmcnt(0) lgkmcnt(0)
            0xD760000Eu, 0x00001102u,     // [ 37] v_readlane_b32 s14, v2, s8
            0x7E06020Eu,                  // [ 39] v_mov_b32_e32 v3, s14
            0xBEFE040Au,                  // [ 40] s_mov_b64 exec, s[10:11]
            0x7E1E0502u,                  // [ 41] v_readfirstlane_b32 s15, v2
            0x7E08020Fu,                  // [ 42] v_mov_b32_e32 v4, s15
            0xDACC0000u, 0x0500020Bu,     // [ 43] ds_bpermute_b32 v5, v11, v2
            0xDAC80000u, 0x0600020Bu,     // [ 45] ds_permute_b32 v6, v11, v2
            0xBF8CC07Fu,                  // [ 47] s_waitcnt lgkmcnt(0)
            0xD4C10010u, 0x00000902u,     // [ 48] v_cmp_lt_u32_e64 s[16:17], v2, s4
            0xBE921010u,                  // [ 50] s_bcnt1_i32_b64 s18, s[16:17]
            0xBE931410u,                  // [ 51] s_ff1_i32_b64 s19, s[16:17]
            0xBE94107Eu,                  // [ 52] s_bcnt1_i32_b64 s20, exec
            0xD7650007u, 0x00010010u,     // [ 53] v_mbcnt_lo_u32_b32 v7, s16, 0
            0xD7660007u, 0x00020E11u,     // [ 55] v_mbcnt_hi_u32_b32 v7, s17, v7
            0xD7610008u, 0x00002A12u,     // [ 57] v_writelane_b32 v8, s18, s21
            0xD5010009u, 0x00410280u,     // [ 59] v_cndmask_b32_e64 v9, 0, 1, s[16:17]
            0xBE962410u,                  // [ 61] s_and_saveexec_b64 s[22:23], s[16:17]
            0xBF880001u,                  // [ 62] s_cbranch_execz 1
            0x4A140012u,                  // [ 63] v_add_nc_u32_e32 v10, s18, v0
            0xBEFE0416u,                  // [ 64] s_mov_b64 exec, s[22:23]
            0xBEFE04C1u,                  // [ 65] s_mov_b64 exec, -1
            0x7E180212u,                  // [ 66] v_mov_b32_e32 v12, s18
            0x34181888u,                  // [ 67] v_lshlrev_b32_e32 v12, 8, v12
            0x3A181813u,                  // [ 68] v_xor_b32_e32 v12, s19, v12
            0x34181888u,                  // [ 69] v_lshlrev_b32_e32 v12, 8, v12
            0x3A181814u,                  // [ 70] v_xor_b32_e32 v12, s20, v12
            0x3A181810u,                  // [ 71] v_xor_b32_e32 v12, s16, v12
            0x3A181811u,                  // [ 72] v_xor_b32_e32 v12, s17, v12
            0xDC708000u, 0x0002030Eu,     // [ 73] global_store_dword v14, v3, s[2:3]
            0xDC708100u, 0x0002040Eu,     // [ 75] global_store_dword v14, v4, s[2:3] offset:256
            0xDC708200u, 0x0002050Eu,     // [ 77] global_store_dword v14, v5, s[2:3] offset:512
            0xDC708300u, 0x0002060Eu,     // [ 79] global_store_dword v14, v6, s[2:3] offset:768
            0xDC708400u, 0x0002070Eu,     // [ 81] global_store_dword v14, v7, s[2:3] offset:1024
            0xDC708500u, 0x0002080Eu,     // [ 83] global_store_dword v14, v8, s[2:3] offset:1280
            0xDC708600u, 0x0002090Eu,     // [ 85] global_store_dword v14, v9, s[2:3] offset:1536
            0xDC708700u, 0x00020A0Eu,     // [ 87] global_store_dword v14, v10, s[2:3] offset:1792
            0xDC708000u, 0x00020C0Fu,     // [ 89] global_store_dword v15, v12, s[2:3]
            0xBF810000u,                  // [ 91] s_endpgm
        };
        if (permlanex16)
        {
            spec.gfx10_code[45] = 0xD7780006u; // v_permlanex16_b32 v6, v2, s21, s9
            spec.gfx10_code[46] = 0x00242B02u;
        }
        const auto masks = wave64SweepMasks(kGroups);
        spec.input_dwords.resize(128u + kGroups * 64u);
        for (uint32_t g = 0; g < kGroups; ++g)
        {
            spec.input_dwords[2u * g] = static_cast<uint32_t>(masks[g]);
            spec.input_dwords[2u * g + 1u] = static_cast<uint32_t>(masks[g] >> 32);
        }
        for (uint32_t i = 0; i < kGroups * 64u; ++i)
        {
            spec.input_dwords[128u + i] = hashInput(i);
        }
        spec.output_dword_count = kGroups * kSlots * 64u;

        std::vector<uint32_t> expected(spec.output_dword_count, kDead);
        for (uint32_t g = 0; g < kGroups; ++g)
        {
            const uint64_t exec = masks[g];
            const uint32_t* d = &spec.input_dwords[128u + g * 64u];
            auto out = [&](uint32_t slot, uint32_t lane) -> uint32_t& {
                return expected[(g * kSlots + slot) * 64u + lane];
            };
            uint64_t ballot = 0;
            for (uint32_t i = 0; i < 64u; ++i)
            {
                if (laneOn(exec, i) && d[i] < spec.params[0])
                {
                    ballot |= 1ull << i;
                }
            }
            const uint32_t s18 = static_cast<uint32_t>(std::popcount(ballot));
            const uint32_t s19 = ballot != 0u ? static_cast<uint32_t>(std::countr_zero(ballot)) : 0xFFFFFFFFu;
            const uint32_t s20 = static_cast<uint32_t>(std::popcount(exec));
            const uint32_t first = exec != 0u ? static_cast<uint32_t>(std::countr_zero(exec)) : 0u;
            auto target = [&](uint32_t j) { return (j & 32u) | ((j + g) & 31u); };
            for (uint32_t i = 0; i < 64u; ++i)
            {
                out(0, i) = d[g];
                if (laneOn(exec, i))
                {
                    out(1, i) = d[first];
                    const uint32_t src = target(i);
                    out(2, i) = laneOn(exec, src) ? d[src] : 0u;
                    if (permlanex16)
                    {
                        // Lane i reads the lane of the other 16-lane row of its half that nibble i & 15 of
                        // {s9, s21} selects; an inactive source leaves v6 as it was (no FI, no BOUND_CTRL).
                        const uint64_t sel = (static_cast<uint64_t>(g << 3) << 32) | ((g ^ 42u) & 63u);
                        const uint32_t from =
                            (i & 32u) | ((i & 16u) ^ 16u) | static_cast<uint32_t>((sel >> (4u * (i & 15u))) & 15u);
                        if (laneOn(exec, from)) out(3, i) = d[from];
                    }
                    else
                    {
                        uint32_t pushed = 0u;
                        for (uint32_t j = i & 32u; j < (i & 32u) + 32u; ++j)
                        {
                            if (laneOn(exec, j) && target(j) == i)
                            {
                                pushed = d[j];
                            }
                        }
                        out(3, i) = pushed;
                    }
                    out(4, i) = static_cast<uint32_t>(std::popcount(ballot & ((1ull << i) - 1ull)));
                    out(6, i) = laneOn(ballot, i) ? 1u : 0u;
                    if (laneOn(ballot, i))
                    {
                        out(7, i) = s18 + i;
                    }
                }
                out(8, i) = ((((s18 << 8) ^ s19) << 8) ^ s20) ^ static_cast<uint32_t>(ballot) ^
                            static_cast<uint32_t>(ballot >> 32);
            }
            out(5, (g ^ 42u) & 63u) = s18;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 16b2: a per-lane loop (trip count d & 7) over 64 workgroups with their own EXEC masks, whose iterations
    // observe the wave: the active lane count, the first active lane and its value, the prefix count, an upper
    // lane's value, and a branch on whether any lane has fewer than 3 trips left. The wave runs until its last lane
    // is done. `lanes`: the workgroup size, the lanes of the wave launched (EXEC never holds the others).
    // `wave32`: the same over the low 32 lanes of the masks as a wave32 (lanes at most 32).
    bool testWave64LoopSweep(std::string_view preferred_vk, uint32_t lanes, bool wave32 = false)
    {
        constexpr uint32_t kGroups = 64u;
        const uint32_t wave = wave32 ? 32u : 64u;
        const uint32_t probe = lanes - 17u; // the lane v_readlane_b32 reads
        DispatchSpec spec{};
        const std::string base = wave32 ? "wave32_loop_sweep" : "wave64_loop_sweep";
        spec.name = lanes == wave ? base : base + "_" + std::to_string(lanes) + "lanes";
        spec.compile_opts.wave32 = wave32;
        spec.compile_opts.workgroup_size = {lanes, 1u, 1u};
        spec.grid_size = {kGroups, 1u, 1u};
        spec.sgpr_count = 32u;
        spec.gfx10_code = {
            0x8F098308u,              // [  0] s_lshl_b32 s9, s8, 3
            wave32 ? 0xF4000280u : 0xF4040280u, 0x12000000u, // [  1] s_load_dword(x2) s10 (s[10:11]), s[0:1], s9
            0x8F0C8608u,              // [  3] s_lshl_b32 s12, s8, 6
            0x4A02000Cu,              // [  4] v_add_nc_u32_e32 v1, s12, v0
            0x34020282u,              // [  5] v_lshlrev_b32_e32 v1, 2, v1
            0x4A1A02FFu, 0x00000200u, // [  6] v_add_nc_u32_e32 v13, 0x200, v1
            0xDC308000u, 0x0200000Du, // [  8] global_load_dword v2, v13, s[0:1]
            0x7E0A02FFu, 0xDEAD0000u, // [ 10] v_mov_b32_e32 v5, 0xdead0000
            0x7E0C02FFu, 0xDEAD0000u, // [ 12] v_mov_b32_e32 v6, 0xdead0000
            0xBF8C0070u,              // [ 14] s_waitcnt vmcnt(0) lgkmcnt(0)
            0x36060487u,              // [ 15] v_and_b32_e32 v3, 7, v2
            wave32 ? 0xBEFE030Au : 0xBEFE040Au, // [ 16] s_mov_b32 exec_lo, s10 (s_mov_b64 exec, s[10:11])
            0x7E0A0280u,              // [ 17] v_mov_b32_e32 v5, 0
            0x7E0C0280u,              // [ 18] v_mov_b32_e32 v6, 0
            0xBE940380u,              // [ 19] s_mov_b32 s20, 0
            0x7D8A0680u,              // [ 20] loop: v_cmp_ne_u32_e32 vcc, 0, v3
            wave32 ? 0x877E6A7Eu : 0x87FE6A7Eu, // [ 21] s_and_b32 exec_lo, exec_lo, vcc_lo (s_and_b64 exec, exec, vcc)
            0xBF880014u,              // [ 22] s_cbranch_execz done
            wave32 ? 0xBE9E0F7Eu : 0xBE9E107Eu, // [ 23] s_bcnt1_i32_b32 s30, exec_lo (s_bcnt1_i32_b64 s30, exec)
            0x7E3E0502u,              // [ 24] v_readfirstlane_b32 s31, v2
            wave32 ? 0xBE9D137Eu : 0xBE9D147Eu, // [ 25] s_ff1_i32_b32 s29, exec_lo (s_ff1_i32_b64 s29, exec)
            0xD7650007u, 0x0201007Eu, // [ 26] v_mbcnt_lo_u32_b32 v7, exec_lo, 0
            0xD7660007u, wave32 ? 0x02020E80u : 0x02020E7Fu, // [ 28] v_mbcnt_hi_u32_b32 v7, 0 (exec_hi), v7
            0xD760001Cu, 0x02010102u | ((0x80u + probe) << 9), // [ 30] v_readlane_b32 s28, v2, probe
            0xD5430005u, 0x00790705u, // [ 32] v_mad_u32_u24 v5, v5, 3, s30
            0x4A0A0F05u,              // [ 34] v_add_nc_u32_e32 v5, v5, v7
            0x3A0A0A1Fu,              // [ 35] v_xor_b32_e32 v5, s31, v5
            0x4A0C0C1Du,              // [ 36] v_add_nc_u32_e32 v6, s29, v6
            0x3A0C0C1Cu,              // [ 37] v_xor_b32_e32 v6, s28, v6
            0x7D880683u,              // [ 38] v_cmp_gt_u32_e32 vcc, 3, v3
            0xBF860001u,              // [ 39] s_cbranch_vccz skip
            0x80148114u,              // [ 40] s_add_u32 s20, s20, 1
            0x4E060681u,              // [ 41] skip: v_subrev_nc_u32_e32 v3, 1, v3
            0xBF82FFE9u,              // [ 42] s_branch loop
            // [ 43] done: s_mov_b32 exec_lo, -1 / s_bfm_b32 exec_lo, lanes, 0 (s_mov_b64 exec, -1 / s_bfm_b64)
            wave32 ? (lanes == 32u ? 0xBEFE03C1u : 0x927E8080u + lanes) : (lanes == 64u ? 0xBEFE04C1u : 0x92FE8080u + lanes),
            0x4A0C0C14u,              // [ 44] v_add_nc_u32_e32 v6, s20, v6
            0x930DFF08u, lanes * 8u,  // [ 45] s_mul_i32 s13, s8, lanes * 8
            0x341C0082u,              // [ 47] v_lshlrev_b32_e32 v14, 2, v0
            0x4A1C1C0Du,              // [ 48] v_add_nc_u32_e32 v14, s13, v14
            0xDC708000u, 0x0002050Eu, // [ 49] global_store_dword v14, v5, s[2:3]
            0xDC708000u | (lanes * 4u), 0x0002060Eu, // [ 51] global_store_dword v14, v6, s[2:3] offset:lanes * 4
            0xBF810000u,              // [ 53] s_endpgm
        };
        auto masks = wave64SweepMasks(kGroups);
        const uint64_t launched = lanes == 64u ? ~0ull : (1ull << lanes) - 1ull;
        for (uint64_t& m : masks) m &= launched;
        spec.input_dwords.resize(128u + kGroups * 64u);
        for (uint32_t g = 0; g < kGroups; ++g)
        {
            spec.input_dwords[2u * g] = static_cast<uint32_t>(masks[g]);
            spec.input_dwords[2u * g + 1u] = static_cast<uint32_t>(masks[g] >> 32);
        }
        for (uint32_t i = 0; i < kGroups * 64u; ++i)
        {
            spec.input_dwords[128u + i] = hashInput(i);
        }
        spec.output_dword_count = kGroups * 2u * lanes;

        std::vector<uint32_t> expected(spec.output_dword_count, kDead);
        for (uint32_t g = 0; g < kGroups; ++g)
        {
            const uint32_t* d = &spec.input_dwords[128u + g * 64u];
            std::array<uint32_t, 64> v3{};
            std::array<uint32_t, 64> v5{};
            std::array<uint32_t, 64> v6{};
            uint64_t exec = masks[g];
            for (uint32_t i = 0; i < 64u; ++i)
            {
                v3[i] = d[i] & 7u;
                v5[i] = laneOn(exec, i) ? 0u : kDead;
                v6[i] = laneOn(exec, i) ? 0u : kDead;
            }
            uint32_t s20 = 0;
            for (;;)
            {
                for (uint32_t i = 0; i < 64u; ++i)
                {
                    if (v3[i] == 0u) exec &= ~(1ull << i);
                }
                if (exec == 0u) break;
                const uint32_t count = static_cast<uint32_t>(std::popcount(exec));
                const uint32_t first = static_cast<uint32_t>(std::countr_zero(exec));
                bool any_below3 = false;
                for (uint32_t i = 0; i < 64u; ++i)
                {
                    if (!laneOn(exec, i)) continue;
                    const uint32_t below = static_cast<uint32_t>(std::popcount(exec & ((1ull << i) - 1ull)));
                    v5[i] = (((v5[i] & 0xFFFFFFu) * 3u + count) + below) ^ d[first];
                    v6[i] = (v6[i] + first) ^ d[probe];
                    any_below3 = any_below3 || v3[i] < 3u;
                }
                if (any_below3) ++s20;
                for (uint32_t i = 0; i < 64u; ++i)
                {
                    if (laneOn(exec, i)) --v3[i];
                }
            }
            for (uint32_t i = 0; i < lanes; ++i)
            {
                expected[g * 2u * lanes + i] = v5[i];
                expected[g * 2u * lanes + lanes + i] = v6[i] + s20;
            }
        }
        bool ok = verifyCase(spec, expected, preferred_vk);
        // verifyCase checks the subgroup class of wave32 programs only through the emitter.
        if (wave32) ok &= verifyOne(tirVariant(spec, false), expected, preferred_vk, true);
        return ok;
    }

    // Test 16b3: wave64 reductions as the compiler writes them (WaveActiveSum / WaveActiveMin): whole-wave mode, the
    // identity in the lanes EXEC did not hold, DPP8 and row_mirror folds of each row, v_permlanex16 across the rows of
    // each half, and the halves combined through v_readlane_b32 of lane 32, over 64 workgroups' EXEC masks.
    // `waves`: per workgroup, each wave reducing its own lanes under the workgroup's mask.
    bool testWave64ReduceSweep(std::string_view preferred_vk, uint32_t waves)
    {
        constexpr uint32_t kGroups = 64u;
        const uint32_t lanes = 64u * waves;
        DispatchSpec spec{};
        spec.name = waves == 1u ? "wave64_reduce_sweep" : "wave64_reduce_sweep_" + std::to_string(waves) + "waves";
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {lanes, 1u, 1u};
        spec.grid_size = {kGroups, 1u, 1u};
        spec.sgpr_count = 32u;
        spec.gfx10_code = {
            0x8F098308u,              // s_lshl_b32 s9, s8, 3
            0xF4040280u, 0x12000000u, // s_load_dwordx2 s[10:11], s[0:1], s9
            0x8F0C0008u | ((0x80u + 5u + waves) << 8), // s_lshl_b32 s12, s8, log2(lanes)
            0x4A02000Cu,              // v_add_nc_u32_e32 v1, s12, v0
            0x34020282u,              // v_lshlrev_b32_e32 v1, 2, v1
            0x4A1A02FFu, 0x00000200u, // v_add_nc_u32_e32 v13, 0x200, v1
            0xDC308000u, 0x0200000Du, // global_load_dword v2, v13, s[0:1]
            0xBF8C0070u,              // s_waitcnt vmcnt(0) lgkmcnt(0)
            0xBEFE040Au,              // s_mov_b64 exec, s[10:11]
            0xBE8625C1u,              // s_or_saveexec_b64 s[6:7], -1
            0x8794060Au,              // s_and_b64 s[20:21], s[10:11], s[6:7]
            0xD5010003u, 0x00520480u, // v_cndmask_b32_e64 v3, 0, v2, s[20:21]
            0x4A0606E9u, 0xDE54C103u, // v_add_nc_u32_dpp v3, v3, v3 dpp8:[1,0,3,2,5,4,7,6]
            0x4A0606E9u, 0xB3E21A03u, // v_add_nc_u32_dpp v3, v3, v3 dpp8:[2,3,0,1,6,7,4,5]
            0x4A0606E9u, 0x688FAC03u, // v_add_nc_u32_dpp v3, v3, v3 dpp8:[4,5,6,7,0,1,2,3]
            0x4A0606FAu, 0xFF014003u, // v_add_nc_u32_dpp v3, v3, v3 row_mirror row_mask:0xf bank_mask:0xf
            0xD7780004u, 0x02010103u, // v_permlanex16_b32 v4, v3, 0, 0
            0x4A060704u,              // v_add_nc_u32_e32 v3, v4, v3
            0xD7600016u, 0x02014103u, // v_readlane_b32 s22, v3, 32
            0x4A060616u,              // v_add_nc_u32_e32 v3, s22, v3
            0xD7600017u, 0x02010103u, // v_readlane_b32 s23, v3, 0
            0xBEFE0406u,              // s_mov_b64 exec, s[6:7]
            0xBE8625C1u,              // s_or_saveexec_b64 s[6:7], -1
            0x8794060Au,              // s_and_b64 s[20:21], s[10:11], s[6:7]
            0xD5010003u, 0x005204C1u, // v_cndmask_b32_e64 v3, -1, v2, s[20:21]
            0x260606E9u, 0xDE54C103u, // v_min_u32_dpp v3, v3, v3 dpp8:[1,0,3,2,5,4,7,6]
            0x260606E9u, 0xB3E21A03u, // v_min_u32_dpp v3, v3, v3 dpp8:[2,3,0,1,6,7,4,5]
            0x260606E9u, 0x688FAC03u, // v_min_u32_dpp v3, v3, v3 dpp8:[4,5,6,7,0,1,2,3]
            0x260606FAu, 0xFF014003u, // v_min_u32_dpp v3, v3, v3 row_mirror row_mask:0xf bank_mask:0xf
            0xD7780004u, 0x02010103u, // v_permlanex16_b32 v4, v3, 0, 0
            0x26060704u,              // v_min_u32_e32 v3, v4, v3
            0xD7600016u, 0x02014103u, // v_readlane_b32 s22, v3, 32
            0x26060616u,              // v_min_u32_e32 v3, s22, v3
            0xD7600018u, 0x02010103u, // v_readlane_b32 s24, v3, 0
            0xBEFE0406u,              // s_mov_b64 exec, s[6:7]
            0xBEFE04C1u,              // s_mov_b64 exec, -1
            0x7E0A0217u,              // v_mov_b32_e32 v5, s23
            0x7E0C0218u,              // v_mov_b32_e32 v6, s24
            0x930DFF08u, lanes * 8u,  // s_mul_i32 s13, s8, lanes * 8
            0x341C0082u,              // v_lshlrev_b32_e32 v14, 2, v0
            0x4A1C1C0Du,              // v_add_nc_u32_e32 v14, s13, v14
            0xDC708000u, 0x0002050Eu, // global_store_dword v14, v5, s[2:3]
            0xDC708000u | (lanes * 4u), 0x0002060Eu, // global_store_dword v14, v6, s[2:3] offset:lanes * 4
            0xBF810000u,              // s_endpgm
        };
        const auto masks = wave64SweepMasks(kGroups);
        spec.input_dwords.resize(128u + kGroups * lanes);
        for (uint32_t g = 0; g < kGroups; ++g)
        {
            spec.input_dwords[2u * g] = static_cast<uint32_t>(masks[g]);
            spec.input_dwords[2u * g + 1u] = static_cast<uint32_t>(masks[g] >> 32);
        }
        for (uint32_t i = 0; i < kGroups * lanes; ++i)
        {
            spec.input_dwords[128u + i] = hashInput(i);
        }
        spec.output_dword_count = kGroups * 2u * lanes;

        std::vector<uint32_t> expected(spec.output_dword_count);
        for (uint32_t g = 0; g < kGroups; ++g)
        {
            for (uint32_t w = 0; w < waves; ++w)
            {
                const uint32_t* d = &spec.input_dwords[128u + g * lanes + w * 64u];
                uint32_t sum = 0u;
                uint32_t min = 0xFFFFFFFFu;
                for (uint32_t i = 0; i < 64u; ++i)
                {
                    if (!laneOn(masks[g], i)) continue;
                    sum += d[i];
                    min = std::min(min, d[i]);
                }
                for (uint32_t i = 0; i < 64u; ++i)
                {
                    expected[g * 2u * lanes + w * 64u + i] = sum;
                    expected[g * 2u * lanes + lanes + w * 64u + i] = min;
                }
            }
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 16b3b: a wave64 exclusive prefix sum as the compiler writes it (WavePrefixSum, the game's instance
    // culling compaction): row_shr DPP scans of each row, v_permlanex16 under EXEC 0xffff0000 halves to carry
    // row 0 into row 1 of each half, then lane 31 read and added under EXEC 0xffffffff00000000.
    bool testWave64PrefixScanSweep(std::string_view preferred_vk)
    {
        constexpr uint32_t kGroups = 64u;
        DispatchSpec spec{};
        spec.name = "wave64_prefix_scan_sweep";
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {64u, 1u, 1u};
        spec.grid_size = {kGroups, 1u, 1u};
        spec.sgpr_count = 32u;
        spec.gfx10_code = {
            0x8F098308u,              // s_lshl_b32 s9, s8, 3
            0xF4040280u, 0x12000000u, // s_load_dwordx2 s[10:11], s[0:1], s9
            0x8F0C8608u,              // s_lshl_b32 s12, s8, 6
            0x4A02000Cu,              // v_add_nc_u32_e32 v1, s12, v0
            0x34020282u,              // v_lshlrev_b32_e32 v1, 2, v1
            0x4A1A02FFu, 0x00000200u, // v_add_nc_u32_e32 v13, 0x200, v1
            0xDC308000u, 0x0200000Du, // global_load_dword v2, v13, s[0:1]
            0xBF8C0070u,              // s_waitcnt vmcnt(0) lgkmcnt(0)
            0xBEFE040Au,              // s_mov_b64 exec, s[10:11]
            0xBE8625C1u,              // s_or_saveexec_b64 s[6:7], -1
            0xD5010001u, 0x001A0480u, // v_cndmask_b32_e64 v1, 0, v2, s[6:7]
            0x7E040301u,              // v_mov_b32_e32 v2, v1
            0x4A0404FAu, 0xFF091102u, // v_add_nc_u32_dpp v2, v2, v2 row_shr:1 bound_ctrl:1
            0x4A0404FAu, 0xFF011202u, // v_add_nc_u32_dpp v2, v2, v2 row_shr:2
            0x4A0404FAu, 0xFF011402u, // v_add_nc_u32_dpp v2, v2, v2 row_shr:4
            0x4A0404FAu, 0xFF011802u, // v_add_nc_u32_dpp v2, v2, v2 row_shr:8
            0xBEFE03FFu, 0xFFFF0000u, // s_mov_b32 exec_lo, 0xffff0000
            0xBEFF03FFu, 0xFFFF0000u, // s_mov_b32 exec_hi, 0xffff0000
            0xD7784803u, 0x03058302u, // v_permlanex16_b32 v3, v2, -1, -1 op_sel:[1,1]
            0x4A040503u,              // v_add_nc_u32_e32 v2, v3, v2
            0xD7600016u, 0x00013F02u, // v_readlane_b32 s22, v2, 31
            0xBEFE0380u,              // s_mov_b32 exec_lo, 0
            0xBEFF03C1u,              // s_mov_b32 exec_hi, -1
            0x4A040416u,              // v_add_nc_u32_e32 v2, s22, v2
            0xBEFE03C1u,              // s_mov_b32 exec_lo, -1
            0xBEFF03C1u,              // s_mov_b32 exec_hi, -1
            0x4C040302u,              // v_sub_nc_u32_e32 v2, v2, v1
            0xBEFE0406u,              // s_mov_b64 exec, s[6:7]
            0xBEFE04C1u,              // s_mov_b64 exec, -1
            0x930DFF08u, 0x00000100u, // s_mul_i32 s13, s8, 0x100
            0x341C0082u,              // v_lshlrev_b32_e32 v14, 2, v0
            0x4A1C1C0Du,              // v_add_nc_u32_e32 v14, s13, v14
            0xDC708000u, 0x0002020Eu, // global_store_dword v14, v2, s[2:3]
            0xBF810000u,              // s_endpgm
        };
        const auto masks = wave64SweepMasks(kGroups);
        spec.input_dwords.resize(128u + kGroups * 64u);
        for (uint32_t g = 0; g < kGroups; ++g)
        {
            spec.input_dwords[2u * g] = static_cast<uint32_t>(masks[g]);
            spec.input_dwords[2u * g + 1u] = static_cast<uint32_t>(masks[g] >> 32);
        }
        for (uint32_t i = 0; i < kGroups * 64u; ++i)
        {
            spec.input_dwords[128u + i] = hashInput(i);
        }
        spec.output_dword_count = kGroups * 64u;

        // Lanes EXEC did not hold scanned 0, so every lane ends with the sum of the held lanes below it.
        std::vector<uint32_t> expected(spec.output_dword_count);
        for (uint32_t g = 0; g < kGroups; ++g)
        {
            uint32_t sum = 0u;
            for (uint32_t i = 0; i < 64u; ++i)
            {
                expected[g * 64u + i] = sum;
                if (laneOn(masks[g], i)) sum += spec.input_dwords[128u + g * 64u + i];
            }
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 16b3c: a wave64 search loop as the compiler writes it (the game's instance culling picks a LOD level this
    // way): each turn the lanes that match leave through s_and_saveexec, s_andn2 takes them out of the remaining
    // mask and its SCC repeats the loop while any lane remains; a uniform turn limit leaves through another exit.
    bool testWave64SearchLoopSweep(std::string_view preferred_vk)
    {
        constexpr uint32_t kGroups = 64u;
        DispatchSpec spec{};
        spec.name = "wave64_search_loop_sweep";
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {64u, 1u, 1u};
        spec.grid_size = {kGroups, 1u, 1u};
        spec.sgpr_count = 64u;
        spec.gfx10_code = {
            0x8F098308u,              // s_lshl_b32 s9, s8, 3
            0xF4040280u, 0x12000000u, // s_load_dwordx2 s[10:11], s[0:1], s9
            0x8F0C8608u,              // s_lshl_b32 s12, s8, 6
            0x4A02000Cu,              // v_add_nc_u32_e32 v1, s12, v0
            0x34020282u,              // v_lshlrev_b32_e32 v1, 2, v1
            0x4A1A02FFu, 0x00000200u, // v_add_nc_u32_e32 v13, 0x200, v1
            0xDC308000u, 0x0200000Du, // global_load_dword v2, v13, s[0:1]
            0xBF8C0070u,              // s_waitcnt vmcnt(0) lgkmcnt(0)
            0x36040487u,              // v_and_b32_e32 v2, 7, v2
            0x7E120281u,              // v_mov_b32_e32 v9, 1
            0x7E080289u,              // v_mov_b32_e32 v4, 9
            0xBEFE040Au,              // s_mov_b64 exec, s[10:11]
            0xBEBE0385u,              // s_mov_b32 s62, 5
            0xBE90047Eu,              // s_mov_b64 s[16:17], exec
            0xBE9E047Eu,              // s_mov_b64 s[30:31], exec
            0xBE940380u,              // s_mov_b32 s20, 0
            0xBF820001u,              // s_branch L0538
            0x87FE1E00u,              // L0530: s_and_b64 exec, s[0:1], s[30:31]
            0x81148114u,              // L0538: s_add_i32 s20, s20, 1
            0x7E080214u,              // v_mov_b32_e32 v4, s20
            0xBF093E14u,              // s_cmp_ge_u32 s20, s62
            0xBF850010u,              // s_cbranch_scc1 L_limit
            0xD4C60000u, 0x02020414u, // v_cmp_ge_u32_e64 s[0:1], s20, v2
            0xBE802400u,              // s_and_saveexec_b64 s[0:1], s[0:1]
            0x7E120280u,              // v_mov_b32_e32 v9, 0
            0x8A9E7E1Eu,              // s_andn2_b64 s[30:31], s[30:31], exec
            0xBF85FFF5u,              // s_cbranch_scc1 L0530
            0xBEFE04C1u,              // L_done: s_mov_b64 exec, -1
            0x930DFF08u, 0x00000200u, // s_mul_i32 s13, s8, 0x200
            0x341C0082u,              // v_lshlrev_b32_e32 v14, 2, v0
            0x4A1C1C0Du,              // v_add_nc_u32_e32 v14, s13, v14
            0xDC708000u, 0x0002040Eu, // global_store_dword v14, v4, s[2:3]
            0xDC708100u, 0x0002090Eu, // global_store_dword v14, v9, s[2:3] offset:256
            0xBF810000u,              // s_endpgm
            0x7E1202C1u,              // L_limit: v_mov_b32_e32 v9, -1
            0xBF82FFF4u,              // s_branch L_done
        };
        const auto masks = wave64SweepMasks(kGroups);
        spec.input_dwords.resize(128u + kGroups * 64u);
        for (uint32_t g = 0; g < kGroups; ++g)
        {
            spec.input_dwords[2u * g] = static_cast<uint32_t>(masks[g]);
            spec.input_dwords[2u * g + 1u] = static_cast<uint32_t>(masks[g] >> 32);
        }
        for (uint32_t i = 0; i < kGroups * 64u; ++i)
        {
            spec.input_dwords[128u + i] = hashInput(i);
        }
        spec.output_dword_count = kGroups * 128u;

        std::vector<uint32_t> expected(spec.output_dword_count);
        for (uint32_t g = 0; g < kGroups; ++g)
        {
            for (uint32_t i = 0; i < 64u; ++i)
            {
                const uint32_t v = spec.input_dwords[128u + g * 64u + i] & 7u;
                const bool on = laneOn(masks[g], i);
                expected[g * 128u + i] = !on ? 9u : v <= 4u ? std::max(v, 1u) : 5u;
                expected[g * 128u + 64u + i] = !on ? 1u : v <= 4u ? 0u : 0xFFFFFFFFu;
            }
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 16b3d: wave64 slot allocation through a returning atomic (the game's instance culling appends visible
    // instances this way): every lane EXEC holds adds 1 to the workgroup's counter and marks the slot it got back,
    // so the counter and slots 0 to count - 1 come out the same in whatever order the lanes' adds land.
    bool testWave64AtomicSlotsSweep(std::string_view preferred_vk)
    {
        constexpr uint32_t kGroups = 64u;
        DispatchSpec spec{};
        spec.name = "wave64_atomic_slots_sweep";
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {64u, 1u, 1u};
        spec.grid_size = {kGroups, 1u, 1u};
        spec.sgpr_count = 32u;
        spec.gfx10_code = {
            0x8F098308u,              // s_lshl_b32 s9, s8, 3
            0xF4040280u, 0x12000000u, // s_load_dwordx2 s[10:11], s[0:1], s9
            0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
            0xBEFE040Au,              // s_mov_b64 exec, s[10:11]
            0x930DFF08u, 0x00000200u, // s_mul_i32 s13, s8, 0x200
            0x7E1C020Du,              // v_mov_b32_e32 v14, s13
            0x7E060281u,              // v_mov_b32_e32 v3, 1
            0xDCC98000u, 0x0802030Eu, // global_atomic_add v8, v14, v3, s[2:3] glc
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0x34121082u,              // v_lshlrev_b32_e32 v9, 2, v8
            0x4A12120Du,              // v_add_nc_u32_e32 v9, s13, v9
            0xDC708004u, 0x00020309u, // global_store_dword v9, v3, s[2:3] offset:4
            0xBF810000u,              // s_endpgm
        };
        const auto masks = wave64SweepMasks(kGroups);
        spec.input_dwords.resize(128u);
        for (uint32_t g = 0; g < kGroups; ++g)
        {
            spec.input_dwords[2u * g] = static_cast<uint32_t>(masks[g]);
            spec.input_dwords[2u * g + 1u] = static_cast<uint32_t>(masks[g] >> 32);
        }
        spec.output_dword_count = kGroups * 128u;

        std::vector<uint32_t> expected(spec.output_dword_count);
        for (uint32_t g = 0; g < kGroups; ++g)
        {
            const uint32_t count = static_cast<uint32_t>(std::popcount(masks[g]));
            expected[g * 128u] = count;
            for (uint32_t i = 0; i < count; ++i)
            {
                expected[g * 128u + 1u + i] = 1u;
            }
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 16b3e: list slot allocation as CS_Prop_BatchCull writes it (code 040e474fdc2584ca, 0x279C-0x2864):
    // MUBUF atomics with no VGPR address (`off`, the address is the V# base plus SOFFSET), first each lane EXEC
    // holds adding 1 for itself, then the wave's sum (dpp8, row_mirror, permlanex16 and readlanes 32 and 0 under
    // the whole wave) added by the first lane only (s_ff1 of EXEC against mbcnt) and handed to the wave by
    // v_readfirstlane after EXEC is restored. Per workgroup: the counter, a mark at each slot handed out, the
    // electing atomic's return in each lane, the readfirstlane value, the wave sum and s_bcnt1 of EXEC.
    bool testWave64ElectedAtomicSweep(std::string_view preferred_vk)
    {
        constexpr uint32_t kGroups = 64u;
        constexpr uint32_t kRegion = 512u;
        DispatchSpec spec{};
        spec.name = "wave64_elected_atomic_sweep";
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {64u, 1u, 1u};
        spec.grid_size = {kGroups, 1u, 1u};
        spec.sgpr_count = 64u;
        spec.gfx10_code = {
            0x8F098308u,              // s_lshl_b32 s9, s8, 3
            0xF4040280u, 0x12000000u, // s_load_dwordx2 s[10:11], s[0:1], s9
            0x8F0C8608u,              // s_lshl_b32 s12, s8, 6
            0x4A02000Cu,              // v_add_nc_u32_e32 v1, s12, v0
            0x34020282u,              // v_lshlrev_b32_e32 v1, 2, v1
            0x4A1A02FFu, 0x00000200u, // v_add_nc_u32_e32 v13, 0x200, v1
            0xDC308000u, 0x0200000Du, // global_load_dword v2, v13, s[0:1]
            0xBE900302u,              // s_mov_b32 s16, s2
            0xBE910303u,              // s_mov_b32 s17, s3
            0xBE9203C1u,              // s_mov_b32 s18, -1
            0xBE9303FFu, 0x11014FACu, // s_mov_b32 s19, 0x11014fac
            0x930DFF08u, 0x00000800u, // s_mul_i32 s13, s8, 0x800
            0xBF8C0070u,              // s_waitcnt vmcnt(0) lgkmcnt(0)
            0xBEFE040Au,              // s_mov_b64 exec, s[10:11]
            0x7E060281u,              // v_mov_b32_e32 v3, 1
            0xE0C84000u, 0x0D040300u, // buffer_atomic_add v3, off, s[16:19], s13 glc
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0x34120682u,              // v_lshlrev_b32_e32 v9, 2, v3
            0x4A12120Du,              // v_add_nc_u32_e32 v9, s13, v9
            0x7E080281u,              // v_mov_b32_e32 v4, 1
            0xDC708004u, 0x00020409u, // global_store_dword v9, v4, s[2:3] offset:4
            0x7E1C0302u,              // v_mov_b32_e32 v14, v2
            0xBEAA25C1u,              // s_or_saveexec_b64 s[42:43], -1
            0xD5010001u, 0x00AA1C80u, // v_cndmask_b32_e64 v1, 0, v14, s[42:43]
            0x4A0202E9u, 0xDE54C101u, // v_add_nc_u32_dpp v1, v1, v1 dpp8:[1,0,3,2,5,4,7,6]
            0x4A0202E9u, 0x93601201u, // v_add_nc_u32_dpp v1, v1, v1 dpp8:[2,2,0,0,6,6,4,4]
            0x4A0202E9u, 0x00092401u, // v_add_nc_u32_dpp v1, v1, v1 dpp8:[4,4,4,4,0,0,0,0]
            0x4A0202FAu, 0xFF094001u, // v_add_nc_u32_dpp v1, v1, v1 row_mirror bound_ctrl:1
            0xD7780002u, 0x02010101u, // v_permlanex16_b32 v2, v1, 0, 0
            0x4A020302u,              // v_add_nc_u32_e32 v1, v2, v1
            0xD7600031u, 0x02014101u, // v_readlane_b32 s49, v1, 32
            0x4A020231u,              // v_add_nc_u32_e32 v1, s49, v1
            0xD7600031u, 0x02010101u, // v_readlane_b32 s49, v1, 0
            0xBEFE042Au,              // s_mov_b64 exec, s[42:43]
            0xD765000Eu, 0x020100C1u, // v_mbcnt_lo_u32_b32 v14, -1, 0
            0xBEB2147Eu,              // s_ff1_i32_b64 s50, exec
            0xBEAA047Eu,              // s_mov_b64 s[42:43], exec
            0xD766000Fu, 0x02021CC1u, // v_mbcnt_hi_u32_b32 v15, -1, v14
            0x7E1C0280u,              // v_mov_b32_e32 v14, 0
            0x7D241E32u,              // v_cmpx_eq_i32_e32 s50, v15
            0xBF880005u,              // s_cbranch_execz 5
            0x7E1C0231u,              // v_mov_b32_e32 v14, s49
            0xBF800000u,              // s_nop 0
            0xBF800000u,              // s_nop 0
            0xE0C84000u, 0x0D040E00u, // buffer_atomic_add v14, off, s[16:19], s13 glc
            0xBEFE042Au,              // s_mov_b64 exec, s[42:43]
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0x7E64050Eu,              // v_readfirstlane_b32 s50, v14
            0x34140082u,              // v_lshlrev_b32_e32 v10, 2, v0
            0x4A14140Du,              // v_add_nc_u32_e32 v10, s13, v10
            0xDC708200u, 0x00020E0Au, // global_store_dword v10, v14, s[2:3] offset:512
            0x7E160232u,              // v_mov_b32_e32 v11, s50
            0xDC708300u, 0x00020B0Au, // global_store_dword v10, v11, s[2:3] offset:768
            0x7E180231u,              // v_mov_b32_e32 v12, s49
            0xDC708400u, 0x00020C0Au, // global_store_dword v10, v12, s[2:3] offset:1024
            0xBEB3107Eu,              // s_bcnt1_i32_b64 s51, exec
            0x7E0A0233u,              // v_mov_b32_e32 v5, s51
            0xDC708500u, 0x0002050Au, // global_store_dword v10, v5, s[2:3] offset:1280
            0xBF810000u,              // s_endpgm
        };
        const auto masks = wave64SweepMasks(kGroups);
        spec.input_dwords.resize(128u + kGroups * 64u);
        for (uint32_t g = 0; g < kGroups; ++g)
        {
            spec.input_dwords[2u * g] = static_cast<uint32_t>(masks[g]);
            spec.input_dwords[2u * g + 1u] = static_cast<uint32_t>(masks[g] >> 32);
        }
        for (uint32_t i = 0; i < kGroups * 64u; ++i)
        {
            spec.input_dwords[128u + i] = hashInput(i) & 0xFFFFu;
        }
        spec.output_dword_count = kGroups * kRegion;

        std::vector<uint32_t> expected(spec.output_dword_count);
        for (uint32_t g = 0; g < kGroups; ++g)
        {
            const uint32_t count = static_cast<uint32_t>(std::popcount(masks[g]));
            uint32_t sum = 0u;
            for (uint32_t i = 0; i < 64u; ++i)
            {
                if (laneOn(masks[g], i)) sum += spec.input_dwords[128u + g * 64u + i];
            }
            uint32_t* out = expected.data() + g * kRegion;
            out[0] = count + sum;
            for (uint32_t i = 0; i < count; ++i)
            {
                out[1u + i] = 1u;
            }
            for (uint32_t i = 0; i < 64u; ++i)
            {
                if (!laneOn(masks[g], i)) continue;
                out[128u + i] = static_cast<uint32_t>(std::countr_zero(masks[g])) == i ? count : 0u;
                out[192u + i] = count;
                out[256u + i] = sum;
                out[320u + i] = count;
            }
        }
        bool ok = verifyCase(spec, expected, preferred_vk);
        ok &= verifyCaseWithRootDescriptors(spec, expected, preferred_vk);
        return ok;
    }

    // Test 16b4: wave-synchronous LDS in a wave64: each lane reads the slot another lane wrote (across the halves)
    // with no s_barrier, then overwrites its own slot, which a lane of the other half reads afterwards.
    bool testWave64LdsLockstep(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "wave64_lds_lockstep";
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {64u, 1u, 1u};
        spec.compile_opts.lds_bytes = 256u;
        spec.lds_bytes = 256u;
        spec.gfx10_code = {
            0x34020082u,              // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword v2, v1, s[0:1]
            0x3A1202FFu, 0x00000084u, // v_xor_b32_e32 v9, 0x84, v1
            0x4A1802FFu, 0x00000044u, // v_add_nc_u32_e32 v12, 0x44, v1
            0x361818FFu, 0x000000FFu, // v_and_b32_e32 v12, 0xff, v12
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0xD8340000u, 0x00000201u, // ds_write_b32 v1, v2
            0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
            0xD8D80000u, 0x0A000009u, // ds_read_b32 v10, v9
            0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
            0xD8340000u, 0x00000A01u, // ds_write_b32 v1, v10
            0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
            0xD8D80000u, 0x0B00000Cu, // ds_read_b32 v11, v12
            0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
            0xDC708000u, 0x00020A01u, // global_store_dword v1, v10, s[2:3]
            0xDC708100u, 0x00020B01u, // global_store_dword v1, v11, s[2:3] offset:256
            0xBF810000u,              // s_endpgm
        };
        spec.input_dwords.resize(64u);
        for (uint32_t i = 0; i < 64u; ++i)
        {
            spec.input_dwords[i] = hashInput(i);
        }
        spec.output_dword_count = 128u;
        std::vector<uint32_t> expected(128u);
        for (uint32_t i = 0; i < 64u; ++i)
        {
            expected[i] = spec.input_dwords[i ^ 33u];
            expected[64u + i] = spec.input_dwords[((i + 17u) & 63u) ^ 33u];
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 16c: wave64 readfirstlane waterfall and per-lane loop trip counts under partial masks.
    bool testWave64WaterfallLoop(std::string_view preferred_vk, const char* name, uint64_t waterfall_exec,
                                    uint64_t loop_exec)
    {
        DispatchSpec spec{};
        spec.name = name;
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {64u, 1u, 1u};
        spec.sgpr_count = 32u;
        spec.params = {static_cast<uint32_t>(waterfall_exec), static_cast<uint32_t>(waterfall_exec >> 32),
                       static_cast<uint32_t>(loop_exec), static_cast<uint32_t>(loop_exec >> 32)};
        spec.gfx10_code = {
            0x34020082u,                  // [  0] v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u,     // [  1] global_load_dword v2, v1, s[0:1]
            0xBE8C0300u,                  // [  3] s_mov_b32 s12, s0
            0x870DFF01u, 0x0000FFFFu,     // [  4] s_and_b32 s13, s1, 0xffff
            0xBE8E03FFu, 0x00000400u,     // [  6] s_mov_b32 s14, 0x400
            0xBE8F03FFu, 0x31014000u,     // [  8] s_mov_b32 s15, 0x31014000
            0xBF8C3F70u,                  // [ 10] s_waitcnt vmcnt(0)
            0x36060487u,                  // [ 11] v_and_b32_e32 v3, 7, v2
            0x7E0802FFu, 0xDEAD0000u,     // [ 12] v_mov_b32_e32 v4, 0xdead0000
            0x7E0A02FFu, 0xDEAD0000u,     // [ 14] v_mov_b32_e32 v5, 0xdead0000
            0xBE94047Eu,                  // [ 16] s_mov_b64 s[20:21], exec
            0xBEFE0404u,                  // [ 17] s_mov_b64 exec, s[4:5]
            0x7E200503u,                  // [ 18] v_readfirstlane_b32 s16, v3
            0x7D840610u,                  // [ 19] v_cmp_eq_u32_e32 vcc, s16, v3
            0xBE96246Au,                  // [ 20] s_and_saveexec_b64 s[22:23], vcc
            0x8F118210u,                  // [ 21] s_lshl_b32 s17, s16, 2
            0xF4200606u, 0x22000100u,     // [ 22] s_buffer_load_dword s24, s[12:15], s17 offset:0x100
            0xBF8CC07Fu,                  // [ 24] s_waitcnt lgkmcnt(0)
            0x4A080018u,                  // [ 25] v_add_nc_u32_e32 v4, s24, v0
            0x89FE167Eu,                  // [ 26] s_xor_b64 exec, exec, s[22:23]
            0xBF89FFF6u,                  // [ 27] s_cbranch_execnz -10
            0xBEFE0406u,                  // [ 28] s_mov_b64 exec, s[6:7]
            0x7E0A0280u,                  // [ 29] v_mov_b32_e32 v5, 0
            0xD5480006u, 0x020D1102u,     // [ 30] v_bfe_u32 v6, v2, 8, 3
            0x7D8A0C80u,                  // [ 32] v_cmp_ne_u32_e32 vcc, 0, v6
            0x87FE6A7Eu,                  // [ 33] s_and_b64 exec, exec, vcc
            0xBF880004u,                  // [ 34] s_cbranch_execz 4
            0xD5430005u, 0x04010705u,     // [ 35] v_mad_u32_u24 v5, v5, 3, v0
            0x4E0C0C81u,                  // [ 37] v_subrev_nc_u32_e32 v6, 1, v6
            0xBF82FFF9u,                  // [ 38] s_branch -7
            0xBEFE0414u,                  // [ 39] s_mov_b64 exec, s[20:21]
            0xBE991006u,                  // [ 40] s_bcnt1_i32_b64 s25, s[6:7]
            0x4A0A0A19u,                  // [ 41] v_add_nc_u32_e32 v5, s25, v5
            0xDC708000u, 0x00020401u,     // [ 42] global_store_dword v1, v4, s[2:3]
            0xDC708100u, 0x00020501u,     // [ 44] global_store_dword v1, v5, s[2:3] offset:256
            0xBF810000u,                  // [ 46] s_endpgm
        };
        spec.input_dwords.resize(128);
        for (uint32_t i = 0; i < 128; ++i)
        {
            spec.input_dwords[i] = hashInput(i);
        }
        spec.output_dword_count = 128;
        std::vector<uint32_t> expected(128, kDead);
        const uint32_t count = static_cast<uint32_t>(std::popcount(loop_exec));
        for (uint32_t i = 0; i < 64; ++i)
        {
            const uint32_t d = spec.input_dwords[i];
            if (laneOn(waterfall_exec, i))
            {
                expected[i] = spec.input_dwords[64u + (d & 7u)] + i;
            }
            uint32_t acc = kDead;
            if (laneOn(loop_exec, i))
            {
                acc = 0u;
                for (uint32_t n = (d >> 8) & 7u; n > 0u; --n)
                {
                    acc = acc * 3u + i;
                }
            }
            expected[64u + i] = acc + count;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    bool testWave64WaterfallLoops(std::string_view preferred_vk)
    {
        bool ok = true;
        ok &= testWave64WaterfallLoop(preferred_vk, "wave64_waterfall_loop_halves", 0x00000000FFFFFFFFull,
                                         0xFFFFFFFF00000000ull);
        ok &= testWave64WaterfallLoop(preferred_vk, "wave64_waterfall_loop_mixed", 0xF7DE3B9C5A6D8E1Full,
                                         0x80000001FFFF0000ull);
        ok &= testWave64WaterfallLoop(preferred_vk, "wave64_waterfall_loop_full", ~0ull, ~0ull);
        return ok;
    }

    // Test 16d: a 160-thread wave64 workgroup (two full waves and one of 32 lanes); LDS across waves.
    bool testWave64PartialWorkgroup(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "wave64_partial_workgroup";
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {160u, 1u, 1u};
        spec.lds_bytes = 1024u;
        spec.gfx10_code = {
            0x34020082u,                  // [  0] v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u,     // [  1] global_load_dword v2, v1, s[0:1]
            0xD7650003u, 0x000100C1u,     // [  3] v_mbcnt_lo_u32_b32 v3, -1, 0
            0xD7660003u, 0x000206C1u,     // [  5] v_mbcnt_hi_u32_b32 v3, -1, v3
            0xBE8A107Eu,                  // [  7] s_bcnt1_i32_b64 s10, exec
            0xBF8C3F70u,                  // [  8] s_waitcnt vmcnt(0)
            0xD8340000u, 0x00000201u,     // [  9] ds_write_b32 v1, v2
            0xBF8CC07Fu,                  // [ 11] s_waitcnt lgkmcnt(0)
            0xBF8A0000u,                  // [ 12] s_barrier
            0x4C0800FFu, 0x0000009Fu,     // [ 13] v_sub_nc_u32_e32 v4, 0x9f, v0
            0x34080882u,                  // [ 15] v_lshlrev_b32_e32 v4, 2, v4
            0xD8D80000u, 0x05000004u,     // [ 16] ds_read_b32 v5, v4
            0xD760000Bu, 0x00013F02u,     // [ 18] v_readlane_b32 s11, v2, 31
            0x340C0688u,                  // [ 20] v_lshlrev_b32_e32 v6, 8, v3
            0x380C0C0Au,                  // [ 21] v_or_b32_e32 v6, s10, v6
            0x4A0C0C0Bu,                  // [ 22] v_add_nc_u32_e32 v6, s11, v6
            0xBF8CC07Fu,                  // [ 23] s_waitcnt lgkmcnt(0)
            0xDC708000u, 0x00020501u,     // [ 24] global_store_dword v1, v5, s[2:3]
            0xDC708280u, 0x00020601u,     // [ 26] global_store_dword v1, v6, s[2:3] offset:640
            0xBF810000u,                  // [ 28] s_endpgm
        };
        spec.input_dwords.resize(160);
        for (uint32_t i = 0; i < 160; ++i)
        {
            spec.input_dwords[i] = hashInput(i);
        }
        spec.output_dword_count = 320;
        std::vector<uint32_t> expected(320);
        for (uint32_t t = 0; t < 160; ++t)
        {
            const uint32_t wave = t / 64u;
            const uint32_t lane = t % 64u;
            expected[t] = spec.input_dwords[159u - t];
            expected[160u + t] = ((lane << 8) | (wave < 2u ? 64u : 32u)) + spec.input_dwords[wave * 64u + 31u];
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 16d2: three waves per workgroup, an EXEC-skip around wave operations that cross the halves (readfirstlane,
    // s_bcnt1 of EXEC, readlane of lane 40). With lanes below `limit` running it, waves past the limit skip it and
    // the others do not; split over 32-wide subgroups the skip is dropped (tir::findNeutralExecSkips) so that every
    // wave reaches the exchanges. Limits 20, 84 and 150 leave lane 40 of a partial wave inactive, whose VGPR the
    // readlane still reads.
    bool testWave64ExecSkipWaves(std::string_view preferred_vk, uint32_t limit)
    {
        constexpr uint32_t kLanes = 192u;
        DispatchSpec spec{};
        spec.name = "wave64_exec_skip_waves_" + std::to_string(limit);
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {kLanes, 1u, 1u};
        spec.params = {limit, 0u, 0u, 0u};
        spec.gfx10_code = {
            0x34020082u,              // [  0] v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x03000001u, // [  1] global_load_dword v3, v1, s[0:1]
            0x7E0402FFu, 0xDEAD0000u, // [  3] v_mov_b32_e32 v2, 0xdead0000
            0xBF8C3F70u,              // [  5] s_waitcnt vmcnt(0)
            0x7D880004u,              // [  6] v_cmp_gt_u32_e32 vcc, s4, v0
            0xBE8A246Au,              // [  7] s_and_saveexec_b64 s[10:11], vcc
            0xBF880007u,              // [  8] s_cbranch_execz 7
            0x7E180503u,              // [  9] v_readfirstlane_b32 s12, v3
            0xBE8D107Eu,              // [ 10] s_bcnt1_i32_b64 s13, exec
            0xD760000Eu, 0x00015103u, // [ 11] v_readlane_b32 s14, v3, 40
            0x7E04020Cu,              // [ 13] v_mov_b32_e32 v2, s12
            0x4A04040Du,              // [ 14] v_add_nc_u32_e32 v2, s13, v2
            0x4A04040Eu,              // [ 15] v_add_nc_u32_e32 v2, s14, v2
            0x88FE0A7Eu,              // [ 16] s_or_b64 exec, exec, s[10:11]
            0xDC708000u, 0x00020201u, // [ 17] global_store_dword v1, v2, s[2:3]
            0xBF810000u,              // [ 19] s_endpgm
        };
        spec.input_dwords.resize(kLanes);
        for (uint32_t i = 0; i < kLanes; ++i) spec.input_dwords[i] = hashInput(i);
        spec.output_dword_count = kLanes;
        std::vector<uint32_t> expected(kLanes, 0xDEAD0000u);
        for (uint32_t t = 0; t < std::min(limit, kLanes); ++t)
        {
            const uint32_t base = t / 64u * 64u;
            const uint32_t count = std::min(64u, limit - base);
            expected[t] = spec.input_dwords[base] + count + spec.input_dwords[base + 40u];
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 16e: a wave64 program whose lanes only meet within 32-lane groups. On 32-wide subgroups it runs as
    // half waves (no dual-bank code).
    bool testWave64LaneLocal(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "wave64_lane_local";
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {128u, 1u, 1u};
        spec.lds_bytes = 512u;
        spec.params = {0x80000000u, 0u, 0u, 0u};
        spec.gfx10_code = {
            0x34020082u,                  // [  0] v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u,     // [  1] global_load_dword v2, v1, s[0:1]
            0x7E0602FFu, 0xDEAD0000u,     // [  3] v_mov_b32_e32 v3, 0xdead0000
            0x7E0802FFu, 0xDEAD0000u,     // [  5] v_mov_b32_e32 v4, 0xdead0000
            0x7E0A0280u,                  // [  7] v_mov_b32_e32 v5, 0
            0xBE8C047Eu,                  // [  8] s_mov_b64 s[12:13], exec
            0xBF8C3F70u,                  // [  9] s_waitcnt vmcnt(0)
            0x7D880404u,                  // [ 10] v_cmp_gt_u32_e32 vcc, s4, v2
            0xBE8A246Au,                  // [ 11] s_and_saveexec_b64 s[10:11], vcc
            0xBF880006u,                  // [ 12] s_cbranch_execz 6
            0x4A060102u,                  // [ 13] v_add_nc_u32_e32 v3, v2, v0
            0x7E0602FAu, 0xFF011302u,     // [ 14] v_mov_b32_dpp v3, v2 row_shr:3 row_mask:0xf bank_mask:0xf
            0xD8D40906u, 0x04000002u,     // [ 16] ds_swizzle_b32 v4, v2 offset:swizzle(BITMASK_PERM,"01pi0")
            0xBF8CC07Fu,                  // [ 18] s_waitcnt lgkmcnt(0)
            0x88FE0A7Eu,                  // [ 19] s_or_b64 exec, exec, s[10:11]
            0xD5010007u, 0x01A91287u,     // [ 20] v_cndmask_b32_e64 v7, 7, 9, vcc
            0xD5480006u, 0x020D1102u,     // [ 22] v_bfe_u32 v6, v2, 8, 3
            0x7D8A0C80u,                  // [ 24] v_cmp_ne_u32_e32 vcc, 0, v6
            0x87FE6A7Eu,                  // [ 25] s_and_b64 exec, exec, vcc
            0xBF880004u,                  // [ 26] s_cbranch_execz 4
            0xD5430005u, 0x04010705u,     // [ 27] v_mad_u32_u24 v5, v5, 3, v0
            0x4E0C0C81u,                  // [ 29] v_subrev_nc_u32_e32 v6, 1, v6
            0xBF82FFF9u,                  // [ 30] s_branch -7
            0xBEFE040Cu,                  // [ 31] s_mov_b64 exec, s[12:13]
            0xD8340000u, 0x00000301u,     // [ 32] ds_write_b32 v1, v3
            0xBF8CC07Fu,                  // [ 34] s_waitcnt lgkmcnt(0)
            0xBF8A0000u,                  // [ 35] s_barrier
            0x4C1000FFu, 0x0000007Fu,     // [ 36] v_sub_nc_u32_e32 v8, 0x7f, v0
            0x34101082u,                  // [ 38] v_lshlrev_b32_e32 v8, 2, v8
            0xD8D80000u, 0x09000008u,     // [ 39] ds_read_b32 v9, v8
            0xBF8CC07Fu,                  // [ 41] s_waitcnt lgkmcnt(0)
            0xDC708000u, 0x00020901u,     // [ 42] global_store_dword v1, v9, s[2:3]
            0xDC708200u, 0x00020401u,     // [ 44] global_store_dword v1, v4, s[2:3] offset:512
            0xDC708400u, 0x00020501u,     // [ 46] global_store_dword v1, v5, s[2:3] offset:1024
            0xDC708600u, 0x00020701u,     // [ 48] global_store_dword v1, v7, s[2:3] offset:1536
            0xBF810000u,                  // [ 50] s_endpgm
        };
        spec.input_dwords.resize(128);
        for (uint32_t i = 0; i < 128; ++i)
        {
            spec.input_dwords[i] = hashInput(i);
        }
        spec.output_dword_count = 512;
        const std::vector<uint32_t>& d = spec.input_dwords;
        auto on = [&](uint32_t i) { return spec.params[0] > d[i]; };
        std::vector<uint32_t> v3(128, kDead), v4(128, kDead);
        std::vector<uint32_t> expected(512, kDead);
        for (uint32_t i = 0; i < 128; ++i)
        {
            if (!on(i)) continue;
            v3[i] = d[i] + i;
            const uint32_t n = i & 15u;
            if (n >= 3u && on(i - 3u))
            {
                v3[i] = d[i - 3u];
            }
            const uint32_t src = (i & ~31u) | (((i & 0x06u) | 0x08u) ^ 0x02u);
            v4[i] = on(src) ? d[src] : 0u;
        }
        for (uint32_t i = 0; i < 128; ++i)
        {
            expected[i] = v3[127u - i];
            expected[128u + i] = v4[i];
            uint32_t acc = 0u;
            for (uint32_t n = (d[i] >> 8) & 7u; n > 0u; --n)
            {
                acc = acc * 3u + i;
            }
            expected[256u + i] = acc;
            expected[384u + i] = on(i) ? 9u : 7u;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    uint32_t extractBits(const std::vector<uint32_t>& mem, uint32_t byte_addr, uint32_t bit_off, uint32_t bits)
    {
        uint64_t window = 0;
        const uint32_t dw = byte_addr / 4u;
        window = mem[dw] | (static_cast<uint64_t>(dw + 1u < mem.size() ? mem[dw + 1u] : 0u) << 32);
        window >>= (byte_addr % 4u) * 8u + bit_off;
        return (bits >= 32u) ? static_cast<uint32_t>(window) : static_cast<uint32_t>(window & ((1ull << bits) - 1ull));
    }

    uint32_t unormRef(uint32_t v, uint32_t bits)
    {
        return f32ToU32(static_cast<float>(v) / static_cast<float>((1u << bits) - 1u));
    }

    uint32_t snormRef(uint32_t v, uint32_t bits)
    {
        const int32_t s = static_cast<int32_t>(v << (32u - bits)) >> (32u - bits);
        const float q = static_cast<float>(s) / static_cast<float>((1u << (bits - 1u)) - 1u);
        return f32ToU32(std::max(q, -1.0f));
    }

    // Unsigned/signed small float (5-bit exponent) -> f32 bits, matching the GFX10 typed fetch path.
    uint32_t smallFloatRef(uint32_t raw, uint32_t mbits, bool has_sign)
    {
        const uint32_t mant = raw & ((1u << mbits) - 1u);
        const uint32_t exp = (raw >> mbits) & 0x1Fu;
        uint32_t r = 0;
        if (exp == 0u)
        {
            r = f32ToU32(static_cast<float>(mant) * std::ldexp(1.0f, -14 - static_cast<int>(mbits)));
        }
        else if (exp == 31u)
        {
            r = 0x7F800000u | (mant << (23u - mbits));
        }
        else
        {
            r = ((exp + 112u) << 23) | (mant << (23u - mbits));
        }
        if (has_sign && ((raw >> (mbits + 5u)) & 1u) != 0u)
        {
            r |= 0x80000000u;
        }
        return r;
    }

    // Test 17: MTBUF tbuffer_load_format_* across unorm/snorm/uscaled/uint/sint/float and packed formats.
    bool testMtbufFormats(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "mtbuf_formats";
        spec.sgpr_count = 32u;
        spec.vgpr_count = 24u;
        spec.gfx10_code = {
            0xBE8C0300u,                 // s_mov_b32 s12, s0
            0x870DFF01u, 0x0000FFFFu,    // s_and_b32 s13, s1, 0xffff
            0xBE8E03FFu, 0x00000400u,    // s_mov_b32 s14, 0x400
            0xBE8F03FFu, 0x31014FACu,    // s_mov_b32 s15, 0x31014fac
            0x34020084u,                 // v_lshlrev_b32_e32 v1, 4, v0
            0x34280082u,                 // v_lshlrev_b32_e32 v20, 2, v0
            0x4A2A28FFu, 0x00000800u,    // v_add_nc_u32_e32 v21, 0x800, v20
            0xE9C31000u, 0x80030201u,    // tbuffer_load_format_xyzw v[2:5], v1, s[12:15], 0 format:[BUF_FMT_8_8_8_8_UNORM] offen
            0xE9CB1004u, 0x80030601u,    // tbuffer_load_format_xyzw v[6:9], v1, s[12:15], 0 format:[BUF_FMT_8_8_8_8_SNORM] offen offset:4
            0xEA3B1008u, 0x80030A01u,    // tbuffer_load_format_xyzw v[10:13], v1, s[12:15], 0 format:[BUF_FMT_16_16_16_16_FLOAT] offen offset:8
            0xE9931000u, 0x80030E01u,    // tbuffer_load_format_xyzw v[14:17], v1, s[12:15], 0 format:[BUF_FMT_2_10_10_10_UNORM] offen
            0xBF8C3F70u,                 // s_waitcnt vmcnt(0)
            0xDC708000u, 0x00020214u,    // global_store_dword v20, v2, s[2:3]
            0xDC708080u, 0x00020314u,    // global_store_dword v20, v3, s[2:3] offset:128
            0xDC708100u, 0x00020414u,    // global_store_dword v20, v4, s[2:3] offset:256
            0xDC708180u, 0x00020514u,    // global_store_dword v20, v5, s[2:3] offset:384
            0xDC708200u, 0x00020614u,    // global_store_dword v20, v6, s[2:3] offset:512
            0xDC708280u, 0x00020714u,    // global_store_dword v20, v7, s[2:3] offset:640
            0xDC708300u, 0x00020814u,    // global_store_dword v20, v8, s[2:3] offset:768
            0xDC708380u, 0x00020914u,    // global_store_dword v20, v9, s[2:3] offset:896
            0xDC708400u, 0x00020A14u,    // global_store_dword v20, v10, s[2:3] offset:1024
            0xDC708480u, 0x00020B14u,    // global_store_dword v20, v11, s[2:3] offset:1152
            0xDC708500u, 0x00020C14u,    // global_store_dword v20, v12, s[2:3] offset:1280
            0xDC708580u, 0x00020D14u,    // global_store_dword v20, v13, s[2:3] offset:1408
            0xDC708600u, 0x00020E14u,    // global_store_dword v20, v14, s[2:3] offset:1536
            0xDC708680u, 0x00020F14u,    // global_store_dword v20, v15, s[2:3] offset:1664
            0xDC708700u, 0x00021014u,    // global_store_dword v20, v16, s[2:3] offset:1792
            0xDC708780u, 0x00021114u,    // global_store_dword v20, v17, s[2:3] offset:1920
            0xE922100Cu, 0x80030201u,    // tbuffer_load_format_xyz v[2:4], v1, s[12:15], 0 format:[BUF_FMT_10_11_11_FLOAT] offen offset:12
            0xE8B91004u, 0x80030601u,    // tbuffer_load_format_xy v[6:7], v1, s[12:15], 0 format:[BUF_FMT_16_16_UNORM] offen offset:4
            0xE8911002u, 0x80030801u,    // tbuffer_load_format_xy v[8:9], v1, s[12:15], 0 format:[BUF_FMT_8_8_UINT] offen offset:2
            0xE8601006u, 0x80030A01u,    // tbuffer_load_format_x v10, v1, s[12:15], 0 format:[BUF_FMT_16_SINT] offen offset:6
            0xE9D31008u, 0x80030B01u,    // tbuffer_load_format_xyzw v[11:14], v1, s[12:15], 0 format:[BUF_FMT_8_8_8_8_USCALED] offen offset:8
            0xEA031000u, 0x80030F01u,    // tbuffer_load_format_xyzw v[15:18], v1, s[12:15], 0 format:[BUF_FMT_32_32_FLOAT] offen
            0xBF8C3F70u,                 // s_waitcnt vmcnt(0)
            0xDC708000u, 0x00020215u,    // global_store_dword v21, v2, s[2:3]
            0xDC708080u, 0x00020315u,    // global_store_dword v21, v3, s[2:3] offset:128
            0xDC708100u, 0x00020415u,    // global_store_dword v21, v4, s[2:3] offset:256
            0xDC708180u, 0x00020615u,    // global_store_dword v21, v6, s[2:3] offset:384
            0xDC708200u, 0x00020715u,    // global_store_dword v21, v7, s[2:3] offset:512
            0xDC708280u, 0x00020815u,    // global_store_dword v21, v8, s[2:3] offset:640
            0xDC708300u, 0x00020915u,    // global_store_dword v21, v9, s[2:3] offset:768
            0xDC708380u, 0x00020A15u,    // global_store_dword v21, v10, s[2:3] offset:896
            0xDC708400u, 0x00020B15u,    // global_store_dword v21, v11, s[2:3] offset:1024
            0xDC708480u, 0x00020C15u,    // global_store_dword v21, v12, s[2:3] offset:1152
            0xDC708500u, 0x00020D15u,    // global_store_dword v21, v13, s[2:3] offset:1280
            0xDC708580u, 0x00020E15u,    // global_store_dword v21, v14, s[2:3] offset:1408
            0xDC708600u, 0x00020F15u,    // global_store_dword v21, v15, s[2:3] offset:1536
            0xDC708680u, 0x00021015u,    // global_store_dword v21, v16, s[2:3] offset:1664
            0xDC708700u, 0x00021115u,    // global_store_dword v21, v17, s[2:3] offset:1792
            0xDC708780u, 0x00021215u,    // global_store_dword v21, v18, s[2:3] offset:1920
            0xBF810000u,                 // s_endpgm
        };
        spec.input_dwords.resize(256);
        spec.output_dword_count = 1024;
        for (uint32_t i = 0; i < 256; ++i)
        {
            spec.input_dwords[i] = hashInput(i);
        }
        const auto& m = spec.input_dwords;
        std::vector<std::vector<uint32_t>> r(32, std::vector<uint32_t>(32, 0u));
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t b = 16u * i;
            for (uint32_t c = 0; c < 4; ++c)
            {
                r[0 + c][i] = unormRef(extractBits(m, b, 8u * c, 8u), 8u);
                r[4 + c][i] = snormRef(extractBits(m, b + 4u, 8u * c, 8u), 8u);
                r[8 + c][i] = smallFloatRef(extractBits(m, b + 8u, 16u * c, 16u), 10u, true);
                r[24 + c][i] = f32ToU32(static_cast<float>(extractBits(m, b + 8u, 8u * c, 8u)));
            }
            for (uint32_t c = 0; c < 3; ++c)
            {
                r[12 + c][i] = unormRef(extractBits(m, b, 10u * c, 10u), 10u);
            }
            r[15][i] = unormRef(extractBits(m, b, 30u, 2u), 2u);
            r[16][i] = smallFloatRef(extractBits(m, b + 12u, 0u, 11u), 6u, false);
            r[17][i] = smallFloatRef(extractBits(m, b + 12u, 11u, 11u), 6u, false);
            r[18][i] = smallFloatRef(extractBits(m, b + 12u, 22u, 10u), 5u, false);
            r[19][i] = unormRef(extractBits(m, b + 4u, 0u, 16u), 16u);
            r[20][i] = unormRef(extractBits(m, b + 4u, 16u, 16u), 16u);
            r[21][i] = extractBits(m, b + 2u, 0u, 8u);
            r[22][i] = extractBits(m, b + 2u, 8u, 8u);
            r[23][i] = static_cast<uint32_t>(static_cast<int32_t>(extractBits(m, b + 6u, 0u, 16u) << 16) >> 16);
            r[28][i] = m[b / 4u];
            r[29][i] = m[b / 4u + 1u];
            r[30][i] = 0u; // channels missing from the format read as 0 (W included)
            r[31][i] = 0u;
        }
        std::vector<uint32_t> expected;
        for (const auto& row : r)
        {
            expected.insert(expected.end(), row.begin(), row.end());
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    uint32_t roundStoreRef(float f, uint32_t bits, bool is_signed)
    {
        const float lo = is_signed ? -1.0f : 0.0f;
        const float maxv = static_cast<float>(is_signed ? ((1u << (bits - 1u)) - 1u) : ((1u << bits) - 1u));
        const double p = static_cast<double>(std::clamp(f, lo, 1.0f)) * static_cast<double>(maxv);
        const int32_t q = static_cast<int32_t>(std::round(p)); // exact product, ties away from zero
        return static_cast<uint32_t>(q) & ((1u << bits) - 1u);
    }

    // Test 18: MUBUF typed access through an inline V#; sub-dword loads and stores; tbuffer conversions.
    bool testMubufTypedSubdword(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "mubuf_typed_subdword";
        spec.sgpr_count = 32u;
        spec.vgpr_count = 24u;
        spec.gfx10_code = {
            0xBE8C0300u,                 // s_mov_b32 s12, s0
            0x870DFF01u, 0x0000FFFFu,    // s_and_b32 s13, s1, 0xffff
            0xBE8E03FFu, 0x00000400u,    // s_mov_b32 s14, 0x400
            0xBE8F03FFu, 0x3103832Eu,    // s_mov_b32 s15, 0x3103832e
            0xBE900302u,                 // s_mov_b32 s16, s2
            0x8711FF03u, 0x0000FFFFu,    // s_and_b32 s17, s3, 0xffff
            0xBE9203FFu, 0x00001000u,    // s_mov_b32 s18, 0x1000
            0xBE9303FFu, 0x31014FACu,    // s_mov_b32 s19, 0x31014fac
            0x34020084u,                 // v_lshlrev_b32_e32 v1, 4, v0
            0x34280082u,                 // v_lshlrev_b32_e32 v20, 2, v0
            0xE00C1000u, 0x80030201u,    // buffer_load_format_xyzw v[2:5], v1, s[12:15], 0 offen
            0xE0241005u, 0x80030601u,    // buffer_load_sbyte v6, v1, s[12:15], 0 offen offset:5
            0xE0281006u, 0x80030701u,    // buffer_load_ushort v7, v1, s[12:15], 0 offen offset:6
            0xE0301008u, 0x80030801u,    // buffer_load_dword v8, v1, s[12:15], 0 offen offset:8
            0xE0841003u, 0x80030801u,    // buffer_load_ubyte_d16_hi v8, v1, s[12:15], 0 offen offset:3
            0xE030100Cu, 0x80030901u,    // buffer_load_dword v9, v1, s[12:15], 0 offen offset:12
            0xBF8C3F70u,                 // s_waitcnt vmcnt(0)
            0x7E142309u,                 // v_cvt_f32_ubyte0_e32 v10, v9
            0x7E162509u,                 // v_cvt_f32_ubyte1_e32 v11, v9
            0x7E182709u,                 // v_cvt_f32_ubyte2_e32 v12, v9
            0x7E1A2909u,                 // v_cvt_f32_ubyte3_e32 v13, v9
            0x101414FFu, 0x3BA3D70Au,    // v_mul_f32_e32 v10, 0x3ba3d70a, v10
            0x101616FFu, 0x3BA3D70Au,    // v_mul_f32_e32 v11, 0x3ba3d70a, v11
            0x101818FFu, 0xBBA3D70Au,    // v_mul_f32_e32 v12, 0xbba3d70a, v12
            0x101A1AFFu, 0x3C23D70Au,    // v_mul_f32_e32 v13, 0x3c23d70a, v13
            0xDC708000u, 0x00020214u,    // global_store_dword v20, v2, s[2:3]
            0xDC708080u, 0x00020314u,    // global_store_dword v20, v3, s[2:3] offset:128
            0xDC708100u, 0x00020414u,    // global_store_dword v20, v4, s[2:3] offset:256
            0xDC708180u, 0x00020514u,    // global_store_dword v20, v5, s[2:3] offset:384
            0xDC708200u, 0x00020614u,    // global_store_dword v20, v6, s[2:3] offset:512
            0xDC708280u, 0x00020714u,    // global_store_dword v20, v7, s[2:3] offset:640
            0xDC708300u, 0x00020814u,    // global_store_dword v20, v8, s[2:3] offset:768
            0x4A2A28FFu, 0x00000380u,    // v_add_nc_u32_e32 v21, 0x380, v20
            0x342C0084u,                 // v_lshlrev_b32_e32 v22, 4, v0
            0x4A2C2CFFu, 0x00000400u,    // v_add_nc_u32_e32 v22, 0x400, v22
            0xE9C71000u, 0x80040A16u,    // tbuffer_store_format_xyzw v[10:13], v22, s[16:19], 0 format:[BUF_FMT_8_8_8_8_UNORM] offen
            0xE8ED1004u, 0x80040A16u,    // tbuffer_store_format_xy v[10:11], v22, s[16:19], 0 format:[BUF_FMT_16_16_FLOAT] offen offset:4
            0xE99F1008u, 0x80040A16u,    // tbuffer_store_format_xyzw v[10:13], v22, s[16:19], 0 format:[BUF_FMT_2_10_10_10_SNORM] offen offset:8
            0xE060100Cu, 0x80040916u,    // buffer_store_byte v9, v22, s[16:19], 0 offen offset:12
            0xE068100Eu, 0x80040916u,    // buffer_store_short v9, v22, s[16:19], 0 offen offset:14
            0xE064100Du, 0x80040916u,    // buffer_store_byte_d16_hi v9, v22, s[16:19], 0 offen offset:13
            0xBF810000u,                 // s_endpgm
        };
        spec.input_dwords.resize(256);
        spec.output_dword_count = 768;
        for (uint32_t i = 0; i < 256; ++i)
        {
            spec.input_dwords[i] = hashInput(i);
        }
        const auto& m = spec.input_dwords;
        std::vector<uint32_t> expected(768, 0u);
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t b = 16u * i;
            // V# word3 0x3103832E: BUF_FMT_8_8_8_8_UNORM, DST_SEL = (Z, Y, X, 1).
            expected[0 * 32 + i] = unormRef(extractBits(m, b, 16u, 8u), 8u);
            expected[1 * 32 + i] = unormRef(extractBits(m, b, 8u, 8u), 8u);
            expected[2 * 32 + i] = unormRef(extractBits(m, b, 0u, 8u), 8u);
            expected[3 * 32 + i] = 0x3F800000u;
            expected[4 * 32 + i] = static_cast<uint32_t>(static_cast<int32_t>(extractBits(m, b + 5u, 0u, 8u) << 24) >> 24);
            expected[5 * 32 + i] = extractBits(m, b + 6u, 0u, 16u);
            expected[6 * 32 + i] = (m[b / 4u + 2u] & 0xFFFFu) | (extractBits(m, b + 3u, 0u, 8u) << 16);

            const uint32_t v9 = m[b / 4u + 3u];
            const float f[4] = {static_cast<float>(v9 & 0xFFu) * u32ToF32(0x3BA3D70Au),
                                static_cast<float>((v9 >> 8) & 0xFFu) * u32ToF32(0x3BA3D70Au),
                                static_cast<float>((v9 >> 16) & 0xFFu) * u32ToF32(0xBBA3D70Au),
                                static_cast<float>(v9 >> 24) * u32ToF32(0x3C23D70Au)};
            uint32_t w0 = 0;
            for (uint32_t c = 0; c < 4; ++c)
            {
                w0 |= roundStoreRef(f[c], 8u, false) << (8u * c);
            }
            const uint32_t w1 = static_cast<uint32_t>(f32ToF16Rtz(f[0])) | (static_cast<uint32_t>(f32ToF16Rtz(f[1])) << 16);
            const uint32_t w2 = roundStoreRef(f[0], 10u, true) | (roundStoreRef(f[1], 10u, true) << 10) |
                                (roundStoreRef(f[2], 10u, true) << 20) | (roundStoreRef(f[3], 2u, true) << 30);
            const uint32_t w3 = (v9 & 0xFFu) | (((v9 >> 16) & 0xFFu) << 8) | ((v9 & 0xFFFFu) << 16);
            expected[256 + 4 * i + 0] = w0;
            expected[256 + 4 * i + 1] = w1;
            expected[256 + 4 * i + 2] = w2;
            expected[256 + 4 * i + 3] = w3;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 19: v_readfirstlane_b32 descriptor-style waterfall loop (per-lane s_buffer_load offset) under a
    // partial EXEC mask. The translator collapses the loop to one NonUniform iteration per lane.
    bool testReadfirstlaneWaterfall(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "readfirstlane_waterfall";
        spec.sgpr_count = 32u;
        spec.gfx10_code = {
            0x34020082u,                 // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u,    // global_load_dword v2, v1, s[0:1]
            0xBE8C0300u,                 // s_mov_b32 s12, s0
            0x870DFF01u, 0x0000FFFFu,    // s_and_b32 s13, s1, 0xffff
            0xBE8E03FFu, 0x00000400u,    // s_mov_b32 s14, 0x400
            0xBE8F03FFu, 0x31014000u,    // s_mov_b32 s15, 0x31014000
            0xBF8C3F70u,                 // s_waitcnt vmcnt(0)
            0x36060487u,                 // v_and_b32_e32 v3, 7, v2
            0x7E0802FFu, 0xDEAD0000u,    // v_mov_b32_e32 v4, 0xdead0000
            0xBE94037Eu,                 // s_mov_b32 s20, exec_lo
            0xBEFE03FFu, 0x7FFFBFFFu,    // s_mov_b32 exec_lo, 0x7fffbfff
            0x7E2A0503u,                 // v_readfirstlane_b32 s21, v3
            0x7D840615u,                 // v_cmp_eq_u32_e32 vcc_lo, s21, v3
            0xBE963C6Au,                 // s_and_saveexec_b32 s22, vcc_lo
            0x8F178215u,                 // s_lshl_b32 s23, s21, 2
            0xF4200606u, 0x2E000100u,    // s_buffer_load_dword s24, s[12:15], s23 offset:0x100
            0xBF8CC07Fu,                 // s_waitcnt lgkmcnt(0)
            0x4A080018u,                 // v_add_nc_u32_e32 v4, s24, v0
            0x897E167Eu,                 // s_xor_b32 exec_lo, exec_lo, s22
            0xBF89FFF6u,                 // s_cbranch_execnz -10 (back to v_readfirstlane_b32)
            0xBEFE0314u,                 // s_mov_b32 exec_lo, s20
            0xDC708000u, 0x00020401u,    // global_store_dword v1, v4, s[2:3]
            0xBF810000u,                 // s_endpgm
        };
        spec.input_dwords.resize(128);
        spec.output_dword_count = 32;
        for (uint32_t i = 0; i < 128; ++i)
        {
            spec.input_dwords[i] = hashInput(i);
        }
        const uint64_t exec = 0x7FFFBFFFu;
        std::vector<uint32_t> expected(32, kDead);
        for (uint32_t i = 0; i < 32; ++i)
        {
            if (laneOn(exec, i))
            {
                expected[i] = spec.input_dwords[64u + (spec.input_dwords[i] & 7u)] + i;
            }
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // The same waterfall in the v_cmpx / s_andn2_wrexec form compilers emit for descriptor indices. It runs as one
    // trip of identity lanes, and the emitter drops its back edge (ResourcePlan::single_trip_branches).
    bool testWaterfallCmpxWrexec(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "waterfall_cmpx_wrexec";
        spec.sgpr_count = 32u;
        spec.gfx10_code = {
            0x34020082u,                 // [ 0] v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u,    // [ 1] global_load_dword v2, v1, s[0:1]
            0xBE8C0300u,                 // [ 3] s_mov_b32 s12, s0
            0x870DFF01u, 0x0000FFFFu,    // [ 4] s_and_b32 s13, s1, 0xffff
            0xBE8E03FFu, 0x00000400u,    // [ 6] s_mov_b32 s14, 0x400
            0xBE8F03FFu, 0x31014000u,    // [ 8] s_mov_b32 s15, 0x31014000
            0xBF8C3F70u,                 // [10] s_waitcnt vmcnt(0)
            0x36060487u,                 // [11] v_and_b32_e32 v3, 7, v2
            0x7E0802FFu, 0xDEAD0000u,    // [12] v_mov_b32_e32 v4, 0xdead0000
            0xBE94037Eu,                 // [14] s_mov_b32 s20, exec_lo
            0xBEFE03FFu, 0x7FFFBFFFu,    // [15] s_mov_b32 exec_lo, 0x7fffbfff
            0xBE99037Eu,                 // [17] s_mov_b32 s25, exec_lo
            0x7E2A0503u,                 // [18] LOOP: v_readfirstlane_b32 s21, v3
            0x7DA40615u,                 // [19] v_cmpx_eq_u32_e32 s21, v3
            0x8F178215u,                 // [20] s_lshl_b32 s23, s21, 2
            0xF4200606u, 0x2E000100u,    // [21] s_buffer_load_dword s24, s[12:15], s23 offset:0x100
            0xBF8CC07Fu,                 // [23] s_waitcnt lgkmcnt(0)
            0x4A080018u,                 // [24] v_add_nc_u32_e32 v4, s24, v0
            0xBE994719u,                 // [25] s_andn2_wrexec_b32 s25, s25
            0xBF89FFF7u,                 // [26] s_cbranch_execnz LOOP
            0xBEFE0314u,                 // [27] s_mov_b32 exec_lo, s20
            0xDC708000u, 0x00020401u,    // [28] global_store_dword v1, v4, s[2:3]
            0xBF810000u,                 // [30] s_endpgm
        };
        spec.input_dwords.resize(128);
        spec.output_dword_count = 32;
        for (uint32_t i = 0; i < 128; ++i)
        {
            spec.input_dwords[i] = hashInput(i);
        }
        const uint64_t exec = 0x7FFFBFFFu;
        std::vector<uint32_t> expected(32, kDead);
        for (uint32_t i = 0; i < 32; ++i)
        {
            if (laneOn(exec, i))
            {
                expected[i] = spec.input_dwords[64u + (spec.input_dwords[i] & 7u)] + i;
            }
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 20: s_getpc_b64-relative s_load_dwordx4 of a constant table embedded after s_endpgm.
    bool testGetpcConstantTable(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "getpc_constant_table";
        spec.sgpr_count = 32u;
        spec.gfx10_code = {
            0xBE8A1F00u,                 // s_getpc_b64 s[10:11]
            0x800AB40Au,                 // s_add_u32 s10, s10, 52
            0x820B800Bu,                 // s_addc_u32 s11, s11, 0
            0xF4080305u, 0xFA000000u,    // s_load_dwordx4 s[12:15], s[10:11], 0x0
            0x34020082u,                 // v_lshlrev_b32_e32 v1, 2, v0
            0xBF8CC07Fu,                 // s_waitcnt lgkmcnt(0)
            0x4A06000Cu,                 // v_add_nc_u32_e32 v3, s12, v0
            0x3A06060Du,                 // v_xor_b32_e32 v3, s13, v3
            0x4A06060Eu,                 // v_add_nc_u32_e32 v3, s14, v3
            0x3A06060Fu,                 // v_xor_b32_e32 v3, s15, v3
            0xDC708000u, 0x00020301u,    // global_store_dword v1, v3, s[2:3]
            0xBF810000u,                 // s_endpgm
            0x13579BDFu, 0x2468ACE0u, 0xCAFEF00Du, 0x0BADBEEFu, // constant table (code bytes 56..71)
        };
        spec.output_dword_count = 32;
        std::vector<uint32_t> expected(32);
        for (uint32_t i = 0; i < 32; ++i)
        {
            expected[i] = (((0x13579BDFu + i) ^ 0x2468ACE0u) + 0xCAFEF00Du) ^ 0x0BADBEEFu;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Deterministic test data (xorshift32).
    struct TestRng
    {
        uint32_t s{0x2545F491u};
        uint32_t next() noexcept
        {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            return s;
        }
    };

    uint32_t lo16(uint32_t v) noexcept { return v & 0xFFFFu; }
    uint32_t hi16(uint32_t v) noexcept { return v >> 16; }
    int32_t sext16(uint32_t v) noexcept { return static_cast<int16_t>(static_cast<uint16_t>(v)); }

    // A 16-bit VALU result replaces one half of the destination; the other half keeps its old bits.
    uint32_t writeHalf(uint32_t old_val, uint32_t result, bool high) noexcept
    {
        return high ? ((old_val & 0xFFFFu) | ((result & 0xFFFFu) << 16)) : ((old_val & 0xFFFF0000u) | (result & 0xFFFFu));
    }

    // Test 21: VOP3 16-bit integer ALU; shift masking, op_sel, saturation, untouched destination half.
    bool testValu16Int(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "valu16_int_opsel_clamp";
        spec.vgpr_count = 16u;
        spec.gfx10_code = {
            0x34040082u,              // v_lshlrev_b32_e32 v2, 2, v0
            0xDC308000u, 0x03000002u, // global_load_dword v3, v2, s[0:1]
            0xDC308080u, 0x05000002u, // global_load_dword v5, v2, s[0:1] offset:128
            0xDC308100u, 0x07000002u, // global_load_dword v7, v2, s[0:1] offset:256
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD707000Au, 0x00020B03u, // v_lshrrev_b16 v10, v3, v5
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD707580Au, 0x00020B03u, // v_lshrrev_b16 v10, v3, v5 op_sel:[1,1,1]
            0xDC708080u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:128
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD714100Au, 0x00020B03u, // v_lshlrev_b16 v10, v3, v5 op_sel:[0,1,0]
            0xDC708100u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:256
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD708480Au, 0x00020B03u, // v_ashrrev_i16 v10, v3, v5 op_sel:[1,0,1]
            0xDC708180u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:384
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD703800Au, 0x00020B03u, // v_add_nc_u16 v10, v3, v5 clamp
            0xDC708200u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:512
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD704800Au, 0x00020B03u, // v_sub_nc_u16 v10, v3, v5 clamp
            0xDC708280u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:640
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD70D900Au, 0x00020B03u, // v_add_nc_i16 v10, v3, v5 op_sel:[0,1,0] clamp
            0xDC708300u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:768
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD70E800Au, 0x00020B03u, // v_sub_nc_i16 v10, v3, v5 clamp
            0xDC708380u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:896
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD705480Au, 0x00020B03u, // v_mul_lo_u16 v10, v3, v5 op_sel:[1,0,1]
            0xDC708400u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1024
            0x7E140303u,              // v_mov_b32_e32 v10, v3
            0xD740700Au, 0x041E0B03u, // v_mad_u16 v10, v3, v5, v7 op_sel:[0,1,1,1]
            0xDC708480u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1152
            0x7E140303u,              // v_mov_b32_e32 v10, v3
            0xD75E800Au, 0x041E0B03u, // v_mad_i16 v10, v3, v5, v7 clamp
            0xDC708500u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1280
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD70A180Au, 0x00020B03u, // v_max_i16 v10, v3, v5 op_sel:[1,1,0]
            0xDC708580u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1408
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD70B000Au, 0x00020B03u, // v_min_u16 v10, v3, v5
            0xDC708600u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1536
            0x7E140305u,              // v_mov_b32_e32 v10, v5
            0xD758280Au, 0x041E0B03u, // v_med3_i16 v10, v3, v5, v7 op_sel:[1,0,1,0]
            0xDC708680u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1664
            0x7E140305u,              // v_mov_b32_e32 v10, v5
            0xD756000Au, 0x041E0B03u, // v_max3_u16 v10, v3, v5, v7
            0xDC708700u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1792
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD707000Au, 0x00020A04u, // v_lshrrev_b16 v10, s4, v5
            0xDC708780u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1920
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD703000Au, 0x000206F8u, // v_add_nc_u16 v10, 0.15915494 (inline 0xF8), v3
            0x4A0404FFu, 0x00000800u, // v_add_nc_u32_e32 v2, 0x800, v2
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD705800Au, 0x00020B03u, // v_mul_lo_u16 v10, v3, v5 clamp
            0xDC708080u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:128
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD740800Au, 0x041E0B03u, // v_mad_u16 v10, v3, v5, v7 clamp
            0xDC708100u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:256
            0xBF810000u,              // s_endpgm
        };
        constexpr uint32_t kOps = 19;
        spec.params = {0x0003000Bu, 0u, 0u, 0u};
        spec.input_dwords.resize(96);
        spec.output_dword_count = 32u * kOps;

        TestRng rng{};
        for (uint32_t i = 0; i < 96; ++i)
        {
            spec.input_dwords[i] = rng.next();
        }
        // Edge lanes: saturation boundaries and shift counts 15/16/31.
        const uint32_t edge_a[] = {0xFFFF0001u, 0x00007FFFu, 0x8000FFFFu, 0x0010000Fu, 0x001F0010u, 0x7FFF8000u};
        const uint32_t edge_b[] = {0x0001FFFFu, 0x00000001u, 0x7FFF0001u, 0x80008000u, 0xFFFF7FFFu, 0x00018000u};
        for (uint32_t i = 0; i < std::size(edge_a); ++i)
        {
            spec.input_dwords[i] = edge_a[i];
            spec.input_dwords[32u + i] = edge_b[i];
        }

        auto usat = [](int64_t v) { return static_cast<uint32_t>(std::clamp<int64_t>(v, 0, 0xFFFF)); };
        auto ssat = [](int64_t v) { return static_cast<uint32_t>(std::clamp<int64_t>(v, -32768, 32767)) & 0xFFFFu; };
        auto med3 = [](int64_t x, int64_t y, int64_t z) { return std::max(std::min(x, y), std::min(std::max(x, y), z)); };

        std::vector<uint32_t> expected(spec.output_dword_count);
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t a = spec.input_dwords[i];
            const uint32_t b = spec.input_dwords[32u + i];
            const uint32_t c = spec.input_dwords[64u + i];
            const uint32_t r[kOps] = {
                writeHalf(c, lo16(b) >> (a & 15u), false),
                writeHalf(c, hi16(b) >> (hi16(a) & 15u), true),
                writeHalf(c, hi16(b) << (a & 15u), false),
                writeHalf(c, static_cast<uint32_t>(sext16(b) >> (hi16(a) & 15u)), true),
                writeHalf(c, usat(int64_t{lo16(a)} + lo16(b)), false),
                writeHalf(c, usat(int64_t{lo16(a)} - lo16(b)), false),
                writeHalf(c, ssat(int64_t{sext16(a)} + sext16(hi16(b))), false),
                writeHalf(c, ssat(int64_t{sext16(a)} - sext16(b)), false),
                writeHalf(c, hi16(a) * lo16(b), true),
                writeHalf(a, lo16(a) * hi16(b) + hi16(c), true),
                writeHalf(a, ssat(int64_t{sext16(a)} * sext16(b) + sext16(c)), false),
                writeHalf(c, static_cast<uint32_t>(std::max(sext16(hi16(a)), sext16(hi16(b)))), false),
                writeHalf(c, std::min(lo16(a), lo16(b)), false),
                writeHalf(b, static_cast<uint32_t>(med3(sext16(hi16(a)), sext16(b), sext16(hi16(c)))), false),
                writeHalf(b, std::max({lo16(a), lo16(b), lo16(c)}), false),
                writeHalf(c, lo16(b) >> (spec.params[0] & 15u), false),
                writeHalf(c, 0xF983u + lo16(a), false), // inline float: low half of the f32 pattern 0x3E22F983
                writeHalf(c, lo16(a) * lo16(b), false), // CLAMP has no effect on v_mul_lo_u16 (hardware)
                writeHalf(c, usat(int64_t{lo16(a)} * lo16(b) + lo16(c)), false),
            };
            for (uint32_t k = 0; k < kOps; ++k)
            {
                expected[32u * k + i] = r[k];
            }
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Integer dot products: lane signs, CLAMP saturation, op_sel, inline constants and v_dot4c_i32_i8.
    bool testIntegerDot(std::string_view preferred_vk)
    {
        struct DotOp
        {
            uint32_t dw0;
            uint32_t dw1; // 0 = VOP2 (one dword)
            uint32_t literal{0};
            bool has_literal{false};
        };
        // VOP3P: dw0 [13:11] op_sel, [14] op_sel_hi[2], [15] clamp; dw1 [28:27] op_sel_hi[1:0].
        const DotOp ops[] = {
            {0xCC16400Au, 0x1C1E0B03u},                    // v_dot4_i32_i8 v10, v3, v5, v7
            {0xCC16C00Au, 0x1C1E0B03u},                    // v_dot4_i32_i8 v10, v3, v5, v7 clamp
            {0xCC17400Au, 0x1C1E0B03u},                    // v_dot4_u32_u8 v10, v3, v5, v7
            {0xCC17C00Au, 0x1C1E0B03u},                    // v_dot4_u32_u8 v10, v3, v5, v7 clamp
            {0xCC18400Au, 0x1C1E0B03u},                    // v_dot8_i32_i4 v10, v3, v5, v7
            {0xCC18C00Au, 0x1C1E0B03u},                    // v_dot8_i32_i4 v10, v3, v5, v7 clamp
            {0xCC19C00Au, 0x1C1E0B03u},                    // v_dot8_u32_u4 v10, v3, v5, v7 clamp
            {0xCC14400Au, 0x1C1E0B03u},                    // v_dot2_i32_i16 v10, v3, v5, v7
            {0xCC14C00Au, 0x1C1E0B03u},                    // v_dot2_i32_i16 v10, v3, v5, v7 clamp
            {0xCC15C00Au, 0x1C1E0B03u},                    // v_dot2_u32_u16 v10, v3, v5, v7 clamp
            {0xCC14480Au, 0x141E0B03u},                    // v_dot2_i32_i16 ... op_sel:[1,0,0] op_sel_hi:[0,1,1]
            {0xCC16500Au, 0x0C1E0B03u},                    // v_dot4_i32_i8 ... op_sel:[0,1,0] op_sel_hi:[1,0,1]
            {0xCC16500Au, 0x0C1DFF03u, 0x0302FB02u, true}, // v_dot4_i32_i8 v10, v3, lit, v7 op_sel:[0,1,0] op_sel_hi:[1,0,1]
            {0xCC16400Au, 0x0C1DFF03u, 0x0302FB02u, true}, // v_dot4_i32_i8 v10, v3, lit, v7 op_sel_hi:[1,0,1]
            {0xCC16400Au, 0x1C1D8103u},                    // v_dot4_i32_i8 v10, v3, 64, v7
            {0xCC16400Au, 0x0C1D8103u},                    // v_dot4_i32_i8 v10, v3, 64, v7 op_sel_hi:[1,0,1]
            {0xCC16400Au, 0x1C1DE903u},                    // v_dot4_i32_i8 v10, v3, 2.0, v7
            {0xCC16400Au, 0x0C1DE903u},                    // v_dot4_i32_i8 v10, v3, 2.0, v7 op_sel_hi:[1,0,1]
            {0xCC16400Au, 0x1C1D8D03u},                    // v_dot4_i32_i8 v10, v3, -6, v7
            {0xCC16400Au, 0x0C1D8D03u},                    // v_dot4_i32_i8 v10, v3, -6, v7 op_sel_hi:[1,0,1]
            {0xCC16C00Au, 0x18120B03u},                    // v_dot4_i32_i8 v10, v3, v5, s4 clamp
            {0x1A140B03u, 0u},                             // v_dot4c_i32_i8 v10, v3, v5
            {0x1A140AC0u, 0u},                             // v_dot4c_i32_i8 v10, 64, v5
            {0x1A140AF4u, 0u},                             // v_dot4c_i32_i8 v10, 2.0, v5
            {0x1A140A04u, 0u},                             // v_dot4c_i32_i8 v10, s4, v5
        };
        constexpr uint32_t kOps = static_cast<uint32_t>(std::size(ops));

        DispatchSpec spec{};
        spec.name = "integer_dot_opsel_clamp";
        spec.vgpr_count = 16u;
        spec.gfx10_code = {
            0x34040082u,              // v_lshlrev_b32_e32 v2, 2, v0
            0xDC308000u, 0x03000002u, // global_load_dword v3, v2, s[0:1]
            0xDC308080u, 0x05000002u, // global_load_dword v5, v2, s[0:1] offset:128
            0xDC308100u, 0x07000002u, // global_load_dword v7, v2, s[0:1] offset:256
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
        };
        for (uint32_t k = 0; k < kOps; ++k)
        {
            if (k == 16u)
            {
                spec.gfx10_code.insert(spec.gfx10_code.end(), {0x4A0404FFu, 0x00000800u}); // v_add_nc_u32 v2, 0x800, v2
            }
            spec.gfx10_code.push_back(0x7E140307u); // v_mov_b32_e32 v10, v7
            spec.gfx10_code.push_back(ops[k].dw0);
            if (ops[k].dw1 != 0u)
            {
                spec.gfx10_code.push_back(ops[k].dw1);
            }
            if (ops[k].has_literal)
            {
                spec.gfx10_code.push_back(ops[k].literal);
            }
            // global_store_dword v2, v10, s[2:3] offset:128 * (k % 16)
            spec.gfx10_code.insert(spec.gfx10_code.end(), {0xDC708000u | (128u * (k % 16u)), 0x00020A02u});
        }
        spec.gfx10_code.push_back(0xBF810000u); // s_endpgm
        spec.params = {0x7FFFFFF0u, 0u, 0u, 0u};
        spec.input_dwords.resize(96);
        spec.output_dword_count = 32u * kOps;

        TestRng rng{};
        for (uint32_t i = 0; i < 96; ++i)
        {
            spec.input_dwords[i] = rng.next();
        }
        // Edge lanes: extreme lanes and accumulators at the saturation boundaries, including the one i16 case whose
        // two products alone overflow i32.
        const uint32_t edge_a[] = {0x80808080u, 0x7F7F7F7Fu, 0xFFFFFFFFu, 0x80008000u, 0x80008000u,
                                   0x88888888u, 0x80808080u, 0xFFFFFFFFu, 0x7FFF7FFFu};
        const uint32_t edge_b[] = {0x80808080u, 0x7F7F7F7Fu, 0xFFFFFFFFu, 0x80008000u, 0x80008000u,
                                   0x88888888u, 0x7F7F7F7Fu, 0xFFFFFFFFu, 0x80018001u};
        const uint32_t edge_c[] = {0x7FFFFFF0u, 0x80000010u, 0xFFFFFFF0u, 0x00000000u, 0xFFFFFFFFu,
                                   0x7FFFFFFFu, 0x80000000u, 0x00000005u, 0x80000001u};
        for (uint32_t i = 0; i < std::size(edge_a); ++i)
        {
            spec.input_dwords[i] = edge_a[i];
            spec.input_dwords[32u + i] = edge_b[i];
            spec.input_dwords[64u + i] = edge_c[i];
        }

        // op_sel / op_sel_hi: which 16-bit half of a source feeds the low and the high half.
        auto sel = [](uint32_t v, bool lo_from_hi, bool hi_from_hi) {
            const uint32_t lo = lo_from_hi ? (v >> 16) : (v & 0xFFFFu);
            const uint32_t hi = hi_from_hi ? (v >> 16) : (v & 0xFFFFu);
            return lo | (hi << 16);
        };
        auto lanes = [](uint32_t a, uint32_t b, uint32_t bits, bool is_signed) {
            const uint32_t m = (bits == 32u) ? 0xFFFFFFFFu : (1u << bits) - 1u;
            const int64_t half = int64_t{1} << (bits - 1u);
            int64_t sum = 0;
            for (uint32_t s = 0; s < 32u; s += bits)
            {
                int64_t x = (a >> s) & m;
                int64_t y = (b >> s) & m;
                if (is_signed)
                {
                    x = (x ^ half) - half;
                    y = (y ^ half) - half;
                }
                sum += x * y;
            }
            return sum;
        };
        auto sdot = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t bits, bool clamp) {
            const int64_t r = lanes(a, b, bits, true) + static_cast<int32_t>(c);
            return static_cast<uint32_t>(clamp ? std::clamp<int64_t>(r, INT32_MIN, INT32_MAX) : r);
        };
        auto udot = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t bits, bool clamp) {
            const int64_t r = lanes(a, b, bits, false) + int64_t{c};
            return static_cast<uint32_t>(clamp ? std::min<int64_t>(r, 0xFFFFFFFFll) : r);
        };

        std::vector<uint32_t> expected(spec.output_dword_count);
        const uint32_t s4 = spec.params[0];
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t a = spec.input_dwords[i];
            const uint32_t b = spec.input_dwords[32u + i];
            const uint32_t c = spec.input_dwords[64u + i];
            const uint32_t r[kOps] = {
                sdot(a, b, c, 8, false),
                sdot(a, b, c, 8, true),
                udot(a, b, c, 8, false),
                udot(a, b, c, 8, true),
                sdot(a, b, c, 4, false),
                sdot(a, b, c, 4, true),
                udot(a, b, c, 4, true),
                sdot(a, b, c, 16, false),
                sdot(a, b, c, 16, true),
                udot(a, b, c, 16, true),
                sdot(sel(a, true, false), b, c, 16, false),
                sdot(a, sel(b, true, false), c, 8, false),
                sdot(a, sel(0x0302FB02u, true, false), c, 8, false),
                sdot(a, sel(0x0302FB02u, false, false), c, 8, false),
                sdot(a, 64u, c, 8, false),
                sdot(a, sel(64u, false, false), c, 8, false),
                sdot(a, 0x40000000u, c, 8, false),
                sdot(a, sel(0x40000000u, false, false), c, 8, false),
                sdot(a, 0xFFFFFFFAu, c, 8, false),
                sdot(a, sel(0xFFFFFFFAu, false, false), c, 8, false),
                sdot(a, b, s4, 8, true),
                sdot(a, b, c, 8, false),
                sdot(64u, b, c, 8, false),
                sdot(0x40000000u, b, c, 8, false),
                sdot(s4, b, c, 8, false),
            };
            for (uint32_t k = 0; k < kOps; ++k)
            {
                expected[32u * k + i] = r[k];
            }
        }
        bool ok = verifyCase(spec, expected, preferred_vk);
        spec.name = "integer_dot_expanded";
        spec.compile_opts.features.integer_dot_product = false;
        ok &= verifyCase(spec, expected, preferred_vk);
        return ok;
    }

    double f16ToDouble(uint32_t h) noexcept
    {
        const double sign = ((h >> 15) & 1u) != 0u ? -1.0 : 1.0;
        const uint32_t e = (h >> 10) & 0x1Fu;
        const uint32_t m = h & 0x3FFu;
        if (e == 0x1Fu)
        {
            return m != 0u ? std::nan("") : sign * INFINITY;
        }
        if (e == 0u)
        {
            return sign * std::ldexp(static_cast<double>(m), -24);
        }
        return sign * std::ldexp(static_cast<double>(m | 0x400u), static_cast<int>(e) - 25);
    }

    // Round-to-nearest-even binary16 of a finite or infinite double (denormals and overflow included).
    uint32_t doubleToF16(double d) noexcept
    {
        const uint32_t sign = std::signbit(d) ? 0x8000u : 0u;
        const double a = std::fabs(d);
        if (std::isinf(a))
        {
            return sign | 0x7C00u;
        }
        if (a < std::ldexp(1.0, -14))
        {
            // Denormal range: units of 2^-24; 1024 units carries into the smallest normal.
            return sign | static_cast<uint32_t>(std::nearbyint(std::ldexp(a, 24)));
        }
        int e = 0;
        const double m = std::frexp(a, &e); // a = m * 2^e, m in [0.5, 1)
        int exp = e - 1;
        double t = std::nearbyint((m * 2.0 - 1.0) * 1024.0);
        if (t >= 1024.0)
        {
            t = 0.0;
            ++exp;
        }
        if (exp + 15 >= 31)
        {
            return sign | 0x7C00u;
        }
        return sign | (static_cast<uint32_t>(exp + 15) << 10) | static_cast<uint32_t>(t);
    }

    bool f16IsNan(uint32_t h) noexcept { return (h & 0x7FFFu) > 0x7C00u; }

    // GFX10.3 f16 transcendentals are correctly rounded (exhaustively verified). A NaN input is returned quieted
    // with sign and payload; an invalid operation returns 0xFE00.
    uint32_t refF16Unary(uint32_t op, uint32_t h) noexcept
    {
        constexpr uint32_t kInvalid = 0xFE00u;
        if (f16IsNan(h))
        {
            return h | 0x0200u;
        }
        const double x = f16ToDouble(h);
        switch (op)
        {
        case 0: return doubleToF16(1.0 / x); // rcp: 1/+-0 = +-inf, 1/+-inf = +-0
        case 1:
            if (x == 0.0) return doubleToF16(1.0 / x);
            return x < 0.0 ? kInvalid : doubleToF16(1.0 / std::sqrt(x));
        case 2: return x < 0.0 ? kInvalid : doubleToF16(std::sqrt(x)); // sqrt(-0) = -0
        case 3: return doubleToF16(std::exp2(x));
        case 4:
            if (x == 0.0) return 0xFC00u;
            return x < 0.0 ? kInvalid : doubleToF16(std::log2(x));
        case 5: return doubleToF16(std::floor(x));
        case 6: return doubleToF16(std::ceil(x));
        case 7: return doubleToF16(std::trunc(x));
        default: return doubleToF16(std::nearbyint(x));
        }
    }

    // CLAMP output modifier: [0, 1], and NaN and -0 become +0 (it is not IEEE).
    uint32_t refF16Clamp(uint32_t h) noexcept
    {
        if (f16IsNan(h) || (h & 0x7FFFu) == 0u)
        {
            return 0u;
        }
        return doubleToF16(std::clamp(f16ToDouble(h), 0.0, 1.0));
    }

    // Test 22: every f16 input through v_rcp/rsq/sqrt/exp/log/floor/ceil/trunc/rndne, CLAMP and neg/abs forms;
    // the upper destination half must survive.
    bool testF16UnaryExhaustive(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "f16_unary_exhaustive";
        spec.gfx10_code = {
            0x8F098508u,              // s_lshl_b32 s9, s8, 5
            0x4A020009u,              // v_add_nc_u32_e32 v1, s9, v0
            0x34040282u,              // v_lshlrev_b32_e32 v2, 2, v1
            0xDC308000u, 0x03000002u, // global_load_dword v3, v2, s[0:1]
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0x7E140303u,              // v_mov_b32_e32 v10, v3
            0x7E14A903u,              // v_rcp_f16_e32 v10, v3
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00040000u, // v_add_nc_u32_e32 v2, 0x40000, v2
            0x7E140303u,              // v_mov_b32_e32 v10, v3
            0x7E14AD03u,              // v_rsq_f16_e32 v10, v3
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00040000u, // v_add_nc_u32_e32 v2, 0x40000, v2
            0x7E140303u,              // v_mov_b32_e32 v10, v3
            0x7E14AB03u,              // v_sqrt_f16_e32 v10, v3
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00040000u, // v_add_nc_u32_e32 v2, 0x40000, v2
            0x7E140303u,              // v_mov_b32_e32 v10, v3
            0x7E14B103u,              // v_exp_f16_e32 v10, v3
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00040000u, // v_add_nc_u32_e32 v2, 0x40000, v2
            0x7E140303u,              // v_mov_b32_e32 v10, v3
            0x7E14AF03u,              // v_log_f16_e32 v10, v3
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00040000u, // v_add_nc_u32_e32 v2, 0x40000, v2
            0x7E140303u,              // v_mov_b32_e32 v10, v3
            0x7E14B703u,              // v_floor_f16_e32 v10, v3
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00040000u, // v_add_nc_u32_e32 v2, 0x40000, v2
            0x7E140303u,              // v_mov_b32_e32 v10, v3
            0x7E14B903u,              // v_ceil_f16_e32 v10, v3
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00040000u, // v_add_nc_u32_e32 v2, 0x40000, v2
            0x7E140303u,              // v_mov_b32_e32 v10, v3
            0x7E14BB03u,              // v_trunc_f16_e32 v10, v3
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00040000u, // v_add_nc_u32_e32 v2, 0x40000, v2
            0x7E140303u,              // v_mov_b32_e32 v10, v3
            0x7E14BD03u,              // v_rndne_f16_e32 v10, v3
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00040000u, // v_add_nc_u32_e32 v2, 0x40000, v2
            0x7E140303u,              // v_mov_b32_e32 v10, v3
            0xD5D5800Au, 0x00000103u, // v_sqrt_f16_e64 v10, v3 clamp
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00040000u, // v_add_nc_u32_e32 v2, 0x40000, v2
            0x7E140303u,              // v_mov_b32_e32 v10, v3
            0xD5D4010Au, 0x28000103u, // v_rcp_f16_e64 v10, -|v3| mul:2
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0xBF810000u,              // s_endpgm
        };
        constexpr uint32_t kLanes = 65536;
        constexpr uint32_t kOps = 11;
        spec.grid_size = {kLanes / 32u, 1u, 1u};
        spec.input_dwords.resize(kLanes);
        spec.output_dword_count = size_t{kLanes} * kOps;
        // Signaling NaNs become quiet ones: the oracle UMD runs with MODE.IEEE = 1, which quiets them, and RADV with
        // IEEE = 0, which passes them through unchanged. Every other bit pattern is covered.
        auto input_f16 = [](uint32_t i) { return f16IsNan(i) ? (i | 0x0200u) : i; };
        for (uint32_t i = 0; i < kLanes; ++i)
        {
            spec.input_dwords[i] = ((i * 0x9E3779B1u) & 0xFFFF0000u) | input_f16(i);
        }
        std::vector<uint32_t> expected(spec.output_dword_count);
        for (uint32_t i = 0; i < kLanes; ++i)
        {
            const uint32_t x = input_f16(i);
            const uint32_t keep = spec.input_dwords[i] & 0xFFFF0000u;
            for (uint32_t k = 0; k < 9u; ++k)
            {
                expected[size_t{kLanes} * k + i] = keep | refF16Unary(k, x);
            }
            expected[size_t{kLanes} * 9u + i] = keep | refF16Clamp(refF16Unary(2u, x));
            // rcp(-|x|); OMOD is ignored while f16 output denormals are enabled.
            expected[size_t{kLanes} * 10u + i] = keep | refF16Unary(0u, (x & 0x7FFFu) | 0x8000u);
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 23: lifted f16 VOP1/VOP2/VOP3 ops keep the other destination half; min3/max3/med3 op_sel; v_ldexp_f16;
    // VOP3 op_sel on VOP1/VOP2 is ignored; OMOD ignored and CLAMP maps -0 to +0; v_cvt_f16_f32 rounds to even.
    bool testF16HalfPreserve(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "f16_half_preserve_opsel_omod";
        spec.vgpr_count = 16u;
        spec.gfx10_code = {
            0x34040082u,              // v_lshlrev_b32_e32 v2, 2, v0
            0xDC308000u, 0x03000002u, // global_load_dword v3, v2, s[0:1]
            0xDC308080u, 0x05000002u, // global_load_dword v5, v2, s[0:1] offset:128
            0xDC308100u, 0x07000002u, // global_load_dword v7, v2, s[0:1] offset:256
            0xDC308180u, 0x08000002u, // global_load_dword v8, v2, s[0:1] offset:384
            0xDC308200u, 0x09000002u, // global_load_dword v9, v2, s[0:1] offset:512
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0x64140B03u,              // v_add_f16_e32 v10, v3, v5
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD535800Au, 0x00020B03u, // v_mul_f16_e64 v10, v3, v5 clamp
            0xDC708080u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:128
            0x7E140308u,              // v_mov_b32_e32 v10, v8
            0xD74B000Au, 0x041E0B03u, // v_fma_f16 v10, v3, v5, v7
            0xDC708100u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:256
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0x7E141508u,              // v_cvt_f16_f32_e32 v10, v8
            0xDC708180u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:384
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0x6C140B03u,              // v_fmac_f16_e32 v10, v3, v5
            0xDC708200u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:512
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0x72140B03u,              // v_max_f16_e32 v10, v3, v5
            0xDC708280u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:640
            0x7E140308u,              // v_mov_b32_e32 v10, v8
            0xD757680Au, 0x041E0B03u, // v_med3_f16 v10, v3, v5, v7 op_sel:[1,0,1,1]
            0xDC708300u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:768
            0x7E140308u,              // v_mov_b32_e32 v10, v8
            0xD751000Au, 0x041E0B03u, // v_min3_f16 v10, v3, v5, v7
            0xDC708380u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:896
            0x7E140308u,              // v_mov_b32_e32 v10, v8
            0xD754100Au, 0x041E0B03u, // v_max3_f16 v10, v3, v5, v7 op_sel:[0,1,0,0]
            0xDC708400u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1024
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0x76141303u,              // v_ldexp_f16_e32 v10, v3, v9
            0xDC708480u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1152
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD5D4480Au, 0x00000103u, // v_rcp_f16_e64 v10, v3 op_sel:[1,1] (ignored by the hardware)
            0xDC708500u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1280
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD532780Au, 0x00020B03u, // v_add_f16_e64 v10, v3, v5 op_sel:[1,1,1] (ignored by the hardware)
            0xDC708580u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1408
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD532000Au, 0x08020B03u, // v_add_f16_e64 v10, v3, v5 mul:2
            0xDC708600u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1536
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0xD532800Au, 0x00020B03u, // v_add_f16_e64 v10, v3, v5 clamp
            0xDC708680u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1664
            0xBF810000u,              // s_endpgm
        };
        constexpr uint32_t kOps = 14;
        spec.input_dwords.resize(160);
        spec.output_dword_count = 32u * kOps;

        // Multiples of 1/4 in [-8, 8]: every sum, product and fma is exact in binary16.
        TestRng rng{0x7A31C0DEu};
        auto quarter = [&]() { return doubleToF16(static_cast<double>(static_cast<int32_t>(rng.next() % 65u) - 32) * 0.25); };
        for (uint32_t i = 0; i < 32; ++i)
        {
            spec.input_dwords[i] = quarter() | (quarter() << 16);
            spec.input_dwords[32u + i] = quarter() | (quarter() << 16);
            spec.input_dwords[64u + i] = quarter() | (quarter() << 16);
            spec.input_dwords[96u + i] = f32ToU32(static_cast<float>(static_cast<int32_t>(rng.next() % 20001u) - 10000) / 77.0f);
            spec.input_dwords[128u + i] = (rng.next() & 0xFFFF0000u) | (static_cast<uint32_t>(static_cast<int32_t>(rng.next() % 25u) - 12) & 0xFFFFu);
        }
        spec.input_dwords[0] = 0x00008000u;   // a.lo = -0: CLAMP gives +0
        spec.input_dwords[32] = 0x00003C00u;  // b.lo = 1
        spec.input_dwords[64] = 0x00004000u;  // c.lo = 2
        spec.input_dwords[1] = 0x00004400u;   // 4 * 3: CLAMP saturates to 1
        spec.input_dwords[33] = 0x00004200u;

        auto h = [](uint32_t v) { return f16ToDouble(v & 0xFFFFu); };
        auto med3 = [](double x, double y, double z) { return std::max(std::min(x, y), std::min(std::max(x, y), z)); };
        std::vector<uint32_t> expected(spec.output_dword_count);
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t a = spec.input_dwords[i];
            const uint32_t b = spec.input_dwords[32u + i];
            const uint32_t c = spec.input_dwords[64u + i];
            const uint32_t d = spec.input_dwords[96u + i];
            const uint32_t e = spec.input_dwords[128u + i];
            const uint32_t sum = doubleToF16(h(a) + h(b));
            const uint32_t r[kOps] = {
                writeHalf(c, sum, false),
                writeHalf(c, refF16Clamp(doubleToF16(h(a) * h(b))), false),
                writeHalf(d, doubleToF16(h(a) * h(b) + h(c)), false),
                writeHalf(c, doubleToF16(static_cast<double>(u32ToF32(d))), false),
                writeHalf(c, doubleToF16(h(a) * h(b) + h(c)), false),
                writeHalf(c, doubleToF16(std::max(h(a), h(b))), false),
                writeHalf(d, doubleToF16(med3(h(hi16(a)), h(b), h(hi16(c)))), true),
                writeHalf(d, doubleToF16(std::min({h(a), h(b), h(c)})), false),
                writeHalf(d, doubleToF16(std::max({h(a), h(hi16(b)), h(c)})), false),
                writeHalf(c, doubleToF16(std::ldexp(h(a), sext16(e))), false),
                writeHalf(c, refF16Unary(0u, lo16(a)), false),
                writeHalf(c, sum, false),
                writeHalf(c, sum, false),
                writeHalf(c, refF16Clamp(sum), false),
            };
            for (uint32_t k = 0; k < kOps; ++k)
            {
                expected[32u * k + i] = r[k];
            }
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 24: rounding of inexact f16 results over the whole exponent range, denormals included.
    bool testF16Rounding(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "f16_rounding_rne";
        spec.vgpr_count = 16u;
        spec.gfx10_code = {
            0x8F098508u,              // s_lshl_b32 s9, s8, 5
            0x4A020009u,              // v_add_nc_u32_e32 v1, s9, v0
            0x34040282u,              // v_lshlrev_b32_e32 v2, 2, v1
            0xDC308000u, 0x03000002u, // global_load_dword v3, v2, s[0:1]
            0x4A0C04FFu, 0x00004000u, // v_add_nc_u32_e32 v6, 0x4000, v2
            0xDC308000u, 0x05000006u, // global_load_dword v5, v6, s[0:1]
            0x4A0C0CFFu, 0x00004000u, // v_add_nc_u32_e32 v6, 0x4000, v6
            0xDC308000u, 0x07000006u, // global_load_dword v7, v6, s[0:1]
            0x4A0C0CFFu, 0x00004000u, // v_add_nc_u32_e32 v6, 0x4000, v6
            0xDC308000u, 0x08000006u, // global_load_dword v8, v6, s[0:1]
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0x64140B03u,              // v_add_f16_e32 v10, v3, v5
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00004000u, // v_add_nc_u32_e32 v2, 0x4000, v2
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0x6A140B03u,              // v_mul_f16_e32 v10, v3, v5
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00004000u, // v_add_nc_u32_e32 v2, 0x4000, v2
            0x7E140308u,              // v_mov_b32_e32 v10, v8
            0xD74B000Au, 0x041E0B03u, // v_fma_f16 v10, v3, v5, v7
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00004000u, // v_add_nc_u32_e32 v2, 0x4000, v2
            0xCC0F400Au, 0x18020B03u, // v_pk_add_f16 v10, v3, v5
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00004000u, // v_add_nc_u32_e32 v2, 0x4000, v2
            0xCC10400Au, 0x18020B03u, // v_pk_mul_f16 v10, v3, v5
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00004000u, // v_add_nc_u32_e32 v2, 0x4000, v2
            0xCC0E400Au, 0x1C1E0B03u, // v_pk_fma_f16 v10, v3, v5, v7
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00004000u, // v_add_nc_u32_e32 v2, 0x4000, v2
            0xCC0EC00Au, 0x1C1E0B03u, // v_pk_fma_f16 v10, v3, v5, v7 clamp
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00004000u, // v_add_nc_u32_e32 v2, 0x4000, v2
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0x7E141508u,              // v_cvt_f16_f32_e32 v10, v8
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00004000u, // v_add_nc_u32_e32 v2, 0x4000, v2
            0x7E140308u,              // v_mov_b32_e32 v10, v8
            0xCC21400Au, 0x1C1E0B03u, // v_fma_mixlo_f16 v10, v3, v5, v7 op_sel_hi:[1,1,1]
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x4A0404FFu, 0x00004000u, // v_add_nc_u32_e32 v2, 0x4000, v2
            0x7E140307u,              // v_mov_b32_e32 v10, v7
            0x6C140B03u,              // v_fmac_f16_e32 v10, v3, v5
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0xBF810000u,              // s_endpgm
        };
        constexpr uint32_t kLanes = 4096;
        constexpr uint32_t kOps = 10;
        spec.grid_size = {kLanes / 32u, 1u, 1u};
        spec.input_dwords.resize(size_t{kLanes} * 4u);
        spec.output_dword_count = size_t{kLanes} * kOps;

        TestRng rng{0x51DE5EEDu};
        auto finite_f16 = [&]() {
            uint32_t v = 0;
            do
            {
                v = rng.next() & 0xFFFFu;
            } while ((v & 0x7C00u) == 0x7C00u);
            return v;
        };
        for (uint32_t i = 0; i < kLanes; ++i)
        {
            for (uint32_t k = 0; k < 3u; ++k)
            {
                spec.input_dwords[size_t{kLanes} * k + i] = finite_f16() | (finite_f16() << 16);
            }
            // f32 inputs around the f16 range, many of them between two f16 values.
            const float f = std::ldexp(static_cast<float>(rng.next() & 0xFFFFFFu) / 16777216.0f + 0.5f,
                                       static_cast<int>(rng.next() % 44u) - 27) * ((rng.next() & 1u) ? -1.0f : 1.0f);
            spec.input_dwords[size_t{kLanes} * 3u + i] = f32ToU32(f);
        }

        auto h = [](uint32_t v) { return f16ToDouble(v & 0xFFFFu); };
        auto pk = [](uint32_t lo, uint32_t hi) { return (lo & 0xFFFFu) | (hi << 16); };
        std::vector<uint32_t> expected(spec.output_dword_count);
        for (uint32_t i = 0; i < kLanes; ++i)
        {
            const uint32_t a = spec.input_dwords[i];
            const uint32_t b = spec.input_dwords[size_t{kLanes} + i];
            const uint32_t c = spec.input_dwords[size_t{kLanes} * 2u + i];
            const uint32_t d = spec.input_dwords[size_t{kLanes} * 3u + i];
            const uint32_t fma_lo = doubleToF16(std::fma(h(a), h(b), h(c)));
            const uint32_t fma_hi = doubleToF16(std::fma(h(hi16(a)), h(hi16(b)), h(hi16(c))));
            const uint32_t r[kOps] = {
                writeHalf(c, doubleToF16(h(a) + h(b)), false),
                writeHalf(c, doubleToF16(h(a) * h(b)), false),
                writeHalf(d, fma_lo, false),
                pk(doubleToF16(h(a) + h(b)), doubleToF16(h(hi16(a)) + h(hi16(b)))),
                pk(doubleToF16(h(a) * h(b)), doubleToF16(h(hi16(a)) * h(hi16(b)))),
                pk(fma_lo, fma_hi),
                pk(refF16Clamp(fma_lo), refF16Clamp(fma_hi)),
                writeHalf(c, doubleToF16(static_cast<double>(u32ToF32(d))), false),
                writeHalf(d, fma_lo, false),
                writeHalf(c, fma_lo, false),
            };
            for (uint32_t k = 0; k < kOps; ++k)
            {
                expected[size_t{kLanes} * k + i] = r[k];
            }
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 25: 64-bit integer compares for every VOPC predicate, VOP3 SGPR-pair and literal operands, and
    // v_cmpx_*_u64/_i64 writing EXEC.
    bool testCmp64(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "cmp64_vopc_vop3_sopc";
        spec.vgpr_count = 16u;
        spec.gfx10_code = {
            0x34040082u,                           // v_lshlrev_b32_e32 v2, 2, v0
            0xDC308000u, 0x03000002u,              // global_load_dword v3, v2, s[0:1]
            0xDC308080u, 0x04000002u,              // global_load_dword v4, v2, s[0:1] offset:128
            0xDC308100u, 0x05000002u,              // global_load_dword v5, v2, s[0:1] offset:256
            0xDC308180u, 0x06000002u,              // global_load_dword v6, v2, s[0:1] offset:384
            0xBF8C3F70u,                           // s_waitcnt vmcnt(0)
            0x7E140280u,                           // v_mov_b32_e32 v10, 0
            0x7DC40B03u,                           // v_cmp_eq_u64_e32 vcc_lo, v[3:4], v[5:6]
            0xD501000Bu, 0x01A90280u,              // v_cndmask_b32_e64 v11, 0, 1, vcc_lo
            0xD76F000Au, 0x0429010Bu,              // v_lshl_or_b32 v10, v11, 0, v10
            0x7DCA0B03u,                           // v_cmp_ne_u64_e32 vcc_lo, v[3:4], v[5:6]
            0xD501000Bu, 0x01A90280u,              // v_cndmask_b32_e64 v11, 0, 1, vcc_lo
            0xD76F000Au, 0x0429030Bu,              // v_lshl_or_b32 v10, v11, 1, v10
            0x7DC20B03u,                           // v_cmp_lt_u64_e32 vcc_lo, v[3:4], v[5:6]
            0xD501000Bu, 0x01A90280u,              // v_cndmask_b32_e64 v11, 0, 1, vcc_lo
            0xD76F000Au, 0x0429050Bu,              // v_lshl_or_b32 v10, v11, 2, v10
            0x7DC60B03u,                           // v_cmp_le_u64_e32 vcc_lo, v[3:4], v[5:6]
            0xD501000Bu, 0x01A90280u,              // v_cndmask_b32_e64 v11, 0, 1, vcc_lo
            0xD76F000Au, 0x0429070Bu,              // v_lshl_or_b32 v10, v11, 3, v10
            0x7DC80B03u,                           // v_cmp_gt_u64_e32 vcc_lo, v[3:4], v[5:6]
            0xD501000Bu, 0x01A90280u,              // v_cndmask_b32_e64 v11, 0, 1, vcc_lo
            0xD76F000Au, 0x0429090Bu,              // v_lshl_or_b32 v10, v11, 4, v10
            0x7DCC0B03u,                           // v_cmp_ge_u64_e32 vcc_lo, v[3:4], v[5:6]
            0xD501000Bu, 0x01A90280u,              // v_cndmask_b32_e64 v11, 0, 1, vcc_lo
            0xD76F000Au, 0x04290B0Bu,              // v_lshl_or_b32 v10, v11, 5, v10
            0x7D420B03u,                           // v_cmp_lt_i64_e32 vcc_lo, v[3:4], v[5:6]
            0xD501000Bu, 0x01A90280u,              // v_cndmask_b32_e64 v11, 0, 1, vcc_lo
            0xD76F000Au, 0x04290D0Bu,              // v_lshl_or_b32 v10, v11, 6, v10
            0x7D460B03u,                           // v_cmp_le_i64_e32 vcc_lo, v[3:4], v[5:6]
            0xD501000Bu, 0x01A90280u,              // v_cndmask_b32_e64 v11, 0, 1, vcc_lo
            0xD76F000Au, 0x04290F0Bu,              // v_lshl_or_b32 v10, v11, 7, v10
            0x7D480B03u,                           // v_cmp_gt_i64_e32 vcc_lo, v[3:4], v[5:6]
            0xD501000Bu, 0x01A90280u,              // v_cndmask_b32_e64 v11, 0, 1, vcc_lo
            0xD76F000Au, 0x0429110Bu,              // v_lshl_or_b32 v10, v11, 8, v10
            0x7D4C0B03u,                           // v_cmp_ge_i64_e32 vcc_lo, v[3:4], v[5:6]
            0xD501000Bu, 0x01A90280u,              // v_cndmask_b32_e64 v11, 0, 1, vcc_lo
            0xD76F000Au, 0x0429130Bu,              // v_lshl_or_b32 v10, v11, 9, v10
            0x7D440B03u,                           // v_cmp_eq_i64_e32 vcc_lo, v[3:4], v[5:6]
            0xD501000Bu, 0x01A90280u,              // v_cndmask_b32_e64 v11, 0, 1, vcc_lo
            0xD76F000Au, 0x0429150Bu,              // v_lshl_or_b32 v10, v11, 10, v10
            0x7D4A0B03u,                           // v_cmp_ne_i64_e32 vcc_lo, v[3:4], v[5:6]
            0xD501000Bu, 0x01A90280u,              // v_cndmask_b32_e64 v11, 0, 1, vcc_lo
            0xD76F000Au, 0x0429170Bu,              // v_lshl_or_b32 v10, v11, 11, v10
            0xD4E4000Au, 0x00020604u,              // v_cmp_gt_u64_e64 s10, s[4:5], v[3:4]
            0xD501000Bu, 0x00290280u,              // v_cndmask_b32_e64 v11, 0, 1, s10
            0xD76F000Au, 0x0429190Bu,              // v_lshl_or_b32 v10, v11, 12, v10
            0xD4E2000Au, 0x000206C1u,              // v_cmp_eq_u64_e64 s10, -1, v[3:4]
            0xD501000Bu, 0x00290280u,              // v_cndmask_b32_e64 v11, 0, 1, s10
            0xD76F000Au, 0x04291B0Bu,              // v_lshl_or_b32 v10, v11, 13, v10
            0xD4E2000Au, 0x000206F2u,              // v_cmp_eq_u64_e64 s10, 1.0, v[3:4]
            0xD501000Bu, 0x00290280u,              // v_cndmask_b32_e64 v11, 0, 1, s10
            0xD76F000Au, 0x04291D0Bu,              // v_lshl_or_b32 v10, v11, 14, v10
            0xD4A1000Au, 0x000206FFu, 0x80000000u, // v_cmp_lt_i64_e64 s10, 0x80000000, v[3:4]
            0xD501000Bu, 0x00290280u,              // v_cndmask_b32_e64 v11, 0, 1, s10
            0xD76F000Au, 0x04291F0Bu,              // v_lshl_or_b32 v10, v11, 15, v10
            0xD4E1000Au, 0x000206FFu, 0x80000000u, // v_cmp_lt_u64_e64 s10, 0x80000000, v[3:4]
            0xD501000Bu, 0x00290280u,              // v_cndmask_b32_e64 v11, 0, 1, s10
            0xD76F000Au, 0x0429210Bu,              // v_lshl_or_b32 v10, v11, 16, v10
            0x7DC206C0u,                           // v_cmp_lt_u64_e32 vcc_lo, 64, v[3:4]
            0xD501000Bu, 0x01A90280u,              // v_cndmask_b32_e64 v11, 0, 1, vcc_lo
            0xD76F000Au, 0x0429230Bu,              // v_lshl_or_b32 v10, v11, 17, v10
            0xDC708000u, 0x00020A02u,              // global_store_dword v2, v10, s[2:3]
            0x7E180303u,                           // v_mov_b32_e32 v12, v3
            0xBE8C037Eu,                           // s_mov_b32 s12, exec_lo
            0x7DEA0B03u,                           // v_cmpx_ne_u64_e32 v[3:4], v[5:6]
            0x7E1802FFu, 0x12345678u,              // v_mov_b32_e32 v12, 0x12345678
            0xBEFE030Cu,                           // s_mov_b32 exec_lo, s12
            0xD4B1007Eu, 0x00020705u,              // v_cmpx_lt_i64_e64 v[5:6], v[3:4]
            0x3A1818FFu, 0x0F0F0000u,              // v_xor_b32_e32 v12, 0xf0f0000, v12
            0xBEFE030Cu,                           // s_mov_b32 exec_lo, s12
            0xDC708080u, 0x00020C02u,              // global_store_dword v2, v12, s[2:3] offset:128
            0xBF120604u,                           // s_cmp_eq_u64 s[4:5], s[6:7]
            0x850D8081u,                           // s_cselect_b32 s13, 1, 0
            0xBF130604u,                           // s_cmp_lg_u64 s[4:5], s[6:7]
            0x850E8082u,                           // s_cselect_b32 s14, 2, 0
            0x880D0E0Du,                           // s_or_b32 s13, s13, s14
            0xBF13C104u,                           // s_cmp_lg_u64 s[4:5], -1
            0x850E8084u,                           // s_cselect_b32 s14, 4, 0
            0x880D0E0Du,                           // s_or_b32 s13, s13, s14
            0xBF12FF06u, 0x80000005u,              // s_cmp_eq_u64 s[6:7], 0x80000005
            0x850E8088u,                           // s_cselect_b32 s14, 8, 0
            0x880D0E0Du,                           // s_or_b32 s13, s13, s14
            0x7E1A020Du,                           // v_mov_b32_e32 v13, s13
            0xDC708100u, 0x00020D02u,              // global_store_dword v2, v13, s[2:3] offset:256
            0xBF810000u,                           // s_endpgm
        };
        spec.params = {0x00000005u, 0x80000000u, 0x80000005u, 0x00000000u};
        spec.input_dwords.resize(128);
        spec.output_dword_count = 96;

        const uint64_t kValues[] = {
            0ull,
            1ull,
            ~0ull,
            0x7FFFFFFFFFFFFFFFull,
            0x8000000000000000ull,
            0x3FF0000000000000ull, // f64 1.0
            0x0000000080000000ull,
            0xFFFFFFFF80000000ull,
            0x0000000100000000ull,
            0x00000000FFFFFFFFull,
            0x123456789ABCDEF0ull,
            0x8000000000000005ull,
            0x0000000000000040ull,
            0x0000000000000041ull,
            0xFFFFFFFF00000001ull,
            0x00000001FFFFFFFFull,
        };
        constexpr size_t kN = std::size(kValues);
        std::vector<uint64_t> av(32);
        std::vector<uint64_t> bv(32);
        for (uint32_t i = 0; i < 32; ++i)
        {
            av[i] = kValues[i % kN];
            bv[i] = (i % 5u == 0u) ? av[i] : kValues[(i * 7u + 3u) % kN];
            if (i % 7u == 1u)
            {
                bv[i] = av[i] ^ 1ull; // differs only in the low dword
            }
            spec.input_dwords[i] = static_cast<uint32_t>(av[i]);
            spec.input_dwords[32u + i] = static_cast<uint32_t>(av[i] >> 32);
            spec.input_dwords[64u + i] = static_cast<uint32_t>(bv[i]);
            spec.input_dwords[96u + i] = static_cast<uint32_t>(bv[i] >> 32);
        }

        const uint64_t s45 = (uint64_t{spec.params[1]} << 32) | spec.params[0];
        const uint64_t s67 = (uint64_t{spec.params[3]} << 32) | spec.params[2];
        const uint32_t scalar = ((s45 == s67) ? 1u : 0u) | ((s45 != s67) ? 2u : 0u) | ((s45 != ~0ull) ? 4u : 0u) |
                                ((s67 == 0x80000005ull) ? 8u : 0u);
        std::vector<uint32_t> expected(96);
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint64_t a = av[i];
            const uint64_t b = bv[i];
            const auto sa = static_cast<int64_t>(a);
            const auto sb = static_cast<int64_t>(b);
            const bool bits[18] = {
                a == b, a != b, a < b, a <= b, a > b, a >= b,
                sa < sb, sa <= sb, sa > sb, sa >= sb, sa == sb, sa != sb,
                s45 > a,
                a == ~0ull,
                a == 0x3FF0000000000000ull,
                static_cast<int64_t>(0xFFFFFFFF80000000ull) < sa,
                0x80000000ull < a,
                64ull < a,
            };
            uint32_t mask = 0;
            for (uint32_t k = 0; k < 18u; ++k)
            {
                mask |= bits[k] ? (1u << k) : 0u;
            }
            expected[i] = mask;
            uint32_t v12 = static_cast<uint32_t>(a);
            if (a != b) v12 = 0x12345678u;
            if (sb < sa) v12 ^= 0x0F0F0000u;
            expected[32u + i] = v12;
            expected[64u + i] = scalar;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 26: s_bfm_b64 (6-bit width and offset fields, widths of 32+), v_ffbh_i32, and a far jump
    // (s_getpc_b64 + s_add_u32 literal + s_setpc_b64) over code that must not run.
    bool testScalarBfm64FfbhFarjump(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "s_bfm_b64_ffbh_i32_far_jump";
        spec.vgpr_count = 16u;
        spec.sgpr_count = 32u;
        spec.gfx10_code = {
            0x34040082u,              // v_lshlrev_b32_e32 v2, 2, v0
            0xDC308000u, 0x03000002u, // global_load_dword v3, v2, s[0:1]
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0x928A0504u,              // s_bfm_b64 s[10:11], s4, s5
            0x928C81BFu,              // s_bfm_b64 s[12:13], 63, 1
            0x928E80A0u,              // s_bfm_b64 s[14:15], 32, 0
            0xB0160047u,              // s_movk_i32 s22, 0x47
            0x9290FF16u, 0x00000045u, // s_bfm_b64 s[16:17], s22, 0x45
            0x92920706u,              // s_bfm_b64 s[18:19], s6, s7
            0x7E14020Au,              // v_mov_b32_e32 v10, s10
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0x7E14020Bu,              // v_mov_b32_e32 v10, s11
            0xDC708080u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:128
            0x7E14020Cu,              // v_mov_b32_e32 v10, s12
            0xDC708100u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:256
            0x7E14020Du,              // v_mov_b32_e32 v10, s13
            0xDC708180u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:384
            0x7E14020Eu,              // v_mov_b32_e32 v10, s14
            0xDC708200u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:512
            0x7E14020Fu,              // v_mov_b32_e32 v10, s15
            0xDC708280u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:640
            0x7E140210u,              // v_mov_b32_e32 v10, s16
            0xDC708300u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:768
            0x7E140211u,              // v_mov_b32_e32 v10, s17
            0xDC708380u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:896
            0x7E140212u,              // v_mov_b32_e32 v10, s18
            0xDC708400u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1024
            0x7E140213u,              // v_mov_b32_e32 v10, s19
            0xDC708480u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1152
            0x7E147703u,              // v_ffbh_i32_e32 v10, v3
            0xDC708500u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1280
            0xBE941F00u,              // s_getpc_b64 s[20:21]
            0x8014FF14u, 0x00000024u, // s_add_u32 s20, s20, 0x24 (literal form, as the title emits it)
            0x82158015u,              // s_addc_u32 s21, s21, 0
            0xBE802014u,              // s_setpc_b64 s[20:21]
            0x7E1402FFu, 0x00000BADu, // v_mov_b32_e32 v10, 0xbad
            0xDC708580u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1408
            0xBF810000u,              // s_endpgm
            0x7E1402FFu, 0x0000600Du, // v_mov_b32_e32 v10, 0x600d
            0xDC708580u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1408
            0xBF810000u,              // s_endpgm
        };
        spec.params = {40u, 3u, 0u, 63u};
        spec.input_dwords.resize(32);
        spec.output_dword_count = 32u * 12u;

        const uint32_t kFfbh[] = {0x00000000u, 0x40000000u, 0x80000000u, 0x0FFFFFFFu, 0xFFFF0000u, 0xFFFFFFFEu,
                                  0xFFFFFFFFu, 0x00000001u, 0x7FFFFFFFu, 0xC0000000u};
        TestRng rng{0x0FF1CE11u};
        for (uint32_t i = 0; i < 32; ++i)
        {
            spec.input_dwords[i] = (i < std::size(kFfbh)) ? kFfbh[i] : (rng.next() >> (i % 13u));
        }
        auto bfm = [](uint32_t width, uint32_t offset) {
            const uint64_t w = width & 63u;
            return (((w == 0u) ? 0ull : ((~0ull) >> (64u - w)))) << (offset & 63u);
        };
        auto ffbh_i32 = [](uint32_t v) {
            for (uint32_t i = 1; i < 32u; ++i)
            {
                if (((v >> (31u - i)) & 1u) != (v >> 31)) return i;
            }
            return 0xFFFFFFFFu;
        };
        const uint64_t masks[5] = {bfm(spec.params[0], spec.params[1]), bfm(63u, 1u), bfm(32u, 0u), bfm(0x47u, 0x45u),
                                   bfm(spec.params[2], spec.params[3])};
        std::vector<uint32_t> expected(spec.output_dword_count);
        for (uint32_t i = 0; i < 32; ++i)
        {
            for (uint32_t k = 0; k < 5u; ++k)
            {
                expected[32u * (2u * k) + i] = static_cast<uint32_t>(masks[k]);
                expected[32u * (2u * k + 1u) + i] = static_cast<uint32_t>(masks[k] >> 32);
            }
            expected[32u * 10u + i] = ffbh_i32(spec.input_dwords[i]);
            expected[32u * 11u + i] = 0x600Du;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 27: M0-relative VGPR moves (v_movrels/movreld/movrelsd_b32) and v_swap_b32 under a partial EXEC.
    bool testMovrelSwap(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "movrel_swap_m0";
        spec.vgpr_count = 24u;
        spec.gfx10_code = {
            0x34040082u,              // v_lshlrev_b32_e32 v2, 2, v0
            0xDC308000u, 0x03000002u, // global_load_dword v3, v2, s[0:1]
            0xDC308080u, 0x05000002u, // global_load_dword v5, v2, s[0:1] offset:128
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0x4A140680u,              // v_add_nc_u32_e32 v10, 0, v3
            0x4A160681u,              // v_add_nc_u32_e32 v11, 1, v3
            0x4A180682u,              // v_add_nc_u32_e32 v12, 2, v3
            0x4A1A0683u,              // v_add_nc_u32_e32 v13, 3, v3
            0x4A1C0684u,              // v_add_nc_u32_e32 v14, 4, v3
            0x4A1E0685u,              // v_add_nc_u32_e32 v15, 5, v3
            0x4A200686u,              // v_add_nc_u32_e32 v16, 6, v3
            0x4A220687u,              // v_add_nc_u32_e32 v17, 7, v3
            0xBEFC0304u,              // s_mov_b32 m0, s4
            0x7E28870Au,              // v_movrels_b32_e32 v20, v10
            0x7E148505u,              // v_movreld_b32_e32 v10, v5
            0xBEFC0305u,              // s_mov_b32 m0, s5
            0x7E18890Fu,              // v_movrelsd_b32_e32 v12, v15
            0x7D880090u,              // v_cmp_gt_u32_e32 vcc_lo, 16, v0
            0xBE8C3C6Au,              // s_and_saveexec_b32 s12, vcc_lo
            0x7E1ECB10u,              // v_swap_b32 v15, v16
            0xBEFE030Cu,              // s_mov_b32 exec_lo, s12
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0xDC708080u, 0x00020B02u, // global_store_dword v2, v11, s[2:3] offset:128
            0xDC708100u, 0x00020C02u, // global_store_dword v2, v12, s[2:3] offset:256
            0xDC708180u, 0x00020D02u, // global_store_dword v2, v13, s[2:3] offset:384
            0xDC708200u, 0x00020E02u, // global_store_dword v2, v14, s[2:3] offset:512
            0xDC708280u, 0x00020F02u, // global_store_dword v2, v15, s[2:3] offset:640
            0xDC708300u, 0x00021002u, // global_store_dword v2, v16, s[2:3] offset:768
            0xDC708380u, 0x00021102u, // global_store_dword v2, v17, s[2:3] offset:896
            0xDC708400u, 0x00021402u, // global_store_dword v2, v20, s[2:3] offset:1024
            0xBF810000u,              // s_endpgm
        };
        spec.params = {3u, 2u, 0u, 0u};
        spec.input_dwords.resize(64);
        spec.output_dword_count = 32u * 9u;
        TestRng rng{0xC0FFEE01u};
        for (auto& w : spec.input_dwords)
        {
            w = rng.next();
        }
        std::vector<uint32_t> expected(spec.output_dword_count);
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t a = spec.input_dwords[i];
            const uint32_t b = spec.input_dwords[32u + i];
            uint32_t v[8];
            for (uint32_t k = 0; k < 8u; ++k) v[k] = a + k;   // v10..v17
            const uint32_t v20 = v[0 + spec.params[0]];         // v_movrels v20, v10 (m0 = 3)
            v[0 + spec.params[0]] = b;                          // v_movreld v10, v5
            v[2 + spec.params[1]] = v[5 + spec.params[1]];      // v_movrelsd v12, v15 (m0 = 2)
            if (i < 16u) std::swap(v[5], v[6]);                 // v_swap_b32 v15, v16 on lanes 0..15
            for (uint32_t k = 0; k < 8u; ++k) expected[32u * k + i] = v[k];
            expected[32u * 8u + i] = v20;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 28: v_cvt_pk_u8_f32 rounds to nearest even and saturates to [0, 255]; byte select S1[1:0].
    bool testCvtPkU8F32(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "cvt_pk_u8_f32_round_clamp";
        spec.vgpr_count = 16u;
        spec.gfx10_code = {
            0x8F098508u,              // s_lshl_b32 s9, s8, 5
            0x4A020009u,              // v_add_nc_u32_e32 v1, s9, v0
            0x34040282u,              // v_lshlrev_b32_e32 v2, 2, v1
            0xDC308000u, 0x03000002u, // global_load_dword v3, v2, s[0:1]
            0xDC308200u, 0x05000002u, // global_load_dword v5, v2, s[0:1] offset:512
            0xDC308400u, 0x07000002u, // global_load_dword v7, v2, s[0:1] offset:1024
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0xD55E000Au, 0x041E0B03u, // v_cvt_pk_u8_f32 v10, v3, v5, v7
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0xD55E000Au, 0x041D0503u, // v_cvt_pk_u8_f32 v10, v3, 2, v7
            0xDC708200u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:512
            0xD55E000Au, 0x241C0903u, // v_cvt_pk_u8_f32 v10, -v3, s4, v7
            0xDC708400u, 0x00020A02u, // global_store_dword v2, v10, s[2:3] offset:1024
            0xBF810000u,              // s_endpgm
        };
        constexpr uint32_t kLanes = 128;
        spec.grid_size = {kLanes / 32u, 1u, 1u};
        spec.params = {0x00000007u, 0u, 0u, 0u}; // byte 3 (S1[1:0])
        spec.input_dwords.resize(kLanes * 3u);
        spec.output_dword_count = kLanes * 3u;

        const uint32_t kEdge[] = {
            f32ToU32(0.0f),   f32ToU32(-0.0f),   f32ToU32(0.5f),       f32ToU32(1.5f),
            f32ToU32(2.5f),   f32ToU32(254.5f),  f32ToU32(255.5f),     f32ToU32(255.49998f),
            f32ToU32(256.0f), f32ToU32(-0.5f),   f32ToU32(-1.0f),      f32ToU32(0.49999997f),
            0x7F800000u,        0xFF800000u,         0x7FC00000u,            0xFFC00000u,
            0x00000001u,        0x80000001u,         f32ToU32(1e30f),      f32ToU32(-1e30f),
            f32ToU32(127.5f), f32ToU32(128.5f),  f32ToU32(3.4e38f),    f32ToU32(0.50000006f),
        };
        TestRng rng{0xBEEF0042u};
        for (uint32_t i = 0; i < kLanes; ++i)
        {
            uint32_t f = 0;
            if (i < std::size(kEdge))
            {
                f = kEdge[i];
            }
            else if ((i & 1u) != 0u)
            {
                f = f32ToU32(static_cast<float>(static_cast<int32_t>(rng.next() % 600u) - 150) * 0.5f);
            }
            else
            {
                f = f32ToU32(static_cast<float>(rng.next() % 1000000u) / 3000.0f - 30.0f);
            }
            spec.input_dwords[i] = f;
            spec.input_dwords[kLanes + i] = rng.next();
            spec.input_dwords[2u * kLanes + i] = rng.next();
        }
        auto pk = [](uint32_t f_bits, uint32_t sel, uint32_t acc) {
            const float f = u32ToF32(f_bits);
            uint32_t byte = 0;
            if (!std::isnan(f))
            {
                byte = static_cast<uint32_t>(std::clamp(std::nearbyint(static_cast<double>(f)), 0.0, 255.0));
            }
            const uint32_t sh = (sel & 3u) * 8u;
            return (acc & ~(0xFFu << sh)) | (byte << sh);
        };
        std::vector<uint32_t> expected(spec.output_dword_count);
        for (uint32_t i = 0; i < kLanes; ++i)
        {
            const uint32_t f = spec.input_dwords[i];
            const uint32_t s = spec.input_dwords[kLanes + i];
            const uint32_t c = spec.input_dwords[2u * kLanes + i];
            expected[i] = pk(f, s, c);
            expected[kLanes + i] = pk(f, 2u, c);
            expected[2u * kLanes + i] = pk(f ^ 0x80000000u, spec.params[0], c);
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 29: sub-dword LDS reads and _d16 forms; ds_write_b{8,16}_d16_hi; ds_cmpst_rtn_b32;
    // ds_write2_b64 and ds_read2_b64.
    bool testDsSubdwordCmpstB64(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "ds_subdword_cmpst_write2_b64";
        spec.vgpr_count = 40u;
        spec.lds_bytes = 1024u;
        spec.compile_opts.lds_bytes = 1024u;
        spec.gfx10_code = {
            0x34040082u,              // v_lshlrev_b32_e32 v2, 2, v0
            0xDC308000u, 0x03000002u, // global_load_dword v3, v2, s[0:1]
            0xDC308080u, 0x05000002u, // global_load_dword v5, v2, s[0:1] offset:128
            0xDC308100u, 0x07000002u, // global_load_dword v7, v2, s[0:1] offset:256
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0xD8340000u, 0x00000302u, // ds_write_b32 v2, v3
            0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
            0xBF8A0000u,              // s_barrier
            0x3A080484u,              // v_xor_b32_e32 v4, 4, v2
            0xD8F00002u, 0x0A000004u, // ds_read_u16 v10, v4 offset:2
            0xD8EC0002u, 0x0B000004u, // ds_read_i16 v11, v4 offset:2
            0xD8E80003u, 0x0C000004u, // ds_read_u8 v12, v4 offset:3
            0xD8E40001u, 0x0D000004u, // ds_read_i8 v13, v4 offset:1
            0x7E1C0307u,              // v_mov_b32_e32 v14, v7
            0xDA980000u, 0x0E000004u, // ds_read_u16_d16 v14, v4
            0x7E1E0307u,              // v_mov_b32_e32 v15, v7
            0xDA9C0002u, 0x0F000004u, // ds_read_u16_d16_hi v15, v4 offset:2
            0x7E200307u,              // v_mov_b32_e32 v16, v7
            0xDA8C0001u, 0x10000004u, // ds_read_u8_d16_hi v16, v4 offset:1
            0x7E220307u,              // v_mov_b32_e32 v17, v7
            0xDA900003u, 0x11000004u, // ds_read_i8_d16 v17, v4 offset:3
            0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
            0xBF8A0000u,              // s_barrier
            0xDA840000u, 0x00000502u, // ds_write_b16_d16_hi v2, v5
            0xDA800003u, 0x00000502u, // ds_write_b8_d16_hi v2, v5 offset:3
            0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
            0xD8D80000u, 0x12000002u, // ds_read_b32 v18, v2
            0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
            0xD8C00000u, 0x13071202u, // ds_cmpst_rtn_b32 v19, v2, v18, v7
            0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
            0xD8D80000u, 0x14000002u, // ds_read_b32 v20, v2
            0xD8C00000u, 0x15050302u, // ds_cmpst_rtn_b32 v21, v2, v3, v5
            0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
            0xD8D80000u, 0x16000002u, // ds_read_b32 v22, v2
            0x7E300303u,              // v_mov_b32_e32 v24, v3
            0x7E320305u,              // v_mov_b32_e32 v25, v5
            0x7E340307u,              // v_mov_b32_e32 v26, v7
            0x3A360B03u,              // v_xor_b32_e32 v27, v3, v5
            0x34380084u,              // v_lshlrev_b32_e32 v28, 4, v0
            0x3A3A3890u,              // v_xor_b32_e32 v29, 16, v28
            0xD9382120u, 0x001A181Cu, // ds_write2_b64 v28, v[24:25], v[26:27] offset0:32 offset1:33
            0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
            0xBF8A0000u,              // s_barrier
            0xD9DC2120u, 0x1E00001Du, // ds_read2_b64 v[30:33], v29 offset0:32 offset1:33
            0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
            0xDC708000u, 0x00020A02u, // global_store_dword v2, v10, s[2:3]
            0xDC708080u, 0x00020B02u, // global_store_dword v2, v11, s[2:3] offset:128
            0xDC708100u, 0x00020C02u, // global_store_dword v2, v12, s[2:3] offset:256
            0xDC708180u, 0x00020D02u, // global_store_dword v2, v13, s[2:3] offset:384
            0xDC708200u, 0x00020E02u, // global_store_dword v2, v14, s[2:3] offset:512
            0xDC708280u, 0x00020F02u, // global_store_dword v2, v15, s[2:3] offset:640
            0xDC708300u, 0x00021002u, // global_store_dword v2, v16, s[2:3] offset:768
            0xDC708380u, 0x00021102u, // global_store_dword v2, v17, s[2:3] offset:896
            0xDC708400u, 0x00021202u, // global_store_dword v2, v18, s[2:3] offset:1024
            0xDC708480u, 0x00021302u, // global_store_dword v2, v19, s[2:3] offset:1152
            0xDC708500u, 0x00021402u, // global_store_dword v2, v20, s[2:3] offset:1280
            0xDC708580u, 0x00021502u, // global_store_dword v2, v21, s[2:3] offset:1408
            0xDC708600u, 0x00021602u, // global_store_dword v2, v22, s[2:3] offset:1536
            0xDC708680u, 0x00021E02u, // global_store_dword v2, v30, s[2:3] offset:1664
            0xDC708700u, 0x00021F02u, // global_store_dword v2, v31, s[2:3] offset:1792
            0xDC708780u, 0x00022002u, // global_store_dword v2, v32, s[2:3] offset:1920
            0x4A0404FFu, 0x00000800u, // v_add_nc_u32_e32 v2, 0x800, v2
            0xDC708000u, 0x00022102u, // global_store_dword v2, v33, s[2:3]
            0xBF810000u,              // s_endpgm
        };
        spec.input_dwords.resize(96);
        spec.output_dword_count = 32u * 17u;
        TestRng rng{0x1D5EED5Eu};
        for (auto& w : spec.input_dwords)
        {
            w = rng.next();
        }
        auto byte_of = [](uint32_t v, uint32_t k) { return (v >> (8u * k)) & 0xFFu; };
        auto sext8 = [](uint32_t v) { return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(v))); };
        auto sext16u = [](uint32_t v) { return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(v))); };
        std::vector<uint32_t> expected(spec.output_dword_count);
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t a = spec.input_dwords[i];
            const uint32_t b = spec.input_dwords[32u + i];
            const uint32_t c = spec.input_dwords[64u + i];
            const uint32_t n = spec.input_dwords[i ^ 1u]; // neighbour's LDS dword
            const uint32_t written = (((a & 0xFFFF0000u) | hi16(b)) & 0x00FFFFFFu) | (byte_of(b, 2u) << 24);
            const uint32_t pn = spec.input_dwords[32u + (i ^ 1u)];
            const uint32_t r[17] = {
                hi16(n),
                sext16u(hi16(n)),
                byte_of(n, 3u),
                sext8(byte_of(n, 1u)),
                (c & 0xFFFF0000u) | lo16(n),
                (c & 0x0000FFFFu) | (hi16(n) << 16),
                (c & 0x0000FFFFu) | (byte_of(n, 1u) << 16),
                (c & 0xFFFF0000u) | (sext8(byte_of(n, 3u)) & 0xFFFFu),
                written,
                written, // cmpst returns the old value; it matched, so c is stored
                c,
                c,       // compare against a fails (c != a), nothing stored
                c,
                spec.input_dwords[i ^ 1u],
                pn,
                spec.input_dwords[64u + (i ^ 1u)],
                spec.input_dwords[i ^ 1u] ^ pn,
            };
            for (uint32_t k = 0; k < 17u; ++k)
            {
                expected[32u * k + i] = r[k];
            }
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Test 30 (wave64): merged ES/GS prologue; EXEC = s_bfm_b64(thread count, 0); s_cselect_b64 full wave.
    bool testWave64BfmExec(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "wave64_s_bfm_b64_exec";
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {64u, 1u, 1u};
        spec.gfx10_code = {
            0x34020082u,              // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword v2, v1, s[0:1]
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0x7E060302u,              // v_mov_b32_e32 v3, v2
            0x7E080302u,              // v_mov_b32_e32 v4, v2
            0xBE8C047Eu,              // s_mov_b64 s[12:13], exec
            0x92FE8004u,              // s_bfm_b64 exec, s4, 0
            0xBF06C004u,              // s_cmp_eq_u32 s4, 64
            0x85FE7EC1u,              // s_cselect_b64 exec, -1, exec
            0x4A0606FFu, 0x00001000u, // v_add_nc_u32_e32 v3, 0x1000, v3
            0xBEFE040Cu,              // s_mov_b64 exec, s[12:13]
            0x92FE8005u,              // s_bfm_b64 exec, s5, 0
            0xBF06C005u,              // s_cmp_eq_u32 s5, 64
            0x85FE7EC1u,              // s_cselect_b64 exec, -1, exec
            0x4A0808FFu, 0x00002000u, // v_add_nc_u32_e32 v4, 0x2000, v4
            0xBEFE040Cu,              // s_mov_b64 exec, s[12:13]
            0xDC708000u, 0x00020301u, // global_store_dword v1, v3, s[2:3]
            0xDC708100u, 0x00020401u, // global_store_dword v1, v4, s[2:3] offset:256
            0xBF810000u,              // s_endpgm
        };
        spec.params = {40u, 64u, 0u, 0u};
        spec.input_dwords.resize(64);
        spec.output_dword_count = 128;
        std::vector<uint32_t> expected(128);
        for (uint32_t i = 0; i < 64; ++i)
        {
            spec.input_dwords[i] = 0x30000000u + i * 0x01000101u;
            expected[i] = spec.input_dwords[i] + ((i < spec.params[0]) ? 0x1000u : 0u);
            expected[64u + i] = spec.input_dwords[i] + 0x2000u;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Structured control flow (cfg::structurize)
    // Branches here are scalar (wave-uniform); the workgroup id in s8 picks the path, so one dispatch covers each.

    // Nested loops where the inner loop has two exits: its normal exit runs the outer loop's tail, the other
    // (j == i) skips to the outer latch.
    bool testCfgNestedLoops(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "cfg_nested_loops";
        spec.gfx10_code = {
            0x8F098508u,              // s_lshl_b32 s9, s8, 5
            0x4A020009u,              // v_add_nc_u32_e32 v1, s9, v0
            0x34040282u,              // v_lshlrev_b32_e32 v2, 2, v1
            0xDC308000u, 0x03000002u, // global_load_dword v3, v2, s[0:1]
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0xBE8A0380u,              // s_mov_b32 s10, 0
            0xBE8B0380u,              // OUTER: s_mov_b32 s11, 0
            0x4A06060Bu,              // INNER: v_add_nc_u32_e32 v3, s11, v3
            0x800B810Bu,              // s_add_u32 s11, s11, 1
            0xBF060A0Bu,              // s_cmp_eq_u32 s11, s10
            0xBF850003u,              // s_cbranch_scc1 LATCH
            0xBF0A040Bu,              // s_cmp_lt_u32 s11, s4
            0xBF85FFFAu,              // s_cbranch_scc1 INNER
            0x3A06060Au,              // v_xor_b32_e32 v3, s10, v3
            0x800A810Au,              // LATCH: s_add_u32 s10, s10, 1
            0xBF0A050Au,              // s_cmp_lt_u32 s10, s5
            0xBF85FFF5u,              // s_cbranch_scc1 OUTER
            0xDC708000u, 0x00020302u, // global_store_dword v2, v3, s[2:3]
            0xBF810000u,              // s_endpgm
        };
        spec.params = {2u, 4u, 0u, 0u};
        spec.input_dwords.resize(32);
        spec.output_dword_count = 32;
        std::vector<uint32_t> expected(32);
        for (uint32_t lane = 0; lane < 32; ++lane)
        {
            spec.input_dwords[lane] = hashInput(lane);
            uint32_t v = spec.input_dwords[lane];
            for (uint32_t i = 0; i < spec.params[1]; ++i)
            {
                uint32_t j = 0;
                bool skipped = false;
                do
                {
                    v += j;
                    ++j;
                    skipped = (j == i);
                } while (!skipped && j < spec.params[0]);
                if (!skipped) v ^= i;
            }
            expected[lane] = v;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // A loop with three exits that land in different blocks before a join.
    bool testCfgMultiExitLoop(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "cfg_multi_exit_loop";
        spec.gfx10_code = {
            0x8F098508u,              // s_lshl_b32 s9, s8, 5
            0x4A020009u,              // v_add_nc_u32_e32 v1, s9, v0
            0x34040282u,              // v_lshlrev_b32_e32 v2, 2, v1
            0xDC308000u, 0x03000002u, // global_load_dword v3, v2, s[0:1]
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0x8F0C8308u,              // s_lshl_b32 s12, s8, 3
            0x800C040Cu,              // s_add_u32 s12, s12, s4
            0x900D8108u,              // s_lshr_b32 s13, s8, 1
            0x8F0D830Du,              // s_lshl_b32 s13, s13, 3
            0x800D050Du,              // s_add_u32 s13, s13, s5
            0xBE8A0380u,              // s_mov_b32 s10, 0
            0x800A810Au,              // LOOP: s_add_u32 s10, s10, 1
            0x4A06060Au,              // v_add_nc_u32_e32 v3, s10, v3
            0xBF060C0Au,              // s_cmp_eq_u32 s10, s12
            0xBF850006u,              // s_cbranch_scc1 EXIT_A
            0xBF060D0Au,              // s_cmp_eq_u32 s10, s13
            0xBF850006u,              // s_cbranch_scc1 EXIT_B
            0xBF0A060Au,              // s_cmp_lt_u32 s10, s6
            0xBF85FFF8u,              // s_cbranch_scc1 LOOP
            0x7E08028Cu,              // v_mov_b32_e32 v4, 12
            0xBF820003u,              // s_branch JOIN
            0x7E08028Au,              // EXIT_A: v_mov_b32_e32 v4, 10
            0xBF820001u,              // s_branch JOIN
            0x7E08028Bu,              // EXIT_B: v_mov_b32_e32 v4, 11
            0x34060684u,              // JOIN: v_lshlrev_b32_e32 v3, 4, v3
            0x3A060704u,              // v_xor_b32_e32 v3, v4, v3
            0xDC708000u, 0x00020302u, // global_store_dword v2, v3, s[2:3]
            0xBF810000u,              // s_endpgm
        };
        spec.grid_size = {3u, 1u, 1u};
        spec.params = {2u, 3u, 5u, 0u};
        spec.input_dwords.resize(96);
        spec.output_dword_count = 96;
        std::vector<uint32_t> expected(96);
        for (uint32_t gid = 0; gid < 96; ++gid)
        {
            const uint32_t k = gid / 32u;
            spec.input_dwords[gid] = hashInput(gid);
            uint32_t v = spec.input_dwords[gid];
            uint32_t tag = 12u;
            for (uint32_t i = 1;; ++i)
            {
                v += i;
                if (i == 8u * k + spec.params[0])
                {
                    tag = 10u;
                    break;
                }
                if (i == 8u * (k >> 1) + spec.params[1])
                {
                    tag = 11u;
                    break;
                }
                if (i >= spec.params[2]) break;
            }
            expected[gid] = (v << 4) ^ tag;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // A break and an s_endpgm inside an if inside a loop, and an s_endpgm before the loop.
    bool testCfgBreakInIfEarlyEndpgm(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "cfg_break_in_if_early_endpgm";
        spec.gfx10_code = {
            0x8F098508u,              // s_lshl_b32 s9, s8, 5
            0x4A020009u,              // v_add_nc_u32_e32 v1, s9, v0
            0x34040282u,              // v_lshlrev_b32_e32 v2, 2, v1
            0xDC308000u, 0x03000002u, // global_load_dword v3, v2, s[0:1]
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0xBF068308u,              // s_cmp_eq_u32 s8, 3
            0xBF850017u,              // s_cbranch_scc1 TOP_EXIT
            0xBE8A0380u,              // s_mov_b32 s10, 0
            0x800A810Au,              // LOOP: s_add_u32 s10, s10, 1
            0x4A06060Au,              // v_add_nc_u32_e32 v3, s10, v3
            0xBF09040Au,              // s_cmp_ge_u32 s10, s4
            0xBF840007u,              // s_cbranch_scc0 SKIP
            0x3A0606FFu, 0x00000055u, // v_xor_b32_e32 v3, 0x55, v3
            0xBF060508u,              // s_cmp_eq_u32 s8, s5
            0xBF850006u,              // s_cbranch_scc1 BREAK_OUT
            0xBF060608u,              // s_cmp_eq_u32 s8, s6
            0xBF850007u,              // s_cbranch_scc1 EARLY
            0x4A060687u,              // v_add_nc_u32_e32 v3, 7, v3
            0xBF0A070Au,              // SKIP: s_cmp_lt_u32 s10, s7
            0xBF85FFF3u,              // s_cbranch_scc1 LOOP
            0x34060681u,              // v_lshlrev_b32_e32 v3, 1, v3
            0xDC708000u, 0x00020302u, // BREAK_OUT: global_store_dword v2, v3, s[2:3]
            0xBF810000u,              // s_endpgm
            0x3A0806FFu, 0x0000EEEEu, // EARLY: v_xor_b32_e32 v4, 0xeeee, v3
            0xDC708000u, 0x00020402u, // global_store_dword v2, v4, s[2:3]
            0xBF810000u,              // s_endpgm
            0x7E0802FFu, 0x00001234u, // TOP_EXIT: v_mov_b32_e32 v4, 0x1234
            0xDC708000u, 0x00020402u, // global_store_dword v2, v4, s[2:3]
            0xBF810000u,              // s_endpgm
        };
        spec.grid_size = {4u, 1u, 1u};
        spec.params = {2u, 1u, 2u, 5u};
        spec.input_dwords.resize(128);
        spec.output_dword_count = 128;
        std::vector<uint32_t> expected(128);
        for (uint32_t gid = 0; gid < 128; ++gid)
        {
            const uint32_t k = gid / 32u;
            spec.input_dwords[gid] = hashInput(gid);
            uint32_t v = spec.input_dwords[gid];
            if (k == 3u)
            {
                expected[gid] = 0x1234u;
                continue;
            }
            bool done = false;
            for (uint32_t i = 1; !done; ++i)
            {
                v += i;
                if (i >= spec.params[0])
                {
                    v ^= 0x55u;
                    if (k == spec.params[1])
                    {
                        expected[gid] = v;
                        done = true;
                        break;
                    }
                    if (k == spec.params[2])
                    {
                        expected[gid] = v ^ 0xEEEEu;
                        done = true;
                        break;
                    }
                    v += 7u;
                }
                if (i >= spec.params[3])
                {
                    expected[gid] = v << 1;
                    done = true;
                }
            }
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // if (a && b) THEN else ELSE with scalar short-circuit branches; both tests jump to ELSE.
    bool testCfgShortCircuit(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "cfg_short_circuit";
        spec.gfx10_code = {
            0x8F098508u,              // s_lshl_b32 s9, s8, 5
            0x4A020009u,              // v_add_nc_u32_e32 v1, s9, v0
            0x34040282u,              // v_lshlrev_b32_e32 v2, 2, v1
            0xDC308000u, 0x03000002u, // global_load_dword v3, v2, s[0:1]
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0x870A8108u,              // s_and_b32 s10, s8, 1
            0x870B8208u,              // s_and_b32 s11, s8, 2
            0xBF06800Au,              // s_cmp_eq_u32 s10, 0
            0xBF850005u,              // s_cbranch_scc1 ELSE
            0x4A060685u,              // v_add_nc_u32_e32 v3, 5, v3
            0xBF06800Bu,              // s_cmp_eq_u32 s11, 0
            0xBF850002u,              // s_cbranch_scc1 ELSE
            0x34060683u,              // THEN: v_lshlrev_b32_e32 v3, 3, v3
            0xBF820009u,              // s_branch END
            0x4A060689u,              // ELSE: v_add_nc_u32_e32 v3, 9, v3 (x9: too big to duplicate)
            0x4A060689u, 0x4A060689u, 0x4A060689u, 0x4A060689u,
            0x4A060689u, 0x4A060689u, 0x4A060689u, 0x4A060689u,
            0x4A060681u,              // END: v_add_nc_u32_e32 v3, 1, v3 (x9)
            0x4A060681u, 0x4A060681u, 0x4A060681u, 0x4A060681u,
            0x4A060681u, 0x4A060681u, 0x4A060681u, 0x4A060681u,
            0xDC708000u, 0x00020302u, // global_store_dword v2, v3, s[2:3]
            0xBF810000u,              // s_endpgm
        };
        spec.grid_size = {4u, 1u, 1u};
        spec.input_dwords.resize(128);
        spec.output_dword_count = 128;
        std::vector<uint32_t> expected(128);
        for (uint32_t gid = 0; gid < 128; ++gid)
        {
            const uint32_t k = gid / 32u;
            spec.input_dwords[gid] = hashInput(gid);
            uint32_t v = spec.input_dwords[gid];
            if ((k & 1u) != 0u) v += 5u;
            v = ((k & 1u) != 0u && (k & 2u) != 0u) ? (v << 3) : (v + 81u);
            expected[gid] = v + 9u;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // An irreducible loop: workgroup 1 enters it at its second block. The structurizer gives the cycle a header
    // that dispatches to the entry each edge was aimed at.
    bool testCfgIrreducibleLoop(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "cfg_irreducible_loop";
        spec.gfx10_code = {
            0x8F098508u,              // s_lshl_b32 s9, s8, 5
            0x4A020009u,              // v_add_nc_u32_e32 v1, s9, v0
            0x34040282u,              // v_lshlrev_b32_e32 v2, 2, v1
            0xDC308000u, 0x03000002u, // global_load_dword v3, v2, s[0:1]
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0xBE8A0380u,              // s_mov_b32 s10, 0
            0xBF068108u,              // s_cmp_eq_u32 s8, 1
            0xBF850002u,              // s_cbranch_scc1 MID
            0x4A060683u,              // HEAD: v_add_nc_u32_e32 v3, 3, v3
            0x800A810Au,              // s_add_u32 s10, s10, 1
            0x34060681u,              // MID: v_lshlrev_b32_e32 v3, 1, v3
            0x800A810Au,              // s_add_u32 s10, s10, 1
            0xBF0A040Au,              // s_cmp_lt_u32 s10, s4
            0xBF85FFFAu,              // s_cbranch_scc1 HEAD
            0xDC708000u, 0x00020302u, // global_store_dword v2, v3, s[2:3]
            0xBF810000u,              // s_endpgm
        };
        spec.grid_size = {2u, 1u, 1u};
        spec.params = {7u, 0u, 0u, 0u};
        spec.input_dwords.resize(64);
        spec.output_dword_count = 64;
        std::vector<uint32_t> expected(64);
        for (uint32_t gid = 0; gid < 64; ++gid)
        {
            spec.input_dwords[gid] = hashInput(gid);
            uint32_t v = spec.input_dwords[gid];
            uint32_t i = 0;
            bool at_head = gid < 32u;
            do
            {
                if (at_head)
                {
                    v += 3u;
                    ++i;
                }
                at_head = true;
                v <<= 1;
                ++i;
            } while (i < spec.params[0]);
            expected[gid] = v;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // FSSM mode: the UMD's user SGPRs as a root signature places them.
    // s[0:1] root SRV VA, s[2:3] root UAV VA, s4..s7 root constants (s6 is an s_buffer_load offset).
    bool testFssmRootData(std::string_view preferred_vk)
    {
        namespace sh = ame::shader;
        DispatchSpec spec{};
        spec.name = "fssm_root_constants_and_descriptors";
        spec.sgpr_count = 24u;
        spec.gfx10_code = {
            0xBE900300u,              // s_mov_b32 s16, s0
            0x8811FF01u, 0x00010000u, // s_or_b32 s17, s1, 0x10000
            0xBE9203C1u,              // s_mov_b32 s18, -1
            0xBE9303FFu, 0x11014FACu, // s_mov_b32 s19, 0x11014fac
            0xF4000200u, 0xFA000004u, // s_load_dword s8, s[0:1], 0x4
            0xF4200248u, 0x0C000000u, // s_buffer_load_dword s9, s[16:19], s6
            0xBE8C0302u,              // s_mov_b32 s12, s2
            0xBE8D0303u,              // s_mov_b32 s13, s3
            0xBE8E03C1u,              // s_mov_b32 s14, -1
            0xBE8F03FFu, 0x11014FACu, // s_mov_b32 s15, 0x11014fac
            0x34020082u,              // v_lshlrev_b32 v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword v2, v1, s[0:1]
            0xBF8C0070u,              // s_waitcnt vmcnt(0) lgkmcnt(0)
            0x4A040404u,              // v_add_nc_u32 v2, s4, v2
            0x3A040405u,              // v_xor_b32 v2, s5, v2
            0x4A040408u,              // v_add_nc_u32 v2, s8, v2
            0x4A040409u,              // v_add_nc_u32 v2, s9, v2
            0x4A040407u,              // v_add_nc_u32 v2, s7, v2
            0xE0701000u, 0x80030201u, // buffer_store_dword v2, v1, s[12:15], 0 offen
            0xBF810000u,              // s_endpgm
        };
        auto entry = [](uint32_t type, uint8_t dword, uint32_t count, uint8_t slot) {
            sh::RootLayoutEntry e{};
            e.root_type = type;
            e.first_user_data_dword = dword;
            e.user_sgprs = count;
            e.root_slot = slot;
            return e;
        };
        spec.root_layout = {entry(sh::root_entry::descriptor, 0, 2, 0), entry(sh::root_entry::descriptor, 2, 2, 1),
                            entry(sh::root_entry::constants, 4, 4, 2)};
        spec.used_resources.resize(2);
        spec.used_resources[0].root_type = sh::root_entry::descriptor;
        spec.used_resources[0].resource_type = 0; // SRV
        spec.used_resources[0].first_user_data_dword = 0;
        spec.used_resources[1].root_type = sh::root_entry::descriptor;
        spec.used_resources[1].resource_type = 3; // UAV
        spec.used_resources[1].first_user_data_dword = 2;
        spec.params = {0x1000u, 0x5A5A5A5Au, 12u, 7u};
        spec.input_dwords.resize(32);
        spec.output_dword_count = 32;
        for (uint32_t i = 0; i < 32; ++i)
        {
            spec.input_dwords[i] = 0x01234567u * (i + 3u);
        }
        std::vector<uint32_t> expected(32);
        for (uint32_t i = 0; i < 32; ++i)
        {
            expected[i] = ((spec.input_dwords[i] + spec.params[0]) ^ spec.params[1]) + spec.input_dwords[1] +
                          spec.input_dwords[spec.params[2] / 4u] + spec.params[3];
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Wave64, FSSM mode: a V# from a descriptor table (user data 0) whose stride only the V# holds, as for a CBV
    // or typed SRV indexed with buffer_load_dwordx4 idxen. s[2:3] is a root UAV VA.
    bool testFssmTableVsharpStride(std::string_view preferred_vk)
    {
        namespace sh = ame::shader;
        DispatchSpec spec{};
        spec.name = "wave64_fssm_table_vsharp_stride";
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {64u, 1u, 1u};
        spec.vgpr_count = 16u;
        spec.sgpr_count = 24u;
        constexpr uint32_t kStride = 24u;
        constexpr uint32_t kVsharp = 96u;
        spec.gfx10_code = {
            0xF4080200u, 0xFA000180u, // s_load_dwordx4 s[8:11], s[0:1], 0x180
            0xBE8C0302u,              // s_mov_b32 s12, s2
            0xBE8D0303u,              // s_mov_b32 s13, s3
            0xBE8E03C1u,              // s_mov_b32 s14, -1
            0xBE8F03FFu, 0x11014FACu, // s_mov_b32 s15, 0x11014fac
            0x16020085u,              // v_mul_u32_u24 v1, 5, v0
            0x3602028Fu,              // v_and_b32 v1, 15, v1
            0x160E0094u,              // v_mul_u32_u24 v7, 20, v0
            0xBF8C0070u,              // s_waitcnt vmcnt(0) lgkmcnt(0)
            0xE0382000u, 0x80020201u, // buffer_load_dwordx4 v[2:5], v1, s[8:11], 0 idxen
            0xE0302008u, 0x80020601u, // buffer_load_dword v6, v1, s[8:11], 0 idxen offset:8
            0xBF8C0070u,              // s_waitcnt vmcnt(0) lgkmcnt(0)
            0xE0781000u, 0x80030207u, // buffer_store_dwordx4 v[2:5], v7, s[12:15], 0 offen
            0xE0701010u, 0x80030607u, // buffer_store_dword v6, v7, s[12:15], 0 offen offset:16
            0xBF810000u,              // s_endpgm
        };
        auto entry = [](uint32_t type, uint8_t dword, uint32_t count, uint8_t slot) {
            sh::RootLayoutEntry e{};
            e.root_type = type;
            e.first_user_data_dword = dword;
            e.user_sgprs = count;
            e.root_slot = slot;
            return e;
        };
        spec.root_layout = {entry(sh::root_entry::table, 0, 1, 0), entry(sh::root_entry::descriptor, 2, 2, 1)};
        spec.used_resources.resize(2);
        spec.used_resources[0].root_type = sh::root_entry::table;
        spec.used_resources[0].resource_type = 2; // CBV, as in the title's VS
        spec.used_resources[0].first_user_data_dword = 0;
        spec.used_resources[0].table_offset_dwords = kVsharp;
        spec.used_resources[0].descriptor_dwords = 4;
        spec.used_resources[1].root_type = sh::root_entry::descriptor;
        spec.used_resources[1].resource_type = 3; // UAV
        spec.used_resources[1].first_user_data_dword = 2;
        spec.input_dwords.resize(kVsharp + 4u);
        for (uint32_t i = 0; i < kVsharp; ++i)
        {
            spec.input_dwords[i] = 0x9E3779B9u * (i + 1u);
        }
        spec.input_dwords[kVsharp + 0u] = 0u;            // base: input buffer + 0
        spec.input_dwords[kVsharp + 1u] = kStride << 16; // STRIDE [29:16]
        spec.input_dwords[kVsharp + 2u] = 16u;           // NUM_RECORDS (elements)
        spec.input_dwords[kVsharp + 3u] = 0x0002403Cu;   // word 3 of a d3d12_xs CBV
        spec.vsharp_input_dword = kVsharp;
        spec.output_dword_count = 64u * 5u;
        std::vector<uint32_t> expected(spec.output_dword_count);
        for (uint32_t lane = 0; lane < 64u; ++lane)
        {
            const uint32_t row = ((lane * 5u) & 15u) * (kStride / 4u);
            for (uint32_t c = 0; c < 4u; ++c)
            {
                expected[lane * 5u + c] = spec.input_dwords[row + c];
            }
            expected[lane * 5u + 4u] = spec.input_dwords[row + 2u];
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // RDNA2 memory atomics as the Radeon computes them. Float min/max are IEEE minNum/maxNum with -0 < +0 and
    // flushed f32 denormals; a signalling NaN wins and is quieted.
    template <typename T>
    struct FloatBitsRef
    {
        static constexpr bool wide = sizeof(T) == 8;
        static constexpr T sign = T{1} << (sizeof(T) * 8 - 1);
        static constexpr T abs_mask = sign - 1;
        static constexpr T inf = wide ? T(0x7FF0000000000000ull) : T(0x7F800000u);
        static constexpr T quiet = wide ? T(0x0008000000000000ull) : T(0x00400000u);
        static constexpr T min_normal = wide ? T(0x0010000000000000ull) : T(0x00800000u);

        static bool nan(T x) { return (x & abs_mask) > inf; }
        static bool snan(T x) { return nan(x) && (x & quiet) == 0; }
        static T flush(T x) { return (!wide && (x & abs_mask) < min_normal) ? (x & sign) : x; }
        static T key(T x) { return (x & sign) ? T(~x) : T(x | sign); }

        static T minmax(bool is_min, T mem, T data)
        {
            if (snan(data)) return data | quiet;
            if (snan(mem)) return mem | quiet;
            if (nan(data) && nan(mem)) return data;
            const T m = flush(mem);
            const T d = flush(data);
            if (nan(data)) return m;
            if (nan(mem)) return d;
            return (is_min ? key(d) < key(m) : key(d) > key(m)) ? d : m;
        }

        static bool equal(T a, T b)
        {
            if (nan(a) || nan(b)) return false;
            const T fa = flush(a);
            const T fb = flush(b);
            return fa == fb || ((fa | fb) & abs_mask) == 0;
        }
    };

    template <typename T>
    T atomicRef(std::string_view op, T mem, T data, T cmp)
    {
        using S = std::make_signed_t<T>;
        using F = FloatBitsRef<T>;
        if (op == "add") return T(mem + data);
        if (op == "sub") return T(mem - data);
        if (op == "and") return mem & data;
        if (op == "or") return mem | data;
        if (op == "xor") return mem ^ data;
        if (op == "umin") return std::min(mem, data);
        if (op == "umax") return std::max(mem, data);
        if (op == "smin") return T(std::min(S(mem), S(data)));
        if (op == "smax") return T(std::max(S(mem), S(data)));
        if (op == "swap") return data;
        if (op == "cmpswap") return mem == cmp ? data : mem;
        if (op == "inc") return mem >= data ? T(0) : T(mem + 1);
        if (op == "dec") return (mem == 0 || mem > data) ? data : T(mem - 1);
        if (op == "csub") return mem >= data ? T(mem - data) : T(0);
        if (op == "fmin") return F::minmax(true, mem, data);
        if (op == "fmax") return F::minmax(false, mem, data);
        if (op == "fcmpswap") return F::equal(mem, cmp) ? data : mem;
        return mem;
    }

    // global_atomic_<op> v8, v5, v3 (v[6:7] for cmpswap), s[2:3] glc, one op per 256-byte output region.
    bool testGlobalAtomicInt(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "global_atomic_int";
        spec.vgpr_count = 16u;
        spec.gfx10_code = {
            0x34020082u,               // v_lshlrev_b32 v1, 2, v0
            0xDC308000u, 0x02000001u,  // global_load_dword v2, v1, s[0:1]
            0xDC308080u, 0x03000001u,  // global_load_dword v3, v1, s[0:1] offset:128
            0xDC308100u, 0x04000001u,  // global_load_dword v4, v1, s[0:1] offset:256
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0x7E0C0303u,               // v_mov_b32 v6, v3
            0x7E0E0304u,               // v_mov_b32 v7, v4
            0x7E0A0301u,               // v_mov_b32 v5, v1
            0xDC708000u, 0x00020205u,  // global_store_dword v5, v2, s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDCC98000u, 0x08020305u,  // global_atomic_add v8, v5, v3, s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708080u, 0x00020805u,  // global_store_dword v5, v8, s[2:3] offset:128
            0x4A0A02FFu, 0x00000100u,  // v_add_nc_u32 v5, 0x100, v1
            0xDC708000u, 0x00020205u,  // global_store_dword v5, v2, s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDCCD8000u, 0x08020305u,  // global_atomic_sub v8, v5, v3, s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708080u, 0x00020805u,  // global_store_dword v5, v8, s[2:3] offset:128
            0x4A0A02FFu, 0x00000200u,  // v_add_nc_u32 v5, 0x200, v1
            0xDC708000u, 0x00020205u,  // global_store_dword v5, v2, s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDCE58000u, 0x08020305u,  // global_atomic_and v8, v5, v3, s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708080u, 0x00020805u,  // global_store_dword v5, v8, s[2:3] offset:128
            0x4A0A02FFu, 0x00000300u,  // v_add_nc_u32 v5, 0x300, v1
            0xDC708000u, 0x00020205u,  // global_store_dword v5, v2, s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDCE98000u, 0x08020305u,  // global_atomic_or v8, v5, v3, s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708080u, 0x00020805u,  // global_store_dword v5, v8, s[2:3] offset:128
            0x4A0A02FFu, 0x00000400u,  // v_add_nc_u32 v5, 0x400, v1
            0xDC708000u, 0x00020205u,  // global_store_dword v5, v2, s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDCED8000u, 0x08020305u,  // global_atomic_xor v8, v5, v3, s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708080u, 0x00020805u,  // global_store_dword v5, v8, s[2:3] offset:128
            0x4A0A02FFu, 0x00000500u,  // v_add_nc_u32 v5, 0x500, v1
            0xDC708000u, 0x00020205u,  // global_store_dword v5, v2, s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDCD98000u, 0x08020305u,  // global_atomic_umin v8, v5, v3, s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708080u, 0x00020805u,  // global_store_dword v5, v8, s[2:3] offset:128
            0x4A0A02FFu, 0x00000600u,  // v_add_nc_u32 v5, 0x600, v1
            0xDC708000u, 0x00020205u,  // global_store_dword v5, v2, s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDCE18000u, 0x08020305u,  // global_atomic_umax v8, v5, v3, s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708080u, 0x00020805u,  // global_store_dword v5, v8, s[2:3] offset:128
            0x4A0A02FFu, 0x00000700u,  // v_add_nc_u32 v5, 0x700, v1
            0xDC708000u, 0x00020205u,  // global_store_dword v5, v2, s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDCD58000u, 0x08020305u,  // global_atomic_smin v8, v5, v3, s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708080u, 0x00020805u,  // global_store_dword v5, v8, s[2:3] offset:128
            0x4A0A02FFu, 0x00000800u,  // v_add_nc_u32 v5, 0x800, v1
            0xDC708000u, 0x00020205u,  // global_store_dword v5, v2, s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDCDD8000u, 0x08020305u,  // global_atomic_smax v8, v5, v3, s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708080u, 0x00020805u,  // global_store_dword v5, v8, s[2:3] offset:128
            0x4A0A02FFu, 0x00000900u,  // v_add_nc_u32 v5, 0x900, v1
            0xDC708000u, 0x00020205u,  // global_store_dword v5, v2, s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDCC18000u, 0x08020305u,  // global_atomic_swap v8, v5, v3, s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708080u, 0x00020805u,  // global_store_dword v5, v8, s[2:3] offset:128
            0x4A0A02FFu, 0x00000A00u,  // v_add_nc_u32 v5, 0xa00, v1
            0xDC708000u, 0x00020205u,  // global_store_dword v5, v2, s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDCC58000u, 0x08020605u,  // global_atomic_cmpswap v8, v5, v[6:7], s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708080u, 0x00020805u,  // global_store_dword v5, v8, s[2:3] offset:128
            0x4A0A02FFu, 0x00000B00u,  // v_add_nc_u32 v5, 0xb00, v1
            0xDC708000u, 0x00020205u,  // global_store_dword v5, v2, s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDCF18000u, 0x08020305u,  // global_atomic_inc v8, v5, v3, s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708080u, 0x00020805u,  // global_store_dword v5, v8, s[2:3] offset:128
            0x4A0A02FFu, 0x00000C00u,  // v_add_nc_u32 v5, 0xc00, v1
            0xDC708000u, 0x00020205u,  // global_store_dword v5, v2, s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDCF58000u, 0x08020305u,  // global_atomic_dec v8, v5, v3, s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708080u, 0x00020805u,  // global_store_dword v5, v8, s[2:3] offset:128
            0x4A0A02FFu, 0x00000D00u,  // v_add_nc_u32 v5, 0xd00, v1
            0xDC708000u, 0x00020205u,  // global_store_dword v5, v2, s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDCD18000u, 0x08020305u,  // global_atomic_csub v8, v5, v3, s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708080u, 0x00020805u,  // global_store_dword v5, v8, s[2:3] offset:128
            0x4A0A02FFu, 0x00000E00u,  // v_add_nc_u32 v5, 0xe00, v1
            0xDC708000u, 0x00020205u,  // global_store_dword v5, v2, s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDCC88000u, 0x00020305u,  // global_atomic_add v5, v3, s[2:3]
            0xBF810000u,               // s_endpgm
        };
        constexpr std::string_view kOps[] = {"add",  "sub", "and",     "or",  "xor", "umin", "umax", "smin",
                                             "smax", "swap", "cmpswap", "inc", "dec", "csub", "add"};
        constexpr uint32_t kRegions = static_cast<uint32_t>(std::size(kOps));
        spec.input_dwords.resize(96);
        spec.output_dword_count = 64u * kRegions;
        const uint32_t mems[8] = {0u, 1u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu, 100u, 0x12345678u, 7u};
        const uint32_t datas[8] = {0u, 0xFFFFFFFFu, 1u, 0x80000001u, 100u, 7u, 0x87654321u, 6u};
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t mem = mems[i % 8] ^ (i >= 8 ? (i * 0x01010101u) : 0u);
            const uint32_t data = datas[(i / 2) % 8] + ((i / 16) * 3u);
            spec.input_dwords[i] = mem;
            spec.input_dwords[32 + i] = data;
            spec.input_dwords[64 + i] = (i % 3 == 0) ? mem : mem + 1u;
        }
        std::vector<uint32_t> expected(spec.output_dword_count, 0u);
        for (uint32_t k = 0; k < kRegions; ++k)
        {
            for (uint32_t i = 0; i < 32; ++i)
            {
                const uint32_t mem = spec.input_dwords[i];
                expected[64 * k + i] = atomicRef<uint32_t>(kOps[k], mem, spec.input_dwords[32 + i], spec.input_dwords[64 + i]);
                expected[64 * k + 32 + i] = (k + 1 == kRegions) ? 0u : mem;
            }
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Edge cases for global_atomic_fmin/fmax/fcmpswap: signed zeros, NaNs, denormals, infinities.
    bool testGlobalAtomicFloat(std::string_view preferred_vk, bool native)
    {
        DispatchSpec spec{};
        spec.name = native ? "global_atomic_float_native" : "global_atomic_float";
        spec.compile_opts.features.atomic_float32_min_max = native;
        spec.vgpr_count = 16u;
        spec.gfx10_code = {
            0x34020082u,               // v_lshlrev_b32 v1, 2, v0
            0xDC308000u, 0x02000001u,  // global_load_dword v2, v1, s[0:1]
            0xDC308080u, 0x03000001u,  // global_load_dword v3, v1, s[0:1] offset:128
            0xDC308100u, 0x04000001u,  // global_load_dword v4, v1, s[0:1] offset:256
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0x7E0C0303u,               // v_mov_b32 v6, v3
            0x7E0E0304u,               // v_mov_b32 v7, v4
            0x7E0A0301u,               // v_mov_b32 v5, v1
            0xDC708000u, 0x00020205u,  // global_store_dword v5, v2, s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDCFD8000u, 0x08020305u,  // global_atomic_fmin v8, v5, v3, s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708080u, 0x00020805u,  // global_store_dword v5, v8, s[2:3] offset:128
            0x4A0A02FFu, 0x00000100u,  // v_add_nc_u32 v5, 0x100, v1
            0xDC708000u, 0x00020205u,  // global_store_dword v5, v2, s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDD018000u, 0x08020305u,  // global_atomic_fmax v8, v5, v3, s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708080u, 0x00020805u,  // global_store_dword v5, v8, s[2:3] offset:128
            0x4A0A02FFu, 0x00000200u,  // v_add_nc_u32 v5, 0x200, v1
            0xDC708000u, 0x00020205u,  // global_store_dword v5, v2, s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDCF98000u, 0x08020605u,  // global_atomic_fcmpswap v8, v5, v[6:7], s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708080u, 0x00020805u,  // global_store_dword v5, v8, s[2:3] offset:128
            0xBF810000u,               // s_endpgm
        };
        constexpr std::string_view kOps[] = {"fmin", "fmax", "fcmpswap"};
        const uint32_t mems[32] = {0x00000000u, 0x80000000u, 0x3F800000u, 0x7FC00000u, 0x3F800000u, 0x7F800001u,
                                   0x7FC00001u, 0x00000001u, 0x00000000u, 0x80000001u, 0x00000000u, 0x00000002u,
                                   0x7F800000u, 0x3F800000u, 0x40000000u, 0xBF800000u, 0xFFC00000u, 0x3F800000u,
                                   0x80000001u, 0x80000000u, 0x00400000u, 0x00800000u, 0x7FC00000u, 0x7F800001u,
                                   0x7F800003u, 0x7FC00009u, 0x00000005u, 0xFF800000u, 0x7FC00000u, 0x00000005u,
                                   0x80000003u, 0x40000000u};
        const uint32_t datas[32] = {0x80000000u, 0x00000000u, 0x7FC00000u, 0x3F800000u, 0x7F800001u, 0x3F800000u,
                                    0x7FA00000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x80000001u, 0x00000001u,
                                    0xFF800000u, 0x40000000u, 0x3F800000u, 0xC0000000u, 0x3F800000u, 0xFFC00000u,
                                    0x80000000u, 0x80000001u, 0x00800000u, 0x00400000u, 0xFFC00005u, 0xFF800002u,
                                    0x7FC00007u, 0x7F80000Au, 0x7FC00000u, 0x7FC00000u, 0xFF800000u, 0x80000003u,
                                    0x00000005u, 0x40000000u};
        const uint32_t cmps[32] = {0x80000000u, 0x00000000u, 0x7FC00000u, 0x7FC00000u, 0x3F800000u, 0x7F800001u,
                                   0x7FC00001u, 0x00000000u, 0x00000001u, 0x80000000u, 0x00000000u, 0x00000001u,
                                   0x7F800000u, 0x3F800000u, 0x3F800000u, 0xBF800000u, 0xFFC00000u, 0x3F800001u,
                                   0x00000000u, 0x80000001u, 0x00000000u, 0x00800000u, 0x7FC00000u, 0x7F800001u,
                                   0x00000000u, 0x7FC00009u, 0x80000000u, 0xFF800000u, 0x7FC00000u, 0x00000000u,
                                   0x80000000u, 0x40000000u};
        spec.input_dwords.resize(96);
        spec.output_dword_count = 64u * 3u;
        for (uint32_t i = 0; i < 32; ++i)
        {
            spec.input_dwords[i] = mems[i];
            spec.input_dwords[32 + i] = datas[i];
            spec.input_dwords[64 + i] = cmps[i];
        }
        std::vector<uint32_t> expected(spec.output_dword_count, 0u);
        for (uint32_t k = 0; k < 3; ++k)
        {
            for (uint32_t i = 0; i < 32; ++i)
            {
                expected[64 * k + i] = atomicRef<uint32_t>(kOps[k], mems[i], datas[i], cmps[i]);
                expected[64 * k + 32 + i] = mems[i];
            }
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // MUBUF fmax / csub / fmin (glc) through a V# over the output buffer, offen addressing. The float edge cases
    // of testGlobalAtomicFloat, regions as there.
    bool testBufferAtomicFloat(std::string_view preferred_vk, bool native)
    {
        DispatchSpec spec{};
        spec.name = native ? "buffer_atomic_float_csub_native" : "buffer_atomic_float_csub";
        spec.compile_opts.features.atomic_float32_min_max = native;
        spec.vgpr_count = 16u;
        spec.sgpr_count = 24u;
        spec.gfx10_code = {
            0x34020082u,               // v_lshlrev_b32 v1, 2, v0
            0xDC308000u, 0x02000001u,  // global_load_dword v2, v1, s[0:1]
            0xDC308080u, 0x03000001u,  // global_load_dword v3, v1, s[0:1] offset:128
            0xBE900302u,               // s_mov_b32 s16, s2
            0xBE910303u,               // s_mov_b32 s17, s3
            0xBE9203C1u,               // s_mov_b32 s18, -1
            0xBE9303FFu, 0x11014FACu,  // s_mov_b32 s19, 0x11014fac
            0x4A0C02FFu, 0x00000100u,  // v_add_nc_u32 v6, 0x100, v1
            0x4A0E02FFu, 0x00000200u,  // v_add_nc_u32 v7, 0x200, v1
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708000u, 0x00020201u,  // global_store_dword v1, v2, s[2:3]
            0xDC708100u, 0x00020201u,  // global_store_dword v1, v2, s[2:3] offset:256
            0xDC708200u, 0x00020201u,  // global_store_dword v1, v2, s[2:3] offset:512
            0x7E080303u,               // v_mov_b32 v4, v3
            0x7E0A0303u,               // v_mov_b32 v5, v3
            0x7E100303u,               // v_mov_b32 v8, v3
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xE1005000u, 0x80040401u,  // buffer_atomic_fmax v4, v1, s[16:19], 0 offen glc
            0xE0D05000u, 0x80040506u,  // buffer_atomic_csub v5, v6, s[16:19], 0 offen glc
            0xE0FC5000u, 0x80040807u,  // buffer_atomic_fmin v8, v7, s[16:19], 0 offen glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708080u, 0x00020401u,  // global_store_dword v1, v4, s[2:3] offset:128
            0xDC708180u, 0x00020501u,  // global_store_dword v1, v5, s[2:3] offset:384
            0xDC708280u, 0x00020801u,  // global_store_dword v1, v8, s[2:3] offset:640
            0xBF810000u,               // s_endpgm
        };
        const uint32_t vals[16] = {0x00000000u, 0x80000000u, 0x3F800000u, 0x7FC00000u, 0x7F800001u, 0x7FA00000u,
                                   0x00000001u, 0x80000001u, 0x00800000u, 0x00400000u, 0xFFC00005u, 0xFF800002u,
                                   0x7F800000u, 0xFF800000u, 0x40000000u, 0xC0000000u};
        spec.input_dwords.resize(64);
        spec.output_dword_count = 192;
        for (uint32_t i = 0; i < 32; ++i)
        {
            spec.input_dwords[i] = vals[i % 16];
            spec.input_dwords[32 + i] = vals[(i * 7 + 3) % 16];
        }
        constexpr std::string_view kOps[] = {"fmax", "csub", "fmin"};
        std::vector<uint32_t> expected(spec.output_dword_count, 0u);
        for (uint32_t k = 0; k < 3; ++k)
        {
            for (uint32_t i = 0; i < 32; ++i)
            {
                const uint32_t mem = spec.input_dwords[i];
                expected[64 * k + i] = atomicRef<uint32_t>(kOps[k], mem, spec.input_dwords[32 + i], 0u);
                expected[64 * k + 32 + i] = mem;
            }
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // 64-bit atomics (global_atomic_*_x2, glc) through a binding, one 512-byte region per op.
    bool testGlobalAtomicX2(std::string_view preferred_vk, bool native)
    {
        DispatchSpec spec{};
        spec.name = native ? "global_atomic_x2_native" : "global_atomic_x2";
        spec.compile_opts.features.atomic_float64_min_max = native;
        spec.vgpr_count = 16u;
        spec.gfx10_code = {
            0x34020083u,               // v_lshlrev_b32 v1, 3, v0
            0xDC348000u, 0x02000001u,  // global_load_dwordx2 v[2:3], v1, s[0:1]
            0xDC348100u, 0x04000001u,  // global_load_dwordx2 v[4:5], v1, s[0:1] offset:256
            0xDC348200u, 0x06000001u,  // global_load_dwordx2 v[6:7], v1, s[0:1] offset:512
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0x7E100304u,               // v_mov_b32 v8, v4
            0x7E120305u,               // v_mov_b32 v9, v5
            0x7E140306u,               // v_mov_b32 v10, v6
            0x7E160307u,               // v_mov_b32 v11, v7
            0x7E1C0301u,               // v_mov_b32 v14, v1
            0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDD498000u, 0x0C02040Eu,  // global_atomic_add_x2 v[12:13], v14, v[4:5], s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
            0x4A1C02FFu, 0x00000200u,  // v_add_nc_u32 v14, 0x200, v1
            0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDD4D8000u, 0x0C02040Eu,  // global_atomic_sub_x2 v[12:13], v14, v[4:5], s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
            0x4A1C02FFu, 0x00000400u,  // v_add_nc_u32 v14, 0x400, v1
            0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDD598000u, 0x0C02040Eu,  // global_atomic_umin_x2 v[12:13], v14, v[4:5], s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
            0x4A1C02FFu, 0x00000600u,  // v_add_nc_u32 v14, 0x600, v1
            0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDD5D8000u, 0x0C02040Eu,  // global_atomic_smax_x2 v[12:13], v14, v[4:5], s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
            0x4A1C02FFu, 0x00000800u,  // v_add_nc_u32 v14, 0x800, v1
            0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDD6D8000u, 0x0C02040Eu,  // global_atomic_xor_x2 v[12:13], v14, v[4:5], s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
            0x4A1C02FFu, 0x00000A00u,  // v_add_nc_u32 v14, 0xa00, v1
            0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDD418000u, 0x0C02040Eu,  // global_atomic_swap_x2 v[12:13], v14, v[4:5], s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
            0x4A1C02FFu, 0x00000C00u,  // v_add_nc_u32 v14, 0xc00, v1
            0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDD458000u, 0x0C02080Eu,  // global_atomic_cmpswap_x2 v[12:13], v14, v[8:11], s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
            0x4A1C02FFu, 0x00000E00u,  // v_add_nc_u32 v14, 0xe00, v1
            0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDD718000u, 0x0C02040Eu,  // global_atomic_inc_x2 v[12:13], v14, v[4:5], s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
            0x4A1C02FFu, 0x00001000u,  // v_add_nc_u32 v14, 0x1000, v1
            0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDD758000u, 0x0C02040Eu,  // global_atomic_dec_x2 v[12:13], v14, v[4:5], s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
            0x4A1C02FFu, 0x00001200u,  // v_add_nc_u32 v14, 0x1200, v1
            0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDD7D8000u, 0x0C02040Eu,  // global_atomic_fmin_x2 v[12:13], v14, v[4:5], s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
            0x4A1C02FFu, 0x00001400u,  // v_add_nc_u32 v14, 0x1400, v1
            0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDD818000u, 0x0C02040Eu,  // global_atomic_fmax_x2 v[12:13], v14, v[4:5], s[2:3] glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
            0xBF810000u,               // s_endpgm
        };
        constexpr std::string_view kOps[] = {"add", "sub", "umin", "smax", "xor", "swap", "cmpswap",
                                             "inc", "dec", "fmin", "fmax"};
        constexpr uint32_t kRegions = static_cast<uint32_t>(std::size(kOps));
        const uint64_t mems[16] = {0ull, 1ull, 0x7FFFFFFFFFFFFFFFull, 0x8000000000000000ull, 0xFFFFFFFFFFFFFFFFull,
                                   0x00000000FFFFFFFFull, 0x3FF0000000000000ull, 0x7FF8000000000000ull,
                                   0x7FF0000000000001ull, 0x0000000000000001ull, 0x8000000000000001ull,
                                   0xFFF8000000000000ull, 0x4000000000000000ull, 0xC000000000000000ull,
                                   0x7FF0000000000000ull, 0x0010000000000000ull};
        const uint64_t datas[16] = {0x8000000000000000ull, 0xFFFFFFFFFFFFFFFFull, 0x7FF8000000000000ull, 1ull,
                                    0x0000000100000000ull, 0x00000000FFFFFFFFull, 0x7FF0000000000002ull,
                                    0x3FF0000000000000ull, 0x7FF8000000000003ull, 0x8000000000000000ull,
                                    0x0000000000000002ull, 0x7FF8000000000005ull, 0xC000000000000000ull,
                                    0xFFF0000000000000ull, 0x0000000000000001ull, 0x000FFFFFFFFFFFFFull};
        spec.input_dwords.resize(192);
        spec.output_dword_count = 128u * kRegions;
        std::vector<uint64_t> mem(32), data(32), cmp(32);
        for (uint32_t i = 0; i < 32; ++i)
        {
            mem[i] = mems[i % 16] ^ (i >= 16 ? 0x0000000300000000ull : 0ull);
            data[i] = datas[(i + i / 16) % 16];
            cmp[i] = (i % 3 == 0) ? mem[i] : mem[i] + 1u;
            for (uint32_t h = 0; h < 2; ++h)
            {
                spec.input_dwords[2 * i + h] = static_cast<uint32_t>(mem[i] >> (32 * h));
                spec.input_dwords[64 + 2 * i + h] = static_cast<uint32_t>(data[i] >> (32 * h));
                spec.input_dwords[128 + 2 * i + h] = static_cast<uint32_t>(cmp[i] >> (32 * h));
            }
        }
        std::vector<uint32_t> expected(spec.output_dword_count, 0u);
        for (uint32_t k = 0; k < kRegions; ++k)
        {
            for (uint32_t i = 0; i < 32; ++i)
            {
                const uint64_t r = atomicRef<uint64_t>(kOps[k], mem[i], data[i], cmp[i]);
                for (uint32_t h = 0; h < 2; ++h)
                {
                    expected[128 * k + 2 * i + h] = static_cast<uint32_t>(r >> (32 * h));
                    expected[128 * k + 64 + 2 * i + h] = static_cast<uint32_t>(mem[i] >> (32 * h));
                }
            }
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Raw 64-bit addresses and an SGPR base of unknown provenance through the guest address table. FSSM mode
    // pushes the buffer device addresses as root constants. Also v_mad_u64_u32, sub-dword loads and stores,
    // dwordx3, a contended atomic and float max on raw addresses.
    bool testGlobalRawAddress(std::string_view preferred_vk)
    {
        namespace sh = ame::shader;
        DispatchSpec spec{};
        spec.name = "global_raw_address";
        spec.vgpr_count = 24u;
        spec.gfx10_code = {
            0xD5760A01u, 0x00010900u,  // v_mad_u64_u32 v[1:2], s10, v0, 4, s[0:1]
            0xD5760A03u, 0x00090900u,  // v_mad_u64_u32 v[3:4], s10, v0, 4, s[2:3]
            0xDC308000u, 0x057D0001u,  // global_load_dword v5, v[1:2], off
            0xDC308080u, 0x067D0001u,  // global_load_dword v6, v[1:2], off offset:128
            0xDC208100u, 0x077D0001u,  // global_load_ubyte v7, v[1:2], off offset:256
            0xDC2C8102u, 0x087D0001u,  // global_load_sshort v8, v[1:2], off offset:258
            0xDC3C8000u, 0x107D0001u,  // global_load_dwordx3 v[16:18], v[1:2], off
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0x4A120D05u,               // v_add_nc_u32 v9, v5, v6
            0xDC708000u, 0x007D0903u,  // global_store_dword v[3:4], v9, off
            0xDC708080u, 0x007D0703u,  // global_store_dword v[3:4], v7, off offset:128
            0xDC708100u, 0x007D0803u,  // global_store_dword v[3:4], v8, off offset:256
            0x34140082u,               // v_lshlrev_b32 v10, 2, v0
            0xDC708180u, 0x0002050Au,  // global_store_dword v10, v5, s[2:3] offset:384
            0xDC608200u, 0x007D0603u,  // global_store_byte v[3:4], v6, off offset:512
            0xD76D0013u, 0x044A2310u,  // v_add3_u32 v19, v16, v17, v18
            0xDC708400u, 0x007D1303u,  // global_store_dword v[3:4], v19, off offset:1024
            0x7E180281u,               // v_mov_b32 v12, 1
            0x7E1A0202u,               // v_mov_b32 v13, s2
            0x7E1C0203u,               // v_mov_b32 v14, s3
            0xBBFD0000u,               // s_waitcnt_vscnt null, 0x0
            0xDCC88300u, 0x007D0C0Du,  // global_atomic_add v[13:14], v12, off offset:768
            0xDD018280u, 0x0F7D0603u,  // global_atomic_fmax v15, v[3:4], v6, off offset:640 glc
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xDC708380u, 0x007D0F03u,  // global_store_dword v[3:4], v15, off offset:896
            0xBF810000u,               // s_endpgm
        };
        auto entry = [](uint32_t type, uint8_t dword, uint32_t count, uint8_t slot) {
            sh::RootLayoutEntry e{};
            e.root_type = type;
            e.first_user_data_dword = dword;
            e.user_sgprs = count;
            e.root_slot = slot;
            return e;
        };
        spec.root_layout = {entry(sh::root_entry::constants, 0, 4, 0), entry(sh::root_entry::constants, 4, 4, 1)};
        spec.input_dwords.resize(128);
        spec.output_dword_count = 288;
        for (uint32_t i = 0; i < 32; ++i)
        {
            spec.input_dwords[i] = 0x10203040u * (i + 1u);
            spec.input_dwords[32 + i] = f32ToU32(1.5f + static_cast<float>(i));
            spec.input_dwords[64 + i] = 0x8001F0A5u + i * 0x01010101u;
            spec.input_dwords[96 + i] = 0x55AA0000u + i;
        }
        const auto& in = spec.input_dwords;
        std::vector<uint32_t> expected(spec.output_dword_count, 0u);
        for (uint32_t i = 0; i < 32; ++i)
        {
            expected[i] = in[i] + in[32 + i];
            expected[32 + i] = in[64 + i] & 0xFFu;
            expected[64 + i] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(in[64 + i] >> 16)));
            expected[96 + i] = in[i];
            expected[128 + i] = in[32 + i] & 0xFFu;
            expected[160 + i] = in[32 + i];
            expected[256 + i] = in[i] + in[i + 1] + in[i + 2];
        }
        expected[192] = 32u;
        return verifyCase(spec, expected, preferred_vk);
    }

    // v_mad_u64_u32 / v_mad_i64_i32 results and carry-outs: the signed carry is bit 64 of the sign-extended sum.
    bool testMad64(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "v_mad_u64_u32_i64_i32";
        spec.vgpr_count = 16u;
        spec.sgpr_count = 16u;
        spec.gfx10_code = {
            0x34020082u,               // v_lshlrev_b32 v1, 2, v0
            0xDC308000u, 0x02000001u,  // global_load_dword v2, v1, s[0:1]
            0xDC308080u, 0x03000001u,  // global_load_dword v3, v1, s[0:1] offset:128
            0xDC308100u, 0x04000001u,  // global_load_dword v4, v1, s[0:1] offset:256
            0xDC308180u, 0x05000001u,  // global_load_dword v5, v1, s[0:1] offset:384
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xD5760806u, 0x04120702u,  // v_mad_u64_u32 v[6:7], s8, v2, v3, v[4:5]
            0xD5770908u, 0x04120702u,  // v_mad_i64_i32 v[8:9], s9, v2, v3, v[4:5]
            0xD501000Au, 0x00210280u,  // v_cndmask_b32_e64 v10, 0, 1, s8
            0xD501000Bu, 0x00250280u,  // v_cndmask_b32_e64 v11, 0, 1, s9
            0xDC708000u, 0x00020601u,  // global_store_dword v1, v6, s[2:3]
            0xDC708080u, 0x00020701u,  // global_store_dword v1, v7, s[2:3] offset:128
            0xDC708100u, 0x00020A01u,  // global_store_dword v1, v10, s[2:3] offset:256
            0xDC708180u, 0x00020801u,  // global_store_dword v1, v8, s[2:3] offset:384
            0xDC708200u, 0x00020901u,  // global_store_dword v1, v9, s[2:3] offset:512
            0xDC708280u, 0x00020B01u,  // global_store_dword v1, v11, s[2:3] offset:640
            0xBF810000u,               // s_endpgm
        };
        const uint32_t a[10] = {0xFFFFFFFFu, 2u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x80000000u, 0x7FFFFFFFu, 0xFFFFFFFFu, 1u,
                                0x10000u, 5u};
        const uint32_t b[10] = {0xFFFFFFFFu, 3u, 1u, 1u, 0x80000000u, 0x7FFFFFFFu, 0xFFFFFFFFu, 0x80000000u, 0x10000u, 7u};
        const uint64_t c[10] = {0xFFFFFFFFFFFFFFFFull, 0ull, 0ull, 1ull, 0x8000000000000000ull, 0x7FFFFFFFFFFFFFFFull,
                                0xFFFFFFFFFFFFFFFFull, 0x8000000000000000ull, 0xFFFFFFFFFFFFFFFFull, 0x9ABCDEF012345678ull};
        spec.input_dwords.resize(128);
        spec.output_dword_count = 192;
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t k = i % 10;
            spec.input_dwords[i] = a[k] ^ (i >= 10 ? i * 0x00010001u : 0u);
            spec.input_dwords[32 + i] = b[k] + (i >= 20 ? i : 0u);
            const uint64_t ci = c[k] + (i >= 10 ? (uint64_t{i} << 40) : 0ull);
            spec.input_dwords[64 + i] = static_cast<uint32_t>(ci);
            spec.input_dwords[96 + i] = static_cast<uint32_t>(ci >> 32);
        }
        std::vector<uint32_t> expected(spec.output_dword_count, 0u);
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t x = spec.input_dwords[i];
            const uint32_t y = spec.input_dwords[32 + i];
            const uint64_t ci = spec.input_dwords[64 + i] | (uint64_t{spec.input_dwords[96 + i]} << 32);
            const unsigned __int128 us = static_cast<unsigned __int128>(uint64_t{x} * y) + ci;
            const __int128 ss = static_cast<__int128>(int64_t{static_cast<int32_t>(x)} * static_cast<int32_t>(y)) +
                                static_cast<int64_t>(ci);
            const auto u = static_cast<uint64_t>(us);
            const auto s = static_cast<uint64_t>(ss);
            expected[i] = static_cast<uint32_t>(u);
            expected[32 + i] = static_cast<uint32_t>(u >> 32);
            expected[64 + i] = static_cast<uint32_t>(us >> 64) & 1u;
            expected[96 + i] = static_cast<uint32_t>(s);
            expected[128 + i] = static_cast<uint32_t>(s >> 32);
            expected[160 + i] = static_cast<uint32_t>(static_cast<unsigned __int128>(ss) >> 64) & 1u;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    bool testGlobalMemory(std::string_view preferred_vk)
    {
        std::string err;
        auto vk = ame::rdna2_oracle::VkComputeRunner::create(preferred_vk, &err);
        const bool native32 = vk.has_value() && vk->info().atomic_float32_min_max && vk->vendorId() == 0x1002u;
        const bool native64 = vk.has_value() && vk->info().atomic_float64_min_max && vk->vendorId() == 0x1002u;
        bool ok = true;
        ok &= testGlobalAtomicInt(preferred_vk);
        ok &= testGlobalAtomicFloat(preferred_vk, false);
        if (native32)
        {
            ok &= testGlobalAtomicFloat(preferred_vk, true);
        }
        ok &= testBufferAtomicFloat(preferred_vk, false);
        if (native32)
        {
            ok &= testBufferAtomicFloat(preferred_vk, true);
        }
        ok &= testGlobalAtomicX2(preferred_vk, false);
        if (native64)
        {
            ok &= testGlobalAtomicX2(preferred_vk, true);
        }
        ok &= testGlobalRawAddress(preferred_vk);
        ok &= testMad64(preferred_vk);
        return ok;
    }

    // Registers as SSA values (promoteFunctionVariables).
    // A loop carries an SGPR counter and a VGPR accumulator with an early exit per workgroup.
    // An s_and_saveexec region writes v5 and loads v9 for some lanes only; VCC and EXEC survive the loop.
    std::pair<uint32_t, uint32_t> ssaLoopExpected(const DispatchSpec& spec, uint32_t gid, uint32_t wave_lanes,
                                                    uint32_t vcc_lanes, uint32_t load_offset)
    {
        const uint32_t lane = gid % wave_lanes;
        const uint32_t wg = gid / wave_lanes;
        const uint32_t x = spec.input_dwords[gid];
        uint32_t acc = 0u, v5 = 0x111u, v9 = 0xAAAAu;
        for (uint32_t i = 0;;)
        {
            acc += i;
            if (((i + x) & 1u) != 0u)
            {
                v5 ^= acc;
                v9 = spec.input_dwords[gid + load_offset] + i;
            }
            ++i;
            if (i == spec.params[1] + wg) break;
            if (i < spec.params[0]) continue;
            acc += 0x100u;
            break;
        }
        return {((lane < vcc_lanes) ? v5 : acc) ^ v9, 1u + v5};
    }

    bool testSsaLoopPartialExec(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "ssa_loop_partial_exec";
        spec.sgpr_count = 32u;
        spec.gfx10_code = {
            0x8F098508u,              // [ 0] s_lshl_b32 s9, s8, 5
            0x4A020009u,              // [ 1] v_add_nc_u32_e32 v1, s9, v0
            0x34040282u,              // [ 2] v_lshlrev_b32_e32 v2, 2, v1
            0xDC308000u, 0x03000002u, // [ 3] global_load_dword v3, v2, s[0:1]
            0xBF8C3F70u,              // [ 5] s_waitcnt vmcnt(0)
            0x7E080280u,              // [ 6] v_mov_b32_e32 v4, 0
            0x7E0A02FFu, 0x00000111u, // [ 7] v_mov_b32_e32 v5, 0x111
            0x7E1202FFu, 0x0000AAAAu, // [ 9] v_mov_b32_e32 v9, 0xaaaa
            0x7D880094u,              // [11] v_cmp_gt_u32_e32 vcc_lo, 20, v0
            0xBE8C037Eu,              // [12] s_mov_b32 s12, exec_lo
            0x800B0805u,              // [13] s_add_u32 s11, s5, s8
            0xBE8A0380u,              // [14] s_mov_b32 s10, 0
            0x4A08080Au,              // [15] LOOP: v_add_nc_u32_e32 v4, s10, v4
            0x4A0C060Au,              // [16] v_add_nc_u32_e32 v6, s10, v3
            0x360C0C81u,              // [17] v_and_b32_e32 v6, 1, v6
            0xD4C5000Eu, 0x00020C80u, // [18] v_cmp_ne_u32_e64 s14, 0, v6
            0xBE8D3C0Eu,              // [20] s_and_saveexec_b32 s13, s14
            0x3A0A0905u,              // [21] v_xor_b32_e32 v5, v5, v4
            0xDC308100u, 0x09000002u, // [22] global_load_dword v9, v2, s[0:1] offset:256
            0xBF8C3F70u,              // [24] s_waitcnt vmcnt(0)
            0x4A12120Au,              // [25] v_add_nc_u32_e32 v9, s10, v9
            0xBEFE030Du,              // [26] s_mov_b32 exec_lo, s13
            0x800A810Au,              // [27] s_add_u32 s10, s10, 1
            0xBF060B0Au,              // [28] s_cmp_eq_u32 s10, s11
            0xBF850004u,              // [29] s_cbranch_scc1 EXIT
            0xBF0A040Au,              // [30] s_cmp_lt_u32 s10, s4
            0xBF85FFEFu,              // [31] s_cbranch_scc1 LOOP
            0x4A0808FFu, 0x00000100u, // [32] v_add_nc_u32_e32 v4, 0x100, v4
            0x020E0B04u,              // [34] EXIT: v_cndmask_b32_e32 v7, v4, v5, vcc_lo
            0xD5010008u, 0x00310280u, // [35] v_cndmask_b32_e64 v8, 0, 1, s12
            0x3A0E1307u,              // [37] v_xor_b32_e32 v7, v7, v9
            0x4A100B08u,              // [38] v_add_nc_u32_e32 v8, v8, v5
            0xDC708000u, 0x00020702u, // [39] global_store_dword v2, v7, s[2:3]
            0xDC708200u, 0x00020802u, // [41] global_store_dword v2, v8, s[2:3] offset:512
            0xBF810000u,              // [43] s_endpgm
        };
        spec.grid_size = {4u, 1u, 1u};
        spec.params = {4u, 2u, 0u, 0u};
        spec.input_dwords.resize(192);
        for (uint32_t i = 0; i < spec.input_dwords.size(); ++i) spec.input_dwords[i] = hashInput(i);
        spec.output_dword_count = 256;
        std::vector<uint32_t> expected(256);
        for (uint32_t gid = 0; gid < 128; ++gid)
        {
            const auto [a, b] = ssaLoopExpected(spec, gid, 32u, 20u, 64u);
            expected[gid] = a;
            expected[gid + 128u] = b;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    // Wave64 with a partial launch EXEC from the params, VCC over lanes 0-39 and 64-bit saved masks.
    bool testSsaLoopPartialExecWave64(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "ssa_loop_partial_exec_wave64";
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {64u, 1u, 1u};
        spec.sgpr_count = 32u;
        spec.gfx10_code = {
            0x8F098608u,              // [ 0] s_lshl_b32 s9, s8, 6
            0x4A020009u,              // [ 1] v_add_nc_u32_e32 v1, s9, v0
            0x34040282u,              // [ 2] v_lshlrev_b32_e32 v2, 2, v1
            0xDC308000u, 0x03000002u, // [ 3] global_load_dword v3, v2, s[0:1]
            0xBF8C3F70u,              // [ 5] s_waitcnt vmcnt(0)
            0xBEFE0406u,              // [ 6] s_mov_b64 exec, s[6:7]
            0x7E080280u,              // [ 7] v_mov_b32_e32 v4, 0
            0x7E0A02FFu, 0x00000111u, // [ 8] v_mov_b32_e32 v5, 0x111
            0x7E1202FFu, 0x0000AAAAu, // [10] v_mov_b32_e32 v9, 0xaaaa
            0x7D8800A8u,              // [12] v_cmp_gt_u32_e32 vcc, 40, v0
            0xBE8C047Eu,              // [13] s_mov_b64 s[12:13], exec
            0x800B0805u,              // [14] s_add_u32 s11, s5, s8
            0xBE8A0380u,              // [15] s_mov_b32 s10, 0
            0x4A08080Au,              // [16] LOOP: v_add_nc_u32_e32 v4, s10, v4
            0x4A0C060Au,              // [17] v_add_nc_u32_e32 v6, s10, v3
            0x360C0C81u,              // [18] v_and_b32_e32 v6, 1, v6
            0xD4C5000Eu, 0x00020C80u, // [19] v_cmp_ne_u32_e64 s[14:15], 0, v6
            0xBE90240Eu,              // [21] s_and_saveexec_b64 s[16:17], s[14:15]
            0x3A0A0905u,              // [22] v_xor_b32_e32 v5, v5, v4
            0xDC308400u, 0x09000002u, // [23] global_load_dword v9, v2, s[0:1] offset:1024
            0xBF8C3F70u,              // [25] s_waitcnt vmcnt(0)
            0x4A12120Au,              // [26] v_add_nc_u32_e32 v9, s10, v9
            0xBEFE0410u,              // [27] s_mov_b64 exec, s[16:17]
            0x800A810Au,              // [28] s_add_u32 s10, s10, 1
            0xBF060B0Au,              // [29] s_cmp_eq_u32 s10, s11
            0xBF850004u,              // [30] s_cbranch_scc1 EXIT
            0xBF0A040Au,              // [31] s_cmp_lt_u32 s10, s4
            0xBF85FFEFu,              // [32] s_cbranch_scc1 LOOP
            0x4A0808FFu, 0x00000100u, // [33] v_add_nc_u32_e32 v4, 0x100, v4
            0x020E0B04u,              // [35] EXIT: v_cndmask_b32_e32 v7, v4, v5, vcc
            0xD5010008u, 0x00310280u, // [36] v_cndmask_b32_e64 v8, 0, 1, s[12:13]
            0x3A0E1307u,              // [38] v_xor_b32_e32 v7, v7, v9
            0x4A100B08u,              // [39] v_add_nc_u32_e32 v8, v8, v5
            0xDC708000u, 0x00020702u, // [40] global_store_dword v2, v7, s[2:3]
            0xDC708400u, 0x00020802u, // [42] global_store_dword v2, v8, s[2:3] offset:1024
            0xBF810000u,              // [44] s_endpgm
        };
        constexpr uint64_t kExec = 0xFFFF00FF7FFFFFFEull;
        spec.grid_size = {4u, 1u, 1u};
        spec.params = {4u, 2u, static_cast<uint32_t>(kExec), static_cast<uint32_t>(kExec >> 32)};
        spec.input_dwords.resize(512);
        for (uint32_t i = 0; i < spec.input_dwords.size(); ++i) spec.input_dwords[i] = hashInput(i);
        spec.output_dword_count = 512;
        std::vector<uint32_t> expected(512); // lanes off in the launch EXEC store nothing
        for (uint32_t gid = 0; gid < 256; ++gid)
        {
            if (!laneOn(kExec, gid % 64u)) continue;
            const auto [a, b] = ssaLoopExpected(spec, gid, 64u, 40u, 256u);
            expected[gid] = a;
            expected[gid + 256u] = b;
        }
        return verifyCase(spec, expected, preferred_vk);
    }

    void printVkInfo(const char* label, const ame::rdna2_oracle::VkDeviceInfo& info)
    {
        std::cout << label << info.device_name << " (vendor=0x" << std::hex << info.vendor_id << std::dec
                  << ", api=" << VK_API_VERSION_MAJOR(info.api_version) << "."
                  << VK_API_VERSION_MINOR(info.api_version) << "." << VK_API_VERSION_PATCH(info.api_version)
                  << ", VK_EXT_shader_object=" << (info.shader_object_active ? "ACTIVE" : "fallback")
                  << ", fp16=" << (info.shader_float16_active ? "yes" : "no")
                  << ", int8=" << (info.shader_int8_active ? "yes" : "no")
                  << ", subgroup_size_ctrl=" << (info.subgroup_size_control_active ? "yes" : "no") << ")\n";
    }

    bool runBvhCases(std::string_view preferred_vk, bool wave64);

    // The case again (named <name>_root) as a program whose input and output addresses at s[0:1] and s[2:3] are
    // root descriptors (SRV, UAV): the compute path that may go through TIR, which raw code does not.
    bool verifyCaseWithRootDescriptors(DispatchSpec spec, const std::vector<uint32_t>& expected,
                                       std::string_view preferred_vk)
    {
        namespace sh = ame::shader;
        auto descriptor = [](uint8_t dword, uint8_t slot, uint32_t resource_type) {
            sh::RootLayoutEntry e{};
            e.root_type = sh::root_entry::descriptor;
            e.first_user_data_dword = dword;
            e.user_sgprs = 2u;
            e.root_slot = slot;
            sh::UsedResourceEntry r{};
            r.root_type = sh::root_entry::descriptor;
            r.resource_type = resource_type;
            r.first_user_data_dword = dword;
            return std::pair{e, r};
        };
        const auto [in_entry, in_res] = descriptor(0u, 0u, 0u);   // SRV
        const auto [out_entry, out_res] = descriptor(2u, 1u, 3u); // UAV
        spec.name += "_root";
        spec.root_layout = {in_entry, out_entry};
        spec.used_resources = {in_res, out_res};
        return verifyCase(spec, expected, preferred_vk);
    }

    // FMAs round once on GFX10.3. Each lane's c cancels the rounded product a * b, so a fused result is the
    // product's rounding error and an unfused one is 0 (RADV splits an Fma that is not NoContraction).
    namespace fused
    {
        // f16 <-> double for the finite values used here (denormals included); rounding to nearest even.
        double f16ToDouble(uint16_t h)
        {
            const double sign = (h & 0x8000u) != 0u ? -1.0 : 1.0;
            const uint32_t exp = (h >> 10) & 0x1Fu;
            if (exp == 0u) return sign * std::ldexp(static_cast<double>(h & 0x3FFu), -24);
            return sign * std::ldexp(1.0 + (h & 0x3FFu) / 1024.0, static_cast<int>(exp) - 15);
        }
        uint16_t f16FromDouble(double x)
        {
            const uint16_t sign = std::signbit(x) ? 0x8000u : 0u;
            if (std::fabs(x) < 0x1p-14)
            {
                return static_cast<uint16_t>(sign | static_cast<uint16_t>(std::nearbyint(std::fabs(x) * 0x1p24)));
            }
            int e = 0;
            std::frexp(std::fabs(x), &e);
            e -= 1;
            double frac = std::nearbyint((std::fabs(x) / std::ldexp(1.0, e) - 1.0) * 1024.0);
            if (frac == 1024.0)
            {
                frac = 0.0;
                ++e;
            }
            return static_cast<uint16_t>(sign | ((e + 15) << 10) | static_cast<uint16_t>(frac));
        }
        // a, b, and c = -round(a * b), all f16.
        std::array<uint16_t, 3> f16Triple(double a, double b)
        {
            const uint16_t ha = f16FromDouble(a);
            const uint16_t hb = f16FromDouble(b);
            const uint16_t hc = f16FromDouble(-(f16ToDouble(ha) * f16ToDouble(hb)));
            return {ha, hb, hc};
        }
        uint16_t f16Fma(const std::array<uint16_t, 3>& t)
        {
            // The product of two f16 values is exact in a double, and so is its sum with an f16 c here.
            return f16FromDouble(f16ToDouble(t[0]) * f16ToDouble(t[1]) + f16ToDouble(t[2]));
        }
    } // namespace fused

    bool testFusedMultiplyAdd(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "fused_multiply_add";
        spec.vgpr_count = 24u;
        spec.gfx10_code = {
            0x34020082u,               // v_lshlrev_b32_e32 v1, 2, v0
            0x34040083u,               // v_lshlrev_b32_e32 v2, 3, v0
            0xDC308000u, 0x03000001u,  // global_load_dword v3, v1, s[0:1]
            0xDC308080u, 0x04000001u,  // global_load_dword v4, v1, s[0:1] offset:128
            0xDC308100u, 0x05000001u,  // global_load_dword v5, v1, s[0:1] offset:256
            0xDC308180u, 0x06000001u,  // global_load_dword v6, v1, s[0:1] offset:384
            0xDC308200u, 0x07000001u,  // global_load_dword v7, v1, s[0:1] offset:512
            0xDC308280u, 0x08000001u,  // global_load_dword v8, v1, s[0:1] offset:640
            0xDC348300u, 0x0A000002u,  // global_load_dwordx2 v[10:11], v2, s[0:1] offset:768
            0xDC348400u, 0x0C000002u,  // global_load_dwordx2 v[12:13], v2, s[0:1] offset:1024
            0xDC348500u, 0x0E000002u,  // global_load_dwordx2 v[14:15], v2, s[0:1] offset:1280
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xD54B0014u, 0x04160903u,  // v_fma_f32 v20, v3, v4, v5
            0xDC708000u, 0x00021401u,  // global_store_dword v1, v20, s[2:3]
            0x7E280305u,               // v_mov_b32_e32 v20, v5
            0x56280903u,               // v_fmac_f32_e32 v20, v3, v4
            0xDC708080u, 0x00021401u,  // global_store_dword v1, v20, s[2:3] offset:128
            0xCC200014u, 0x04160903u,  // v_fma_mix_f32 v20, v3, v4, v5
            0xDC708100u, 0x00021401u,  // global_store_dword v1, v20, s[2:3] offset:256
            0xD74B0014u, 0x04220F06u,  // v_fma_f16 v20, v6, v7, v8
            0x362828FFu, 0x0000FFFFu,  // v_and_b32_e32 v20, 0xffff, v20
            0xDC708180u, 0x00021401u,  // global_store_dword v1, v20, s[2:3] offset:384
            0x7E280308u,               // v_mov_b32_e32 v20, v8
            0x6C280F06u,               // v_fmac_f16_e32 v20, v6, v7
            0x362828FFu, 0x0000FFFFu,  // v_and_b32_e32 v20, 0xffff, v20
            0xDC708200u, 0x00021401u,  // global_store_dword v1, v20, s[2:3] offset:512
            0xCC0E4014u, 0x1C220F06u,  // v_pk_fma_f16 v20, v6, v7, v8
            0xDC708280u, 0x00021401u,  // global_store_dword v1, v20, s[2:3] offset:640
            0x7E280308u,               // v_mov_b32_e32 v20, v8
            0x78280F06u,               // v_pk_fmac_f16 v20, v6, v7
            0xDC708300u, 0x00021401u,  // global_store_dword v1, v20, s[2:3] offset:768
            0xD54C0014u, 0x043A190Au,  // v_fma_f64 v[20:21], v[10:11], v[12:13], v[14:15]
            0xDC748380u, 0x00021402u,  // global_store_dwordx2 v2, v[20:21], s[2:3] offset:896
            0xBF810000u,               // s_endpgm
        };
        spec.input_dwords.resize(384);
        spec.output_dword_count = 288u;
        std::vector<uint32_t> expected(spec.output_dword_count);
        for (uint32_t i = 0; i < 32; ++i)
        {
            const float sign = (i & 1u) != 0u ? -1.0f : 1.0f;
            const float a = sign * (1.0f + static_cast<float>(i + 1u) * 0x1p-12f);
            const float b = 1.0f + static_cast<float>(i + 2u) * 0x1p-11f;
            const float c = -(a * b);
            spec.input_dwords[i] = f32ToU32(a);
            spec.input_dwords[32u + i] = f32ToU32(b);
            spec.input_dwords[64u + i] = f32ToU32(c);
            const uint32_t f32 = f32ToU32(std::fma(a, b, c));

            const auto lo = fused::f16Triple(sign * (1.0 + (i + 1u) * 0x1p-6), 1.0 + (i + 2u) * 0x1p-7);
            const auto hi = fused::f16Triple(1.0 + (i + 5u) * 0x1p-7, -(1.0 + (i + 7u) * 0x1p-8));
            for (uint32_t k = 0; k < 3; ++k)
            {
                spec.input_dwords[96u + 32u * k + i] = lo[k] | (static_cast<uint32_t>(hi[k]) << 16);
            }
            const uint32_t f16_lo = fused::f16Fma(lo);
            const uint32_t f16_pk = f16_lo | (static_cast<uint32_t>(fused::f16Fma(hi)) << 16);

            const double da = sign * (1.0 + (i + 1u) * 0x1p-30);
            const double db = 1.0 + (i + 2u) * 0x1p-29;
            const double dc = -(da * db);
            const uint64_t f64 = std::bit_cast<uint64_t>(std::fma(da, db, dc));
            for (const auto& [at, v] : {std::pair{192u, da}, std::pair{256u, db}, std::pair{320u, dc}})
            {
                const uint64_t bits = std::bit_cast<uint64_t>(v);
                spec.input_dwords[at + 2u * i] = static_cast<uint32_t>(bits);
                spec.input_dwords[at + 2u * i + 1u] = static_cast<uint32_t>(bits >> 32);
            }

            // v_fma_f32, v_fmac_f32, v_fma_mix_f32 (f32 sources), v_fma_f16, v_fmac_f16, v_pk_fma_f16,
            // v_pk_fmac_f16, then v_fma_f64.
            const uint32_t r[] = {f32, f32, f32, f16_lo, f16_lo, f16_pk, f16_pk};
            for (uint32_t k = 0; k < std::size(r); ++k)
            {
                expected[32u * k + i] = r[k];
            }
            expected[224u + 2u * i] = static_cast<uint32_t>(f64);
            expected[224u + 2u * i + 1u] = static_cast<uint32_t>(f64 >> 32);
        }
        bool ok = verifyCase(spec, expected, preferred_vk);
        // TIR declines f64, so the root-descriptor variant leaves v_fma_f64 and its store out.
        constexpr std::array<uint32_t, 4> kF64Tail = {0xD54C0014u, 0x043A190Au, 0xDC748380u, 0x00021402u};
        const auto tail = std::search(spec.gfx10_code.begin(), spec.gfx10_code.end(), kF64Tail.begin(), kF64Tail.end());
        spec.gfx10_code.erase(tail, tail + kF64Tail.size());
        spec.output_dword_count = 224u;
        expected.resize(spec.output_dword_count);
        ok &= verifyCaseWithRootDescriptors(spec, expected, preferred_vk);
        return ok;
    }

    // f32 VALU on NaNs, infinities, signed zeros and out-of-range conversions, as the hardware runs the title's
    // shaders: IEEE_MODE clear (OMOD in use), DX10_CLAMP set and f32 denormals flushed. min/max return the other
    // operand of a NaN, signalling ones included, order -0 below +0 and give src1 for two NaNs; med3 of a NaN is
    // min3; v_cvt_{i32,u32}_f32 saturate and take NaN to 0 while v_cvt_flr/rpi take it to INT_MAX or INT_MIN by its
    // sign; fract stays below 1 and gives the negative default NaN for infinities; NaNs pass through arithmetic
    // unquieted; CLAMP takes NaN to +0; and the ordered and unordered compares split on NaN.
    namespace rdna_f32
    {
        bool nan(uint32_t x) { return (x & 0x7FFFFFFFu) > 0x7F800000u; }
        // An input denormal reads as a zero of its sign.
        uint32_t flush(uint32_t x) { return (x & 0x7F800000u) == 0u ? x & 0x80000000u : x; }
        // Total order on non-NaN bits with -0 below +0.
        int64_t key(uint32_t x) { return (x & 0x80000000u) ? -static_cast<int64_t>(x & 0x7FFFFFFFu) - 1 : x; }
        uint32_t minmax(uint32_t a, uint32_t b, bool is_max)
        {
            a = flush(a);
            b = flush(b);
            if (nan(b)) return a;
            if (nan(a)) return b;
            const bool a_first = is_max ? key(a) >= key(b) : key(a) <= key(b);
            return a_first ? a : b;
        }
        uint32_t min3(uint32_t a, uint32_t b, uint32_t c) { return minmax(minmax(a, b, false), c, false); }
        uint32_t max3(uint32_t a, uint32_t b, uint32_t c) { return minmax(minmax(a, b, true), c, true); }
        uint32_t med3(uint32_t a, uint32_t b, uint32_t c)
        {
            if (nan(a) || nan(b) || nan(c)) return min3(a, b, c);
            const uint32_t hi = max3(a, b, c);
            if (hi == a) return minmax(b, c, true);
            if (hi == b) return minmax(a, c, true);
            return minmax(a, b, true);
        }
        uint32_t cvt(double x, bool is_signed)
        {
            if (std::isnan(x)) return 0u;
            const double lo = is_signed ? -2147483648.0 : 0.0;
            const double hi = is_signed ? 2147483647.0 : 4294967295.0;
            const double t = std::trunc(std::clamp(x, lo, hi));
            return is_signed ? static_cast<uint32_t>(static_cast<int32_t>(t)) : static_cast<uint32_t>(t);
        }
        uint32_t fract(uint32_t a)
        {
            a = flush(a);
            if (nan(a)) return a;
            if ((a & 0x7FFFFFFFu) == 0x7F800000u) return 0xFFC00000u;
            const float x = u32ToF32(a);
            const float f = std::min(x - std::floor(x), u32ToF32(0x3F7FFFFFu));
            return f32ToU32(f);
        }
        uint32_t clamp01(uint32_t r)
        {
            if (nan(r)) return 0u;
            const float x = u32ToF32(r);
            if (x <= 0.0f) return 0u;
            return x >= 1.0f ? 0x3F800000u : r;
        }
        uint32_t add(uint32_t a, uint32_t b)
        {
            if (nan(a)) return a;
            if (nan(b)) return b;
            return f32ToU32(u32ToF32(a) + u32ToF32(b));
        }
        uint32_t mul(uint32_t a, uint32_t b)
        {
            a = flush(a);
            b = flush(b);
            if (nan(a)) return a;
            if (nan(b)) return b;
            return f32ToU32(u32ToF32(a) * u32ToF32(b));
        }
        // A denormal result flushes to a zero of its sign.
        uint32_t flushOut(float r) { return flush(f32ToU32(r)); }
        // v_mul_legacy_f32 / v_fma_legacy_f32 (v_fmac_legacy_f32, fused): a (flushed) zero factor makes the product +0,
        // even against an infinity or NaN; otherwise NaNs propagate quieted in operand order, as other arithmetic
        // (which RADV does not match for signalling NaNs, so plain v_add / v_mul are not checked here).
        uint32_t mulLegacy(uint32_t a, uint32_t b)
        {
            a = flush(a);
            b = flush(b);
            if ((a & 0x7FFFFFFFu) == 0u || (b & 0x7FFFFFFFu) == 0u) return 0u;
            if (nan(a)) return a;
            if (nan(b)) return b;
            return flushOut(u32ToF32(a) * u32ToF32(b));
        }
        uint32_t fmaLegacy(uint32_t a, uint32_t b, uint32_t c)
        {
            a = flush(a);
            b = flush(b);
            c = flush(c);
            const bool zero = (a & 0x7FFFFFFFu) == 0u || (b & 0x7FFFFFFFu) == 0u;
            if (!zero && nan(a)) return a;
            if (!zero && nan(b)) return b;
            if (nan(c)) return c;
            if (zero) return flushOut(0.0f + u32ToF32(c));
            return flushOut(std::fma(u32ToF32(a), u32ToF32(b), u32ToF32(c)));
        }
        uint32_t compares(uint32_t a, uint32_t b)
        {
            const bool un = nan(a) || nan(b);
            const float x = u32ToF32(a);
            const float y = u32ToF32(b);
            uint32_t m = 0;
            m |= (!un && x < y) ? 1u : 0u;     // lt
            m |= (un || !(x >= y)) ? 2u : 0u;  // nge
            m |= !un ? 4u : 0u;                // o
            m |= un ? 8u : 0u;                 // u
            m |= (un || x != y) ? 16u : 0u;    // neq
            m |= (!un && x != y) ? 32u : 0u;   // lg
            m |= (un || !(x < y)) ? 64u : 0u;  // nlt
            m |= (!un && x >= y) ? 128u : 0u;  // ge
            return m;
        }
    } // namespace rdna_f32

    // f16 min / max / max3 / med3 / pk_max with MODE.IEEE clear: a NaN gives the other operand (signalling ones too),
    // -0 below +0, med3 of a NaN is min3. Two NaNs give the default NaN (the translation: a NaN of either payload).
    bool testF16MinMaxIeeeOff(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "f16_minmax_ieee_off";
        spec.ieee_mode = false;
        spec.gfx10_code = {
            0x34040082u,                          // v_lshlrev_b32_e32 v2, 2, v0
            0xDC308000u, 0x03000002u,             // global_load_dword v3, v2, s[0:1]
            0xDC308080u, 0x05000002u,             // global_load_dword v5, v2, s[0:1] offset:128
            0xDC308100u, 0x07000002u,             // global_load_dword v7, v2, s[0:1] offset:256
            0x7E140280u,                          // v_mov_b32_e32 v10, 0
            0x7E160280u,                          // v_mov_b32_e32 v11, 0
            0x7E180280u,                          // v_mov_b32_e32 v12, 0
            0x7E1C0280u,                          // v_mov_b32_e32 v14, 0
            0xBF8C3F70u,                          // s_waitcnt vmcnt(0)
            0x72140B03u,                          // v_max_f16_e32 v10, v3, v5
            0x74160B03u,                          // v_min_f16_e32 v11, v3, v5
            0xD757000Cu, 0x041E0B03u,             // v_med3_f16 v12, v3, v5, v7
            0xCC12400Du, 0x1A020B03u,             // v_pk_max_f16 v13, v3, v5
            0xD754000Eu, 0x041E0B03u,             // v_max3_f16 v14, v3, v5, v7
            0xDC708000u, 0x00020A02u,             // global_store_dword v2, v10, s[2:3]
            0xDC708080u, 0x00020B02u,             // global_store_dword v2, v11, s[2:3] offset:128
            0xDC708100u, 0x00020C02u,             // global_store_dword v2, v12, s[2:3] offset:256
            0xDC708180u, 0x00020D02u,             // global_store_dword v2, v13, s[2:3] offset:384
            0xDC708200u, 0x00020E02u,             // global_store_dword v2, v14, s[2:3] offset:512
            0xBF810000u,                          // s_endpgm
        };
        static constexpr uint16_t kHalves[] = {0x7E00u, 0xFE00u, 0x7C01u, 0x3E00u, 0xC000u, 0x0000u,
                                               0x8000u, 0x7C00u, 0xFC00u, 0x3C00u, 0xBC00u};
        constexpr uint32_t kN = std::size(kHalves);
        auto nan = [](uint16_t h) { return (h & 0x7FFFu) > 0x7C00u; };
        auto key = [](uint16_t h) { return (h & 0x8000u) ? -static_cast<int32_t>(h & 0x7FFFu) - 1 : static_cast<int32_t>(h); };
        auto mm = [&](uint16_t a, uint16_t b, bool is_max) -> uint16_t {
            if (nan(a) && nan(b)) return 0x7E00u; // the default NaN on the Radeon
            if (nan(a)) return b;
            if (nan(b)) return a;
            return (is_max ? key(a) >= key(b) : key(a) <= key(b)) ? a : b;
        };
        spec.input_dwords.resize(96);
        for (uint32_t i = 0; i < 32; ++i)
        {
            for (uint32_t k = 0; k < 3u; ++k)
            {
                const uint16_t lo = kHalves[(i * (2u * k + 1u) + k) % kN];
                const uint16_t hi = kHalves[(i * (3u * k + 2u) + 5u) % kN];
                spec.input_dwords[32u * k + i] = lo | (static_cast<uint32_t>(hi) << 16);
            }
        }
        spec.output_dword_count = 160;
        std::vector<uint32_t> expected(160);
        for (uint32_t i = 0; i < 32; ++i)
        {
            auto half = [&](uint32_t k, uint32_t h) { return static_cast<uint16_t>(spec.input_dwords[32u * k + i] >> (16u * h)); };
            const uint16_t a = half(0, 0), b = half(1, 0), c = half(2, 0);
            const uint16_t min3 = mm(mm(a, b, false), c, false);
            uint16_t med = min3;
            if (!nan(a) && !nan(b) && !nan(c))
            {
                const uint16_t hi3 = mm(mm(a, b, true), c, true);
                med = hi3 == a ? mm(b, c, true) : hi3 == b ? mm(a, c, true) : mm(a, b, true);
            }
            expected[i] = mm(a, b, true);
            expected[32 + i] = mm(a, b, false);
            expected[64 + i] = med;
            expected[96 + i] = mm(a, b, true) | (static_cast<uint32_t>(mm(half(0, 1), half(1, 1), true)) << 16);
            expected[128 + i] = mm(mm(a, b, true), c, true);
        }
        g_nan_payload_rows = 0x1Fu;
        bool ok = verifyCase(spec, expected, preferred_vk);
        ok &= verifyOne(tirVariant(spec, false), expected, preferred_vk, true);
        g_nan_payload_rows = 0u;
        return ok;
    }

    bool testF32NanInfSemantics(std::string_view preferred_vk)
    {
        DispatchSpec spec{};
        spec.name = "f32_nan_inf_semantics";
        spec.vgpr_count = 16u;
        spec.ieee_mode = false;
        spec.gfx10_code = {
            0x34040082u,               // v_lshlrev_b32_e32 v2, 2, v0
            0xDC308000u, 0x03000002u,  // global_load_dword v3, v2, s[0:1]
            0xDC308080u, 0x05000002u,  // global_load_dword v5, v2, s[0:1] offset:128
            0xDC308100u, 0x07000002u,  // global_load_dword v7, v2, s[0:1] offset:256
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0x1E140B03u,               // v_min_f32_e32 v10, v3, v5
            0xDC708000u, 0x00020A02u,  // global_store_dword v2, v10, s[2:3]
            0x20140B03u,               // v_max_f32_e32 v10, v3, v5
            0xDC708080u, 0x00020A02u,  // global_store_dword v2, v10, s[2:3] offset:128
            0xD551000Au, 0x041E0B03u,  // v_min3_f32 v10, v3, v5, v7
            0xDC708100u, 0x00020A02u,  // global_store_dword v2, v10, s[2:3] offset:256
            0xD554000Au, 0x041E0B03u,  // v_max3_f32 v10, v3, v5, v7
            0xDC708180u, 0x00020A02u,  // global_store_dword v2, v10, s[2:3] offset:384
            0xD557000Au, 0x041E0B03u,  // v_med3_f32 v10, v3, v5, v7
            0xDC708200u, 0x00020A02u,  // global_store_dword v2, v10, s[2:3] offset:512
            0x7E141103u,               // v_cvt_i32_f32_e32 v10, v3
            0xDC708280u, 0x00020A02u,  // global_store_dword v2, v10, s[2:3] offset:640
            0x7E140F03u,               // v_cvt_u32_f32_e32 v10, v3
            0xDC708300u, 0x00020A02u,  // global_store_dword v2, v10, s[2:3] offset:768
            0x7E141B03u,               // v_cvt_flr_i32_f32_e32 v10, v3
            0xDC708380u, 0x00020A02u,  // global_store_dword v2, v10, s[2:3] offset:896
            0x7E141903u,               // v_cvt_rpi_i32_f32_e32 v10, v3
            0xDC708400u, 0x00020A02u,  // global_store_dword v2, v10, s[2:3] offset:1024
            0x7E144103u,               // v_fract_f32_e32 v10, v3
            0xDC708480u, 0x00020A02u,  // global_store_dword v2, v10, s[2:3] offset:1152
            0xD503800Au, 0x02020B03u,  // v_add_f32_e64 v10, v3, v5 clamp
            0xDC708500u, 0x00020A02u,  // global_store_dword v2, v10, s[2:3] offset:1280
            0xD507800Au, 0x02020B03u,  // v_mul_legacy_f32_e64 v10, v3, v5 clamp
            0xDC708580u, 0x00020A02u,  // global_store_dword v2, v10, s[2:3] offset:1408
            0x7C020B03u,               // v_cmp_lt_f32_e32 vcc_lo, v3, v5
            0xD501000Au, 0x01A90280u,  // v_cndmask_b32_e64 v10, 0, 1, vcc_lo
            0x7C120B03u,               // v_cmp_nge_f32_e32 vcc_lo, v3, v5
            0xD501000Bu, 0x01A90480u,  // v_cndmask_b32_e64 v11, 0, 2, vcc_lo
            0x3814170Au,               // v_or_b32_e32 v10, v10, v11
            0x7C0E0B03u,               // v_cmp_o_f32_e32 vcc_lo, v3, v5
            0xD501000Bu, 0x01A90880u,  // v_cndmask_b32_e64 v11, 0, 4, vcc_lo
            0x3814170Au,               // v_or_b32_e32 v10, v10, v11
            0x7C100B03u,               // v_cmp_u_f32_e32 vcc_lo, v3, v5
            0xD501000Bu, 0x01A91080u,  // v_cndmask_b32_e64 v11, 0, 8, vcc_lo
            0x3814170Au,               // v_or_b32_e32 v10, v10, v11
            0x7C1A0B03u,               // v_cmp_neq_f32_e32 vcc_lo, v3, v5
            0xD501000Bu, 0x01A92080u,  // v_cndmask_b32_e64 v11, 0, 16, vcc_lo
            0x3814170Au,               // v_or_b32_e32 v10, v10, v11
            0x7C0A0B03u,               // v_cmp_lg_f32_e32 vcc_lo, v3, v5
            0xD501000Bu, 0x01A94080u,  // v_cndmask_b32_e64 v11, 0, 32, vcc_lo
            0x3814170Au,               // v_or_b32_e32 v10, v10, v11
            0x7C1C0B03u,               // v_cmp_nlt_f32_e32 vcc_lo, v3, v5
            0xD501000Bu, 0x01A98080u,  // v_cndmask_b32_e64 v11, 0, 64, vcc_lo
            0x3814170Au,               // v_or_b32_e32 v10, v10, v11
            0x7C0C0B03u,               // v_cmp_ge_f32_e32 vcc_lo, v3, v5
            0xD501000Bu, 0x01A9FE80u, 0x00000080u, // v_cndmask_b32_e64 v11, 0, 0x80, vcc_lo
            0x3814170Au,               // v_or_b32_e32 v10, v10, v11
            0xDC708600u, 0x00020A02u,  // global_store_dword v2, v10, s[2:3] offset:1536
            0xD551000Au, 0x0415FF03u, 0x7F7FFFFFu, // v_min3_f32 v10, v3, 0x7f7fffff, v5
            0xDC708680u, 0x00020A02u,  // global_store_dword v2, v10, s[2:3] offset:1664
            0xD510800Au, 0x02020B03u,  // v_max_f32_e64 v10, v3, v5 clamp
            0xDC708700u, 0x00020A02u,  // global_store_dword v2, v10, s[2:3] offset:1792
            0xD557000Au, 0x03C90103u,  // v_med3_f32 v10, v3, 0, 1.0
            0xDC708780u, 0x00020A02u,  // global_store_dword v2, v10, s[2:3] offset:1920
            0x4A0804FFu, 0x00000800u,  // v_add_nc_u32_e32 v4, 0x800, v2
            0xD508800Au, 0x0201E703u,  // v_mul_f32_e64 v10, v3, -1.0 clamp
            0xDC708000u, 0x00020A04u,  // global_store_dword v4, v10, s[2:3]
            0xD50F000Au, 0x42020703u,  // v_min_f32_e64 v10, v3, -v3
            0xDC708080u, 0x00020A04u,  // global_store_dword v4, v10, s[2:3] offset:128
            0xD510000Au, 0x42020703u,  // v_max_f32_e64 v10, v3, -v3
            0xDC708100u, 0x00020A04u,  // global_store_dword v4, v10, s[2:3] offset:256
            0x1E140705u,               // v_min_f32_e32 v10, v5, v3
            0xDC708180u, 0x00020A04u,  // global_store_dword v4, v10, s[2:3] offset:384
            0xD557000Au, 0x44160703u,  // v_med3_f32 v10, v3, -v3, v5
            0xDC708200u, 0x00020A04u,  // global_store_dword v4, v10, s[2:3] offset:512
            0x0E140B03u,               // v_mul_legacy_f32_e32 v10, v3, v5
            0xDC708280u, 0x00020A04u,  // global_store_dword v4, v10, s[2:3] offset:640
            0xD540000Au, 0x041E0B03u,  // v_fma_legacy_f32 v10, v3, v5, v7
            0xDC708300u, 0x00020A04u,  // global_store_dword v4, v10, s[2:3] offset:768
            0x7E140307u,               // v_mov_b32_e32 v10, v7
            0x0C140B03u,               // v_fmac_legacy_f32_e32 v10, v3, v5
            0xDC708380u, 0x00020A04u,  // global_store_dword v4, v10, s[2:3] offset:896
            0x0E140705u,               // v_mul_legacy_f32_e32 v10, v5, v3
            0xDC708400u, 0x00020A04u,  // global_store_dword v4, v10, s[2:3] offset:1024
            0xD540000Au, 0x04160707u,  // v_fma_legacy_f32 v10, v7, v3, v5
            0xDC708480u, 0x00020A04u,  // global_store_dword v4, v10, s[2:3] offset:1152
            0xD540000Au, 0x040E0F05u,  // v_fma_legacy_f32 v10, v5, v7, v3
            0xDC708500u, 0x00020A04u,  // global_store_dword v4, v10, s[2:3] offset:1280
            0xBF810000u,               // s_endpgm
        };
        constexpr uint32_t kOps = 27;
        spec.input_dwords.resize(96);
        spec.output_dword_count = 32u * kOps;
        static constexpr uint32_t kValues[] = {
            0x7FC00000u, // qNaN
            0xFFC00000u, // -qNaN
            0x7F800001u, // sNaN
            0x7FC12345u, // qNaN with a payload
            0x7F800000u, // +inf
            0xFF800000u, // -inf
            0x00000000u, // +0
            0x80000000u, // -0
            0x3FC00000u, // 1.5
            0xBFC00000u, // -1.5
            0x7F7FFFFFu, // FLT_MAX
            0xFF7FFFFFu, // -FLT_MAX
            0x4F32D05Eu, // 3e9
            0xCF32D05Eu, // -3e9
            0x4F95029Fu, // 5e9
            0x3F400000u, // 0.75
            0xAEDBE6FFu, // -1e-10
            0x40200000u, // 2.5
            0xC0200000u, // -2.5
            0x3F000000u, // 0.5
            0xBF000000u, // -0.5
            0x00000001u, // denormal
            0x4EFFFFFFu, // 2147483520
            0x4F000000u, // 2^31
            0xCF000001u, // -2147483904
            0x4F7FFFFFu, // 4294967040
            0x4F800000u, // 2^32
            0x3F800000u, // 1
            0xBF800000u, // -1
            0x3F7FFFFFu, // 1 - ulp
            0x4B000001u, // 8388609
            0xC1100000u, // -9
        };
        constexpr uint32_t kCount = std::size(kValues);
        for (uint32_t i = 0; i < 32; ++i)
        {
            spec.input_dwords[i] = kValues[i % kCount];
            spec.input_dwords[32u + i] = kValues[(i * 7u + 3u) % kCount];
            spec.input_dwords[64u + i] = kValues[(i * 13u + 5u) % kCount];
        }
        std::vector<uint32_t> expected(spec.output_dword_count);
        using namespace rdna_f32;
        for (uint32_t i = 0; i < 32; ++i)
        {
            const uint32_t a = spec.input_dwords[i];
            const uint32_t b = spec.input_dwords[32u + i];
            const uint32_t c = spec.input_dwords[64u + i];
            const double x = nan(a) ? std::nan("") : static_cast<double>(u32ToF32(a));
            const uint32_t r[kOps] = {
                minmax(a, b, false),
                minmax(a, b, true),
                min3(a, b, c),
                max3(a, b, c),
                med3(a, b, c),
                cvt(x, true),
                cvt(x, false),
                nan(a) ? ((a & 0x80000000u) ? 0x80000000u : 0x7FFFFFFFu) : cvt(std::floor(x), true),
                nan(a) ? ((a & 0x80000000u) ? 0x80000000u : 0x7FFFFFFFu) : cvt(std::floor(x + 0.5), true),
                fract(a),
                clamp01(add(a, b)),
                clamp01(mulLegacyF32Bits(flush(a), flush(b))),
                compares(a, b),
                min3(a, 0x7F7FFFFFu, b),
                clamp01(minmax(a, b, true)),
                med3(a, 0u, 0x3F800000u),
                clamp01(mul(a, 0xBF800000u)),
                minmax(a, a ^ 0x80000000u, false),
                minmax(a, a ^ 0x80000000u, true),
                minmax(b, a, false),
                med3(a, a ^ 0x80000000u, b),
                mulLegacy(a, b),
                fmaLegacy(a, b, c),
                fmaLegacy(a, b, c),
                mulLegacy(b, a),
                fmaLegacy(c, a, b),
                fmaLegacy(b, c, a),
            };
            for (uint32_t k = 0; k < kOps; ++k)
            {
                expected[32u * k + i] = r[k];
            }
        }
        // Every NaN here comes from an operand, so its bits are exact on NVIDIA as well, but for v_mul_legacy_f32's
        // (the driver's multiply NaN) and min / max / min3 / max3 / med3 of two NaNs (NMin / NMax pick either).
        g_exact_nans = true;
        g_nan_payload_rows = (uint64_t{1} << 21) | (uint64_t{1} << 24);
        for (const uint32_t row : {0u, 1u, 2u, 3u, 4u, 13u, 17u, 18u, 19u, 20u}) g_nan_payload_rows |= uint64_t{1} << row;
        bool ok = verifyCase(spec, expected, preferred_vk);
        ok &= verifyCaseWithRootDescriptors(spec, expected, preferred_vk);
        g_exact_nans = false;
        g_nan_payload_rows = 0u;
        return ok;
    }

    bool runWave32Suite(std::string_view preferred_vk)
    {
        bool ok = true;
        ok &= testGlobalStoreTidParam(preferred_vk);
        ok &= testGlobalLoadIntAlu(preferred_vk);
        ok &= testFp32FmaMed3(preferred_vk);
        ok &= testCmpCndmask(preferred_vk);
        ok &= testExecMaskDiverge(preferred_vk);
        ok &= testMultiWorkgroupTgid(preferred_vk);
        ok &= testVMulLegacyF32NanZero(preferred_vk);
        ok &= testF32NanInfSemantics(preferred_vk);
        ok &= testF16MinMaxIeeeOff(preferred_vk);
        ok &= testFusedMultiplyAdd(preferred_vk);
        ok &= testSdwaByteWordOps(preferred_vk);
        ok &= testFp16Vop3pPacked(preferred_vk);
        ok &= testLdsDsReadWriteBarrier(preferred_vk);
        ok &= testLdsOutOfRange(preferred_vk);
        ok &= testCndmaskModifiers(preferred_vk);
        ok &= testVop3pOperands(preferred_vk);
        ok &= testDppSdwaModifiers(preferred_vk);
        ok &= testBfeEdges(preferred_vk);
        ok &= testPermSelectors(preferred_vk);
        ok &= testLshlAddScc(preferred_vk);
        ok &= testRuntimeVsharpPerDword(preferred_vk);
        ok &= testD16FormatHalves(preferred_vk);
        ok &= testMaskZeroOperands(preferred_vk);
        ok &= testSmemSLoadAndSBufferLoad(preferred_vk);
        ok &= testMubufBufferLoadStore(preferred_vk);
        ok &= testDpp16Dpp8Exec(preferred_vk);
        ok &= testLanePermuteWave32(preferred_vk);
        ok &= testWave64LoopSweep(preferred_vk, 32u, true);
        ok &= testWave64LoopSweep(preferred_vk, 24u, true);
        ok &= testMtbufFormats(preferred_vk);
        ok &= testMubufTypedSubdword(preferred_vk);
        ok &= testReadfirstlaneWaterfall(preferred_vk);
        ok &= testWaterfallCmpxWrexec(preferred_vk);
        ok &= testGetpcConstantTable(preferred_vk);
        ok &= testValu16Int(preferred_vk);
        ok &= testIntegerDot(preferred_vk);
        ok &= testCmp64(preferred_vk);
        ok &= testScalarBfm64FfbhFarjump(preferred_vk);
        ok &= testMovrelSwap(preferred_vk);
        ok &= testCvtPkU8F32(preferred_vk);
        ok &= testDsSubdwordCmpstB64(preferred_vk);
        ok &= testFssmRootData(preferred_vk);
        ok &= testCfgNestedLoops(preferred_vk);
        ok &= testCfgMultiExitLoop(preferred_vk);
        ok &= testCfgBreakInIfEarlyEndpgm(preferred_vk);
        ok &= testCfgShortCircuit(preferred_vk);
        ok &= testCfgIrreducibleLoop(preferred_vk);
        ok &= testSsaLoopPartialExec(preferred_vk);
        ok &= testGlobalMemory(preferred_vk);
        ok &= ame::bvh_probe::runSmemGuestCase(verifyCase, preferred_vk);
        ok &= runBvhCases(preferred_vk, false);
        return ok;
    }

    // FP64 VALU reference (FLOAT_MODE 0xC0: f64 denormals kept, f32 denormals flushed; IEEE_MODE)
    namespace f64ref
    {
        constexpr uint64_t kSign = 0x8000000000000000ull;
        constexpr uint64_t kInf = 0x7FF0000000000000ull;
        constexpr uint64_t kQuiet = 0x0008000000000000ull;
        constexpr uint64_t kDefaultNan = 0xFFF8000000000000ull;
        constexpr uint64_t kOne = 0x3FF0000000000000ull;

        double d(uint64_t b) noexcept { return std::bit_cast<double>(b); }
        uint64_t u(double v) noexcept { return std::bit_cast<uint64_t>(v); }
        bool nan(uint64_t b) noexcept { return (b & ~kSign) > kInf; }
        bool snan(uint64_t b) noexcept { return nan(b) && (b & kQuiet) == 0u; }
        bool inf(uint64_t b) noexcept { return (b & ~kSign) == kInf; }
        bool zero(uint64_t b) noexcept { return (b & ~kSign) == 0u; }
        uint32_t expo(uint64_t b) noexcept { return static_cast<uint32_t>((b >> 52) & 0x7FFu); }
        bool denorm(uint64_t b) noexcept { return expo(b) == 0u && !zero(b); }
        uint64_t quiet(uint64_t b) noexcept { return b | kQuiet; }

        // Native result: an invalid operation gives the default NaN, a NaN source the first one quieted.
        uint64_t arith(uint64_t r, std::initializer_list<uint64_t> srcs) noexcept
        {
            for (const uint64_t s : srcs)
            {
                if (nan(s)) return quiet(s);
            }
            return nan(r) ? kDefaultNan : r;
        }

        uint64_t fma(uint64_t a, uint64_t b, uint64_t c, uint64_t r) noexcept
        {
            if (nan(a)) return quiet(a);
            if (nan(b)) return quiet(b);
            if ((inf(a) && zero(b)) || (zero(a) && inf(b))) return kDefaultNan;
            if (nan(c)) return quiet(c);
            return nan(r) ? kDefaultNan : r;
        }

        uint64_t clamp(uint64_t b) noexcept
        {
            if (nan(b) || b >= kSign) return 0u;
            return b > kOne ? kOne : b;
        }

        uint64_t minMax(uint64_t a, uint64_t b, bool is_max) noexcept
        {
            if (snan(a)) return quiet(a);
            if (snan(b)) return quiet(b);
            if (nan(b)) return a;
            if (nan(a)) return b;
            if (zero(a) && zero(b)) return is_max ? (a & b) : (a | b);
            return (is_max ? d(a) >= d(b) : d(a) <= d(b)) ? a : b;
        }

        uint64_t unary(uint64_t x, double r) noexcept { return nan(x) ? quiet(x) : u(r); }

        uint64_t fract(uint64_t x) noexcept
        {
            if (nan(x)) return quiet(x);
            if (inf(x)) return kDefaultNan;
            return std::min<uint64_t>(u(d(x) - std::floor(d(x))), 0x3FEFFFFFFFFFFFFFull);
        }

        uint64_t frexpMant(uint64_t x) noexcept
        {
            if (nan(x)) return quiet(x);
            if (inf(x) || zero(x)) return x;
            int e = 0;
            return u(std::frexp(d(x), &e));
        }

        uint32_t frexpExp(uint64_t x) noexcept
        {
            if (nan(x) || inf(x) || zero(x)) return 0u;
            int e = 0;
            std::frexp(d(x), &e);
            return static_cast<uint32_t>(e);
        }

        uint64_t ldexp(uint64_t x, int32_t n) noexcept
        {
            if (nan(x)) return quiet(x);
            return u(std::ldexp(d(x), n));
        }

        // f64 -> f32 rounds to nearest even at 24 bits; results below FLT_MIN flush to signed zero.
        uint32_t toF32(uint64_t x) noexcept
        {
            const auto sign = static_cast<uint32_t>(x >> 32) & 0x80000000u;
            if (nan(x)) return sign | 0x7FC00000u | static_cast<uint32_t>((x >> 29) & 0x7FFFFFu);
            if (std::fabs(d(x)) < 0x1.ffffffp-127) return sign; // rounds below FLT_MIN at 24 bits
            return f32ToU32(static_cast<float>(d(x)));
        }

        uint32_t clampF32(uint32_t r) noexcept
        {
            if (r > 0x7F800000u) return 0u; // NaN, negatives, -0
            return std::min(r, 0x3F800000u);
        }

        uint32_t toInt(uint64_t x, bool is_signed) noexcept
        {
            if (nan(x)) return 0u;
            const double v = std::trunc(d(x));
            if (is_signed)
            {
                return static_cast<uint32_t>(static_cast<int32_t>(std::clamp(v, -2147483648.0, 2147483647.0)));
            }
            return static_cast<uint32_t>(std::clamp(v, 0.0, 4294967295.0));
        }

        // f32 -> f64: exact; f32 denormals flush to signed zero, NaNs are quieted with the payload kept.
        uint64_t fromF32(uint32_t f) noexcept
        {
            if ((f & 0x7F800000u) == 0u) return uint64_t{f & 0x80000000u} << 32;
            if ((f & 0x7FFFFFFFu) > 0x7F800000u)
            {
                return (uint64_t{f & 0x80000000u} << 32) | kInf | kQuiet | (uint64_t{f & 0x7FFFFFu} << 29);
            }
            return u(static_cast<double>(u32ToF32(f)));
        }

        // Class bit: 0 sNaN, 1 qNaN, 2 -inf, 3 -normal, 4 -denorm, 5 -0, 6 +0, 7 +denorm, 8 +normal, 9 +inf.
        uint32_t classBit(uint64_t x) noexcept
        {
            const bool neg = (x & kSign) != 0u;
            if (nan(x)) return snan(x) ? 0u : 1u;
            if (inf(x)) return neg ? 2u : 9u;
            if (zero(x)) return neg ? 5u : 6u;
            if (denorm(x)) return neg ? 4u : 7u;
            return neg ? 3u : 8u;
        }

        uint64_t divFixup(uint64_t s0, uint64_t s1, uint64_t s2) noexcept
        {
            const uint64_t sign = (s1 ^ s2) & kSign;
            if (nan(s2)) return quiet(s2);
            if (nan(s1)) return quiet(s1);
            if (zero(s1) && zero(s2)) return kDefaultNan;
            if (inf(s1) && inf(s2)) return kDefaultNan;
            if (zero(s1) || inf(s2)) return sign | kInf;
            if (inf(s1) || zero(s2)) return sign;
            if (static_cast<int32_t>(expo(s2)) - static_cast<int32_t>(expo(s1)) < -1075) return sign;
            if (expo(s0) == 0x7FFu) return sign | kInf; // the quotient's exponent (ISA: S1's)
            return sign | (s0 & ~kSign);
        }

        // As measured (see f64DivScale in spirv_emit.cpp for the differences from the ISA pseudo-code).
        std::pair<uint64_t, bool> divScale(uint64_t s0, uint64_t s1, uint64_t s2) noexcept
        {
            const auto scale = [&](int32_t k) { return (zero(s0) || expo(s0) == 0x7FFu) ? s0 : ldexp(s0, k); };
            const int32_t diff = static_cast<int32_t>(expo(s2)) - static_cast<int32_t>(expo(s1));
            const bool rcp_tiny = expo(s1) >= 2045u;
            const bool quot_tiny = diff <= -768;
            std::pair<uint64_t, bool> r{s0, false};
            if (diff >= 768) r = {s0 == s1 ? scale(128) : s0, true};
            else if (expo(s1) == 0u) r = {scale(128), false};
            else if (rcp_tiny && quot_tiny) r = {s0 == s1 ? scale(-128) : s0, true};
            else if (rcp_tiny) r = {scale(-128), false};
            else if (quot_tiny) r = {s0 == s2 ? scale(128) : s0, true};
            else if (expo(s2) <= 53u) r = {scale(128), false};
            if (zero(s1) || zero(s2)) r.first = kDefaultNan;
            return r;
        }

        // V_DIV_FMAS_F64 with VCC: 2^128 * fma or 2^-128 * fma from src2's exponent, rounded once.
        uint64_t divFmas(uint64_t a, uint64_t b, uint64_t c, bool vcc) noexcept
        {
            double r = std::fma(d(a), d(b), d(c));
            if (vcc)
            {
                const __float128 e = static_cast<__float128>(d(a)) * static_cast<__float128>(d(b)) +
                                     static_cast<__float128>(d(c));
                r = static_cast<double>(e * static_cast<__float128>(expo(c) > 1023u ? 0x1p128 : 0x1p-128));
            }
            return fma(a, b, c, u(r));
        }

        constexpr uint32_t kTwoOverPi[] = {
            0xA2F9836Eu, 0x4E441529u, 0xFC2757D1u, 0xF534DDC0u, 0xDB629599u, 0x3C439041u, 0xFE5163ABu, 0xDEBBC561u,
            0xB7246E3Au, 0x424DD2E0u, 0x06492EEAu, 0x09D1921Cu, 0xFE1DEB1Cu, 0xB129A73Eu, 0xE88235F5u, 0x2EBB4484u,
            0xE99C7026u, 0xB45F7E41u, 0x3991D639u, 0x835339F4u, 0x9C845F8Bu, 0xBDF9283Bu, 0x1FF897FFu, 0xDE05980Fu,
            0xEF2F118Bu, 0x5A0A6D1Fu, 0x6D367ECFu, 0x27CB09B7u, 0x4F463F66u, 0x9E5FEA2Du, 0x7527BAC7u, 0xEBE5F17Bu,
            0x3D0739F7u, 0x8A5292EAu, 0x6BFB5FB1u, 0x1F8D5D08u, 0x56033046u,
        };

        uint64_t trigPreop(uint64_t x, uint32_t seg) noexcept
        {
            const uint32_t e = expo(x);
            const uint32_t shift = (seg & 31u) * 53u + (e > 1077u ? e - 1077u : 0u);
            uint64_t result = 0;
            for (uint32_t k = 0; k < 53u; ++k)
            {
                const uint32_t pos = shift + k;
                const uint32_t w = pos / 32u;
                const uint32_t bit = (w < std::size(kTwoOverPi)) ? ((kTwoOverPi[w] >> (31u - pos % 32u)) & 1u) : 0u;
                result = (result << 1) | bit;
            }
            const int32_t scale = -53 - static_cast<int32_t>(shift) + (e >= 1968u ? 128 : 0);
            // result * 2^scale rounded toward zero: truncated on the denormal grid (2^-1074 units).
            const int32_t s = scale + 1074;
            if (s < 0) return (-s >= 64) ? 0u : (result >> -s);
            if (s <= 52 && result < (1ull << (52 - s))) return result << s;
            return u(std::ldexp(static_cast<double>(result), scale));
        }
    } // namespace f64ref

    // FP64 VALU edge cases as wave64 (dual-banked on 32-wide subgroups): 42 result planes of 64 lanes.
    // The last two move f64 pairs across lanes as the wave reductions do.
    bool runF64ValuCase(std::string_view preferred_vk, const char* name, const std::vector<uint64_t>& av,
                           const std::vector<uint64_t>& bv, const std::vector<uint64_t>& cv,
                           const std::vector<int32_t>& nv, const std::vector<uint32_t>& fv)
    {
        using namespace f64ref;
        DispatchSpec spec{};
        spec.name = name;
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {64u, 1u, 1u};
        spec.vgpr_count = 24u;
        spec.gfx10_code = {
            0x34020082u,                           // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u,              // global_load_dword v2, v1, s[0:1]
            0xDC308100u, 0x03000001u,              // global_load_dword v3, v1, s[0:1] offset:256
            0xDC308200u, 0x04000001u,              // global_load_dword v4, v1, s[0:1] offset:512
            0xDC308300u, 0x05000001u,              // global_load_dword v5, v1, s[0:1] offset:768
            0xDC308400u, 0x06000001u,              // global_load_dword v6, v1, s[0:1] offset:1024
            0xDC308500u, 0x07000001u,              // global_load_dword v7, v1, s[0:1] offset:1280
            0xDC308600u, 0x08000001u,              // global_load_dword v8, v1, s[0:1] offset:1536
            0xDC308700u, 0x09000001u,              // global_load_dword v9, v1, s[0:1] offset:1792
            0xBF8C3F70u,                           // s_waitcnt vmcnt(0)
            0x34020083u,                           // v_lshlrev_b32_e32 v1, 3, v0
            0xD564000Au, 0x00020902u,              // v_add_f64 v[10:11], v[2:3], v[4:5]
            0xDC748000u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3]
            0xD565000Au, 0x00020902u,              // v_mul_f64 v[10:11], v[2:3], v[4:5]
            0xDC748200u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:512
            0xD54C000Au, 0x041A0902u,              // v_fma_f64 v[10:11], v[2:3], v[4:5], v[6:7]
            0xDC748400u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1024
            0xD566000Au, 0x00020902u,              // v_min_f64 v[10:11], v[2:3], v[4:5]
            0xDC748600u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1536
            0xD567000Au, 0x00020902u,              // v_max_f64 v[10:11], v[2:3], v[4:5]
            0x4A0202FFu, 0x00000800u,              // v_add_nc_u32_e32 v1, 0x800, v1
            0xDC748000u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3]
            0xD564020Au, 0x20020902u,              // v_add_f64 v[10:11], -v[2:3], |v[4:5]|
            0xDC748200u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:512
            0xD564800Au, 0x00020902u,              // v_add_f64 v[10:11], v[2:3], v[4:5] clamp
            0xDC748400u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1024
            0xD565000Au, 0x08020902u,              // v_mul_f64 v[10:11], v[2:3], v[4:5] mul:2
            0xDC748600u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1536
            0xD54C800Au, 0x1C1A0902u,              // v_fma_f64 v[10:11], v[2:3], v[4:5], v[6:7] clamp div:2
            0x4A0202FFu, 0x00000800u,              // v_add_nc_u32_e32 v1, 0x800, v1
            0xDC748000u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3]
            0xD568000Au, 0x00021102u,              // v_ldexp_f64 v[10:11], v[2:3], v8
            0xDC748200u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:512
            0x7E142F02u,                           // v_trunc_f64_e32 v[10:11], v[2:3]
            0xDC748400u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1024
            0x7E143102u,                           // v_ceil_f64_e32 v[10:11], v[2:3]
            0xDC748600u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1536
            0x7E143502u,                           // v_floor_f64_e32 v[10:11], v[2:3]
            0x4A0202FFu, 0x00000800u,              // v_add_nc_u32_e32 v1, 0x800, v1
            0xDC748000u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3]
            0x7E143302u,                           // v_rndne_f64_e32 v[10:11], v[2:3]
            0xDC748200u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:512
            0x7E147D02u,                           // v_fract_f64_e32 v[10:11], v[2:3]
            0xDC748400u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1024
            0x7E147B02u,                           // v_frexp_mant_f64_e32 v[10:11], v[2:3]
            0xDC748600u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1536
            0x7E160280u,                           // v_mov_b32_e32 v11, 0
            0x7E147902u,                           // v_frexp_exp_i32_f64_e32 v10, v[2:3]
            0x4A0202FFu, 0x00000800u,              // v_add_nc_u32_e32 v1, 0x800, v1
            0xDC748000u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3]
            0x7E160280u,                           // v_mov_b32_e32 v11, 0
            0x7E141F02u,                           // v_cvt_f32_f64_e32 v10, v[2:3]
            0xDC748200u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:512
            0x7E160280u,                           // v_mov_b32_e32 v11, 0
            0xD58F800Au, 0x00000102u,              // v_cvt_f32_f64_e64 v10, v[2:3] clamp
            0xDC748400u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1024
            0x7E160280u,                           // v_mov_b32_e32 v11, 0
            0x7E140702u,                           // v_cvt_i32_f64_e32 v10, v[2:3]
            0xDC748600u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1536
            0x7E160280u,                           // v_mov_b32_e32 v11, 0
            0x7E142B02u,                           // v_cvt_u32_f64_e32 v10, v[2:3]
            0x4A0202FFu, 0x00000800u,              // v_add_nc_u32_e32 v1, 0x800, v1
            0xDC748000u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3]
            0x7E160280u,                           // v_mov_b32_e32 v11, 0
            0xD583800Au, 0x00000102u,              // v_cvt_i32_f64_e64 v10, v[2:3] clamp
            0xDC748200u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:512
            0x7E142109u,                           // v_cvt_f64_f32_e32 v[10:11], v9
            0xDC748400u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1024
            0xD590800Au, 0x20000109u,              // v_cvt_f64_f32_e64 v[10:11], -v9 clamp
            0xDC748600u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1536
            0x7E140908u,                           // v_cvt_f64_i32_e32 v[10:11], v8
            0x4A0202FFu, 0x00000800u,              // v_add_nc_u32_e32 v1, 0x800, v1
            0xDC748000u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3]
            0x7E142D08u,                           // v_cvt_f64_u32_e32 v[10:11], v8
            0xDC748200u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:512
            0xD564000Au, 0x0001FF02u, 0x40490000u, // v_add_f64 v[10:11], v[2:3], 0x40490000
            0xDC748400u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1024
            0xD564000Au, 0x00010302u,              // v_add_f64 v[10:11], v[2:3], 1
            0xDC748600u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1536
            0xD564000Au, 0x00018302u,              // v_add_f64 v[10:11], v[2:3], -1
            0x4A0202FFu, 0x00000800u,              // v_add_nc_u32_e32 v1, 0x800, v1
            0xDC748000u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3]
            0xD565000Au, 0x0001E102u,              // v_mul_f64 v[10:11], v[2:3], 0.5
            0xDC748200u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:512
            0xD564000Au, 0x00020404u,              // v_add_f64 v[10:11], s[4:5], v[2:3]
            0xDC748400u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1024
            0xD560000Au, 0x041A0902u,              // v_div_fixup_f64 v[10:11], v[2:3], v[4:5], v[6:7]
            0xDC748600u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1536
            0xD574000Au, 0x00021102u,              // v_trig_preop_f64 v[10:11], v[2:3], v8
            0x4A0202FFu, 0x00000800u,              // v_add_nc_u32_e32 v1, 0x800, v1
            0xDC748000u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3]
            0xD56E6A0Au, 0x040A0904u,              // v_div_scale_f64 v[10:11], vcc, v[4:5], v[4:5], v[2:3]
            0xDC748200u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:512
            0xD501000Au, 0x01A90280u,              // v_cndmask_b32_e64 v10, 0, 1, vcc
            0x7E160280u,                           // v_mov_b32_e32 v11, 0
            0xDC748400u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1024
            0xD56E0A0Au, 0x040A0902u,              // v_div_scale_f64 v[10:11], s[10:11], v[2:3], v[4:5], v[2:3]
            0xDC748600u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1536
            0xD501000Au, 0x00290280u,              // v_cndmask_b32_e64 v10, 0, 1, s[10:11]
            0x7E160280u,                           // v_mov_b32_e32 v11, 0
            0x4A0202FFu, 0x00000800u,              // v_add_nc_u32_e32 v1, 0x800, v1
            0xDC748000u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3]
            0x361E1081u,                           // v_and_b32_e32 v15, 1, v8
            0x7D8A1E80u,                           // v_cmp_ne_u32_e32 vcc, 0, v15
            0xD570000Au, 0x041A0902u,              // v_div_fmas_f64 v[10:11], v[2:3], v[4:5], v[6:7]
            0xDC748200u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:512
            0x7E1A0280u,                           // v_mov_b32_e32 v13, 0
            0x7E200280u,                           // v_mov_b32_e32 v16, 0
            0x7E1C0281u,                           // v_mov_b32_e32 v14, 1
            0x7D501D02u,                           // v_cmp_class_f64_e32 vcc, v[2:3], v14
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x0435010Cu,              // v_lshl_or_b32 v13, v12, 0, v13
            0xD4A8010Au, 0x20021D04u,              // v_cmp_class_f64_e64 s[10:11], -|v[4:5]|, v14
            0xD501000Cu, 0x00290280u,              // v_cndmask_b32_e64 v12, 0, 1, s[10:11]
            0xD76F0010u, 0x0441010Cu,              // v_lshl_or_b32 v16, v12, 0, v16
            0x7E1C0282u,                           // v_mov_b32_e32 v14, 2
            0x7D501D02u,                           // v_cmp_class_f64_e32 vcc, v[2:3], v14
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x0435030Cu,              // v_lshl_or_b32 v13, v12, 1, v13
            0xD4A8010Au, 0x20021D04u,              // v_cmp_class_f64_e64 s[10:11], -|v[4:5]|, v14
            0xD501000Cu, 0x00290280u,              // v_cndmask_b32_e64 v12, 0, 1, s[10:11]
            0xD76F0010u, 0x0441030Cu,              // v_lshl_or_b32 v16, v12, 1, v16
            0x7E1C0284u,                           // v_mov_b32_e32 v14, 4
            0x7D501D02u,                           // v_cmp_class_f64_e32 vcc, v[2:3], v14
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x0435050Cu,              // v_lshl_or_b32 v13, v12, 2, v13
            0xD4A8010Au, 0x20021D04u,              // v_cmp_class_f64_e64 s[10:11], -|v[4:5]|, v14
            0xD501000Cu, 0x00290280u,              // v_cndmask_b32_e64 v12, 0, 1, s[10:11]
            0xD76F0010u, 0x0441050Cu,              // v_lshl_or_b32 v16, v12, 2, v16
            0x7E1C0288u,                           // v_mov_b32_e32 v14, 8
            0x7D501D02u,                           // v_cmp_class_f64_e32 vcc, v[2:3], v14
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x0435070Cu,              // v_lshl_or_b32 v13, v12, 3, v13
            0xD4A8010Au, 0x20021D04u,              // v_cmp_class_f64_e64 s[10:11], -|v[4:5]|, v14
            0xD501000Cu, 0x00290280u,              // v_cndmask_b32_e64 v12, 0, 1, s[10:11]
            0xD76F0010u, 0x0441070Cu,              // v_lshl_or_b32 v16, v12, 3, v16
            0x7E1C0290u,                           // v_mov_b32_e32 v14, 16
            0x7D501D02u,                           // v_cmp_class_f64_e32 vcc, v[2:3], v14
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x0435090Cu,              // v_lshl_or_b32 v13, v12, 4, v13
            0xD4A8010Au, 0x20021D04u,              // v_cmp_class_f64_e64 s[10:11], -|v[4:5]|, v14
            0xD501000Cu, 0x00290280u,              // v_cndmask_b32_e64 v12, 0, 1, s[10:11]
            0xD76F0010u, 0x0441090Cu,              // v_lshl_or_b32 v16, v12, 4, v16
            0x7E1C02A0u,                           // v_mov_b32_e32 v14, 32
            0x7D501D02u,                           // v_cmp_class_f64_e32 vcc, v[2:3], v14
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x04350B0Cu,              // v_lshl_or_b32 v13, v12, 5, v13
            0xD4A8010Au, 0x20021D04u,              // v_cmp_class_f64_e64 s[10:11], -|v[4:5]|, v14
            0xD501000Cu, 0x00290280u,              // v_cndmask_b32_e64 v12, 0, 1, s[10:11]
            0xD76F0010u, 0x04410B0Cu,              // v_lshl_or_b32 v16, v12, 5, v16
            0x7E1C02C0u,                           // v_mov_b32_e32 v14, 64
            0x7D501D02u,                           // v_cmp_class_f64_e32 vcc, v[2:3], v14
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x04350D0Cu,              // v_lshl_or_b32 v13, v12, 6, v13
            0xD4A8010Au, 0x20021D04u,              // v_cmp_class_f64_e64 s[10:11], -|v[4:5]|, v14
            0xD501000Cu, 0x00290280u,              // v_cndmask_b32_e64 v12, 0, 1, s[10:11]
            0xD76F0010u, 0x04410D0Cu,              // v_lshl_or_b32 v16, v12, 6, v16
            0x7E1C02FFu, 0x00000080u,              // v_mov_b32_e32 v14, 0x80
            0x7D501D02u,                           // v_cmp_class_f64_e32 vcc, v[2:3], v14
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x04350F0Cu,              // v_lshl_or_b32 v13, v12, 7, v13
            0xD4A8010Au, 0x20021D04u,              // v_cmp_class_f64_e64 s[10:11], -|v[4:5]|, v14
            0xD501000Cu, 0x00290280u,              // v_cndmask_b32_e64 v12, 0, 1, s[10:11]
            0xD76F0010u, 0x04410F0Cu,              // v_lshl_or_b32 v16, v12, 7, v16
            0x7E1C02FFu, 0x00000100u,              // v_mov_b32_e32 v14, 0x100
            0x7D501D02u,                           // v_cmp_class_f64_e32 vcc, v[2:3], v14
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x0435110Cu,              // v_lshl_or_b32 v13, v12, 8, v13
            0xD4A8010Au, 0x20021D04u,              // v_cmp_class_f64_e64 s[10:11], -|v[4:5]|, v14
            0xD501000Cu, 0x00290280u,              // v_cndmask_b32_e64 v12, 0, 1, s[10:11]
            0xD76F0010u, 0x0441110Cu,              // v_lshl_or_b32 v16, v12, 8, v16
            0x7E1C02FFu, 0x00000200u,              // v_mov_b32_e32 v14, 0x200
            0x7D501D02u,                           // v_cmp_class_f64_e32 vcc, v[2:3], v14
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x0435130Cu,              // v_lshl_or_b32 v13, v12, 9, v13
            0xD4A8010Au, 0x20021D04u,              // v_cmp_class_f64_e64 s[10:11], -|v[4:5]|, v14
            0xD501000Cu, 0x00290280u,              // v_cndmask_b32_e64 v12, 0, 1, s[10:11]
            0xD76F0010u, 0x0441130Cu,              // v_lshl_or_b32 v16, v12, 9, v16
            0x7E14030Du,                           // v_mov_b32_e32 v10, v13
            0x7E160310u,                           // v_mov_b32_e32 v11, v16
            0xDC748400u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1024
            0x7E1A0280u,                           // v_mov_b32_e32 v13, 0
            0x7C420902u,                           // v_cmp_lt_f64_e32 vcc, v[2:3], v[4:5]
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x0435010Cu,              // v_lshl_or_b32 v13, v12, 0, v13
            0x7C440902u,                           // v_cmp_eq_f64_e32 vcc, v[2:3], v[4:5]
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x0435030Cu,              // v_lshl_or_b32 v13, v12, 1, v13
            0x7C460902u,                           // v_cmp_le_f64_e32 vcc, v[2:3], v[4:5]
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x0435050Cu,              // v_lshl_or_b32 v13, v12, 2, v13
            0x7C480902u,                           // v_cmp_gt_f64_e32 vcc, v[2:3], v[4:5]
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x0435070Cu,              // v_lshl_or_b32 v13, v12, 3, v13
            0x7C4A0902u,                           // v_cmp_lg_f64_e32 vcc, v[2:3], v[4:5]
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x0435090Cu,              // v_lshl_or_b32 v13, v12, 4, v13
            0x7C4C0902u,                           // v_cmp_ge_f64_e32 vcc, v[2:3], v[4:5]
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x04350B0Cu,              // v_lshl_or_b32 v13, v12, 5, v13
            0x7C4E0902u,                           // v_cmp_o_f64_e32 vcc, v[2:3], v[4:5]
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x04350D0Cu,              // v_lshl_or_b32 v13, v12, 6, v13
            0x7C500902u,                           // v_cmp_u_f64_e32 vcc, v[2:3], v[4:5]
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x04350F0Cu,              // v_lshl_or_b32 v13, v12, 7, v13
            0x7C520902u,                           // v_cmp_nge_f64_e32 vcc, v[2:3], v[4:5]
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x0435110Cu,              // v_lshl_or_b32 v13, v12, 8, v13
            0x7C540902u,                           // v_cmp_nlg_f64_e32 vcc, v[2:3], v[4:5]
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x0435130Cu,              // v_lshl_or_b32 v13, v12, 9, v13
            0x7C560902u,                           // v_cmp_ngt_f64_e32 vcc, v[2:3], v[4:5]
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x0435150Cu,              // v_lshl_or_b32 v13, v12, 10, v13
            0x7C580902u,                           // v_cmp_nle_f64_e32 vcc, v[2:3], v[4:5]
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x0435170Cu,              // v_lshl_or_b32 v13, v12, 11, v13
            0x7C5A0902u,                           // v_cmp_neq_f64_e32 vcc, v[2:3], v[4:5]
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x0435190Cu,              // v_lshl_or_b32 v13, v12, 12, v13
            0x7C5C0902u,                           // v_cmp_nlt_f64_e32 vcc, v[2:3], v[4:5]
            0xD501000Cu, 0x01A90280u,              // v_cndmask_b32_e64 v12, 0, 1, vcc
            0xD76F000Du, 0x04351B0Cu,              // v_lshl_or_b32 v13, v12, 13, v13
            0xD422000Au, 0x000204F2u,              // v_cmp_eq_f64_e64 s[10:11], 1.0, v[2:3]
            0xD501000Cu, 0x00290280u,              // v_cndmask_b32_e64 v12, 0, 1, s[10:11]
            0xD76F000Du, 0x04351D0Cu,              // v_lshl_or_b32 v13, v12, 14, v13
            0xD421020Au, 0x40020902u,              // v_cmp_lt_f64_e64 s[10:11], v[2:3], -|v[4:5]|
            0xD501000Cu, 0x00290280u,              // v_cndmask_b32_e64 v12, 0, 1, s[10:11]
            0xD76F000Du, 0x04351F0Cu,              // v_lshl_or_b32 v13, v12, 15, v13
            0x7E14030Du,                           // v_mov_b32_e32 v10, v13
            0x7E160280u,                           // v_mov_b32_e32 v11, 0
            0xDC748600u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1536
            0xD760000Cu, 0x00014B02u,              // v_readlane_b32 s12, v2, 37
            0xD760000Du, 0x00014B03u,              // v_readlane_b32 s13, v3, 37
            0xD564000Au, 0x0002080Cu,              // v_add_f64 v[10:11], s[12:13], v[4:5]
            0x4A0202FFu, 0x00000800u,              // v_add_nc_u32_e32 v1, 0x800, v1
            0xDC748000u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3]
            0x7E1802FAu, 0xFF00B102u,              // v_mov_b32_dpp v12, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
            0x7E1A02FAu, 0xFF00B103u,              // v_mov_b32_dpp v13, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
            0xD564000Au, 0x0002090Cu,              // v_add_f64 v[10:11], v[12:13], v[4:5]
            0xDC748200u, 0x00020A01u,              // global_store_dwordx2 v1, v[10:11], s[2:3] offset:512
            0xBF810000u,                           // s_endpgm
        };
        constexpr uint32_t kPlanes = 42;
        spec.params = {0x00000000u, 0xC00A0000u, 0u, 0u}; // s[4:5] = -3.25
        spec.input_dwords.resize(8u * 64u);
        spec.output_dword_count = kPlanes * 128u;

        for (uint32_t i = 0; i < 64u; ++i)
        {
            spec.input_dwords[i] = static_cast<uint32_t>(av[i]);
            spec.input_dwords[64u + i] = static_cast<uint32_t>(av[i] >> 32);
            spec.input_dwords[128u + i] = static_cast<uint32_t>(bv[i]);
            spec.input_dwords[192u + i] = static_cast<uint32_t>(bv[i] >> 32);
            spec.input_dwords[256u + i] = static_cast<uint32_t>(cv[i]);
            spec.input_dwords[320u + i] = static_cast<uint32_t>(cv[i] >> 32);
            spec.input_dwords[384u + i] = static_cast<uint32_t>(nv[i]);
            spec.input_dwords[448u + i] = fv[i];
        }

        const uint64_t s45 = (uint64_t{spec.params[1]} << 32) | spec.params[0];
        std::vector<uint32_t> expected(spec.output_dword_count);
        for (uint32_t i = 0; i < 64u; ++i)
        {
            const uint64_t a = av[i];
            const uint64_t b = bv[i];
            const uint64_t c = cv[i];
            const int32_t n = nv[i];
            const uint32_t f = fv[i];
            const bool odd = (n & 1) != 0;
            const uint64_t neg_a = a ^ kSign;
            const uint64_t abs_b = b & ~kSign;
            const auto [ds_den, ds_den_flag] = divScale(b, b, a);
            const auto [ds_num, ds_num_flag] = divScale(a, b, a);
            uint32_t cls_a = 0;
            uint32_t cls_b = 0;
            for (uint32_t k = 0; k < 10u; ++k)
            {
                cls_a |= (classBit(a) == k) ? (1u << k) : 0u;
                cls_b |= (classBit(b | kSign) == k) ? (1u << k) : 0u;
            }
            const double x = d(a);
            const double y = d(b);
            const bool un = nan(a) || nan(b);
            const bool cmp_bits[16] = {x < y, x == y, x <= y, x > y, !un && x != y, x >= y, !un, un,
                                       !(x >= y), !(!un && x != y), !(x > y), !(x <= y), !(x == y), !(x < y),
                                       x == 1.0, x < -std::fabs(y)};
            uint32_t cmp_mask = 0;
            for (uint32_t k = 0; k < 16u; ++k)
            {
                cmp_mask |= cmp_bits[k] ? (1u << k) : 0u;
            }
            const uint64_t r[kPlanes] = {
                arith(u(x + y), {a, b}),
                arith(u(x * y), {a, b}),
                fma(a, b, c, u(std::fma(x, y, d(c)))),
                minMax(a, b, false),
                minMax(a, b, true),
                arith(u(d(neg_a) + d(abs_b)), {neg_a, abs_b}),
                clamp(arith(u(x + y), {a, b})),
                arith(u(x * y), {a, b}),
                clamp(fma(a, b, c, u(std::fma(x, y, d(c))))),
                ldexp(a, n),
                unary(a, std::trunc(x)),
                unary(a, std::ceil(x)),
                unary(a, std::floor(x)),
                unary(a, std::nearbyint(x)),
                fract(a),
                frexpMant(a),
                frexpExp(a),
                toF32(a),
                clampF32(toF32(a)),
                toInt(a, true),
                toInt(a, false),
                toInt(a, true),
                fromF32(f),
                clamp(fromF32(f ^ 0x80000000u)),
                u(static_cast<double>(n)),
                u(static_cast<double>(static_cast<uint32_t>(n))),
                arith(u(x + 50.0), {a}),
                arith(u(x + d(1u)), {a}),
                nan(a) ? quiet(a) : quiet(~0ull),
                arith(u(x * 0.5), {a}),
                arith(u(d(s45) + x), {s45, a}),
                divFixup(a, b, c),
                trigPreop(a, static_cast<uint32_t>(n)),
                ds_den,
                ds_den_flag ? 1u : 0u,
                ds_num,
                ds_num_flag ? 1u : 0u,
                divFmas(a, b, c, odd),
                (uint64_t{cls_b} << 32) | cls_a,
                cmp_mask,
                arith(u(d(av[37]) + y), {av[37], b}),
                arith(u(d(av[i ^ 1u]) + y), {av[i ^ 1u], b}),
            };
            for (uint32_t p = 0; p < kPlanes; ++p)
            {
                expected[p * 128u + i * 2u] = static_cast<uint32_t>(r[p]);
                expected[p * 128u + i * 2u + 1u] = static_cast<uint32_t>(r[p] >> 32);
            }
        }
        g_exact_nans = true;
        const bool ok = verifyCase(spec, expected, preferred_vk);
        g_exact_nans = false;
        return ok;
    }

    // Case 1: special values. Case 2: rounding, scaling thresholds and the end of the 2/pi table.
    bool testF64Valu(std::string_view preferred_vk)
    {
        const uint64_t kValues[] = {
            0x0000000000000000ull, 0x8000000000000000ull, 0x3FF0000000000000ull, 0xBFF0000000000000ull,
            0x3FF8000000000000ull, 0x4004000000000000ull, 0xC004000000000000ull, 0x3FE0000000000000ull,
            0xBFE8000000000000ull, 0x0000000000000001ull, 0x8000000000000001ull, 0x000FFFFFFFFFFFFFull,
            0x0010000000000000ull, 0x7FEFFFFFFFFFFFFFull, 0xFFEFFFFFFFFFFFFFull, 0x7FF0000000000000ull,
            0xFFF0000000000000ull, 0x7FF8000000000123ull, 0xFFF80000DEAD0001ull, 0x7FF0000000000ABCull,
            0xFFF4000000000001ull, 0x7E37E43C8800759Cull, 0x81A56E1FC2F8F359ull, 0x400921FB54442D18ull,
            0x432FFFFFFFFFFFFFull, 0x3FDFFFFFFFFFFFFFull, 0x47EFFFFFF0000000ull, 0x47EFFFFFEFFFFFFFull,
            0x380FFFFFE0000000ull, 0x380FFFFFDFFFFFFFull, 0x380FFFFFF0000000ull, 0x3FF0000010000000ull,
            0x3FF0000030000000ull, 0x41DFFFFFFFF9999Aull, 0xC1E0000000100000ull, 0x41EFFFFFFFF00000ull,
            0x41F0000000000000ull, 0xBFE0000000000000ull, 0x4202A05F20000000ull, 0xC202A05F20000000ull,
            0x3810000000000000ull, 0x3800000000000000ull, 0x0018000000000000ull, 0x7FE0000000000000ull,
            0x0170000000000000ull, 0x43B0000000000000ull, 0xC008000000000000ull, 0x3FB999999999999Aull,
            0x3FD5555555555555ull, 0x800012688B70E62Bull, 0x40FE240C9FBE76C9ull, 0x4330000000000001ull,
        };
        constexpr uint32_t kNV = static_cast<uint32_t>(std::size(kValues));
        const int32_t kInts[] = {0, 1, -1, 2, 3, 52, 53, 1023, 1024, -1022, -1074, -1075, -1076, 2000, -2000,
                                 INT32_MIN, INT32_MAX, 128, -128, 10, 31, 22, 5, 7, 64, -60, 100, 17, 9, 30, 4, 6};
        const uint32_t kFloats[] = {0x00000000u, 0x80000000u, 0x3F800000u, 0x00000001u, 0x807FFFFFu, 0x00800000u,
                                    0x7F7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7FC00001u, 0x7F800001u, 0xFFC12345u,
                                    0x3F000000u, 0xC0000000u, 0x3FC00000u, 0x40000000u};
        std::vector<uint64_t> av(64);
        std::vector<uint64_t> bv(64);
        std::vector<uint64_t> cv(64);
        std::vector<int32_t> nv(64);
        std::vector<uint32_t> fv(64);
        for (uint32_t i = 0; i < 64u; ++i)
        {
            av[i] = kValues[i % kNV];
            bv[i] = kValues[(i * 7u + 3u) % kNV];
            cv[i] = kValues[(i * 11u + 5u) % kNV];
            nv[i] = kInts[i % std::size(kInts)];
            fv[i] = kFloats[i % std::size(kFloats)];
        }
        // NaN priorities, signed zeros, invalid operations, division special cases.
        const std::array<std::array<uint64_t, 3>, 24> kPairs{{
            {0x0000000000000000ull, 0x8000000000000000ull, 0x8000000000000000ull}, // +0, -0
            {0x8000000000000000ull, 0x8000000000000000ull, 0x0000000000000000ull}, // -0 + -0
            {0x3FF0000000000000ull, 0xBFF0000000000000ull, 0x3FF0000000000000ull}, // x + -x
            {0xBFF0000000000000ull, 0x7FF0000000000ABCull, 0x3FF0000000000000ull}, // sNaN src1
            {0x3FF8000000000000ull, 0x7FF8000000000123ull, 0x7FF0000000000ABCull}, // qNaN src1
            {0x7FF8000000000123ull, 0x7FF0000000000ABCull, 0x3FF0000000000000ull}, // qNaN, sNaN
            {0x7FF0000000000ABCull, 0x7FF8000000000123ull, 0x3FF0000000000000ull}, // sNaN, qNaN
            {0xFFF80000DEAD0001ull, 0x7FF8000000000123ull, 0x3FF0000000000000ull}, // qNaN, qNaN
            {0x7FF0000000000000ull, 0xFFF0000000000000ull, 0x3FF0000000000000ull}, // inf - inf
            {0xFFF0000000000000ull, 0x0000000000000000ull, 0x7FF8000000000123ull}, // inf * 0 + qNaN
            {0x3FF0000000000000ull, 0x4000000000000000ull, 0x7FF0000000000ABCull}, // fma NaN src2
            {0x7FF0000000000000ull, 0x3FF0000000000000ull, 0xFFF0000000000000ull}, // fma inf - inf
            {0x0000000000000001ull, 0x3FE0000000000000ull, 0x0000000000000001ull}, // denorm * 0.5 ties to even
            {0x0000000000000003ull, 0x3FE0000000000000ull, 0x8000000000000000ull}, // 1.5 ulp -> 2 ulp
            {0x7FEFFFFFFFFFFFFFull, 0x7FEFFFFFFFFFFFFFull, 0xFFEFFFFFFFFFFFFFull}, // overflow
            {0x0000000000000000ull, 0x0000000000000000ull, 0x3FF0000000000000ull}, // 0/0
            {0x3FF0000000000000ull, 0x0000000000000000ull, 0x3FF0000000000000ull}, // x/0
            {0x7FF0000000000000ull, 0x7FF0000000000000ull, 0x3FF0000000000000ull}, // inf/inf
            {0x4008000000000000ull, 0x0000000000000001ull, 0x3FF0000000000000ull}, // tiny denominator
            {0x0000000000000005ull, 0x7FE0000000000000ull, 0x3FF0000000000000ull}, // tiny quotient
            {0x7FE0000000000000ull, 0x0010000000000000ull, 0x3FF0000000000000ull}, // huge quotient
            {0x7FD0000000000000ull, 0x4000000000000000ull, 0x3FF0000000000000ull}, // 1/d denorm
            {0x0350000000000000ull, 0x3FF8000000000000ull, 0x3FF0000000000000ull}, // tiny numerator
            {0x4024000000000000ull, 0x4008000000000000ull, 0x3FD5555555555555ull}, // 10 / 3
        }};
        for (uint32_t k = 0; k < kPairs.size(); ++k)
        {
            av[40u + k] = kPairs[k][0];
            bv[40u + k] = kPairs[k][1];
            cv[40u + k] = kPairs[k][2];
        }
        bool ok = runF64ValuCase(preferred_vk, "f64_valu_edges", av, bv, cv, nv, fv);

        struct LaneIn
        {
            uint64_t a, b, c;
            int32_t n;
            uint32_t f;
        };
        const LaneIn kBoundary[] = {
            // trigPreop: segments up to the table end, exponents above 1077 and 1968, inf / NaN.
            {0x3FF0000000000000ull, 0, 0, 20, 0x3F800001u},
            {0x3FF0000000000000ull, 0, 0, 21, 0x80000001u},
            {0x3FF0000000000000ull, 0, 0, 22, 0xFF800001u},
            {0x43B0000000000000ull, 0, 0, 21, 0x7FBFFFFFu},
            {0x43B0000000000000ull, 0, 0, 22, 0x00400000u},
            {0x7E37E43C8800759Cull, 0, 0, 0, 0x3F800000u},
            {0x7E37E43C8800759Cull, 0, 0, 1, 0x3F800000u},
            {0x7FEFFFFFFFFFFFFFull, 0, 0, 0, 0x3F800000u},
            {0x7FF0000000000000ull, 0, 0, 0, 0x3F800000u},
            {0x7FF8000000000123ull, 0, 0, 3, 0x3F800000u},
            {0xC350000000000000ull, 0, 0, 5, 0x3F800000u},
            // divFmas with VCC (odd n): a tie a second rounding would break, overflow scaled down / up.
            {0x4004000000000000ull, 0x04D0000000000000ull, 0x0110000000000000ull, 0, 0x3F800000u},
            {0x3FF0000000000001ull, 0x04E3FFFFFFFFFFFFull, 0x0000000000000000ull, 1, 0x3F800000u},
            {0x7FEFFFFFFFFFFFFFull, 0x4000000000000000ull, 0x3FF0000000000000ull, 1, 0x3F800000u},
            {0x3FF8000000000000ull, 0x7E70000000000000ull, 0x7E70000000000000ull, 1, 0x3F800000u},
            // divScale and divFixup around DBL_MIN and the 768/53 exponent thresholds.
            {0x0010000000000000ull, 0x3FF0000000000001ull, 0x3FF0000000000000ull, 0, 0x3F800000u},
            {0x0010000000000000ull, 0x3FF0000000000000ull, 0x7FF0000000000000ull, 0, 0x3F800000u},
            {0x3FF0000000000000ull, 0x7FD0000000000000ull, 0x0000000000000001ull, 0, 0x3F800000u},
            {0x3FF0000000000000ull, 0x7FD0000000000001ull, 0x4340000000000000ull, 0, 0x3F800000u},
            {0x3FF0000000000000ull, 0xFFD0000000000001ull, 0x4330000000000000ull, 0, 0x3F800000u},
            {0x6FE0000000000000ull, 0x3FF0000000000000ull, 0x7FF8000000000001ull, 0, 0x3F800000u},
            {0x6FF0000000000000ull, 0x3FF0000000000000ull, 0xFFF0000000000000ull, 0, 0x3F800000u},
            {0x0350000000000000ull, 0x3FF0000000000000ull, 0x7FEFFFFFFFFFFFFFull, 0, 0x3F800000u},
            {0x0360000000000000ull, 0x3FF0000000000000ull, 0x8000000000000001ull, 0, 0x3F800000u},
            {0x7FF0000000000000ull, 0xBFF0000000000000ull, 0x4000000000000000ull, 0, 0x3F800000u},
            {0x3FF0000000000000ull, 0x7FCFFFFFFFFFFFFFull, 0x3FF0000000000000ull, 0, 0x3F800000u},
            {0x0170000000000000ull, 0x0170000000000000ull, 0x3FF0000000000000ull, 0, 0x3F800000u},
            {0x0170000000000000ull, 0x0108000000000000ull, 0x3FF0000000000000ull, 0, 0x3F800000u},
            {0x0010000000000000ull, 0x0350000000000000ull, 0x3FF0000000000000ull, 0, 0x3F800000u},
            // ldexp extremes.
            {0x3FF0000000000000ull, 0, 0, 1024, 0x3F800000u},
            {0x3FF0000000000000ull, 0, 0, 1023, 0x3F800000u},
            {0x3FF0000000000000ull, 0, 0, -1074, 0x3F800000u},
            {0x3FF0000000000000ull, 0, 0, -1075, 0x3F800000u},
            {0x3FF8000000000000ull, 0, 0, -1075, 0x3F800000u},
            {0x0000000000000001ull, 0, 0, 1074, 0x3F800000u},
            {0x0000000000000001ull, 0, 0, 2098, 0x3F800000u},
            {0x7FEFFFFFFFFFFFFFull, 0, 0, -2098, 0x3F800000u},
            {0x8000000000000003ull, 0, 0, INT32_MAX, 0x3F800000u},
            {0x3FF0000000000000ull, 0, 0, INT32_MIN, 0x3F800000u},
            // cvt_f32_f64 around FLT_MIN, FLT_MAX and ties; rounding near 2^52; integer conversion bounds.
            {0x380FFFFFEFFFFFFFull, 0, 0, 0, 0x3F800000u},
            {0xB80FFFFFF0000000ull, 0, 0, 0, 0x3F800000u},
            {0x3810000010000000ull, 0, 0, 0, 0x3F800000u},
            {0x3810000030000000ull, 0, 0, 0, 0x3F800000u},
            {0x36A0000000000000ull, 0, 0, 0, 0x3F800000u},
            {0x47EFFFFFE0000000ull, 0, 0, 0, 0x3F800000u},
            {0xC7EFFFFFF0000000ull, 0, 0, 0, 0x3F800000u},
            {0x4330000000000001ull, 0, 0, 0, 0x3F800000u},
            {0xC32FFFFFFFFFFFFFull, 0, 0, 0, 0x3F800000u},
            {0x3FF8000000000000ull, 0, 0, 0, 0x3F800000u},
            {0xBFD999999999999Aull, 0, 0, 0, 0x3F800000u},
            {0xC1E00000001CCCCDull, 0, 0, 0, 0x3F800000u},
            {0x41E0000000000000ull, 0, 0, 0, 0x3F800000u},
            {0xBFECCCCCCCCCCCCDull, 0, 0, 0, 0x3F800000u},
        };
        for (uint32_t i = 0; i < 64u; ++i)
        {
            av[i] = kValues[(i * 5u + 1u) % kNV];
            bv[i] = kValues[(i * 3u + 2u) % kNV];
            cv[i] = kValues[(i * 13u + 7u) % kNV];
            nv[i] = kInts[(i * 3u + 1u) % std::size(kInts)];
            fv[i] = kFloats[(i * 5u + 3u) % std::size(kFloats)];
        }
        for (uint32_t k = 0; k < std::size(kBoundary); ++k)
        {
            av[k] = kBoundary[k].a;
            bv[k] = kBoundary[k].b;
            cv[k] = kBoundary[k].c;
            nv[k] = kBoundary[k].n;
            fv[k] = kBoundary[k].f;
        }
        ok &= runF64ValuCase(preferred_vk, "f64_valu_edges_2", av, bv, cv, nv, fv);
        return ok;
    }

    // v_rcp_f64 / v_rsq_f64 / v_sqrt_f64 on inputs where the ISA approximations (2^29 ULP) are exact.
    bool testF64RcpRsqSqrt(std::string_view preferred_vk)
    {
        using namespace f64ref;
        DispatchSpec spec{};
        spec.name = "f64_rcp_rsq_sqrt_exact";
        spec.compile_opts.wave32 = false;
        spec.compile_opts.workgroup_size = {64u, 1u, 1u};
        spec.vgpr_count = 24u;
        spec.gfx10_code = {
            0x34020082u,              // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword v2, v1, s[0:1]
            0xDC308100u, 0x03000001u, // global_load_dword v3, v1, s[0:1] offset:256
            0xDC308200u, 0x04000001u, // global_load_dword v4, v1, s[0:1] offset:512
            0xDC308300u, 0x05000001u, // global_load_dword v5, v1, s[0:1] offset:768
            0xDC308400u, 0x06000001u, // global_load_dword v6, v1, s[0:1] offset:1024
            0xDC308500u, 0x07000001u, // global_load_dword v7, v1, s[0:1] offset:1280
            0xDC308600u, 0x08000001u, // global_load_dword v8, v1, s[0:1] offset:1536
            0xDC308700u, 0x09000001u, // global_load_dword v9, v1, s[0:1] offset:1792
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0x34020083u,              // v_lshlrev_b32_e32 v1, 3, v0
            0x7E145F02u,              // v_rcp_f64_e32 v[10:11], v[2:3]
            0xDC748000u, 0x00020A01u, // global_store_dwordx2 v1, v[10:11], s[2:3]
            0x7E146302u,              // v_rsq_f64_e32 v[10:11], v[2:3]
            0xDC748200u, 0x00020A01u, // global_store_dwordx2 v1, v[10:11], s[2:3] offset:512
            0x7E146902u,              // v_sqrt_f64_e32 v[10:11], v[2:3]
            0xDC748400u, 0x00020A01u, // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1024
            0xD5AF800Au, 0x20000102u, // v_rcp_f64_e64 v[10:11], -v[2:3] clamp
            0xDC748600u, 0x00020A01u, // global_store_dwordx2 v1, v[10:11], s[2:3] offset:1536
            0xBF810000u,              // s_endpgm
        };
        constexpr uint32_t kPlanes = 4;
        spec.input_dwords.resize(8u * 64u);
        spec.output_dword_count = kPlanes * 128u;
        std::vector<uint64_t> av(64);
        const uint64_t kSpecial[] = {
            0x0000000000000000ull, 0x8000000000000000ull, 0x7FF0000000000000ull, 0xFFF0000000000000ull,
            0x7FF8000000000123ull, 0xFFF0000000000ABCull, 0xFFF80000DEAD0001ull, 0x7FF4000000000001ull,
        };
        for (uint32_t i = 0; i < 64u; ++i)
        {
            // -2^k for k from -1074 to 1023 (denormal and overflowing reciprocals among them).
            const int32_t k = -1074 + static_cast<int32_t>((i - 8u) * 2097u / 55u);
            av[i] = (i < std::size(kSpecial)) ? kSpecial[i] : (u(std::ldexp(1.0, k)) | kSign);
        }
        for (uint32_t i = 0; i < 64u; ++i)
        {
            spec.input_dwords[i] = static_cast<uint32_t>(av[i]);
            spec.input_dwords[64u + i] = static_cast<uint32_t>(av[i] >> 32);
        }
        std::vector<uint32_t> expected(spec.output_dword_count);
        for (uint32_t i = 0; i < 64u; ++i)
        {
            const uint64_t a = av[i];
            const double x = d(a);
            const uint64_t r[kPlanes] = {
                arith(u(1.0 / x), {a}),
                arith(u(1.0 / std::sqrt(x)), {a}),
                arith(u(std::sqrt(x)), {a}),
                clamp(arith(u(1.0 / -x), {a ^ kSign})),
            };
            for (uint32_t p = 0; p < kPlanes; ++p)
            {
                expected[p * 128u + i * 2u] = static_cast<uint32_t>(r[p]);
                expected[p * 128u + i * 2u + 1u] = static_cast<uint32_t>(r[p] >> 32);
            }
        }
        g_exact_nans = true;
        const bool ok = verifyCase(spec, expected, preferred_vk);
        g_exact_nans = false;
        return ok;
    }

    // BVH results carry raw bit patterns (child pointers, IDs), so a NaN-looking word must match exactly.
    bool runBvhCases(std::string_view preferred_vk, bool wave64)
    {
        g_exact_nans = true;
        const bool ok = ame::bvh_probe::runOracleCases(verifyCase, preferred_vk, wave64);
        g_exact_nans = false;
        return ok;
    }

    bool runWave64Suite(std::string_view preferred_vk)
    {
        bool ok = true;
        ok &= testWave64ExecAndMbcnt(preferred_vk);
        ok &= testWave64LaneAndMaskOps(preferred_vk);
        ok &= testWave64HalfMaskPrefixSum(preferred_vk);
        ok &= testWave64BfmExec(preferred_vk);
        ok &= testWave64CrossLaneSweep(preferred_vk, false);
        ok &= testWave64CrossLaneSweep(preferred_vk, true);
        ok &= testWave64LoopSweep(preferred_vk, 64u);
        ok &= testWave64LoopSweep(preferred_vk, 48u);
        ok &= testWave64LoopSweep(preferred_vk, 32u);
        ok &= testWave64ReduceSweep(preferred_vk, 1u);
        ok &= testWave64ReduceSweep(preferred_vk, 2u);
        ok &= testWave64PrefixScanSweep(preferred_vk);
        ok &= testWave64SearchLoopSweep(preferred_vk);
        ok &= testWave64AtomicSlotsSweep(preferred_vk);
        ok &= testWave64ElectedAtomicSweep(preferred_vk);
        ok &= testWave64LdsLockstep(preferred_vk);
        ok &= testWave64WaterfallLoops(preferred_vk);
        ok &= testWave64PartialWorkgroup(preferred_vk);
        for (const uint32_t limit : {0u, 20u, 48u, 84u, 108u, 150u, 170u, 192u})
        {
            ok &= testWave64ExecSkipWaves(preferred_vk, limit);
        }
        ok &= testWave64LaneLocal(preferred_vk);
        ok &= testSsaLoopPartialExecWave64(preferred_vk);
        ok &= testFssmTableVsharpStride(preferred_vk);
        ok &= testF64Valu(preferred_vk);
        ok &= testF64RcpRsqSqrt(preferred_vk);
        ok &= runBvhCases(preferred_vk, true);
        return ok;
    }

    // Cases that map 1:1 onto GFX10.3 (bit-exact on RADV) but not onto NVIDIA hardware: f16 rcp/rsq/sqrt/exp/log
    // within 1 ulp, f16 NaNs canonicalized to 0x7FFF, and v_fma_mix* rounding twice.
    bool runRadeonOnlySuite(std::string_view preferred_vk)
    {
        bool ok = true;
        ok &= testF16UnaryExhaustive(preferred_vk);
        ok &= testF16HalfPreserve(preferred_vk);
        ok &= testF16Rounding(preferred_vk);
        return ok;
    }

    // --bench [device]: GPU time of an FMA loop and of a DPP/readlane/mbcnt loop, wave32 and wave64.
    struct BenchKernel
    {
        const char* name;
        const std::vector<uint32_t>* code;
        bool wave32;
        bool half_waves;
    };

    int runWave64Bench(std::string_view preferred_vk)
    {
        std::string err;
        auto vk = ame::rdna2_oracle::VkComputeRunner::create(preferred_vk, &err);
        if (!vk)
        {
            std::cerr << "[ERROR] " << err << "\n";
            return 1;
        }
        printVkInfo("Bench device:    ", vk->info());
        const bool sub64 = vk->info().subgroup_size_control_active && vk->info().max_subgroup_size >= 64u;
        // 256 iterations of four independent FMAs.
        const std::vector<uint32_t> fma_loop = {
            0x8F098808u,                  // [  0] s_lshl_b32 s9, s8, 8
            0x34020082u,                  // [  1] v_lshlrev_b32_e32 v1, 2, v0
            0x4A020209u,                  // [  2] v_add_nc_u32_e32 v1, s9, v1
            0xDC308000u, 0x02000001u,     // [  3] global_load_dword v2, v1, s[0:1]
            0xBE8A0304u,                  // [  5] s_mov_b32 s10, s4
            0xBF8C3F70u,                  // [  6] s_waitcnt vmcnt(0)
            0x7E060D02u,                  // [  7] v_cvt_f32_u32_e32 v3, v2
            0x7E080303u,                  // [  8] v_mov_b32_e32 v4, v3
            0x7E0A0303u,                  // [  9] v_mov_b32_e32 v5, v3
            0x7E0C0303u,                  // [ 10] v_mov_b32_e32 v6, v3
            0xD54B0003u, 0x00180B03u,     // [ 11] v_fma_f32 v3, v3, s5, s6
            0xD54B0004u, 0x00140D04u,     // [ 13] v_fma_f32 v4, v4, s6, s5
            0xD54B0005u, 0x00180B05u,     // [ 15] v_fma_f32 v5, v5, s5, s6
            0xD54B0006u, 0x00140D06u,     // [ 17] v_fma_f32 v6, v6, s6, s5
            0x808A810Au,                  // [ 19] s_sub_u32 s10, s10, 1
            0xBF07800Au,                  // [ 20] s_cmp_lg_u32 s10, 0
            0xBF85FFF5u,                  // [ 21] s_cbranch_scc1 -11
            0x06060903u,                  // [ 22] v_add_f32_e32 v3, v3, v4
            0x060A0D05u,                  // [ 23] v_add_f32_e32 v5, v5, v6
            0x06060B03u,                  // [ 24] v_add_f32_e32 v3, v3, v5
            0xDC708000u, 0x00020301u,     // [ 25] global_store_dword v1, v3, s[2:3]
            0xBF810000u,                  // [ 27] s_endpgm
        };
        // 256 iterations of DPP row_shr, v_readlane of the wave's last lane and v_mbcnt.
        const std::vector<uint32_t> cross_lane32 = {
            0x8F098808u,                  // [  0] s_lshl_b32 s9, s8, 8
            0x34020082u,                  // [  1] v_lshlrev_b32_e32 v1, 2, v0
            0x4A020209u,                  // [  2] v_add_nc_u32_e32 v1, s9, v1
            0xDC308000u, 0x02000001u,     // [  3] global_load_dword v2, v1, s[0:1]
            0xBE8A0304u,                  // [  5] s_mov_b32 s10, s4
            0xBF8C3F70u,                  // [  6] s_waitcnt vmcnt(0)
            0x7E060D02u,                  // [  7] v_cvt_f32_u32_e32 v3, v2
            0x7E0802FAu, 0xFF091103u,     // [  8] v_mov_b32_dpp v4, v3 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
            0x06060903u,                  // [ 10] v_add_f32_e32 v3, v3, v4
            0xD760000Bu, 0x00013F03u,     // [ 11] v_readlane_b32 s11, v3, 31
            0xD54B0003u, 0x040C0A0Bu,     // [ 13] v_fma_f32 v3, s11, s5, v3
            0xD7650005u, 0x0001000Au,     // [ 15] v_mbcnt_lo_u32_b32 v5, s10, 0
            0x7E0A0D05u,                  // [ 17] v_cvt_f32_u32_e32 v5, v5
            0xD54B0003u, 0x040C0D05u,     // [ 18] v_fma_f32 v3, v5, s6, v3
            0x808A810Au,                  // [ 20] s_sub_u32 s10, s10, 1
            0xBF07800Au,                  // [ 21] s_cmp_lg_u32 s10, 0
            0xBF85FFF1u,                  // [ 22] s_cbranch_scc1 -15
            0xDC708000u, 0x00020301u,     // [ 23] global_store_dword v1, v3, s[2:3]
            0xBF810000u,                  // [ 25] s_endpgm
        };
        const std::vector<uint32_t> cross_lane64 = {
            0x8F098808u,                  // [  0] s_lshl_b32 s9, s8, 8
            0x34020082u,                  // [  1] v_lshlrev_b32_e32 v1, 2, v0
            0x4A020209u,                  // [  2] v_add_nc_u32_e32 v1, s9, v1
            0xDC308000u, 0x02000001u,     // [  3] global_load_dword v2, v1, s[0:1]
            0xBE8A0304u,                  // [  5] s_mov_b32 s10, s4
            0xBF8C3F70u,                  // [  6] s_waitcnt vmcnt(0)
            0x7E060D02u,                  // [  7] v_cvt_f32_u32_e32 v3, v2
            0x7E0802FAu, 0xFF091103u,     // [  8] v_mov_b32_dpp v4, v3 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
            0x06060903u,                  // [ 10] v_add_f32_e32 v3, v3, v4
            0xD760000Bu, 0x00017F03u,     // [ 11] v_readlane_b32 s11, v3, 63
            0xD54B0003u, 0x040C0A0Bu,     // [ 13] v_fma_f32 v3, s11, s5, v3
            0xD7650005u, 0x0001000Au,     // [ 15] v_mbcnt_lo_u32_b32 v5, s10, 0
            0x7E0A0D05u,                  // [ 17] v_cvt_f32_u32_e32 v5, v5
            0xD54B0003u, 0x040C0D05u,     // [ 18] v_fma_f32 v3, v5, s6, v3
            0x808A810Au,                  // [ 20] s_sub_u32 s10, s10, 1
            0xBF07800Au,                  // [ 21] s_cmp_lg_u32 s10, 0
            0xBF85FFF1u,                  // [ 22] s_cbranch_scc1 -15
            0xDC708000u, 0x00020301u,     // [ 23] global_store_dword v1, v3, s[2:3]
            0xBF810000u,                  // [ 25] s_endpgm
        };
        const std::vector<BenchKernel> kernels = {
            {"fma_loop wave32", &fma_loop, true, true},
            {"fma_loop wave64", &fma_loop, false, true},
            {"fma_loop wave64, no half waves", &fma_loop, false, false},
            {"dpp_readlane_mbcnt wave32", &cross_lane32, true, true},
            {"dpp_readlane_mbcnt wave64", &cross_lane64, false, true},
        };
        constexpr uint32_t kGroups = 8192u;
        constexpr uint32_t kRepeat = 10u;
        std::vector<uint32_t> input(kGroups * 64u);
        for (uint32_t i = 0; i < input.size(); ++i)
        {
            input[i] = hashInput(i) & 0xFFFFu;
        }
        for (const auto& k : kernels)
        {
            ame::shader::CompileOptions opts{};
            opts.wave32 = k.wave32;
            opts.workgroup_size = {64u, 1u, 1u};
            opts.features.subgroup64 = sub64;
            opts.features.half_waves = k.half_waves;
            auto compiled = ame::shader::compileGfx10Compute(*k.code, opts, &err);
            if (!compiled)
            {
                std::cerr << "[ERROR] " << k.name << ": " << err << "\n";
                return 1;
            }
            ame::rdna2_oracle::VkComputeDispatch d{};
            d.spirv_words = compiled->words;
            d.grid_size = {kGroups, 1u, 1u};
            d.params = {256u, f32ToU32(0.999f), f32ToU32(0.5f), 0u};
            d.input_dwords = input;
            d.output_dword_count = 64u;
            d.required_subgroup_size = compiled->subgroup_size;
            d.full_subgroups = compiled->local_size[0] % compiled->subgroup_size == 0u;
            d.repeat = kRepeat;
            std::vector<uint32_t> out;
            uint64_t best = UINT64_MAX;
            for (int run = 0; run < 5; ++run)
            {
                uint64_t ns = 0;
                d.gpu_ns = &ns;
                if (!vk->dispatch(d, out, &err))
                {
                    std::cerr << "[ERROR] " << k.name << ": " << err << "\n";
                    return 1;
                }
                best = std::min(best, ns);
            }
            const char* layout = compiled->dual_bank ? "dual-bank" : compiled->half_wave ? "half-wave" : "native";
            std::cout << "  " << std::left << std::setw(34) << k.name << " " << std::setw(10) << layout << std::right
                      << std::setw(9) << std::fixed << std::setprecision(1)
                      << static_cast<double>(best) / (1000.0 * kRepeat) << " us/dispatch, " << compiled->words.size()
                      << " words\n";
        }
        return 0;
    }
} // namespace


int main(int argc, char** argv)
{
    if (argc > 1 && std::string_view(argv[1]) == "--bvh-sweep")
    {
        return ame::bvh_probe::runSweep(argc - 2, argv + 2);
    }
    if (argc > 1 && std::string_view(argv[1]) == "--bench")
    {
        return runWave64Bench(argc > 2 ? std::string_view(argv[2]) : std::string_view{});
    }
    const std::string_view preferred_vk = (argc > 1) ? std::string_view(argv[1]) : std::string_view{};

    // Log discovered Radeon & Vulkan device info.
    {
        std::string err;
        auto gpu = ame::rdna2_oracle::AmdgpuComputeDevice::openFirstAmdGpu(&err);
        if (!gpu.has_value())
        {
            std::cerr << "[ERROR] Could not open bare-metal AMD GPU: " << err << "\n";
            return 1;
        }
        const auto& info = gpu->info();
        std::cout << "RDNA2 HW Oracle: " << info.marketing_name << " (" << info.render_node_path << ", pci_id=0x"
                  << std::hex << info.device_id << std::dec << ", family=" << info.family
                  << ", chip_rev=" << info.chip_rev << ", ext_rev=" << info.external_rev
                  << ", compute_ip=" << info.compute_ip_major << "." << info.compute_ip_minor
                  << ", CUs=" << info.cu_active_number << ", wave=" << info.wave_front_size << ")\n";
    }

    uint32_t primary_vk_vendor = 0;
    bool primary_subgroup64 = false;
    {
        std::string err;
        auto vk = ame::rdna2_oracle::VkComputeRunner::create(preferred_vk, &err);
        if (!vk.has_value())
        {
            std::cerr << "[ERROR] Could not initialize Vulkan runner: " << err << "\n";
            return 1;
        }
        primary_vk_vendor = vk->vendorId();
        primary_subgroup64 = vk->info().subgroup_size_control_active && vk->info().max_subgroup_size >= 64u;
        printVkInfo("Vulkan Runner:   ", vk->info());
    }

    bool all_ok = true;
    all_ok &= runWave32Suite(preferred_vk);
    // On a device with 64-wide subgroups wave64 runs natively and again dual-banked; elsewhere only dual-banked.
    g_dual_bank_too = primary_subgroup64;
    all_ok &= runWave64Suite(preferred_vk);
    g_dual_bank_too = false;
    if (primary_vk_vendor == 0x1002u)
    {
        all_ok &= runRadeonOnlySuite(preferred_vk);
    }

    // Optional cross-vendor Wave32 smoke pass on NVIDIA when running default suite.
    if (preferred_vk.empty() && primary_vk_vendor != 0x10DEu)
    {
        std::string nv_err;
        auto nv_vk = ame::rdna2_oracle::VkComputeRunner::create("NVIDIA", &nv_err);
        if (nv_vk.has_value() && nv_vk->vendorId() == 0x10DEu)
        {
            std::cout << "\n--- Cross-vendor pass (Radeon HW vs NVIDIA Vulkan; wave64 dual-banked) ---\n";
            printVkInfo("NVIDIA Runner:   ", nv_vk->info());
            all_ok &= runWave32Suite("NVIDIA");
            all_ok &= runWave64Suite("NVIDIA");
        }
    }

    if (!all_ok)
    {
        std::cerr << "RDNA2 oracle validation FAILED.\n";
        return 1;
    }

    std::cout << "All " << g_case_names.size() << " RDNA2 hardware oracle tests PASSED bit-for-bit!\n";
    return 0;
}
