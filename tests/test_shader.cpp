// Shader compiler tests: DXBC parsing, RDNA2 decode, SPIR-V lowering and validation for the compute and
// graphics instruction cases below.

#include "shader/compiler.hpp"
#include "shader/dxbc.hpp"
#include "shader/graphics.hpp"
#include "shader/gfx10_isa.hpp"
#include "shader/ir.hpp"
#include "shader/lane_analysis.hpp"
#include "shader/resource_tracker.hpp"
#include "shader/spirv_emit.hpp"
#include "shader/spirv_optimize.hpp"
#include "shader/spirv_ssa.hpp"
#include "shader/spirv_validate.hpp"
#include "shader/structurize.hpp"
#include "shader/tir.hpp"
#include "shader/xbox_container.hpp"

#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace
{
    using ame::shader::compileGfx10Compute;
    using ame::shader::CompileOptions;
    using ame::shader::DxbcContainer;
    using ame::shader::makeFourcc;

    bool validateSpirvWithTool(const std::vector<uint32_t>& words, std::string_view test_name,
                                  std::string_view target_env = "vulkan1.2")
    {
        if (words.size() < 5 || words[0] != 0x07230203u)
        {
            std::cerr << "[FAIL] " << test_name << ": invalid SPIR-V magic/size\n";
            return false;
        }
        if (const auto log = ame::shader::validateSpirv(words, target_env))
        {
            std::cerr << "[FAIL] " << test_name << ": SPIR-V validation (" << target_env << ") failed:\n" << *log;
            return false;
        }
        return true;
    }

    bool testDxbcParse()
    {
        // Build a minimal valid DXBC container with 2 parts: STAT (8 bytes) and HASH (16 bytes).
        const uint32_t header_size = 0x20 + 2 * 4; // 0x28
        const uint32_t part0_off = header_size;
        const uint32_t part0_size = 8;
        const uint32_t part1_off = part0_off + 8 + part0_size;
        const uint32_t part1_size = 16;
        const uint32_t total_size = part1_off + 8 + part1_size;

        std::vector<uint8_t> blob(total_size, 0);
        std::memcpy(blob.data(), "DXBC", 4);
        auto put_u16 = [&](size_t off, uint16_t v) { std::memcpy(blob.data() + off, &v, 2); };
        auto put_u32 = [&](size_t off, uint32_t v) { std::memcpy(blob.data() + off, &v, 4); };

        put_u16(0x14, 1);
        put_u16(0x16, 0);
        put_u32(0x18, total_size);
        put_u32(0x1C, 2);
        put_u32(0x20, part0_off);
        put_u32(0x24, part1_off);

        std::memcpy(blob.data() + part0_off, "STAT", 4);
        put_u32(part0_off + 4, part0_size);
        put_u32(part0_off + 8, 0x11223344u);

        std::memcpy(blob.data() + part1_off, "HASH", 4);
        put_u32(part1_off + 4, part1_size);
        put_u32(part1_off + 8, 0xAABBCCDDu);

        std::string err;
        const auto parsed = DxbcContainer::parse(blob, &err);
        if (!parsed.has_value())
        {
            std::cerr << "[FAIL] dxbc_parse: " << err << "\n";
            return false;
        }
        const auto* p_stat = parsed->findPart(makeFourcc("STAT"));
        const auto* p_hash = parsed->findPart(makeFourcc("HASH"));
        if (!p_stat || !p_hash || p_stat->data.size() != part0_size || p_hash->data.size() != part1_size)
        {
            std::cerr << "[FAIL] dxbc_parse: unexpected part lookup/size\n";
            return false;
        }
        std::cout << "[PASS] dxbc_parse\n";
        return true;
    }

    bool compileAndValidateCase(std::string_view name,
                                   const std::vector<uint32_t>& code,
                                   const CompileOptions& opts = {})
    {
        std::string err;
        auto decoded = ame::shader::gfx10::decodeProgram(code, &err);
        if (!decoded.has_value())
        {
            std::cerr << "[FAIL] " << name << " (decode): " << err << "\n";
            return false;
        }
        const std::string disasm = ame::shader::gfx10::disassembleProgram(*decoded);
        if (disasm.empty())
        {
            std::cerr << "[FAIL] " << name << ": empty disassembly\n";
            return false;
        }

        auto compiled = compileGfx10Compute(code, opts, &err);
        if (!compiled.has_value())
        {
            std::cerr << "[FAIL] " << name << " (compile): " << err << "\n";
            return false;
        }
        if (!validateSpirvWithTool(compiled->words, name))
        {
            return false;
        }
        std::cout << "[PASS] " << name << " (" << compiled->words.size() << " SPIR-V words, spirv-val clean)\n";
        return true;
    }

    bool testAllShaders()
    {
        bool ok = true;

        // Raw 64-bit global addresses through the address table (with sub-dword, dwordx3 and atomic forms), and
        // 64-bit / float atomics on a binding, with and without the native float min/max atomics.
        {
            const std::vector<uint32_t> raw_code = {
                0xD5760A01u, 0x00010900u,  // v_mad_u64_u32 v[1:2], s10, v0, 4, s[0:1]
                0xD5760A03u, 0x00090900u,  // v_mad_u64_u32 v[3:4], s10, v0, 4, s[2:3]
                0xDC308000u, 0x057D0001u,  // global_load_dword v5, v[1:2], off
                0xDC308080u, 0x067D0001u,  // global_load_dword v6, v[1:2], off offset:128
                0xDC208100u, 0x077D0001u,  // global_load_ubyte v7, v[1:2], off offset:256
                0xDC2C8102u, 0x087D0001u,  // global_load_sshort v8, v[1:2], off offset:258
                0xDC3C8000u, 0x107D0001u,  // global_load_dwordx3 v[16:18], v[1:2], off
                0xBF8C3F70u,                   // s_waitcnt vmcnt(0)
                0x4A120D05u,                   // v_add_nc_u32 v9, v5, v6
                0xDC708000u, 0x007D0903u,  // global_store_dword v[3:4], v9, off
                0xDC708080u, 0x007D0703u,  // global_store_dword v[3:4], v7, off offset:128
                0xDC708100u, 0x007D0803u,  // global_store_dword v[3:4], v8, off offset:256
                0x34140082u,                   // v_lshlrev_b32 v10, 2, v0
                0xDC708180u, 0x0002050Au,  // global_store_dword v10, v5, s[2:3] offset:384
                0xDC608200u, 0x007D0603u,  // global_store_byte v[3:4], v6, off offset:512
                0xD76D0013u, 0x044A2310u,  // v_add3_u32 v19, v16, v17, v18
                0xDC708400u, 0x007D1303u,  // global_store_dword v[3:4], v19, off offset:1024
                0x7E180281u,                   // v_mov_b32 v12, 1
                0x7E1A0202u,                   // v_mov_b32 v13, s2
                0x7E1C0203u,                   // v_mov_b32 v14, s3
                0xBBFD0000u,                   // s_waitcnt_vscnt null, 0x0
                0xDCC88300u, 0x007D0C0Du,  // global_atomic_add v[13:14], v12, off offset:768
                0xDD018280u, 0x0F7D0603u,  // global_atomic_fmax v15, v[3:4], v6, off offset:640 glc
                0xBF8C3F70u,                   // s_waitcnt vmcnt(0)
                0xDC708380u, 0x007D0F03u,  // global_store_dword v[3:4], v15, off offset:896
                0xBF810000u,                   // s_endpgm
            };
            ok &= compileAndValidateCase("global_raw_address_bda", raw_code);
            const std::vector<uint32_t> wide_code = {
                0x34020083u,                   // v_lshlrev_b32 v1, 3, v0
                0xDC348000u, 0x02000001u,  // global_load_dwordx2 v[2:3], v1, s[0:1]
                0xDC348100u, 0x04000001u,  // global_load_dwordx2 v[4:5], v1, s[0:1] offset:256
                0xDC348200u, 0x06000001u,  // global_load_dwordx2 v[6:7], v1, s[0:1] offset:512
                0xBF8C3F70u,                   // s_waitcnt vmcnt(0)
                0x7E100304u,                   // v_mov_b32 v8, v4
                0x7E120305u,                   // v_mov_b32 v9, v5
                0x7E140306u,                   // v_mov_b32 v10, v6
                0x7E160307u,                   // v_mov_b32 v11, v7
                0x7E1C0301u,                   // v_mov_b32 v14, v1
                0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
                0xBBFD0000u,                   // s_waitcnt_vscnt null, 0x0
                0xDD498000u, 0x0C02040Eu,  // global_atomic_add_x2 v[12:13], v14, v[4:5], s[2:3] glc
                0xBF8C3F70u,                   // s_waitcnt vmcnt(0)
                0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
                0x4A1C02FFu, 0x00000200u,  // v_add_nc_u32 v14, 0x200, v1
                0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
                0xBBFD0000u,                   // s_waitcnt_vscnt null, 0x0
                0xDD4D8000u, 0x0C02040Eu,  // global_atomic_sub_x2 v[12:13], v14, v[4:5], s[2:3] glc
                0xBF8C3F70u,                   // s_waitcnt vmcnt(0)
                0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
                0x4A1C02FFu, 0x00000400u,  // v_add_nc_u32 v14, 0x400, v1
                0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
                0xBBFD0000u,                   // s_waitcnt_vscnt null, 0x0
                0xDD598000u, 0x0C02040Eu,  // global_atomic_umin_x2 v[12:13], v14, v[4:5], s[2:3] glc
                0xBF8C3F70u,                   // s_waitcnt vmcnt(0)
                0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
                0x4A1C02FFu, 0x00000600u,  // v_add_nc_u32 v14, 0x600, v1
                0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
                0xBBFD0000u,                   // s_waitcnt_vscnt null, 0x0
                0xDD5D8000u, 0x0C02040Eu,  // global_atomic_smax_x2 v[12:13], v14, v[4:5], s[2:3] glc
                0xBF8C3F70u,                   // s_waitcnt vmcnt(0)
                0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
                0x4A1C02FFu, 0x00000800u,  // v_add_nc_u32 v14, 0x800, v1
                0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
                0xBBFD0000u,                   // s_waitcnt_vscnt null, 0x0
                0xDD6D8000u, 0x0C02040Eu,  // global_atomic_xor_x2 v[12:13], v14, v[4:5], s[2:3] glc
                0xBF8C3F70u,                   // s_waitcnt vmcnt(0)
                0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
                0x4A1C02FFu, 0x00000A00u,  // v_add_nc_u32 v14, 0xa00, v1
                0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
                0xBBFD0000u,                   // s_waitcnt_vscnt null, 0x0
                0xDD418000u, 0x0C02040Eu,  // global_atomic_swap_x2 v[12:13], v14, v[4:5], s[2:3] glc
                0xBF8C3F70u,                   // s_waitcnt vmcnt(0)
                0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
                0x4A1C02FFu, 0x00000C00u,  // v_add_nc_u32 v14, 0xc00, v1
                0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
                0xBBFD0000u,                   // s_waitcnt_vscnt null, 0x0
                0xDD458000u, 0x0C02080Eu,  // global_atomic_cmpswap_x2 v[12:13], v14, v[8:11], s[2:3] glc
                0xBF8C3F70u,                   // s_waitcnt vmcnt(0)
                0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
                0x4A1C02FFu, 0x00000E00u,  // v_add_nc_u32 v14, 0xe00, v1
                0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
                0xBBFD0000u,                   // s_waitcnt_vscnt null, 0x0
                0xDD718000u, 0x0C02040Eu,  // global_atomic_inc_x2 v[12:13], v14, v[4:5], s[2:3] glc
                0xBF8C3F70u,                   // s_waitcnt vmcnt(0)
                0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
                0x4A1C02FFu, 0x00001000u,  // v_add_nc_u32 v14, 0x1000, v1
                0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
                0xBBFD0000u,                   // s_waitcnt_vscnt null, 0x0
                0xDD758000u, 0x0C02040Eu,  // global_atomic_dec_x2 v[12:13], v14, v[4:5], s[2:3] glc
                0xBF8C3F70u,                   // s_waitcnt vmcnt(0)
                0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
                0x4A1C02FFu, 0x00001200u,  // v_add_nc_u32 v14, 0x1200, v1
                0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
                0xBBFD0000u,                   // s_waitcnt_vscnt null, 0x0
                0xDD7D8000u, 0x0C02040Eu,  // global_atomic_fmin_x2 v[12:13], v14, v[4:5], s[2:3] glc
                0xBF8C3F70u,                   // s_waitcnt vmcnt(0)
                0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
                0x4A1C02FFu, 0x00001400u,  // v_add_nc_u32 v14, 0x1400, v1
                0xDC748000u, 0x0002020Eu,  // global_store_dwordx2 v14, v[2:3], s[2:3]
                0xBBFD0000u,                   // s_waitcnt_vscnt null, 0x0
                0xDD818000u, 0x0C02040Eu,  // global_atomic_fmax_x2 v[12:13], v14, v[4:5], s[2:3] glc
                0xBF8C3F70u,                   // s_waitcnt vmcnt(0)
                0xDC748100u, 0x00020C0Eu,  // global_store_dwordx2 v14, v[12:13], s[2:3] offset:256
                0xBF810000u,                   // s_endpgm
            };
            ok &= compileAndValidateCase("global_atomic_x2", wide_code);
            CompileOptions native{};
            native.features.atomic_float32_min_max = true;
            native.features.atomic_float64_min_max = true;
            ok &= compileAndValidateCase("global_atomic_x2_native", wide_code, native);
            ok &= compileAndValidateCase("global_raw_address_bda_native", raw_code, native);
        }

        // 1. global_store_tid_param
        ok &= compileAndValidateCase("global_store_tid_param", {
            0x34020082u,             // v_lshlrev_b32_e32 v1, 2, v0
            0x4A040004u,             // v_add_nc_u32_e32  v2, s4, v0
            0xDC708000u, 0x00020201u, // global_store_dword v1, v2, s[2:3]
            0xBF810000u,             // s_endpgm
        });

        // 2. global_load_int_alu
        ok &= compileAndValidateCase("global_load_int_alu", {
            0x34020082u,             // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword v2, v1, s[0:1]
            0xDC308080u, 0x03000001u, // global_load_dword v3, v1, s[0:1] offset:128
            0xBF8C3F70u,             // s_waitcnt vmcnt(0)
            0x3A080702u,             // v_xor_b32_e32     v4, v2, v3
            0x4A080804u,             // v_add_nc_u32_e32  v4, s4, v4
            0xD5690005u, 0x00000B04u, // v_mul_lo_u32      v5, v4, s5
            0xDC708000u, 0x00020501u, // global_store_dword v1, v5, s[2:3]
            0xBF810000u,             // s_endpgm
        });

        // 3. fp32_fma_med3
        ok &= compileAndValidateCase("fp32_fma_med3", {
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
        });

        // 4. cmp_cndmask
        ok &= compileAndValidateCase("cmp_cndmask", {
            0x34020082u,             // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword v2, v1, s[0:1]
            0xBF8C3F70u,             // s_waitcnt vmcnt(0)
            0x7D820404u,             // v_cmp_lt_u32_e32  vcc_lo, s4, v2
            0x4A060405u,             // v_add_nc_u32_e32  v3, s5, v2
            0x3A080406u,             // v_xor_b32_e32     v4, s6, v2
            0x020A0704u,             // v_cndmask_b32_e32 v5, v4, v3, vcc_lo
            0xDC708000u, 0x00020501u, // global_store_dword v1, v5, s[2:3]
            0xBF810000u,             // s_endpgm
        });

        // 5. exec_mask_diverge
        ok &= compileAndValidateCase("exec_mask_diverge", {
            0x34020082u,             // v_lshlrev_b32_e32  v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword  v2, v1, s[0:1]
            0xBF8C3F70u,             // s_waitcnt vmcnt(0)
            0x7D880090u,             // v_cmp_gt_u32_e32   vcc_lo, 16, v0
            0xBE893C6Au,             // s_and_saveexec_b32 s9, vcc_lo
            0x4A060404u,             // v_add_nc_u32_e32   v3, s4, v2
            0x897E097Eu,             // s_xor_b32          exec_lo, exec_lo, s9
            0x3A060405u,             // v_xor_b32_e32      v3, s5, v2
            0xBEFE0309u,             // s_mov_b32          exec_lo, s9
            0xDC708000u, 0x00020301u, // global_store_dword v1, v3, s[2:3]
            0xBF810000u,             // s_endpgm
        });

        // 6. multi_workgroup_tgid
        ok &= compileAndValidateCase("multi_workgroup_tgid", {
            0x8F098508u,             // s_lshl_b32         s9, s8, 5
            0x4A020009u,             // v_add_nc_u32_e32   v1, s9, v0
            0x34040282u,             // v_lshlrev_b32_e32  v2, 2, v1
            0xDC308000u, 0x03000002u, // global_load_dword  v3, v2, s[0:1]
            0xBF8C3F70u,             // s_waitcnt vmcnt(0)
            0x4A080303u,             // v_add_nc_u32_e32   v4, v3, v1
            0x4A080804u,             // v_add_nc_u32_e32   v4, s4, v4
            0xDC708000u, 0x00020402u, // global_store_dword v2, v4, s[2:3]
            0xBF810000u,             // s_endpgm
        });

        // 7. Branching CFG + barrier (verifies structured OpLoopMerge + OpSwitch + OpControlBarrier)
        ok &= compileAndValidateCase("branch_cfg_barrier", {
            0x34020082u,             // v_lshlrev_b32_e32  v1, 2, v0
            0xBF068004u,             // s_cmp_eq_u32       s4, 0
            0xBF850002u,             // s_cbranch_scc1     +2 dwords (skip next 2 dwords)
            0x4A040005u,             // v_add_nc_u32_e32   v2, s5, v0
            0xBF820001u,             // s_branch           +1 dword (skip else)
            0x3A040006u,             // v_xor_b32_e32      v2, s6, v0
            0xBF8A0000u,             // s_barrier
            0xDC708000u, 0x00020201u, // global_store_dword v1, v2, s[2:3]
            0xBF810000u,             // s_endpgm
        });

        // 8. v_mul_legacy_f32 + v_mac_legacy_f32 + metadata no-ops (s_inst_prefetch, s_setreg_imm32_b32)
        ok &= compileAndValidateCase("mul_legacy_f32", {
            0xBFA00000u,             // s_inst_prefetch    0x0000
            0xBA800001u, 0x00000000u, // s_setreg_imm32_b32 hwreg(HW_REG_MODE), 0
            0x34020082u,             // v_lshlrev_b32_e32  v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword  v2, v1, s[0:1]
            0xDC308080u, 0x03000001u, // global_load_dword  v3, v1, s[0:1] offset:128
            0xBF8C3F70u,             // s_waitcnt          vmcnt(0)
            0x0E080702u,             // v_mul_legacy_f32   v4, v2, v3
            0x0C080604u,             // v_mac_legacy_f32   v4, s4, v3
            0xDC708000u, 0x00020401u, // global_store_dword v1, v4, s[2:3]
            0xBF810000u,             // s_endpgm
        });

        // 9. SDWA on VOP1, VOP2 (int & float), and VOPC + verify decoded fields
        {
            const std::vector<uint32_t> sdwa_code = {
                0x34020082u,             // v_lshlrev_b32_e32  v1, 2, v0
                0xDC308000u, 0x02000001u, // global_load_dword  v2, v1, s[0:1]
                0xBF8C3F70u,             // s_waitcnt          vmcnt(0)
                0x7E0602F9u, 0x00001102u, // v_mov_b32_sdwa     v3, v2 dst_sel:BYTE_1 dst_unused:PRESERVE src0_sel:BYTE_0
                0x4A0808F9u, 0x860A0C02u, // v_add_nc_u32_sdwa  v4, sext(v2), s4 dst_sel:WORD_0 dst_unused:SEXT src0_sel:BYTE_2 src1_sel:DWORD
                0x060A06F9u, 0x06366602u, // v_add_f32_sdwa     v5, -|v2|, v3 clamp mul:2 dst_sel:DWORD src0_sel:DWORD src1_sel:DWORD
                0x7D8208F9u, 0x04008902u, // v_cmp_lt_u32_sdwa  s9, v2, v4 src0_sel:BYTE_0 src1_sel:WORD_0
                0xDC708000u, 0x00020501u, // global_store_dword v1, v5, s[2:3]
                0xBF810000u,             // s_endpgm
            };
            std::string err;
            auto dec = ame::shader::gfx10::decodeProgram(sdwa_code, &err);
            if (!dec.has_value() || dec->size() < 7 ||
                !(*dec)[3].has_sdwa || (*dec)[3].sdwa_dst_sel != 1 || (*dec)[3].sdwa_dst_unused != 2 || (*dec)[3].sdwa_src0_sel != 0 ||
                !(*dec)[4].has_sdwa || (*dec)[4].sdwa_dst_sel != 4 || (*dec)[4].sdwa_dst_unused != 1 ||
                (*dec)[4].sdwa_src0_sel != 2 || !(*dec)[4].sdwa_src0_sext || (*dec)[4].sdwa_src1_sel != 6 ||
                (*dec)[4].src[1].type != ame::shader::gfx10::Operand::Kind::sgpr || (*dec)[4].src[1].reg != 4 ||
                !(*dec)[5].has_sdwa || !(*dec)[5].sdwa_src0_abs || !(*dec)[5].sdwa_src0_neg ||
                !(*dec)[5].sdwa_clamp || (*dec)[5].sdwa_omod != 1)
            {
                std::cerr << "[FAIL] sdwa_ops: SDWA decoded field mismatch\n";
                ok = false;
            }
            ok &= compileAndValidateCase("sdwa_ops", sdwa_code);
        }

        // 10. VOP3P packed 16-bit (FP16 & int16) + FP16/ubyte conversions + verify decoded fields
        {
            const std::vector<uint32_t> vop3p_code = {
                0x34020082u,             // v_lshlrev_b32_e32  v1, 2, v0
                0x7E042300u,             // v_cvt_f32_ubyte0   v2, v0
                0x7E062500u,             // v_cvt_f32_ubyte1   v3, v0
                0x5E080702u,             // v_cvt_pkrtz_f16_f32 v4, v2, v3
                0x7E0A1502u,             // v_cvt_f16_f32      v5, v2
                0x7E0C1705u,             // v_cvt_f32_f16      v6, v5
                0xD7110807u, 0x00020B04u, // v_pack_b32_f16     v7, v4, v5 op_sel:[1,0]
                0xCC0F8A08u, 0x30020F04u, // v_pk_add_f16       v8, v4, v7 op_sel:[1,0] op_sel_hi:[0,1] neg_lo:[1,0] neg_hi:[0,1] clamp
                0xCC0E4008u, 0x1C220F04u, // v_pk_fma_f16       v8, v4, v7, v8 op_sel_hi:[1,1,1]
                0xCC100009u, 0x0801E504u, // v_pk_mul_f16       v9, v4, 1.0 op_sel_hi:[1,0]
                0xCC110009u, 0x18021308u, // v_pk_min_f16       v9, v8, v9
                0xCC120009u, 0x18021308u, // v_pk_max_f16       v9, v8, v9
                0xCC0A000Au, 0x18020F04u, // v_pk_add_u16       v10, v4, v7
                0xCC03000Au, 0x18020F0Au, // v_pk_sub_i16       v10, v10, v7
                0xCC01000Au, 0x18020F0Au, // v_pk_mul_lo_u16    v10, v10, v7
                0xCC04000Au, 0x10021481u, // v_pk_lshlrev_b16   v10, 1, v10
                0xCC06000Au, 0x10021481u, // v_pk_ashrrev_i16   v10, 1, v10
                0x4A121509u,             // v_add_nc_u32_e32   v9, v9, v10
                0xDC708000u, 0x00020901u, // global_store_dword v1, v9, s[2:3]
                0xBF810000u,             // s_endpgm
            };
            std::string err;
            auto dec = ame::shader::gfx10::decodeProgram(vop3p_code, &err);
            if (!dec.has_value() || dec->size() < 10 ||
                (*dec)[7].vop3p_opsel != 1 || (*dec)[7].vop3p_opsel_hi != 2 ||
                (*dec)[7].vop3p_neg_lo != 1 || (*dec)[7].vop3p_neg_hi != 2 || !(*dec)[7].clamp ||
                (*dec)[8].vop3p_opsel != 0 || (*dec)[8].vop3p_opsel_hi != 7)
            {
                std::cerr << "[FAIL] vop3p_fp16: VOP3P decoded field mismatch\n";
                ok = false;
            }
            ok &= compileAndValidateCase("vop3p_fp16", vop3p_code);
        }

        // 11. DS (LDS) read/write/read2/write2/b64/atomic + s_barrier + verify decoded fields
        {
            const std::vector<uint32_t> ds_code = {
                0x34020082u,             // v_lshlrev_b32_e32  v1, 2, v0
                0xDC308000u, 0x02000001u, // global_load_dword  v2, v1, s[0:1]
                0xDC308080u, 0x03000001u, // global_load_dword  v3, v1, s[0:1] offset:128
                0xBF8C3F70u,             // s_waitcnt          vmcnt(0)
                0xD8340010u, 0x00000201u, // ds_write_b32       v1, v2 offset:16
                0xD8380804u, 0x00030201u, // ds_write2_b32      v1, v2, v3 offset0:4 offset1:8
                0xD9340040u, 0x00000201u, // ds_write_b64       v1, v[2:3] offset:64
                0xD8000000u, 0x00000201u, // ds_add_u32         v1, v2
                0xBF8A0000u,             // s_barrier
                0xD8D80010u, 0x04000001u, // ds_read_b32        v4, v1 offset:16
                0xD8DC0804u, 0x05000001u, // ds_read2_b32       v[5:6], v1 offset0:4 offset1:8
                0xD9D80040u, 0x07000001u, // ds_read_b64        v[7:8], v1 offset:64
                0xD8800000u, 0x09000401u, // ds_add_rtn_u32     v9, v1, v4
                0xBF8C007Fu,             // s_waitcnt          lgkmcnt(0)
                0x4A121305u,             // v_add_nc_u32_e32   v9, v5, v9
                0x4A121307u,             // v_add_nc_u32_e32   v9, v7, v9
                0xDC708000u, 0x00020901u, // global_store_dword v1, v9, s[2:3]
                0xBF810000u,             // s_endpgm
            };
            std::string err;
            auto dec = ame::shader::gfx10::decodeProgram(ds_code, &err);
            if (!dec.has_value() || dec->size() < 12 ||
                (*dec)[5].ds_offset0 != 4 || (*dec)[5].ds_offset1 != 8 || (*dec)[5].ds_gds ||
                (*dec)[5].vaddr != 1 || (*dec)[5].vdata != 2 || (*dec)[5].vdata1 != 3 ||
                (*dec)[10].vdst != 5)
            {
                std::cerr << "[FAIL] ds_lds_barrier: DS decoded field mismatch\n";
                ok = false;
            }
            CompileOptions lds_opts{};
            lds_opts.lds_bytes = 4096;
            ok &= compileAndValidateCase("ds_lds_barrier", ds_code, lds_opts);
        }

        // 12. Wave64 64-bit mask ops + v_mbcnt_lo_u32_b32 / v_mbcnt_hi_u32_b32
        {
            CompileOptions w64_opts{};
            w64_opts.workgroup_size = {64, 1, 1};
            w64_opts.wave32 = false;
            ok &= compileAndValidateCase("wave64_mbcnt_exec", {
                0xD7650002u, 0x000100C1u, // v_mbcnt_lo_u32_b32 v2, -1, 0
                0xD7660002u, 0x000204C1u, // v_mbcnt_hi_u32_b32 v2, -1, v2
                0x7D8204A0u,             // v_cmp_lt_u32_e32   vcc, 32, v2
                0xBE8A246Au,             // s_and_saveexec_b64 s[10:11], vcc
                0x4A040404u,             // v_add_nc_u32_e32   v2, s4, v2
                0x89FE0A7Eu,             // s_xor_b64          exec, exec, s[10:11]
                0x8A8C7E0Au,             // s_andn2_b64        s[12:13], s[10:11], exec
                0x858E0C0Au,             // s_cselect_b64      s[14:15], s[10:11], s[12:13]
                0xBEFE040Eu,             // s_mov_b64          exec, s[14:15]
                0x34020482u,             // v_lshlrev_b32_e32  v1, 2, v2
                0xDC708000u, 0x00020201u, // global_store_dword v1, v2, s[2:3]
                0xBF810000u,             // s_endpgm
            }, w64_opts);
        }

        // 13. SMEM s_load_dwordx4 + s_buffer_load_dword + verify decoded fields
        {
            const std::vector<uint32_t> smem_code = {
                0xF4080400u, 0xFA000000u, // s_load_dwordx4 s[16:19], s[0:1], 0x0
                0xBE8C0300u,              // s_mov_b32 s12, s0
                0x870DFF01u, 0x0000FFFFu, // s_and_b32 s13, s1, 0xffff
                0xBE8E03FFu, 0x00000100u, // s_mov_b32 s14, 0x100
                0xBE8F03FFu, 0x31014000u, // s_mov_b32 s15, 0x31014000
                0xF4200506u, 0x08000000u, // s_buffer_load_dword s20, s[12:15], s4
                0xF4200546u, 0xFA000040u, // s_buffer_load_dword s21, s[12:15], 0x40
                0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
                0x80161110u,              // s_add_u32 s22, s16, s17
                0x80161416u,              // s_add_u32 s22, s22, s20
                0x89161516u,              // s_xor_b32 s22, s22, s21
                0x34020082u,              // v_lshlrev_b32_e32 v1, 2, v0
                0x4A040016u,              // v_add_nc_u32_e32 v2, s22, v0
                0xDC708000u, 0x00020201u, // global_store_dword v1, v2, s[2:3]
                0xBF810000u,              // s_endpgm
            };
            std::string err;
            auto dec = ame::shader::gfx10::decodeProgram(smem_code, &err);
            if (!dec.has_value() || dec->size() < 7 ||
                (*dec)[0].sbase != 0 || (*dec)[0].sdata != 16 || (*dec)[0].soffset != 125 ||
                (*dec)[0].simm != 0 || (*dec)[0].data_dwords != 4 || !(*dec)[0].is_load ||
                (*dec)[5].sbase != 12 || (*dec)[5].sdata != 20 || (*dec)[5].soffset != 4 ||
                (*dec)[6].sbase != 12 || (*dec)[6].sdata != 21 || (*dec)[6].simm != 0x40)
            {
                std::cerr << "[FAIL] smem_loads: SMEM decoded field mismatch\n";
                ok = false;
            }
            ok &= compileAndValidateCase("smem_loads", smem_code);
        }

        // 14. MUBUF buffer_load_dword + v_readfirstlane_b32 + buffer_atomic_add + buffer_store_dword
        {
            const std::vector<uint32_t> mubuf_code = {
                0xBE8C0300u,              // s_mov_b32 s12, s0
                0x870DFF01u, 0x0000FFFFu, // s_and_b32 s13, s1, 0xffff
                0xBE8E03FFu, 0x00000100u, // s_mov_b32 s14, 0x100
                0xBE8F03FFu, 0x31014000u, // s_mov_b32 s15, 0x31014000
                0xBE900302u,              // s_mov_b32 s16, s2
                0x8711FF03u, 0x0000FFFFu, // s_and_b32 s17, s3, 0xffff
                0xBE9203FFu, 0x00000100u, // s_mov_b32 s18, 0x100
                0xBE9303FFu, 0x31014000u, // s_mov_b32 s19, 0x31014000
                0x34020082u,              // v_lshlrev_b32_e32 v1, 2, v0
                0xE0301000u, 0x80030201u, // buffer_load_dword v2, v1, s[12:15], 0 offen
                0xBF8C3F70u,              // s_waitcnt vmcnt(0)
                0x7E280502u,              // v_readfirstlane_b32 s20, v2
                0x4A060414u,              // v_add_nc_u32_e32 v3, s20, v2
                0xE0C85000u, 0x80040301u, // buffer_atomic_add v3, v1, s[16:19], 0 offen glc
                0xBF8C3F70u,              // s_waitcnt vmcnt(0)
                0xE0701080u, 0x80040301u, // buffer_store_dword v3, v1, s[16:19], 0 offen offset:128
                0xBF810000u,              // s_endpgm
            };
            std::string err;
            auto dec = ame::shader::gfx10::decodeProgram(mubuf_code, &err);
            if (!dec.has_value() || dec->size() < 16 ||
                !(*dec)[9].mubuf_offen || (*dec)[9].mubuf_idxen || (*dec)[9].mubuf_offset != 0 ||
                (*dec)[9].vaddr != 1 || (*dec)[9].vdata != 2 || (*dec)[9].srsrc != 12 ||
                (*dec)[9].soffset != 0x80 || !(*dec)[9].is_load ||
                !(*dec)[13].is_atomic || !(*dec)[13].glc || (*dec)[13].srsrc != 16 ||
                !(*dec)[15].is_store || (*dec)[15].mubuf_offset != 128 || (*dec)[15].srsrc != 16)
            {
                std::cerr << "[FAIL] mubuf_atomic_readfirstlane: MUBUF decoded field mismatch\n";
                ok = false;
            }
            ok &= compileAndValidateCase("mubuf_atomic_readfirstlane", mubuf_code);
        }

        // 15. MIMG image_load + image_store (2D storage image) + verify decoded fields
        {
            const std::vector<uint32_t> mimg_code = {
                0x7E080300u,              // v_mov_b32_e32 v4, v0
                0x7E0A0301u,              // v_mov_b32_e32 v5, v1
                0xF0001F08u, 0x00020004u, // image_load v[0:3], v[4:5], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
                0xBF8C3F70u,              // s_waitcnt vmcnt(0)
                0x060000F2u,              // v_add_f32_e32 v0, 1.0, v0
                0xF0201F08u, 0x00020004u, // image_store v[0:3], v[4:5], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
                0xBF810000u,              // s_endpgm
            };
            std::string err;
            auto dec = ame::shader::gfx10::decodeProgram(mimg_code, &err);
            if (!dec.has_value() || dec->size() < 6 ||
                (*dec)[2].mimg_dmask != 0xF || (*dec)[2].mimg_dim != 1 || !(*dec)[2].mimg_unrm ||
                (*dec)[2].mimg_a16 || (*dec)[2].vaddr != 4 || (*dec)[2].vdata != 0 ||
                (*dec)[2].srsrc != 8 || !(*dec)[2].is_load ||
                !(*dec)[5].is_store || (*dec)[5].mimg_dmask != 0xF || (*dec)[5].mimg_dim != 1)
            {
                std::cerr << "[FAIL] mimg_image_load_store: MIMG decoded field mismatch\n";
                ok = false;
            }
            CompileOptions img_opts{};
            img_opts.workgroup_size = {8, 8, 1};
            ok &= compileAndValidateCase("mimg_image_load_store", mimg_code, img_opts);
        }

        // 16. Cross-lane: DPP16/DPP8, ds_swizzle/bpermute/permute, v_permlane16/x16, readlane/writelane
        //     (same programs as the RDNA2 oracle cases; encodings via llvm-mc -mcpu=gfx1030).
        {
            const std::vector<uint32_t> dpp_code = {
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
            std::string err;
            auto dec = ame::shader::gfx10::decodeProgram(dpp_code, &err);
            // v_mov_b32_dpp v4, v2 row_shl:3 bound_ctrl:1 / v_mov_b32_dpp v10, v2 dpp8:[7,6,5,4,3,2,1,0]
            if (!dec.has_value() || dec->size() < 22 || !(*dec)[13].has_dpp16 || (*dec)[13].dpp_ctrl != 0x103u ||
                !(*dec)[13].dpp_bound_ctrl || !(*dec)[19].has_dpp8 || (*dec)[19].dpp8_sel != 0x053977u)
            {
                std::cerr << "[FAIL] dpp16_dpp8: DPP decoded field mismatch\n";
                ok = false;
            }
            ok &= compileAndValidateCase("dpp16_dpp8", dpp_code);

            const std::vector<uint32_t> lane_code = {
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
            ok &= compileAndValidateCase("lane_permute_wave32", lane_code);

            CompileOptions w64_lane_opts{};
            w64_lane_opts.wave32 = false;
            w64_lane_opts.workgroup_size = {64, 1, 1};
            const std::vector<uint32_t> lane64_code = {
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
            ok &= compileAndValidateCase("wave64_lane_and_mask_ops", lane64_code, w64_lane_opts);
        }

        // 17. MTBUF typed loads, MUBUF typed (inline V# format) + sub-dword loads/stores
        {
            const std::vector<uint32_t> mtbuf_code = {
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
            std::string err;
            auto dec = ame::shader::gfx10::decodeProgram(mtbuf_code, &err);
            if (!dec.has_value() || dec->size() < 9 || (*dec)[7].mtbuf_format != 56u || (*dec)[8].mtbuf_format != 57u)
            {
                std::cerr << "[FAIL] mtbuf_formats: MTBUF format field mismatch\n";
                ok = false;
            }
            ok &= compileAndValidateCase("mtbuf_formats", mtbuf_code);

            const std::vector<uint32_t> mubuf_typed_code = {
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
            ok &= compileAndValidateCase("mubuf_typed_subdword", mubuf_typed_code);
        }

        // 18. v_readfirstlane_b32 waterfall loop is recognized and collapsed
        {
            const std::vector<uint32_t> wf_code = {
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
            std::string err;
            auto dec = ame::shader::gfx10::decodeProgram(wf_code, &err);
            const auto plan = dec.has_value() ? ame::shader::analyzeResources(*dec) : ame::shader::ResourcePlan{};
            if (!dec.has_value() || plan.waterfall_readfirstlanes.size() != 1u ||
                !plan.isWaterfallReadfirstlane((*dec)[11].offset_bytes))
            {
                std::cerr << "[FAIL] readfirstlane_waterfall: waterfall head not recognized\n";
                ok = false;
            }
            // One block, s_and_saveexec / s_xor: the back edge is never taken under the identity lowering.
            if (dec.has_value() && (plan.single_trip_branches.size() != 1u ||
                                    plan.single_trip_branches[0] != (*dec)[19].offset_bytes))
            {
                std::cerr << "[FAIL] readfirstlane_waterfall: single-trip latch not found\n";
                ok = false;
            }
            ok &= compileAndValidateCase("readfirstlane_waterfall", wf_code);
        }

        // 19. MIMG sampling: sample_lz/_l/_c_lz, gather4_lz/_c_lz_o, implicit sample/_b, get_lod, get_resinfo,
        //     load_mip, D16 (sampled image + sampler, linear compute derivative group)
        {
            const std::vector<uint32_t> sample_code = {
                0x7E080D00u,                 // v_cvt_f32_u32_e32 v4, v0
                0x7E0A0D01u,                 // v_cvt_f32_u32_e32 v5, v1
                0x100808FFu, 0x3D000000u,    // v_mul_f32_e32 v4, 0x3d000000, v4
                0x100A0AFFu, 0x3D000000u,    // v_mul_f32_e32 v5, 0x3d000000, v5
                0x7E0C02F0u,                 // v_mov_b32_e32 v6, 0.5
                0xF09C0F08u, 0x00820804u,    // image_sample_lz v[8:11], v[4:5], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D
                0xF0900308u, 0x00820C04u,    // image_sample_l v[12:13], v[4:6], s[8:15], s[16:19] dmask:0x3 dim:SQ_RSRC_IMG_2D
                0xF0BC0108u, 0x00820E04u,    // image_sample_c_lz v14, v[4:6], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D
                0xF11C0208u, 0x00821004u,    // image_gather4_lz v[16:19], v[4:5], s[8:15], s[16:19] dmask:0x2 dim:SQ_RSRC_IMG_2D
                0x7E0E02FFu, 0x0000FF01u,    // v_mov_b32_e32 v7, 0xff01
                0xF17C0108u, 0x00821406u,    // image_gather4_c_lz_o v[20:23], v[6:9], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D
                0xF0800F08u, 0x00821804u,    // image_sample v[24:27], v[4:5], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D
                0xF0940F08u, 0x00821805u,    // image_sample_b v[24:27], v[5:7], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D
                0xF1800308u, 0x00821C04u,    // image_get_lod v[28:29], v[4:5], s[8:15], s[16:19] dmask:0x3 dim:SQ_RSRC_IMG_2D
                0xF0380F08u, 0x00021E00u,    // image_get_resinfo v[30:33], v0, s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D
                0xF0040308u, 0x00022200u,    // image_load_mip v[34:35], v[0:2], s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_2D
                0xF09C0F08u, 0x80822404u,    // image_sample_lz v[36:37], v[4:5], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D d16
                0xBF8C3F70u,                 // s_waitcnt vmcnt(0)
                0x06101908u,                 // v_add_f32_e32 v8, v8, v12
                0x06101D08u,                 // v_add_f32_e32 v8, v8, v14
                0x06102108u,                 // v_add_f32_e32 v8, v8, v16
                0x06102908u,                 // v_add_f32_e32 v8, v8, v20
                0x06103108u,                 // v_add_f32_e32 v8, v8, v24
                0x06103908u,                 // v_add_f32_e32 v8, v8, v28
                0x4A103D08u,                 // v_add_nc_u32_e32 v8, v8, v30
                0x4A104508u,                 // v_add_nc_u32_e32 v8, v8, v34
                0x4A104908u,                 // v_add_nc_u32_e32 v8, v8, v36
                0x34500082u,                 // v_lshlrev_b32_e32 v40, 2, v0
                0xDC708000u, 0x00020828u,    // global_store_dword v40, v8, s[2:3]
                0xBF810000u,                 // s_endpgm
            };
            CompileOptions img_opts{};
            img_opts.workgroup_size = {8, 8, 1};
            ok &= compileAndValidateCase("mimg_sample_gather_query", sample_code, img_opts);

            const std::vector<uint32_t> storage_code = {
                0x7E080300u,                 // v_mov_b32_e32 v4, v0
                0x7E0A0301u,                 // v_mov_b32_e32 v5, v1
                0xF0001F08u, 0x00020804u,    // image_load v[8:11], v[4:5], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
                0xBF8C3F70u,                 // s_waitcnt vmcnt(0)
                0x061010F2u,                 // v_add_f32_e32 v8, 1.0, v8
                0xF0201F08u, 0x00020804u,    // image_store v[8:11], v[4:5], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
                0x7E180281u,                 // v_mov_b32_e32 v12, 1
                0xF0443108u, 0x00020C04u,    // image_atomic_add v12, v[4:5], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm glc
                0x7E1A0287u,                 // v_mov_b32_e32 v13, 7
                0xF0403308u, 0x00020C04u,    // image_atomic_cmpswap v[12:13], v[4:5], s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm glc
                0xF05C1108u, 0x00020D04u,    // image_atomic_umax v13, v[4:5], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
                0xD76F000Eu, 0x04012101u,    // v_lshl_or_b32 v14, v1, 16, v0
                0xF0001308u, 0x4005100Eu,    // image_load v[16:17], v14, s[20:27] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm a16
                0xF0201308u, 0xC005100Eu,    // image_store v16, v14, s[20:27] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm a16 d16
                0xBF8C3F70u,                 // s_waitcnt vmcnt(0)
                0xBF810000u,                 // s_endpgm
            };
            std::string err;
            auto dec = ame::shader::gfx10::decodeProgram(storage_code, &err);
            const auto plan = dec.has_value() ? ame::shader::analyzeResources(*dec) : ame::shader::ResourcePlan{};
            const auto* atomic_info = (dec.has_value() && dec->size() > 7) ? plan.findInst((*dec)[7].offset_bytes) : nullptr;
            const auto* atomic_img = (atomic_info != nullptr) ? plan.findBinding(atomic_info->binding) : nullptr;
            if (atomic_img == nullptr || atomic_img->kind != ame::shader::ResourceKind::storage_image ||
                !atomic_img->atomic_image)
            {
                std::cerr << "[FAIL] mimg_storage_atomic_a16: atomic image binding not classified\n";
                ok = false;
            }
            // cmpswap with DMASK 0x3 is a 32-bit atomic (data and compare value), as add / umax with 0x1.
            if (std::any_of(plan.bindings.begin(), plan.bindings.end(), [](const auto& b) { return b.atomic64; }))
            {
                std::cerr << "[FAIL] mimg_storage_atomic_a16: 32-bit atomics declared 64-bit\n";
                ok = false;
            }
            ok &= compileAndValidateCase("mimg_storage_atomic_a16", storage_code, img_opts);

            const std::vector<uint32_t> cube_code = {
                0x7E020B00u,                 // v_cvt_f32_i32_e32 v1, v0
                0x080202FFu, 0x41800000u,    // v_sub_f32_e32 v1, 0x41800000, v1
                0x7E0402F0u,                 // v_mov_b32_e32 v2, 0.5
                0x7E0602F3u,                 // v_mov_b32_e32 v3, -1.0
                0xD5470004u, 0x040E0501u,    // v_cubema_f32 v4, v1, v2, v3
                0xD5AA0104u, 0x00000104u,    // v_rcp_f32_e64 v4, |v4|
                0xD5450005u, 0x040E0501u,    // v_cubesc_f32 v5, v1, v2, v3
                0xD5460006u, 0x040E0501u,    // v_cubetc_f32 v6, v1, v2, v3
                0xD5440007u, 0x040E0501u,    // v_cubeid_f32 v7, v1, v2, v3
                0x5A0A0905u, 0x3FC00000u,    // v_fmaak_f32 v5, v5, v4, 0x3fc00000
                0x5A0C0906u, 0x3FC00000u,    // v_fmaak_f32 v6, v6, v4, 0x3fc00000
                0xF09C0F18u, 0x00820805u,    // image_sample_lz v[8:11], v[5:7], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_CUBE
                0xBF8C3F70u,                 // s_waitcnt vmcnt(0)
                0xCC20400Cu, 0x0C2A1308u,    // v_fma_mix_f32 v12, v8, v9, v10 op_sel_hi:[1,0,1]
                0xCC21480Du, 0x1C2A1308u,    // v_fma_mixlo_f16 v13, v8, v9, v10 op_sel:[1,0,0] op_sel_hi:[1,1,1]
                0xD488006Au, 0x0001FF0Cu, 0x000003FFu, // v_cmp_class_f32_e64 vcc_lo, v12, 0x3ff
                0x0218190Du,                 // v_cndmask_b32_e32 v12, v13, v12, vcc_lo
                0x341C0082u,                 // v_lshlrev_b32_e32 v14, 2, v0
                0xDC708000u, 0x00020C0Eu,    // global_store_dword v14, v12, s[2:3]
                0xBF810000u,                 // s_endpgm
            };
            ok &= compileAndValidateCase("mimg_cube_fma_mix_cmp_class", cube_code);
        }

        // 19b. MIMG LOD clamp (MinLod), cube gradients, constant sample offsets, gather4_l / gather4_l_o / implicit
        //      gather4 / gather4_b_o (portable fallback and VK_AMD_texture_gather_bias_lod), integer dot products; a
        //      T# both sampled and stored.
        {
            const std::vector<uint32_t> lod_code = {
                0x7E080D00u,                                        // v_cvt_f32_u32_e32 v4, v0
                0x7E0A0D01u,                                        // v_cvt_f32_u32_e32 v5, v1
                0x100808FFu, 0x3D000000u,                           // v_mul_f32_e32 v4, 0x3d000000, v4
                0x100A0AFFu, 0x3D000000u,                           // v_mul_f32_e32 v5, 0x3d000000, v5
                0x7E0C02F0u,                                        // v_mov_b32_e32 v6, 0.5
                0x7E0E02F2u,                                        // v_mov_b32_e32 v7, 1.0
                0x7E0402FFu, 0x00003F3Fu,                           // v_mov_b32_e32 v2, 0x3f3f
                0xF08C0F0Cu, 0x00820806u, 0x04070607u, 0x00000705u, // image_sample_d_cl v[8:11], [v6, v7, v6, v7, v4, v5, v7], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D
                0xF088071Cu, 0x00850C06u, 0x04070607u, 0x00000705u, // image_sample_d v[12:14], [v6, v7, v6, v7, v4, v5, v7], s[20:27], s[16:19] dmask:0x7 dim:SQ_RSRC_IMG_CUBE
                0xF08C071Cu, 0x00850C06u, 0x04070607u, 0x00060705u, // image_sample_d_cl v[12:14], [v6, v7, v6, v7, v4, v5, v7, v6], s[20:27], s[16:19] dmask:0x7 dim:SQ_RSRC_IMG_CUBE
                0xF0840F0Au, 0x00821004u, 0x00000605u,              // image_sample_cl v[16:19], [v4, v5, v6], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D
                0xF0C00F0Au, 0x00821402u, 0x00000504u,              // image_sample_o v[20:23], [v2, v4, v5], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D
                0xF0DC0F0Au, 0x00821402u, 0x00000504u,              // image_sample_lz_o v[20:23], [v2, v4, v5], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D
                0xF110010Au, 0x00821804u, 0x00000705u,              // image_gather4_l v[24:27], [v4, v5, v7], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D
                0xF150020Au, 0x00821C02u, 0x00070504u,              // image_gather4_l_o v[28:31], [v2, v4, v5, v7], s[8:15], s[16:19] dmask:0x2 dim:SQ_RSRC_IMG_2D
                0xF100010Au, 0x00821804u, 0x00000005u,              // image_gather4 v[24:27], [v4, v5], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D
                0xF154040Au, 0x00821C02u, 0x00050406u,              // image_gather4_b_o v[28:31], [v2, v6, v4, v5], s[8:15], s[16:19] dmask:0x4 dim:SQ_RSRC_IMG_2D
                0xCC16C020u, 0x1C0A0300u,                           // v_dot4_i32_i8 v32, v0, v1, v2 clamp
                0x1A400101u,                                        // v_dot4c_i32_i8 v32, v1, v0
                0xBF810000u,                                        // s_endpgm
            };
            CompileOptions lod_opts{};
            lod_opts.workgroup_size = {8, 8, 1};
            ok &= compileAndValidateCase("mimg_cl_cube_grad_offset_gather_lod", lod_code, lod_opts);
            lod_opts.features.gather_bias_lod_amd = true;
            ok &= compileAndValidateCase("mimg_gather_lod_amd", lod_code, lod_opts);

            auto has_capability = [](const std::vector<uint32_t>& words, uint32_t cap) {
                for (size_t i = 5; i < words.size(); i += std::max<uint32_t>(1u, words[i] >> 16))
                {
                    if ((words[i] & 0xFFFFu) == spv::OpCapability && i + 1 < words.size() && words[i + 1] == cap)
                    {
                        return true;
                    }
                }
                return false;
            };
            std::string err;
            const auto amd = compileGfx10Compute(lod_code, lod_opts, &err);
            lod_opts.features = {};
            const auto portable = compileGfx10Compute(lod_code, lod_opts, &err);
            if (!amd || !portable || !has_capability(amd->words, spv::CapabilityImageGatherBiasLodAMD) ||
                has_capability(portable->words, spv::CapabilityImageGatherBiasLodAMD) ||
                !has_capability(portable->words, spv::CapabilityMinLod) ||
                !has_capability(portable->words, spv::CapabilityDotProductInput4x8BitPacked))
            {
                std::cerr << "[FAIL] mimg_gather_lod_capabilities: unexpected capability set\n";
                ok = false;
            }

            const std::vector<uint32_t> twin_code = {
                0x7E080D00u,                           // v_cvt_f32_u32_e32 v4, v0
                0x7E0A0D01u,                           // v_cvt_f32_u32_e32 v5, v1
                0xF09C0F0Au, 0x00820804u, 0x00000005u, // image_sample_lz v[8:11], [v4, v5], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D
                0xF0041F0Au, 0x00020C00u, 0x00000001u, // image_load_mip v[12:15], [v0, v1, v0], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
                0xBF8C3F70u,                           // s_waitcnt vmcnt(0)
                0xF0201F0Au, 0x00020800u, 0x00000001u, // image_store v[8:11], [v0, v1], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
                0xBF810000u,                           // s_endpgm
            };
            auto dec = ame::shader::gfx10::decodeProgram(twin_code, &err);
            bool twin_ok = dec.has_value() && dec->size() == 7;
            if (twin_ok)
            {
                const auto plan = ame::shader::analyzeResources(*dec);
                const auto* sample = plan.findInst((*dec)[2].offset_bytes);
                const auto* mip = plan.findInst((*dec)[3].offset_bytes);
                const auto* store = plan.findInst((*dec)[5].offset_bytes);
                const auto* sampled = sample ? plan.findBinding(sample->binding) : nullptr;
                const auto* storage = store ? plan.findBinding(store->binding) : nullptr;
                twin_ok = sampled && storage && mip && mip->binding == sample->binding &&
                          sampled->kind == ame::shader::ResourceKind::sampled_image &&
                          storage->kind == ame::shader::ResourceKind::storage_image &&
                          sampled->binding != storage->binding && sampled->is_fallback == storage->is_fallback &&
                          sampled->user_data_dword == storage->user_data_dword &&
                          sampled->table_offset_bytes == storage->table_offset_bytes;
            }
            if (!twin_ok)
            {
                std::cerr << "[FAIL] mimg_sampled_storage_twin: sampled twin of a stored T# not created\n";
                ok = false;
            }
            ok &= compileAndValidateCase("mimg_sampled_storage_twin", twin_code, lod_opts);
        }

        // 20. Xbox root-table mode: bindless T# array indexed from a waterfall (NonUniform), runtime-format
        //     typed buffers lowered to texel buffers (incl. D16).
        {
            const std::vector<uint32_t> bindless_code = {
                0x3602008Fu,                 // v_and_b32_e32 v1, 15, v0
                0x7E0C0D00u,                 // v_cvt_f32_u32_e32 v6, v0
                0x7E0E02F0u,                 // v_mov_b32_e32 v7, 0.5
                0xBE94037Eu,                 // s_mov_b32 s20, exec_lo
                0xF4080400u, 0xFA000000u,    // s_load_dwordx4 s[16:19], s[0:1], 0x0
                0xF4080600u, 0xFA000020u,    // s_load_dwordx4 s[24:27], s[0:1], 0x20
                0xF4080700u, 0xFA000030u,    // s_load_dwordx4 s[28:31], s[0:1], 0x30
                0x7E080501u,                 // v_readfirstlane_b32 s4, v1
                0x7D840204u,                 // v_cmp_eq_u32_e32 vcc_lo, s4, v1
                0xBE853C6Au,                 // s_and_saveexec_b32 s5, vcc_lo
                0x8F068504u,                 // s_lshl_b32 s6, s4, 5
                0xF40C0200u, 0x0C000040u,    // s_load_dwordx8 s[8:15], s[0:1], s6 offset:0x40
                0xBF8CC07Fu,                 // s_waitcnt lgkmcnt(0)
                0xF09C0F08u, 0x00820206u,    // image_sample_lz v[2:5], v[6:7], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D
                0xBF8C3F70u,                 // s_waitcnt vmcnt(0)
                0x897E057Eu,                 // s_xor_b32 exec_lo, exec_lo, s5
                0xBF89FFF4u,                 // s_cbranch_execnz -12 (back to v_readfirstlane_b32)
                0xBEFE0314u,                 // s_mov_b32 exec_lo, s20
                0xE0002000u, 0x80060801u,    // buffer_load_format_x v8, v1, s[24:27], 0 idxen
                0xBF8C3F70u,                 // s_waitcnt vmcnt(0)
                0x06041102u,                 // v_add_f32_e32 v2, v2, v8
                0xE01C2000u, 0x80070201u,    // buffer_store_format_xyzw v[2:5], v1, s[28:31], 0 idxen
                0xE20C2000u, 0x80060A01u,    // buffer_load_format_d16_xyzw v[10:11], v1, s[24:27], 0 idxen
                0xBF8C3F70u,                 // s_waitcnt vmcnt(0)
                0xE21C2000u, 0x80070A01u,    // buffer_store_format_d16_xyzw v[10:11], v1, s[28:31], 0 idxen
                0xBF810000u,                 // s_endpgm
            };
            std::string err;
            auto dec = ame::shader::gfx10::decodeProgram(bindless_code, &err);
            std::vector<ame::shader::RootLayoutEntry> root(1);
            root[0].root_type = 3u;
            root[0].first_user_data_dword = 0u;
            bool case_ok = dec.has_value();
            if (case_ok)
            {
                const auto plan = ame::shader::analyzeResources(*dec, root);
                const auto* sample_info = plan.findInst((*dec)[13].offset_bytes);
                const auto* tbuf_info = plan.findInst((*dec)[18].offset_bytes);
                const auto* img = (sample_info != nullptr) ? plan.findBinding(sample_info->binding) : nullptr;
                const auto* tbuf = (tbuf_info != nullptr) ? plan.findBinding(tbuf_info->binding) : nullptr;
                if (img == nullptr || !img->is_array || img->array_stride_bytes != 32u || img->table_offset_bytes != 0x40u ||
                    !sample_info->indexed || !sample_info->index_non_uniform || !sample_info->has_sampler ||
                    tbuf == nullptr || tbuf->kind != ame::shader::ResourceKind::uniform_texel_buffer)
                {
                    std::cerr << "[FAIL] bindless_waterfall_texel: resource plan mismatch\n";
                    case_ok = false;
                }
                auto lifted = ame::shader::ir::liftProgram(*dec, &err);
                CompileOptions opts{};
                opts.user_sgprs = 2u;
                auto words = lifted.has_value() ? ame::shader::emitSpirv(*lifted, opts, &err, &plan) : std::nullopt;
                if (!words.has_value())
                {
                    std::cerr << "[FAIL] bindless_waterfall_texel (compile): " << err << "\n";
                    case_ok = false;
                }
                else if (!validateSpirvWithTool(*words, "bindless_waterfall_texel"))
                {
                    case_ok = false;
                }
                // Without texel buffers (NVIDIA): storage buffers with the V# words in the typed buffer table.
                auto lowered = plan;
                ame::shader::lowerTypedBuffersToStorage(lowered);
                const auto* ltbuf = tbuf != nullptr ? lowered.findBinding(tbuf->binding) : nullptr;
                const auto* table = lowered.typedBufferTable();
                if (ltbuf == nullptr || ltbuf->kind != ame::shader::ResourceKind::ssbo_ro ||
                    ltbuf->typed_table_slot == UINT32_MAX || table == nullptr || lowered.typedTableEntries() != 2u)
                {
                    std::cerr << "[FAIL] bindless_waterfall_texel: typed buffer lowering mismatch\n";
                    case_ok = false;
                }
                opts.features.texel_buffers = false;
                words = lifted.has_value() ? ame::shader::emitSpirv(*lifted, opts, &err, &plan) : std::nullopt;
                if (!words.has_value())
                {
                    std::cerr << "[FAIL] bindless_waterfall_texel (storage buffers): " << err << "\n";
                    case_ok = false;
                }
                else if (!validateSpirvWithTool(*words, "bindless_waterfall_texel_storage"))
                {
                    case_ok = false;
                }
            }
            if (case_ok)
            {
                std::cout << "[PASS] bindless_waterfall_texel (NonUniform T# array + texel buffers, and as storage "
                             "buffers, spirv-val clean)\n";
            }
            ok &= case_ok;
        }

        // 21. s_getpc_b64-relative constant table (data words after s_endpgm)
        {
            const std::vector<uint32_t> getpc_code = {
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
            ok &= compileAndValidateCase("getpc_constant_table", getpc_code);

            // Only the code from the table address (PC 4 + 52 = word 14) on is embedded: RADV's compile time grows
            // quadratically with the initializer length.
            std::string err;
            const auto decoded = ame::shader::gfx10::decodeProgram(getpc_code, &err);
            const auto lifted = decoded ? ame::shader::ir::liftProgram(*decoded, &err) : std::nullopt;
            const auto compiled = compileGfx10Compute(getpc_code, {}, &err);
            std::vector<uint32_t> table;
            if (compiled)
            {
                const auto& words = compiled->words;
                std::vector<std::optional<uint32_t>> constants(words.size() > 3 ? words[3] : 0u);
                std::vector<uint32_t> array_types;
                for (size_t i = 5; i < words.size();)
                {
                    const uint32_t wc = words[i] >> 16;
                    const uint32_t op = words[i] & 0xFFFFu;
                    if (wc == 0 || i + wc > words.size())
                    {
                        break;
                    }
                    if (op == spv::OpConstant && wc == 4 && words[i + 2] < constants.size())
                    {
                        constants[words[i + 2]] = words[i + 3];
                    }
                    if (op == spv::OpTypeArray && wc == 4)
                    {
                        array_types.push_back(words[i + 1]);
                    }
                    if (op == spv::OpConstantComposite &&
                        std::find(array_types.begin(), array_types.end(), words[i + 1]) != array_types.end())
                    {
                        table.clear();
                        for (uint32_t k = 3; k < wc; ++k)
                        {
                            const uint32_t id = words[i + k];
                            table.push_back(id < constants.size() && constants[id] ? *constants[id] : 0u);
                        }
                    }
                    i += wc;
                }
            }
            const std::vector<uint32_t> expected_table(getpc_code.end() - 4, getpc_code.end());
            if (!lifted || lifted->code_min_word != 14u || table != expected_table)
            {
                std::cerr << "[FAIL] getpc_table_window: expected the 4 table words from code word 14, got "
                          << table.size() << " words (code_min_word " << (lifted ? lifted->code_min_word : 0u) << ")\n";
                ok = false;
            }
            else
            {
                std::cout << "[PASS] getpc_table_window (code words 14..17 embedded)\n";
            }
        }

        // 22. Real GTA 6 Xbox compute shaders (if present in scratch/)
        {
            const char* real_dxbc_names[] = {
                "real_cs_mubuf_0.dxbc",
                "real_cs_mubuf_1.dxbc",
                "real_cs_mubuf_2.dxbc",
            };
            for (const char* fname : real_dxbc_names)
            {
                std::filesystem::path p = std::filesystem::path("scratch") / fname;
                if (!std::filesystem::exists(p))
                {
                    p = std::filesystem::path("..") / "scratch" / fname;
                }
                if (!std::filesystem::exists(p))
                {
                    continue;
                }
                std::ifstream ifs(p, std::ios::binary | std::ios::ate);
                if (!ifs)
                {
                    std::cerr << "[FAIL] " << fname << ": could not open file\n";
                    ok = false;
                    continue;
                }
                const auto fsz = ifs.tellg();
                ifs.seekg(0, std::ios::beg);
                std::vector<uint8_t> bytes(static_cast<size_t>(fsz));
                ifs.read(reinterpret_cast<char*>(bytes.data()), fsz);

                std::string err;
                auto container = DxbcContainer::parse(bytes, &err);
                if (!container.has_value())
                {
                    std::cerr << "[FAIL] " << fname << " (dxbc parse): " << err << "\n";
                    ok = false;
                    continue;
                }
                auto progs = ame::shader::extractXboxPrograms(*container, &err);
                if (!progs.has_value() || progs->empty())
                {
                    std::cerr << "[FAIL] " << fname << " (extract): " << err << "\n";
                    ok = false;
                    continue;
                }
                auto compiled = ame::shader::compileXboxProgram((*progs)[0], &err);
                if (!compiled.has_value())
                {
                    std::cerr << "[FAIL] " << fname << " (compile_xbox_program): " << err << "\n";
                    ok = false;
                    continue;
                }
                if (!validateSpirvWithTool(compiled->words, fname))
                {
                    ok = false;
                    continue;
                }
                std::cout << "[PASS] " << fname << " (" << compiled->words.size()
                          << " SPIR-V words, spirv-val clean)\n";
            }
        }

        return ok;
    }
    // Graphics stages (compileGraphicsStage). Programs are hand-encoded GFX10.3 words with the FSSM metadata
    // the corpus carries. Modules are checked with spirv-val (vulkan1.3) and for the lowering decorations.
    namespace gfx_enc
    {
        constexpr uint32_t kEndpgm = 0xBF810000u;
        constexpr uint32_t kNop = 0xBF800000u;

        constexpr uint32_t exp(uint32_t target, uint32_t en, bool done, bool vm = false, bool compr = false)
        {
            return 0xF8000000u | (vm ? 1u << 12 : 0u) | (done ? 1u << 11 : 0u) | (compr ? 1u << 10 : 0u) | (target << 4) |
                   en;
        }

        constexpr uint32_t vsrc(uint32_t a, uint32_t b = 0, uint32_t c = 0, uint32_t d = 0)
        {
            return a | (b << 8) | (c << 16) | (d << 24);
        }

        // VINTRP: op 0 = p1, 1 = p2, 2 = mov (src = 2 selects P0).
        constexpr uint32_t interp(uint32_t op, uint32_t vdst, uint32_t vsrc_reg, uint32_t attr, uint32_t chan)
        {
            return 0xC8000000u | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc_reg;
        }

        // VOP1 with a VGPR or inline source code.
        constexpr uint32_t vop1(uint32_t op, uint32_t vdst, uint32_t src)
        {
            return 0x7E000000u | (vdst << 17) | (op << 9) | src;
        }
        constexpr uint32_t kVgprSrc = 0x100u;
        constexpr uint32_t kOneF = 0xF2u;
    } // namespace gfx_enc

    std::optional<ame::shader::CompiledGraphicsStage> compileGfxCase(
        const ame::shader::NativeProgram& prog, std::string_view name,
        const ame::shader::GraphicsCompileOptions& options = {})
    {
        std::string err;
        auto compiled = ame::shader::compileGraphicsStage(prog, options, &err);
        if (!compiled)
        {
            std::cerr << "[FAIL] " << name << " (compile): " << err << "\n";
            return std::nullopt;
        }
        if (!validateSpirvWithTool(compiled->spirv, name, "vulkan1.3"))
        {
            std::cerr << ame::shader::disassembleSpirv(compiled->spirv) << "\n";
            return std::nullopt;
        }
        return compiled;
    }

    bool expectText(const ame::shader::CompiledGraphicsStage& c, std::string_view name,
                     std::initializer_list<std::string_view> needles)
    {
        const std::string text = ame::shader::disassembleSpirv(c.spirv);
        for (const auto needle : needles)
        {
            if (text.find(needle) == std::string::npos)
            {
                std::cerr << "[FAIL] " << name << ": SPIR-V lacks '" << needle << "'\n" << text << "\n";
                return false;
            }
        }
        return true;
    }

    ame::shader::SignatureElement sig(std::string name, uint32_t reg, uint32_t sv = 0, uint32_t type = 3,
                                       uint8_t mask = 0xF)
    {
        ame::shader::SignatureElement e{};
        e.semantic_name = std::move(name);
        e.register_index = reg;
        e.system_value = sv;
        e.component_type = type;
        e.mask = mask;
        return e;
    }

    bool testGraphicsStages()
    {
        using namespace gfx_enc;
        using ame::shader::HwStage;
        using ame::shader::NativeProgram;
        bool ok = true;

        // 1. Hardware VS: v0 = vertex id, fetch-shader call fills v4..v7 from POSITION, exports pos0 and an f16-packed
        //    parameter (two locations).
        {
            NativeProgram p{};
            p.stage = HwStage::vs;
            p.wave32 = false;
            p.graphics.d3d_shader_kind = 1;
            p.graphics.vs_inputs = {{6, 0, 0xF, 4, 3}};
            p.graphics.outputs = {{6, 1, 0, 1, 0, 3}};
            p.graphics.input_signature = {sig("POSITION", 0)};
            p.graphics.output_signature = {sig("SV_Position", 0, 1), sig("TEXCOORD", 1)};
            p.code = {
                0xBE822104u,                          // s_swappc_b64 s[2:3], s[4:5]  (fetch shader)
                vop1(6, 1, kVgprSrc + 0),             // v_cvt_f32_u32 v1, v0
                exp(12, 0xF, true), vsrc(4, 5, 6, 7), // exp pos0 v4, v5, v6, v7 done
                exp(32, 0x3, false), vsrc(1, 1),      // exp param0 v1, v1, off, off
                kEndpgm,
            };
            if (auto c = compileGfxCase(p, "gfx_vs_fetch_pos_param"))
            {
                const bool good = expectText(*c, "gfx_vs_fetch_pos_param",
                                              {"OpEntryPoint Vertex", "BuiltIn Position", "BuiltIn VertexIndex",
                                               "OpDecorate %in_attr0 Location 0", "OpDecorate %param0 Location 0",
                                               "OpDecorate %param0_hi Location 1"}) &&
                                  c->interface.outputs.size() == 2 && c->interface.outputs[1].high_half &&
                                  c->interface.inputs.size() == 1 && c->interface.inputs[0].semantics.size() == 1 &&
                                  c->interface.inputs[0].semantics[0].name == "POSITION";
                if (!good) std::cerr << "[FAIL] gfx_vs_fetch_pos_param: interface\n";
                else std::cout << "[PASS] gfx_vs_fetch_pos_param\n";
                ok &= good;
            }
            else
            {
                ok = false;
            }
        }

        // 2. PS: perspective-center, linear-centroid and flat attributes, FragCoord, MRT0 through the 32_ABGR
        //    export patch (the code carries placeholders where the driver patches the colour export).
        {
            NativeProgram p{};
            p.stage = HwStage::ps;
            p.wave32 = false;
            p.graphics.d3d_shader_kind = 0;
            p.graphics.spi_ps_input_addr = 0x342; // PERSP_CENTER, LINEAR_CENTROID, POS_X, POS_Y
            p.graphics.cb_shader_mask = 0xF;
            p.graphics.ps_inputs = {{6, 1, 1, 0, 0, 0, 0, 2}, {6, 2, 1, 1, 0, 0, 1, 2}, {6, 3, 1, 2, 0, 0, 2, 1}};
            p.graphics.input_signature = {sig("SV_Position", 0, 1), sig("A", 1), sig("B", 2), sig("C", 3)};
            p.graphics.export_patch_dwords = 2;
            p.graphics.mrt_patches[0].offset_dwords = 5;
            p.graphics.mrt_patches[0].variants[ame::shader::kPsExportVariant32Abgr] = {
                exp(0, 0xF, true, true), vsrc(6, 7, 8, 4)};
            p.code = {
                interp(0, 6, 0, 0, 0), // v_interp_p1_f32 v6, v0, attr0.x
                interp(1, 6, 1, 0, 0), // v_interp_p2_f32 v6, v1, attr0.x
                interp(0, 7, 2, 1, 0), // v_interp_p1_f32 v7, v2, attr1.x
                interp(1, 7, 3, 1, 0), // v_interp_p2_f32 v7, v3, attr1.x
                interp(2, 8, 2, 2, 0), // v_interp_mov_f32 v8, p0, attr2.x
                kNop, kNop,            // MRT0 export patch site
                kEndpgm,
            };
            if (auto c = compileGfxCase(p, "gfx_ps_interp_mrt"))
            {
                const bool good =
                    expectText(*c, "gfx_ps_interp_mrt",
                                {"OpEntryPoint Fragment", "OriginUpperLeft", "OpDecorate %attr1 NoPerspective",
                                 "OpDecorate %attr1 Centroid", "OpDecorate %attr2 Flat", "BuiltIn FragCoord",
                                 "OpDecorate %out_mrt0 Location 0", "OpKill"}) &&
                    c->interface.render_targets.size() == 1 && c->interface.inputs.size() == 3 &&
                    c->interface.inputs[1].mode == ame::shader::InterpMode::linear &&
                    c->interface.inputs[1].sampling == ame::shader::InterpLocation::centroid;
                if (!good) std::cerr << "[FAIL] gfx_ps_interp_mrt: interface\n";
                else std::cout << "[PASS] gfx_ps_interp_mrt\n";
                ok &= good;
            }
            else
            {
                ok = false;
            }
            // The same PS into an A8_UNORM target (a one-channel attachment): the exported alpha is stored to the
            // first component (and kept in .a); the colour components are not written.
            ame::shader::GraphicsCompileOptions alpha_only{};
            alpha_only.render_target_alpha_only = 1;
            if (auto c = compileGfxCase(p, "gfx_ps_mrt_alpha_only", alpha_only))
            {
                const std::string text = ame::shader::disassembleSpirv(c->spirv);
                size_t stores = 0;
                const std::string_view chain = "OpAccessChain %_ptr_Output_float %out_mrt0 ";
                for (size_t at = text.find(chain); at != std::string::npos; at = text.find(chain, at + 1))
                {
                    ++stores;
                }
                const bool good = stores == 2;
                if (!good) std::cerr << "[FAIL] gfx_ps_mrt_alpha_only: " << stores << " MRT0 component writes, want 2\n";
                else std::cout << "[PASS] gfx_ps_mrt_alpha_only\n";
                ok &= good;
            }
            else
            {
                ok = false;
            }
        }

        // 3. PS: depth export, plus a barycentric read outside v_interp_* (forces the per-vertex fallback).
        {
            NativeProgram p{};
            p.stage = HwStage::ps;
            p.graphics.d3d_shader_kind = 0;
            p.graphics.spi_ps_input_addr = 0x2; // PERSP_CENTER
            p.graphics.db_shader_control = 0x1; // Z_EXPORT_ENABLE
            p.graphics.ps_inputs = {{6, 1, 1, 0, 0, 0, 0, 2}};
            p.graphics.input_signature = {sig("A", 1)};
            p.code = {
                vop1(1, 9, kVgprSrc + 0), // v_mov_b32 v9, v0 (custom use of the I barycentric)
                interp(0, 6, 0, 0, 0),    // v_interp_p1_f32 v6, v0, attr0.x
                interp(1, 6, 1, 0, 0),    // v_interp_p2_f32 v6, v1, attr0.x
                exp(8, 0x1, true, true), vsrc(6), // exp mrtz v6 done vm
                kEndpgm,
            };
            if (auto c = compileGfxCase(p, "gfx_ps_depth_bary_fallback"))
            {
                const bool good = expectText(*c, "gfx_ps_depth_bary_fallback",
                                              {"DepthReplacing", "BuiltIn FragDepth", "BuiltIn BaryCoordKHR",
                                               "OpDecorate %attr0 PerVertexKHR"}) &&
                                  c->interface.writes_depth;
                if (!good) std::cerr << "[FAIL] gfx_ps_depth_bary_fallback: interface\n";
                else std::cout << "[PASS] gfx_ps_depth_bary_fallback\n";
                ok &= good;
            }
            else
            {
                ok = false;
            }
        }

        // 4. NGG mesh shader (D3D12 MS): GS_ALLOC_REQ, one primitive and one vertex per thread.
        {
            NativeProgram p{};
            p.stage = HwStage::ms;
            p.wave32 = false;
            p.graphics.d3d_shader_kind = 13;
            p.graphics.mesh_group_lanes = 128;
            p.graphics.mesh_max_vertices = 128;
            p.graphics.mesh_max_primitives = 128;
            p.graphics.mesh_output_topology = 2;
            p.graphics.outputs = {{6, 0, 0, 0, 0, 0}};
            p.graphics.output_signature = {sig("TEXCOORD", 0), sig("SV_Position", 1, 1)};
            p.code = {
                0xBEFC03FFu, 0x00001003u,            // s_mov_b32 m0, 0x1003 (3 vertices, 1 primitive)
                0xBF900009u,                         // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
                vop1(1, 1, 0xFFu), 0x00200400u,      // v_mov_b32 v1, (v2 = 2, v1 = 1, v0 = 0)
                vop1(1, 2, kOneF),                   // v_mov_b32 v2, 1.0
                exp(20, 0x1, true), vsrc(1),         // exp prim v1 done
                exp(12, 0xF, true), vsrc(2, 2, 2, 2), // exp pos0 v2, v2, v2, v2 done
                exp(32, 0xF, false), vsrc(2, 2, 2, 2), // exp param0
                kEndpgm,
            };
            if (auto c = compileGfxCase(p, "gfx_ngg_mesh"))
            {
                const std::string text = ame::shader::disassembleSpirv(c->spirv);
                std::vector<std::string> prim_ptrs;
                size_t prim_stores = 0;
                for (size_t pos = 0; pos < text.size();)
                {
                    const size_t eol = text.find('\n', pos);
                    const std::string_view line(text.data() + pos,
                                                (eol == std::string::npos ? text.size() : eol) - pos);
                    if (line.find("OpAccessChain ") != std::string_view::npos &&
                        line.find("%gl_PrimitiveTriangleIndicesEXT") != std::string_view::npos)
                    {
                        const size_t pct = line.find('%');
                        const size_t eq = line.find(" =");
                        if (pct != std::string_view::npos && eq != std::string_view::npos && eq > pct)
                        {
                            prim_ptrs.emplace_back(line.substr(pct, eq - pct));
                        }
                    }
                    else if (const size_t st = line.find("OpStore "); st != std::string_view::npos)
                    {
                        for (const auto& ptr : prim_ptrs)
                        {
                            if (line.find(ptr + " ", st) != std::string_view::npos)
                            {
                                ++prim_stores;
                            }
                        }
                    }
                    if (eol == std::string::npos) break;
                    pos = eol + 1;
                }
                const bool good = expectText(*c, "gfx_ngg_mesh",
                                              {"OpEntryPoint MeshEXT", "OutputTrianglesEXT", "OpSetMeshOutputsEXT",
                                               "BuiltIn PrimitiveTriangleIndicesEXT", "BuiltIn CullPrimitiveEXT",
                                               "OpDecorate %param0 Location 0"}) &&
                                  (c->interface.required_features & ame::shader::graphics_feature::mesh_shader) != 0u &&
                                  c->interface.mesh_max_primitives == 128 &&
                                  prim_stores >= 2u; // prolog zero-init + explicit exp prim
                if (!good) std::cerr << "[FAIL] gfx_ngg_mesh: interface (prim_stores=" << prim_stores << ")\n";
                else std::cout << "[PASS] gfx_ngg_mesh\n";
                ok &= good;
            }
            else
            {
                ok = false;
            }
        }

        // 5. NGG zero-output epilogue: the s_barrier right after GS_ALLOC_REQ is dropped (wave-divergent on the
        //    console; it desynchronizes the driver's mesh output barrier), a later one stays.
        {
            NativeProgram p{};
            p.stage = HwStage::ms;
            p.wave32 = false;
            p.graphics.d3d_shader_kind = 13;
            p.graphics.mesh_group_lanes = 128;
            p.graphics.mesh_max_vertices = 128;
            p.graphics.mesh_max_primitives = 128;
            p.graphics.mesh_output_topology = 2;
            p.graphics.outputs = {{6, 0, 0, 0, 0, 0}};
            p.graphics.output_signature = {sig("TEXCOORD", 0), sig("SV_Position", 1, 1)};
            p.code = {
                0xBEFC03FFu, 0x00001003u,            // s_mov_b32 m0, 0x1003
                0xBF900009u,                         // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
                0xBF8C0000u,                         // s_waitcnt 0
                0xBF8A0000u,                         // s_barrier (dropped)
                vop1(1, 1, 0xFFu), 0x00200400u,      // v_mov_b32 v1, (v2 = 2, v1 = 1, v0 = 0)
                vop1(1, 2, kOneF),                   // v_mov_b32 v2, 1.0
                0xBF8A0000u,                         // s_barrier (kept)
                exp(20, 0x1, true), vsrc(1),         // exp prim v1 done
                exp(12, 0xF, true), vsrc(2, 2, 2, 2), // exp pos0 v2, v2, v2, v2 done
                kEndpgm,
            };
            if (auto c = compileGfxCase(p, "gfx_ngg_alloc_barrier"))
            {
                const std::string text = ame::shader::disassembleSpirv(c->spirv);
                size_t barriers = 0;
                for (size_t at = text.find("OpControlBarrier"); at != std::string::npos;
                     at = text.find("OpControlBarrier", at + 1))
                {
                    ++barriers;
                }
                const bool good = barriers == 1;
                if (!good) std::cerr << "[FAIL] gfx_ngg_alloc_barrier: " << barriers << " barriers\n" << text << "\n";
                else std::cout << "[PASS] gfx_ngg_alloc_barrier\n";
                ok &= good;
            }
            else
            {
                ok = false;
            }
        }

        // 6. Legacy ES (merged ES+GS wave, first half): EXEC prologue, vertex id in v5, ds_write2_b64 of an 8-dword
        //    item, and the s_setpc_b64 hand-off to the GS.
        {
            NativeProgram p{};
            p.stage = HwStage::es;
            p.wave32 = false;
            p.graphics.d3d_shader_kind = 1;
            p.graphics.esgs_item_dwords = 8;
            p.graphics.outputs = {{0, 0, 0, 0, 0, 0}, {6, 1, 1, 0, 0, 0}};
            p.graphics.output_signature = {sig("SV_Position", 0, 1), sig("TEXCOORD", 1)};
            p.code = {
                0x9417FF03u, 0x00080000u, // s_bfe_i32 s23, s3, 0x80000
                0x92FE8017u,              // s_bfm_b64 exec, s23, 0
                0xBF06C017u,              // s_cmp_eq_u32 s23, 64
                0x85FE7EC1u,              // s_cselect_b64 exec, -1, exec
                0xD7650008u, 0x000100C1u, // v_mbcnt_lo_u32_b32 v8, -1, 0
                0xD7660009u, 0x000210C1u, // v_mbcnt_hi_u32_b32 v9, -1, v8
                0x341E1285u,              // v_lshlrev_b32_e32 v15, 5, v9
                0x7E020D05u,              // v_cvt_f32_u32_e32 v1, v5
                0x7E040301u,              // v_mov_b32_e32 v2, v1
                0x7E0602F2u,              // v_mov_b32_e32 v3, 1.0
                0x7E080309u,              // v_mov_b32_e32 v4, v9
                0xD9380100u, 0x0003010Fu, // ds_write2_b64 v15, v[1:2], v[3:4] offset1:1
                0xBF8A0000u,              // s_barrier
                0xBE802006u,              // s_setpc_b64 s[6:7]
            };
            if (auto c = compileGfxCase(p, "gfx_legacy_es"))
            {
                const bool good = expectText(*c, "gfx_legacy_es",
                                              {"OpEntryPoint Vertex", "OpDecorate %esgs_out0 Location 0",
                                               "OpDecorate %esgs_out1 Location 1", "BuiltIn VertexIndex", "OpUMod"}) &&
                                  c->interface.legacy_es && c->interface.esgs_slots == 2 &&
                                  c->interface.outputs.size() == 2 && !c->interface.outputs[1].semantics.empty() &&
                                  c->interface.outputs[1].semantics[0].name == "TEXCOORD";
                if (!good) std::cerr << "[FAIL] gfx_legacy_es: interface\n";
                else std::cout << "[PASS] gfx_legacy_es\n";
                ok &= good;
            }
            else
            {
                ok = false;
            }
        }

        // 7. Legacy GS: ESGS ring reads through the vertex offsets in v0, GSVS writes at the lane's slice
        //    (v_mad_u32_u24 lane * 96 + s2), two emits and a cut replayed as EmitVertex / EndPrimitive.
        {
            NativeProgram p{};
            p.stage = HwStage::gs;
            p.wave32 = false;
            p.graphics.d3d_shader_kind = 2;
            p.graphics.gs_input_primitive = 3;
            p.graphics.gs_output_topology = 5;
            p.graphics.gs_output_stream_mask = 1;
            p.graphics.gs_max_vertex_count = 3;
            p.graphics.gs_max_vertices = 3;
            p.graphics.gs_instances = 1;
            p.graphics.gsvs_vertex_dwords = 8;
            p.graphics.gsvs_prim_dwords = 24;
            p.graphics.outputs = {{6, 1, 0, 0, 0, 0}};
            p.graphics.input_signature = {sig("SV_Position", 0, 1), sig("TEXCOORD", 1)};
            p.graphics.output_signature = {sig("SV_Position", 0, 1), sig("TEXCOORD", 1)};
            p.code = {
                0x9400FF03u, 0x00080008u,              // s_bfe_i32 s0, s3, 0x80008
                0x92FE8000u,                           // s_bfm_b64 exec, s0, 0
                0xBF06C000u,                           // s_cmp_eq_u32 s0, 64
                0x85FE7EC1u,                           // s_cselect_b64 exec, -1, exec
                0xD7650002u, 0x000100C1u,              // v_mbcnt_lo_u32_b32 v2, -1, 0
                0xD7660002u, 0x000204C1u,              // v_mbcnt_hi_u32_b32 v2, -1, v2
                0x34060082u,                           // v_lshlrev_b32_e32 v3, 2, v0
                0x361406FFu, 0x0003FFFCu,              // v_and_b32_e32 v10, 0x3fffc, v3
                0xD543000Cu, 0x000A04FFu, 0x00000060u, // v_mad_u32_u24 v12, 0x60, v2, s2
                0xD8DC0100u, 0x0400000Au,              // ds_read2_b32 v[4:5], v10 offset1:1
                0xD8D80010u, 0x0600000Au,              // ds_read_b32 v6, v10 offset:16
                0xBF8CC07Fu,                           // s_waitcnt lgkmcnt(0)
                0xD8380100u, 0x0005040Cu,              // ds_write2_b32 v12, v4, v5 offset1:1
                0xD8380504u, 0x0006060Cu,              // ds_write2_b32 v12, v6, v6 offset0:4 offset1:5
                0xBF900022u,                           // s_sendmsg sendmsg(MSG_GS, GS_OP_EMIT, 0)
                0xD8380908u, 0x0004050Cu,              // ds_write2_b32 v12, v5, v4 offset0:8 offset1:9
                0xBF900022u,                           // s_sendmsg sendmsg(MSG_GS, GS_OP_EMIT, 0)
                0xBF900012u,                           // s_sendmsg sendmsg(MSG_GS, GS_OP_CUT, 0)
                0xBF8C0000u,                           // s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
                0xBF900003u,                           // s_sendmsg sendmsg(MSG_GS_DONE, GS_OP_NOP)
                0xBF810000u,                           // s_endpgm
            };
            if (auto c = compileGfxCase(p, "gfx_legacy_gs"))
            {
                const bool good = expectText(*c, "gfx_legacy_gs",
                                              {"OpEntryPoint Geometry", "OpExecutionMode %main Triangles",
                                               "OpExecutionMode %main OutputTriangleStrip",
                                               "OpExecutionMode %main OutputVertices 3", "BuiltIn Position",
                                               "BuiltIn PrimitiveId", "OpDecorate %esgs_in1 Location 1",
                                               "OpDecorate %param0 Location 0", "OpEmitVertex", "OpEndPrimitive"}) &&
                                  (c->interface.required_features & ame::shader::graphics_feature::geometry_shader) != 0u &&
                                  c->interface.gs_input_vertices == 3 && c->interface.gs_max_output_vertices == 3 &&
                                  c->interface.inputs.size() == 2 && c->interface.outputs.size() == 1;
                if (!good) std::cerr << "[FAIL] gfx_legacy_gs: interface\n";
                else std::cout << "[PASS] gfx_legacy_gs\n";
                ok &= good;
            }
            else
            {
                ok = false;
            }
        }

        // 5. remapLocations rewrites only output Location decorations, leaving vertex inputs intact.
        {
            NativeProgram p{};
            p.stage = HwStage::vs;
            p.wave32 = false;
            p.graphics.d3d_shader_kind = 1;
            p.graphics.vs_inputs = {{6, 0, 0xF, 4, 3}, {6, 1, 0xF, 8, 3}};
            p.graphics.outputs = {{6, 1, 0, 1, 0, 0}, {6, 2, 1, 1, 0, 0}};
            p.graphics.input_signature = {sig("POSITION", 0), sig("COLOR", 1)};
            p.graphics.output_signature = {sig("SV_Position", 0, 1), sig("COLOR", 1), sig("TEXCOORD", 2)};
            p.code = {
                0xBE822104u,                           // s_swappc_b64 s[2:3], s[4:5]  (fetch shader)
                exp(12, 0xF, true), vsrc(4, 5, 6, 7),  // exp pos0 v4..v7 done
                exp(32, 0xF, false), vsrc(8, 9, 10, 11), // exp param0 v8..v11
                exp(33, 0xF, false), vsrc(4, 5, 6, 7), // exp param1 v4..v7
                kEndpgm,
            };
            std::string err;
            auto c = ame::shader::compileGraphicsStage(p, {}, &err);
            const ame::shader::LocationRemap remap[] = {{1, 0}, {0, 1}};
            const bool good = c && ame::shader::remapLocations(c->spirv, remap, &err) &&
                              validateSpirvWithTool(c->spirv, "gfx_remap_locations", "vulkan1.3") &&
                              expectText(*c, "gfx_remap_locations",
                                         {"OpDecorate %in_attr0 Location 0", "OpDecorate %in_attr1 Location 1",
                                          "OpDecorate %param0 Location 1", "OpDecorate %param1 Location 0"});
            if (!good) std::cerr << "[FAIL] gfx_remap_locations " << err << "\n";
            else std::cout << "[PASS] gfx_remap_locations\n";
            ok &= good;
        }

        // 6. The RECTLIST geometry shader: valid with and without distance arrays.
        {
            const uint32_t locations[] = {0, 3};
            bool good = true;
            for (const uint32_t distances : {0u, 2u})
            {
                const auto gs = ame::shader::rectListGeometryShader(locations, distances, distances / 2);
                good &= validateSpirvWithTool(gs, "gfx_rect_list_gs", "vulkan1.3");
                const std::string text = ame::shader::disassembleSpirv(gs);
                for (const char* want : {"OutputTriangleStrip", "OutputVertices 4", "Location 3", "BuiltIn Position"})
                {
                    if (text.find(want) == std::string::npos)
                    {
                        std::cerr << "[FAIL] gfx_rect_list_gs: missing " << want << "\n";
                        good = false;
                    }
                }
            }
            if (good) std::cout << "[PASS] gfx_rect_list_gs\n";
            ok &= good;
        }

        // 7. Wave64 VS with subgroup64 = false (e.g. RADV unpinnable VERTEX stage):
        //    (a) pure SGPR spill VGPR lowers v_writelane/v_readlane (including lane >= 32) to scalar variables
        //        without OpGroupNonUniformBroadcast, even across a fetch-shader s_swappc_b64;
        //    (b) non-pure VGPR uses scalar shadow for constant lanes and guards dynamic/upper-lane broadcasts < 32.
        {
            auto count_op = [](const std::vector<uint32_t>& words, uint32_t target_op) {
                uint32_t count = 0;
                for (size_t i = 5; i < words.size();)
                {
                    const uint32_t wc = words[i] >> 16;
                    if (wc == 0) break;
                    if ((words[i] & 0xFFFFu) == target_op) ++count;
                    i += wc;
                }
                return count;
            };
            struct Inst2
            {
                uint32_t w0;
                uint32_t w1;
            };
            constexpr auto writelane = [](uint32_t vdst, uint32_t ssrc, uint32_t lane) -> Inst2 {
                return {0xD7610000u | vdst, ((128u + lane) << 9) | ssrc};
            };
            constexpr auto readlane_imm = [](uint32_t sdst, uint32_t vsrc_reg, uint32_t lane) -> Inst2 {
                return {0xD7600000u | sdst, ((128u + lane) << 9) | (256u + vsrc_reg)};
            };
            constexpr auto readlane_sgpr = [](uint32_t sdst, uint32_t vsrc_reg, uint32_t s_lane) -> Inst2 {
                return {0xD7600000u | sdst, (s_lane << 9) | (256u + vsrc_reg)};
            };

            // 7a. Pure SGPR spill VGPR v12 (lanes 5 and 45) across fetch shader s_swappc_b64.
            {
                const Inst2 wl45 = writelane(12, 8, 45);
                const Inst2 wl5 = writelane(12, 9, 5);
                const Inst2 rl45 = readlane_imm(10, 12, 45);
                const Inst2 rl5 = readlane_imm(11, 12, 5);
                NativeProgram p{};
                p.stage = HwStage::vs;
                p.wave32 = false;
                p.graphics.d3d_shader_kind = 1;
                p.graphics.vs_inputs = {{6, 0, 0xF, 4, 3}};
                p.graphics.outputs = {{6, 1, 0, 1, 0, 0}};
                p.graphics.input_signature = {sig("POSITION", 0)};
                p.graphics.output_signature = {sig("SV_Position", 0, 1), sig("TEXCOORD", 1)};
                p.code = {
                    0xBE822104u,                          // s_swappc_b64 s[2:3], s[4:5]
                    0xBE8803FFu, 0x3F800000u,             // s_mov_b32 s8, 1.0f
                    0xBE8903FFu, 0x40000000u,             // s_mov_b32 s9, 2.0f
                    wl45.w0, wl45.w1,                     // v_writelane_b32 v12, s8, 45
                    wl5.w0, wl5.w1,                       // v_writelane_b32 v12, s9, 5
                    rl45.w0, rl45.w1,                     // v_readlane_b32 s10, v12, 45
                    rl5.w0, rl5.w1,                       // v_readlane_b32 s11, v12, 5
                    vop1(1, 1, 10),                       // v_mov_b32 v1, s10
                    vop1(1, 2, 11),                       // v_mov_b32 v2, s11
                    exp(12, 0xF, true), vsrc(4, 5, 6, 7), // exp pos0 v4..v7 done
                    exp(32, 0x3, false), vsrc(1, 2),      // exp param0 v1, v2
                    kEndpgm,
                };
                ame::shader::GraphicsCompileOptions opts{};
                opts.features.subgroup64 = false;
                if (auto c = compileGfxCase(p, "gfx_vs_wave64_spill_subgroup32", opts))
                {
                    const uint32_t bcasts = count_op(c->spirv, spv::OpGroupNonUniformBroadcast);
                    const bool good = c->interface.subgroup_size == 32u && bcasts == 0u;
                    if (!good)
                    {
                        std::cerr << "[FAIL] gfx_vs_wave64_spill_subgroup32: subgroup_size="
                                  << c->interface.subgroup_size << " bcasts=" << bcasts << "\n";
                    }
                    else
                    {
                        std::cout << "[PASS] gfx_vs_wave64_spill_subgroup32\n";
                    }
                    ok &= good;
                }
                else
                {
                    ok = false;
                }
            }

            // 7b. Non-pure VGPR v10: vector write + shadowed lane 45 + unshadowed lane 46 + dynamic lane.
            {
                const Inst2 wl45 = writelane(10, 8, 45);
                const Inst2 rl45 = readlane_imm(10, 10, 45);
                const Inst2 rl46 = readlane_imm(11, 10, 46);
                const Inst2 rldyn = readlane_sgpr(12, 10, 9);
                NativeProgram p{};
                p.stage = HwStage::vs;
                p.wave32 = false;
                p.graphics.d3d_shader_kind = 1;
                p.graphics.vs_inputs = {{6, 0, 0xF, 4, 3}};
                p.graphics.outputs = {{6, 1, 0, 1, 0, 0}};
                p.graphics.input_signature = {sig("POSITION", 0)};
                p.graphics.output_signature = {sig("SV_Position", 0, 1), sig("TEXCOORD", 1)};
                p.code = {
                    0xBE822104u,                           // s_swappc_b64 s[2:3], s[4:5]
                    0xBE8803FFu, 0x3F800000u,              // s_mov_b32 s8, 1.0f
                    0xBE8903FFu, 0x00000005u,              // s_mov_b32 s9, 5
                    vop1(1, 10, kVgprSrc + 0),             // v_mov_b32 v10, v0 (marks v10 non-pure)
                    wl45.w0, wl45.w1,                      // v_writelane_b32 v10, s8, 45
                    rl45.w0, rl45.w1,                      // v_readlane_b32 s10, v10, 45 (shadowed)
                    rl46.w0, rl46.w1,                      // v_readlane_b32 s11, v10, 46 (clamped -> 0)
                    rldyn.w0, rldyn.w1,                    // v_readlane_b32 s12, v10, s9 (dynamic guarded < 32)
                    vop1(1, 1, 10),                        // v_mov_b32 v1, s10
                    vop1(1, 2, 11),                        // v_mov_b32 v2, s11
                    vop1(1, 3, 12),                        // v_mov_b32 v3, s12
                    exp(12, 0xF, true), vsrc(4, 5, 6, 7),  // exp pos0 v4..v7 done
                    exp(32, 0xF, false), vsrc(1, 2, 3, 10), // exp param0 v1, v2, v3, v10
                    kEndpgm,
                };
                ame::shader::GraphicsCompileOptions opts{};
                opts.features.subgroup64 = false;
                if (auto c = compileGfxCase(p, "gfx_vs_wave64_nonpure_readlane_subgroup32", opts))
                {
                    const uint32_t bcasts = count_op(c->spirv, spv::OpGroupNonUniformBroadcast);
                    const bool good =
                        c->interface.subgroup_size == 32u && bcasts == 1u &&
                        expectText(*c, "gfx_vs_wave64_nonpure_readlane_subgroup32",
                                   {"OpGroupNonUniformBroadcast", "OpULessThan", "OpBitwiseAnd"});
                    if (!good)
                    {
                        std::cerr << "[FAIL] gfx_vs_wave64_nonpure_readlane_subgroup32: subgroup_size="
                                  << c->interface.subgroup_size << " bcasts=" << bcasts << "\n";
                    }
                    else
                    {
                        std::cout << "[PASS] gfx_vs_wave64_nonpure_readlane_subgroup32\n";
                    }
                    ok &= good;
                }
                else
                {
                    ok = false;
                }
            }
        }
        return ok;
    }
    // The driver post-pass (spirv_optimize): option parsing, float math left alone, integer math folded.
    bool testSpirvOptimize()
    {
        using ame::shader::optimizeSpirv;
        using ame::shader::parseSpirvOptimizeOptions;
        bool ok = true;
        const auto fail = [&](std::string_view what) {
            std::cerr << "[FAIL] spirv_optimize: " << what << "\n";
            ok = false;
        };

        if (const auto o = parseSpirvOptimizeOptions("0"); !o || o->enabled) fail("'0' must disable");
        if (const auto o = parseSpirvOptimizeOptions(""); !o || !o->enabled || !o->passes.empty())
        {
            fail("'' must select the default passes");
        }
        if (const auto o = parseSpirvOptimizeOptions("ssa-rewrite, --eliminate-dead-code-aggressive");
            !o || o->passes.size() != 2 || o->passes[0] != "--ssa-rewrite")
        {
            fail("pass list parsing");
        }
        if (parseSpirvOptimizeOptions("--no-such-pass")) fail("unknown passes must be rejected");

        // x * 0.0, x + 0.0 and x * 1.0 change -0.0, NaN, infinities or denormals when folded; i + 0 may fold.
        static constexpr std::string_view kModule = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %buf
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %arr ArrayStride 4
               OpDecorate %blk Block
               OpMemberDecorate %blk 0 Offset 0
               OpDecorate %buf DescriptorSet 0
               OpDecorate %buf Binding 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %uint = OpTypeInt 32 0
      %float = OpTypeFloat 32
        %arr = OpTypeRuntimeArray %uint
        %blk = OpTypeStruct %arr
    %ptr_blk = OpTypePointer StorageBuffer %blk
       %ptr_u = OpTypePointer StorageBuffer %uint
        %buf = OpVariable %ptr_blk StorageBuffer
         %u0 = OpConstant %uint 0
         %u1 = OpConstant %uint 1
         %u2 = OpConstant %uint 2
         %u3 = OpConstant %uint 3
         %f0 = OpConstant %float 0
         %f1 = OpConstant %float 1
       %main = OpFunction %void None %fn
      %entry = OpLabel
         %p0 = OpAccessChain %ptr_u %buf %u0 %u0
          %x = OpLoad %uint %p0
         %xf = OpBitcast %float %x
        %mul = OpFMul %float %xf %f0
        %add = OpFAdd %float %xf %f0
        %one = OpFMul %float %xf %f1
       %iadd = OpIAdd %uint %x %u0
         %r0 = OpBitcast %uint %mul
         %r1 = OpBitcast %uint %add
         %r2 = OpBitcast %uint %one
         %p1 = OpAccessChain %ptr_u %buf %u0 %u1
               OpStore %p1 %r0
         %p2 = OpAccessChain %ptr_u %buf %u0 %u2
               OpStore %p2 %r1
         %p3 = OpAccessChain %ptr_u %buf %u0 %u3
               OpStore %p3 %r2
               OpStore %p0 %iadd
               OpReturn
               OpFunctionEnd
)";
        std::string err;
        const auto words = ame::shader::assembleSpirv(kModule, "vulkan1.2", &err);
        if (!words)
        {
            fail("assembly: " + err);
            return false;
        }
        ame::shader::SpirvOptimizeOptions opts{};
        opts.passes = {"--simplify-instructions", "--eliminate-dead-code-aggressive"};
        const auto out = optimizeSpirv(*words, opts, &err);
        if (!out)
        {
            fail("optimizer: " + err);
            return false;
        }
        const std::string text = ame::shader::disassembleSpirv(*out);
        const auto count = [&](std::string_view needle) {
            size_t n = 0;
            for (size_t pos = text.find(needle); pos != std::string::npos; pos = text.find(needle, pos + 1)) ++n;
            return n;
        };
        if (count("OpFMul") != 2 || count("OpFAdd") != 1) fail("float arithmetic was folded");
        if (count("OpIAdd") != 0) fail("integer arithmetic was not folded (did the passes run?)");
        if (count("SignedZeroInfNanPreserve") != 0) fail("the folding guard capability leaked into the output");
        if (!validateSpirvWithTool(*out, "spirv_optimize")) ok = false;

        // Default passes on a lowering with a dispatch loop, whatever AME_SPIRV_OPT says for the compile_* hook.
        const std::vector<uint32_t> branchy = {
            0x7E000280u, // v_mov_b32 v0, 0
            0xBF850001u, // s_cbranch_scc1 +1
            0x7E000281u, // v_mov_b32 v0, 1
            0xBF810000u, // s_endpgm
        };
        const auto compiled = compileGfx10Compute(branchy);
        if (!compiled)
        {
            fail("compile");
            return false;
        }
        if (const auto def = optimizeSpirv(compiled->words, {}, &err); !def)
        {
            fail("default passes: " + err);
        }
        else if (!validateSpirvWithTool(*def, "spirv_optimize_default"))
        {
            ok = false;
        }

        if (ok) std::cout << "[PASS] spirv_optimize\n";
        return ok;
    }

    // A register stored differently on each of `cases` switch arms meets in one merge block: a phi of cases + 1
    // operands. Over 16 operands the variable must stay in memory (RADV), below that it is promoted.
    bool testSsaWidePhi()
    {
        bool ok = true;
        const auto fail = [&](std::string_view what) {
            std::cerr << "[FAIL] ssa_wide_phi: " << what << "\n";
            ok = false;
        };
        for (const uint32_t cases : {8u, 15u, 16u})
        {
            std::string arms, labels;
            for (uint32_t c = 0; c < cases; ++c)
            {
                const std::string n = std::to_string(c);
                labels += " " + n + " %case" + n;
                arms += "%case" + n + " = OpLabel\nOpStore %v %c" + n + "\nOpBranch %merge\n";
            }
            std::string consts;
            for (uint32_t c = 0; c <= cases; ++c)
            {
                consts += "%c" + std::to_string(c) + " = OpConstant %uint " + std::to_string(c * 3u + 1u) + "\n";
            }
            const std::string text = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %buf
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %arr ArrayStride 4
               OpDecorate %blk Block
               OpMemberDecorate %blk 0 Offset 0
               OpDecorate %buf DescriptorSet 0
               OpDecorate %buf Binding 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %uint = OpTypeInt 32 0
        %arr = OpTypeRuntimeArray %uint
        %blk = OpTypeStruct %arr
    %ptr_blk = OpTypePointer StorageBuffer %blk
      %ptr_u = OpTypePointer StorageBuffer %uint
      %ptr_f = OpTypePointer Function %uint
        %buf = OpVariable %ptr_blk StorageBuffer
         %u0 = OpConstant %uint 0
)" + consts + R"(
       %main = OpFunction %void None %fn
      %entry = OpLabel
          %v = OpVariable %ptr_f Function
         %p0 = OpAccessChain %ptr_u %buf %u0 %u0
          %x = OpLoad %uint %p0
               OpSelectionMerge %merge None
               OpSwitch %x %default)" + labels + "\n" + arms + R"(
    %default = OpLabel
               OpStore %v %c)" + std::to_string(cases) + R"(
               OpBranch %merge
      %merge = OpLabel
          %r = OpLoad %uint %v
               OpStore %p0 %r
               OpReturn
               OpFunctionEnd
)";
            const std::string what = std::to_string(cases + 1u) + " operands: ";
            std::string err;
            const auto words = ame::shader::assembleSpirv(text, "vulkan1.2", &err);
            if (!words)
            {
                fail(what + "assembly: " + err);
                continue;
            }
            ame::shader::SsaPromoteStats st{};
            const auto out = ame::shader::promoteFunctionVariables(*words, &err, &st);
            if (!out)
            {
                fail(what + err);
                continue;
            }
            const bool wide = cases + 1u > 16u;
            bool has_phi = false, has_var = false;
            for (size_t i = 5; i < out->size(); i += (*out)[i] >> 16)
            {
                const uint32_t op = (*out)[i] & 0xFFFFu;
                has_phi |= op == spv::OpPhi;
                has_var |= op == spv::OpVariable && (*out)[i + 3] == spv::StorageClassFunction;
            }
            if (st.kept_wide != (wide ? 1u : 0u) || st.promoted != (wide ? 0u : 1u) || has_phi == wide ||
                has_var != wide)
            {
                fail(what + "kept_wide " + std::to_string(st.kept_wide) + ", promoted " +
                     std::to_string(st.promoted) + ", phi " + (has_phi ? "yes" : "no") + ", variable " +
                     (has_var ? "yes" : "no"));
            }
            if (!validateSpirvWithTool(*out, "ssa_wide_phi")) ok = false;
        }
        if (ok) std::cout << "[PASS] ssa_wide_phi\n";
        return ok;
    }

    // Two registers copied from one value before a loop and set to one value inside it carry that value around
    // the loop in a cycle of phis (header and inner join): the pair must become one phi per block.
    bool testSsaCongruentPhis()
    {
        const std::string text = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %buf
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %arr ArrayStride 4
               OpDecorate %blk Block
               OpMemberDecorate %blk 0 Offset 0
               OpDecorate %buf DescriptorSet 0
               OpDecorate %buf Binding 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %bool = OpTypeBool
       %uint = OpTypeInt 32 0
        %arr = OpTypeRuntimeArray %uint
        %blk = OpTypeStruct %arr
    %ptr_blk = OpTypePointer StorageBuffer %blk
      %ptr_u = OpTypePointer StorageBuffer %uint
      %ptr_f = OpTypePointer Function %uint
        %buf = OpVariable %ptr_blk StorageBuffer
         %u0 = OpConstant %uint 0
         %u1 = OpConstant %uint 1
         %u4 = OpConstant %uint 4
         %u8 = OpConstant %uint 8
       %main = OpFunction %void None %fn
      %entry = OpLabel
          %a = OpVariable %ptr_f Function
          %b = OpVariable %ptr_f Function
          %i = OpVariable %ptr_f Function
         %p0 = OpAccessChain %ptr_u %buf %u0 %u0
         %p1 = OpAccessChain %ptr_u %buf %u0 %u1
          %x = OpLoad %uint %p0
          %y = OpLoad %uint %p1
               OpStore %a %x
               OpStore %b %x
               OpStore %i %u0
               OpBranch %header
     %header = OpLabel
               OpLoopMerge %exit %cont None
               OpBranch %body
       %body = OpLabel
         %iv = OpLoad %uint %i
          %c = OpULessThan %bool %iv %u4
               OpSelectionMerge %join None
               OpBranchConditional %c %set %join
        %set = OpLabel
               OpStore %a %y
               OpStore %b %y
               OpBranch %join
       %join = OpLabel
        %iv2 = OpIAdd %uint %iv %u1
               OpStore %i %iv2
       %done = OpUGreaterThanEqual %bool %iv2 %u8
               OpBranch %cont
       %cont = OpLabel
               OpBranchConditional %done %exit %header
       %exit = OpLabel
         %ra = OpLoad %uint %a
         %rb = OpLoad %uint %b
               OpStore %p0 %ra
               OpStore %p1 %rb
               OpReturn
               OpFunctionEnd
)";
        std::string err;
        const auto words = ame::shader::assembleSpirv(text, "vulkan1.2", &err);
        if (!words)
        {
            std::cerr << "[FAIL] ssa_congruent_phis: assembly: " << err << "\n";
            return false;
        }
        ame::shader::SsaPromoteStats st{};
        const auto out = ame::shader::promoteFunctionVariables(*words, &err, &st);
        if (!out)
        {
            std::cerr << "[FAIL] ssa_congruent_phis: " << err << "\n";
            return false;
        }
        uint32_t phis = 0u;
        for (size_t i = 5; i < out->size(); i += (*out)[i] >> 16) phis += ((*out)[i] & 0xFFFFu) == spv::OpPhi ? 1u : 0u;
        // Header: the shared register and the counter; join: the shared register.
        if (phis != 3u || st.phis != 3u)
        {
            std::cerr << "[FAIL] ssa_congruent_phis: " << phis << " phis emitted, " << st.phis << " counted, want 3\n";
            return false;
        }
        if (!validateSpirvWithTool(*out, "ssa_congruent_phis")) return false;
        std::cout << "[PASS] ssa_congruent_phis\n";
        return true;
    }
} // namespace

namespace
{
    // Decodes `code`, runs the tracker with `root` / `used` and reports a mismatch.
    std::optional<std::vector<ame::shader::gfx10::Instruction>> decodeCase(const std::vector<uint32_t>& code,
                                                                            std::string_view name)
    {
        std::string err;
        auto dec = ame::shader::gfx10::decodeProgram(code, &err);
        if (!dec)
        {
            std::cerr << "[FAIL] " << name << " (decode): " << err << "\n";
        }
        return dec;
    }

    ame::shader::RootLayoutEntry rootEntry(uint32_t type, uint8_t dword, uint32_t count, uint8_t slot)
    {
        ame::shader::RootLayoutEntry e{};
        e.root_type = type;
        e.first_user_data_dword = dword;
        e.user_sgprs = count;
        e.root_slot = slot;
        return e;
    }

    // Root signature data in user SGPRs: one program reading every kind (FSSM root-layout types).
    bool testRootData()
    {
        namespace sh = ame::shader;
        bool ok = true;
        // s0 table, s[2:3] root constants, s[4:5] root SRV VA, s6 resource heap.
        const std::vector<uint32_t> code = {
            0xBE810380u,                  // s_mov_b32 s1, 0
            0xF4080200u, 0xFA000000u,     // s_load_dwordx4 s[8:11], s[0:1], 0x0
            0xF4000342u, 0xFA000010u,     // s_load_dword s13, s[4:5], 0x10
            0xBE900304u,                  // s_mov_b32 s16, s4
            0x8811FF05u, 0x00010000u,     // s_or_b32 s17, s5, 0x10000
            0xBE9203C1u,                  // s_mov_b32 s18, -1
            0xBE9303FFu, 0x11014FACu,     // s_mov_b32 s19, 0x11014fac
            0xF4200388u, 0xFA000020u,     // s_buffer_load_dword s14, s[16:19], 0x20
            0xBE870380u,                  // s_mov_b32 s7, 0
            0xF40C0503u, 0x04000000u,     // s_load_dwordx8 s[20:27], s[6:7], s2
            0xBF8CC07Fu,                  // s_waitcnt lgkmcnt(0)
            0x7E020202u,                  // v_mov_b32 v1, s2
            0x4A020203u,                  // v_add_nc_u32 v1, s3, v1
            0x4A02020Du,                  // v_add_nc_u32 v1, s13, v1
            0x4A02020Eu,                  // v_add_nc_u32 v1, s14, v1
            0x34040082u,                  // v_lshlrev_b32 v2, 2, v0
            0xE0701000u, 0x80020102u,     // buffer_store_dword v1, v2, s[8:11], 0 offen
            0xF0001F00u, 0x00050400u,     // image_load v[4:7], v0, s[20:27] dmask:0xf dim:SQ_RSRC_IMG_1D unorm
            0xBF8C3F70u,                  // s_waitcnt vmcnt(0)
            0xE0701100u, 0x80020402u,     // buffer_store_dword v4, v2, s[8:11], 0 offen offset:256
            0xBF810000u,                  // s_endpgm
        };
        const auto dec = decodeCase(code, "root_data");
        if (!dec)
        {
            return false;
        }
        const std::vector<sh::RootLayoutEntry> root = {
            rootEntry(sh::root_entry::table, 0, 1, 0),
            rootEntry(sh::root_entry::constants, 2, 2, 1),
            rootEntry(sh::root_entry::descriptor, 4, 2, 2),
            rootEntry(sh::root_entry::resource_heap, 6, 1, 0),
        };
        std::vector<sh::UsedResourceEntry> used(1);
        used[0].root_type = sh::root_entry::descriptor;
        used[0].resource_type = 0; // SRV
        used[0].first_user_data_dword = 4;
        const auto plan = sh::analyzeResources(*dec, root, used, 0x8u /* 4 user SGPRs */);

        auto binding_of = [&](size_t inst) -> const sh::ResourceBinding* {
            const auto* info = plan.findInst((*dec)[inst].offset_bytes);
            return info ? plan.findBinding(info->binding) : nullptr;
        };
        const auto* table = binding_of(16);      // buffer_store through the table V#
        const auto* root_load = binding_of(2);   // s_load from the root VA
        const auto* root_vsharp = binding_of(7); // s_buffer_load through a V# built around the root VA
        const auto* heap = binding_of(17);       // image_load of a heap T#
        const bool consts_ok = plan.user_data.size() == 2 && plan.user_data[0].sgpr == 2 &&
                               plan.user_data[0].dword == 2 && plan.user_data[1].sgpr == 3 && plan.user_data[1].dword == 3;
        if (!consts_ok || !table || table->is_fallback || table->user_data_dword != 0 || !root_load ||
            !root_load->is_root_descriptor || root_load->user_data_dword != 4 ||
            root_load->kind != sh::ResourceKind::ssbo_ro || root_load != root_vsharp || !heap || !heap->is_array ||
            heap->user_data_dword != 6 ||
            std::any_of(plan.bindings.begin(), plan.bindings.end(), [](const auto& b) { return b.is_fallback; }))
        {
            std::cerr << "[FAIL] root_data: resource plan mismatch (" << plan.bindings.size() << " bindings, "
                      << plan.user_data.size() << " root constant reads)\n";
            ok = false;
        }

        std::string err;
        auto lifted = sh::ir::liftProgram(*dec, &err);
        sh::CompileOptions opts{};
        opts.user_sgprs = 4u;
        opts.user_data_offset_dwords = 32u;
        auto words = lifted ? sh::emitSpirv(*lifted, opts, &err, &plan) : std::nullopt;
        if (!words)
        {
            std::cerr << "[FAIL] root_data (compile): " << err << "\n";
            return false;
        }
        ok &= validateSpirvWithTool(*words, "root_data");
        // The user-data block: one PushConstant variable whose block member sits at 4 * user_data_offset_dwords.
        size_t push_vars = 0;
        bool offset_ok = false;
        for (size_t i = 5; i < words->size();)
        {
            const uint32_t wc = (*words)[i] >> 16;
            const uint32_t op = (*words)[i] & 0xFFFFu;
            if (wc == 0)
            {
                break;
            }
            if (op == spv::OpVariable && wc >= 4 && (*words)[i + 3] == spv::StorageClassPushConstant)
            {
                ++push_vars;
            }
            if (op == spv::OpMemberDecorate && wc == 5 && (*words)[i + 3] == spv::DecorationOffset &&
                (*words)[i + 4] == 128u)
            {
                offset_ok = true;
            }
            i += wc;
        }
        if (push_vars != 1 || !offset_ok)
        {
            std::cerr << "[FAIL] root_data: expected one user-data push constant block at byte 128\n";
            ok = false;
        }

        // Merged stages start their user data at s8; a root constant overwritten before any read is not loaded.
        {
            const std::vector<uint32_t> merged = {
                0x7E02020Au,                  // v_mov_b32 v1, s10
                0xBE8B0385u,                  // s_mov_b32 s11, 5
                0x4A02020Bu,                  // v_add_nc_u32 v1, s11, v1
                0xBF810000u,                  // s_endpgm
            };
            const auto mdec = decodeCase(merged, "root_data_merged");
            const std::vector<sh::RootLayoutEntry> mroot = {rootEntry(sh::root_entry::constants, 2, 2, 0)};
            const auto mplan = mdec ? sh::analyzeResources(*mdec, mroot, {}, 0u, 8u) : sh::ResourcePlan{};
            if (!mdec || mplan.user_data.size() != 1 || mplan.user_data[0].sgpr != 10 || mplan.user_data[0].dword != 2)
            {
                std::cerr << "[FAIL] root_data_merged: expected only s10 <- user data 2\n";
                ok = false;
            }
        }
        // A global access through a raw VGPR address keeps a placeholder binding index; the root-descriptor rerun
        // used to remap it as a binding (out of bounds, a crash on one of the title's compute PSOs). It goes through
        // the address table, the plan's last binding.
        {
            const std::vector<uint32_t> raw = {
                0xF4000200u, 0xFA000000u,     // s_load_dword s8, s[0:1], 0x0
                0xBF8CC07Fu,                  // s_waitcnt lgkmcnt(0)
                0x7E040208u,                  // v_mov_b32 v2, s8
                0xDC708000u, 0x007D0200u,     // global_store_dword v[0:1], v2, off
                0xBF810000u,                  // s_endpgm
            };
            const auto rdec = decodeCase(raw, "root_data_raw_global");
            const std::vector<sh::RootLayoutEntry> rroot = {rootEntry(sh::root_entry::descriptor, 0, 2, 0)};
            const auto rplan = rdec ? sh::analyzeResources(*rdec, rroot, {}, 0x4u) : sh::ResourcePlan{};
            const auto* store = rdec ? rplan.findInst((*rdec)[3].offset_bytes) : nullptr;
            if (!rdec || rplan.bindings.size() != 2 || !rplan.bindings[0].is_root_descriptor ||
                !rplan.bindings[1].is_address_table || !store || store->resolved || !store->raw_address)
            {
                std::cerr << "[FAIL] root_data_raw_global: expected a root binding, the address table and a raw store\n";
                ok = false;
            }
        }
        if (ok)
        {
            std::cout << "[PASS] root_data (root constants, root SRV VA + V# around it, table, heap; merged-stage base; "
                         "raw global address)\n";
        }
        return ok;
    }
    // cfg::structurize: the shapes that need its special mechanisms (oracle cases cfg_* run them on hardware), and
    // both control-flow forms validate.
    bool testStructuredCfg()
    {
        namespace cfg = ame::shader::cfg;
        bool ok = true;
        struct CfgCase
        {
            const char* name;
            std::vector<uint32_t> code;
            uint32_t loops, exit_dispatches, entry_dispatches;
            bool cascades;
        };
        const std::vector<CfgCase> cases = {
            // Inner loop with two exits (to the outer tail and to the outer latch) inside an outer loop.
            {"cfg_nested_loops",
             {0xBE8A0380u, 0xBE8B0380u, 0x4A06060Bu, 0x800B810Bu, 0xBF060A0Bu, 0xBF850003u, 0xBF0A040Bu, 0xBF85FFFAu,
              0x3A06060Au, 0x800A810Au, 0xBF0A050Au, 0xBF85FFF5u, 0xBF810000u},
             2u, 1u, 0u, false},
            // if (a && b) with both tests branching to the else block: the join is two constructs out (else and
            // join are too big to duplicate).
            {"cfg_short_circuit",
             {0xBF06800Au, 0xBF850005u, 0x4A060685u, 0xBF06800Bu, 0xBF850002u, 0x34060683u, 0xBF820009u, 0x4A060689u,
              0x4A060689u, 0x4A060689u, 0x4A060689u, 0x4A060689u, 0x4A060689u, 0x4A060689u, 0x4A060689u, 0x4A060689u,
              0x4A060681u, 0x4A060681u, 0x4A060681u, 0x4A060681u, 0x4A060681u, 0x4A060681u, 0x4A060681u, 0x4A060681u,
              0x4A060681u, 0xBF810000u},
             0u, 0u, 0u, true},
            // A loop entered at its second block.
            {"cfg_irreducible_loop",
             {0xBE8A0380u, 0xBF068108u, 0xBF850002u, 0x4A060683u, 0x800A810Au, 0x34060681u, 0x800A810Au, 0xBF0A040Au,
              0xBF85FFFAu, 0xBF810000u},
             1u, 0u, 1u, false},
        };
        for (const auto& c : cases)
        {
            std::string err;
            const auto decoded = ame::shader::gfx10::decodeProgram(c.code, &err);
            const auto lifted = decoded ? ame::shader::ir::liftProgram(*decoded, &err) : std::nullopt;
            const auto sp = lifted ? cfg::structurize(*lifted, &err) : std::nullopt;
            if (!sp)
            {
                std::cerr << "[FAIL] " << c.name << ": " << err << "\n";
                ok = false;
                continue;
            }
            if (sp->loops != c.loops || sp->exit_dispatches != c.exit_dispatches ||
                sp->entry_dispatches != c.entry_dispatches || (sp->cascades != 0u) != c.cascades)
            {
                std::cerr << "[FAIL] " << c.name << ": shape loops=" << sp->loops << " exit_dispatches="
                          << sp->exit_dispatches << " entry_dispatches=" << sp->entry_dispatches
                          << " cascades=" << sp->cascades << "\n";
                ok = false;
                continue;
            }
            for (const bool structured : {true, false})
            {
                CompileOptions opts{};
                opts.structured_cfg = structured;
                const auto compiled = compileGfx10Compute(c.code, opts, &err);
                const auto want = structured ? ame::shader::CfgForm::structured : ame::shader::CfgForm::dispatch_loop;
                if (!compiled || (compiled->cfg != want && !ame::shader::cfg::dispatchLoopForced()))
                {
                    std::cerr << "[FAIL] " << c.name << ": compile (" << (structured ? "structured" : "dispatch")
                              << "): " << err << "\n";
                    ok = false;
                    continue;
                }
                ok &= validateSpirvWithTool(compiled->words, c.name);
            }
        }
        // Deep non-duplicable cascade chain inside a loop: must flatten into Ak::flat with bounded nesting depth
        // and emit set_pending=0 clears on sibling entry so stale tokens cannot leak across loop iterations.
        {
            std::vector<uint32_t> flat_loop;
            flat_loop.push_back(0xBE8A0380u); // s_mov_b32 s10, 0
            constexpr uint32_t kStages = 20u;
            constexpr uint32_t kStageWords = 11u;
            for (uint32_t i = 0; i < kStages; ++i)
            {
                const uint32_t stage_base = 1u + i * kStageWords;
                const uint32_t target_stage = std::min(i + 2u, kStages);
                const int32_t rel = static_cast<int32_t>(1u + target_stage * kStageWords) -
                                    static_cast<int32_t>(stage_base + 2u);
                flat_loop.push_back(0xBF06000Au | ((0x80u + (i & 15u)) << 8)); // s_cmp_eq_u32 s10, (i & 15)
                flat_loop.push_back(0xBF850000u | (static_cast<uint32_t>(rel) & 0xFFFFu)); // s_cbranch_scc1
                for (uint32_t k = 0; k < 9u; ++k) flat_loop.push_back(0x4A060681u);        // v_add_nc_u32 v3, 1, v3
            }
            const uint32_t latch_word = static_cast<uint32_t>(flat_loop.size());
            flat_loop.push_back(0x800A810Au); // s_add_u32 s10, s10, 1
            flat_loop.push_back(0xBF0A840Au); // s_cmp_lt_u32 s10, 4
            const int32_t back_rel = 1 - static_cast<int32_t>(latch_word + 3u);
            flat_loop.push_back(0xBF850000u | (static_cast<uint32_t>(back_rel) & 0xFFFFu)); // s_cbranch_scc1 header
            flat_loop.push_back(0xBF810000u); // s_endpgm

            std::string err;
            const auto decoded = ame::shader::gfx10::decodeProgram(flat_loop, &err);
            const auto lifted = decoded ? ame::shader::ir::liftProgram(*decoded, &err) : std::nullopt;
            const auto sp = lifted ? cfg::structurize(*lifted, &err) : std::nullopt;
            if (!sp)
            {
                std::cerr << "[FAIL] cfg_flat_in_loop: " << err << "\n";
                ok = false;
            }
            else
            {
                const bool cleared_pending = std::any_of(sp->steps.begin(), sp->steps.end(), [](const cfg::Step& s) {
                    return s.kind == cfg::Step::Op::set_pending && s.a == 0u && s.guard == 0u;
                });
                if (sp->loops != 1u || sp->max_depth > 8u || !sp->uses_pending || !cleared_pending)
                {
                    std::cerr << "[FAIL] cfg_flat_in_loop: loops=" << sp->loops << " max_depth=" << sp->max_depth
                              << " uses_pending=" << sp->uses_pending << " cleared_pending=" << cleared_pending << "\n";
                    ok = false;
                }
                const auto compiled = compileGfx10Compute(flat_loop, {}, &err);
                if (!compiled || !validateSpirvWithTool(compiled->words, "cfg_flat_in_loop"))
                {
                    std::cerr << "[FAIL] cfg_flat_in_loop: compile/validate failed: " << err << "\n";
                    ok = false;
                }
            }
        }
        if (ok) std::cout << "[PASS] structured_cfg (nested multi-exit loops, cascade, irreducible entry, flat-in-loop)\n";
        return ok;
    }

    // Whole-heap bindless SPIR-V layout: multiple resource/sampler arrays alias canonical Set 1 / Set 2 bindings,
    // Set 0 carries the per-heap indirection SSBOs, and lowered bindless typed buffers use Set 1 binding 5.
    bool testWholeHeapBindless()
    {
        // Root layout: s0 = resource_heap, s2 = sampler_heap, s[4:7] = root constants (res/smp slot indices).
        // Loads: bindless T# (2D sampled), bindless T# (2D storage), bindless S# (sampler), bindless V# (SSBO),
        // bindless V# (typed buffer), all via dynamic s_load offsets from the heap bases.
        const std::vector<uint32_t> code = {
            0x8F088504u,                 // s_lshl_b32 s8, s4, 5    (res slot0 * 32)
            0x8F098505u,                 // s_lshl_b32 s9, s5, 5    (res slot1 * 32)
            0x8F0A8406u,                 // s_lshl_b32 s10, s6, 4   (smp slot * 16)
            0x8F0B8507u,                 // s_lshl_b32 s11, s7, 5   (res slot2 * 32)
            0xF40C0400u, 0x10000000u,    // s_load_dwordx8 s[16:23], s[0:1], s8   (T# sampled)
            0xF40C0600u, 0x12000000u,    // s_load_dwordx8 s[24:31], s[0:1], s9   (T# storage)
            0xF4080801u, 0x14000000u,    // s_load_dwordx4 s[32:35], s[2:3], s10  (S# sampler)
            0xF4080900u, 0x16000000u,    // s_load_dwordx4 s[36:39], s[0:1], s11  (V# typed)
            0xF4080A00u, 0x16000020u,    // s_load_dwordx4 s[40:43], s[0:1], s11 offset:0x20 (V# SSBO)
            0xBF8CC07Fu,                 // s_waitcnt lgkmcnt(0)
            0x7E0402F0u,                 // v_mov_b32 v2, 0.5
            0x7E0602F0u,                 // v_mov_b32 v3, 0.5
            0xF09C0F08u, 0x01040402u,    // image_sample_lz v[4:7], v[2:3], s[16:23], s[32:35] dmask:0xf dim:2D
            0xE0002000u, 0x80090800u,    // buffer_load_format_x v8, v0, s[36:39], 0 idxen
            0xE0301000u, 0x800A0900u,    // buffer_load_dword v9, v0, s[40:43], 0 offen
            0xF4200B14u, 0xFA000000u,    // s_buffer_load_dword s44, s[40:43], 0x0 (bindless SMEM load)
            0xBF8CC07Fu,                 // s_waitcnt lgkmcnt(0)
            0xBF8C3F70u,                 // s_waitcnt vmcnt(0)
            0x06081104u,                 // v_add_f32 v4, v4, v8
            0x060A1305u,                 // v_add_f32 v5, v5, v9
            0x060C0C2Cu,                 // v_add_f32 v6, s44, v6
            0x7E140280u,                 // v_mov_b32 v10, 0
            0x7E160280u,                 // v_mov_b32 v11, 0
            0xF0201F08u, 0x0006040Au,    // image_store v[4:7], v[10:11], s[24:31] dmask:0xf dim:2D unorm
            0xBF810000u,                 // s_endpgm
        };
        std::string err;
        auto dec = ame::shader::gfx10::decodeProgram(code, &err);
        if (!dec)
        {
            std::cerr << "[FAIL] whole_heap_bindless decode: " << err << "\n";
            return false;
        }
        std::vector<ame::shader::RootLayoutEntry> root(3);
        root[0].root_type = ame::shader::root_entry::resource_heap;
        root[0].first_user_data_dword = 0u;
        root[0].user_sgprs = 1u;
        root[1].root_type = ame::shader::root_entry::sampler_heap;
        root[1].first_user_data_dword = 2u;
        root[1].user_sgprs = 1u;
        root[2].root_type = ame::shader::root_entry::constants;
        root[2].first_user_data_dword = 4u;
        root[2].user_sgprs = 4u;

        const auto plan = ame::shader::analyzeResources(*dec, root);
        size_t fallbacks = 0;
        for (const auto& b : plan.bindings)
        {
            if (b.is_fallback)
            {
                ++fallbacks;
            }
        }
        if (!plan.hasBindlessResources() || !plan.hasBindlessSamplers() || !plan.bindlessResourceIndir() ||
            !plan.bindlessSamplerIndir() || fallbacks != 0u)
        {
            std::cerr << "[FAIL] whole_heap_bindless: missing bindless indirection or unexpected fallback ("
                      << fallbacks << ")\n";
            return false;
        }
        auto lifted = ame::shader::ir::liftProgram(*dec, &err);
        if (!lifted)
        {
            std::cerr << "[FAIL] whole_heap_bindless lift: " << err << "\n";
            return false;
        }

        // Check both texel-buffer path (AMD) and lowered storage-buffer + heap typed table path (NVIDIA).
        for (const bool texel_buffers : {true, false})
        {
            auto check_plan = plan;
            if (!texel_buffers)
            {
                ame::shader::lowerTypedBuffersToStorage(check_plan);
                if (!check_plan.usesHeapTypedTable() || check_plan.typedTableEntries() != 0u)
                {
                    std::cerr << "[FAIL] whole_heap_bindless: lowered bindless typed buffer did not use heap table\n";
                    return false;
                }
            }
            CompileOptions opts{};
            opts.user_sgprs = 8u;
            opts.wave32 = true;
            opts.features.texel_buffers = texel_buffers;
            auto words = ame::shader::emitSpirv(*lifted, opts, &err, &plan);
            if (!words)
            {
                std::cerr << "[FAIL] whole_heap_bindless (texel=" << texel_buffers << "): " << err << "\n";
                return false;
            }
            if (!validateSpirvWithTool(*words, texel_buffers ? "whole_heap_bindless_tb" : "whole_heap_bindless_sb"))
            {
                return false;
            }
            // Verify Set 1 / Set 2 decorations exist in emitted SPIR-V.
            bool saw_set1 = false;
            bool saw_set2 = false;
            bool saw_heap_typed = false;
            std::unordered_map<uint32_t, uint32_t> var_set;
            std::unordered_map<uint32_t, uint32_t> var_binding;
            for (size_t i = 5; i < words->size();)
            {
                const uint32_t wc = (*words)[i] >> 16;
                const uint32_t op = (*words)[i] & 0xFFFFu;
                if (wc == 0) break;
                if (op == 71u && wc >= 4u) // OpDecorate
                {
                    if ((*words)[i + 2] == 34u) var_set[(*words)[i + 1]] = (*words)[i + 3];
                    if ((*words)[i + 2] == 33u) var_binding[(*words)[i + 1]] = (*words)[i + 3];
                }
                i += wc;
            }
            for (const auto& [id, s] : var_set)
            {
                if (s == ame::shader::bindless_layout::kResourceSet)
                {
                    saw_set1 = true;
                    if (var_binding[id] == ame::shader::bindless_layout::kBindingTypedTable)
                    {
                        saw_heap_typed = true;
                    }
                }
                if (s == ame::shader::bindless_layout::kSamplerSet)
                {
                    saw_set2 = true;
                }
            }
            if (!saw_set1 || !saw_set2 || (!texel_buffers && !saw_heap_typed))
            {
                std::cerr << "[FAIL] whole_heap_bindless: missing expected Set 1/2/typed-table decorations\n";
                return false;
            }
        }
        std::cout << "[PASS] whole_heap_bindless (Set 1/2 canonical bindless pools + heap typed table, spirv-val clean)\n";
        return true;
    }

    // ACCC/FSPX container metadata (entry kind 7, 0x41 records, COMPUTE_PGM_RSRC2 LDS_SIZE), coalesced
    // s_load_dwordx16 descriptor fetches, and inline static samplers built via s_movk_i32 + s_bfm_b32 + s_mov_b64.
    bool testFspxAndCoalescedDescriptors()
    {
        auto push_u32 = [](std::vector<uint8_t>& buf, uint32_t v) {
            const size_t at = buf.size();
            buf.resize(at + 4);
            std::memcpy(buf.data() + at, &v, 4);
        };

        // Synthetic GFX10.3 CS reading root CBV at s[8:9] (slot 3), coalesced s_load_dwordx16 from table s5 (+0x20 ->
        // s[40:47] and +0x40 -> s[48:55]), and an inline static sampler in s[16:19] via s_bfm_b32 + s_mov_b64.
        const std::vector<uint32_t> code = {
            0xBE8A03C1u,               // s_mov_b32 s10, -1
            0xBE8B03FFu, 0x31016FACu,  // s_mov_b32 s11, 0x31016fac
            0xF42C0404u, 0xFA000040u,  // s_buffer_load_dwordx8 s[16:23], s[8:11], 0x40
            0xBE8C0305u,               // s_mov_b32 s12, s5
            0xBE8D0380u,               // s_mov_b32 s13, 0
            0xF4100A06u, 0xFA000020u,  // s_load_dwordx16 s[40:55], s[12:13], 0x20
            0xF0001308u, 0x000A0A14u,  // image_load v[10:11], v[20:21], s[40:47] dmask:0x3 dim:2D unorm
            0xB0103092u,               // s_movk_i32 s16, 0x3092
            0x92118C8Cu,               // s_bfm_b32 s17, 12, 12  -> 0x00FFF000
            0xBE9204FFu, 0x18500000u,  // s_mov_b64 s[18:19], 0x18500000
            0xF09C0708u, 0x008C1A0Cu,  // image_sample_lz v[26:28], v[12:13], s[48:55], s[16:19] dmask:0x7 dim:2D
            0xBF810000u,               // s_endpgm
        };

        // Entry 0: packet (28 bytes): 256x1x1, wave32 (flags bit 4), VGPRs, rsrc2 with USER_SGPR=14 & LDS_SIZE=3 (1536 B).
        std::vector<uint8_t> packet;
        push_u32(packet, 0x4005CF00u);
        push_u32(packet, 0x6C090102u);
        push_u32(packet, 0u);
        push_u32(packet, (1u << 16) | 256u);
        push_u32(packet, (0x0010u << 16) | 1u);
        push_u32(packet, 0x402C0345u);
        push_u32(packet, 0x0001819Cu); // USER_SGPR=14, TGID_X/Y, LDS_SIZE=3 -> 1536 bytes

        // Entry 7: meta with 0x40 header + 4 x 0x41 records (static sampler, two SRV 2D textures at +8/+16 dw, root CBV).
        std::vector<uint8_t> meta;
        const uint32_t rec_count = 4u;
        push_u32(meta, 0x00000403u);
        push_u32(meta, 4u + rec_count * 32u);
        push_u32(meta, static_cast<uint32_t>(code.size()));
        push_u32(meta, 0u);
        push_u32(meta, 0u);
        push_u32(meta, ((rec_count * 8u) << 12) | 0x440u);
        auto push_rec41 = [&](uint8_t res_type, uint8_t root_type, uint32_t off_dw, uint32_t reg, uint32_t stride,
                              uint8_t desc_dw, uint8_t ud, uint8_t slot) {
            push_u32(meta, 0x41u);
            push_u32(meta, uint32_t(res_type) | (uint32_t(root_type) << 8));
            push_u32(meta, off_dw);
            push_u32(meta, reg);
            push_u32(meta, stride);
            push_u32(meta, uint32_t(desc_dw) | (uint32_t(ud) << 8) | (uint32_t(slot) << 16));
            push_u32(meta, 0xFFFFFFFFu);
            push_u32(meta, 0u);
        };
        push_rec41(1u, 4u, 0u, 0u, 0u, 4u, 0u, 0u);   // static sampler
        push_rec41(0u, 3u, 8u, 1u, 4u, 8u, 5u, 1u);   // SRV t1 @ table s5 +8 dw (+0x20 B)
        push_rec41(0u, 3u, 16u, 2u, 4u, 8u, 5u, 1u);  // SRV t2 @ table s5 +16 dw (+0x40 B)
        push_rec41(2u, 1u, 0u, 1u, 0u, 2u, 8u, 3u);   // root CBV b1 @ s[8:9], slot 3

        // Build FSPX payload (3 entries: 0=packet, 6=code, 7=meta).
        std::vector<uint8_t> fspx;
        const uint32_t hdr_size = 0x10u + 3u * 16u;
        const uint32_t pkt_off = hdr_size;
        const uint32_t code_off = pkt_off + static_cast<uint32_t>(packet.size());
        const uint32_t code_bytes = static_cast<uint32_t>(code.size() * 4u);
        const uint32_t meta_off = code_off + code_bytes;
        fspx.insert(fspx.end(), {'F', 'S', 'P', 'X'});
        push_u32(fspx, 1u);
        push_u32(fspx, 3u);
        push_u32(fspx, meta_off + static_cast<uint32_t>(meta.size()));
        push_u32(fspx, 0u); push_u32(fspx, pkt_off); push_u32(fspx, static_cast<uint32_t>(packet.size())); push_u32(fspx, 0u);
        push_u32(fspx, 6u); push_u32(fspx, code_off); push_u32(fspx, code_bytes); push_u32(fspx, 0u);
        push_u32(fspx, 7u); push_u32(fspx, meta_off); push_u32(fspx, static_cast<uint32_t>(meta.size())); push_u32(fspx, 0u);
        fspx.insert(fspx.end(), packet.begin(), packet.end());
        const auto* cb = reinterpret_cast<const uint8_t*>(code.data());
        fspx.insert(fspx.end(), cb, cb + code_bytes);
        fspx.insert(fspx.end(), meta.begin(), meta.end());

        // Wrap in minimal 1-part DXBC container with ACCC chunk.
        std::vector<uint8_t> dxbc;
        dxbc.insert(dxbc.end(), {'D', 'X', 'B', 'C'});
        dxbc.resize(20, 0); // 16-byte hash
        push_u32(dxbc, 1u);
        const uint32_t part_off = 36u;
        const uint32_t total_size = part_off + 8u + static_cast<uint32_t>(fspx.size());
        push_u32(dxbc, total_size);
        push_u32(dxbc, 1u);
        push_u32(dxbc, part_off);
        dxbc.insert(dxbc.end(), {'A', 'C', 'C', 'C'});
        push_u32(dxbc, static_cast<uint32_t>(fspx.size()));
        dxbc.insert(dxbc.end(), fspx.begin(), fspx.end());

        std::string err;
        auto cont = DxbcContainer::parse(dxbc, &err);
        if (!cont)
        {
            std::cerr << "[FAIL] fspx_metadata: parseDxbc failed: " << err << "\n";
            return false;
        }
        auto progs = ame::shader::extractXboxPrograms(*cont, &err);
        if (!progs || progs->size() != 1u)
        {
            std::cerr << "[FAIL] fspx_metadata: extractXboxPrograms failed: " << err << "\n";
            return false;
        }
        const auto& prog = (*progs)[0];
        if (prog.lds_bytes != 1536u || prog.root_layout.size() != 4u || prog.used_resources.size() != 4u)
        {
            std::cerr << "[FAIL] fspx_metadata: lds=" << prog.lds_bytes << " rl=" << prog.root_layout.size()
                      << " ur=" << prog.used_resources.size() << "\n";
            return false;
        }
        auto decoded = ame::shader::gfx10::decodeProgram(prog.code, &err);
        if (!decoded)
        {
            std::cerr << "[FAIL] fspx_metadata: decode failed: " << err << "\n";
            return false;
        }
        const auto plan =
            ame::shader::analyzeResources(*decoded, prog.root_layout, prog.used_resources, prog.compute_pgm_rsrc2);
        if (plan.oracle_abi)
        {
            std::cerr << "[FAIL] fspx_metadata: expected oracle_abi == false\n";
            return false;
        }
        bool saw_t1 = false, saw_t2 = false, saw_cbv = false, saw_smp = false;
        for (const auto& b : plan.bindings)
        {
            if (b.is_fallback)
            {
                std::cerr << "[FAIL] fspx_metadata: unexpected fallback binding " << b.debug_name << "\n";
                return false;
            }
            if (b.kind == ame::shader::ResourceKind::sampled_image && b.user_data_dword == 5u &&
                b.table_offset_bytes == 0x20u)
            {
                saw_t1 = true;
            }
            if (b.kind == ame::shader::ResourceKind::sampled_image && b.user_data_dword == 5u &&
                b.table_offset_bytes == 0x40u)
            {
                saw_t2 = true;
            }
            if (b.is_root_descriptor && b.user_data_dword == 8u)
            {
                saw_cbv = true;
            }
            if (b.kind == ame::shader::ResourceKind::sampler && b.has_inline_desc && b.inline_desc[0] == 0x3092u &&
                b.inline_desc[1] == 0x00FFF000u && b.inline_desc[2] == 0x18500000u && b.inline_desc[3] == 0u)
            {
                saw_smp = true;
            }
        }
        if (!saw_t1 || !saw_t2 || !saw_cbv || !saw_smp)
        {
            std::cerr << "[FAIL] fspx_metadata: missing binding (t1=" << saw_t1 << " t2=" << saw_t2
                      << " cbv=" << saw_cbv << " smp=" << saw_smp << ")\n";
            return false;
        }
        auto compiled = ame::shader::compileXboxProgram(prog, &err);
        if (!compiled || !validateSpirvWithTool(compiled->words, "fspx_metadata"))
        {
            std::cerr << "[FAIL] fspx_metadata: compile/validate failed: " << err << "\n";
            return false;
        }
        std::cout << "[PASS] fspx_metadata (FSPX 0x41 layout, LDS, coalesced s_load_dwordx16, inline static sampler)\n";
        return true;
    }

    // Compute parameter spill (user_data >= 16 behind s[0:1]) + untyped MUBUF through a run-time V# loaded from
    // memory: s[0:1] must be loaded from PushConstants (never zeroed), spilled root descriptors resolve to direct
    // root SSBO bindings, and runtime-constructed MUBUF V#s translate through the address table instead of null
    // fallback bindings.
    bool testComputeParameterSpillAndRawMubuf()
    {
        namespace sh = ame::shader;
        bool ok = true;

        // 1. Parameter spill: s[0:1] holds spill_va; spill+0x00 holds slot 0 & slot 1 root VAs (user_data 16, 18),
        //    spill+0x10 holds root constants (user_data 20..23).
        {
            const std::vector<uint32_t> spill_code = {
                0x8703FF01u, 0x000000FFu, // s_and_b32 s3, s1, 0xff
                0xBE820300u,              // s_mov_b32 s2, s0
                0xF4080201u, 0xFA000010u, // s_load_dwordx4 s[8:11], s[2:3], 0x10 (spilled root constants)
                0xF4080401u, 0xFA000000u, // s_load_dwordx4 s[16:19], s[2:3], 0x0 (spilled root VAs 16, 18)
                0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
                0xBE8C0310u,              // s_mov_b32 s12, s16
                0x880DFF11u, 0x00010000u, // s_or_b32 s13, s17, 0x10000
                0xBE8E03C1u,              // s_mov_b32 s14, -1
                0xBE8F03FFu, 0x11014FACu, // s_mov_b32 s15, 0x11014fac
                0xBE840312u,              // s_mov_b32 s4, s18
                0x8805FF13u, 0x00010000u, // s_or_b32 s5, s19, 0x10000
                0xBE8603C1u,              // s_mov_b32 s6, -1
                0xBE87030Fu,              // s_mov_b32 s7, s15
                0x34020082u,              // v_lshlrev_b32 v1, 2, v0
                0xE0301000u, 0x80030201u, // buffer_load_dword v2, v1, s[12:15], 0 offen
                0xBF8C3F70u,              // s_waitcnt vmcnt(0)
                0x4A040408u,              // v_add_nc_u32 v2, s8, v2
                0xE0701000u, 0x80010201u, // buffer_store_dword v2, v1, s[4:7], 0 offen
                0xBF810000u,              // s_endpgm
            };

            sh::NativeProgram prog{};
            prog.stage = sh::HwStage::cs;
            prog.wave32 = true;
            prog.threadgroup_size = {32, 1, 1};
            prog.compute_pgm_rsrc2 = 0x88u; // 4 user SGPRs + tgid_x_en
            prog.code = spill_code;
            prog.root_layout = {
                rootEntry(sh::root_entry::descriptor, 16, 2, 0),
                rootEntry(sh::root_entry::descriptor, 18, 2, 1),
                rootEntry(sh::root_entry::constants, 20, 4, 2),
            };
            prog.used_resources.resize(2);
            prog.used_resources[0].root_type = sh::root_entry::descriptor;
            prog.used_resources[0].resource_type = 0; // SRV
            prog.used_resources[0].first_user_data_dword = 16;
            prog.used_resources[1].root_type = sh::root_entry::descriptor;
            prog.used_resources[1].resource_type = 3; // UAV
            prog.used_resources[1].first_user_data_dword = 18;

            const auto dec = decodeCase(spill_code, "compute_param_spill");
            if (!dec)
            {
                return false;
            }
            const auto plan =
                sh::analyzeResources(*dec, prog.root_layout, prog.used_resources, prog.compute_pgm_rsrc2);
            const bool spill_ud_ok = plan.user_data.size() == 2 && plan.user_data[0].sgpr == 0 &&
                                     plan.user_data[0].dword == 0 && plan.user_data[1].sgpr == 1 &&
                                     plan.user_data[1].dword == 1;
            const bool any_fallback =
                std::any_of(plan.bindings.begin(), plan.bindings.end(), [](const auto& b) { return b.is_fallback; });
            bool saw_root16 = false;
            bool saw_root18 = false;
            for (const auto& b : plan.bindings)
            {
                if (b.is_root_descriptor && b.user_data_dword == 16u && b.kind == sh::ResourceKind::ssbo_ro)
                {
                    saw_root16 = true;
                }
                if (b.is_root_descriptor && b.user_data_dword == 18u && b.kind == sh::ResourceKind::ssbo_rw)
                {
                    saw_root18 = true;
                }
            }
            if (!spill_ud_ok || any_fallback || !saw_root16 || !saw_root18 || plan.addressTable() == nullptr)
            {
                std::cerr << "[FAIL] compute_param_spill: ud=" << plan.user_data.size()
                          << " fb=" << any_fallback << " r16=" << saw_root16 << " r18=" << saw_root18 << "\n";
                ok = false;
            }
            std::string err;
            auto compiled = sh::compileXboxProgram(prog, &err);
            if (!compiled || !validateSpirvWithTool(compiled->words, "compute_param_spill"))
            {
                std::cerr << "[FAIL] compute_param_spill: compile/validate failed: " << err << "\n";
                ok = false;
            }
        }

        // 2. Runtime-constructed MUBUF V# loaded from an indirect buffer (not a root descriptor):
        //    buffer_load_dword, buffer_load_ubyte_d16_hi, buffer_atomic_add, and buffer_store_dword must lower
        //    through the address table with zero fallback bindings.
        {
            const std::vector<uint32_t> raw_mubuf = {
                0xF4080300u, 0xFA000000u, // s_load_dwordx4 s[12:15], s[0:1], 0x0 (runtime V# from data buffer)
                0xF4080400u, 0xFA000010u, // s_load_dwordx4 s[16:19], s[0:1], 0x10 (runtime V# from data buffer)
                0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
                0x34020082u,              // v_lshlrev_b32 v1, 2, v0
                0xE0301000u, 0x80030201u, // buffer_load_dword v2, v1, s[12:15], 0 offen
                0xE0841003u, 0x80030801u, // buffer_load_ubyte_d16_hi v8, v1, s[12:15], 0 offen offset:3
                0xBF8C3F70u,              // s_waitcnt vmcnt(0)
                0xE0C85000u, 0x80040201u, // buffer_atomic_add v2, v1, s[16:19], 0 offen glc
                0xE0701000u, 0x80040801u, // buffer_store_dword v8, v1, s[16:19], 0 offen
                0xBF810000u,              // s_endpgm
            };

            sh::NativeProgram prog{};
            prog.stage = sh::HwStage::cs;
            prog.wave32 = true;
            prog.threadgroup_size = {32, 1, 1};
            prog.compute_pgm_rsrc2 = 0x84u; // 2 user SGPRs + tgid_x_en
            prog.code = raw_mubuf;
            prog.root_layout = {rootEntry(sh::root_entry::descriptor, 0, 2, 0)};

            const auto dec = decodeCase(raw_mubuf, "raw_mubuf_vsharp");
            if (!dec)
            {
                return false;
            }
            const auto plan =
                sh::analyzeResources(*dec, prog.root_layout, prog.used_resources, prog.compute_pgm_rsrc2);
            const bool any_fallback =
                std::any_of(plan.bindings.begin(), plan.bindings.end(), [](const auto& b) { return b.is_fallback; });
            const auto* ld = plan.findInst((*dec)[4].offset_bytes);
            const auto* ld_sub = plan.findInst((*dec)[5].offset_bytes);
            const auto* atom = plan.findInst((*dec)[7].offset_bytes);
            const auto* st = plan.findInst((*dec)[8].offset_bytes);
            if (any_fallback || plan.addressTable() == nullptr || !ld || !ld->raw_address || !ld_sub ||
                !ld_sub->raw_address || !atom || !atom->raw_address || !st || !st->raw_address)
            {
                std::cerr << "[FAIL] raw_mubuf_vsharp: expected raw_address MUBUF lowering with 0 fallbacks\n";
                ok = false;
            }
            std::string err;
            auto compiled = sh::compileXboxProgram(prog, &err);
            if (!compiled || !validateSpirvWithTool(compiled->words, "raw_mubuf_vsharp"))
            {
                std::cerr << "[FAIL] raw_mubuf_vsharp: compile/validate failed: " << err << "\n";
                ok = false;
            }
        }

        if (ok)
        {
            std::cout << "[PASS] compute_param_spill_and_raw_mubuf (s[0:1] spill ptr, spilled root descriptors, "
                         "raw runtime-V# MUBUF load/sub/atomic/store, spirv-val clean)\n";
        }
        return ok;
    }

    // The compiler spills V#s to lanes of one VGPR (v_writelane_b32) and reloads them (v_readlane_b32) before each
    // access (indirect_diffuse_lighting:CS_ScreenProbes_Inject). Each reload must bind the table slot its lanes
    // came from, and a reloaded V# used as raw words must keep exactly its own fetch.
    // A load next to an SGPR spill VGPR leaves it a pure spill: the load writes only its own dwords (a 2-component
    // sample into v[107:108] beside a spill in v111 made every spill lane a wave operation).
    bool testLaneSpillNeighbours()
    {
        namespace sh = ame::shader;
        auto pure = [](uint32_t load_op) -> std::optional<bool> {
            const std::vector<uint32_t> code = {
                0xD7610005u, 0x00010A00u,   // v_writelane_b32 v5, s0, 5
                load_op,     0x80010400u,   // buffer_load_dword{,x2} v4.., off, s[4:7], 0
                0xBF8C3F70u,                // s_waitcnt vmcnt(0)
                0xD7600001u, 0x00010B05u,   // v_readlane_b32 s1, v5, 5
                0xBF810000u,                // s_endpgm
            };
            const auto dec = decodeCase(code, "lane_spill_neighbours");
            std::string err;
            const auto lifted = dec ? sh::ir::liftProgram(*dec, &err) : std::nullopt;
            if (!lifted) return std::nullopt;
            const auto spills = sh::findLaneSpills(*lifted, sh::ShaderStage::compute, nullptr, true, 8u);
            if (!spills) return std::nullopt;
            return spills->non_pure[5] == 0u;
        };
        const auto one = pure(0xE0300000u); // buffer_load_dword v4
        const auto two = pure(0xE0340000u); // buffer_load_dwordx2 v[4:5]
        if (one != std::optional<bool>{true} || two != std::optional<bool>{false})
        {
            std::cerr << "[FAIL] lane_spill_neighbours: v5 pure after a dword load " << (one ? int(*one) : -1)
                      << ", after a dwordx2 load " << (two ? int(*two) : -1) << "\n";
            return false;
        }
        std::cout << "[PASS] lane_spill_neighbours\n";
        return true;
    }

    bool testLaneSpilledDescriptors()
    {
        namespace sh = ame::shader;
        constexpr auto writelane = [](uint32_t sgpr, uint32_t lane) { return std::array{0xD761000Au, sgpr | ((128u + lane) << 9)}; };
        constexpr auto readlane = [](uint32_t sgpr, uint32_t lane) { return std::array{0xD7600000u | sgpr, 0x10Au | ((128u + lane) << 9)}; };
        std::vector<uint32_t> code = {0xBE810380u}; // s_mov_b32 s1, 0
        auto add = [&](std::initializer_list<uint32_t> words) { code.insert(code.end(), words); };
        auto spill = [&](uint32_t table_off, uint32_t first_lane) {
            add({0xF4080200u, 0xFA000000u | table_off}); // s_load_dwordx4 s[8:11], s[0:1], table_off
            add({0xBF8CC07Fu});                          // s_waitcnt lgkmcnt(0)
            for (uint32_t k = 0; k < 4u; ++k)
            {
                const auto w = writelane(8u + k, first_lane + k); // v_writelane_b32 v10, s[8 + k], first_lane + k
                add({w[0], w[1]});
            }
        };
        auto reload = [&](uint32_t first_lane) {
            for (uint32_t k = 0; k < 4u; ++k)
            {
                const auto w = readlane(12u + k, first_lane + k); // v_readlane_b32 s[12 + k], v10, first_lane + k
                add({w[0], w[1]});
            }
        };
        spill(0x00u, 0u);           // A in lanes 0..3
        spill(0x20u, 4u);           // B in lanes 4..7
        spill(0x40u, 8u);           // C in lanes 8..11
        add({0x34020082u});         // v_lshlrev_b32 v1, 2, v0
        reload(4u);
        add({0xE0301000u, 0x80030201u}); // buffer_load_dword v2, v1, s[12:15], 0 offen (B)
        reload(0u);
        add({0xE0002000u, 0x80030401u}); // buffer_load_format_x v4, v1, s[12:15], 0 idxen (A)
        reload(8u);
        add({0xBF8C3F70u});              // s_waitcnt vmcnt(0)
        add({0xE0701000u, 0x80030201u}); // buffer_store_dword v2, v1, s[12:15], 0 offen (C)
        reload(4u);
        add({0x800CFF0Cu, 0x00000100u}); // s_add_u32 s12, s12, 0x100 (B's base moved: a run-time V#)
        add({0xE0301000u, 0x80030301u}); // buffer_load_dword v3, v1, s[12:15], 0 offen
        reload(8u);
        add({0xBF8C3F70u});              // s_waitcnt vmcnt(0)
        add({0xE0701000u, 0x80030301u}); // buffer_store_dword v3, v1, s[12:15], 0 offen (C)
        add({0xE0701000u, 0x80030401u}); // buffer_store_dword v4, v1, s[12:15], 0 offen (C)
        add({0xBF810000u});              // s_endpgm

        sh::NativeProgram prog{};
        prog.stage = sh::HwStage::cs;
        prog.wave32 = true;
        prog.threadgroup_size = {32, 1, 1};
        prog.compute_pgm_rsrc2 = 0x84u; // 2 user SGPRs + tgid_x_en
        prog.code = code;
        prog.root_layout = {rootEntry(sh::root_entry::table, 0, 1, 0)};
        const auto dec = decodeCase(code, "lane_spilled_descriptors");
        if (!dec)
        {
            return false;
        }
        const auto plan = sh::analyzeResources(*dec, prog.root_layout, prog.used_resources, prog.compute_pgm_rsrc2);
        std::vector<const sh::InstResourceInfo*> fetches;
        std::vector<const sh::InstResourceInfo*> accesses;
        for (const auto& inst : *dec)
        {
            if (inst.enc == sh::gfx10::Encoding::smem) fetches.push_back(plan.findInst(inst.offset_bytes));
            if (inst.enc == sh::gfx10::Encoding::mubuf) accesses.push_back(plan.findInst(inst.offset_bytes));
        }
        auto table_slot = [&](size_t access) -> int64_t {
            const auto* info = accesses[access];
            const auto* b = info != nullptr && info->resolved && !info->raw_address ? plan.findBinding(info->binding) : nullptr;
            return b != nullptr && !b->is_fallback && b->user_data_dword == 0u ? int64_t{b->table_offset_bytes} : -1;
        };
        const bool fetches_ok = fetches.size() == 3u && std::all_of(fetches.begin(), fetches.end(), [](const auto* f) {
                                    return f != nullptr && f->is_descriptor_fetch;
                                });
        // Only B's words are read at run time.
        // The runtime hands them over in the typed buffer table (it reads them anyway to bind B), not the shader
        // through the address table from the heap.
        auto words_slot = [&](size_t fetch) {
            const auto* b = plan.findBinding(fetches[fetch]->binding);
            return b != nullptr ? b->words_table_slot : UINT32_MAX;
        };
        const bool words_ok = fetches_ok && !fetches[0]->loads_descriptor_words && fetches[1]->loads_descriptor_words &&
                              !fetches[2]->loads_descriptor_words && words_slot(0) == UINT32_MAX &&
                              words_slot(1) != UINT32_MAX && words_slot(2) == UINT32_MAX &&
                              plan.descriptorWordsBinding(*fetches[1], 4u) != nullptr;
        const bool raw_ok = accesses.size() == 6u && accesses[3] != nullptr && accesses[3]->raw_address;
        bool ok = fetches_ok && words_ok && raw_ok && table_slot(0) == 0x20 && table_slot(1) == 0x00 &&
                  table_slot(2) == 0x40 && table_slot(4) == 0x40 && table_slot(5) == 0x40 &&
                  std::none_of(plan.bindings.begin(), plan.bindings.end(), [](const auto& b) { return b.is_fallback; });
        if (!ok)
        {
            std::cerr << "[FAIL] lane_spilled_descriptors: plan mismatch (fetches " << fetches_ok << ", words "
                      << words_ok << ", raw " << raw_ok << ", slots";
            for (size_t i = 0; i < accesses.size(); ++i) std::cerr << " " << table_slot(i);
            std::cerr << ")\n";
        }
        std::string err;
        auto compiled = sh::compileXboxProgram(prog, &err);
        if (!compiled || !validateSpirvWithTool(compiled->words, "lane_spilled_descriptors"))
        {
            std::cerr << "[FAIL] lane_spilled_descriptors: compile/validate failed: " << err << "\n";
            ok = false;
        }

        // A V# copied to VGPRs and read back with v_readfirstlane (the head of a waterfall loop over a descriptor
        // the compiler could not prove uniform) is still the table slot.
        {
            const std::vector<uint32_t> broadcast = {
                0xBE810380u,              // s_mov_b32 s1, 0
                0xF4080200u, 0xFA000060u, // s_load_dwordx4 s[8:11], s[0:1], 0x60
                0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
                0x7E280208u,              // v_mov_b32 v20, s8
                0x7E2A0209u,              // v_mov_b32 v21, s9
                0x7E2C020Au,              // v_mov_b32 v22, s10
                0x7E2E020Bu,              // v_mov_b32 v23, s11
                0x34020082u,              // v_lshlrev_b32 v1, 2, v0
                0x7E180514u,              // v_readfirstlane_b32 s12, v20
                0x7E1A0515u,              // v_readfirstlane_b32 s13, v21
                0x7E1C0516u,              // v_readfirstlane_b32 s14, v22
                0x7E1E0517u,              // v_readfirstlane_b32 s15, v23
                0xE0002000u, 0x80030201u, // buffer_load_format_x v2, v1, s[12:15], 0 idxen
                0xBF8C3F70u,              // s_waitcnt vmcnt(0)
                0xE0701000u, 0x80030201u, // buffer_store_dword v2, v1, s[12:15], 0 offen
                0xBF810000u,              // s_endpgm
            };
            const auto bdec = decodeCase(broadcast, "lane_spilled_descriptors_broadcast");
            const auto bplan = bdec ? sh::analyzeResources(*bdec, prog.root_layout, prog.used_resources, prog.compute_pgm_rsrc2)
                                    : sh::ResourcePlan{};
            bool bound = bdec.has_value();
            for (size_t i = 0; bdec && i < bdec->size(); ++i)
            {
                if ((*bdec)[i].enc != sh::gfx10::Encoding::mubuf) continue;
                const auto* info = bplan.findInst((*bdec)[i].offset_bytes);
                const auto* b = info != nullptr && info->resolved ? bplan.findBinding(info->binding) : nullptr;
                bound &= b != nullptr && !b->is_fallback && b->user_data_dword == 0u && b->table_offset_bytes == 0x60u;
            }
            if (!bound)
            {
                std::cerr << "[FAIL] lane_spilled_descriptors: readfirstlane of a V# copied to VGPRs is not bound\n";
                ok = false;
            }
        }
        if (ok)
        {
            std::cout << "[PASS] lane_spilled_descriptors\n";
        }
        return ok;
    }

    bool testWave64HalfMaskCoherenceAndDispatchLimits()
    {
        namespace sh = ame::shader;
        bool ok = true;

        // 1. Wave64 compute shader using 32-bit exec_lo/exec_hi writes, s_bcnt1_i32_b64 exec, glc stores/loads,
        //    s_waitcnt_vscnt null, 0, and device atomic: verify compileXboxCompute (thread-dimension limits enabled)
        //    emits DecorationCoherent, OpMemoryBarrier(ScopeDevice), and validates for both native wave64 and
        //    subgroup32 dual-bank. s_nop 0 and s_waitcnt vmcnt(0) add no barrier (one OpMemoryBarrier, the vscnt's).
        const std::vector<uint32_t> code = {
            0xBE9A107Eu,              // s_bcnt1_i32_b64 s26, exec
            0xBEFE03FFu, 0xFFFF0000u, // s_mov_b32 exec_lo, 0xffff0000
            0xBEFF03FFu, 0xFFFF0000u, // s_mov_b32 exec_hi, 0xffff0000
            0xBEFE0380u,              // s_mov_b32 exec_lo, 0
            0xBEFF03C1u,              // s_mov_b32 exec_hi, -1
            0xBEFE03C1u,              // s_mov_b32 exec_lo, -1
            0x34020082u,              // v_lshlrev_b32_e32 v1, 2, v0
            0x7E04021Au,              // v_mov_b32_e32 v2, s26
            0xBF800000u,              // s_nop 0
            0xDC718000u, 0x00000201u, // global_store_dword v1, v2, s[0:1] glc
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0xBBFD0000u,              // s_waitcnt_vscnt null, 0
            0xDCC98000u, 0x03000201u, // global_atomic_add v3, v1, v2, s[0:1] glc
            0xDC318000u, 0x04000001u, // global_load_dword v4, v1, s[0:1] glc
            0xBF810000u,              // s_endpgm
        };

        sh::NativeProgram prog{};
        prog.stage = sh::HwStage::cs;
        prog.wave32 = false;
        prog.threadgroup_size = {64, 1, 1};
        prog.compute_pgm_rsrc2 = 0x84u; // 2 user SGPRs + tgid_x_en
        prog.code = code;
        prog.root_layout = {rootEntry(sh::root_entry::descriptor, 0, 2, 0)};

        for (const bool subgroup64 : {true, false})
        {
            sh::TargetFeatures feat{};
            feat.subgroup64 = subgroup64;
            std::string err;
            auto compiled = sh::compileXboxCompute(prog, &err, feat);
            const char* label = subgroup64 ? "wave64_coherent_limits_native" : "wave64_coherent_limits_dual";
            if (!compiled || !validateSpirvWithTool(compiled->spirv.words, label))
            {
                std::cerr << "[FAIL] " << label << ": compile/validate failed: " << err << "\n";
                ok = false;
                continue;
            }
            bool saw_coherent = false;
            uint32_t mem_barriers = 0;
            bool saw_limit_cmp = false;
            const auto& w = compiled->spirv.words;
            for (size_t i = 5; i < w.size();)
            {
                const uint16_t op = static_cast<uint16_t>(w[i] & 0xFFFFu);
                const uint16_t wc = static_cast<uint16_t>(w[i] >> 16);
                if (wc == 0) break;
                if (op == spv::OpMemberDecorate && wc >= 4u && w[i + 3] == spv::DecorationCoherent)
                {
                    saw_coherent = true;
                }
                if (op == spv::OpMemoryBarrier)
                {
                    ++mem_barriers;
                }
                if (op == spv::OpULessThan)
                {
                    saw_limit_cmp = true;
                }
                i += wc;
            }
            if (!saw_coherent || mem_barriers != 1u || !saw_limit_cmp)
            {
                std::cerr << "[FAIL] " << label << ": saw_coherent=" << saw_coherent
                          << " mem_barriers=" << mem_barriers << " saw_limit_cmp=" << saw_limit_cmp << "\n";
                ok = false;
            }
        }

        if (ok)
        {
            std::cout << "[PASS] wave64_half_mask_coherence_and_dispatch_limits "
                         "(exec_lo/exec_hi, DecorationCoherent, OpMemoryBarrier, thread limits, native + dual-bank)\n";
        }
        return ok;
    }

    // A wave64 lane reading the LDS slot lane + 32 wrote, with and without an s_barrier between them. Without
    // one the program relies on the wave's LDS operations running in order: half waves would put the writer in
    // another subgroup (CS_AlphaTransmissionBlurGaussianY), so it must stay one dual-banked subgroup with a
    // subgroup barrier after the write. An LDS atomic in place of the write is read the same way.
    bool testWave64LdsLockstep()
    {
        bool ok = true;
        for (const int variant : {0, 1, 2})
        {
            const bool with_barrier = variant == 1;
            const bool atomic = variant == 2;
            std::vector<uint32_t> code = {
                0x34020082u,              // v_lshlrev_b32_e32 v1, 2, v0
                0xDC308000u, 0x02000001u, // global_load_dword v2, v1, s[0:1]
                0xBF8C3F70u,              // s_waitcnt vmcnt(0)
                atomic ? 0xD8000010u : 0xD8340010u, 0x00000201u, // ds_add_u32 / ds_write_b32 v1, v2 offset:16
            };
            if (with_barrier)
            {
                code.push_back(0xBF8A0000u); // s_barrier
            }
            code.insert(code.end(), {
                0xD8D80090u, 0x04000001u, // ds_read_b32 v4, v1 offset:144 (lane + 32)
                0xBF8C007Fu,              // s_waitcnt lgkmcnt(0)
                0xDC708000u, 0x00020401u, // global_store_dword v1, v4, s[2:3]
                0xBF810000u,              // s_endpgm
            });
            const std::string label = with_barrier ? "wave64_lds_barrier_half_wave"
                                      : atomic     ? "wave64_lds_atomic_lockstep_dual"
                                                   : "wave64_lds_lockstep_dual";
            CompileOptions opts{};
            opts.wave32 = false;
            opts.workgroup_size = {64u, 1u, 1u};
            opts.lds_bytes = 512u;
            opts.features.subgroup64 = false;
            opts.features.per_thread = false; // the barrier variant would run per thread
            std::string err;
            const auto compiled = compileGfx10Compute(code, opts, &err);
            if (!compiled || !validateSpirvWithTool(compiled->words, label))
            {
                std::cerr << "[FAIL] " << label << ": compile/validate failed: " << err << "\n";
                ok = false;
                continue;
            }
            uint32_t control_barriers = 0;
            const auto& w = compiled->words;
            for (size_t i = 5; i < w.size();)
            {
                const uint16_t wc = static_cast<uint16_t>(w[i] >> 16);
                if (wc == 0) break;
                if (static_cast<uint16_t>(w[i] & 0xFFFFu) == spv::OpControlBarrier) ++control_barriers;
                i += wc;
            }
            // With the barrier: the s_barrier's workgroup barrier only. Without: the subgroup barrier after the write.
            const bool layout_ok = with_barrier ? (compiled->half_wave && !compiled->dual_bank)
                                                : (compiled->dual_bank && !compiled->half_wave);
            if (!layout_ok || control_barriers != 1u)
            {
                std::cerr << "[FAIL] " << label << ": half_wave=" << compiled->half_wave
                          << " dual_bank=" << compiled->dual_bank << " control_barriers=" << control_barriers << "\n";
                ok = false;
            }
        }
        if (ok)
        {
            std::cout << "[PASS] wave64_lds_lockstep (barrier-less LDS exchange, by a write or an atomic, stays "
                         "dual-banked and synced, s_barrier allows half waves)\n";
        }
        return ok;
    }

    // Typed per-thread IR (shader/tir.hpp): passes on hand-built functions, then lowering through
    // compileGraphicsStage with the IR switched on, compared with the emitter's module.
    namespace tir_case
    {
        using namespace ame::shader::tir;

        uint32_t spv(Function& fn, uint32_t block, uint32_t opcode, Type t, std::vector<uint32_t> ops)
        {
            return fn.add(Op::spv, t, block, std::move(ops), opcode);
        }

        // The integer and logic operations a lifted query's flags are computed with, every user data word holding g
        // (~0 for anything else).
        uint32_t evalU32(const Function& fn, uint32_t v, uint32_t g)
        {
            const Inst& i = fn.at(v);
            if (i.op == Op::constant) return i.a;
            if (i.op == Op::user_data) return g;
            if (i.op != Op::spv) return ~0u;
            auto x = [&](size_t k) { return evalU32(fn, i.operands[k], g); };
            switch (i.a)
            {
            case spv::OpBitwiseAnd: return x(0) & x(1);
            case spv::OpBitwiseOr: return x(0) | x(1);
            case spv::OpIEqual: return x(0) == x(1) ? 1u : 0u;
            case spv::OpINotEqual: return x(0) != x(1) ? 1u : 0u;
            case spv::OpSelect: return x(0) != 0u ? x(1) : x(2);
            case spv::OpLogicalNot: return x(0) != 0u ? 0u : 1u;
            case spv::OpLogicalAnd: return x(0) != 0u && x(1) != 0u ? 1u : 0u;
            default: return ~0u;
            }
        }

        uint32_t out(Function& fn, uint32_t block, uint32_t value, uint32_t comp = 0)
        {
            return fn.add(Op::output, kVoid, block, {fn.constB1(true), value}, static_cast<uint32_t>(OutputKind::mrt), 0u,
                          comp);
        }

        bool check(bool cond, std::string_view name, const Function& fn)
        {
            if (cond)
            {
                std::cout << "[PASS] " << name << "\n";
                return true;
            }
            std::cerr << "[FAIL] " << name << "\n" << dump(fn) << "\n";
            return false;
        }

        // Interface decorations (locations, built-ins, descriptor slots) of a module, as text lines.
        std::vector<std::string> interfaceLines(const std::vector<uint32_t>& words)
        {
            std::vector<std::string> lines;
            const std::string text = ame::shader::disassembleSpirv(words);
            size_t at = 0;
            while (at < text.size())
            {
                const size_t end = std::min(text.find('\n', at), text.size());
                const std::string line = text.substr(at, end - at);
                if (line.find("OpDecorate") != std::string::npos &&
                    (line.find("Location") != std::string::npos || line.find("BuiltIn") != std::string::npos ||
                     line.find("DescriptorSet") != std::string::npos || line.find(" Binding") != std::string::npos ||
                     line.find("Flat") != std::string::npos || line.find("NoPerspective") != std::string::npos ||
                     line.find("Centroid") != std::string::npos))
                {
                    lines.push_back(line);
                }
                at = end + 1;
            }
            std::sort(lines.begin(), lines.end());
            return lines;
        }
    } // namespace tir_case

    bool testTir()
    {
        using namespace tir_case;
        bool ok = true;

        // 1. Simplify: a bitcast round trip disappears; lane 0's bit of `live & ~exec` (two selects of constants
        //    combined as words) becomes `a && !b`.
        {
            Function fn{};
            fn.blocks.resize(1);
            const uint32_t x = fn.add(Op::attr, kF32, 0, {}, 0, 0, 0);
            const uint32_t u = spv(fn, 0, spv::OpBitcast, kU32, {x});
            const uint32_t f = spv(fn, 0, spv::OpBitcast, kF32, {u});
            const uint32_t o1 = out(fn, 0, f);
            const uint32_t a = fn.add(Op::helper, kB1, 0);
            const uint32_t b = fn.add(Op::front_facing, kB1, 0);
            const uint32_t sa = spv(fn, 0, spv::OpSelect, kU32, {a, fn.constU32(1u), fn.constU32(0u)});
            const uint32_t sb = spv(fn, 0, spv::OpSelect, kU32, {b, fn.constU32(0xFFFFFFFEu), fn.constU32(0xFFFFFFFFu)});
            const uint32_t w = spv(fn, 0, spv::OpBitwiseAnd, kU32, {sa, sb});
            const uint32_t bit = spv(fn, 0, spv::OpBitwiseAnd, kU32, {w, fn.constU32(1u)});
            const uint32_t ne = spv(fn, 0, spv::OpINotEqual, kB1, {bit, fn.constU32(0u)});
            const uint32_t o2 = out(fn, 0, spv(fn, 0, spv::OpSelect, kF32, {ne, fn.constF32(1.0f), fn.constF32(0.0f)}), 1u);
            optimize(fn);
            const Inst& sel = fn.at(fn.at(o2).operands[1]);
            const Inst& cond = fn.at(sel.operands[0]);
            const bool good = fn.at(o1).operands[1] == x && cond.op == Op::spv && cond.a == spv::OpLogicalAnd &&
                              cond.operands[0] == a && fn.at(cond.operands[1]).a == spv::OpLogicalNot &&
                              fn.at(cond.operands[1]).operands[0] == b;
            ok &= check(good, "tir_simplify_bitcast_and_mask_words", fn);
        }

        // 2. Phi retyping: f32 values carried across a merge as the u32 register default come out as an f32 phi
        //    with no bitcast left.
        {
            Function fn{};
            fn.blocks.resize(4);
            const uint32_t c = fn.add(Op::helper, kB1, 0);
            fn.blocks[0].succ = {1u, 2u};
            fn.blocks[0].cond = c;
            fn.addEdge(0, 1);
            fn.addEdge(0, 2);
            const uint32_t u1 = spv(fn, 1, spv::OpBitcast, kU32, {fn.add(Op::attr, kF32, 1, {}, 0, 0, 0)});
            const uint32_t u2 = spv(fn, 2, spv::OpBitcast, kU32, {fn.add(Op::attr, kF32, 2, {}, 0, 1, 0)});
            fn.blocks[1].succ = {3u, kNone};
            fn.blocks[2].succ = {3u, kNone};
            fn.addEdge(1, 3);
            fn.addEdge(2, 3);
            const uint32_t phi = fn.add(Op::phi, kU32, 3, {u1, u2});
            const uint32_t o = out(fn, 3, spv(fn, 3, spv::OpBitcast, kF32, {phi}));
            optimize(fn);
            bool bitcasts = false;
            for (const Block& bl : fn.blocks)
            {
                for (const uint32_t v : bl.insts) bitcasts |= fn.at(v).op == Op::spv && fn.at(v).a == spv::OpBitcast;
            }
            const bool good = !bitcasts && fn.at(o).operands[1] == phi && fn.at(phi).type == kF32 && verify(fn).empty();
            ok &= check(good, "tir_phi_retype", fn);
        }

        // 3. Branch facts: below the edge `c` took, `c` is true, so a select on it folds and a second branch on it
        //    becomes a jump (its other target unreachable).
        {
            Function fn{};
            fn.blocks.resize(5);
            const uint32_t c = fn.add(Op::helper, kB1, 0);
            const uint32_t x = fn.add(Op::attr, kF32, 0, {}, 0, 0, 0);
            const uint32_t y = fn.add(Op::attr, kF32, 0, {}, 0, 1, 0);
            fn.blocks[0].succ = {1u, 2u};
            fn.blocks[0].cond = c;
            fn.addEdge(0, 1);
            fn.addEdge(0, 2);
            const uint32_t s = spv(fn, 1, spv::OpSelect, kF32, {c, x, y});
            const uint32_t o = out(fn, 1, s);
            fn.blocks[1].succ = {3u, 4u};
            fn.blocks[1].cond = c;
            fn.addEdge(1, 3);
            fn.addEdge(1, 4);
            optimize(fn);
            const bool good = fn.at(o).operands[1] == x && fn.blocks[1].succ[1] == kNone && fn.blocks[1].succ[0] == 3u &&
                              !fn.blocks[4].reachable && fn.blocks[2].reachable;
            ok &= check(good, "tir_branch_facts_fold", fn);
        }

        // 4. Value numbering across dominating blocks, dead code removal.
        {
            Function fn{};
            fn.blocks.resize(2);
            const uint32_t x = fn.add(Op::attr, kF32, 0, {}, 0, 0, 0);
            const uint32_t y = fn.add(Op::attr, kF32, 0, {}, 0, 1, 0);
            const uint32_t a1 = spv(fn, 0, spv::OpFAdd, kF32, {x, y});
            const uint32_t dead = spv(fn, 0, spv::OpFMul, kF32, {x, y});
            fn.blocks[0].succ = {1u, kNone};
            fn.addEdge(0, 1);
            const uint32_t a2 = spv(fn, 1, spv::OpFAdd, kF32, {x, y});
            const uint32_t o = out(fn, 1, a2);
            optimize(fn);
            const bool good = fn.at(o).operands[1] == a1 && fn.at(dead).op == Op::nop && fn.at(a2).op == Op::nop;
            ok &= check(good, "tir_value_numbering_dce", fn);
        }

        // 4b. Carries: a constant IAddCarry folds, and so does the carry of a sum its operands' bounds keep below
        //     2^32 (the high word of a code table address stays the s_getpc_b64 constant); an unbounded one stays.
        {
            Function fn{};
            fn.blocks.resize(1);
            const Type pair{Scalar::u32pair, 1u};
            auto part = [&](uint32_t p, uint32_t k) {
                const uint32_t e = spv(fn, 0, spv::OpCompositeExtract, kU32, {p});
                fn.at(e).lits = {k};
                return e;
            };
            auto store = [&](uint32_t idx, uint32_t val) { fn.add(Op::buf_store, kVoid, 0, {fn.constB1(true), idx, val}); };
            const uint32_t x = fn.add(Op::user_data, kU32, 0, {}, 0);
            const uint32_t kp = spv(fn, 0, spv::OpIAddCarry, pair, {fn.constU32(0xFFFFFFFFu), fn.constU32(2u)});
            store(part(kp, 0), part(kp, 1));
            const uint32_t small = spv(fn, 0, spv::OpShiftLeftLogical, kU32, {spv(fn, 0, spv::OpBitwiseAnd, kU32, {x, fn.constU32(1u)}), fn.constU32(3u)});
            const uint32_t bp = spv(fn, 0, spv::OpIAddCarry, pair, {small, fn.constU32(0xFFFFFFF7u)});
            store(part(bp, 0), part(bp, 1));
            const uint32_t up = spv(fn, 0, spv::OpIAddCarry, pair, {x, fn.constU32(0xFFFFFFF7u)});
            const uint32_t unbounded = part(up, 1);
            store(fn.constU32(0u), unbounded);
            simplify(fn);
            std::vector<const Inst*> stores;
            for (const uint32_t v : fn.blocks[0].insts)
            {
                if (fn.at(v).op == Op::buf_store) stores.push_back(&fn.at(v));
            }
            const Inst& sum = fn.at(stores[1]->operands[1]);
            const bool good = stores.size() == 3u && fn.constBits(stores[0]->operands[1]) == 1u &&
                              fn.constBits(stores[0]->operands[2]) == 1u && fn.constBits(stores[1]->operands[2]) == 0u &&
                              sum.op == Op::spv && sum.a == spv::OpIAdd && stores[2]->operands[2] == unbounded &&
                              verify(fn).empty();
            ok &= check(good, "tir_carry_bounds_fold", fn);
        }

        // 4c. Loads of one address share a value unless a write of the invocation can come between them: a store
        //     in between, or in a loop the second load follows. A loop without writes keeps them shared.
        {
            for (const bool write_in_loop : {false, true})
            {
                Function fn{};
                fn.blocks.resize(4); // 0 -> 1 (loop header) -> 2 (body) -> 1, 1 -> 3
                const uint32_t t = fn.constB1(true);
                const uint32_t idx = fn.constU32(5u);
                const uint32_t l0 = fn.add(Op::buf_load, kU32, 0, {t, idx});
                const uint32_t l1 = fn.add(Op::buf_load, kU32, 0, {t, idx});
                fn.add(Op::buf_store, kVoid, 0, {t, fn.constU32(9u), l1});
                const uint32_t l2 = fn.add(Op::buf_load, kU32, 0, {t, idx});
                fn.blocks[0].succ = {1u, kNone};
                fn.addEdge(0, 1);
                const uint32_t c = fn.add(Op::helper, kB1, 1);
                fn.blocks[1].succ = {2u, 3u};
                fn.blocks[1].cond = c;
                fn.addEdge(1, 2);
                fn.addEdge(1, 3);
                if (write_in_loop) fn.add(Op::buf_store, kVoid, 2, {t, fn.constU32(7u), fn.constU32(1u)});
                fn.blocks[2].succ = {1u, kNone};
                fn.addEdge(2, 1);
                const uint32_t l3 = fn.add(Op::buf_load, kU32, 3, {t, idx});
                fn.add(Op::buf_store, kVoid, 3, {t, l0, l3});
                fn.add(Op::buf_store, kVoid, 3, {t, l2, l2});
                valueNumber(fn);
                const bool l3_kept = fn.at(l3).op != Op::nop;
                const bool good = fn.at(l1).op == Op::nop && fn.at(l2).op != Op::nop && l3_kept == write_in_loop &&
                                  verify(fn).empty();
                ok &= check(good, write_in_loop ? "tir_load_numbering_loop_write" : "tir_load_numbering_loop", fn);
            }
        }

        // 4b'. A GLC load (buf_load kCoherentRead, guest_load kGuestCoherent) in a loop without writes, after a GLC load
        //      of the same address: it reads what other waves wrote meanwhile (a spin wait), so it stays.
        for (const bool guest : {false, true})
        {
            Function fn{};
            fn.blocks.resize(3); // 0 -> 1 (loop) -> 1, 1 -> 2
            const uint32_t t = fn.constB1(true);
            const uint32_t idx = fn.constU32(5u);
            auto load = [&](uint32_t b, bool coherent) {
                if (!guest)
                {
                    const uint32_t l = fn.add(Op::buf_load, kU32, b, {t, idx});
                    if (coherent) fn.at(l).d |= kCoherentRead;
                    return l;
                }
                return fn.add(Op::guest_load, kU32, b, {t, idx, idx, idx, t}, 1u, coherent ? kGuestCoherent : 0u);
            };
            const uint32_t l0 = load(0, true);
            fn.blocks[0].succ = {1u, kNone};
            fn.addEdge(0, 1);
            const uint32_t l1 = load(1, true);
            const uint32_t c = spv(fn, 1, spv::OpIEqual, kB1, {l1, fn.constU32(0u)});
            fn.blocks[1].succ = {1u, 2u};
            fn.blocks[1].cond = c;
            fn.addEdge(1, 1);
            fn.addEdge(1, 2);
            fn.add(Op::buf_store, kVoid, 2, {t, l0, l1});
            valueNumber(fn);
            ok &= check(fn.at(l1).op != Op::nop && verify(fn).empty(),
                        guest ? "tir_load_numbering_glc_guest" : "tir_load_numbering_glc", fn);
        }

        // 4c1. A typed buffer element read with uniform operands (buffer_load_format_x of an SGPR index) is the same
        //      in every lane: v_readfirstlane_b32 of it (one lane's value as a bitwise-or reduction) is the value.
        //      An index that varies keeps the reduction.
        for (const bool uniform : {true, false})
        {
            Function fn{};
            fn.blocks.resize(1);
            const uint32_t t = fn.constB1(true);
            const uint32_t index = uniform ? fn.add(Op::user_data, kU32, 0, {}, 0) : fn.add(Op::local_id, kU32, 0, {}, 0);
            const uint32_t el = fn.add(Op::typed_load, vec(kU32, 4u), 0, {t, fn.constU32(1u), index, fn.constU32(0u)}, 3u);
            const uint32_t x = spv(fn, 0, spv::OpCompositeExtract, kU32, {el});
            fn.at(x).lits = {0u};
            const uint32_t first = spv(fn, 0, spv::OpIEqual, kB1, {fn.add(Op::lane_id, kU32, 0), fn.constU32(0u)});
            const uint32_t r = fn.add(Op::reduce, kU32, 0, {spv(fn, 0, spv::OpSelect, kU32, {first, x, fn.constU32(0u)})},
                                      spv::OpGroupNonUniformBitwiseOr);
            const uint32_t store = fn.add(Op::buf_store, kVoid, 0, {t, fn.constU32(0u), r});
            optimize(fn);
            const bool good = (fn.at(store).operands[2] == x) == uniform && verify(fn).empty();
            ok &= check(good, uniform ? "tir_typed_load_uniform_first_lane" : "tir_typed_load_varying_first_lane", fn);
        }

        // 4c2. An EXEC-masked write in a loop (v = select(e, x, v) with e = live && c, live narrowed each turn): its
        //      old value is read only where a lane has left the loop, and only by the write itself. Read under e
        //      alone (a store under e, a store in the block the branch on e enters, an EXEC-narrowed select), it
        //      becomes x and the loop carries nothing; read after the loop, by a store of every lane or by a wave
        //      operation, it keeps the old value.
        {
            enum class Reader : uint8_t { exec_store, branch_store, narrowed_select, after_loop, ballot };
            for (const Reader reader : {Reader::exec_store, Reader::branch_store, Reader::narrowed_select,
                                        Reader::after_loop, Reader::ballot})
            {
                Function fn{};
                // 0 -> 1 (header) -> 2 -> 3 (latch) -> 1, 1 -> 4; with branch_store 2 -> 5 -> 3 where e holds
                fn.blocks.resize(reader == Reader::branch_store ? 6u : 5u);
                const uint32_t t = fn.constB1(true);
                fn.blocks[0].succ = {1u, kNone};
                fn.addEdge(0, 1);
                const uint32_t live = fn.add(Op::phi, kB1, 1, {t, 0u});
                const uint32_t v = fn.add(Op::phi, kU32, 1, {fn.constU32(0u), 0u});
                const uint32_t x = fn.add(Op::user_data, kU32, 1, {}, 0);
                const uint32_t c = spv(fn, 1, spv::OpULessThan, kB1, {x, fn.add(Op::local_id, kU32, 1, {}, 0)});
                const uint32_t e = spv(fn, 1, spv::OpLogicalAnd, kB1, {live, c});
                const uint32_t w = spv(fn, 1, spv::OpSelect, kU32, {e, x, v});
                fn.at(w).d = kExecSelect;
                const uint32_t any = fn.add(Op::any, kB1, 1, {live});
                fn.blocks[1].succ = {2u, 4u};
                fn.blocks[1].cond = any;
                fn.addEdge(1, 2);
                fn.addEdge(1, 4);
                const uint32_t sum = spv(fn, 2, spv::OpIAdd, kU32, {w, fn.constU32(1u)});
                switch (reader)
                {
                case Reader::exec_store: fn.add(Op::buf_store, kVoid, 2, {e, fn.constU32(1u), sum}); break;
                case Reader::branch_store: break;
                case Reader::narrowed_select:
                {
                    const uint32_t e2 = spv(fn, 2, spv::OpLogicalAnd, kB1, {e, fn.add(Op::helper, kB1, 2)});
                    fn.add(Op::buf_store, kVoid, 2, {e2, fn.constU32(1u), spv(fn, 2, spv::OpSelect, kU32, {e2, sum, w})});
                    break;
                }
                case Reader::after_loop: fn.add(Op::buf_store, kVoid, 4, {t, fn.constU32(1u), w}); break;
                case Reader::ballot:
                    fn.add(Op::buf_store, kVoid, 2, {t, fn.constU32(1u), fn.add(Op::ballot, kU32, 2, {spv(fn, 2, spv::OpIEqual, kB1, {sum, fn.constU32(3u)})})});
                    break;
                }
                if (reader == Reader::branch_store)
                {
                    fn.blocks[2].succ = {5u, 3u};
                    fn.blocks[2].cond = e;
                    fn.addEdge(2, 5);
                    fn.addEdge(2, 3);
                    fn.add(Op::buf_store, kVoid, 5, {t, fn.constU32(1u), sum});
                    fn.blocks[5].succ = {3u, kNone};
                    fn.addEdge(5, 3);
                }
                else
                {
                    fn.blocks[2].succ = {3u, kNone};
                    fn.addEdge(2, 3);
                }
                fn.blocks[3].succ = {1u, kNone};
                fn.addEdge(3, 1);
                fn.at(live).operands[1] = spv(fn, 3, spv::OpLogicalAnd, kB1, {live, spv(fn, 3, spv::OpLogicalNot, kB1, {c})});
                fn.at(v).operands[1] = w;
                optimize(fn);
                const bool folded = reader != Reader::after_loop && reader != Reader::ballot;
                const bool good = (fn.at(w).op == Op::nop) == folded && (fn.at(v).op == Op::nop) == folded &&
                                  verify(fn).empty();
                static constexpr const char* kNames[] = {"tir_exec_select_read_under_exec", "tir_exec_select_read_in_branch",
                                                         "tir_exec_select_read_narrowed", "tir_exec_select_read_after_loop",
                                                         "tir_exec_select_read_by_ballot"};
                ok &= check(good, kNames[static_cast<size_t>(reader)], fn);
            }
        }

        // 4c3. Selects read only under their condition: the address of an LDS load under p, select(p, i, 0), becomes i
        //      unless the target keeps address selects (RADV, TargetFeatures::keep_address_selects); the value of a
        //      store under p, select(p, x, y), becomes x on both targets.
        for (const bool keep : {false, true})
        {
            Function fn{};
            fn.blocks.resize(1);
            fn.keep_address_selects = keep;
            const uint32_t t = fn.constB1(true);
            const uint32_t x = fn.add(Op::user_data, kU32, 0, {}, 0);
            const uint32_t y = fn.add(Op::user_data, kU32, 0, {}, 1);
            const uint32_t id = fn.add(Op::local_id, kU32, 0, {}, 0);
            const uint32_t p = spv(fn, 0, spv::OpULessThan, kB1, {id, x});
            const uint32_t address = spv(fn, 0, spv::OpSelect, kU32, {p, id, fn.constU32(0u)});
            const uint32_t load = fn.add(Op::lds_load, kU32, 0, {p, address});
            fn.add(Op::buf_store, kVoid, 0, {t, id, spv(fn, 0, spv::OpSelect, kU32, {p, load, y})});
            const uint32_t value = spv(fn, 0, spv::OpSelect, kU32, {p, x, y});
            const uint32_t store = fn.add(Op::buf_store, kVoid, 0, {p, fn.constU32(1u), value});
            optimize(fn);
            const bool good = (fn.at(load).operands[1] == id) == !keep && fn.at(store).operands[2] == x &&
                              verify(fn).empty();
            ok &= check(good, keep ? "tir_select_address_kept_radv" : "tir_select_address_folded_nvidia", fn);
        }

        // 4d. Ray tracing: a loop around an intersect site is one traversal; its extent and origin are traced back to
        //     their entry values, the T it exports is recognised as the hit T, and cutting it leaves the header with a native ray query whose getter replaces
        //     the value the loop computed, in TIR and in the lifted program's CFG.
        {
            Function fn{};
            fn.blocks.resize(4); // 0 -> 1 (header) -> 2 (intersect) -> 1, 1 -> 3
            const uint32_t t = fn.constB1(true);
            const uint32_t root = fn.add(Op::user_data, kU32, 0, {}, 0);
            const uint32_t ox = spv(fn, 0, spv::OpBitcast, kF32, {fn.add(Op::user_data, kU32, 0, {}, 1)});
            const uint32_t tmax = fn.constF32(100.0f);
            fn.blocks[0].succ = {1u, kNone};
            fn.addEdge(0, 1);
            const uint32_t node = fn.add(Op::phi, kU32, 1, {root, 0u});
            const uint32_t tcur = fn.add(Op::phi, kF32, 1, {tmax, 0u});
            const uint32_t more = spv(fn, 1, spv::OpINotEqual, kB1, {node, fn.constU32(0xFFFFFFFFu)});
            fn.blocks[1].succ = {2u, 3u};
            fn.blocks[1].cond = more;
            fn.addEdge(1, 2);
            fn.addEdge(1, 3);
            const uint32_t one = fn.constF32(1.0f);
            const uint32_t k0 = fn.constU32(0u);
            const uint32_t r = fn.add(Op::bvh, vec(kU32, 4u), 2,
                                      {t, k0, k0, k0, k0, node, k0, tcur, ox, one, one, one, one, one, one, one}, 1u);
            auto part = [&](uint32_t k) {
                const uint32_t e = spv(fn, 2, spv::OpCompositeExtract, kU32, {r});
                fn.at(e).lits = {k};
                return e;
            };
            const uint32_t next = part(0u);
            const uint32_t rcp = spv(fn, 2, spv::OpFDiv, kF32, {one, spv(fn, 2, spv::OpBitcast, kF32, {part(1u)})});
            const uint32_t hit_t = spv(fn, 2, spv::OpFMul, kF32, {spv(fn, 2, spv::OpBitcast, kF32, {part(0u)}), rcp});
            const uint32_t closer = spv(fn, 2, spv::OpFOrdLessThan, kB1, {hit_t, tcur});
            const uint32_t tnew = spv(fn, 2, spv::OpSelect, kF32, {closer, hit_t, tcur});
            fn.blocks[2].succ = {1u, kNone};
            fn.addEdge(2, 1);
            fn.at(node).operands[1] = next;
            fn.at(tcur).operands[1] = tnew;
            const uint32_t store = fn.add(Op::buf_store, kVoid, 3, {t, k0, spv(fn, 3, spv::OpBitcast, kU32, {tcur})});

            ame::shader::ir::Program prog{};
            prog.has_branches = true;
            prog.blocks.resize(4);
            for (uint32_t b = 0; b < 4; ++b)
            {
                prog.blocks[b].id = b;
                ame::shader::ir::Instruction last{};
                last.op = b == 1u ? ame::shader::ir::OpKind::cbranch_scc1 : ame::shader::ir::OpKind::branch;
                last.target_block = b == 1u ? 3u : 1u;
                prog.blocks[b].fallthrough_block = b == 1u ? std::optional<uint32_t>(2u) : std::nullopt;
                prog.blocks[b].insts.push_back(last);
            }
            prog.blocks[3].insts.back().op = ame::shader::ir::OpKind::nop;
            prog.blocks[3].ends_with_endpgm = true;

            const std::vector<Traversal> found = findTraversals(fn);
            bool good = found.size() == 1u && found[0].header == 1u && found[0].blocks == std::vector<uint32_t>{1u, 2u} &&
                        found[0].exits == std::vector<uint32_t>{3u} && found[0].sites == std::vector<uint32_t>{r} &&
                        found[0].shape == TraversalShape::short_stack && traversalExit(fn, found[0]) == 3u;
            if (good)
            {
                const Dominators dom(fn);
                good = entryValue(fn, dom, found[0], tcur) == tmax && entryValue(fn, dom, found[0], ox) == ox &&
                       entryValue(fn, dom, found[0], next) == std::nullopt;
                const std::vector<LiveOut> outs = classifyLiveOuts(fn, found[0], found);
                good = good && outs.size() == 1u && outs[0].value == tcur && outs[0].kind == LiveOutKind::hit_t;
            }
            uint32_t trace = 0;
            uint32_t got = 0;
            if (good)
            {
                good = cutTraversal(
                    fn, prog, found[0],
                    [&](uint32_t h) {
                        trace = fn.add(Op::rq_trace, kVoid, h,
                                       {t, root, k0, k0, fn.constU32(0xFFu), ox, one, one, fn.constF32(0.0f), one, one, one,
                                        tmax},
                                       0u);
                    },
                    [&](uint32_t h, uint32_t v) {
                        got = v;
                        return fn.add(Op::rq_get, kF32, h, {t}, 0u, static_cast<uint32_t>(RqGet::t), 1u);
                    },
                    nullptr);
            }
            optimize(fn);
            if (good)
            {
                const Inst& stored = fn.at(fn.at(store).operands[2]);
                const Inst& getter = fn.at(stored.operands[0]);
                const auto& hdr = prog.blocks[1].insts.back();
                good = got == tcur && fn.at(trace).op == Op::rq_trace && getter.op == Op::rq_get &&
                       fn.at(r).op == Op::nop && fn.blocks[1].succ[0] == 3u && fn.blocks[1].succ[1] == kNone &&
                       fn.blocks[3].preds == std::vector<uint32_t>{1u} && fn.blocks[2].insts.empty() &&
                       hdr.op == ame::shader::ir::OpKind::branch && hdr.target_block == 3u && verify(fn).empty();
            }
            ok &= check(good, "tir_traversal_cut", fn);
        }

        // 4e. A native ray query driven from the CFG (the lift's form): rq_init, a Proceed loop whose body confirms
        //     candidates closer than the committed T, committed getters after it. The passes keep every query op and
        //     do not merge the committed T read before Proceed with the one after it; the module validates, with
        //     the TLAS address looked up in the acceleration structure table.
        {
            namespace sh = ame::shader;
            Function fn{};
            fn.stage = sh::ShaderStage::compute;
            fn.blocks.resize(4); // 0 -> 1 (Proceed) -> 2 (candidate) -> 1, 1 -> 3
            const uint32_t t = fn.constB1(true);
            const uint32_t va_lo = fn.add(Op::buf_load, kU32, 0, {t, fn.constU32(0u)}, 0u);
            const uint32_t va_hi = fn.add(Op::buf_load, kU32, 0, {t, fn.constU32(1u)}, 0u);
            const uint32_t zero = fn.constF32(0.0f);
            const uint32_t one = fn.constF32(1.0f);
            const uint32_t init = fn.add(Op::rq_init, kVoid, 0,
                                         {t, va_lo, va_hi, fn.constU32(0u), fn.constU32(0xFFu), zero, zero, zero,
                                          fn.constF32(0.001f), zero, zero, one, fn.constF32(100.0f)},
                                         0u);
            fn.blocks[0].succ = {1u, kNone};
            fn.addEdge(0, 1);
            auto committed_t = [&](uint32_t b) {
                return fn.add(Op::rq_get, kF32, b, {t}, 0u, static_cast<uint32_t>(RqGet::t), 1u);
            };
            const uint32_t before = committed_t(1);
            const uint32_t more = fn.add(Op::rq_proceed, kB1, 1, {t}, 0u);
            const uint32_t after = committed_t(1);
            fn.blocks[1].succ = {2u, 3u};
            fn.blocks[1].cond = more;
            fn.addEdge(1, 2);
            fn.addEdge(1, 3);
            const uint32_t cand = fn.add(Op::rq_get, kF32, 2, {t}, 0u, static_cast<uint32_t>(RqGet::t), 0u);
            const uint32_t closer = spv(fn, 2, spv::OpFOrdLessThan, kB1, {cand, before});
            const uint32_t confirm = fn.add(Op::rq_confirm, kVoid, 2, {closer}, 0u);
            fn.blocks[2].succ = {1u, kNone};
            fn.addEdge(2, 1);
            const uint32_t type = fn.add(Op::rq_get, kU32, 3, {t}, 0u, static_cast<uint32_t>(RqGet::type), 1u);
            const uint32_t front = fn.add(Op::rq_get, kB1, 3, {t}, 0u, static_cast<uint32_t>(RqGet::front_face), 1u);
            fn.add(Op::buf_store, kVoid, 3, {t, fn.constU32(2u), spv(fn, 3, spv::OpBitcast, kU32, {after})}, 0u);
            fn.add(Op::buf_store, kVoid, 3, {t, fn.constU32(3u), type}, 0u);
            fn.add(Op::buf_store, kVoid, 3, {front, fn.constU32(4u), fn.constU32(1u)}, 0u);
            const uint32_t terminate = fn.add(Op::rq_terminate, kVoid, 3, {t}, 0u);

            sh::ir::Program prog{};
            prog.has_branches = true;
            prog.blocks.resize(4);
            for (uint32_t b = 0; b < 4; ++b)
            {
                prog.blocks[b].id = b;
                sh::ir::Instruction last{};
                last.op = b == 1u ? sh::ir::OpKind::cbranch_scc1 : sh::ir::OpKind::branch;
                last.target_block = b == 1u ? 2u : 1u;
                prog.blocks[b].fallthrough_block = b == 1u ? std::optional<uint32_t>(3u) : std::nullopt;
                prog.blocks[b].insts.push_back(last);
            }
            prog.blocks[3].insts.back().op = sh::ir::OpKind::nop;
            prog.blocks[3].ends_with_endpgm = true;

            optimize(fn);
            bool good = verify(fn).empty() && fn.at(init).op == Op::rq_init && fn.at(more).op == Op::rq_proceed &&
                        fn.at(before).op == Op::rq_get && fn.at(after).op == Op::rq_get &&
                        fn.at(confirm).op == Op::rq_confirm && fn.at(terminate).op == Op::rq_terminate &&
                        fn.blocks[1].cond == more;

            sh::ResourcePlan plan{};
            plan.oracle_abi = false;
            sh::ResourceBinding out_buf{};
            out_buf.binding = 0;
            out_buf.kind = sh::ResourceKind::ssbo_rw;
            plan.bindings.push_back(out_buf);
            const uint32_t table = sh::addAsTableBinding(plan);
            good = good && table == 1u && sh::addAsTableBinding(plan) == 1u && plan.bindings.size() == 2u &&
                   plan.asTable() == &plan.bindings[1] && plan.asTable()->kind == sh::ResourceKind::ssbo_ro;
            if (good)
            {
                CompileOptions opts{};
                opts.stage = sh::ShaderStage::compute;
                Decline decline{};
                const auto words = sh::tir::emitSpirv(fn, prog, opts, plan, &decline);
                good = words.has_value() && validateSpirvWithTool(*words, "tir_ray_query_cfg");
                if (good)
                {
                    const std::string text = sh::disassembleSpirv(*words);
                    for (const char* want : {"OpRayQueryInitializeKHR", "OpRayQueryProceedKHR",
                                             "OpRayQueryConfirmIntersectionKHR", "OpRayQueryTerminateKHR",
                                             "OpConvertUToAccelerationStructureKHR", "as_lookup", "ray_query_valid"})
                    {
                        good = good && text.find(want) != std::string::npos;
                    }
                    if (!good) std::cerr << text << "\n";
                }
                else if (!words)
                {
                    std::cerr << "tir_ray_query_cfg: " << decline.reason << "\n";
                }
            }
            ok &= check(good, "tir_ray_query_cfg", fn);
        }

        // 4f. A ShortStack traversal without any-hit code lifts: one per-lane loop whose node pointer starts at the
        //     TLAS header's root, pending leaf pointer, packed state from the instance flags, instance mask test,
        //     and a commit with ACCEPT_FIRST_HIT. The query traces opaque and first-hit with the folded mask, and
        //     the committed leaf pointer read after the loop comes from the shadow tables.
        //     With XDXR_ENABLE_ITERATION_LIMIT the step counter is compared with the limit in the loop: the
        //     default (a constant) and a limit the title sets lift, taken as never reached (the lift says so); a
        //     count read after the loop as data (CurrentNumIterations) declines; a test of it against the limit
        //     (count > 65534 where the loop goes on while 65535 > count) is decided for a count below the limit,
        //     and the lift notes it, while count > 100 is data. A count that reaches a read only through branches that contradict
        //     each other (a register the compiler shares between paths) is not read, nor one an EXEC select drops
        //     for the lanes that trace: the walk entered on c, select(c, 0, count) after it. The instance test with the
        //     full mask is InstanceIDAndMask > 0xFFFFFF, and the flags may come from a second load of the instance
        //     node: the loop writes no memory, so it reads the metadata word. A walk a wave-decided branch enters
        //     (EXEC the intersect's predicate) starts the query only under EXEC, and a lane with EXEC clear keeps
        //     the register it had; one the loop writes whatever EXEC is declines. With run-time ray flags F and the
        //     template's FORCE_OPAQUE, IsOpaque decides only the leaf cull, which holds for every candidate or none:
        //     the query starts only when it does not. Without the template flag, with IsOpaque deciding more, or with
        //     a cull that does not keep the hit from committing, the walk declines. Template FORCE_NON_OPAQUE alone
        //     (no any-hit selects to send candidates to, and a cull that never fires) still lifts.
        enum class Instance
        {
            masked,
            full_mask,
            reloaded,
        };
        enum class StepCount
        {
            none,
            default_limit,
            title_limit,
            read_after,
            read_on_a_path,
            read_on_no_path,
            dropped_under_exec,
            kept_under_exec,
            limit_test_after, // count > 65534 after the walk (the loop's limit 65535 > count): folded
            low_test_after,   // count > 100 after the walk: data
        };
        enum class ExecEntry
        {
            none,
            kept,   // lanes with EXEC clear keep the exported register
            unkept, // the loop writes it whatever EXEC is
        };
        enum class Opacity
        {
            none,
            forced_cull,   // run-time ray flags F, template FORCE_OPAQUE, and the leaf cull on IsOpaque
            unforced_cull, // the same without the template flag
            observed,      // forced, and IsOpaque decides more than the cull
            ungated,       // forced, and the cull ends the walk instead of keeping the hit from committing
            folded_non_opaque, // template FORCE_NON_OPAQUE alone (no run-time flags), and the leaf cull on IsOpaque
        };
        auto shortStackLift = [&](StepCount steps, std::string& why, Instance inst = Instance::masked, ExecEntry entry = ExecEntry::none,
                                  Opacity opacity = Opacity::none) {
            const bool exec_entry = entry != ExecEntry::none;
            namespace sh = ame::shader;
            Function fn{};
            fn.stage = sh::ShaderStage::compute;
            // 0 -> 1 (header) -> 2 (iteration) -> 1, 1 -> 3. Under EXEC: 0 -> 4 -> 1 on c, else 0 -> 5, and
            // 3 | 5 -> 6.
            const bool under_exec = steps == StepCount::dropped_under_exec || steps == StepCount::kept_under_exec;
            fn.blocks.resize(under_exec ? 7 : 4);
            const uint32_t t = fn.constB1(true);
            const uint32_t k0 = fn.constU32(0u);
            const uint32_t one = fn.constF32(1.0f);
            const uint32_t tlas_lo = fn.add(Op::user_data, kU32, 0, {}, 0u);
            const uint32_t ray_flags = opacity != Opacity::none ? fn.add(Op::user_data, kU32, 0, {}, 10u) : 0u;
            const uint32_t tlas_hi = fn.add(Op::user_data, kU32, 0, {}, 1u);
            const uint32_t va = fn.add(Op::user_data, kU32, 0, {}, 2u);
            const uint32_t ox = spv(fn, 0, spv::OpBitcast, kF32, {fn.add(Op::user_data, kU32, 0, {}, 3u)});
            const uint32_t root = fn.add(Op::guest_load, kU32, 0,
                                         {t, spv(fn, 0, spv::OpBitwiseOr, kU32, {tlas_lo, fn.constU32(48u)}), tlas_hi, k0, t}, 1u);
            const uint32_t tmax = fn.constF32(100.0f);
            // Entered by a wave-decided branch: EXEC is the intersect's predicate, and a lane with it clear keeps its
            // registers (the lowering's EXEC selects).
            const uint32_t exec = exec_entry ? spv(fn, 0, spv::OpINotEqual, kB1, {fn.add(Op::buf_load, kU32, 0, {t, fn.constU32(8u)}, 0u), k0}) : t;
            const uint32_t old_leaf = exec_entry ? fn.add(Op::buf_load, kU32, 0, {t, fn.constU32(9u)}, 0u) : k0;
            uint32_t enter = 0u;
            if (under_exec)
            {
                enter = spv(fn, 0, spv::OpINotEqual, kB1, {fn.add(Op::buf_load, kU32, 0, {t, fn.constU32(7u)}, 0u), k0});
                fn.blocks[0].succ = {4u, 5u};
                fn.blocks[0].cond = enter;
                fn.addEdge(0, 4);
                fn.addEdge(0, 5);
                fn.blocks[4].succ = {1u, kNone};
                fn.addEdge(4, 1);
            }
            else
            {
                fn.blocks[0].succ = {1u, kNone};
                fn.addEdge(0, 1);
            }
            const uint32_t node = fn.add(Op::phi, kU32, 1, {root, 0u});
            const uint32_t tcur = fn.add(Op::phi, kF32, 1, {tmax, 0u});
            const uint32_t state = fn.add(Op::phi, kU32, 1, {k0, 0u});
            const uint32_t pleaf = fn.add(Op::phi, kU32, 1, {k0, 0u});
            const uint32_t cleaf = fn.add(Op::phi, kU32, 1, {old_leaf, 0u});
            const uint32_t cond = fn.add(Op::phi, kU32, 1, {fn.constU32(3u), 0u});
            fn.blocks[1].succ = {2u, 3u};
            fn.blocks[1].cond = spv(fn, 1, spv::OpIEqual, kB1, {cond, fn.constU32(3u)});
            fn.addEdge(1, 2);
            fn.addEdge(1, 3);

            auto extract = [&](uint32_t v, uint32_t k) {
                const uint32_t e = spv(fn, 2, spv::OpCompositeExtract, kU32, {v});
                fn.at(e).lits = {k};
                return e;
            };
            const uint32_t addr = spv(fn, 2, spv::OpIAddCarry, Type{Scalar::u32pair, 1u},
                                      {spv(fn, 2, spv::OpShiftLeftLogical, kU32, {va, fn.constU32(5u)}), node});
            const uint32_t r = fn.add(Op::bvh, vec(kU32, 4u), 2,
                                      {exec, k0, k0, k0, k0, extract(addr, 0u), extract(addr, 1u), tcur, ox, one, one, one, one,
                                       one, one, one},
                                      1u);
            const uint32_t is_inst = spv(fn, 2, spv::OpIEqual, kB1,
                                         {spv(fn, 2, spv::OpBitwiseAnd, kU32, {node, fn.constU32(7u)}), fn.constU32(6u)});
            const uint32_t meta = fn.add(Op::guest_load, vec(kU32, 4u), 2,
                                         {t, spv(fn, 2, spv::OpIAdd, kU32, {node, fn.constU32(48u)}), tlas_hi, k0, t}, 1u);
            const uint32_t included =
                inst == Instance::full_mask
                    ? spv(fn, 2, spv::OpUGreaterThan, kB1, {extract(meta, 0u), fn.constU32(0xFFFFFFu)})
                    : spv(fn, 2, spv::OpINotEqual, kB1,
                          {spv(fn, 2, spv::OpBitwiseAnd, kU32, {extract(meta, 0u), fn.constU32(0x01000000u)}), k0});
            const uint32_t flags_meta = inst == Instance::reloaded ? fn.add(Op::guest_load, vec(kU32, 4u), 2, fn.at(meta).operands, 1u) : meta;
            const uint32_t flags = spv(fn, 2, spv::OpShiftRightLogical, kU32, {extract(flags_meta, 1u), fn.constU32(24u)});
            uint32_t packed = spv(
                fn, 2, spv::OpBitwiseOr, kU32,
                {spv(fn, 2, spv::OpBitwiseAnd, kU32, {state, fn.constU32(~0x3Eu)}),
                 spv(fn, 2, spv::OpBitwiseOr, kU32,
                     {spv(fn, 2, spv::OpBitwiseAnd, kU32, {flags, fn.constU32(2u)}),
                      spv(fn, 2, spv::OpShiftLeftLogical, kU32, {spv(fn, 2, spv::OpBitwiseAnd, kU32, {flags, fn.constU32(12u)}), fn.constU32(2u)})})});
            uint32_t culled = 0u;
            if (opacity != Opacity::none)
            {
                // UpdateFlagsForInstance with the ray flags G = F | T, and the leaf cull
                // G & (IsOpaque ? CULL_OPAQUE : CULL_NON_OPAQUE) on the state the iteration starts with.
                auto op = [&](uint32_t opcode, Type ty, std::vector<uint32_t> ops) { return spv(fn, 2, opcode, ty, std::move(ops)); };
                auto sbfe2 = [&](uint32_t v, uint32_t lsb) {
                    return op(spv::OpShiftRightArithmetic, kU32, {op(spv::OpShiftLeftLogical, kU32, {v, fn.constU32(30u - lsb)}), fn.constU32(30u)});
                };
                const uint32_t g = opacity == Opacity::folded_non_opaque
                                       ? fn.constU32(2u)
                                       : op(spv::OpBitwiseOr, kU32, {ray_flags, fn.constU32(opacity == Opacity::unforced_cull ? 0u : 1u)});
                const uint32_t ray_dir = fn.add(Op::glsl, kU32, 2, {fn.constU32(~0u), sbfe2(g, 4u)}, GLSLstd450SMax);
                const uint32_t front = sbfe2(op(spv::OpBitwiseXor, kU32, {flags, fn.constU32(1u)}), 0u);
                const uint32_t dir = op(spv::OpIMul, kU32, {op(spv::OpIMul, kU32, {front, op(spv::OpBitwiseAnd, kU32, {front, fn.constU32(1u)})}), ray_dir});
                const uint32_t ray_force = op(spv::OpBitwiseAnd, kU32, {op(spv::OpShiftLeftLogical, kU32, {g, fn.constU32(2u)}), fn.constU32(12u)});
                const uint32_t force = op(spv::OpSelect, kU32,
                                          {op(spv::OpINotEqual, kB1, {ray_force, k0}), ray_force, op(spv::OpBitwiseAnd, kU32, {flags, fn.constU32(12u)})});
                const uint32_t fields = op(spv::OpBitwiseOr, kU32, {force, op(spv::OpBitwiseAnd, kU32, {dir, fn.constU32(3u)})});
                packed = op(spv::OpBitwiseOr, kU32,
                            {op(spv::OpBitwiseAnd, kU32, {state, fn.constU32(~0x3Eu)}),
                             op(spv::OpBitwiseOr, kU32,
                                {op(spv::OpBitwiseAnd, kU32, {flags, fn.constU32(2u)}),
                                 op(spv::OpBitwiseAnd, kU32, {op(spv::OpShiftLeftLogical, kU32, {fields, fn.constU32(2u)}), fn.constU32(0x3Cu)})})});
                const uint32_t geom = fn.add(Op::buf_load, kU32, 2, {t, fn.constU32(11u)}, 0u);
                const uint32_t ored = op(spv::OpBitwiseOr, kU32,
                                         {op(spv::OpBitwiseAnd, kU32, {geom, fn.constU32(1u)}),
                                          op(spv::OpBitwiseAnd, kU32, {op(spv::OpShiftRightLogical, kU32, {state, fn.constU32(4u)}), fn.constU32(3u)})});
                const uint32_t cull = op(spv::OpSelect, kU32, {op(spv::OpIEqual, kB1, {ored, fn.constU32(1u)}), fn.constU32(64u), fn.constU32(128u)});
                culled = op(spv::OpINotEqual, kB1, {op(spv::OpBitwiseAnd, kU32, {opacity == Opacity::folded_non_opaque ? g : ray_flags, cull}), k0});
                if (opacity == Opacity::observed)
                    culled = op(spv::OpLogicalOr, kB1, {culled, op(spv::OpIEqual, kB1, {ored, fn.constU32(3u)})});
            }
            const uint32_t state_next =
                spv(fn, 2, spv::OpSelect, kU32, {spv(fn, 2, spv::OpLogicalAnd, kB1, {is_inst, included}), packed, state});
            const uint32_t pleaf_next = spv(fn, 2, spv::OpSelect, kU32, {is_inst, pleaf, node});
            const uint32_t rcp = spv(fn, 2, spv::OpFDiv, kF32, {one, spv(fn, 2, spv::OpBitcast, kF32, {extract(r, 1u)})});
            const uint32_t hit_t = spv(fn, 2, spv::OpFMul, kF32, {spv(fn, 2, spv::OpBitcast, kF32, {extract(r, 0u)}), rcp});
            const uint32_t outside = spv(fn, 2, spv::OpLogicalOr, kB1,
                                         {spv(fn, 2, spv::OpFOrdGreaterThan, kB1, {fn.constF32(0.0f), hit_t}),
                                          spv(fn, 2, spv::OpFOrdGreaterThanEqual, kB1, {hit_t, tcur})});
            uint32_t reject = spv(fn, 2, spv::OpLogicalOr, kB1, {is_inst, outside});
            if (culled != 0u && opacity != Opacity::ungated) reject = spv(fn, 2, spv::OpLogicalOr, kB1, {reject, culled});
            const uint32_t tnew = spv(fn, 2, spv::OpSelect, kF32, {reject, tcur, hit_t});
            uint32_t cleaf_next = spv(fn, 2, spv::OpSelect, kU32, {reject, cleaf, pleaf_next});
            if (entry == ExecEntry::kept) cleaf_next = spv(fn, 2, spv::OpSelect, kU32, {exec, cleaf_next, cleaf});
            uint32_t cond_next = spv(fn, 2, spv::OpSelect, kU32, {reject, fn.constU32(3u), k0});
            if (opacity == Opacity::ungated) cond_next = spv(fn, 2, spv::OpSelect, kU32, {culled, k0, cond_next});
            fn.blocks[2].succ = {1u, kNone};
            fn.addEdge(2, 1);
            fn.at(node).operands[1] = extract(r, 2u);
            fn.at(tcur).operands[1] = tnew;
            fn.at(state).operands[1] = state_next;
            fn.at(pleaf).operands[1] = pleaf_next;
            fn.at(cleaf).operands[1] = cleaf_next;
            fn.at(cond).operands[1] = cond_next;
            const uint32_t store = fn.add(Op::buf_store, kVoid, 3, {t, k0, cleaf}, 0u);
            if (steps != StepCount::none)
            {
                const uint32_t count = fn.add(Op::phi, kU32, 1, {k0, 0u});
                const uint32_t count_next = spv(fn, 2, spv::OpIAdd, kU32, {count, fn.constU32(1u)});
                fn.at(count).operands[1] = count_next;
                const uint32_t limit = steps == StepCount::title_limit
                                           ? fn.add(Op::buf_load, kU32, 0, {t, fn.constU32(5u)}, 0u)
                                           : fn.constU32(65535u);
                spv(fn, 2, spv::OpUGreaterThan, kB1, {limit, count_next});
                if (steps == StepCount::read_after) fn.add(Op::buf_store, kVoid, 3, {t, fn.constU32(1u), count}, 0u);
                if (steps == StepCount::limit_test_after || steps == StepCount::low_test_after)
                {
                    const uint32_t bound = fn.constU32(steps == StepCount::limit_test_after ? 65534u : 100u);
                    const uint32_t reached = spv(fn, 3, spv::OpULessThan, kB1, {bound, count});
                    fn.add(Op::buf_store, kVoid, 3, {t, fn.constU32(1u), spv(fn, 3, spv::OpSelect, kU32, {reached, fn.constU32(1u), k0})}, 0u);
                }
                if (under_exec)
                {
                    fn.blocks[3].succ = {6u, kNone};
                    fn.addEdge(3, 6);
                    fn.blocks[5].succ = {6u, kNone};
                    fn.addEdge(5, 6);
                    const uint32_t v = fn.add(Op::phi, kU32, 6, {count, k0});
                    const uint32_t kept = spv(fn, 6, spv::OpSelect, kU32,
                                              steps == StepCount::kept_under_exec ? std::vector<uint32_t>{enter, v, k0}
                                                                                   : std::vector<uint32_t>{enter, k0, v});
                    fn.add(Op::buf_store, kVoid, 6, {t, fn.constU32(1u), kept}, 0u);
                }
                if (steps == StepCount::read_on_a_path || steps == StepCount::read_on_no_path)
                {
                    // 3 -> 4 | 5 -> 6 -> 7 | 8 on one condition: the count reaches 6 from 4, so 7 can read it and
                    // 8 cannot.
                    fn.blocks.resize(9);
                    const uint32_t c = spv(fn, 3, spv::OpINotEqual, kB1, {fn.add(Op::buf_load, kU32, 3, {t, fn.constU32(6u)}, 0u), k0});
                    auto branch = [&](uint32_t from, uint32_t a, uint32_t b) {
                        fn.blocks[from].succ = {a, b};
                        fn.blocks[from].cond = c;
                        fn.addEdge(from, a);
                        fn.addEdge(from, b);
                    };
                    auto jump = [&](uint32_t from, uint32_t to) {
                        fn.blocks[from].succ = {to, kNone};
                        fn.addEdge(from, to);
                    };
                    branch(3, 4, 5);
                    jump(4, 6);
                    jump(5, 6);
                    const uint32_t v = fn.add(Op::phi, kU32, 6, {count, k0});
                    branch(6, 7, 8);
                    fn.add(Op::buf_store, kVoid, steps == StepCount::read_on_a_path ? 7 : 8, {t, fn.constU32(1u), v}, 0u);
                }
            }

            sh::ir::Program prog{};
            prog.has_branches = true;
            prog.blocks.resize(fn.blocks.size());
            for (uint32_t b = 0; b < fn.blocks.size(); ++b)
            {
                const auto& succ = fn.blocks[b].succ;
                prog.blocks[b].id = b;
                sh::ir::Instruction last{};
                last.op = succ[1] != kNone ? sh::ir::OpKind::cbranch_scc1 : succ[0] != kNone ? sh::ir::OpKind::branch : sh::ir::OpKind::nop;
                last.target_block = succ[0];
                if (succ[1] != kNone) prog.blocks[b].fallthrough_block = succ[1];
                prog.blocks[b].insts.push_back(last);
                prog.blocks[b].ends_with_endpgm = succ[0] == kNone;
            }

            bool good = liftTraversals(fn, prog, &why) == 1u;
            if (!good) return false;
            optimize(fn);
            uint32_t init = 0u;
            bool leaf_getters = false;
            for (const Block& blk : fn.blocks)
            {
                if (!blk.reachable) continue;
                for (const uint32_t v : blk.insts)
                {
                    const Inst& i = fn.at(v);
                    good = good && i.op != Op::bvh;
                    if (i.op == Op::rq_init) init = v;
                    leaf_getters = leaf_getters || (i.op == Op::rq_get && i.b == static_cast<uint32_t>(RqGet::primitive_index) && i.c == 1u);
                }
            }
            if (good && init != 0u)
            {
                const Inst& in = fn.at(init);
                good = in.operands[1] == tlas_lo && in.operands[2] == tlas_hi &&
                       fn.constBits(in.operands[4]) == (inst == Instance::full_mask ? 0xFFu : 1u) && in.operands[5] == ox;
                if (opacity != Opacity::none && opacity != Opacity::folded_non_opaque)
                {
                    // Traced opaque with F's face cull, and not started when the forced opacity's cull holds.
                    const Inst& live = fn.at(in.operands[0]);
                    const uint32_t keep = live.op == Op::spv && live.a == spv::OpLogicalAnd ? live.operands[1] : 0u;
                    for (uint32_t n = 0; n < 64u && good; ++n)
                    {
                        static constexpr uint32_t kBits[6] = {0x1u, 0x2u, 0x10u, 0x20u, 0x40u, 0x80u};
                        uint32_t f = 0u;
                        for (uint32_t k = 0; k < 6u; ++k) f |= ((n >> k) & 1u) != 0u ? kBits[k] : 0u;
                        const uint32_t g = f | 1u;
                        const bool culled = (g & ((g & 3u) == 1u ? 0x40u : 0x80u)) != 0u;
                        const uint32_t face = (f & 0x30u) == 0x30u ? 0x20u : f & 0x30u;
                        good = keep != 0u && evalU32(fn, keep, f) == (culled ? 0u : 1u) &&
                               evalU32(fn, in.operands[3], f) == (spv::RayFlagsSkipAABBsKHRMask | spv::RayFlagsOpaqueKHRMask |
                                                                  spv::RayFlagsTerminateOnFirstHitKHRMask | face);
                    }
                }
                else
                {
                    good = good && fn.constBits(in.operands[3]) == (spv::RayFlagsSkipAABBsKHRMask | spv::RayFlagsOpaqueKHRMask |
                                                                    spv::RayFlagsTerminateOnFirstHitKHRMask);
                }
                if (exec_entry)
                {
                    // The query starts only for lanes with EXEC set; the others store the leaf they had.
                    const Inst& live = fn.at(in.operands[0]);
                    const Inst& kept = fn.at(fn.at(store).operands[2]);
                    good = good && live.op == Op::spv && live.a == spv::OpLogicalAnd && live.operands[0] == exec &&
                           kept.op == Op::spv && kept.a == spv::OpSelect && kept.operands[0] == exec && kept.operands[2] == old_leaf;
                }
            }
            return good && init != 0u && leaf_getters && fn.at(fn.at(store).operands[2]).op == Op::spv && verify(fn).empty();
        };
        for (const StepCount steps : {StepCount::none, StepCount::default_limit, StepCount::read_on_no_path, StepCount::dropped_under_exec})
        {
            std::string why;
            const bool good = shortStackLift(steps, why);
            if (!good) std::cerr << "tir_short_stack_lift: " << why << "\n";
            ok &= check(good, "tir_short_stack_lift", Function{});
        }
        {
            std::string why;
            std::string unkept_why;
            const bool good = shortStackLift(StepCount::none, why, Instance::masked, ExecEntry::kept) &&
                              !shortStackLift(StepCount::none, unkept_why, Instance::masked, ExecEntry::unkept) &&
                              unkept_why == "export of lanes with EXEC clear not settled";
            if (!good) std::cerr << "tir_short_stack_lift_exec_entry: " << why << " / " << unkept_why << "\n";
            ok &= check(good, "tir_short_stack_lift_exec_entry", Function{});
        }
        for (const Instance inst : {Instance::full_mask, Instance::reloaded})
        {
            std::string why;
            const bool good = shortStackLift(StepCount::none, why, inst);
            if (!good) std::cerr << "tir_short_stack_lift_instance: " << why << "\n";
            ok &= check(good, "tir_short_stack_lift_instance", Function{});
        }
        {
            std::string limit_why;
            std::string read_why;
            std::string path_why;
            std::string exec_why;
            std::string none_why;
            std::string test_why;
            std::string low_why;
            // The fixture's walk ends at its first hit, which follows the candidate order.
            const bool good = shortStackLift(StepCount::title_limit, limit_why) &&
                              limit_why == std::string{kIterationLimitAssumed} + "; " + kOrderFirstHit &&
                              shortStackLift(StepCount::none, none_why) && none_why == kOrderFirstHit &&
                              !shortStackLift(StepCount::read_after, read_why) && read_why == "iteration count read after the walk" &&
                              !shortStackLift(StepCount::read_on_a_path, path_why) && path_why == read_why &&
                              !shortStackLift(StepCount::kept_under_exec, exec_why) && exec_why == read_why &&
                              shortStackLift(StepCount::limit_test_after, test_why) &&
                              test_why == std::string{kIterationLimitAssumed} + "; " + kIterationCountFolded + "; " + kOrderFirstHit &&
                              !shortStackLift(StepCount::low_test_after, low_why) && low_why == read_why;
            if (!good)
                std::cerr << "tir_short_stack_iteration_count: " << limit_why << " / " << read_why << " / " << test_why << " / " << low_why
                          << "\n";
            ok &= check(good, "tir_short_stack_iteration_count", Function{});
        }
        {
            std::string why;
            std::string unforced_why;
            std::string observed_why;
            std::string ungated_why;
            std::string folded_why;
            const bool good =
                shortStackLift(StepCount::none, why, Instance::masked, ExecEntry::none, Opacity::forced_cull) &&
                !shortStackLift(StepCount::none, unforced_why, Instance::masked, ExecEntry::none, Opacity::unforced_cull) &&
                unforced_why == "opacity read without any-hit code" &&
                !shortStackLift(StepCount::none, observed_why, Instance::masked, ExecEntry::none, Opacity::observed) &&
                observed_why == unforced_why &&
                !shortStackLift(StepCount::none, ungated_why, Instance::masked, ExecEntry::none, Opacity::ungated) &&
                ungated_why == unforced_why &&
                shortStackLift(StepCount::none, folded_why, Instance::masked, ExecEntry::none, Opacity::folded_non_opaque);
            if (!good)
                std::cerr << "tir_short_stack_opacity_cull: " << why << " / " << unforced_why << " / " << observed_why << " / " << ungated_why
                          << " / " << folded_why << "\n";
            ok &= check(good, "tir_short_stack_opacity_cull", Function{});
        }

        // 4g. A lifted query's ray flags: for every combination of XDXR's opacity, opacity cull and face cull flags,
        //     folded and at run time, at most one flag of each group Vulkan restricts, and every candidate (instance
        //     force flags, geometry opacity) is opaque, culled, and face culled as XDXR's leaf test decides.
        {
            Function fn{};
            fn.blocks.resize(1);
            const uint32_t input = fn.add(Op::user_data, kU32, 0, {}, 0u);
            const QueryRayFlags rt = queryRayFlags(fn, 0, input);
            bool good = true;
            for (uint32_t n = 0; n < 128u; ++n)
            {
                static constexpr uint32_t kBits[7] = {0x1u, 0x2u, 0x10u, 0x20u, 0x40u, 0x80u, 0x204u};
                uint32_t g = 0u;
                for (uint32_t k = 0; k < 7u; ++k) g |= ((n >> k) & 1u) != 0u ? kBits[k] : 0u;
                Function cf{};
                cf.blocks.resize(1);
                const QueryRayFlags folded = queryRayFlags(cf, 0, cf.constU32(g));
                const std::array<std::pair<uint32_t, bool>, 2> got{
                    std::pair{cf.constBits(folded.flags).value_or(~0u), cf.constBits(folded.culled).value_or(2u) != 0u},
                    std::pair{evalU32(fn, rt.flags, g), evalU32(fn, rt.culled, g) != 0u}};
                for (const auto& [f, culled] : got)
                {
                    good = good && std::popcount(f & 0xF3u & ~0x30u) <= 1 && (f & 0x30u) != 0x30u && (f & 0x204u) == (g & 0x204u);
                    // CULL_*_FACING: XDXR's max(-1, signed bits 4-5), Vulkan's one flag.
                    const int xdxr_dir = std::max(-1, static_cast<int32_t>(g << 26) >> 30);
                    const int vk_dir = (f & 0x10u) != 0u ? 1 : (f & 0x20u) != 0u ? -1 : 0;
                    good = good && xdxr_dir == vk_dir;
                    for (const uint32_t inst : {0u, 4u, 8u})
                    {
                        for (const uint32_t geom : {0u, 1u})
                        {
                            const uint32_t ray_force = (g << 2) & 0xCu;
                            const uint32_t force = (ray_force != 0u ? ray_force : inst) >> 2;
                            const bool x_opaque = (force | geom) == 1u;
                            const bool x_culled = (g & (x_opaque ? 0x40u : 0x80u)) != 0u;
                            const bool v_opaque = (f & 1u) != 0u ? true : (f & 2u) != 0u ? false : inst == 4u ? true : inst == 8u ? false : geom == 1u;
                            const bool v_culled = culled || (f & (v_opaque ? 0x40u : 0x80u)) != 0u;
                            good = good && x_culled == v_culled && (x_culled || x_opaque == v_opaque);
                        }
                    }
                }
                if (!good)
                {
                    std::cerr << "tir_query_ray_flags: flags 0x" << std::hex << g << std::dec << "\n";
                    break;
                }
            }
            ok &= check(good, "tir_query_ray_flags", fn);
        }

        // 5. Lowering: a PS that branches around an EXEC-masked write (v_cmp, s_and_saveexec, s_cbranch_execz,
        //    s_or_b64 exec) takes the IR path; inside the region EXEC is known set, so the write needs no select,
        //    and the module declares the emitter's interface.
        {
            using namespace gfx_enc;
            using ame::shader::HwStage;
            using ame::shader::NativeProgram;
            NativeProgram p{};
            p.stage = HwStage::ps;
            p.wave32 = false;
            p.graphics.d3d_shader_kind = 0;
            p.graphics.spi_ps_input_addr = 0x300; // POS_X, POS_Y: v0, v1
            p.graphics.cb_shader_mask = 0xF;
            p.graphics.input_signature = {sig("SV_Position", 0, 1)};
            p.graphics.export_patch_dwords = 2;
            p.graphics.mrt_patches[0].offset_dwords = 5;
            p.graphics.mrt_patches[0].variants[ame::shader::kPsExportVariant32Abgr] = {exp(0, 0xF, true, true),
                                                                                       vsrc(0, 1, 0, 1)};
            p.code = {
                0x7C000000u | (0x04u << 17) | (1u << 9) | (kVgprSrc + 0u), // v_cmp_gt_f32 vcc, v0, v1
                0xBE800000u | (2u << 16) | (0x24u << 8) | 106u,            // s_and_saveexec_b64 s[2:3], vcc
                0xBF800000u | (0x08u << 16) | 1u,                          // s_cbranch_execz +1
                vop1(1, 0, kOneF),                                         // v_mov_b32 v0, 1.0
                0x80000000u | (0x11u << 23) | (126u << 16) | (2u << 8) | 126u, // s_or_b64 exec, exec, s[2:3]
                kNop, kNop,                                                // MRT0 export patch site
                kEndpgm,
            };
            ame::shader::GraphicsCompileOptions on{};
            on.shader_ir = ame::shader::kShaderIrOn;
            ame::shader::GraphicsCompileOptions off{};
            off.shader_ir = ame::shader::kShaderIrOff;
            auto ir = compileGfxCase(p, "tir_ps_exec_region", on);
            auto ref = compileGfxCase(p, "tir_ps_exec_region_reference", off);
            bool good = ir.has_value() && ref.has_value() && ir->tir && !ref->tir;
            if (good)
            {
                const std::string text = ame::shader::disassembleSpirv(ir->spirv);
                // The only selects left are the four exports' (EXEC is !helper without s_wqm); v0 merges as an f32
                // phi of its value before the region and 1.0.
                size_t selects = 0;
                for (size_t at = text.find("OpSelect "); at != std::string::npos; at = text.find("OpSelect ", at + 1)) ++selects;
                good = selects == 4u && text.find("OpPhi %float") != std::string::npos &&
                       text.find("OpSelectionMerge") != std::string::npos &&
                       interfaceLines(ir->spirv) == interfaceLines(ref->spirv) && ir->spirv.size() < ref->spirv.size();
                if (!good) std::cerr << text << "\n";
            }
            if (good) std::cout << "[PASS] tir_ps_exec_region\n";
            else std::cerr << "[FAIL] tir_ps_exec_region (" << (ir ? ir->tir_decline : std::string("no module")) << ")\n";
            ok &= good;
        }

        // 6. A hardware VS with the fetch-shader call through the IR: same interface as the emitter's.
        {
            using namespace gfx_enc;
            using ame::shader::HwStage;
            using ame::shader::NativeProgram;
            NativeProgram p{};
            p.stage = HwStage::vs;
            p.wave32 = false;
            p.graphics.d3d_shader_kind = 1;
            p.graphics.vs_inputs = {{6, 0, 0xF, 4, 3}};
            p.graphics.outputs = {{6, 1, 0, 1, 0, 3}};
            p.graphics.input_signature = {sig("POSITION", 0)};
            p.graphics.output_signature = {sig("SV_Position", 0, 1), sig("TEXCOORD", 1)};
            p.code = {
                0xBE822104u,                          // s_swappc_b64 s[2:3], s[4:5]
                vop1(6, 1, kVgprSrc + 0),             // v_cvt_f32_u32 v1, v0
                exp(12, 0xF, true), vsrc(4, 5, 6, 7), // exp pos0 v4, v5, v6, v7 done
                exp(32, 0x3, false), vsrc(1, 1),      // exp param0 v1, v1, off, off
                kEndpgm,
            };
            ame::shader::GraphicsCompileOptions on{};
            on.shader_ir = ame::shader::kShaderIrOn;
            ame::shader::GraphicsCompileOptions off{};
            off.shader_ir = ame::shader::kShaderIrOff;
            auto ir = compileGfxCase(p, "tir_vs_fetch", on);
            auto ref = compileGfxCase(p, "tir_vs_fetch_reference", off);
            const bool good = ir.has_value() && ref.has_value() && ir->tir &&
                              interfaceLines(ir->spirv) == interfaceLines(ref->spirv) &&
                              ir->interface.outputs.size() == ref->interface.outputs.size();
            if (good) std::cout << "[PASS] tir_vs_fetch\n";
            else std::cerr << "[FAIL] tir_vs_fetch (" << (ir ? ir->tir_decline : std::string("no module")) << ")\n";
            ok &= good;
        }

        // 7. A PS reading and writing typed buffers whose V#s come from a descriptor table (format known only at run
        //    time), without texel buffers (NVIDIA): the IR calls the shared typed_load / typed_encode helpers as the
        //    emitter does.
        {
            using namespace gfx_enc;
            using ame::shader::HwStage;
            using ame::shader::NativeProgram;
            NativeProgram p{};
            p.stage = HwStage::ps;
            p.wave32 = false;
            p.root_layout.resize(1);
            p.root_layout[0].root_type = 3u;
            p.root_layout[0].first_user_data_dword = 0u;
            p.graphics.d3d_shader_kind = 0;
            p.graphics.spi_ps_input_addr = 0x300; // POS_X, POS_Y: v0, v1
            p.graphics.cb_shader_mask = 0xF;
            p.graphics.input_signature = {sig("SV_Position", 0, 1)};
            p.graphics.export_patch_dwords = 2;
            p.graphics.mrt_patches[0].offset_dwords = 10;
            p.graphics.mrt_patches[0].variants[ame::shader::kPsExportVariant32Abgr] = {exp(0, 0xF, true, true),
                                                                                       vsrc(8, 8, 8, 8)};
            p.code = {
                0xF4080600u, 0xFA000020u, // s_load_dwordx4 s[24:27], s[0:1], 0x20
                0xF4080700u, 0xFA000030u, // s_load_dwordx4 s[28:31], s[0:1], 0x30
                0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
                vop1(7, 1, kVgprSrc + 0), // v_cvt_u32_f32 v1, v0
                0xE0002000u, 0x80060801u, // buffer_load_format_x v8, v1, s[24:27], 0 idxen
                0xE01C2000u, 0x80070201u, // buffer_store_format_xyzw v[2:5], v1, s[28:31], 0 idxen
                kNop, kNop,               // MRT0 export patch site
                kEndpgm,
            };
            ame::shader::GraphicsCompileOptions on{};
            on.shader_ir = ame::shader::kShaderIrOn;
            on.features.texel_buffers = false;
            ame::shader::GraphicsCompileOptions off = on;
            off.shader_ir = ame::shader::kShaderIrOff;
            auto ir = compileGfxCase(p, "tir_ps_typed_runtime", on);
            auto ref = compileGfxCase(p, "tir_ps_typed_runtime_reference", off);
            bool good = ir.has_value() && ref.has_value() && ir->tir && !ref->tir;
            if (good)
            {
                const std::string text = ame::shader::disassembleSpirv(ir->spirv);
                good = text.find("OpName %typed_load \"typed_load\"") != std::string::npos &&
                       text.find("OpName %typed_decode \"typed_decode\"") != std::string::npos &&
                       text.find("OpName %typed_encode \"typed_encode\"") != std::string::npos &&
                       interfaceLines(ir->spirv) == interfaceLines(ref->spirv);
                if (!good) std::cerr << text << "\n";
            }
            if (good) std::cout << "[PASS] tir_ps_typed_runtime\n";
            else std::cerr << "[FAIL] tir_ps_typed_runtime (" << (ir ? ir->tir_decline : std::string("no module")) << ")\n";
            ok &= good;
        }

        // 8. SGPR spills to the lanes of a VGPR nothing else uses: each written lane is a scalar of its own, so the
        //    reloaded values fold to the constants that were spilled (a lane never written reads 0).
        {
            using namespace gfx_enc;
            using ame::shader::HwStage;
            using ame::shader::NativeProgram;
            NativeProgram p{};
            p.stage = HwStage::ps;
            p.wave32 = false;
            p.graphics.d3d_shader_kind = 0;
            p.graphics.spi_ps_input_addr = 0x300; // POS_X, POS_Y: v0, v1
            p.graphics.cb_shader_mask = 0xF;
            p.graphics.input_signature = {sig("SV_Position", 0, 1)};
            p.graphics.export_patch_dwords = 2;
            p.graphics.mrt_patches[0].offset_dwords = 14;
            p.graphics.mrt_patches[0].variants[ame::shader::kPsExportVariant32Abgr] = {exp(0, 0xF, true, true),
                                                                                       vsrc(4, 5, 6, 0)};
            p.code = {
                0xBE8503FFu, 0x3F800000u, // s_mov_b32 s5, 1.0
                0xBE8603FFu, 0x40000000u, // s_mov_b32 s6, 2.0
                0xD7610002u, 0x00010605u, // v_writelane_b32 v2, s5, 3
                0xD7610002u, 0x00015E06u, // v_writelane_b32 v2, s6, 47
                0xD7600007u, 0x00010702u, // v_readlane_b32 s7, v2, 3
                0xD7600008u, 0x00015F02u, // v_readlane_b32 s8, v2, 47
                0x7E080207u,              // v_mov_b32 v4, s7
                0x7E0A0208u,              // v_mov_b32 v5, s8
                kNop, kNop,               // MRT0 export patch site
                kEndpgm,
            };
            ame::shader::GraphicsCompileOptions on{};
            on.shader_ir = ame::shader::kShaderIrOn;
            ame::shader::GraphicsCompileOptions off = on;
            off.shader_ir = ame::shader::kShaderIrOff;
            // As the runtime translates (shaderFeaturesFor): wave operations of a lone lane are allowed.
            on.features.per_thread_wave_ops = true;
            off.features.per_thread_wave_ops = true;
            auto ir = compileGfxCase(p, "tir_ps_lane_spill", on);
            auto ref = compileGfxCase(p, "tir_ps_lane_spill_reference", off);
            bool good = ir.has_value() && ref.has_value() && ir->tir && !ref->tir;
            if (good)
            {
                const std::string text = ame::shader::disassembleSpirv(ir->spirv);
                good = text.find("%uint_1065353216") != std::string::npos &&
                       text.find("%uint_1073741824") != std::string::npos &&
                       text.find("OpGroupNonUniform") == std::string::npos &&
                       interfaceLines(ir->spirv) == interfaceLines(ref->spirv);
                if (!good) std::cerr << text << "\n";
            }
            if (good) std::cout << "[PASS] tir_ps_lane_spill\n";
            else std::cerr << "[FAIL] tir_ps_lane_spill (" << (ir ? ir->tir_decline : std::string("no module")) << ")\n";
            ok &= good;
        }
        return ok;
    }

    bool testTirCompute()
    {
        using namespace tir_case;
        namespace sh = ame::shader;
        bool ok = true;

        // 1. Wave operations in the subgroup class: a ballot's mask bit is its condition, bit logic on mask words
        //    becomes b1 logic, and a wave operation of a uniform value is that value.
        {
            Function fn{};
            fn.blocks.resize(1);
            const uint32_t lane = fn.add(Op::lane_id, kU32, 0);
            const uint32_t a = fn.add(Op::helper, kB1, 0);
            const uint32_t b = fn.add(Op::front_facing, kB1, 0);
            const uint32_t wa = fn.add(Op::ballot, kU32, 0, {a});
            const uint32_t wb = fn.add(Op::ballot, kU32, 0, {b});
            const uint32_t w = spv(fn, 0, spv::OpBitwiseAnd, kU32, {wa, spv(fn, 0, spv::OpNot, kU32, {wb})});
            const uint32_t bit = fn.add(Op::mask_bit, kB1, 0, {w, lane});
            const uint32_t o1 = out(fn, 0, spv(fn, 0, spv::OpSelect, kF32, {bit, fn.constF32(1.0f), fn.constF32(0.0f)}));
            const uint32_t u = fn.add(Op::user_data, kU32, 0, {}, 3u);
            const uint32_t first = fn.add(Op::first_lane, kU32, 0, {u});
            const uint32_t o2 = out(fn, 0, spv(fn, 0, spv::OpBitcast, kF32, {first}), 1u);
            const uint32_t any = fn.add(Op::any, kB1, 0, {spv(fn, 0, spv::OpLogicalAnd, kB1, {a, spv(fn, 0, spv::OpIEqual, kB1, {u, fn.constU32(0u)})})});
            const uint32_t o3 = out(fn, 0, spv(fn, 0, spv::OpSelect, kF32, {any, fn.constF32(1.0f), fn.constF32(0.0f)}), 2u);
            optimize(fn);
            const Inst& sel = fn.at(fn.at(o1).operands[1]);
            const Inst& cond = fn.at(sel.operands[0]);
            const bool bits_fold = cond.op == Op::spv && cond.a == spv::OpLogicalAnd &&
                                   std::find(cond.operands.begin(), cond.operands.end(), a) != cond.operands.end();
            const Inst& cast = fn.at(fn.at(o2).operands[1]);
            const bool first_folds = cast.operands[0] == u;
            // any(a && u == 0) is any(a) && u == 0.
            const Inst& sel3 = fn.at(fn.at(o3).operands[1]);
            const Inst& c3 = fn.at(sel3.operands[0]);
            const bool any_splits = c3.op == Op::spv && c3.a == spv::OpLogicalAnd &&
                                    (fn.at(c3.operands[0]).op == Op::any || fn.at(c3.operands[1]).op == Op::any);
            ok &= check(bits_fold && first_folds && any_splits, "tir_wave_ops_fold", fn);
        }

        // 1b. Wave64: a ballot's word is a lane's own condition only for the lanes of its half.
        {
            Function fn{};
            fn.blocks.resize(1);
            const uint32_t lane = fn.add(Op::lane_id, kU32, 0);
            const uint32_t a = fn.add(Op::helper, kB1, 0);
            const uint32_t hi = fn.add(Op::ballot, kU32, 0, {a}, 1u);
            const uint32_t own = fn.add(Op::mask_bit, kB1, 0, {hi, lane}, 1u);
            const uint32_t other = fn.add(Op::mask_bit, kB1, 0, {hi, lane}, 0u);
            const uint32_t o1 = out(fn, 0, spv(fn, 0, spv::OpSelect, kF32, {own, fn.constF32(1.0f), fn.constF32(0.0f)}));
            const uint32_t o2 = out(fn, 0, spv(fn, 0, spv::OpSelect, kF32, {other, fn.constF32(1.0f), fn.constF32(0.0f)}), 1u);
            optimize(fn);
            const bool own_folds = fn.at(fn.at(o1).operands[1]).operands[0] == a;
            const bool other_stays = fn.at(fn.at(fn.at(o2).operands[1]).operands[0]).op == Op::mask_bit;
            ok &= check(own_folds && other_stays, "tir_wave64_mask_bit_half", fn);
        }

        // 2. A wave32 compute program that observes its wave (lane index, readfirstlane, an LDS exchange between
        //    lanes) takes the subgroup class: lanes are invocations, readfirstlane is a subgroup broadcast, and
        //    the LDS exchange keeps its barrier.
        {
            const std::vector<uint32_t> code = {
                0x34020082u,              // v_lshlrev_b32 v1, 2, v0
                0xD8340000u, 0x00000001u, // ds_write_b32 v1, v0
                0xBF8A0000u,              // s_barrier
                0xD8D80004u, 0x02000001u, // ds_read_b32 v2, v1 offset:4
                0xD7650003u, 0x000100C1u, // v_mbcnt_lo_u32_b32 v3, -1, 0
                0x7E080502u,              // v_readfirstlane_b32 s4, v2
                0x4A040604u,              // v_add_nc_u32 v2, s4, v3
                0xDC708000u, 0x00000201u, // global_store_dword v1, v2, s[0:1]
                0xBF810000u,              // s_endpgm
            };
            sh::NativeProgram prog{};
            prog.stage = sh::HwStage::cs;
            prog.wave32 = true;
            prog.threadgroup_size = {32, 1, 1};
            prog.lds_bytes = 256;
            prog.compute_pgm_rsrc2 = 0x4u; // 2 user SGPRs: a root descriptor
            prog.root_layout = {rootEntry(sh::root_entry::descriptor, 0, 2, 0)};
            prog.code = code;
            sh::TargetFeatures features{};
            features.maximal_reconvergence = true;
            features.compute_ir = sh::kShaderIrOn;
            std::string err;
            const auto ir = sh::compileXboxProgram(prog, &err, features);
            features.compute_ir = sh::kShaderIrOff;
            const auto ref = sh::compileXboxProgram(prog, &err, features);
            bool good = ir && ref && ir->tir && ir->simt && !ref->tir && validateSpirvWithTool(ir->words, "tir_cs_subgroup", "vulkan1.3");
            if (good)
            {
                const std::string text = sh::disassembleSpirv(ir->words);
                good = text.find("MaximallyReconvergesKHR") != std::string::npos &&
                       text.find("OpGroupNonUniformBroadcastFirst") != std::string::npos &&
                       text.find("OpControlBarrier") != std::string::npos &&
                       text.find("Workgroup") != std::string::npos && ir->words.size() < ref->words.size();
                if (!good) std::cerr << text << "\n";
            }
            if (good) std::cout << "[PASS] tir_cs_subgroup\n";
            else std::cerr << "[FAIL] tir_cs_subgroup (" << (ir ? ir->tir_decline : err) << ")\n";
            ok &= good;
        }

        // 2b. Lane permutes and wave64 in the subgroup class. v_permlane16 / v_permlanex16 outside a reduction are
        //     subgroup shuffles; a wave64 program that observes its wave (lane masks across both halves, readlane
        //     of an upper lane, permlanex16, DPP, s_bcnt1 / s_ff1 of EXEC, mbcnt, a wave reduction
        //     whose halves the program combines through v_readlane_b32) runs on one 64-wide subgroup, or on two
        //     32-wide ones.
        {
            auto compile = [&](const std::vector<uint32_t>& code, bool wave32, bool subgroup64) {
                sh::NativeProgram prog{};
                prog.stage = sh::HwStage::cs;
                prog.wave32 = wave32;
                prog.threadgroup_size = {wave32 ? 32u : 64u, 1, 1};
                prog.compute_pgm_rsrc2 = 0x4u;
                prog.root_layout = {rootEntry(sh::root_entry::descriptor, 0, 2, 0)};
                prog.code = code;
                sh::TargetFeatures features{};
                features.maximal_reconvergence = true;
                features.subgroup64 = subgroup64;
                features.compute_ir = sh::kShaderIrOn;
                std::string err;
                auto c = sh::compileXboxProgram(prog, &err, features);
                if (!c) std::cerr << "compile: " << err << "\n";
                return c;
            };
            // `reductions`: the OpGroupNonUniformIAdd the module must hold (a wave64 reduction: each half, and the
            // whole wave the program's combine reads).
            auto subgroupCase = [&](const char* name, const std::vector<uint32_t>& code, bool wave32, uint32_t size,
                                    size_t reductions) {
                const auto ir = compile(code, wave32, true);
                bool good = ir && ir->tir && ir->simt && ir->subgroup_size == size && validateSpirvWithTool(ir->words, name, "vulkan1.3");
                if (good)
                {
                    const std::string text = sh::disassembleSpirv(ir->words);
                    size_t n = 0;
                    for (size_t at = text.find("OpGroupNonUniformIAdd"); at != std::string::npos;
                         at = text.find("OpGroupNonUniformIAdd", at + 1u))
                    {
                        ++n;
                    }
                    good = text.find("OpGroupNonUniformShuffle") != std::string::npos && n == reductions;
                    if (!good) std::cerr << text << "\n";
                }
                if (good) std::cout << "[PASS] " << name << "\n";
                else std::cerr << "[FAIL] " << name << " (" << (ir ? ir->tir_decline : std::string("no module")) << ")\n";
                return good;
            };
            const std::vector<uint32_t> permlane = {
                0x34020082u,              // v_lshlrev_b32 v1, 2, v0
                0xDC308000u, 0x02000001u, // global_load_dword v2, v1, s[0:1]
                0xBF8C3F70u,              // s_waitcnt vmcnt(0)
                0xBE9403FFu, 0x87654321u, // s_mov_b32 s20, 0x87654321
                0xBE9503FFu, 0x0FEDCBA9u, // s_mov_b32 s21, 0xfedcba9
                0xBEFE03FFu, 0xB5F7EDDCu, // s_mov_b32 exec_lo, 0xb5f7eddc
                0xD7770007u, 0x00542902u, // v_permlane16_b32 v7, v2, s20, s21
                0xD7780808u, 0x00542902u, // v_permlanex16_b32 v8, v2, s20, s21 op_sel:[1,0]
                0xBEFE03C1u,              // s_mov_b32 exec_lo, -1
                0x4A0E1107u,              // v_add_nc_u32 v7, v7, v8
                0xDC708000u, 0x00000701u, // global_store_dword v1, v7, s[0:1]
                0xBF810000u,              // s_endpgm
            };
            ok &= subgroupCase("tir_cs_permlane", permlane, true, 32u, 0u);

            const std::vector<uint32_t> wave64 = {
                0x34020082u,              // v_lshlrev_b32 v1, 2, v0
                0xDC308000u, 0x02000001u, // global_load_dword v2, v1, s[0:1]
                0xBF8C3F70u,              // s_waitcnt vmcnt(0)
                0x161600A5u,              // v_mul_u32_u24 v11, 37, v0
                0x34161682u,              // v_lshlrev_b32 v11, 2, v11
                0xBE9403FFu, 0x87654321u, // s_mov_b32 s20, 0x87654321
                0xBE9503FFu, 0x0FEDCBA9u, // s_mov_b32 s21, 0xfedcba9
                0xBE9803FFu, 0xB5F7EDDCu, // s_mov_b32 s24, 0xb5f7eddc
                0xBE9903FFu, 0x7EDCB5F3u, // s_mov_b32 s25, 0x7edcb5f3
                0xBEFE0418u,              // s_mov_b64 exec, s[24:25]
                0xDACC0000u, 0x0300020Bu, // ds_bpermute_b32 v3, v11, v2
                0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
                0xD7780004u, 0x00542902u, // v_permlanex16_b32 v4, v2, s20, s21
                0x7E0A02FAu, 0x9F011302u, // v_mov_b32_dpp v5, v2 row_shr:3 row_mask:0x9 bank_mask:0xf
                0xD7600017u, 0x00015B02u, // v_readlane_b32 s23, v2, 45
                0xBE9A047Eu,              // s_mov_b64 s[26:27], exec
                0xBE9C101Au,              // s_bcnt1_i32_b64 s28, s[26:27]
                0xBE9D141Au,              // s_ff1_i32_b64 s29, s[26:27]
                0xBEFE04C1u,              // s_mov_b64 exec, -1
                0xD7650008u, 0x00010018u, // v_mbcnt_lo_u32_b32 v8, s24, 0
                0xD7660008u, 0x00021019u, // v_mbcnt_hi_u32_b32 v8, s25, v8
                0x7D8800A8u,              // v_cmp_gt_u32 vcc, 40, v0
                0x7E120215u,              // v_mov_b32 v9, s21
                0x02121214u,              // v_cndmask_b32 v9, s20, v9, vcc
                0x7E0C0217u,              // v_mov_b32 v6, s23
                0x4A0C0C1Cu,              // v_add_nc_u32 v6, s28, v6
                0x4A0C0C1Du,              // v_add_nc_u32 v6, s29, v6
                0x4A0C0D03u,              // v_add_nc_u32 v6, v3, v6
                0x4A0C0D04u,              // v_add_nc_u32 v6, v4, v6
                0x4A0C0D05u,              // v_add_nc_u32 v6, v5, v6
                0x4A0C0D08u,              // v_add_nc_u32 v6, v8, v6
                0x4A0C0D09u,              // v_add_nc_u32 v6, v9, v6
                0xBE8625C1u,              // s_or_saveexec_b64 s[6:7], -1
                0x7E040300u,              // v_mov_b32 v2, v0
                0x4A0404E9u, 0xDE5BC102u, // v_add_nc_u32 v2, v2, v2 dpp8:[1,0,3,2,5,4,7,6]
                0xD7780003u, 0x02010102u, // v_permlanex16_b32 v3, v2, 0, 0
                0x4A040503u,              // v_add_nc_u32 v2, v3, v2
                0xD7600014u, 0x00014102u, // v_readlane_b32 s20, v2, 32
                0x4A040414u,              // v_add_nc_u32 v2, s20, v2
                0xD7600017u, 0x00010102u, // v_readlane_b32 s23, v2, 0
                0xBEFE0406u,              // s_mov_b64 exec, s[6:7]
                0x4A0C0C17u,              // v_add_nc_u32 v6, s23, v6
                0xDC708000u, 0x00000601u, // global_store_dword v1, v6, s[0:1]
                0xDC708100u, 0x00000201u, // global_store_dword v1, v2, s[0:1] offset:256
                0xBF810000u,              // s_endpgm
            };
            ok &= subgroupCase("tir_cs_wave64_subgroup64", wave64, false, 64u, 3u);
            // On 32-wide subgroups the wave is two subgroups that exchange through workgroup memory: every wave
            // operation is its subgroup's, and only the exchanges cross the halves. The lane shuffles never leave
            // their half, so they stay shuffles of the subgroup.
            const auto split = compile(wave64, false, false);
            bool good = split && split->tir && split->simt && split->subgroup_size == 32u &&
                        validateSpirvWithTool(split->words, "tir_cs_wave64_subgroup32", "vulkan1.3");
            if (good)
            {
                const std::string text = sh::disassembleSpirv(split->words);
                good = text.find("wave_xchg") != std::string::npos && text.find("OpControlBarrier") != std::string::npos &&
                       text.find("OpGroupNonUniformBallot") != std::string::npos &&
                       text.find("OpGroupNonUniformShuffle ") != std::string::npos;
                if (!good) std::cerr << text << "\n";
            }
            if (good) std::cout << "[PASS] tir_cs_wave64_subgroup32\n";
            else std::cerr << "[FAIL] tir_cs_wave64_subgroup32 (" << (split ? split->tir_decline : std::string("no module")) << ")\n";
            ok &= good;
        }

        // 2c. A split wave64 in a workgroup of two waves: an EXEC-skip around wave operations is taken by one wave
        //     and not the other. Its code does nothing with EXEC=0 and leaves the scalar registers read after it
        //     alone, so the skip is dropped and both waves run it; a scalar result read after the skip, a loop
        //     EXEC=0 does not leave, or an s_barrier in it with another barrier or a store after it keep the skip,
        //     which declines.
        //     Within it, branches on a first lane read of a value set under its EXEC, or on whether a lane of EXEC
        //     is in a mask the same in every lane, are the same in both waves.
        {
            auto compile = [&](const std::vector<uint32_t>& code, uint32_t invocations = 128u) {
                sh::NativeProgram prog{};
                prog.stage = sh::HwStage::cs;
                prog.wave32 = false;
                prog.threadgroup_size = {invocations, 1, 1};
                prog.compute_pgm_rsrc2 = 0x4u;
                prog.root_layout = {rootEntry(sh::root_entry::descriptor, 0, 2, 0)};
                prog.code = code;
                sh::TargetFeatures features{};
                features.maximal_reconvergence = true;
                features.subgroup64 = false;
                features.compute_ir = sh::kShaderIrOn;
                std::string err;
                auto c = sh::compileXboxProgram(prog, &err, features);
                if (!c) std::cerr << "compile: " << err << "\n";
                return c;
            };
            const std::vector<uint32_t> head = {
                0x34020082u, // v_lshlrev_b32 v1, 2, v0
                0x7E040280u, // v_mov_b32 v2, 0
                0x7D8800A8u, // v_cmp_gt_u32 vcc, 40, v0
                0xBE82246Au, // s_and_saveexec_b64 s[2:3], vcc
            };
            const std::vector<uint32_t> tail = {
                0x88FE027Eu,              // s_or_b64 exec, exec, s[2:3]
                0xDC708000u, 0x00000201u, // global_store_dword v1, v2, s[0:1]
                0xBF810000u,              // s_endpgm
            };
            auto program = [&](std::vector<uint32_t> region, std::vector<uint32_t> after = {}) {
                std::vector<uint32_t> code = head;
                code.push_back(0xBF880000u | static_cast<uint32_t>(region.size())); // s_cbranch_execz past the region
                code.insert(code.end(), region.begin(), region.end());
                code.push_back(tail[0]);
                code.insert(code.end(), after.begin(), after.end());
                code.insert(code.end(), tail.begin() + 1, tail.end());
                return code;
            };
            const std::vector<uint32_t> neutral = {
                0x7E080500u, // v_readfirstlane_b32 s4, v0
                0xBE85107Eu, // s_bcnt1_i32_b64 s5, exec
                0x7E040204u, // v_mov_b32 v2, s4
                0x4A040405u, // v_add_nc_u32 v2, s5, v2
            };
            auto accepts = [&](const char* name, const std::vector<uint32_t>& code) {
                const auto dropped = compile(code);
                const bool good = dropped && dropped->tir && dropped->simt && dropped->subgroup_size == 32u &&
                                  validateSpirvWithTool(dropped->words, name, "vulkan1.3");
                if (good) std::cout << "[PASS] " << name << "\n";
                else std::cerr << "[FAIL] " << name << " (" << (dropped ? dropped->tir_decline : std::string("no module")) << ")\n";
                return good;
            };
            ok &= accepts("tir_cs_wave64_split_exec_skip", program(neutral));
            // One wave per workgroup drops the skip too, rather than deciding it through an exchange.
            {
                auto barriers = [&](const std::vector<uint32_t>& code) {
                    const auto c = compile(code, 64u);
                    if (!c || !c->tir) return size_t{0};
                    const std::string text = ame::shader::disassembleSpirv(c->words);
                    size_t n = 0;
                    for (size_t at = text.find("OpControlBarrier"); at != std::string::npos; at = text.find("OpControlBarrier", at + 1u)) ++n;
                    return n;
                };
                const size_t dropped = barriers(program(neutral));
                const size_t kept = barriers(program(neutral, {0x4A040404u})); // v_add_nc_u32 v2, s4, v2 keeps the skip
                const bool good = dropped != 0u && dropped + 1u == kept;
                if (good) std::cout << "[PASS] tir_cs_wave64_split_exec_skip_one_wave\n";
                else std::cerr << "[FAIL] tir_cs_wave64_split_exec_skip_one_wave (" << dropped << " barriers, " << kept << " with the skip kept)\n";
                ok &= good;
            }
            const std::vector<uint32_t> barrier_region = {
                0x7E080500u,              // v_readfirstlane_b32 s4, v0
                0xBF8A0000u,              // s_barrier
                0x7E040204u,              // v_mov_b32 v2, s4
                0xDC708000u, 0x00000201u, // global_store_dword v1, v2, s[0:1]
            };
            std::vector<uint32_t> barrier_end = head;
            barrier_end.push_back(0xBF880000u | static_cast<uint32_t>(barrier_region.size()));
            barrier_end.insert(barrier_end.end(), barrier_region.begin(), barrier_region.end());
            barrier_end.push_back(tail[0]);
            barrier_end.push_back(tail.back());
            ok &= accepts("tir_cs_wave64_split_exec_skip_barrier_end", barrier_end);
            ok &= accepts("tir_cs_wave64_split_exec_skip_first_lane",
                          program({
                              0x7E060287u, // v_mov_b32 v3, 7
                              0x7E080503u, // v_readfirstlane_b32 s4, v3
                              0xBF068704u, // s_cmp_eq_u32 s4, 7
                              0xBF850001u, // s_cbranch_scc1 1
                              0x7E040281u, // v_mov_b32 v2, 1
                              0x4A040404u, // v_add_nc_u32 v2, s4, v2
                              0xBE85107Eu, // s_bcnt1_i32_b64 s5, exec
                              0x4A040405u, // v_add_nc_u32 v2, s5, v2
                          }));
            ok &= accepts("tir_cs_wave64_split_exec_skip_lane_test",
                          program({
                              0xD4C50006u, 0x02010000u, // v_cmp_ne_u32_e64 s[6:7], s0, 0
                              0x87EA067Eu,              // s_and_b64 vcc, exec, s[6:7]
                              0xBF860001u,              // s_cbranch_vccz 1
                              0x7E040283u,              // v_mov_b32 v2, 3
                              0xBE85107Eu,              // s_bcnt1_i32_b64 s5, exec
                              0x4A040405u,              // v_add_nc_u32 v2, s5, v2
                          }));

            auto declines = [&](const char* name, const std::vector<uint32_t>& code) {
                const auto c = compile(code);
                const bool d = c && !c->tir && c->tir_decline == "wave64 branch that may differ between the waves of the workgroup";
                if (d) std::cout << "[PASS] " << name << "\n";
                else std::cerr << "[FAIL] " << name << " (" << (c ? (c->tir ? std::string("in TIR") : c->tir_decline) : std::string("no module")) << ")\n";
                return d;
            };
            ok &= declines("tir_cs_wave64_split_exec_skip_live_sgpr", program(neutral, {0x4A040404u})); // v_add_nc_u32 v2, s4, v2
            ok &= declines("tir_cs_wave64_split_exec_skip_loop",
                           program({
                               0x7E080500u, // v_readfirstlane_b32 s4, v0
                               0xBE860384u, // s_mov_b32 s6, 4
                               0x4A040404u, // v_add_nc_u32 v2, s4, v2
                               0x80868106u, // s_sub_u32 s6, s6, 1
                               0xBF078006u, // s_cmp_lg_u32 s6, 0
                               0xBF85FFFCu, // s_cbranch_scc1 -4
                           }));
            ok &= declines("tir_cs_wave64_split_exec_skip_barrier",
                           program(
                               {
                                   0x7E080500u, // v_readfirstlane_b32 s4, v0
                                   0xBF8A0000u, // s_barrier
                                   0x7E040204u, // v_mov_b32 v2, s4
                               },
                               {0xBF8A0000u})); // s_barrier
            ok &= declines("tir_cs_wave64_split_exec_skip_barrier_write",
                           program({
                               0x7E080500u, // v_readfirstlane_b32 s4, v0
                               0xBF8A0000u, // s_barrier
                               0x7E040204u, // v_mov_b32 v2, s4
                           }));
            ok &= declines("tir_cs_wave64_split_exec_skip_first_lane_varying",
                           program({
                               0x7E080500u, // v_readfirstlane_b32 s4, v0
                               0xBF068004u, // s_cmp_eq_u32 s4, 0
                               0xBF850001u, // s_cbranch_scc1 1
                               0x7E040281u, // v_mov_b32 v2, 1
                           }));

            // A word the wave's own lanes store, read back with one scalar load and branched on: each subgroup
            // loads it itself and may see the other's store or not, so the branch (around an exchange) is not
            // provably taken alike and the split declines.
            {
                const auto c = compile(
                    {
                        0x34020082u,              // v_lshlrev_b32 v1, 2, v0
                        0x7E060281u,              // v_mov_b32 v3, 1
                        0x7E080280u,              // v_mov_b32 v4, 0
                        0xDC708000u, 0x00000004u, // global_store_dword v4, v0, s[0:1]
                        0xBF8C3F70u,              // s_waitcnt vmcnt(0)
                        0xF4010200u, 0xFA000000u, // s_load_dword s8, s[0:1], 0x0 glc
                        0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
                        0xBF06BF08u,              // s_cmp_eq_u32 s8, 63
                        0xBF850003u,              // s_cbranch_scc1 3
                        0xD7600009u, 0x00015100u, // v_readlane_b32 s9, v0, 40
                        0x7E040209u,              // v_mov_b32 v2, s9
                        0xDC708000u, 0x00000201u, // global_store_dword v1, v2, s[0:1]
                        0xBF810000u,              // s_endpgm
                    },
                    64u);
                const bool good = c && !c->tir && c->tir_decline == "wave64 branch on a value that may differ between lanes";
                if (good) std::cout << "[PASS] tir_cs_wave64_split_reloaded_counter\n";
                else std::cerr << "[FAIL] tir_cs_wave64_split_reloaded_counter (" << (c ? (c->tir ? std::string("in TIR") : c->tir_decline) : std::string("no module")) << ")\n";
                ok &= good;
            }

            // Readlanes of lanes in the high subgroup that do not depend on one another publish their values
            // around one barrier; one that reads the sum waits for the next.
            {
                const auto c = compile({
                    0x34020082u,              // v_lshlrev_b32 v1, 2, v0
                    0xD7600004u, 0x00015100u, // v_readlane_b32 s4, v0, 40
                    0xD7600005u, 0x00016500u, // v_readlane_b32 s5, v0, 50
                    0x80040504u,              // s_add_u32 s4, s4, s5
                    0x4A040004u,              // v_add_nc_u32 v2, s4, v0
                    0xD7600006u, 0x00016102u, // v_readlane_b32 s6, v2, 48
                    0x7E040206u,              // v_mov_b32 v2, s6
                    0xDC708000u, 0x00000201u, // global_store_dword v1, v2, s[0:1]
                    0xBF810000u,              // s_endpgm
                });
                size_t barriers = 0;
                if (c)
                {
                    const std::string text = ame::shader::disassembleSpirv(c->words);
                    for (size_t at = text.find("OpControlBarrier"); at != std::string::npos;
                         at = text.find("OpControlBarrier", at + 1u))
                    {
                        ++barriers;
                    }
                }
                const bool good = c && c->tir && c->simt && c->subgroup_size == 32u && barriers == 2u &&
                                  validateSpirvWithTool(c->words, "tir_cs_wave64_split_grouped_exchanges", "vulkan1.3");
                if (good) std::cout << "[PASS] tir_cs_wave64_split_grouped_exchanges\n";
                else std::cerr << "[FAIL] tir_cs_wave64_split_grouped_exchanges (" << barriers << " barriers, "
                               << (c ? c->tir_decline : std::string("no module")) << ")\n";
                ok &= good;
            }
        }

        // 3. The same program without the wave operations runs per thread: no subgroup operation is left.
        {
            const std::vector<uint32_t> code = {
                0x34020082u,              // v_lshlrev_b32 v1, 2, v0
                0xD8340000u, 0x00000001u, // ds_write_b32 v1, v0
                0xBF8A0000u,              // s_barrier
                0xD8D80004u, 0x02000001u, // ds_read_b32 v2, v1 offset:4
                0xDC708000u, 0x00000201u, // global_store_dword v1, v2, s[0:1]
                0xBF810000u,              // s_endpgm
            };
            sh::NativeProgram prog{};
            prog.stage = sh::HwStage::cs;
            prog.wave32 = true;
            prog.threadgroup_size = {32, 1, 1};
            prog.lds_bytes = 256;
            prog.compute_pgm_rsrc2 = 0x4u;
            prog.root_layout = {rootEntry(sh::root_entry::descriptor, 0, 2, 0)};
            prog.code = code;
            sh::TargetFeatures features{};
            features.maximal_reconvergence = true;
            features.compute_ir = sh::kShaderIrOn;
            std::string err;
            const auto ir = sh::compileXboxProgram(prog, &err, features);
            bool good = ir && ir->tir && ir->per_thread && !ir->simt && validateSpirvWithTool(ir->words, "tir_cs_per_thread", "vulkan1.3");
            if (good)
            {
                const std::string text = sh::disassembleSpirv(ir->words);
                good = text.find("OpGroupNonUniform") == std::string::npos && text.find("OpControlBarrier") != std::string::npos;
                if (!good) std::cerr << text << "\n";
            }
            if (good) std::cout << "[PASS] tir_cs_per_thread\n";
            else std::cerr << "[FAIL] tir_cs_per_thread (" << (ir ? ir->tir_decline : err) << ")\n";
            ok &= good;
        }

        // 3b. A per-lane loop of the subgroup class (lanes leave it as their trip count runs out) stays a loop per
        //     invocation unless its iterations reach what the hardware keeps for the lanes that left: another
        //     lane's register (v_readlane_b32), or scalar state the wave reads after the loop (an SGPR counter).
        //     Those branch for the whole wave, which shows as a subgroup vote on EXEC.
        {
            constexpr uint32_t kNop = 0xBF800000u;
            auto loop = [&](bool readlane, bool counter) {
                return std::vector<uint32_t>{
                    0xD7650007u, 0x000100C1u,                    // v_mbcnt_lo_u32_b32 v7, -1, 0 (the subgroup class)
                    0x7E0C0280u,                                 // v_mov_b32 v6, 0
                    0x36060087u,                                 // v_and_b32 v3, 7, v0
                    0xBE940380u,                                 // s_mov_b32 s20, 0
                    0x7D8A0680u,                                 // loop: v_cmp_ne_u32 vcc_lo, 0, v3
                    0x877E6A7Eu,                                 // s_and_b32 exec_lo, exec_lo, vcc_lo
                    0xBF880006u,                                 // s_cbranch_execz done
                    readlane ? 0xD760001Cu : kNop,               // v_readlane_b32 s28, v0, 15
                    readlane ? 0x02011F00u : kNop,
                    readlane ? 0x3A0C0C1Cu : kNop,               // v_xor_b32 v6, s28, v6
                    counter ? 0x80148114u : kNop,                // s_add_u32 s20, s20, 1
                    0x4E060681u,                                 // v_subrev_nc_u32 v3, 1, v3
                    0xBF82FFF7u,                                 // s_branch loop
                    0xBEFE03C1u,                                 // done: s_mov_b32 exec_lo, -1
                    0x4A0C0C14u,                                 // v_add_nc_u32 v6, s20, v6
                    0x4A0C0F06u,                                 // v_add_nc_u32 v6, v6, v7
                    0x341C0082u,                                 // v_lshlrev_b32 v14, 2, v0
                    0xDC708000u, 0x0002060Eu,                    // global_store_dword v14, v6, s[2:3]
                    0xBF810000u,                                 // s_endpgm
                };
            };
            auto votes = [&](const std::vector<uint32_t>& code, const char* label) -> int {
                sh::NativeProgram prog{};
                prog.stage = sh::HwStage::cs;
                prog.wave32 = true;
                prog.threadgroup_size = {32, 1, 1};
                prog.compute_pgm_rsrc2 = 0x4u;
                prog.root_layout = {rootEntry(sh::root_entry::descriptor, 0, 2, 0),
                                    rootEntry(sh::root_entry::descriptor, 2, 2, 1)};
                prog.code = code;
                sh::TargetFeatures features{};
                features.maximal_reconvergence = true;
                features.compute_ir = sh::kShaderIrOn;
                std::string err;
                const auto ir = sh::compileXboxProgram(prog, &err, features);
                if (!ir || !ir->tir || !ir->simt || !validateSpirvWithTool(ir->words, label, "vulkan1.3"))
                {
                    std::cerr << "[FAIL] " << label << " (" << (ir ? ir->tir_decline : err) << ")\n";
                    return -1;
                }
                const std::string text = sh::disassembleSpirv(ir->words);
                int n = 0;
                for (size_t at = text.find("OpGroupNonUniformAny "); at != std::string::npos;
                     at = text.find("OpGroupNonUniformAny ", at + 1))
                {
                    ++n;
                }
                return n;
            };
            const int lanes = votes(loop(true, false), "tir_cs_wave_loop_readlane");
            const int scalar = votes(loop(false, true), "tir_cs_wave_loop_counter");
            const int neither = votes(loop(false, false), "tir_cs_wave_loop_neither");
            const bool good = lanes > 0 && scalar > 0 && neither == 0;
            if (good) std::cout << "[PASS] tir_cs_wave_loop\n";
            else std::cerr << "[FAIL] tir_cs_wave_loop (EXEC votes: readlane " << lanes << ", counter " << scalar
                           << ", neither " << neither << ")\n";
            ok &= good;
        }

        // 3c. The loop budget leaves a loop at its back edge: a value the body defines for use after the loop (v8)
        //     is not carried around the loop, and the header branches into the body unconditionally.
        {
            const std::vector<uint32_t> code = {
                0xBE940380u,              // s_mov_b32 s20, 0
                0x7E0C0280u,              // v_mov_b32 v6, 0
                0x80148114u,              // loop: s_add_u32 s20, s20, 1
                0x4A0C0C14u,              // v_add_nc_u32 v6, s20, v6
                0x3A100014u,              // v_xor_b32 v8, s20, v0
                0xBF078814u,              // s_cmp_lg_u32 s20, 8
                0xBF85FFFBu,              // s_cbranch_scc1 loop
                0x4A0C0D08u,              // v_add_nc_u32 v6, v8, v6
                0x341C0082u,              // v_lshlrev_b32 v14, 2, v0
                0xDC708000u, 0x0002060Eu, // global_store_dword v14, v6, s[2:3]
                0xBF810000u,              // s_endpgm
            };
            sh::NativeProgram prog{};
            prog.stage = sh::HwStage::cs;
            prog.wave32 = true;
            prog.threadgroup_size = {32, 1, 1};
            prog.compute_pgm_rsrc2 = 0x4u;
            prog.root_layout = {rootEntry(sh::root_entry::descriptor, 0, 2, 0),
                                rootEntry(sh::root_entry::descriptor, 2, 2, 1)};
            prog.code = code;
            sh::TargetFeatures features{};
            features.maximal_reconvergence = true;
            features.compute_ir = sh::kShaderIrOn;
            std::string err;
            const auto ir = sh::compileXboxProgram(prog, &err, features);
            bool good = ir && ir->tir && validateSpirvWithTool(ir->words, "tir_cs_loop_budget_latch", "vulkan1.3");
            std::string why;
            if (good)
            {
                // Header: its phis, then OpLoopMerge %merge %continue and an unconditional branch. Continue block:
                // OpBranchConditional %ok %header %merge.
                std::istringstream lines(sh::disassembleSpirv(ir->words));
                std::vector<std::string> text;
                for (std::string l; std::getline(lines, l);) text.push_back(l);
                auto tokens = [](const std::string& l) {
                    std::istringstream s(l);
                    std::vector<std::string> t;
                    for (std::string w; s >> w;) t.push_back(w);
                    return t;
                };
                size_t loops = 0;
                for (size_t i = 0; i < text.size(); ++i)
                {
                    const auto t = tokens(text[i]);
                    if (t.empty() || t[0] != "OpLoopMerge" || t.size() < 3) continue;
                    ++loops;
                    size_t h = i;
                    while (h > 0 && text[h].find("OpLabel") == std::string::npos) --h;
                    const std::string header = tokens(text[h])[0];
                    size_t phis = 0;
                    for (size_t k = h + 1; k < i; ++k) phis += text[k].find("OpPhi") != std::string::npos;
                    // s20, v6 and the budget counter.
                    if (phis > 3u) why += " header phis " + std::to_string(phis);
                    if (i + 1 >= text.size() || tokens(text[i + 1])[0] != "OpBranch") why += " header branch";
                    bool back_edge = false;
                    for (size_t k = 0; k < text.size(); ++k)
                    {
                        const auto c = tokens(text[k]);
                        if (c.size() < 3 || c[0] != t[2] || c[2] != "OpLabel") continue;
                        for (size_t j = k + 1; j < text.size(); ++j)
                        {
                            const auto b = tokens(text[j]);
                            if (b.empty() || (b[0] != "OpBranch" && b[0] != "OpBranchConditional")) continue;
                            back_edge = b.size() == 4 && b[0] == "OpBranchConditional" && b[2] == header &&
                                        b[3] == t[1];
                            break;
                        }
                    }
                    if (!back_edge) why += " back edge";
                }
                if (loops != 1u) why += " loops " + std::to_string(loops);
                good = why.empty();
                if (!good) std::cerr << sh::disassembleSpirv(ir->words) << "\n";
            }
            if (good) std::cout << "[PASS] tir_cs_loop_budget_latch\n";
            else std::cerr << "[FAIL] tir_cs_loop_budget_latch (" << (ir ? ir->tir_decline : err) << why << ")\n";
            ok &= good;
        }

        // 4. The runtime's form (DispatchX thread limits): a barrier-free program returns at entry outside the
        //    limits and keeps EXEC known (only the check and the user data it reads are added); with s_barrier
        //    every invocation stays (Vulkan needs the whole workgroup at the barrier) and EXEC starts at the limits.
        {
            auto countReturns = [](const std::vector<uint32_t>& w) {
                size_t n = 0;
                for (size_t i = 5; i < w.size();)
                {
                    const uint32_t wc = w[i] >> 16;
                    if (wc == 0u) break;
                    if ((w[i] & 0xFFFFu) == spv::OpReturn) ++n;
                    i += wc;
                }
                return n;
            };
            const std::vector<uint32_t> no_barrier = {
                0xD7650003u, 0x000100C1u, // v_mbcnt_lo_u32_b32 v3, -1, 0
                0x34020082u,              // v_lshlrev_b32 v1, 2, v0
                0x7E080503u,              // v_readfirstlane_b32 s4, v3
                0x4A040604u,              // v_add_nc_u32 v2, s4, v3
                0xDC708000u, 0x00000201u, // global_store_dword v1, v2, s[0:1]
                0xBF810000u,              // s_endpgm
            };
            const std::vector<uint32_t> barrier = {
                0x34020082u,              // v_lshlrev_b32 v1, 2, v0
                0xD8340000u, 0x00000001u, // ds_write_b32 v1, v0
                0xBF8A0000u,              // s_barrier
                0xD8D80004u, 0x02000001u, // ds_read_b32 v2, v1 offset:4
                0xD7650003u, 0x000100C1u, // v_mbcnt_lo_u32_b32 v3, -1, 0
                0x7E080502u,              // v_readfirstlane_b32 s4, v2
                0x4A040604u,              // v_add_nc_u32 v2, s4, v3
                0xDC708000u, 0x00000201u, // global_store_dword v1, v2, s[0:1]
                0xBF810000u,              // s_endpgm
            };
            for (const bool with_barrier : {false, true})
            {
                const char* label = with_barrier ? "tir_cs_limits_barrier" : "tir_cs_limits_exit";
                sh::NativeProgram prog{};
                prog.stage = sh::HwStage::cs;
                prog.wave32 = true;
                prog.threadgroup_size = {32, 1, 1};
                prog.lds_bytes = with_barrier ? 256u : 0u;
                prog.compute_pgm_rsrc2 = 0x4u;
                prog.root_layout = {rootEntry(sh::root_entry::descriptor, 0, 2, 0)};
                prog.code = with_barrier ? barrier : no_barrier;
                sh::TargetFeatures features{};
                features.maximal_reconvergence = true;
                features.compute_ir = sh::kShaderIrOn;
                std::string err;
                const auto limited = sh::compileXboxCompute(prog, &err, features);
                const auto plain = sh::compileXboxProgram(prog, &err, features);
                bool good = limited && plain && limited->spirv.tir && limited->spirv.simt &&
                            validateSpirvWithTool(limited->spirv.words, label, "vulkan1.3");
                if (good)
                {
                    const auto& w = limited->spirv.words;
                    const std::string text = sh::disassembleSpirv(w);
                    const bool limit_cmp = text.find("OpULessThan") != std::string::npos;
                    if (with_barrier)
                    {
                        good = limit_cmp && countReturns(w) == 1u && text.find("OpControlBarrier") != std::string::npos;
                    }
                    else
                    {
                        good = limit_cmp && countReturns(w) == 2u && w.size() <= plain->words.size() + 200u;
                    }
                    if (!good)
                    {
                        std::cerr << text << "\n" << w.size() << " words with the limits, " << plain->words.size()
                                  << " without\n";
                    }
                }
                if (good) std::cout << "[PASS] " << label << "\n";
                else std::cerr << "[FAIL] " << label << " (" << (limited ? limited->spirv.tir_decline : err) << ")\n";
                ok &= good;
            }
        }

        // 5. A code table load through a run-time address whose destination overlaps its base
        //    (s_load_dwordx4 s[10:13], s[10:11]): every dword's table index comes from the address, never from a
        //    dword the load already wrote (prefilter_env_map read dwords 1..3 at the first dword's value).
        {
            const std::vector<uint32_t> code = {
                0xF4000100u, 0xFA000000u, // s_load_dword s4, s[0:1], 0x0
                0xBE8A1F00u,              // s_getpc_b64 s[10:11] (PC 12)
                0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
                0x800A040Au,              // s_add_u32 s10, s10, s4
                0x820B800Bu,              // s_addc_u32 s11, s11, 0
                0x800AFF0Au, 64u,         // s_add_u32 s10, s10, 64 (the table at byte 76)
                0xF4080285u, 0xFA000000u, // s_load_dwordx4 s[10:13], s[10:11], 0x0
                0x34020082u,              // v_lshlrev_b32 v1, 2, v0
                0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
                0x4A06000Au,              // v_add_nc_u32 v3, s10, v0
                0x3A06060Bu,              // v_xor_b32 v3, s11, v3
                0x4A06060Cu,              // v_add_nc_u32 v3, s12, v3
                0x3A06060Du,              // v_xor_b32 v3, s13, v3
                0xDC708000u, 0x00000301u, // global_store_dword v1, v3, s[0:1]
                0xBF810000u,              // s_endpgm
                0x13579BDFu, 0x2468ACE0u, 0xCAFEF00Du, 0x0BADBEEFu, 0x01234567u, 0x89ABCDEFu, 0x0F1E2D3Cu, 0x4B5A6978u,
            };
            sh::NativeProgram prog{};
            prog.stage = sh::HwStage::cs;
            prog.wave32 = true;
            prog.threadgroup_size = {32, 1, 1};
            prog.compute_pgm_rsrc2 = 0x4u;
            prog.root_layout = {rootEntry(sh::root_entry::descriptor, 0, 2, 0)};
            prog.code = code;
            sh::TargetFeatures features{};
            features.maximal_reconvergence = true;
            features.compute_ir = sh::kShaderIrOn;
            std::string err;
            const auto ir = sh::compileXboxProgram(prog, &err, features);
            bool good = ir && ir->tir && validateSpirvWithTool(ir->words, "tir_cs_code_table_overlap", "vulkan1.3");
            if (good)
            {
                // Def-use over the module: the ids each result reads (literal operands of the few ops that have them
                // skipped), the code table variable and its element loads.
                const auto& w = ir->words;
                std::unordered_map<uint32_t, std::vector<uint32_t>> reads;
                std::vector<uint32_t> table_indices;
                std::unordered_set<uint32_t> chains;
                std::unordered_set<uint32_t> table_loads;
                uint32_t table = 0;
                for (size_t i = 5; i < w.size();)
                {
                    const uint32_t wc = w[i] >> 16;
                    const uint32_t op = w[i] & 0xFFFFu;
                    if (wc == 0u || i + wc > w.size()) break;
                    if (op == spv::OpName && wc >= 3u &&
                        std::string_view(reinterpret_cast<const char*>(&w[i + 2])).starts_with("program_code"))
                    {
                        table = w[i + 1];
                    }
                    const bool typed_result = op != spv::OpName && op != spv::OpDecorate && op != spv::OpMemberDecorate &&
                                              op != spv::OpStore && op != spv::OpEntryPoint && op != spv::OpExecutionMode &&
                                              op != spv::OpBranch && op != spv::OpBranchConditional &&
                                              op != spv::OpSelectionMerge && op != spv::OpLoopMerge &&
                                              op != spv::OpReturn && op != spv::OpCapability && op != spv::OpExtension &&
                                              op != spv::OpMemoryModel && op != spv::OpLabel;
                    if (typed_result && wc >= 3u)
                    {
                        size_t first = i + 3;
                        size_t last = i + wc;
                        if (op == spv::OpExtInst) first += 2;
                        if (op == spv::OpCompositeExtract) last = std::min(last, first + 1);
                        reads[w[i + 2]] = std::vector<uint32_t>(w.begin() + static_cast<ptrdiff_t>(first),
                                                                w.begin() + static_cast<ptrdiff_t>(last));
                        if (op == spv::OpAccessChain && table != 0u && w[i + 3] == table)
                        {
                            chains.insert(w[i + 2]);
                            table_indices.insert(table_indices.end(), w.begin() + static_cast<ptrdiff_t>(i + 4),
                                                 w.begin() + static_cast<ptrdiff_t>(i + wc));
                        }
                        if (op == spv::OpLoad && chains.contains(w[i + 3])) table_loads.insert(w[i + 2]);
                    }
                    i += wc;
                }
                std::unordered_set<uint32_t> seen;
                std::vector<uint32_t> stack = table_indices;
                bool from_table = false;
                while (!stack.empty() && !from_table)
                {
                    const uint32_t id = stack.back();
                    stack.pop_back();
                    if (!seen.insert(id).second) continue;
                    from_table = table_loads.contains(id);
                    if (const auto it = reads.find(id); it != reads.end())
                    {
                        stack.insert(stack.end(), it->second.begin(), it->second.end());
                    }
                }
                // The guest half of the s_load_dwordx4 is one vector load (the dword-by-dword path of a span across
                // two table entries aside).
                std::unordered_set<uint32_t> vec4;
                std::unordered_set<uint32_t> vec4_ptrs;
                size_t guest_pointers = 0;
                for (size_t k = 5; k < w.size(); k += w[k] >> 16)
                {
                    const uint32_t op = w[k] & 0xFFFFu;
                    if (op == spv::OpTypeVector && w[k + 3] == 4u) vec4.insert(w[k + 1]);
                    if (op == spv::OpTypePointer && w[k + 2] == spv::StorageClassPhysicalStorageBuffer &&
                        vec4.contains(w[k + 3]))
                    {
                        vec4_ptrs.insert(w[k + 1]);
                    }
                    guest_pointers += op == spv::OpConvertUToPtr && vec4_ptrs.contains(w[k + 1]);
                }
                good = !table_indices.empty() && !table_loads.empty() && !from_table && guest_pointers == 1u;
                if (!good)
                {
                    std::cerr << sh::disassembleSpirv(w) << "\n" << table_indices.size() << " table indices, "
                              << (from_table ? "one derives from a table word" : "none from a table word") << ", "
                              << guest_pointers << " guest pointers\n";
                }
            }
            if (good) std::cout << "[PASS] tir_cs_code_table_overlap\n";
            else std::cerr << "[FAIL] tir_cs_code_table_overlap (" << (ir ? ir->tir_decline : err) << ")\n";
            ok &= good;
        }
        return ok;
    }
} // namespace

int main()
{
    bool ok = true;
    ok &= testDxbcParse();
    ok &= testAllShaders();
    ok &= testGraphicsStages();
    ok &= testRootData();
    ok &= testSpirvOptimize();
    ok &= testSsaWidePhi();
    ok &= testSsaCongruentPhis();
    ok &= testStructuredCfg();
    ok &= testWholeHeapBindless();
    ok &= testFspxAndCoalescedDescriptors();
    ok &= testComputeParameterSpillAndRawMubuf();
    ok &= testLaneSpilledDescriptors();
    ok &= testLaneSpillNeighbours();
    ok &= testWave64HalfMaskCoherenceAndDispatchLimits();
    ok &= testWave64LdsLockstep();
    ok &= testTir();
    ok &= testTirCompute();
    if (!ok)
    {
        std::cerr << "Shader tests FAILED.\n";
        return 1;
    }
    std::cout << "All shader compiler & SPIR-V validation tests PASSED!\n";
    return 0;
}
