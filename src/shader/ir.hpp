#pragma once

#include "shader/gfx10_isa.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ame::shader::ir
{
    enum class CmpPred : uint8_t
    {
        f = 0,
        lt = 1,
        eq = 2,
        le = 3,
        gt = 4,
        lg = 5, // ne for int, ordered != for float
        ge = 6,
        o = 7,
        u = 8,
        nge = 9,
        nlg = 10,
        ngt = 11,
        nle = 12,
        neq = 13,
        nlt = 14,
        tru = 15,
    };

    enum class CmpType : uint8_t
    {
        f32,
        i32,
        u32,
        f16,
        i16,
        u16,
        i64,
        u64,
        f64,
    };

    enum class AtomicKind : uint8_t
    {
        add,
        sub,
        and_,
        or_,
        xor_,
        umin,
        umax,
        smin,
        smax,
        swap,
        cmpswap,
        inc,
        dec,
        csub,     // unsigned saturating subtract
        fmin,     // float kinds compare as floats (IEEE minNum/maxNum, see emitAtomicRmw)
        fmax,
        fcmpswap,
    };

    // MIMG sample/gather variant flags parsed from the opcode name suffixes.
    namespace mimg_flag
    {
        constexpr uint16_t lod = 1u << 0;     // _l
        constexpr uint16_t lz = 1u << 1;      // _lz
        constexpr uint16_t bias = 1u << 2;    // _b
        constexpr uint16_t compare = 1u << 3; // _c
        constexpr uint16_t offset = 1u << 4;  // _o
        constexpr uint16_t deriv = 1u << 5;   // _d / _cd
        constexpr uint16_t clamp = 1u << 6;   // _cl
    } // namespace mimg_flag

    enum class OpKind : uint16_t
    {
        // Control & sync
        nop,
        endpgm,
        barrier,
        wait_vscnt,
        branch,
        cbranch_scc0,
        cbranch_scc1,
        cbranch_vccz,
        cbranch_vccnz,
        cbranch_execz,
        cbranch_execnz,

        // Scalar ALU (SOP1 / SOP2 / SOPK / SOPC)
        s_mov,
        s_mov_b64,
        s_cmov,
        s_cselect,
        s_not,
        s_abs_i32,
        s_brev,
        s_add_u32,
        s_sub_u32,
        s_add_i32,
        s_sub_i32,
        s_addc_u32,
        s_subb_u32,
        s_mul_i32,
        s_mul_hi_u32,
        s_mul_hi_i32,
        s_min_i32,
        s_min_u32,
        s_max_i32,
        s_max_u32,
        s_and,
        s_or,
        s_xor,
        s_andn2,
        s_orn2,
        s_nand,
        s_nor,
        s_xnor,
        s_and_saveexec,
        s_or_saveexec,
        s_xor_saveexec,
        s_andn2_saveexec,
        s_orn2_saveexec,
        s_nand_saveexec,
        s_nor_saveexec,
        s_xnor_saveexec,
        s_andn1_saveexec,
        s_orn1_saveexec,
        s_lshl,
        s_lshr,
        s_ashr,
        s_lshl1_add_u32,
        s_lshl2_add_u32,
        s_lshl3_add_u32,
        s_lshl4_add_u32,
        s_bfe_u32,
        s_bfe_i32,
        s_bfm_b32,
        s_sext_i32_i8,
        s_sext_i32_i16,
        s_bcnt1_i32_b32,
        s_ff1_i32_b32,
        s_flbit_i32_b32,
        s_cmp,
        s_bitcmp0_b32,
        s_bitcmp1_b32,
        s_bitset0_b32,
        s_bitset1_b32,

        // Wave-mask scalar ops (operate on the full wave mask: 32 or 64 lanes)
        s_wqm,
        s_bcnt1_i32_b64,
        s_ff1_i32_b64,
        s_andn2_wrexec,
        s_andn1_wrexec,
        s_lshl_b64,
        s_lshr_b64,
        s_bfm_b64,

        // Vector moves & selects
        v_mov,
        v_cndmask,

        // Vector FP32 ALU
        v_add_f32,
        v_sub_f32,
        v_subrev_f32,
        v_mul_f32,
        v_mul_legacy_f32,
        v_fma_f32,
        v_mad_f32,
        v_mad_legacy_f32,
        v_fmac_f32,
        v_mac_f32,
        v_mac_legacy_f32,
        v_min_f32,
        v_max_f32,
        v_min3_f32,
        v_max3_f32,
        v_med3_f32,
        v_trunc_f32,
        v_ceil_f32,
        v_floor_f32,
        v_rndne_f32,
        v_fract_f32,
        v_sqrt_f32,
        v_rcp_f32,
        v_rsq_f32,
        v_exp_f32,
        v_log_f32,
        v_sin_f32,
        v_cos_f32,
        v_ldexp_f32,

        // Vector conversions & FP16 scalar/pack
        v_cvt_f32_i32,
        v_cvt_f32_u32,
        v_cvt_i32_f32,
        v_cvt_u32_f32,
        v_cvt_flr_i32_f32,
        v_cvt_rpi_i32_f32,
        v_cvt_pkrtz_f16_f32,
        v_cvt_f16_f32,
        v_cvt_f32_f16,
        v_pack_b32_f16,
        v_cvt_f32_ubyte0,
        v_cvt_f32_ubyte1,
        v_cvt_f32_ubyte2,
        v_cvt_f32_ubyte3,
        v_add_f16,
        v_sub_f16,
        v_subrev_f16,
        v_mul_f16,
        v_min_f16,
        v_max_f16,
        v_fma_f16,
        v_fmac_f16,

        // FP16 unary and three-operand ALU, evaluated in native f16
        v_rcp_f16,
        v_rsq_f16,
        v_sqrt_f16,
        v_exp_f16,
        v_log_f16,
        v_sin_f16,
        v_cos_f16,
        v_trunc_f16,
        v_floor_f16,
        v_ceil_f16,
        v_rndne_f16,
        v_ldexp_f16,
        v_min3_f16,
        v_max3_f16,
        v_med3_f16,

        // 16-bit integer VALU (VOP3; the result replaces one half of the VGPR)
        v_lshlrev_b16,
        v_lshrrev_b16,
        v_ashrrev_i16,
        v_add_nc_u16,
        v_sub_nc_u16,
        v_add_nc_i16,
        v_sub_nc_i16,
        v_mul_lo_u16,
        v_max_u16,
        v_max_i16,
        v_min_u16,
        v_min_i16,
        v_mad_u16,
        v_mad_i16,
        v_min3_i16,
        v_max3_i16,
        v_med3_i16,
        v_min3_u16,
        v_max3_u16,
        v_med3_u16,

        // VOP3P packed 16-bit ALU
        v_pk_add_f16,
        v_pk_mul_f16,
        v_pk_fma_f16,
        v_pk_fmac_f16,
        v_pk_min_f16,
        v_pk_max_f16,
        v_pk_add_u16,
        v_pk_add_i16,
        v_pk_sub_u16,
        v_pk_sub_i16,
        v_pk_mul_lo_u16,
        v_pk_min_u16,
        v_pk_max_u16,
        v_pk_min_i16,
        v_pk_max_i16,
        v_pk_lshlrev_b16,
        v_pk_lshrrev_b16,
        v_pk_ashrrev_i16,
        v_pk_mad_i16,
        v_pk_mad_u16,

        // Integer dot products (VOP3P; v_dot4c_i32_i8 is the VOP2 form accumulating into the destination)
        v_dot2_i32_i16,
        v_dot2_u32_u16,
        v_dot4_i32_i8,
        v_dot4_u32_u8,
        v_dot8_i32_i4,
        v_dot8_u32_u4,
        v_dot4c_i32_i8,

        // Wave / lane mask bit count & broadcast
        v_mbcnt_lo_u32_b32,
        v_mbcnt_hi_u32_b32,
        v_readfirstlane_b32,
        v_readlane_b32,
        v_writelane_b32,
        v_permlane16_b32,
        v_permlanex16_b32,

        // Vector integer & bitwise ALU
        v_add_u32,
        v_sub_u32,
        v_subrev_u32,
        v_add_co_ci_u32,
        v_sub_co_ci_u32,
        v_subrev_co_ci_u32,
        v_min_i32,
        v_max_i32,
        v_min_u32,
        v_max_u32,
        v_min3_i32,
        v_max3_i32,
        v_med3_i32,
        v_min3_u32,
        v_max3_u32,
        v_med3_u32,
        v_lshlrev_b32,
        v_lshrrev_b32,
        v_ashrrev_i32,
        v_and_b32,
        v_or_b32,
        v_xor_b32,
        v_xnor_b32,
        v_not_b32,
        v_mul_lo_u32,
        v_mul_hi_u32,
        v_mul_hi_i32,
        v_mul_i32_i24,
        v_mul_u32_u24,
        v_mad_i32_i24,
        v_mad_u32_u24,
        v_mad_u64_u32, // {sdst carry, vdst[2]} = src0 * src1 + src2[2]
        v_mad_i64_i32,
        v_bfe_u32,
        v_bfe_i32,
        v_bfi_b32,
        v_bfm_b32,
        v_bfrev_b32,
        v_ffbh_u32,
        v_ffbl_b32,
        v_bcnt_u32_b32,
        v_alignbit_b32,
        v_alignbyte_b32,
        v_perm_b32,
        v_lshl_add_u32,
        v_add_lshl_u32,
        v_lshl_or_b32,
        v_and_or_b32,
        v_or3_b32,
        v_add3_u32,
        v_xor3_b32,
        v_xad_u32,
        v_cvt_pk_u8_f32,
        v_ffbh_i32,

        // Vector FP64 ALU (VGPR pairs; omod is ignored by the hardware)
        v_add_f64,
        v_mul_f64,
        v_fma_f64,
        v_min_f64,
        v_max_f64,
        v_ldexp_f64,
        v_trunc_f64,
        v_ceil_f64,
        v_floor_f64,
        v_rndne_f64,
        v_fract_f64,
        v_frexp_mant_f64,
        v_frexp_exp_i32_f64,
        v_rcp_f64,
        v_rsq_f64,
        v_sqrt_f64,
        v_cvt_f32_f64,
        v_cvt_f64_f32,
        v_cvt_i32_f64,
        v_cvt_u32_f64,
        v_cvt_f64_i32,
        v_cvt_f64_u32,
        v_div_scale_f64, // {sdst, vdst[2]}: the pre-scaled operand and the post-scale flag
        v_div_fmas_f64,  // reads VCC
        v_div_fixup_f64,
        v_trig_preop_f64,

        // M0-relative VGPR moves and register swap
        v_movrels_b32,
        v_movreld_b32,
        v_movrelsd_b32,
        v_swap_b32,

        // Vector compare (VOPC / VOP3-VOPC)
        v_cmp,
        v_cmp_class,

        // Cubemap coordinate helpers and 64-bit VALU shifts
        v_cubeid_f32,
        v_cubesc_f32,
        v_cubetc_f32,
        v_cubema_f32,
        v_lshlrev_b64,
        v_lshrrev_b64,
        v_ashrrev_i64,

        // Program counter (PC-relative constant tables)
        s_getpc_b64,

        // Mixed-precision FMA (VOP3P v_fma_mix*)
        v_fma_mix_f32,
        v_fma_mixlo_f16,
        v_fma_mixhi_f16,

        // Global memory
        global_load,
        global_store,
        global_load_sub,  // global_load_{u,s}{byte,short}[_d16[_hi]]
        global_store_sub, // global_store_{byte,short}[_d16_hi]
        global_atomic,    // global_atomic_* (kind in `atomic`, 64-bit forms have mem_bytes 8)

        // Scalar memory (SMEM)
        s_load,
        s_buffer_load,

        // Buffer memory & atomics (MUBUF)
        buffer_load,
        buffer_store,
        buffer_atomic_add,
        buffer_atomic_sub,
        buffer_atomic_and,
        buffer_atomic_or,
        buffer_atomic_xor,
        buffer_atomic_umin,
        buffer_atomic_umax,
        buffer_atomic_smin,
        buffer_atomic_smax,
        buffer_atomic_swap,
        buffer_atomic_cmpswap,
        buffer_atomic_inc,
        buffer_atomic_dec,
        buffer_atomic, // the other MUBUF atomics: kind in `atomic`, 64-bit forms have mem_bytes 8

        // Sub-dword and typed buffer memory (MUBUF byte/short/format, MTBUF)
        buffer_load_sub,
        buffer_store_sub,
        buffer_load_format,
        buffer_store_format,

        // Image memory (MIMG)
        image_load,
        image_store,
        image_load_mip,
        image_store_mip,
        image_sample,
        image_gather4,
        image_get_lod,
        image_get_resinfo,
        image_atomic,
        image_bvh_intersect_ray, // both forms; mimg_bvh64 selects the 64-bit node pointer

        // LDS (DS) memory & atomics
        ds_write_b32,
        ds_read_b32,
        ds_write2_b32,
        ds_read2_b32,
        ds_write2st64_b32,
        ds_read2st64_b32,
        ds_write_b64,
        ds_read_b64,
        ds_write_b128,
        ds_read_b128,
        ds_add_u32,
        ds_add_rtn_u32,
        ds_atomic,
        ds_atomic_rtn,
        ds_write_b16,
        ds_write_b8,
        ds_read_sub,     // ds_read_{u8,i8,u16,i16}[_d16[_hi]]
        ds_write2_b64,
        ds_write2st64_b64,
        ds_read2_b64,
        ds_read2st64_b64,
        ds_cmpst_rtn_b32,

        // Cross-lane data movement through the LDS crossbar (no LDS memory access)
        ds_swizzle_b32,
        ds_permute_b32,
        ds_bpermute_b32,

        // Graphics: exports, parameter interpolation and messages to the SPI/GE
        exp_export,
        interp_p1_f32,
        interp_p2_f32,
        interp_mov_f32,
        interp_p1ll_f16,
        interp_p1lv_f16,
        interp_p2_f16,
        s_sendmsg,
        s_swappc_b64, // hardware VS: call into the driver's fetch shader
        s_setpc_b64,  // jump to an address not resolved at decode time (legacy ES: hand-off to the GS)
    };

    // Export targets of EXP (TARGET field).
    namespace exp_target
    {
        constexpr uint8_t mrt0 = 0;
        constexpr uint8_t mrt7 = 7;
        constexpr uint8_t mrtz = 8;
        constexpr uint8_t null_target = 9;
        constexpr uint8_t pos0 = 12;
        constexpr uint8_t pos3 = 15;
        constexpr uint8_t prim = 20;
        constexpr uint8_t param0 = 32;
        constexpr uint8_t param31 = 63;
    } // namespace exp_target

    // s_sendmsg message ids (SIMM16[3:0]) and GS ops (SIMM16[5:4]).
    namespace sendmsg
    {
        constexpr uint32_t interrupt = 1;
        constexpr uint32_t gs = 2;
        constexpr uint32_t gs_done = 3;
        constexpr uint32_t save_wave = 4;
        constexpr uint32_t stall_wave_gen = 5;
        constexpr uint32_t halt_waves = 6;
        constexpr uint32_t ordered_ps_done = 7;
        constexpr uint32_t early_prim_dealloc = 8;
        constexpr uint32_t gs_alloc_req = 9;
        constexpr uint32_t get_doorbell = 10;
        constexpr uint32_t get_ddid = 11;
    } // namespace sendmsg

    struct ValueRef
    {
        enum class Kind : uint8_t
        {
            none,
            vgpr,
            sgpr,
            vcc_lo,
            vcc_hi,
            exec_lo,
            exec_hi,
            scc,
            vccz,
            execz,
            m0,
            null_reg,
            imm_u32,
        };

        Kind type{Kind::none};
        uint16_t reg{0};
        uint32_t imm{0};
        uint8_t dwords{1};
        bool abs{false};
        bool neg{false};
        bool is_inline_flt{false};
        bool is_literal{false}; // 32-bit literal: an f64 operand takes it as the high dword

        static ValueRef fromGfx10(const gfx10::Operand& op) noexcept;
        static ValueRef makeImm(uint32_t v) noexcept;
        static ValueRef makeVcc() noexcept;
        static ValueRef makeExec() noexcept;
        static ValueRef makeVgpr(uint16_t r, uint8_t dw = 1) noexcept;
        static ValueRef makeSgpr(uint16_t r, uint8_t dw = 1) noexcept;

        bool isExec() const noexcept { return type == Kind::exec_lo || type == Kind::exec_hi; }
        bool isVcc() const noexcept { return type == Kind::vcc_lo || type == Kind::vcc_hi; }
        bool isMaskSpecial() const noexcept { return isExec() || isVcc(); }
    };

    struct Instruction
    {
        size_t source_offset{0};
        OpKind op{OpKind::nop};

        ValueRef dst{};
        ValueRef sdst{}; // Carry/compare scalar destination (VOP3B / VOPC)
        std::array<ValueRef, 3> src{};
        uint8_t src_count{0};

        // Modifiers
        bool clamp{false};
        uint8_t omod{0}; // 0=none, 1=*2, 2=*4, 3=*0.5

        // SDWA modifiers
        bool has_sdwa{false};
        uint8_t sdwa_dst_sel{6};
        uint8_t sdwa_dst_unused{0};
        std::array<uint8_t, 2> sdwa_src_sel{6, 6};
        std::array<bool, 2> sdwa_src_sext{false, false};

        // VOP3 / VOP3P modifiers
        uint8_t vop3_opsel{0};
        uint8_t vop3p_opsel{0};
        uint8_t vop3p_opsel_hi{0};
        uint8_t vop3p_neg_lo{0};
        uint8_t vop3p_neg_hi{0};

        // Compare / carry flags
        CmpPred pred{CmpPred::f};
        CmpType ctype{CmpType::u32};
        bool updates_exec{false};
        bool has_carry_out{false};

        // Memory / branch metadata
        int32_t simm{0};
        uint8_t saddr{125};
        uint8_t vaddr{0};
        uint8_t vdata{0};
        uint8_t vdata1{0};
        uint8_t vdst{0};
        uint8_t ds_offset0{0};
        uint8_t ds_offset1{0};
        uint8_t data_dwords{1};
        uint8_t sbase{0};
        uint8_t sdata{0};
        uint8_t srsrc{0};
        uint16_t mubuf_offset{0};
        bool mubuf_offen{false};
        bool mubuf_idxen{false};
        bool glc{false};
        uint8_t mimg_dmask{0};
        uint8_t mimg_dim{0};
        bool mimg_unrm{false};
        bool mimg_a16{false};
        bool mimg_bvh64{false}; // image_bvh64_intersect_ray: two node pointer dwords
        bool mimg_d16{false};
        uint8_t mimg_nsa{0};
        uint8_t mimg_ssamp{0};
        uint16_t mimg_flags{0};
        uint8_t mimg_addr_count{0};             // Number of address dwords (NSA: one VGPR each)
        std::array<uint8_t, 13> mimg_addr_regs{}; // VGPR of address dword i

        // DPP modifiers on src0 (VOP1/VOP2/VOPC)
        bool has_dpp16{false};
        bool has_dpp8{false};
        uint16_t dpp_ctrl{0};
        bool dpp_fi{false};
        bool dpp_bound_ctrl{false};
        uint8_t dpp_bank_mask{0xF};
        uint8_t dpp_row_mask{0xF};
        uint32_t dpp8_sel{0};

        // Sub-dword / typed buffer access
        AtomicKind atomic{AtomicKind::add};
        uint8_t mem_bytes{4};        // buffer/global sub-dword: 1 or 2; atomics: 4 or 8
        bool mem_signed{false};      // sbyte / sshort
        bool mem_d16{false};         // 16-bit packed register data (D16)
        bool mem_d16_hi{false};      // D16 data lives in the high half of the VGPR
        uint8_t buf_fmt{0};          // GFX10 unified BUF_FMT (MTBUF) or V#-derived format
        bool buf_fmt_static{false};  // true for MTBUF (format in instruction)
        uint8_t fmt_channels{1};     // x/xy/xyz/xyzw channel count

        // EXP fields
        uint8_t exp_tgt{0};
        uint8_t exp_en{0};
        bool exp_compr{false};
        bool exp_done{false};
        bool exp_vm{false};
        std::array<uint8_t, 4> exp_vsrc{};

        // Parameter interpolation (VINTRP and the VOP3 f16 forms)
        uint8_t interp_attr{0};
        uint8_t interp_chan{0};
        bool interp_high{false}; // f16 forms: the attribute's high half

        size_t target_offset{0};
        uint32_t target_block{0};
    };

    struct BasicBlock
    {
        uint32_t id{0};
        size_t start_offset{0};
        std::vector<Instruction> insts{};
        std::optional<uint32_t> fallthrough_block{};
        std::optional<uint32_t> branch_target_block{};
        bool ends_with_endpgm{false};
    };

    struct Program
    {
        uint32_t max_vgpr{0};
        uint32_t max_sgpr{0};
        bool has_branches{false};
        bool uses_exec_mask{false};
        bool uses_lds{false};
        bool uses_subgroup_broadcast{false};
        bool uses_images{false};
        bool uses_getpc{false};
        bool uses_exports{false};
        bool uses_interp{false};
        bool uses_swappc{false};
        // Raw program words (incl. trailing constant data); filled when uses_getpc so PC-relative constant
        // tables can be served.
        std::vector<uint32_t> code_words{};
        // First code word an s_getpc_b64-relative read can reach (see liftProgram); words before it are not embedded.
        uint32_t code_min_word{0};
        std::vector<BasicBlock> blocks{};
    };

    // The mimg_flag bits of an image_sample* / image_gather4* opcode (0 for other opcodes).
    uint16_t mimgFlagsOf(gfx10::OpId id) noexcept;

    // Conservative: true unless `ins` certainly leaves VGPR `reg` unchanged.
    bool mayWriteVgpr(const Instruction& ins, uint32_t reg) noexcept;

    std::optional<Program> liftProgram(std::span<const gfx10::Instruction> insts, std::string* error = nullptr);
} // namespace ame::shader::ir
