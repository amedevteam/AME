#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ame::shader::gfx10
{
    enum class Encoding : uint8_t
    {
        sop2,
        sopk,
        sop1,
        sopc,
        sopp,
        smem,
        vop2,
        vop1,
        vopc,
        vop3,
        vop3p,
        vintrp,
        ds,
        mubuf,
        mtbuf,
        mimg,
        exp,
        flat,
        global,
        scratch,
    };

    // One enumerator per mnemonic in gfx10_opcodes.inc; `invalid` marks an opcode missing from the tables.
    enum class OpId : uint16_t
    {
        invalid,
#define AME_GFX10_OPCODE(table, opcode, mnemonic) mnemonic,
#include "shader/gfx10_opcodes.inc"
#undef AME_GFX10_OPCODE
    };

    // Indexed by OpId. Kept constexpr so other stages can derive their own per-opcode tables at compile time.
    inline constexpr std::string_view kOpcodeNames[] = {
        {},
#define AME_GFX10_OPCODE(table, opcode, mnemonic) #mnemonic,
#include "shader/gfx10_opcodes.inc"
#undef AME_GFX10_OPCODE
    };
    inline constexpr size_t kOpIdCount = std::size(kOpcodeNames);

    constexpr std::string_view opcodeName(OpId id) noexcept
    {
        return kOpcodeNames[static_cast<size_t>(id)];
    }

    // Properties the decoder and later stages need, derived from the mnemonic at compile time. Bits only apply to
    // the encodings named in their comment.
    namespace op_flag
    {
        constexpr uint64_t load = 1ull << 0;            // SMEM/MUBUF/MTBUF/FLAT "_load_", DS "read"
        constexpr uint64_t store = 1ull << 1;           // SMEM/MUBUF/MTBUF/FLAT "_store_", DS "write", image_store*
        constexpr uint64_t atomic = 1ull << 2;          // SMEM/MUBUF/MTBUF/FLAT "_atomic_", image_atomic*
        constexpr uint64_t cmpswap = 1ull << 3;         // FLAT/GLOBAL/SCRATCH/MIMG: "cmpswap" (returns half the data)
        constexpr uint64_t ends_program = 1ull << 4;    // SOPP: s_endpgm*, s_code_end
        constexpr uint64_t cond_branch = 1ull << 5;     // SOPP: s_cbranch_*
        constexpr uint64_t sopk_src = 1ull << 6;        // SOPK: SDST is a source (s_cmpk_*, s_waitcnt_*, s_setreg_b32)
        constexpr uint64_t smem_probe = 1ull << 7;      // SMEM: s_atc_probe*
        constexpr uint64_t smem_no_data = 1ull << 8;    // SMEM: cache invalidate / writeback / discard
        constexpr uint64_t smem_counter = 1ull << 9;    // SMEM: s_memtime, s_memrealtime, s_get_waveid_in_workgroup
        constexpr uint64_t smem_buffer = 1ull << 10;    // SMEM: base is a 4-dword V# (s_buffer_*, s_atc_probe_buffer)
        constexpr uint64_t valu_nop = 1ull << 11;       // VALU: v_nop, v_pipeflush, v_clrexcp
        constexpr uint64_t carry_in = 1ull << 12;       // VALU: *_co_ci_u32 and v_cndmask_b32 read a lane mask
        constexpr uint64_t carry_out = 1ull << 13;      // VALU: *_co_ci_u32 also write VCC in the VOP2 form
        constexpr uint64_t cmpx = 1ull << 14;           // VALU: v_cmpx_* write EXEC
        constexpr uint64_t vop3b = 1ull << 15;          // VOP3: SDST in place of ABS/OPSEL
        constexpr uint64_t two_src = 1ull << 16;        // VOP3-only opcodes: src0/src1 only
        constexpr uint64_t pk_two_src = 1ull << 17;     // VOP3P: v_pk_* other than fma/mad take two sources
        constexpr uint64_t fma_mix = 1ull << 18;        // VOP3P: v_fma_mix* use NEG_HI as ABS
        constexpr uint64_t interp_attr = 1ull << 19;    // VOP3: v_interp_* src0 holds the attribute
        constexpr uint64_t literal_k_src1 = 1ull << 20; // VOP2: *mk_f32/*mk_f16 take K as src1
        constexpr uint64_t literal_k_src2 = 1ull << 21; // VOP2: *ak_f32/*ak_f16 take K as src2
        constexpr uint64_t ds_pair = 1ull << 22;        // DS: read2/write2/wrxchg2 (two 8-bit offsets)
        constexpr uint64_t ds_returns = 1ull << 23;     // DS: writes VDST
        constexpr uint64_t ds_no_addr = 1ull << 24;     // DS: no ADDR operand
        constexpr uint64_t cache_inv = 1ull << 25;      // MUBUF: buffer_gl*_inv
        constexpr uint64_t buffer_format = 1ull << 26;  // MUBUF/MTBUF: "_format_" typed access
        constexpr uint64_t image_gather4 = 1ull << 27;  // MIMG: image_gather4* (always 4 data dwords)
        constexpr uint64_t image_sampler = 1ull << 28;  // MIMG: image_sample*, image_gather4*, image_get_lod take S#
        constexpr uint64_t image_derivs = 1ull << 29;   // MIMG: _d/_cd sample and gather variants
    } // namespace op_flag

    struct OpcodeInfo
    {
        OpId id{OpId::invalid};
        Encoding table{Encoding::sopp}; // table holding the row (a VOP3 form may resolve to VOPC/VOP2/VOP1)
        uint16_t opcode{0};
        std::string_view name{};
        uint64_t flags{0};
        uint8_t dst_dwords{1};
        std::array<uint8_t, 3> src_dwords{1, 1, 1};
        uint8_t data_dwords{1};      // memory data dwords from the width token (before TFE)
        uint8_t ds_data_count{1};    // DS data operands
        uint8_t mimg_addr_fixed{0};  // MIMG: address dwords independent of dim (0: use the fields below)
        uint8_t mimg_addr_fixed_a16{0};
        uint8_t mimg_addr_whole{0};  // MIMG: whole-dword extras (_o, _b, _c)
        uint8_t mimg_addr_packed{0}; // MIMG: extras packed with the coordinates under A16 (_l, _cl, _mip)

        constexpr bool has(uint64_t f) const noexcept
        {
            return (flags & f) != 0;
        }
    };

    // Indexed by OpId; the `invalid` row holds the properties of an unknown opcode.
    extern const std::array<OpcodeInfo, kOpIdCount> kOpcodeInfo;

    inline const OpcodeInfo& opcodeInfoOf(OpId id) noexcept
    {
        return kOpcodeInfo[static_cast<size_t>(id)];
    }

    // Width in bits of an image_atomic_* access, 0 for a DMASK the hardware does not define. DMASK counts the data
    // dwords, the compare value included: 0x1 (cmpswap 0x3) is a 32-bit atomic, 0x3 (cmpswap 0xF) a 64-bit one.
    constexpr uint32_t imageAtomicBits(const OpcodeInfo& info, uint8_t dmask) noexcept
    {
        const bool cmpswap = info.has(op_flag::cmpswap);
        if (dmask == (cmpswap ? 0x3u : 0x1u))
        {
            return 32u;
        }
        return dmask == (cmpswap ? 0xFu : 0x3u) ? 64u : 0u;
    }

    struct Operand
    {
        enum class Kind : uint8_t
        {
            none,
            sgpr,      // code 0..105
            vcc_lo,    // 106
            vcc_hi,    // 107
            m0,        // 124
            null_reg,  // 125
            exec_lo,   // 126
            exec_hi,   // 127
            inline_int,// signed integer -16..64 stored in imm_u32 (as bits)
            inline_flt,// float constant bits stored in imm_u32
            scc,       // 253
            vccz,      // 251
            execz,     // 252
            literal,   // 32-bit literal stored in imm_u32
            vgpr,      // reg 0..255
        };

        Kind type{Kind::none};
        uint16_t reg{0};
        uint32_t imm_u32{0};
        uint8_t dwords{1};
        bool abs{false};
        bool neg{false};

        static Operand decodeSrc(uint16_t code, std::optional<uint32_t> literal_word = std::nullopt,
                                  uint8_t dwords = 1) noexcept;
        static Operand decodeSdst(uint8_t code, uint8_t dwords = 1) noexcept;
        static Operand makeVgpr(uint8_t reg, uint8_t dwords = 1) noexcept;
    };

    struct Instruction
    {
        size_t offset_bytes{0};
        Encoding enc{Encoding::sopp};
        uint16_t opcode{0};
        OpId id{OpId::invalid};
        std::string_view name{}; // disassembly and diagnostics only; classify with `id` / info()
        uint8_t word_count{1};
        std::array<uint32_t, 5> words{};

        // Decoded common fields
        Operand dst{};
        Operand sdst{}; // VOP3B carry/compare scalar dst (or VOPC/SOP)
        std::array<Operand, 3> src{};
        uint8_t src_count{0};

        // Modifiers & memory fields
        bool clamp{false};
        uint8_t omod{0};         // 0=none, 1=*2, 2=*4, 3=*0.5
        int32_t simm{0};         // SOPP branch/waitcnt, SOPK imm16, GLOBAL/SMEM signed byte offset
        uint8_t saddr{125};      // GLOBAL/SCRATCH saddr SGPR (0x7F = none/64-bit vaddr)
        uint8_t vaddr{0};        // GLOBAL/FLAT/MUBUF/DS vaddr VGPR
        uint8_t vdata{0};        // GLOBAL/FLAT/MUBUF/DS vdata VGPR
        uint8_t vdata1{0};       // DS second data VGPR (words[1][23:16])
        uint8_t vdst{0};         // DS destination VGPR (words[1][31:24])
        uint8_t data_dwords{1};  // load/store dword count
        bool is_load{false};
        bool is_store{false};
        bool has_literal{false};
        uint32_t literal{0};

        // SDWA decoded fields (VOP1/VOP2/VOPC when src0 == 0xF9)
        bool has_sdwa{false};
        uint8_t sdwa_dst_sel{6};     // 0..3=BYTE_0..3, 4..5=WORD_0..1, 6=DWORD
        uint8_t sdwa_dst_unused{0};  // 0=PAD, 1=SEXT, 2=PRESERVE
        uint8_t sdwa_src0_sel{6};    // 0..3=BYTE_0..3, 4..5=WORD_0..1, 6=DWORD
        uint8_t sdwa_src1_sel{6};    // 0..3=BYTE_0..3, 4..5=WORD_0..1, 6=DWORD
        bool sdwa_src0_sext{false};
        bool sdwa_src1_sext{false};
        bool sdwa_src0_abs{false};
        bool sdwa_src0_neg{false};
        bool sdwa_src1_abs{false};
        bool sdwa_src1_neg{false};
        bool sdwa_clamp{false};
        uint8_t sdwa_omod{0};

        // DPP decoded fields (VOP1/VOP2/VOPC when src0 == 0xFA (DPP16) or 0xE9/0xEA (DPP8/DPP8FI))
        bool has_dpp16{false};
        bool has_dpp8{false};
        uint16_t dpp_ctrl{0};        // DPP16 w1[16:8]
        bool dpp_fi{false};          // DPP16 w1[18] / DPP8FI
        bool dpp_bound_ctrl{false};  // DPP16 w1[19]
        uint8_t dpp_bank_mask{0xF};  // DPP16 w1[27:24]
        uint8_t dpp_row_mask{0xF};   // DPP16 w1[31:28]
        uint32_t dpp8_sel{0};        // DPP8 w1[31:8] (8x 3-bit lane selects)

        // VOP3 / VOP3P operand select & packed modifier fields
        uint8_t vop3_opsel{0};       // VOP3 w0[14:11] (bits 0..2=src0..2 hi, bit 3=dst hi)
        uint8_t vop3p_opsel{0};      // VOP3P w0[13:11] (low lane hi-select for src0..2)
        uint8_t vop3p_opsel_hi{0};   // VOP3P w1[28:27] | (w0[14] << 2) (high lane hi-select)
        uint8_t vop3p_neg_lo{0};     // VOP3P w1[31:29] (low lane negate for src0..2)
        uint8_t vop3p_neg_hi{0};     // VOP3P w0[10:8]  (high lane negate for src0..2)

        // DS (LDS) decoded fields
        uint8_t ds_offset0{0};       // words[0][7:0]
        uint8_t ds_offset1{0};       // words[0][15:8]
        bool ds_gds{false};          // words[0][17]

        // SMEM decoded fields
        uint8_t sbase{0};            // (words[0][5:0]) * 2
        uint8_t sdata{0};            // words[0][12:6]
        uint8_t soffset{125};        // SMEM: words[1][31:25] (125=null); MUBUF: words[1][31:24]

        // MUBUF / MTBUF / MIMG shared & specific decoded fields
        uint8_t srsrc{0};            // ((words[1] >> 16) & 0x1F) * 4
        uint16_t mubuf_offset{0};    // words[0][11:0]
        bool mubuf_offen{false};     // words[0][12]
        bool mubuf_idxen{false};     // words[0][13]
        bool mubuf_lds{false};       // words[0][16] (MUBUF only)
        bool glc{false};             // cache coherent / atomic return flag
        bool is_atomic{false};
        uint8_t mtbuf_format{0};     // MTBUF unified BUF_FMT words[0][25:19]

        // MIMG decoded fields (GFX10.3 layout)
        uint8_t mimg_dmask{0};       // words[0][11:8]
        uint8_t mimg_dim{0};         // words[0][5:3]
        bool mimg_unrm{false};       // words[0][12]
        bool mimg_r128{false};       // words[0][15]
        bool mimg_a16{false};        // words[1][30]
        bool mimg_d16{false};        // words[1][31]
        uint8_t mimg_nsa{0};         // words[0][2:1]
        uint8_t mimg_ssamp{0};       // ((words[1] >> 21) & 0x1F) * 4
        uint8_t mimg_addr_dwords{0}; // Address dword count implied by opcode/dim/a16

        // s_setpc_b64 whose target decodeProgram resolved from an s_getpc_b64 + s_add_u32 sequence (far jump).
        std::optional<size_t> far_jump_target{};

        const OpcodeInfo& info() const noexcept
        {
            return opcodeInfoOf(id);
        }

        std::string format() const;
    };

    // Decodes all instructions reachable via control flow from offset 0, sorted by byte offset.
    std::optional<std::vector<Instruction>> decodeProgram(std::span<const uint32_t> code,
                                                           std::string* error = nullptr);

    // Linearly disassembles decoded instructions to SP3-like text.
    std::string disassembleProgram(std::span<const Instruction> insts);

    OpId lookupOpcode(Encoding enc, uint16_t opcode) noexcept;
    std::string_view lookupOpcodeName(Encoding enc, uint16_t opcode) noexcept;
} // namespace ame::shader::gfx10
