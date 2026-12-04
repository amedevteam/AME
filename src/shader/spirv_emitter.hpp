#pragma once

// SpirvEmitter, the emitter behind emitSpirv(), shared by the spirv_emit*.cpp translation units.

#include "shader/compiler.hpp"
#include "shader/ir.hpp"
#include "shader/lane_analysis.hpp"
#include "shader/resource_tracker.hpp"
#include "shader/spirv_module.hpp"
#include "shader/structurize.hpp"

#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ame::shader::emit
{
    constexpr uint32_t kMemSemAcquireReleaseWorkgroup =
        static_cast<uint32_t>(spv::MemorySemanticsAcquireReleaseMask) |
        static_cast<uint32_t>(spv::MemorySemanticsWorkgroupMemoryMask);
    constexpr uint32_t kMemSemAcquireDevice =
        static_cast<uint32_t>(spv::MemorySemanticsAcquireMask) |
        static_cast<uint32_t>(spv::MemorySemanticsUniformMemoryMask);
    constexpr uint32_t kMemSemReleaseDevice =
        static_cast<uint32_t>(spv::MemorySemanticsReleaseMask) |
        static_cast<uint32_t>(spv::MemorySemanticsUniformMemoryMask);
    constexpr uint32_t kMemSemAcquireReleaseDevice =
        static_cast<uint32_t>(spv::MemorySemanticsAcquireReleaseMask) |
        static_cast<uint32_t>(spv::MemorySemanticsUniformMemoryMask);

    class SpirvEmitter : private SpirvModule
    {
    public:
        SpirvEmitter(const ir::Program& prog, const CompileOptions& opts, const ResourcePlan* resources);
        bool build(std::vector<uint32_t>& out_words, std::string* error);

        bool structured() const noexcept { return structured_.has_value(); }
        bool dualBank() const noexcept { return dual_; }
        bool halfWave() const noexcept { return half_wave_; }
        bool perThread() const noexcept { return thread_ && !simt_; }
        bool simt() const noexcept { return simt_; }
        uint32_t threadBlockers() const noexcept { return thread_blockers_; }
        uint32_t subgroupSize() const noexcept { return (opts_.wave32 || !opts_.features.subgroup64) ? 32u : 64u; }
        std::array<uint32_t, 3> localSize() const noexcept;
        const std::string& cfgFallbackReason() const noexcept { return cfg_fallback_; }
        uint32_t dispatchBlocks() const noexcept;

    private:
        // FP64 VALU: FLOAT_MODE with f64 denormals, IEEE_MODE and DX10_CLAMP.
        // Values travel as u64 bit patterns and are bitcast to f64 only for the native operations, which are
        // NoContraction so RADV keeps them exact (no x + 0 -> x). NaN results are selected explicitly: the
        // hardware returns the first NaN operand quieted (src0 before src1, no sNaN priority) and
        // 0xFFF8000000000000 for invalid operations; NVIDIA does neither. OMOD is ignored on f64 opcodes.
        static constexpr uint64_t kF64Sign = 0x8000000000000000ull;
        static constexpr uint64_t kF64Inf = 0x7FF0000000000000ull;
        static constexpr uint64_t kF64Quiet = 0x0008000000000000ull;
        static constexpr uint64_t kF64DefaultNan = 0xFFF8000000000000ull;
        static constexpr uint64_t kF64One = 0x3FF0000000000000ull;

        // The bits of 2/pi that V_TRIG_PREOP_F64 indexes, most significant first: 1184 on the Radeon (the ISA says
        // 1201), zeros after them.
        static constexpr uint32_t kTwoOverPiWords[] = {
            0xA2F9836Eu, 0x4E441529u, 0xFC2757D1u, 0xF534DDC0u, 0xDB629599u, 0x3C439041u, 0xFE5163ABu, 0xDEBBC561u,
            0xB7246E3Au, 0x424DD2E0u, 0x06492EEAu, 0x09D1921Cu, 0xFE1DEB1Cu, 0xB129A73Eu, 0xE88235F5u, 0x2EBB4484u,
            0xE99C7026u, 0xB45F7E41u, 0x3991D639u, 0x835339F4u, 0x9C845F8Bu, 0xBDF9283Bu, 0x1FF897FFu, 0xDE05980Fu,
            0xEF2F118Bu, 0x5A0A6D1Fu, 0x6D367ECFu, 0x27CB09B7u, 0x4F463F66u, 0x9E5FEA2Du, 0x7527BAC7u, 0xEBE5F17Bu,
            0x3D0739F7u, 0x8A5292EAu, 0x6BFB5FB1u, 0x1F8D5D08u, 0x56033046u,
        };

        // Where a memory instruction lands: a storage-buffer binding (dword index and byte offset into it) or,
        // when `device` is set, a u64 device address reached through PhysicalStorageBuffer pointers.
        struct MemTarget
        {
            BufRef buf{};
            uint32_t binding{0};
            uint32_t dword_idx{0};
            uint32_t byte_addr{0};
            uint32_t device{0};
            uint32_t device_dw{0}; // `device` rounded down to a dword once, not at each dword (alignDown)
        };

        // A MIMG instruction's binding and the forms of access it takes (resolveImageAccess).
        struct MimgAccess
        {
            const InstResourceInfo* info{nullptr};
            const DescriptorInfo* di{nullptr};
            ImageShape shape{};
            SampledType st{SampledType::f32};
            uint32_t comp_ty{0};
            uint32_t vec4_ty{0};
            bool storage{false};
            bool is_float{false};
            bool non_uniform{false};
            bool implicit_lod{false};
            bool gather_lod{false};
            std::optional<uint32_t> const_offset{};
        };

        // The address operands of a sample or gather; 0 where the instruction has none.
        struct SampleAddress
        {
            uint32_t offset_dw{0};
            uint32_t bias{0};
            uint32_t dref{0};
            std::vector<uint32_t> fc{}; // float coordinates
            uint32_t coord{0};
            uint32_t grad_x{0};
            uint32_t grad_y{0};
            uint32_t lod{0};
            uint32_t min_lod{0};
        };

        // SPIR-V image operands keyed (and so ordered) by their mask bit.
        using ImageOperands = std::map<uint32_t, std::vector<uint32_t>>;

        // RDNA2 float atomics follow MODE.FP_DENORM like the VALU; translated programs run with the D3D default
        // FLOAT_MODE 0xC0 (fp32 denormals flushed, fp16/fp64 preserved), as the oracle UMD does.
        static constexpr bool kAtomicFp32DenormFlush = true;

        struct FloatBits
        {
            uint32_t sign{0};
            uint32_t abs_mask{0};
            uint32_t inf{0};
            uint32_t quiet{0};
            uint32_t min_normal{0};
        };

        static constexpr uint32_t kAtomicLoopTurns = 1u << 16;

        struct LaneShadow
        {
            uint32_t val_var{0};
            uint32_t valid_var{0};
        };

        // Program code words [code_base_words_, code_base_words_ + code_words_) exposed as a Private constant
        // array for s_getpc_b64-relative constant tables.
        static constexpr uint32_t kCodeAddrHi = 0xC0DE0000u;
        static constexpr uint32_t kMaxCompositeWords = 65532u;

        // Dual-bank wave64: the selected bank, the other bank's registers, and per instruction the prefix and
        // the cross-bank copies (SGPR, source bank) to emit after both passes.
        struct BankRegisters
        {
            std::vector<uint32_t> v{};
            std::vector<uint32_t> pending_vgpr_orig{};
            std::vector<uint16_t> pending_vgpr_list{};
            std::vector<uint32_t> s{};
            std::vector<uint32_t> smask{};
            uint32_t vcc{0};
            uint32_t exec{0};
            uint32_t scc{0};
            uint32_t m0{0};
        };

        // spirv_emit.cpp: mode selection, module setup, control flow, instruction dispatch
        std::optional<bool> emitControlInstruction(const ir::Instruction& ins, std::string* error);
        void initModule();
        void allocModuleIds();
        void emitEntryPoint();
        void declareInterfaceVariables();
        void declareLds();
        void declareCodeTable();
        void declareRegisterFile();
        uint32_t emitLoad(uint32_t ty, uint32_t ptr);
        void emitStore(uint32_t ptr, uint32_t val);
        void explainBlockers() const;
        static std::string hexU32(uint32_t v);
        static bool perThreadDisabled() noexcept;
        static bool simtDisabled() noexcept;
        static bool simtFull() noexcept;
        void loadUserData();
        void emitProlog();
        uint32_t emitLocalIndex();
        bool emitBvhIntersect(const ir::Instruction& ins, std::string* error);
        uint32_t constI32(int32_t v);
        static bool failMsg(std::string* error, std::string msg);
        static uint32_t sext6(uint32_t v) noexcept;
        void beginExecGuard(uint32_t& merge_lbl);
        void endExecGuard(uint32_t merge_lbl);
        bool emitInstruction(const ir::Instruction& ins, std::string* error);
        bool emitInstructionImpl(const ir::Instruction& ins, std::string* error);
        uint32_t emitBranchCond(ir::OpKind op);
        bool emitBody(std::string* error);
        bool emitStructured(const cfg::StructuredProgram& sp, std::string* error);
        void findAllocBarriers();

        // spirv_emit_wave.cpp: lane masks and ballots, dual-bank wave64, lane shuffles and DPP, lane spill shadows,
        // simt reductions
        std::optional<bool> emitLaneInstruction(const ir::Instruction& ins, std::string* error);
        bool emitReadlane(const ir::Instruction& ins);
        bool emitWritelane(const ir::Instruction& ins);
        bool emitPermlane16(const ir::Instruction& ins);
        bool emitDsSwizzle(const ir::Instruction& ins, std::string* error);
        bool emitDsPermute(const ir::Instruction& ins);
        uint32_t emitBallot(uint32_t b);
        uint32_t emitBallotWord(uint32_t b, uint32_t word);
        uint32_t emitAny(uint32_t b);
        uint32_t emitShuffle(uint32_t ty, uint32_t val, uint32_t lane);
        uint32_t emitBroadcast(uint32_t val, uint32_t lane);
        uint32_t emitFirstActiveLane();

        // A wave64 compute program whose lanes never observe the wave width or other lanes, except through DPP,
        // permlane, ds_swizzle / ds_[b]permute within 32 lanes and EXEC-skip branches, runs the same on 32-wide
        // subgroups as on waves whose lanes 32-63 were not launched. Lane masks may only be consumed as masks and
        // numbers may not become masks; which SGPRs hold a mask is a forward may-analysis over the CFG. LDS
        // written by other lanes may only be read past an s_barrier (lane_blocker::lds_lockstep).
        bool wave64LaneLocal() const { return laneBlockers(prog_, plan_, opts_.wave32, false, {}) == 0u; }
        void foldTrueSelections();
        static std::pair<uint32_t, uint32_t> scalarWrites(const ir::Instruction& ins) noexcept;
        bool needsSgprMask(uint32_t reg) const noexcept;
        void findMaskReadSgprs();
        void findLaneVaryingSgprs();
        bool bankUniform(const ir::Instruction& ins) const;
        void copyScalarResults(const ir::Instruction& ins);
        uint32_t dualGuestInvocations() const noexcept;
        uint32_t dualHostInvocations() const noexcept { return ((dualGuestInvocations() + 63u) / 64u) * 32u; }
        uint32_t emitBankLane() { return emitLoad(ty_u32_, dual_lane_var_); }
        uint32_t emitGuestThreadId();
        void allocBankRegisters();
        void selectBank(uint32_t bank);

        // Evaluates `fn` against the other bank's registers: in the instruction prefix while a bank pass is
        // being emitted, otherwise in place.
        template <typename Fn>
        uint32_t otherBankValue(Fn&& fn)
        {
            const uint32_t here = bank_;
            if (in_bank_pass_)
            {
                std::swap(body_, bank_prefix_);
            }
            selectBank(here ^ 1u);
            const uint32_t v = fn();
            selectBank(here);
            if (in_bank_pass_)
            {
                std::swap(body_, bank_prefix_);
            }
            return v;
        }

        uint32_t waveMaskWord(bool vcc, uint32_t w);
        uint32_t waveAnyMask(bool vcc);
        void storeSccAny(uint32_t b);
        uint32_t readWaveLane(uint32_t own, uint32_t other, uint32_t lane);
        void emitBankMerges();
        uint32_t maskBitFromWords(uint32_t lo, uint32_t hi);
        void refreshSgprMask(uint32_t r);
        void writeMaskWords(const ir::ValueRef& dst, uint32_t lo, uint32_t hi);
        uint32_t readMask(const ir::ValueRef& ref);
        void writeMaskDst(const ir::ValueRef& dst, uint32_t bval);
        uint32_t emitWaveLaneId();
        void emitBankProlog();
        std::pair<uint32_t, uint32_t> emitLaneFetch(uint32_t val, uint32_t src_lane, uint32_t in_range, bool fi,
                                                    bool bc);
        uint32_t laneExecActive(uint32_t lane);
        uint32_t laneBit(uint32_t mask, uint32_t lane);
        void emitLaneFetchWrite(uint16_t dst_reg, uint32_t val, uint32_t src_lane, uint32_t in_range, bool fi, bool bc);
        uint32_t emitQuadNeighbor(uint32_t val, uint32_t perm);
        bool emitDppPrologue(const ir::Instruction& ins, std::string* error);
        static uint32_t laneKey(uint32_t vgpr, uint32_t lane) noexcept;
        void analyzeLaneSpills(uint32_t c0);
        void invalidateLaneShadows(const ir::Instruction& ins);
        static bool writesVgpr(const ir::Instruction& ins, uint32_t v);
        static uint32_t simtReduceOp(ir::OpKind op) noexcept;
        bool simtReductionsSupported() const;
        bool emitSimtReductionStep(const ir::Instruction& ins);
        static bool writesLds(ir::OpKind o) noexcept;
        bool isReducedVgpr(const ir::ValueRef& r) const;
        void emitLdsSubgroupSync();
        bool emitWaveInstruction(const ir::Instruction& ins, std::string* error);
        bool emitBankInstruction(const ir::Instruction& ins, std::string* error);

        // spirv_emit_operands.cpp: register reads and writes, operand forms (SDWA, output modifiers, f16)
        uint32_t readU32(const ir::ValueRef& ref);
        uint32_t readU32Hi(const ir::ValueRef& ref);
        void writeSgprU32(const ir::ValueRef& dst, uint32_t val, uint32_t mask_override = 0);
        bool allowsDeferredVgprWrite(const ir::Instruction& ins) const noexcept;
        void flushPendingVgprs();
        void flushAllPendingVgprs();
        void writeVgprU32(uint16_t idx, uint32_t new_u32);
        uint32_t applySdwaSrc(uint32_t val, uint8_t sel, bool sext);
        uint32_t applySdwaDst(uint16_t dst_reg, uint32_t val, uint8_t dst_sel, uint8_t dst_unused);
        uint32_t readSrcU32(const ir::Instruction& ins, uint8_t idx);
        uint32_t readSrcF32(const ir::Instruction& ins, uint8_t idx);
        void writeVgprU32Inst(const ir::Instruction& ins, uint32_t new_u32);
        uint32_t applyFloatOutMods(uint32_t fval, uint8_t omod, bool clamp);
        void writeVgprF32(const ir::Instruction& ins, uint32_t fval);
        uint32_t readF16AsF32(const ir::Instruction& ins, uint8_t idx);
        void writeVgprF16(const ir::Instruction& ins, uint32_t fval);
        void writeVgprHalf(const ir::Instruction& ins, uint32_t bits);
        uint32_t tyF16();
        uint32_t constF16(uint16_t bits);
        static uint16_t inlineF32ToF16(uint32_t f32) noexcept;
        uint32_t readSrcB16(const ir::Instruction& ins, uint8_t idx);
        uint32_t readSrcI16(const ir::Instruction& ins, uint8_t idx, bool is_signed);
        uint32_t readSrcF16(const ir::Instruction& ins, uint8_t idx);
        uint32_t f16ToBits(uint32_t h);
        void writeVgprF16Native(const ir::Instruction& ins, uint32_t h);
        std::pair<uint32_t, uint32_t> readVop3pF16(const ir::Instruction& ins, uint8_t idx);
        void writeVop3pF16(const ir::Instruction& ins, uint32_t lo_f32, uint32_t hi_f32);
        uint32_t readDotSrc(const ir::Instruction& ins, uint8_t idx);
        std::pair<uint32_t, uint32_t> readVop3pI16(const ir::Instruction& ins, uint8_t idx, bool is_signed);
        uint32_t packU16x2(uint32_t lo, uint32_t hi);
        static uint64_t immU64(const ir::ValueRef& ref, bool is_signed) noexcept;
        std::pair<uint32_t, uint32_t> readSrcU64(const ir::ValueRef& ref, bool is_signed);
        uint32_t loadBuiltinU32(uint32_t var, uint32_t ty);
        void storeVgprInit(uint32_t reg, uint32_t value);
        void storeSgprInit(uint32_t reg, uint32_t value);

        // spirv_emit_salu.cpp: scalar ALU
        std::optional<bool> emitScalarAlu(const ir::Instruction& ins, std::string* error);
        bool emitScalarMov64(const ir::Instruction& ins);
        bool emitScalarCmov(const ir::Instruction& ins);
        bool emitScalarCselect(const ir::Instruction& ins);
        bool emitScalarNot(const ir::Instruction& ins);
        bool emitScalarBitwise(const ir::Instruction& ins);
        bool emitSaveexec(const ir::Instruction& ins);
        bool emitScalarBfm64(const ir::Instruction& ins);
        bool emitScalarWqm(const ir::Instruction& ins);
        bool emitWrexec(const ir::Instruction& ins);
        bool emitScalarShift64(const ir::Instruction& ins);
        uint32_t emitBoolCombine(ir::OpKind op, uint32_t a, uint32_t b);
        uint32_t emitU32BitwiseCombine(ir::OpKind op, uint32_t a, uint32_t b);

        // spirv_emit_valu.cpp: vector ALU (32-bit and 16-bit integer and float, packed math, compares)
        std::optional<bool> emitVectorFloat(const ir::Instruction& ins, std::string* error);
        std::optional<bool> emitVector16(const ir::Instruction& ins, std::string* error);
        std::optional<bool> emitVectorPacked(const ir::Instruction& ins, std::string* error);
        std::optional<bool> emitVectorInt(const ir::Instruction& ins, std::string* error);
        std::optional<bool> emitVectorCompare(const ir::Instruction& ins, std::string* error);
        bool emitPackB32F16(const ir::Instruction& ins);
        bool emitMinMax3F16(const ir::Instruction& ins);
        bool emitArith16(const ir::Instruction& ins);
        bool emitMinMax16(const ir::Instruction& ins);
        bool emitPackedAdd16(const ir::Instruction& ins);
        bool emitPackedSub16(const ir::Instruction& ins);
        bool emitPackedMad16(const ir::Instruction& ins);
        bool emitMad64(const ir::Instruction& ins);
        bool emitMovrel(const ir::Instruction& ins, std::string* error);
        bool emitPermB32(const ir::Instruction& ins);
        bool emitVectorCmp(const ir::Instruction& ins);
        bool emitCmpClass(const ir::Instruction& ins);
        bool emitCubeOp(const ir::Instruction& ins);
        bool emitVectorShift64(const ir::Instruction& ins);
        bool emitFmaMix(const ir::Instruction& ins);
        uint32_t emitMulLegacyF32(uint32_t a, uint32_t b) { return emitRdnaF32(RdnaF32::mul_legacy, {a, b}); }
        uint32_t emitPackHalf2x16(uint32_t lo_f32, uint32_t hi_f32);
        uint32_t emitPackF16Rne(uint32_t lo_f32, uint32_t hi_f32);
        uint32_t emitFmaF16OfF32(uint32_t a, uint32_t b, uint32_t c);
        // GFX10.3's FMAs round once; NoContraction keeps RADV from splitting an Fma into a multiply and an add.
        uint32_t emitFusedFma(uint32_t ty, uint32_t a, uint32_t b, uint32_t c)
        {
            return noContraction(emitGlsl3(GLSLstd450Fma, ty, a, b, c));
        }
        uint32_t clampUnitResult(uint32_t f, uint32_t ty);
        bool emitIntegerDot(const ir::Instruction& ins, std::string* error);
        uint32_t emitUaddSat(uint32_t a, uint32_t b);
        uint32_t emitSaddSat(uint32_t a, uint32_t b);
        uint32_t emitCmpFloat(ir::CmpPred pred, uint32_t a, uint32_t b);
        uint32_t emitCmpInt64(ir::CmpPred pred, bool is_signed, std::pair<uint32_t, uint32_t> a,
                              std::pair<uint32_t, uint32_t> b);
        uint32_t emitCmpInt(ir::CmpPred pred, bool is_signed, uint32_t a, uint32_t b);
        // width_mask: 31 for v_bfe (S2[4:0]), 0x7F for s_bfe (S1[22:16]).
        uint32_t emitBfe(uint32_t src, uint32_t offset_raw, uint32_t width_raw, uint32_t width_mask, bool is_signed);

        // spirv_emit_f64.cpp: FP64 VALU, emulated on u64 bit patterns
        std::optional<bool> emitVectorF64(const ir::Instruction& ins, std::string* error);
        bool emitFmaF64(const ir::Instruction& ins);
        bool emitRcpRsqSqrtF64(const ir::Instruction& ins);
        uint32_t noContraction(uint32_t id);
        uint32_t asF64(uint32_t bits) { return emitUnop(spv::OpBitcast, f64Type(), bits); }
        uint32_t f64Bits(uint32_t f) { return emitUnop(spv::OpBitcast, u64Type(), f); }
        uint32_t u64And(uint32_t a, uint64_t m) { return emitBinop(spv::OpBitwiseAnd, u64Type(), a, constU64(m)); }
        uint32_t u64Or(uint32_t a, uint64_t m) { return emitBinop(spv::OpBitwiseOr, u64Type(), a, constU64(m)); }
        uint32_t u64Eq(uint32_t a, uint64_t m) { return emitBinop(spv::OpIEqual, ty_bool_, a, constU64(m)); }
        uint32_t selectU64(uint32_t cond, uint32_t t, uint32_t f) { return emitSelect(u64Type(), cond, t, f); }
        uint32_t selectU32(uint32_t cond, uint32_t t, uint32_t f) { return emitSelect(ty_u32_, cond, t, f); }

        // A u32-typed constant from a signed value.
        uint32_t constS32(int32_t v) { return constU32(static_cast<uint32_t>(v)); }
        uint32_t sclampU32(uint32_t x, uint32_t lo, uint32_t hi);
        uint32_t f64IsNan(uint32_t b);
        uint32_t f64IsSnan(uint32_t b);
        uint32_t f64IsInf(uint32_t b) { return u64Eq(u64And(b, ~kF64Sign), kF64Inf); }
        uint32_t f64IsZero(uint32_t b) { return u64Eq(u64And(b, ~kF64Sign), 0u); }
        uint32_t f64IsDenorm(uint32_t b);
        uint32_t f64Quiet(uint32_t b) { return u64Or(b, kF64Quiet); }
        uint32_t f64Exp(uint32_t b);
        uint32_t f64NanFixup(uint32_t r, std::initializer_list<uint32_t> srcs);
        uint32_t f64Native2(uint16_t op, uint32_t a, uint32_t b);
        uint32_t f64Glsl1(uint32_t glsl_op, uint32_t a);
        uint32_t f64Fma(uint32_t a, uint32_t b, uint32_t c);
        uint32_t f64Pow2(uint32_t k);
        std::pair<uint32_t, uint32_t> f64Frexp(uint32_t b);
        uint32_t f64Ldexp(uint32_t x, uint32_t n);
        uint32_t readSrcF64(const ir::Instruction& ins, uint8_t idx);
        uint32_t f64Clamp(uint32_t b);
        void writeVgprF64(const ir::Instruction& ins, uint32_t b);
        uint32_t f64MinMax(uint32_t a, uint32_t b, bool is_max);
        uint32_t f64ToF32Bits(uint32_t b);
        uint32_t f32ToF64Bits(uint32_t u);
        uint32_t twoOverPiWord(uint32_t idx);
        uint32_t f64TrigPreop(uint32_t x, uint32_t seg);
        std::pair<uint32_t, uint32_t> f64DivScale(uint32_t s0, uint32_t s1, uint32_t s2);
        uint32_t f64DivFixup(uint32_t s0, uint32_t s1, uint32_t s2);
        uint32_t f64FmaNanFixup(uint32_t a, uint32_t b, uint32_t c, uint32_t r);

        // spirv_emit_memory.cpp: buffer resolution, SMEM, MUBUF, typed buffers, global memory, atomics
        std::optional<bool> emitMemoryInstruction(const ir::Instruction& ins, std::string* error);
        bool emitScalarLoad(const ir::Instruction& ins, std::string* error);
        bool emitBufferLoad(const ir::Instruction& ins, std::string* error);
        bool emitBufferStore(const ir::Instruction& ins, std::string* error);
        bool emitBufferAtomic32(const ir::Instruction& ins, std::string* error);
        bool emitBufferAtomicWide(const ir::Instruction& ins, std::string* error);
        uint32_t alignDown(uint32_t ty, uint32_t v, uint32_t bytes);
        uint32_t descriptorArrayIndex(uint8_t head_sgpr, bool non_uniform, bool is_sampler);
        BufRef resolveBuffer(const ir::Instruction& ins, uint32_t fallback_binding);
        uint32_t loadCodeWord(uint32_t word);
        bool failUnresolvedBuffer(const ir::Instruction& ins, std::string* error);
        uint32_t globalGuestAddress(const ir::Instruction& ins);
        uint32_t smemByteOffset(const ir::Instruction& ins);
        void emitSmemGuestLoad(const ir::Instruction& ins, uint32_t byte_offset);

        // Emits `body` under `cond`.
        template <class Body>
        void emitIf(uint32_t cond, Body&& body)
        {
            const uint32_t then_lbl = allocId();
            const uint32_t merge_lbl = allocId();
            pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
            pushInst(body_, spv::OpBranchConditional, {cond, then_lbl, merge_lbl});
            pushInst(body_, spv::OpLabel, {then_lbl});
            body();
            pushInst(body_, spv::OpBranch, {merge_lbl});
            pushInst(body_, spv::OpLabel, {merge_lbl});
        }

        // The slow path of a multi-dword raw access whose span missed the address table as a whole (it may
        // straddle two entries): under `cond` (0: always), `access(k, device address)` for each of the `count`
        // dwords at the dword-aligned `va_dw` that is in the table (emitTranslateGuestDword).
        template <class Access>
        void emitDwordsAcrossEntries(uint32_t cond, uint32_t va_dw, uint32_t count, Access&& access)
        {
            auto each = [&] {
                const uint32_t u64 = u64Type();
                for (uint32_t k = 0; k < count; ++k)
                {
                    const uint32_t device = emitTranslateGuestDword(
                        k == 0u ? va_dw : emitBinop(spv::OpIAdd, u64, va_dw, constU64(4u * k)));
                    emitIf(emitBinop(spv::OpINotEqual, ty_bool_, device, constU64(0u)),
                           [&] { access(k, device); });
                }
            };
            if (cond == 0u)
            {
                each();
                return;
            }
            emitIf(cond, each);
        }

        // saddr is an SGPR pair (s0..s105) rather than off/null.
        static bool globalHasSgprBase(const ir::Instruction& ins) noexcept { return ins.saddr < 106u; }
        uint32_t targetPtr(const MemTarget& t, uint32_t elem_ty, uint32_t elem_bytes, uint32_t k);
        uint32_t targetLoad(const MemTarget& t, uint32_t ptr, bool coherent = false);
        void targetStore(const MemTarget& t, uint32_t ptr, uint32_t val, bool coherent = false);
        void targetSubdwordStore(const MemTarget& t, uint32_t val, uint32_t bytes, bool coherent);
        void emitRawDwordsAcrossEntries(const ir::Instruction& ins, const MemTarget& t, uint32_t cond, uint32_t va_dw,
                                        uint32_t vdata, bool store);
        uint32_t emitTargetAtomic(const MemTarget& t, ir::AtomicKind kind, bool wide, uint32_t val, uint32_t cmp);
        uint32_t emitMubufDwordIdx(const ir::Instruction& ins, uint32_t stride_bytes, const BufRef& buf);
        uint32_t emitMubufByteAddr(const ir::Instruction& ins, uint32_t stride_bytes, const BufRef& buf);
        uint32_t emitMubufByteAddr(const ir::Instruction& ins, uint32_t stride_bytes, uint32_t stride_id = 0u);
        uint32_t typedTableWord(const BufRef& buf, uint32_t entry, uint32_t word);
        uint32_t addBufferOffset(const BufRef& buf, uint32_t byte_addr);
        bool emitMubufGuest(const ir::Instruction& ins, ir::AtomicKind legacy_atomic_kind, bool is_legacy_atomic,
                            std::string* error);
        bool emitBufferSub(const ir::Instruction& ins, std::string* error);
        uint32_t subdwordLoadResult(const ir::Instruction& ins, uint32_t word, uint32_t byte_addr);
        uint32_t subdwordStoreValue(const ir::Instruction& ins);
        std::pair<uint32_t, uint32_t> atomicOperands(const ir::Instruction& ins, uint32_t vdata, bool wide);
        void writeAtomicResult(uint32_t reg, uint32_t old_val, bool wide);
        bool emitGlobalAccess(const ir::Instruction& ins, const MemTarget& t, std::string* error);
        void writeGlobalMiss(const ir::Instruction& ins, uint32_t byte_addr);
        bool emitGlobal(const ir::Instruction& ins, std::string* error);

        bool emitBufferTypedRuntime(const ir::Instruction& ins, const ResourceBinding& rb, std::string* error);
        std::array<uint32_t, 4> readTypedChannels(const ir::Instruction& ins, bool float_kind);
        void writeTypedChannels(const ir::Instruction& ins, const std::array<uint32_t, 4>& vals, bool float_kind);
        bool emitTexelBufferAccess(const ir::Instruction& ins, const InstResourceInfo& info,
                                   const DescriptorInfo& di, std::string* error);
        bool emitFormattedBufferAccess(const ir::Instruction& ins, const InstResourceInfo& info,
                                       const std::array<uint32_t, 4>& sel, std::string* error);
        void emitFormattedLoad(const ir::Instruction& ins, const BufFormat& fmt, const BufRef& buf, uint32_t byte_addr,
                               uint32_t dw_idx, const std::array<uint32_t, 4>& sel);
        bool emitFormattedStore(const ir::Instruction& ins, const BufFormat& fmt, uint32_t fmt_id, const BufRef& buf,
                                uint32_t byte_addr, uint32_t dw_idx, std::string* error);
        bool emitBufferTyped(const ir::Instruction& ins, std::string* error);
        FloatBits floatBitConsts(uint32_t ty);
        uint32_t floatBitsIsNan(uint32_t ty, const FloatBits& c, uint32_t x);
        uint32_t floatBitsIsSnan(uint32_t ty, const FloatBits& c, uint32_t x);
        uint32_t floatBitsFlush(uint32_t ty, const FloatBits& c, uint32_t x);
        uint32_t emitFloatMinmaxBits(bool is_min, uint32_t ty, uint32_t mem, uint32_t data);
        uint32_t emitFloatBitsEqual(uint32_t ty, uint32_t a, uint32_t b);
        uint32_t emitFloatMinmaxSignSplit(bool is_min, uint32_t ty, uint32_t ptr, uint32_t c_scope, uint32_t c_sem,
                                          uint32_t c_sem_load, uint32_t val);
        uint32_t emitCasLoop(ir::AtomicKind kind, uint32_t ty, uint32_t ptr, uint32_t c_scope, uint32_t c_sem,
                             uint32_t c_sem_load, uint32_t val, uint32_t cmp, uint32_t& end, uint32_t first_seen = 0u,
                             uint32_t first_next = 0u);
        uint32_t emitAtomicRmw(ir::AtomicKind kind, uint32_t ptr, uint32_t scope, uint32_t val, uint32_t cmp,
                               uint32_t ty = 0u, bool image_mem = false);

        // spirv_emit_lds.cpp: LDS
        std::optional<bool> emitLdsInstruction(const ir::Instruction& ins, std::string* error);
        bool emitDsWriteSubdword(const ir::Instruction& ins);
        bool emitDsReadSubdword(const ir::Instruction& ins);
        bool emitDsAccess2x64(const ir::Instruction& ins);
        bool emitDsWrite(const ir::Instruction& ins);
        bool emitDsRead(const ir::Instruction& ins);
        bool emitDsWrite2(const ir::Instruction& ins);
        bool emitDsRead2(const ir::Instruction& ins);
        bool emitDsAdd(const ir::Instruction& ins);
        uint32_t ldsIndex(uint32_t idx, bool write);
        uint32_t ldsReadResult(uint32_t idx, uint32_t value);
        uint32_t emitDsDwordIdx(uint8_t vaddr_reg, uint32_t byte_offset);
        uint32_t extendSubdword(uint32_t raw, uint32_t bytes, bool is_signed);
        void storeDsResult(const ir::Instruction& ins, uint32_t value);

        // spirv_emit_image.cpp: image descriptors, MIMG addressing, cube maps, gathers, texel results, derivatives
        std::optional<bool> emitImageInstruction(const ir::Instruction& ins, std::string* error);
        uint32_t loadDescriptor(uint32_t binding, bool indexed, uint8_t head_sgpr, bool non_uniform);
        uint32_t mimgComp(const ir::Instruction& ins, uint32_t whole, uint32_t j, bool as_float);
        uint32_t emitCubeDirection(const std::vector<uint32_t>& stf);
        uint32_t emitCubeGradient(uint32_t face_coord, uint32_t ds, uint32_t dt);
        uint32_t constIvec(const std::vector<int32_t>& v);
        std::vector<uint32_t> unpackTexelOffsetLanes(uint32_t offset_dw, uint32_t n);
        uint32_t unpackTexelOffsets(uint32_t offset_dw, uint32_t n);
        std::optional<uint32_t> constantVgprBefore(const ir::Instruction& at, uint32_t reg) const;
        std::array<uint32_t, 4> emitGatherLodFallback(uint32_t si, uint32_t img, const std::vector<uint32_t>& fc,
                                                      uint32_t lod, uint32_t offset_dw,
                                                      std::optional<uint32_t> const_offset, uint32_t component,
                                                      uint32_t vec4_ty, SampledType st, bool non_uniform);
        uint32_t mimgAddr(const ir::Instruction& ins, uint32_t slot);
        void storeTexelReg(uint32_t reg, uint32_t val);
        void writeTexelResult(const ir::Instruction& ins, const std::array<uint32_t, 4>& comps_u32, bool is_float);
        std::array<uint32_t, 4> readTexelData(const ir::Instruction& ins, SampledType st);
        std::array<uint32_t, 4> texelToU32(uint32_t texel, SampledType st);
        bool emitImageOp(const ir::Instruction& ins, std::string* error);
        bool resolveImageAccess(const ir::Instruction& ins, MimgAccess& a, std::string* error);
        uint32_t imageIntCoords(const ir::Instruction& ins, const ImageShape& shape);
        void emitImageAtomic(const ir::Instruction& ins, const MimgAccess& a);
        void emitImageResinfo(const ir::Instruction& ins, const MimgAccess& a, uint32_t img);
        void emitImageLoad(const ir::Instruction& ins, const MimgAccess& a, uint32_t img);
        void emitImageStore(const ir::Instruction& ins, const MimgAccess& a, uint32_t img);
        void emitImageSample(const ir::Instruction& ins, const MimgAccess& a, uint32_t img);
        SampleAddress readSampleAddress(const ir::Instruction& ins, const ImageShape& shape);
        ImageOperands sampleImageOperands(const MimgAccess& a, const SampleAddress& addr);
        void pushImageInst(uint16_t opc, std::vector<uint32_t> ops, ImageOperands extra, const ImageOperands& common);
        std::array<uint32_t, 4> emitSampleInst(const MimgAccess& a, uint32_t si, const SampleAddress& addr,
                                               const ImageOperands& img_operands, uint32_t result);
        std::array<uint32_t, 4> emitGatherInst(const MimgAccess& a, uint32_t si, const SampleAddress& addr,
                                               const ImageOperands& img_operands, uint32_t component, uint32_t result);
        bool enableComputeDerivatives(std::string* error);

        // spirv_emit_graphics.cpp: graphics stage prologs, attribute fetch, exports, interpolation, legacy ES and GS
        // rings
        void gfxProlog();
        uint32_t mergedWaveInfo() const noexcept;
        void gfxFetchAttributes();
        static std::optional<std::vector<std::pair<uint32_t, uint32_t>>> ringDwords(
                const ir::Instruction& ins, bool& is_load);
        bool emitRingDs(const ir::Instruction& ins, std::string* error);
        bool emitGsMessage(const ir::Instruction& ins, std::string* error);
        void emitEsFlush();
        void emitGsReplay();
        void emitEpilogue();
        void storeActive(uint32_t ptr, uint32_t ty, uint32_t value, uint32_t active);
        uint32_t exportComponent(const ir::Instruction& ins, uint32_t c, bool as_f32_from_f16);
        uint32_t u32As(IoType t, uint32_t u);
        uint32_t vertexSlot();
        uint32_t perVertexPtr(uint32_t var, uint32_t elem_ty, std::initializer_list<uint32_t> idx);
        bool gfxExport(const ir::Instruction& ins, std::string* error);
        bool gfxExportGeometry(const ir::Instruction& ins, std::string* error);
        uint32_t psAttrComponent(uint32_t attr, uint32_t chan, bool high);
        uint32_t psVertexComponent(uint32_t attr, uint32_t chan, bool high, uint32_t vertex);
        uint32_t psInterpArith(const ir::Instruction& ins, bool second);
        bool gfxInterp(const ir::Instruction& ins, std::string* error);

        uint32_t in_buf_var_{0};
        uint32_t out_buf_var_{0};
        uint32_t push_const_var_{0};
        uint32_t local_id_var_{0};
        uint32_t workgroup_id_var_{0};
        uint32_t num_workgroups_var_{0}; // mesh: the launch grid the flat group id is folded from
        bool need_lds_{false};
        std::set<size_t> alloc_barriers_{}; // source offsets of the mesh barriers findAllocBarriers drops

        uint32_t lds_dwords_{0};
        uint32_t lds_var_{0};
        uint32_t num_vgprs_{0};
        uint32_t num_sgprs_{0};
        std::vector<uint32_t> v_regs_{};
        std::vector<uint32_t> s_regs_{};
        std::vector<uint32_t> s_mask_{};
        uint32_t vcc_var_{0};
        uint32_t exec_var_{0};
        uint32_t scc_var_{0};
        uint32_t m0_var_{0};
        uint32_t pc_var_{0};
        uint32_t running_var_{0};
        std::optional<cfg::StructuredProgram> structured_{};
        std::string cfg_fallback_{};
        uint32_t selector_var_{0};
        uint32_t pending_var_{0};

        bool texel_write_masked_{false};
        uint32_t texel_write_mask_{0}; // the lanes a masked texel write reaches; 0 = EXEC
        bool derivatives_enabled_{false};

        uint32_t two_over_pi_var_{0};

        uint32_t ps_alive_var_{0};
        uint32_t code_var_{0};
        uint32_t code_words_{0};
        uint32_t code_base_words_{0};
        std::vector<uint32_t> pending_vgpr_orig_{};
        std::vector<uint16_t> pending_vgpr_list_{};
        bool defer_vgpr_writes_{false};
        bool dual_{false};
        bool half_wave_{false}; // wave64 compute run as half waves on 32-wide subgroups (wave64LaneLocal)
        uint32_t thread_blockers_{0}; // lane_blocker bits: why lanes cannot each run alone
        BlockerSites blocker_sites_{};  // the instructions behind thread_blockers_
        // Compute program whose lanes cannot observe each other (laneBlockers): every invocation is a lane alone
        // in its wave, masks are its one bit and "any lane" is that bit, so nothing needs subgroups.
        bool thread_{false};
        // thread_ with the wave operations as subgroup operations over the active invocations; maximal
        // reconvergence keeps those the lanes EXEC would hold (TargetFeatures::maximal_reconvergence).
        bool simt_{false};
        std::unordered_set<uint32_t> reduced_vgprs_{}; // simt_: VGPRs that hold a finished wave reduction
        // lane_blocker::lds_lockstep in simt_ or wave-emulated compute: lanes read what other lanes of the wave
        // wrote to LDS with no s_barrier, which works on the hardware because a wave's LDS operations run in
        // order. Each LDS write is followed by a subgroup barrier over the running invocations.
        bool lds_sync_{false};
        InstructionSet exec_true_{};       // findExecTrue
        InstructionSet reduction_steps_{}; // findWaveReductions
        InstructionSet loop_insts_{};      // findLoopInstructions (per-thread pixel shaders)
        // AME_SHADER_LOOP_BUDGET: loop turns per invocation before every loop is left (0: unlimited).
        uint32_t loop_budget_{loopBudget()};
        uint32_t loop_budget_var_{0};
        bool exec_known_{false};  // the instruction being emitted runs with EXEC set
        bool exec_stored_{false}; // it stored EXEC
        uint32_t bank_{0};
        BankRegisters other_{};
        bool in_bank_pass_{false};
        std::vector<uint32_t> bank_prefix_{};
        std::vector<std::pair<uint32_t, uint32_t>> bank_merges_{};
        bool merge_scc_{false};
        uint32_t dual_lane_var_{0};
        std::vector<bool> lane_sgprs_{}; // findLaneVaryingSgprs
        std::vector<bool> mask_read_sgprs_{}; // findMaskReadSgprs
        bool lane_scc_{false};
        uint32_t dual_wave_var_{0};
        // DPP source override for the instruction currently being emitted.
        const ir::ValueRef* dpp_src_ref_{nullptr};
        uint32_t dpp_src_val_{0};
        uint32_t dpp_write_en_{0};
        // Pure SGPR spill VGPRs and non-pure v_writelane / v_readlane scalar shadows (!dual_ only).
        std::vector<uint8_t> pure_spill_vgpr_{};
        std::unordered_map<uint32_t, uint32_t> pure_spill_vars_{};
        std::unordered_map<uint32_t, LaneShadow> lane_shadows_{};
        std::vector<std::vector<std::pair<uint32_t, LaneShadow>>> vgpr_shadows_{};
        std::vector<uint32_t> shadowed_vgprs_{};
    };
} // namespace ame::shader::emit
