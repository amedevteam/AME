#pragma once

// Lowerer, the ir::Program -> TIR lowering behind tir::lower(), shared by the tir_lower*.cpp translation units.

#include "shader/lane_analysis.hpp"
#include "shader/spirv_module.hpp"
#include "shader/tir.hpp"

#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <map>
#include <string>
#include <utility>
#include <vector>

// ir::Program -> TIR. The guest instruction semantics are those of the SPIR-V emitter (spirv_emit.cpp) in its
// per-thread mode, built here from the same SPIR-V operations through a helper layer with the emitter's names
// (readU32, writeVgprU32, emitBinop, ...), so a case can be compared with its emitter counterpart line by line.
// What differs is underneath those helpers: a register read is the SSA value the location holds (as the type the
// instruction wants), a write defines a new value, and EXEC is the b1 the VALU writes are selected on.
// TODO(M6): the instruction cases below duplicate the emitter's. The module around them is shared (SpirvModule); the
// emitter's per-thread path should lower through here instead of keeping its own copy.
namespace ame::shader::tir::lowering
{
    // Guest locations during construction.
    constexpr uint32_t kLocVgpr = 0;
    constexpr uint32_t kVgprCount = 256;
    constexpr uint32_t kLocSgpr = kLocVgpr + kVgprCount;
    constexpr uint32_t kSgprCount = 128;
    constexpr uint32_t kLocExec = kLocSgpr + kSgprCount;
    constexpr uint32_t kLocVcc = kLocExec + 1u;
    constexpr uint32_t kLocScc = kLocVcc + 1u;
    constexpr uint32_t kLocM0 = kLocScc + 1u;
    constexpr uint32_t kLocAlive = kLocM0 + 1u; // PS: a `done` export ran with EXEC set
    constexpr uint32_t kLocCount = kLocAlive + 1u;

    constexpr uint32_t typeCode(Type t) noexcept
    {
        return (static_cast<uint32_t>(t.lanes) << 8) | static_cast<uint32_t>(t.scalar);
    }
    constexpr Type typeOf(uint32_t code) noexcept
    {
        return {static_cast<Scalar>(code & 0xFFu), static_cast<uint8_t>(code >> 8)};
    }

    inline constexpr Type kPair{Scalar::u32pair, 1u};

    struct RegFile
    {
        uint32_t base{0};
        constexpr uint32_t operator[](uint32_t i) const noexcept { return base + i; }
    };

    struct BodyTag
    {
    };

    inline bool isCbranch(ir::OpKind op) noexcept
    {
        using Op = ir::OpKind;
        return op == Op::cbranch_scc0 || op == Op::cbranch_scc1 || op == Op::cbranch_vccz ||
               op == Op::cbranch_vccnz || op == Op::cbranch_execz || op == Op::cbranch_execnz;
    }

    // Instructions whose effect is wholly selected on (or guarded by) EXEC: a source read under them may take
    // the value a select on that same EXEC holds where it is set. Cross-lane reads, derivatives and implicit-LOD
    // sampling look at what the lane holds whether or not it runs, so they read the register as it is.
    inline bool readsUnderExec(const ir::Instruction& ins) noexcept
    {
        using Op = ir::OpKind;
        if (ins.has_dpp16 || ins.has_dpp8) return false;
        switch (ins.op)
        {
        case Op::v_readfirstlane_b32:
        case Op::v_readlane_b32:
        case Op::v_writelane_b32:
        case Op::v_permlane16_b32:
        case Op::v_permlanex16_b32:
        case Op::ds_swizzle_b32:
        case Op::image_sample:
        case Op::image_gather4:
        case Op::image_get_lod:
            return false;
        default:
            break;
        }
        return ins.op >= Op::v_mov && ins.op <= Op::v_fma_mixhi_f16;
    }

    class Lowerer
    {
    public:
        Lowerer(const ir::Program& prog, const LowerConfig& cfg, Decline* decline);

        std::optional<Function> run();
        std::optional<Function> runImpl();

    private:
        // ---- Type codes and module objects under the emitter's names ----
        static constexpr uint32_t ty_bool_ = typeCode(kB1);
        static constexpr uint32_t ty_u32_ = typeCode(kU32);
        static constexpr uint32_t ty_i32_ = typeCode(kI32);
        static constexpr uint32_t ty_f32_ = typeCode(kF32);
        static constexpr uint32_t ty_f16_ = typeCode(kF16);
        static constexpr uint32_t ty_v2f16_ = typeCode(vec(kF16, 2));
        static constexpr uint32_t ty_vec2_f32_ = typeCode(vec(kF32, 2));
        static constexpr uint32_t ty_u32_pair_ = typeCode(kPair);
        static constexpr RegFile v_regs_{kLocVgpr};
        static constexpr RegFile s_regs_{kLocSgpr};
        static constexpr uint32_t exec_var_ = kLocExec;
        static constexpr uint32_t vcc_var_ = kLocVcc;
        static constexpr uint32_t scc_var_ = kLocScc;
        static constexpr uint32_t m0_var_ = kLocM0;

        struct BufRef
        {
            uint32_t binding{0};
            bool valid{false};
            uint32_t array_index{0};
            bool non_uniform{false};
            // Typed buffer table (binding, or kHeapTypedTableBinding) and entry whose word 3 every address adds
            // (ResourceBinding::offset_entry; entry 0 = none).
            uint32_t offset_table{0};
            uint32_t offset_entry{0};
        };

        struct ImageShape
        {
            uint32_t spv_dim{spv::Dim2D};
            uint32_t coords{2};
            bool arrayed{false};
            bool ms{false};
        };

        // ---- Subgroup class (compute, lanes as invocations of a subgroup as wide as the wave) ----

        static constexpr uint32_t kNoHalf = 2u;

        // A wave64 VGPR reduceHalves wrote: each lane holds its half's reduction of x.
        struct HalfReduction
        {
            uint32_t vgpr{0};
            ir::OpKind fold{};
            uint32_t op{0}; // OpGroupNonUniform* opcode
            bool f32{false};
            uint32_t x{0};
            std::array<uint32_t, 2> half{};
            // After the program's combine: the half whose lanes hold the whole wave's reduction.
            uint32_t combined_half{kNoHalf};
        };
        static constexpr bool thread_ = true;

        // tir_lower.cpp: SSA construction, instruction dispatch, compute prolog, driver
        Type locType(uint32_t loc) const noexcept;
        uint32_t resolve(uint32_t v);
        void forward(uint32_t from, uint32_t to);
        uint32_t& def(uint32_t block, uint32_t loc) { return defs_[static_cast<size_t>(block) * loc_count_ + loc]; }
        uint32_t initialValue(uint32_t loc);
        uint32_t newPhi(uint32_t block, uint32_t loc);
        uint32_t readVariable(uint32_t loc, uint32_t block);
        uint32_t readVariableRecursive(uint32_t loc, uint32_t block);
        uint32_t addPhiOperands(uint32_t loc, uint32_t phi);
        uint32_t tryRemoveTrivialPhi(uint32_t phi);
        void sealBlock(uint32_t block);
        uint32_t asType(uint32_t raw, Type type);
        uint32_t readLoc(uint32_t loc, Type type);
        void writeLoc(uint32_t loc, uint32_t v) { def(cur_, loc) = v; }
        uint32_t execValue() { return readVariable(kLocExec, cur_); }
        bool lowerInstruction(const ir::Instruction& ins);
        bool lowerBvh(const ir::Instruction& ins);
        bool hasBarrier() const;
        void prologCompute();
        bool lowerImpl(const ir::Instruction& ins, std::string* error);
        std::array<uint32_t, 2> successors(const ir::BasicBlock& bb, bool& conditional) const;
        uint32_t quadAny(uint32_t b);
        uint32_t emitBranchCond(ir::OpKind op);
        uint32_t subgroupBranchCond(ir::OpKind op);
        uint32_t workgroupInvocations() const;
        bool checkCompute();
        bool checkProgram();
        void finish();
        bool findSpillSlots();
        uint32_t spillSlot(const ir::ValueRef& vgpr, const ir::ValueRef* lane) const;
        bool readsAbsentLanes(const ir::Instruction& ins, const std::vector<uint8_t>& reduced) const;
        void findWaveBranches();

        // tir_lower_salu.cpp: scalar ALU instructions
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

        // tir_lower_valu.cpp: vector ALU instructions: f32, f16, packed 16-bit, integer, compares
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
        bool emitPermB32(const ir::Instruction& ins);
        bool emitVectorCmp(const ir::Instruction& ins, std::string* error);
        bool emitCmpClass(const ir::Instruction& ins, std::string* error);
        bool emitCubeOp(const ir::Instruction& ins);
        bool emitFmaMix(const ir::Instruction& ins);
        bool emitVectorShift64(const ir::Instruction& ins);

        // tir_lower_operands.cpp: the helper layer under the emitter's names: instruction builders, register reads and
        // writes, lane masks, operand forms (SDWA, output modifiers, f16), ALU helpers
        static uint32_t tyF16() noexcept { return ty_f16_; }

        // ---- Emitter-compatible helpers ----

        uint32_t allocId() { return fn_.add(Op::nop, kVoid, kNone); }
        void pushInst(BodyTag&, uint32_t opcode, std::initializer_list<uint32_t> words);
        uint32_t emitBinop(uint32_t op, uint32_t ty, uint32_t a, uint32_t b);
        uint32_t emitUnop(uint32_t op, uint32_t ty, uint32_t a) { return fn_.add(Op::spv, typeOf(ty), cur_, {a}, op); }
        uint32_t emitSelect(uint32_t ty, uint32_t c, uint32_t t, uint32_t f);
        uint32_t emitGlsl1(uint32_t op, uint32_t ty, uint32_t a) { return fn_.add(Op::glsl, typeOf(ty), cur_, {a}, op); }
        uint32_t emitGlsl2(uint32_t op, uint32_t ty, uint32_t a, uint32_t b);
        uint32_t emitGlsl3(uint32_t op, uint32_t ty, uint32_t a, uint32_t b, uint32_t c);
        uint32_t extract(uint32_t ty, uint32_t composite, uint32_t index);
        uint32_t makeVector(uint32_t scalar_ty, const std::vector<uint32_t>& comps);
        uint32_t constU32(uint32_t v) { return fn_.constU32(v); }
        uint32_t constF32(float f) { return fn_.constF32(f); }
        uint32_t constF16(uint16_t bits) { return fn_.constant(kF16, bits); }
        uint32_t constI32(int32_t v) { return fn_.constant(kI32, static_cast<uint32_t>(v)); }
        uint32_t constIvec(const std::vector<int32_t>& v);
        uint32_t bitcastU32ToF32(uint32_t v) { return emitUnop(spv::OpBitcast, ty_f32_, v); }
        uint32_t bitcastF32ToU32(uint32_t v) { return emitUnop(spv::OpBitcast, ty_u32_, v); }
        uint32_t laneAnd(uint32_t lane, uint32_t mask) { return emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(mask)); }
        uint32_t emitLoad(uint32_t ty, uint32_t loc) { return readLoc(loc, typeOf(ty)); }
        void emitStore(uint32_t loc, uint32_t v) { writeLoc(loc, v); }
        static bool failMsg(std::string* error, const std::string& msg);
        bool fail(const ir::Instruction& ins, std::string reason);
        uint32_t emitWaveLaneId();
        uint32_t emitAny(uint32_t b);
        void storeSccAny(uint32_t b) { emitStore(scc_var_, emitAny(b)); }
        uint32_t maskBitFromWords(uint32_t lo, uint32_t hi);
        uint32_t emitBallotWord(uint32_t b, uint32_t word);
        // `lane` is in this lane's 32-lane half, which a split wave64 reads in its own subgroup.
        uint32_t emitShuffle(uint32_t x, uint32_t lane) { return fn_.add(Op::shuffle, fn_.at(x).type, cur_, {x, lane}); }
        uint32_t laneBit(uint32_t mask, uint32_t lane);
        uint32_t ballotBit(uint32_t b, uint32_t lane);
        uint32_t laneMask() const { return wave64_ ? 63u : 31u; }
        uint32_t emitLaneValue(uint32_t x, uint32_t lane);
        uint32_t emitReadFirstLane(uint32_t x, size_t source_offset);

        // Every mask view derives from the low dword, so there is no per-lane shadow to refresh.
        static void refreshSgprMask(uint32_t) {}
        static bool needsSgprMask(uint32_t) { return false; }
        uint32_t readU32(const ir::ValueRef& ref);
        uint32_t readTyped(const ir::ValueRef& ref, uint32_t ty);
        uint32_t readU32Hi(const ir::ValueRef& ref);
        uint32_t readMask(const ir::ValueRef& ref);
        void writeMaskDst(const ir::ValueRef& dst, uint32_t bval);
        void writeMaskWords(const ir::ValueRef& dst, uint32_t lo, uint32_t hi);
        void writeSgprU32(const ir::ValueRef& dst, uint32_t val, uint32_t mask_override = 0);
        void writeVgprU32(uint16_t idx, uint32_t new_val);
        uint32_t applySdwaSrc(uint32_t val, uint8_t sel, bool sext);
        uint32_t applySdwaDst(uint16_t dst_reg, uint32_t val, uint8_t dst_sel, uint8_t dst_unused);
        uint32_t readSrcU32(const ir::Instruction& ins, uint8_t idx);
        uint32_t readSrcF32(const ir::Instruction& ins, uint8_t idx);
        void writeVgprU32Inst(const ir::Instruction& ins, uint32_t new_u32);
        uint32_t applyFloatOutMods(uint32_t fval, uint8_t omod, bool clamp);
        void writeVgprF32(const ir::Instruction& ins, uint32_t fval);
        uint32_t emitMulLegacyF32(uint32_t a, uint32_t b);
        uint32_t emitRdnaF32(RdnaF32 op, std::initializer_list<uint32_t> args);
        uint32_t emitPackHalf2x16(uint32_t lo_f32, uint32_t hi_f32);
        uint32_t emitPackF16Rne(uint32_t lo_f32, uint32_t hi_f32);
        uint32_t emitFmaF16OfF32(uint32_t a, uint32_t b, uint32_t c);
        // GFX10.3's FMAs round once; NoContraction keeps RADV from splitting an Fma into a multiply and an add.
        uint32_t emitFusedFma(uint32_t ty, uint32_t a, uint32_t b, uint32_t c)
        {
            const uint32_t id = emitGlsl3(GLSLstd450Fma, ty, a, b, c);
            fn_.at(id).d |= kNoContraction;
            return id;
        }
        uint32_t clampUnitResult(uint32_t f, uint32_t ty);
        std::pair<uint32_t, uint32_t> emitUnpackHalf2x16(uint32_t packed_u32);
        uint32_t readF16AsF32(const ir::Instruction& ins, uint8_t idx);
        void writeVgprF16(const ir::Instruction& ins, uint32_t fval);
        void writeVgprHalf(const ir::Instruction& ins, uint32_t bits);
        static uint16_t inlineF32ToF16(uint32_t f32) noexcept;
        uint32_t readSrcB16(const ir::Instruction& ins, uint8_t idx);
        uint32_t readSrcI16(const ir::Instruction& ins, uint8_t idx, bool is_signed);
        uint32_t readSrcF16(const ir::Instruction& ins, uint8_t idx);
        uint32_t f16ToBits(uint32_t h);
        void writeVgprF16Native(const ir::Instruction& ins, uint32_t h);
        std::pair<uint32_t, uint32_t> readVop3pF16(const ir::Instruction& ins, uint8_t idx);
        void writeVop3pF16(const ir::Instruction& ins, uint32_t lo_f32, uint32_t hi_f32);
        uint32_t readDotSrc(const ir::Instruction& ins, uint8_t idx);
        uint32_t emitUaddSat(uint32_t a, uint32_t b);
        uint32_t emitSaddSat(uint32_t a, uint32_t b);
        std::pair<uint32_t, uint32_t> readVop3pI16(const ir::Instruction& ins, uint8_t idx, bool is_signed);
        uint32_t packU16x2(uint32_t lo, uint32_t hi);
        uint32_t emitCmpFloat(ir::CmpPred pred, uint32_t a, uint32_t b);
        static uint64_t immU64(const ir::ValueRef& ref, bool is_signed) noexcept;
        std::pair<uint32_t, uint32_t> readSrcU64(const ir::ValueRef& ref, bool is_signed);
        uint32_t emitCmpInt64(ir::CmpPred pred, bool is_signed, std::pair<uint32_t, uint32_t> a,
                              std::pair<uint32_t, uint32_t> b);
        uint32_t emitCmpInt(ir::CmpPred pred, bool is_signed, uint32_t a, uint32_t b);
        // width_mask: 31 for v_bfe (S2[4:0]), 0x7F for s_bfe (S1[22:16]).
        uint32_t emitBfe(uint32_t src, uint32_t offset_raw, uint32_t width_raw, uint32_t width_mask, bool is_signed);
        uint32_t emitBoolCombine(ir::OpKind op, uint32_t a, uint32_t b);
        uint32_t emitU32BitwiseCombine(ir::OpKind op, uint32_t a, uint32_t b);

        // tir_lower_graphics.cpp: graphics stage prolog, attribute fetch, exports, interpolation, quad neighbours

        // ---- Graphics I/O ----

        const GraphicsEmitConfig& gfx() const noexcept { return *opts_.graphics; }
        uint32_t input(Op op, uint32_t ty, uint32_t a = 0, uint32_t b = 0, uint32_t c = 0);
        void output(OutputKind kind, uint32_t slot, uint32_t comp, uint32_t value, uint32_t active, uint32_t high = 0u);
        void storeVgprInit(uint32_t reg, uint32_t value);
        void storeSgprInit(uint32_t reg, uint32_t value);
        void gfxFetchAttributes();
        void prolog();
        uint32_t exportComponent(const ir::Instruction& ins, uint32_t c, bool as_f32_from_f16);
        uint32_t u32As(IoType t, uint32_t u);
        bool gfxExport(const ir::Instruction& ins);
        uint32_t psAttrComponent(uint32_t attr, uint32_t chan, bool high);
        uint32_t psVertexComponent(uint32_t attr, uint32_t chan, bool high, uint32_t vertex);
        uint32_t psInterpArith(const ir::Instruction& ins, bool second);
        bool gfxInterp(const ir::Instruction& ins);
        uint32_t emitQuadNeighbor(uint32_t val, uint32_t perm);

        // tir_lower_memory.cpp: buffers, SMEM, MUBUF, typed buffers, atomics, LDS, guest memory through the address
        // table
        uint32_t smemByteOffset(const ir::Instruction& ins);
        uint32_t emitMubufByteAddr(const ir::Instruction& ins, uint32_t stride_bytes, uint32_t stride_id = 0u);
        uint32_t bufLoad(uint32_t binding, uint32_t dword_idx, uint32_t pred, uint32_t array_index = 0u,
                         bool non_uniform = false);
        void bufStore(uint32_t binding, uint32_t dword_idx, uint32_t value, uint32_t pred, uint32_t array_index = 0u,
                      bool non_uniform = false);
        uint32_t indirWord(bool is_sampler, uint32_t word);
        uint32_t descriptorArrayIndex(uint8_t head_sgpr, bool non_uniform, bool is_sampler);
        BufRef resolveBuffer(const ir::Instruction& ins, uint32_t fallback_binding);
        uint32_t addBufferOffset(const BufRef& buf, uint32_t byte_addr);
        bool lowerSmem(const ir::Instruction& ins);
        bool lowerMubuf(const ir::Instruction& ins, bool store);
        uint32_t emitExactDiv(uint32_t x, float d);
        uint32_t emitSmallFloatToF32(uint32_t raw, uint32_t mbits, bool has_sign);
        uint32_t emitChannelToReg(uint32_t raw, uint32_t bits, NumKind k);
        bool lowerTypedRuntime(const ir::Instruction& ins, const ResourceBinding& rb);
        bool lowerTyped(const ir::Instruction& ins);
        static bool simpleAtomic(ir::AtomicKind k) noexcept;
        bool lowerBufferAtomic(const ir::Instruction& ins);
        uint32_t dwordIndex(uint32_t byte_addr);
        uint32_t dsByteAddr(uint8_t vaddr_reg, uint32_t byte_offset);
        uint32_t plus(uint32_t v, uint32_t k) { return k == 0u ? v : emitBinop(spv::OpIAdd, ty_u32_, v, constU32(k)); }

        // Component k of an n-wide u32 result.
        uint32_t component(uint32_t v, uint32_t n, uint32_t k) { return n == 1u ? v : extract(ty_u32_, v, k); }
        uint32_t ldsLoad(const std::vector<uint32_t>& idx);
        void ldsStore(const std::vector<std::pair<uint32_t, uint32_t>>& writes);
        bool lowerDs(const ir::Instruction& ins);
        uint32_t codeCheck(uint32_t hi);
        uint32_t sgprValue(uint32_t r) { return r < num_sgprs_ ? emitLoad(ty_u32_, s_regs_[r]) : constU32(0u); }
        uint32_t vgprValue(uint32_t r) { return r < num_vgprs_ ? emitLoad(ty_u32_, v_regs_[r]) : constU32(0u); }
        std::vector<uint32_t> guestLoad(uint32_t pred, uint32_t lo, uint32_t hi, uint32_t off, uint32_t in_bounds,
                                        uint32_t n, uint32_t flags, int32_t imm);
        bool lowerSmemGuest(const ir::Instruction& ins, uint32_t byte_offset);
        bool lowerMubufGuest(const ir::Instruction& ins, bool store);
        bool lowerGlobal(const ir::Instruction& ins);

        // tir_lower_image.cpp: MIMG addressing, cube maps, texel results, image instructions
        uint32_t mimgComp(const ir::Instruction& ins, uint32_t whole, uint32_t j, bool as_float);
        uint32_t emitCubeDirection(const std::vector<uint32_t>& stf);
        uint32_t emitCubeGradient(uint32_t face_coord, uint32_t ds, uint32_t dt);
        std::vector<uint32_t> unpackTexelOffsetLanes(uint32_t offset_dw, uint32_t n);
        uint32_t unpackTexelOffsets(uint32_t offset_dw, uint32_t n);
        std::optional<uint32_t> constantVgprBefore(const ir::Instruction& at, uint32_t reg) const;
        uint32_t mimgAddr(const ir::Instruction& ins, uint32_t slot);
        void storeTexelReg(uint32_t reg, uint32_t val);
        void writeTexelResult(const ir::Instruction& ins, const std::array<uint32_t, 4>& comps_u32, bool is_float);
        std::array<uint32_t, 4> readTexelData(const ir::Instruction& ins, SampledType st);
        static ImageShape shapeOf(ImageDim d) noexcept;
        static uint32_t sext6(uint32_t v) noexcept;
        uint32_t emitImage(ImageInfo info, Type result, uint32_t pred, uint32_t res_index, uint32_t smp_index,
                           const std::vector<uint32_t>& direct, const std::map<uint32_t, std::vector<uint32_t>>& extra);
        bool lowerImage(const ir::Instruction& ins);
        uint32_t extract4(uint32_t ty, uint32_t composite, uint32_t index) { return extract(ty, composite, index); }
        std::array<uint32_t, 4> texelToU32(uint32_t texel, SampledType st);

        // tir_lower_subgroup.cpp: the subgroup class (lanes as invocations of a subgroup as wide as the wave):
        // reductions, DPP, lane operations
        static uint32_t reduceOp(ir::OpKind op) noexcept;
        bool reductionsSupported() const;
        void lowerReductionStep(const ir::Instruction& ins);
        void ldsSync();
        void reduceHalves(const ir::Instruction& ins, uint32_t v, uint32_t op, bool f32, uint32_t val);
        const HalfReduction* halfReduction(uint32_t vgpr) const;
        bool readHalfReduction(const ir::Instruction& ins, const HalfReduction& h);
        uint32_t halfCombine(const ir::Instruction& ins, HalfReduction* out);
        std::pair<uint32_t, uint32_t> laneFetch(uint32_t val, uint32_t src_lane, uint32_t in_range, bool fi, bool bc);
        bool dppPrologue(const ir::Instruction& ins);
        bool isReduced(const ir::ValueRef& r) const;
        static bool writesLds(ir::OpKind o) noexcept;
        bool lowerSubgroupInstruction(const ir::Instruction& ins);

        BodyTag body_{};
        uint32_t const_true_{0};
        uint32_t const_false_{0};
        const ir::Program& prog_;
        const CompileOptions& opts_;
        const ResourcePlan& plan_;
        Decline* decline_{nullptr};
        bool wave_branches_{true}; // LowerConfig::wave_branches
        const std::vector<uint8_t>* walk_blocks_{nullptr};
        Function fn_{};
        uint32_t cur_{0};
        uint32_t num_vgprs_{4};
        uint32_t num_sgprs_{16};
        uint32_t thread_blockers_{0};
        std::vector<uint32_t> defs_{};
        std::vector<bool> sealed_{};
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> incomplete_{};
        std::vector<uint32_t> forward_{};
        std::unordered_map<uint32_t, std::vector<uint32_t>> phi_users_{};
        InstructionSet reduction_steps_{};
        InstructionSet loop_insts_{};
        bool has_writelane_{false};
        bool quad_cf_{false};
        bool subgroup_{false};      // compute with lanes as invocations
        bool wave64_{false};        // subgroup_ for a wave64
        bool wave64_split_{false};  // wave64_ on 32-wide subgroups (Function::wave64_split)
        std::vector<uint8_t> neutral_skips_{}; // wave64_split_: per block, tir::findNeutralExecSkips
        std::vector<size_t> exec_nonzero_reads_{}; // wave64_split_: tir::findNeutralExecSkips
        Wave64Hints* wave64_hints_{nullptr}; // LowerConfig::wave64
        bool lds_lockstep_{false};  // lds_sync after LDS writes
        uint32_t lane_id_{0};
        std::vector<uint32_t> reduced_vgprs_{}; // VGPRs that hold a finished wave reduction
        std::vector<HalfReduction> half_reductions_{}; // wave64: VGPRs of reduceHalves
        // SSA locations past kLocCount: one per written lane of a pure SGPR spill VGPR (findLaneSpills), keyed
        // vgpr * 64 + lane. VGPRs that are also used as such keep declining.
        uint32_t loc_count_{kLocCount};
        std::unordered_map<uint32_t, uint32_t> spill_slots_{};
        std::vector<uint8_t> pure_spill_{};
        // Per block: its branch is decided for the whole wave (findWaveBranches).
        std::vector<uint8_t> wave_branch_{};
        bool device_coherence_{false}; // the emitter's has_device_coherence_
        bool texel_write_masked_{true};
        const ir::ValueRef* dpp_src_ref_{nullptr};
        uint32_t dpp_src_val_{0};
        uint32_t dpp_write_en_{0};
        uint32_t under_exec_{0};
    };
} // namespace ame::shader::tir::lowering
