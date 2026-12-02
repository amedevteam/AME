#pragma once

#include "shader/compiler.hpp"
#include "shader/ir.hpp"
#include "shader/resource_tracker.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace ame::shader
{
    struct EmitInfo;
}

// TIR ("thread IR"): a typed per-thread SSA form of a lifted program. Guest registers, EXEC, VCC, SCC and M0 exist
// only while the form is built: afterwards every value is an SSA value with its semantic type (an f32 product is an
// f32, a compare a b1), EXEC is the b1 predicate of the instructions that read it, and lane masks are the thread's
// b1. The program is the one a wave with only this thread's lane (lane 0) launched would run, which is the contract
// of the emitter's per-thread mode, so programs taking either path compute the same values.
//
// Pure instructions are SPIR-V instructions (Op::spv / Op::glsl with the opcode in `a`): lowering builds the same
// operations the emitter would, so the semantics of each guest instruction carry over unchanged, and only the
// register traffic around them (loads, stores, u32 bitcasts, EXEC selects, mask words) disappears.
namespace ame::shader::tir
{
    enum class Scalar : uint8_t
    {
        none,
        b1,
        u32,
        i32,
        f32,
        f16,
        u32pair, // struct {u32, u32} of OpIAddCarry / OpUMulExtended and the like
    };

    struct Type
    {
        Scalar scalar{Scalar::none};
        uint8_t lanes{1};

        constexpr bool operator==(const Type&) const noexcept = default;
        constexpr bool isVector() const noexcept { return lanes > 1u; }
        constexpr Type element() const noexcept { return {scalar, 1u}; }
        constexpr bool is32() const noexcept
        {
            return lanes == 1u && (scalar == Scalar::u32 || scalar == Scalar::i32 || scalar == Scalar::f32);
        }
    };

    inline constexpr Type kVoid{Scalar::none, 1u};
    inline constexpr Type kB1{Scalar::b1, 1u};
    inline constexpr Type kU32{Scalar::u32, 1u};
    inline constexpr Type kI32{Scalar::i32, 1u};
    inline constexpr Type kF32{Scalar::f32, 1u};
    inline constexpr Type kF16{Scalar::f16, 1u};
    constexpr Type vec(Type t, uint8_t n) noexcept { return {t.scalar, n}; }

    enum class Op : uint8_t
    {
        nop,        // removed
        constant,   // a: bits (b1: 0 / 1)
        composite,  // constant vector of the constant operands (OpConstantComposite)
        undef,
        phi,        // one operand per predecessor, in Block::preds order
        retype,     // construction only: operand 0 as `type`, a bitcast where the types differ
        spv,        // a: opcode of a pure SPIR-V instruction; operands are values, then `lits`
        glsl,       // a: GLSL.std.450 instruction
        mul_legacy, // f32 DX9 multiply: +0 when either operand is (+-)0 (the backend expands it)

        // Stage inputs (pure)
        user_data,      // a: push-constant dword of the user-data block
        vertex_id,      // VS: SV_VertexID (u32)
        instance_id,    // VS: SV_InstanceID (u32)
        vertex_attr,    // VS: a = GraphicsEmitConfig::vertex_attributes index, b = channel (u32 bits)
        frag_coord,     // PS: a = component (f32)
        front_facing,   // PS: b1
        helper,         // PS: gl_HelperInvocation (b1)
        quad_any,       // PS: operand (b1) is set in some fragment of this one's 2x2 quad (all four run it)
        sample_id,      // PS: u32
        sample_mask_in, // PS: u32
        bary,           // PS: a = SPI_PS_INPUT_ADDR bit, b = component of gl_BaryCoord* (f32)
        attr,           // PS: a = attribute, b = channel, c = 1 for the high half (f32, interpolated)
        attr_vertex,    // PS: as attr, per-vertex value of vertex `c >> 1` (barycentric fallback)
        code_word,      // operand: word index into the embedded program words (u32)

        // Memory. Operand 0 of each is the predicate (b1): stores do nothing and loads read 0 where it is false.
        buf_load,  // operands: pred, dword index[, array index]; a: binding (u32)
        buf_store, // operands: pred, dword index, value[, array index]; a: binding
        buf_atomic, // operands: pred, dword index, value, compare value[, array index]; a: binding, b: AtomicKind
        // One element of a typed buffer whose format is only in its V# at run time, converted to register values
        // (vec4 u32) by the shared typed_load helper: operands pred, table entry, element index, byte offset[, array
        // index]; a: binding, b: 1 when the entry is in the bindless heap's typed buffer table. Out-of-bounds
        // elements read 0, so it runs for every invocation and only the register writes depend on pred.
        typed_load,
        // The store counterpart (typed_encode, then the bounded word or sub-dword stores): operands pred, table
        // entry, element index, byte offset, x, y, z, w[, array index]; a, b as typed_load.
        typed_store,
        image,     // a: index into Function::images; operands: pred, then ImageInfo's layout

        // Effects
        output,         // operands: pred, value; a: OutputKind, b: slot, c: component
        kill_unless,    // PS epilogue: operand alive (b1); the fragment is killed when it is false
        memory_barrier, // device-scope acquire/release (s_waitcnt_vscnt in a program with coherent accesses)

        // Compute
        local_id,     // a: component of gl_LocalInvocationID (u32)
        workgroup_id, // a: component of gl_WorkGroupID (u32)
        lds_load,     // operands: pred, dword index (u32); 0 where pred is false or the index is past the LDS
        lds_store,    // operands: pred, dword index, value (u32); dropped past the LDS
        lds_atomic,   // operands: pred, dword index, value, compare value; b: ir::AtomicKind; result: the old value
        barrier,      // s_barrier: workgroup execution and LDS barrier
        // Entry of a compute program: the invocation returns here when operand (b1) is false. Lanes outside the
        // DispatchX thread limits, which never run on the hardware.
        exit_unless,
        lds_sync,     // after an LDS write that other lanes of the wave read without s_barrier (lds_lockstep)
        // A guest virtual address read or written through the address table: va = (base hi:lo) + offset + c (a
        // signed immediate), aligned down to 4 when b has kGuestAlign; with kGuestSext48 the base is a 48-bit V# base
        // (hi masked to 16 bits, bit 47 extended). Operands: pred, base lo, base hi, offset (u32), in bounds (b1),
        // then the store values. a: dwords. Loads read 0 where pred or in bounds is false or the address is unmapped.
        guest_load,
        guest_store,
        // image_bvh_intersect_ray through SpirvModule's bvh_intersect: operands pred, T# words 0-3, node lo, node hi,
        // extent, origin xyz, dir xyz, inv_dir xyz (f32); vec4 u32 result (0 where pred is false).
        bvh,

        // Wave operations of the subgroup class (lanes are invocations; the operation sees the running ones).
        lane_id,     // u32: the lane of this invocation in its wave
        ballot,      // operand b1 -> u32 (wave32: the whole mask)
        any,         // operand b1 -> b1
        mask_bit,    // operands u32 mask word, lane_id -> b1: this lane's bit
        first_lane,  // operand x: x of the lowest running invocation
        shuffle,     // operands x, lane (u32): x of that lane, which must be running
        reduce,      // operand x; a: OpGroupNonUniform* opcode of a Reduce over the running invocations
    };

    // Inst::b flags of guest_load / guest_store.
    inline constexpr uint32_t kGuestAlign = 1u;
    inline constexpr uint32_t kGuestSext48 = 2u;
    inline constexpr uint32_t kGuestCoherent = 4u;

    bool isWaveOp(Op op) noexcept;

    enum class OutputKind : uint8_t
    {
        mrt,          // b: render target, c: component
        frag_depth,
        stencil,
        sample_mask,
        position,     // c: component
        clip,         // c: rank
        cull,         // c: rank
        param,        // b: param, c: component; d (Inst::d) = 1 for the high-half location
    };

    // An image instruction: one SPIR-V image operation on the descriptor of `binding`, with operands
    // [pred, array index if indexed, sampler array index if sampler_indexed, the SPIR-V operands after the image
    // (coordinate, then Dref / component as the opcode takes them), then the image operand values in mask order].
    struct ImageInfo
    {
        uint16_t opcode{0};          // spv::Op
        uint32_t binding{0};
        bool indexed{false};
        bool non_uniform{false};
        bool sampled{false};         // through OpSampledImage with the sampler of sampler_binding
        uint32_t sampler_binding{0};
        bool sampler_indexed{false};
        uint8_t direct_operands{0};  // SPIR-V operands before the image operand mask
        uint32_t operand_mask{0};    // spv::ImageOperandsMask
        bool implicit_lod{false};    // never guarded: implicit derivatives need the whole quad
        bool writes{false};          // OpImageWrite (no result)
        bool decorate{false};        // NonUniform on the result
        bool amd_gather_lod{false};  // Lod / Bias on a gather (SPV_AMD_texture_gather_bias_lod)
        // Atomic on a texel (ir::AtomicKind, through OpImageTexelPointer); operands then are coordinate, sample,
        // value, compare value.
        bool atomic{false};
        uint8_t atomic_kind{0};
    };

    struct Inst
    {
        Op op{Op::nop};
        Type type{};
        uint32_t block{0};
        uint32_t a{0};
        uint32_t b{0};
        uint32_t c{0};
        uint32_t d{0};
        std::vector<uint32_t> operands{};
        std::vector<uint32_t> lits{}; // literal words of Op::spv after the value operands
        size_t source_offset{SIZE_MAX};
    };

    inline constexpr uint32_t kNone = UINT32_MAX;
    // buf_load binding of the bindless heap's typed buffer table (not a ResourcePlan binding of its own).
    inline constexpr uint32_t kHeapTypedTableBinding = UINT32_MAX - 1u;
    // Inst::d flags of spv / glsl instructions.
    inline constexpr uint32_t kNonUniform = 1u;
    inline constexpr uint32_t kNoContraction = 2u;
    // Inst::d flag of image instructions that write (stores, atomics).
    inline constexpr uint32_t kWritesMemory = 4u;
    // Inst::d flag of the compare that tells a code table address from a guest one: the emitter's s_getpc_b64
    // model of the program address has the high word kCodeAddrHi.
    inline constexpr uint32_t kCodeCheck = 8u;
    inline constexpr uint32_t kCodeAddrHi = 0xC0DE0000u;

    struct Block
    {
        std::vector<uint32_t> insts{};
        std::vector<uint32_t> preds{};
        // succ[0] alone: unconditional; both: `cond` true goes to succ[0]; neither: the program ends here.
        std::array<uint32_t, 2> succ{kNone, kNone};
        uint32_t cond{0};
        bool reachable{true};
    };

    struct Function
    {
        // Value ids index `insts`; id 0 is reserved as "no value".
        std::vector<Inst> insts{Inst{}};
        std::vector<Block> blocks{};
        std::vector<ImageInfo> images{};
        ShaderStage stage{ShaderStage::pixel};
        bool subgroup{false};        // compute with wave operations as subgroup operations (lanes as invocations)
        bool lds_lockstep{false};    // lds_sync after LDS writes
        bool derivatives{false};     // compute: implicit-LOD sampling (linear derivative groups)
        uint32_t thread_blockers{0}; // lane_blocker bits of the program, for the census

        uint32_t add(Op op, Type type, uint32_t block, std::vector<uint32_t> operands = {}, uint32_t a = 0,
                     uint32_t b = 0, uint32_t c = 0);
        // Interned constants (block-independent; they belong to no block's list).
        uint32_t constant(Type type, uint32_t bits);
        uint32_t constF32(float f);
        uint32_t constU32(uint32_t v) { return constant(kU32, v); }
        uint32_t constB1(bool v) { return constant(kB1, v ? 1u : 0u); }
        bool isConstant(uint32_t v) const noexcept { return v != 0u && insts[v].op == Op::constant; }
        std::optional<uint32_t> constBits(uint32_t v) const noexcept
        {
            return isConstant(v) ? std::optional<uint32_t>(insts[v].a) : std::nullopt;
        }
        const Inst& at(uint32_t v) const noexcept { return insts[v]; }
        Inst& at(uint32_t v) noexcept { return insts[v]; }

        void addEdge(uint32_t from, uint32_t to);
        // Removes the edge (and the matching phi operands of `to`).
        void removeEdge(uint32_t from, uint32_t to);
        // Replaces every operand `from` with `to` (and block conditions).
        void replaceAllUses(uint32_t from, uint32_t to);
        // Drops nop instructions from the block lists.
        void compact();

        std::unordered_map<uint64_t, uint32_t> const_ids{};
    };

    bool isPureSpvOp(uint32_t opcode) noexcept;
    bool hasSideEffects(const Inst& inst) noexcept;

    // Text form for tests and AME_SHADER_DUMP triage.
    std::string dump(const Function& fn);
    // Structural checks (operand ids in range, phi arity, types of a few ops); empty when fine.
    std::string verify(const Function& fn);

    // ---- Lowering (tir_lower.cpp) ----

    struct Decline
    {
        std::string reason{};
        size_t source_offset{SIZE_MAX}; // the guest instruction it is about, if any
    };

    struct LowerConfig
    {
        const CompileOptions* opts{nullptr};
        const ResourcePlan* plan{nullptr};
    };

    // Builds TIR for a per-thread VS or PS program, or explains in `decline` why it does not.
    std::optional<Function> lower(const ir::Program& prog, const LowerConfig& cfg, Decline* decline);

    // ---- Passes (tir_passes.cpp) ----

    // Folds constants, removes retype / bitcast round trips and trivial phis, gives phis the type their operands
    // and uses agree on, and applies select / bool algebra. Returns whether anything changed.
    bool simplify(Function& fn);
    // Values a branch decides: in the blocks only reachable through the edge a condition took, the condition (and
    // what it implies, e.g. both sides of an `and` that held) is a constant there.
    bool propagateBranchFacts(Function& fn);
    // Branches on constants become jumps; edges never taken and blocks never reached are removed.
    bool foldBranches(Function& fn);
    // Dominator-scoped value numbering of pure instructions.
    bool valueNumber(Function& fn);
    bool eliminateDeadCode(Function& fn);
    // Code table checks (kCodeCheck) of a high word that cannot hold the code address are false: only s_getpc_b64
    // makes that word, so it must derive from the constant.
    bool foldCodeChecks(Function& fn);
    // The M1 pipeline: the passes above to a fixed point.
    void optimize(Function& fn);

    // ---- SPIR-V (tir_spirv.cpp) ----

    // `prog`: the lifted program the function was built from; its CFG (with the branches the passes folded) is
    // structurized the same way the emitter does it.
    std::optional<std::vector<uint32_t>> emitSpirv(const Function& fn, const ir::Program& prog,
                                                    const CompileOptions& opts, const ResourcePlan& plan,
                                                    Decline* decline);

    // ---- Driver ----

    // AME_SHADER_IR=1 (read once; part of the translation cache key).
    bool enabledByEnvironment();
    // AME_SHADER_IR_QUAD=1: pixel shader branches and s_wqm masks per 2x2 quad (read once; in the cache key).
    bool quadControlFlowByEnvironment();

    // AME_SHADER_IR_CS=1: also compute (read once; in the cache key).
    bool computeByEnvironment();

    // Compute through TIR (per thread, or the subgroup class for wave32), or nullopt with the reason in `decline`.
    std::optional<std::vector<uint32_t>> compileCompute(const ir::Program& prog, const CompileOptions& opts,
                                                         const ResourcePlan& plan, EmitInfo* info, Decline* decline);

    // VS / PS through TIR, or nullopt with the reason in `decline` (the caller then uses the emitter).
    std::optional<std::vector<uint32_t>> compileGraphics(const ir::Program& prog, const CompileOptions& opts,
                                                          const ResourcePlan& plan, EmitInfo* info,
                                                          Decline* decline);
} // namespace ame::shader::tir
