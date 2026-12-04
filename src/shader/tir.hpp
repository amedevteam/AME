#pragma once

#include "shader/compiler.hpp"
#include "shader/ir.hpp"
#include "shader/resource_tracker.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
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
        rdna_f32,   // a: RdnaF32, an f32 operation with RDNA2's NaN and range rules (SpirvModule::emitRdnaF32)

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
        // A native ray query (SPV_KHR_ray_query) replacing a lifted traversal; a: query slot. Operands pred, the TLAS
        // guest VA lo, hi (the 256-byte-aligned XDXR header address; the SPIR-V maps it to the acceleration structure's
        // device address through the plan's is_as_table binding, and a VA outside it is a query that never hits),
        // ray flags, cull mask, origin xyz, tmin, direction xyz, tmax. Initializes the query and runs it to
        // completion, confirming every non-opaque candidate.
        rq_trace,
        // rq_trace without the Proceed loop: initializes query slot a (same operands). rq_proceed, rq_confirm and
        // rq_terminate drive it from the program's own CFG.
        rq_init,
        // OpRayQueryProceedKHR on slot a: operand pred (false where it is false); b1 result.
        rq_proceed,
        // OpRayQueryConfirmIntersectionKHR / OpRayQueryTerminateKHR on slot a: operand pred.
        rq_confirm,
        rq_terminate,
        // A getter of query slot a after rq_trace / rq_init: operands pred (0 where it is false); b: RqGet, c: 1 for
        // the committed intersection, 0 for the candidate.
        rq_get,

        // Wave operations of the subgroup class (lanes are invocations; the operation sees the running ones).
        lane_id,     // u32: the lane of this invocation in its wave
        ballot,      // operand b1 -> u32: word a of the mask (wave32: the whole mask)
        any,         // operand b1 -> b1
        // operands u32 mask word, lane (below 32) -> b1: the lane's bit; a: the half of a wave64 the word belongs to
        // (only lanes of that half may take the result as their own bit)
        mask_bit,
        first_lane,  // operand x: x of the lowest running invocation
        shuffle,     // operands x, lane (u32): x of that lane, which must be running
        reduce,      // operand x; a: OpGroupNonUniform* opcode of a Reduce over the running invocations
        // splitWave64 only: operands x (u32), wave lane (u32): every invocation of the wave publishes x, then reads
        // the x the given lane published (a workgroup barrier in between, so in wave-uniform control flow only).
        xchg,
    };

    // Inst::b of rq_get.
    enum class RqGet : uint8_t
    {
        type,          // u32: committed status or candidate type
        t,             // f32
        instance_custom_index,
        instance_id,
        geometry_index,
        primitive_index,
        bary_u,        // f32
        bary_v,        // f32
        front_face,    // b1
    };

    // Inst::b flags of guest_load / guest_store.
    inline constexpr uint32_t kGuestAlign = 1u;
    inline constexpr uint32_t kGuestSext48 = 2u;
    inline constexpr uint32_t kGuestCoherent = 4u;

    bool isWaveOp(Op op) noexcept;
    // The value that leaves a reduce (its OpGroupNonUniform* operation) unchanged.
    uint32_t reduceIdentity(uint32_t op) noexcept;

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
        // value, compare value. With atomic64 (an R64ui image) each value is two u32 operands, low dword first, and
        // the result a u32 vector of 2.
        bool atomic{false};
        bool atomic64{false};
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
    // Inst::d flag of the select a VGPR write makes on EXEC: its false side is the value a lane with EXEC clear
    // keeps, which no lane that runs the instruction takes.
    inline constexpr uint32_t kExecSelect = 16u;
    // Inst::d flag of a buf_load that bypasses the shader caches (GLC): it reads what other waves wrote since, so
    // it is never one value with another load (guest_load carries kGuestCoherent in b).
    inline constexpr uint32_t kCoherentRead = 32u;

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
        // A wave64 subgroup program for 32-wide subgroups: its branches are decided for the whole wave, and its wave
        // operations see all 64 lanes until splitWave64 rewrites them for the two subgroups of the wave.
        bool wave64_split{false};
        bool derivatives{false};     // compute: implicit-LOD sampling (linear derivative groups)
        // foldUnreadSelectSides leaves the selects memory addresses are computed from (TargetFeatures).
        bool keep_address_selects{false};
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

    // Dominator tree of the blocks reachable from block 0 (Cooper, Harvey and Kennedy); unreachable blocks have
    // rpo_index and idom kNone.
    struct Dominators
    {
        std::vector<uint32_t> rpo{};
        std::vector<uint32_t> rpo_index{};
        std::vector<uint32_t> idom{};
        std::vector<std::vector<uint32_t>> children{};

        explicit Dominators(const Function& fn);
        uint32_t intersect(uint32_t a, uint32_t b) const;
        bool dominates(uint32_t a, uint32_t b) const;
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

    // What the lowering of a split wave64 knows about EXEC for splitWave64 (value ids of the lowered Function).
    struct Wave64Hints
    {
        // Per block, the EXEC under which its branch tests whether a lane of a mask is set, where a wave with
        // EXEC=0 may take either side (kNeutralLaneTest); kNone elsewhere.
        std::vector<uint32_t> lane_tests{};
        // v_readfirstlane_b32 results; exec_nonzero where the hardware has a lane in EXEC there
        // (findNeutralExecSkips).
        struct FirstLane
        {
            uint32_t value{0};
            bool exec_nonzero{false};
        };
        std::vector<FirstLane> first_lanes{};
    };

    struct LowerConfig
    {
        const CompileOptions* opts{nullptr};
        const ResourcePlan* plan{nullptr};
        // Subgroup class: branches decided for the whole wave where per-thread ones would differ from the hardware
        // (findWaveBranches); without, every EXEC branch is per thread.
        bool wave_branches{true};
        // Per block, nonzero: part of a traversal loop that a rewrite replaces as a per-lane walk. What those blocks
        // do is left out of the decision, and branches in them stay per thread; the lift gates the walk by the
        // lanes' EXEC at its entry, so lanes a wave-decided branch around it brings in trace nothing.
        const std::vector<uint8_t>* walk_blocks{nullptr};
        Wave64Hints* wave64{nullptr}; // out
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
    // Selects whose result is only read where their condition holds become their true side. Where a value is
    // read follows its uses back from the effects, branches and wave operations: the false side of a select is
    // not read where its condition holds, the true side only there, and an effect reads its operands where its
    // predicate holds. An EXEC-masked write whose old value no running lane reads after it is a plain value.
    bool foldUnreadSelectSides(Function& fn);
    // Code table checks (kCodeCheck) of a high word that cannot hold the code address are false: only s_getpc_b64
    // makes that word, so it must derive from the constant.
    bool foldCodeChecks(Function& fn);
    // The M1 pipeline: the passes above to a fixed point.
    void optimize(Function& fn);

    // ---- Wave64 on 32-wide subgroups (tir_wave64.cpp) ----

    // Function::wave64_split, run last before emitSpirv: the wave is two subgroups (lanes 0-31 and 32-63 of each 64
    // consecutive local invocations) and every wave operation becomes its subgroup operation completed with the
    // other subgroup's through xchg. The barriers of the exchanges need workgroup-uniform control flow: fails (the
    // reason in `why`) when a branch condition is not provably the same in every lane of the wave, or with several
    // waves per workgroup (`invocations` past 64, which must then be whole waves), in every lane of the workgroup.
    // With `hints`, a branch on any(mask) under a lane test's EXEC that is one of the conjuncts of the mask
    // branches on the mask with EXEC taken as set, which is the hardware's decision wherever EXEC has a lane; a
    // first_lanes result is the value its lane holds with EXEC taken as set. Either is done only for a branch
    // condition that would otherwise differ between the waves.
    bool splitWave64(Function& fn, uint32_t invocations, const Wave64Hints& hints, std::string* why);
    // The forward branches of a split wave64 whose code up to the target has no effect with EXEC=0, leaves every
    // scalar register the target reads as it was, and cannot loop, so a wave with EXEC=0 may run it or skip it alike.
    // One per block: kNeutralSkip for an EXEC-skip (s_cbranch_execz, or s_cbranch_scc0 on the SCC of an
    // s_*_saveexec), which the lowering may drop; kNeutralLaneTest for a branch on VCC or SCC, which the lowering
    // may decide without EXEC where it tests whether a lane of EXEC is set in a mask. `derivatives`: the program
    // samples with implicit LOD (lane_blocker::derivatives). `exec_nonzero_reads` (sorted source offsets): the
    // v_readfirstlane_b32 the hardware never runs with EXEC=0.
    inline constexpr uint8_t kNeutralSkip = 1u;
    inline constexpr uint8_t kNeutralLaneTest = 2u;
    std::vector<uint8_t> findNeutralExecSkips(const ir::Program& prog, bool derivatives,
                                              std::vector<size_t>* exec_nonzero_reads = nullptr);

    // ---- Ray tracing (tir_raytrace.cpp) ----

    enum class TraversalShape : uint8_t
    {
        short_stack, // XDXRStandaloneTraverseShortStack.hlsli: one per-lane loop, image_bvh64_intersect_ray
        hybrid,      // XDXRStandaloneTraverseHT.hlsli: wave-uniform TLAS walk around a per-lane BLAS loop
    };

    // One XboxRayQuery traversal: the natural loop (with its nested loops) that walks the BVH.
    struct Traversal
    {
        uint32_t header{0};
        std::vector<uint32_t> blocks{}; // sorted, the header included
        std::vector<uint32_t> exits{};  // blocks outside the loop entered from inside, sorted
        std::vector<uint32_t> sites{};  // the bvh instructions
        TraversalShape shape{TraversalShape::short_stack};
        bool wave_ops{false};           // wave operations inside (HT's uniform walk)
        uint32_t insts{0};              // instructions in the loop's blocks
        uint32_t resource_reads{0};     // buffer, typed and image reads inside: any-hit work
    };

    std::vector<Traversal> findTraversals(const Function& fn);

    // The one block a traversal leaves to, past empty blocks that only jump on (which `region`, if given, gets with
    // the loop's blocks); kNone when the loop leaves to several.
    uint32_t traversalExit(const Function& fn, const Traversal& t, std::vector<uint32_t>* region = nullptr);

    // Where a value of a traversal comes from: followed back through the loop's phis, selects, bitcasts and
    // wave-uniform copies, it is one of the `entry` values (defined outside the loop) or one of the values the loop
    // `computed` (anything else: an intersect result, a hit's T, an incremented counter).
    struct LoopSources
    {
        std::vector<uint32_t> entry{};
        std::vector<uint32_t> computed{};
    };
    LoopSources loopSources(const Function& fn, const Traversal& t, uint32_t v);

    // The values of traversal `t` read after it (from the loop or the empty blocks it leaves through), and exit
    // phis whose paths out of the loop bring different values.
    std::vector<uint32_t> traversalLiveOuts(const Function& fn, const Traversal& t);
    // The live-outs that, outside the loop, only flow back into the traversal or into the others in `all`
    // (sorted). An AMD register the next traversal overwrites before reading still reaches its header phi, so a
    // value used only inside another traversal counts as dead; the lift checks that traversal's inputs itself.
    std::vector<uint32_t> deadLiveOuts(const Function& fn, const Traversal& t, std::span<const Traversal> all);
    // What a live-out of a traversal holds, from what reaches it over the loop besides constants and entry
    // values: the hit T or a barycentric of the intersect result (`res.x`, `res.z`, `res.w` over `res.y`), a
    // pointer taken from the BLAS walk's node variable (a leaf) or from HT's wave-uniform TLAS walk (an
    // instance), committed when it takes new values exactly where the committed T takes a hit value (the
    // header's XDXR_CommitHit copies every pending field at once) and pending when it takes none there, the
    // iteration counter, walk state (a stack pointer moved by constant steps, lane masks from wave operations),
    // a value derived from those, guest memory and entry values by pure arithmetic (ray flags and the
    // object-space ray after an instance's flags and transform, the instance mask test), or none of these.
    enum class LiveOutKind : uint8_t
    {
        dead,
        hit_t,
        bary_u,
        bary_v,
        leaf,
        pending_leaf,
        instance,
        pending_instance,
        counter,
        stack,
        lane_mask,
        derived,
        unknown,
    };
    struct LiveOut
    {
        uint32_t value{0};
        LiveOutKind kind{LiveOutKind::unknown};
    };
    std::vector<LiveOut> classifyLiveOuts(const Function& fn, const Traversal& t, std::span<const Traversal> all);

    // The value `v`, read inside traversal `t`, has on every iteration that has not replaced it with one the loop
    // computes: followed back through the loop's phis, selects and bitcasts to the one value from outside (which
    // must dominate the header). Origins, directions and TMax of the walk are such values; nullopt when there is
    // not exactly one.
    std::optional<uint32_t> entryValue(const Function& fn, const Dominators& dom, const Traversal& t, uint32_t v);

    // Replaces traversal `t`, which must have one exit block, with straight-line code in its header: the loop's
    // blocks are emptied and detached, `emit` appends the replacement to the header (whose phis keep their entry
    // values), and every value of the loop read after it becomes `replace(header, value)`, also appended there.
    // `prog` gets the same edge for the structurizer.
    bool cutTraversal(Function& fn, ir::Program& prog, const Traversal& t,
                      const std::function<void(uint32_t header)>& emit,
                      const std::function<uint32_t(uint32_t header, uint32_t value)>& replace, std::string* why);

    // TargetFeatures::rt_cut_measure: every traversal becomes one native ray query whose committed getters stand in
    // for the values the loop computed. The results are wrong; the module shows what a lift that drops the walk
    // (and the any-hit code with it) leaves to compile. Returns the traversals cut.
    uint32_t cutTraversalsForMeasurement(Function& fn, ir::Program& prog);

    // TargetFeatures::rt_native: replaces every traversal of the program with a native ray query whose results are
    // rebuilt from the query (and the shadow tables in guest memory), with the any-hit code moved into a
    // rayQueryProceedEXT loop. All or nothing: when one traversal does not lift, nothing changes, the reason goes to
    // `why` and the result is 0. Returns the traversals lifted; `why` then holds the assumptions the lift rests on
    // (kIterationLimitAssumed, then kIterationCountFolded, then the kOrder* reasons, joined by "; ") or is empty.
    // `order_dependent` says whether the results follow the order in which the query presents candidates (any-hit
    // state, the first hit, which lanes run the any-hit code together), which HLSL's RayQuery leaves to the
    // implementation: they may differ from the console's walk.
    inline constexpr const char* kIterationLimitAssumed = "iteration limit assumed never reached";
    inline constexpr const char* kIterationCountFolded = "count tests after the walk folded";
    inline constexpr const char* kOrderAnyHitState = "any-hit state follows the candidate order";
    inline constexpr const char* kOrderFirstHit = "first hit follows the candidate order";
    uint32_t liftTraversals(Function& fn, ir::Program& prog, std::string* why, bool* order_dependent = nullptr);

    // The ray flags XDXR traces with (`flags`, a u32 of `fn`: D3D12's bits, which Vulkan shares) as a native query's,
    // with at most one flag of each group Vulkan restricts, appended to `block` (or folded when `flags` is a
    // constant). `culled` holds when XDXR's leaf test culls every candidate: CULL_OPAQUE and CULL_NON_OPAQUE together,
    // or the cull of the opacity a FORCE_* flag gives every candidate.
    struct QueryRayFlags
    {
        uint32_t flags{0};
        uint32_t culled{0}; // b1
    };
    QueryRayFlags queryRayFlags(Function& fn, uint32_t block, uint32_t flags);

    // TargetFeatures::rt_ray_log (tir_raylog.cpp): in traversal t (findTraversals order, the first kRayLogSlots),
    // every invocation that runs the first intersect site whose origin, direction and extent all enter the loop from
    // outside, with the site's predicate set, stores that site's world ray as RayLogEntry at guest address kRayLogVa
    // + (invocation * kRayLogSlots + t) * sizeof(RayLogEntry), invocation = local index + workgroup size *
    // (workgroup x + kRayLogGroupsX * (workgroup y + kRayLogGroupsX * workgroup z)). A traversal without such a
    // site logs nothing. Returns the traversals logged.
    inline constexpr uint64_t kRayLogVa = 0x3'0000'0000ull;
    inline constexpr uint32_t kRayLogGroupsX = 64;
    inline constexpr uint32_t kRayLogSlots = 36; // the most traversals of an RT program (RTShadowTrace32*_Tiled)
    struct RayLogEntry
    {
        float origin[3];
        float tmax; // the extent the walk starts with
        float dir[3];
        uint32_t stored; // 1
    };
    static_assert(sizeof(RayLogEntry) == 32);
    uint32_t logTraversalRays(Function& fn, const std::array<uint32_t, 3>& workgroup_size);

    // ---- SPIR-V (tir_spirv.cpp) ----

    // `prog`: the lifted program the function was built from; its CFG (with the branches the passes folded) is
    // structurized the same way the emitter does it.
    std::optional<std::vector<uint32_t>> emitSpirv(const Function& fn, const ir::Program& prog,
                                                    const CompileOptions& opts, const ResourcePlan& plan,
                                                    Decline* decline);

    // ---- Driver ----

    // AME_SHADER_IR=1 (part of the translation cache key).
    bool enabledByEnvironment();
    // AME_SHADER_IR_QUAD=1: pixel shader branches and s_wqm masks per 2x2 quad (in the cache key).
    bool quadControlFlowByEnvironment();

    // AME_SHADER_IR_CS=1: also compute (in the cache key).
    bool computeByEnvironment();

    // Compute through TIR (per thread, or the subgroup class for wave32), or nullopt with the reason in `decline`.
    std::optional<std::vector<uint32_t>> compileCompute(const ir::Program& prog, const CompileOptions& opts,
                                                         const ResourcePlan& plan, EmitInfo* info, Decline* decline);

    // VS / PS through TIR, or nullopt with the reason in `decline` (the caller then uses the emitter).
    std::optional<std::vector<uint32_t>> compileGraphics(const ir::Program& prog, const CompileOptions& opts,
                                                          const ResourcePlan& plan, EmitInfo* info,
                                                          Decline* decline);
} // namespace ame::shader::tir
