#pragma once

#include "shader/compiler.hpp"
#include "shader/ir.hpp"
#include "shader/resource_tracker.hpp"

#include <spirv/unified1/spirv.hpp>

#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

// Module infrastructure shared by the SPIR-V emitter (spirv_emit.cpp) and the TIR backend (tir_spirv.cpp): the id
// allocator and module sections, types and constants, descriptor variables, the user-data block, the graphics stage
// interface, the typed buffer helper functions (typed_load / typed_decode / typed_encode), the address table lookup
// (translate_guest_address) and final assembly. Each backend declares the module in the order it needs and emits its
// own function body into body_; ids follow the order of the calls, so the emitter's modules are unchanged by the move.
namespace ame::shader
{
    // Appends a literal string operand (nul-terminated, padded to words).
    void pushString(std::vector<uint32_t>& out, std::string_view s);
    void pushInst(std::vector<uint32_t>& out, uint32_t opcode, std::initializer_list<uint32_t> operands);
    void pushInst(std::vector<uint32_t>& out, uint32_t opcode, const std::vector<uint32_t>& operands);

    // GFX10 unified buffer format (BUF_FMT) decomposition.
    enum class NumKind : uint8_t
    {
        unorm,
        snorm,
        uscaled,
        sscaled,
        uint,
        sint,
        flt,
    };

    struct BufFormat
    {
        uint8_t channels{0};
        std::array<uint8_t, 4> bits{};
        std::array<uint8_t, 4> shift{}; // bit offset of each channel inside the element
        uint8_t bytes{0};
        NumKind kind{NumKind::uint};
    };

    std::optional<BufFormat> decodeBufFormat(uint32_t fmt) noexcept;

    constexpr bool isIntKind(NumKind k) noexcept { return k == NumKind::uint || k == NumKind::sint; }

    // f32 VALU operations whose NaN, infinity or range rules SPIR-V leaves undefined or differ from RDNA2's (with
    // IEEE_MODE and DX10_CLAMP set). TIR keeps them as Op::rdna_f32 until the backend.
    enum class RdnaF32 : uint8_t
    {
        min,         // v_min_f32 (a, b)
        max,         // v_max_f32 (a, b)
        med3,        // v_med3_f32 (a, b, c)
        fract,       // v_fract_f32 (a)
        cvt_flr_i32, // v_cvt_flr_i32_f32 (a) -> u32
        cvt_rpi_i32, // v_cvt_rpi_i32_f32 (a) -> u32
        mul_legacy,  // v_mul_legacy_f32 (a, b)
        fma_legacy,  // v_fma_legacy_f32, v_fmac_legacy_f32 (a, b, c)
    };

    class SpirvModule
    {
    protected:
        SpirvModule(const ir::Program& prog, const CompileOptions& opts) : prog_(prog), opts_(opts) {}

        // Plain body instructions. The emitter hides these two with versions that track its EXEC variable.
        uint32_t emitLoad(uint32_t ty, uint32_t ptr);
        void emitStore(uint32_t ptr, uint32_t val);

        uint32_t allocId() noexcept { return next_id_++; }

        void requireCap(uint32_t cap) { caps_.insert(cap); }

        uint32_t constU32(uint32_t v);

        uint32_t constF32(float f);

        void emitName(uint32_t id, std::string_view name);

        void emitMemberName(uint32_t struct_id, uint32_t member, std::string_view name);

        uint32_t typeImage(uint32_t sampled_ty, uint32_t dim, bool arrayed, bool ms, uint32_t sampled, uint32_t fmt);

        uint32_t typeSampledImage(uint32_t image_ty);

        uint32_t typePtr(uint32_t storage, uint32_t pointee);

        void emitCommonVectorTypes();

        struct ImageShape
        {
            uint32_t spv_dim{spv::Dim2D};
            uint32_t coords{2};   // Integer/float coordinate components (incl. array layer)
            bool arrayed{false};
            bool ms{false};
        };

        static ImageShape shapeOf(ImageDim d) noexcept
        {
            switch (d)
            {
            case ImageDim::d1: return {spv::Dim1D, 1u, false, false};
            case ImageDim::d2: return {spv::Dim2D, 2u, false, false};
            case ImageDim::d3: return {spv::Dim3D, 3u, false, false};
            case ImageDim::cube: return {spv::DimCube, 3u, false, false};
            case ImageDim::d1_array: return {spv::Dim1D, 2u, true, false};
            case ImageDim::d2_array: return {spv::Dim2D, 3u, true, false};
            case ImageDim::d2_msaa: return {spv::Dim2D, 2u, false, true};
            case ImageDim::d2_msaa_array: return {spv::Dim2D, 3u, true, true};
            }
            return {};
        }

        uint32_t scalarTypeOf(SampledType t) const noexcept
        {
            return (t == SampledType::u32) ? ty_u32_ : ((t == SampledType::i32) ? ty_i32_ : ty_f32_);
        }

        uint32_t vec4TypeOf(SampledType t) const noexcept
        {
            return (t == SampledType::u32) ? ty_uvec4_ : ((t == SampledType::i32) ? ty_ivec4_ : ty_vec4_f32_);
        }

        bool hasComputeDispatchLimits() const noexcept
        {
            return !isGraphics() && !plan_.oracle_abi && opts_.compute_dispatch_thread_limits;
        }

        void findCoherentBindings();

        uint32_t coherentSsboStruct(bool read_only);

        void decorateDescriptor(uint32_t var, uint32_t binding, ResourceKind kind, bool is_array);

        void emitDescriptorVariables();

        uint32_t emitUnop(uint16_t op, uint32_t ty, uint32_t a);

        uint32_t emitBinop(uint16_t op, uint32_t ty, uint32_t a, uint32_t b);

        uint32_t emitSelect(uint32_t ty, uint32_t cond, uint32_t t_val, uint32_t f_val);

        uint32_t emitGlsl1(uint32_t glsl_op, uint32_t ty, uint32_t a);

        uint32_t emitGlsl2(uint32_t glsl_op, uint32_t ty, uint32_t a, uint32_t b);

        uint32_t emitGlsl3(uint32_t glsl_op, uint32_t ty, uint32_t a, uint32_t b, uint32_t c);

        uint32_t bitcastU32ToF32(uint32_t u) { return emitUnop(spv::OpBitcast, ty_f32_, u); }

        uint32_t bitcastF32ToU32(uint32_t f) { return emitUnop(spv::OpBitcast, ty_u32_, f); }

        uint32_t elemIndex(uint32_t byte_addr, uint32_t shift = 2u);

        void declareUserDataBlock();

        struct BufRef
        {
            uint32_t var{0};
            uint32_t array_index{0}; // 0 = not a descriptor array
            bool non_uniform{false};
            bool uses_heap_typed_table{false}; // the entries below are in the heap typed table
            uint32_t table_entry{0}; // typed buffer table entry of a runtime-stride binding (0 = none)
            // Typed buffer table entry whose word 3 every address adds (ResourceBinding::offset_entry; 0 = none).
            uint32_t offset_entry{0};
            uint32_t binding{UINT32_MAX}; // the plan's binding (bufferView); UINT32_MAX when not known
        };

        uint32_t bindlessIndirVar(bool is_sampler) const;

        void decorateNonUniform(uint32_t id);

        void requireNonUniformCap(ResourceKind k);

        uint32_t bufPtr(const BufRef& b, uint32_t dword_idx);

        // A storage-buffer variable aliasing `binding` as `T data[]` (a runtime array of such blocks for a bindless
        // array), one per element type; 0 when the binding is no storage buffer.
        uint32_t bufferView(uint32_t binding, uint32_t elem_ty, uint32_t elem_bytes);

        uint32_t u64Type();

        uint32_t f64Type();

        uint32_t constU64(uint64_t v);

        uint32_t constUint(uint32_t ty, uint64_t v);

        uint32_t makeU64(uint32_t lo, uint32_t hi);

        std::pair<uint32_t, uint32_t> splitU64(uint32_t v);

        void addEntryInterface(uint32_t var);

        uint32_t addressTableWord(uint32_t table_var, uint32_t idx);

        uint32_t emitTranslateGuestAddress(uint32_t va, uint32_t bytes);

        uint32_t emitTranslateGuestDword(uint32_t va);

        uint32_t emitAddressLookup(uint32_t binding, const char* name, bool count_misses, bool cached, size_t* control_word);

        uint32_t emitAccelerationStructureAddress(uint32_t va);

        uint32_t makeVector(uint32_t scalar_ty, const std::vector<uint32_t>& comps);

        uint32_t extract(uint32_t ty, uint32_t composite, uint32_t index);

        uint32_t emitExactDiv(uint32_t x, float d);

        uint32_t emitSmallFloatToF32(uint32_t raw, uint32_t mbits, bool has_sign);

        uint32_t emitChannelToReg(uint32_t raw, uint32_t bits, NumKind k);

        uint32_t emitF32ToF16Rtz(uint32_t u);

        std::optional<uint32_t> emitRegToChannel(uint32_t reg_val, uint32_t bits, NumKind k);

        static std::array<uint32_t, 4> floatFormatMask() noexcept;

        uint32_t emitIsFloatFormat(uint32_t fmt);

        uint32_t beginHelperFunction(const char* name, uint32_t ret, uint32_t params, std::vector<uint32_t>& args,
                                       std::vector<uint32_t>& saved_body, uint32_t param_ty = 0u);

        // `always_inline`: the function is left to the driver to inline even where the large helpers are not.
        void endHelperFunction(std::vector<uint32_t>& saved_body, bool always_inline = false);

        // One RdnaF32 operation: min / max inline, the rest as a call to a small function per operation.
        uint32_t emitRdnaF32(RdnaF32 op, std::initializer_list<uint32_t> args);

        template <class Each>
        void emitFormatSwitch(uint32_t selector, Each&& each);

        uint32_t emitTypedDecodeCall(uint32_t fmt, uint32_t sel, uint32_t sub_shift, const std::array<uint32_t, 4>& w);

        uint32_t emitTypedEncodeCall(uint32_t fmt, const std::array<uint32_t, 4>& vals);

        uint32_t emitTypedLoadCall(const BufRef& buf, uint32_t table, uint32_t entry, uint32_t array_index,
                                     uint32_t index, uint32_t off);

        // Read-modify-write of `bytes` (1 or 2) bytes at `byte_addr` in the dword `ptr` points to, as two atomics.
        void emitSubdwordStore(uint32_t ptr, uint32_t scope, uint32_t byte_addr, uint32_t val, uint32_t bytes);

        // The low `bytes` (1 or 2) bytes of `val` at byte address `addr` (of type `addr_ty`, u32 or u64) as native
        // 8- and 16-bit stores (TargetFeatures::narrow_stores); `ptr(elem_ty, elem_addr)` makes the pointer to the
        // element of `elem_ty` at `elem_addr`. A short at an odd address is stored as its two bytes, as the
        // hardware's unaligned mode writes it.
        void emitNarrowStore(uint32_t addr_ty, uint32_t addr, uint32_t val, uint32_t bytes,
                             const std::function<uint32_t(uint32_t, uint32_t)>& ptr);

        // The low `bytes` (1 or 2) bytes of `val` at `byte_addr` in buffer `b`, whose dword is `dword_idx`: native
        // stores through a view of the binding where the target has them, otherwise emitSubdwordStore.
        void emitBufferSubdwordStore(const BufRef& b, uint32_t byte_addr, uint32_t dword_idx, uint32_t val,
                                     uint32_t bytes);

        // The ray intersection unit (image_bvh_intersect_ray) in software, spirv_softbvh.cpp: bvh_intersect(uvec4 T#,
        // u64 node, f32 extent, vec3 origin, vec3 dir, vec3 inv_dir) -> uvec4, emitted once per module.
        struct BvhDescriptor
        {
            uint32_t base{0}; // u64 byte address
            uint32_t grow_ulps{0};
            uint32_t sort{0};
            uint32_t size{0}; // u64 node count - 1
            uint32_t return_ij{0};
        };
        struct BvhNode
        {
            uint32_t kind{0};
            uint32_t addr{0}; // u64 guest address of the node's first 64 bytes
            uint32_t is_tri{0};
            uint32_t box32{0};
            uint32_t in_range{0};
        };
        // The ray in the triangle test's frame, whose z is the largest direction axis.
        struct BvhFrame
        {
            uint32_t y_largest{0};
            uint32_t z_largest{0};
            std::array<uint32_t, 3> org{};
            std::array<uint32_t, 3> dir{};
        };
        struct BvhTriangleEdges
        {
            std::array<uint32_t, 3> edge{};
            std::array<uint32_t, 3> weighted{}; // edge * dir.z: the barycentric numerators
            uint32_t num{0};
            uint32_t den{0};
        };
        using BvhVec3 = std::array<uint32_t, 3>;
        using BvhWords = std::array<uint32_t, 32>;
        using BvhResult = std::array<uint32_t, 4>;
        uint32_t emitBvhFunction();
        BvhDescriptor bvhDecodeDescriptor(const std::array<uint32_t, 4>& t);
        BvhNode bvhDecodeNode(uint32_t node, const BvhDescriptor& desc);
        uint32_t bvhRayValid(uint32_t extent, const BvhVec3& org, const BvhVec3& dir, const BvhVec3& inv);
        BvhResult bvhMissResult(uint32_t is_tri, uint32_t return_ij);
        void bvhFetchHalf(uint32_t va, uint32_t ptr_ty, const BvhWords& word_vars, uint32_t first);
        void bvhStoreResult(const BvhResult& vars, const BvhResult& vals);
        uint32_t bvhNc(uint32_t id);
        uint32_t bvhCmp(uint16_t op, uint32_t a, uint32_t b);
        uint32_t bvhBits(uint32_t f);
        uint32_t bvhFlush(uint32_t f);
        uint32_t bvhTowardZero(uint32_t rne, uint32_t err, uint32_t a, uint32_t b);
        uint32_t bvhAdd(uint32_t a, uint32_t b);
        uint32_t bvhSub(uint32_t a, uint32_t b);
        uint32_t bvhMul(uint32_t a, uint32_t b);
        uint32_t bvhMin(uint32_t a, uint32_t b);
        uint32_t bvhMax(uint32_t a, uint32_t b);
        uint32_t bvhGrow(uint32_t x, uint32_t ulps);
        uint32_t bvhOutBits(uint32_t f);
        uint32_t bvhAnd(uint32_t a, uint32_t b);
        uint32_t bvhOr(uint32_t a, uint32_t b);
        uint32_t bvhNot(uint32_t a);
        std::pair<uint32_t, uint32_t> bvhSlab(uint32_t lo, uint32_t hi, uint32_t org, uint32_t inv);
        std::pair<uint32_t, uint32_t> bvhBoxChild(const BvhWords& w, uint32_t c, uint32_t box32, uint32_t valid,
                                                  uint32_t ext_grown, const BvhVec3& org, const BvhVec3& inv,
                                                  uint32_t grow_ulps);
        void bvhSortChildren(BvhResult& child, std::array<uint32_t, 4>& dist, uint32_t sort);
        BvhResult bvhBox(const BvhWords& w, uint32_t box32, uint32_t valid, uint32_t extent, const BvhVec3& org,
                         const BvhVec3& inv, uint32_t grow_ulps, uint32_t sort);
        std::array<BvhVec3, 3> bvhTriangleVertices(const BvhWords& w, uint32_t kind);
        BvhFrame bvhRayFrame(const BvhVec3& org_in, const BvhVec3& dir_in);
        BvhVec3 bvhRotate(const BvhFrame& frame, const BvhVec3& v);
        std::array<BvhVec3, 3> bvhTriangleProject(const std::array<BvhVec3, 3>& p, const BvhFrame& frame);
        BvhTriangleEdges bvhTriangleEdges(const std::array<BvhVec3, 3>& proj, uint32_t dir_z);
        uint32_t bvhTriangleMissed(const std::array<BvhVec3, 3>& proj, const BvhTriangleEdges& e);
        BvhResult bvhTriangleResult(const BvhWords& w, uint32_t kind, uint32_t valid, uint32_t return_ij,
                                    uint32_t missed, const BvhTriangleEdges& e);
        BvhResult bvhTriangle(const BvhWords& w, uint32_t kind, uint32_t valid, const BvhVec3& org_in,
                              const BvhVec3& dir_in, uint32_t return_ij);
        uint32_t emitSext48(uint32_t va);
        // Low and high f16 of a packed pair, as f32.
        std::pair<uint32_t, uint32_t> emitUnpackHalf2x16(uint32_t packed_u32);

        // `if (cond) {` ... `}` around the code emitted between them; openIf returns the merge label.
        uint32_t openIf(uint32_t cond);
        void closeIf(uint32_t merge);

        // One element of a typed buffer whose format is only in its V# (typed buffer table entry `entry`).
        struct TypedElement
        {
            uint32_t fmt{0};       // BUF_FMT
            uint32_t sel{0};       // DST_SEL_XYZW
            uint32_t in_bounds{0}; // active, and inside NUM_RECORDS (elements when structured, bytes when raw)
            uint32_t last_dw{0};   // last dword of the V#'s range in the bound storage buffer
            uint32_t addr{0};      // byte address of the element in the storage buffer
            uint32_t dw{0};        // its first dword
            uint32_t is_float{0};  // the format converts to and from floats
            uint32_t dwordAt(SpirvModule& m, uint32_t k) const
            {
                return k == 0u ? dw : m.emitBinop(spv::OpIAdd, m.ty_u32_, dw, m.constU32(k));
            }
        };
        // Decodes the entry's V# words and bounds the element whose byte address byte_addr_of(stride) and index
        // index_of() give (called in that order, after the stride is known).
        TypedElement typedRuntimeElement(uint32_t table, uint32_t entry, uint32_t active,
                                         const std::function<uint32_t(uint32_t)>& byte_addr_of,
                                         const std::function<uint32_t()>& index_of);
        // Encodes the register values `vals` in the element's format and stores them when the element is in bounds.
        void typedRuntimeStore(const BufRef& buf, const TypedElement& el, const std::array<uint32_t, 4>& vals);

        uint32_t laneAnd(uint32_t lane, uint32_t mask) { return emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(mask)); }

        bool isGraphics() const noexcept { return opts_.stage != ShaderStage::compute; }

        bool isLegacyEs() const noexcept { return opts_.stage == ShaderStage::vertex && gfx().legacy_es; }

        bool legacyRingStage() const noexcept { return isLegacyEs() || opts_.stage == ShaderStage::geometry; }

        bool hasWorkgroupBuiltins() const noexcept
        {
            return opts_.stage == ShaderStage::compute || opts_.stage == ShaderStage::mesh;
        }

        const GraphicsEmitConfig& gfx() const noexcept { return *opts_.graphics; }

        uint32_t execModel() const noexcept;

        uint32_t gfxNewVar(uint32_t& slot);

        static uint32_t popcount8(uint32_t v) noexcept { return static_cast<uint32_t>(std::popcount(v & 0xFFu)); }

        void gfxAllocInterface(bool subgroup_lane);

        uint32_t ioScalarType(IoType t) const noexcept
        {
            return (t == IoType::u32) ? ty_u32_ : ((t == IoType::i32) ? ty_i32_ : ty_f32_);
        }

        uint32_t ioVec4Type(IoType t) const noexcept
        {
            return (t == IoType::u32) ? ty_uvec4_ : ((t == IoType::i32) ? ty_ivec4_ : ty_vec4_f32_);
        }

        uint32_t typeArray(uint32_t elem, uint32_t n);

        void declareVar(uint32_t id, uint32_t storage, uint32_t pointee, std::string_view name);

        void declarePrivateZeroed(uint32_t id, uint32_t pointee, std::string_view name);

        void decorateBuiltin(uint32_t id, uint32_t builtin)
        {
            pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationBuiltIn, builtin});
        }

        void decorateLocation(uint32_t id, uint32_t location)
        {
            pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationLocation, location});
        }

        void gfxDeclareInterface();

        uint32_t access(uint32_t ptr_ty, uint32_t base, std::initializer_list<uint32_t> idx);

        void assemble(std::vector<uint32_t>& out) const;

        // GLSL.std.450 import and the memory model (header_sec_).
        void beginModule();
        void declareCoreTypes();
        void decorateCoreTypes();
        void nameCoreTypes();
        // AME_SHADER_INLINE=1 keeps translate_guest_address inline.
        static bool inlineTranslate() noexcept;
        // AME_SHADER_LOOP_BUDGET: loop turns per invocation before every loop is left (0: unlimited; default 2^20).
        static uint32_t loopBudget() noexcept;
        void finishHelpers();

        const ir::Program& prog_;
        const CompileOptions& opts_;
        ResourcePlan plan_{};
        uint32_t next_id_{1u};

        // Sections in strict SPIR-V logical layout order
        std::set<uint32_t> caps_{};
        std::vector<uint32_t> header_sec_{};
        std::vector<uint32_t> entry_sec_{};
        std::vector<uint32_t> debug_names_{};
        std::vector<uint32_t> annotations_{};
        std::vector<uint32_t> types_consts_{};
        std::vector<uint32_t> func_header_{};
        std::vector<uint32_t> func_vars_{};
        std::vector<uint32_t> body_{};

        // Common ids
        uint32_t glsl_ext_{0};
        uint32_t main_fn_{0};
        uint32_t user_data_var_{0};
        uint32_t heap_typed_table_var_{0};
        std::unordered_map<uint32_t, uint32_t> binding_vars_{};
        struct DescriptorInfo
        {
            ResourceKind kind{ResourceKind::unknown};
            bool is_array{false};
            SampledType stype{SampledType::f32};
            bool atomic64{false}; // R64ui atomic image (ResourceBinding::atomic64)
            ImageShape shape{};
            uint32_t storage{0};
            uint32_t elem_type{0};
            uint32_t elem_ptr_type{0};
            uint32_t var{0};
        };
        std::unordered_map<uint32_t, DescriptorInfo> descriptors_{};
        std::map<std::array<uint32_t, 6>, uint32_t> image_types_{};
        std::unordered_map<uint32_t, uint32_t> sampled_image_types_{};
        std::unordered_map<uint64_t, uint32_t> ptr_types_{};
        uint32_t ty_sampler_{0};
        uint32_t ty_ivec2_{0};
        uint32_t ty_ivec3_{0};
        uint32_t ty_ivec4_{0};
        uint32_t ty_vec3_f32_{0};
        uint32_t ty_void_{0};
        uint32_t ty_fn_void_{0};
        uint32_t ty_bool_{0};
        uint32_t ty_u32_{0};
        uint32_t ty_i32_{0};
        uint32_t ty_f32_{0};
        uint32_t ty_vec2_f32_{0};
        uint32_t ty_f16_{0};
        uint32_t ty_u8_{0};  // narrow stores only (storage-only 8- and 16-bit types)
        uint32_t ty_u16_{0};
        // Storage-buffer variables aliasing a binding with another element type (bufferView).
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> buffer_views_{};
        uint32_t ty_v2f16_{0};
        uint32_t ty_vec4_f32_{0};
        uint32_t ty_uvec2_{0};
        uint32_t ty_uvec3_{0};
        uint32_t ty_uvec4_{0};
        uint32_t ty_u32_pair_{0};
        uint32_t ty_rt_arr_u32_{0};
        uint32_t ty_in_struct_{0};
        uint32_t ty_out_struct_{0};
        uint32_t ty_coherent_in_struct_{0};
        uint32_t ty_coherent_out_struct_{0};
        bool has_device_coherence_{false};
        std::set<uint32_t> coherent_bindings_{};
        uint32_t ty_arr_u32_4_{0};
        uint32_t ty_pc_struct_{0};
        uint32_t ty_arr_lds_{0};
        uint32_t ty_ptr_sb_in_{0};
        uint32_t ty_ptr_sb_out_{0};
        uint32_t ty_ptr_sb_u32_{0};
        uint32_t ty_ptr_pc_struct_{0};
        uint32_t ty_ptr_pc_u32_{0};
        uint32_t ty_ptr_in_uvec3_{0};
        uint32_t ty_ptr_wg_arr_{0};
        uint32_t ty_ptr_wg_u32_{0};
        uint32_t ty_ptr_fn_u32_{0};
        uint32_t ty_ptr_fn_bool_{0};

        uint32_t const_true_{0};
        uint32_t const_false_{0};
        std::unordered_map<uint32_t, uint32_t> u32_consts_{};
        std::unordered_map<uint32_t, uint32_t> i32_consts_{};
        std::unordered_map<uint32_t, uint32_t> f32_consts_{};
        std::unordered_map<uint32_t, uint32_t> f16_consts_{};
        std::set<std::string> extensions_{};

        // Raw global addresses (PhysicalStorageBuffer64), set up on first use, and the helper functions.
        bool uses_bda_{false};
        size_t addressing_model_word_{0};
        uint32_t ty_u64_{0};
        uint32_t ty_f64_{0};
        uint32_t translate_fn_{0};
        size_t translate_control_word_{0};
        uint32_t translate_calls_{0};
        uint32_t dword_fn_{0};
        uint32_t as_lookup_fn_{0};
        uint32_t lookup_fn_ty_{0}; // (u64, u64) -> u64 of the address table lookups
        std::array<uint32_t, 8> rdna_f32_fns_{}; // by RdnaF32
        size_t dword_control_word_{0};
        uint32_t typed_decode_fn_{0};
        std::unordered_map<uint64_t, uint32_t> typed_load_fns_{}; // (buffer variable, table variable) -> function
        std::unordered_map<uint64_t, uint32_t> helper_fn_types_{}; // (return type, u32 parameters) -> function type
        uint32_t typed_encode_fn_{0};
        uint32_t typed_encode_ret_{0};
        std::vector<uint32_t> extra_functions_{}; // functions after main
        std::vector<size_t> helper_control_words_{}; // FunctionControl word of each typed helper in extra_functions_
        uint32_t helper_calls_{0};
        static constexpr uint32_t kHelperCallsNotInlined = 24;
        static constexpr uint32_t kTranslateCallsNotInlined = 128;
        std::unordered_map<uint64_t, uint32_t> u64_consts_{};
        uint32_t bvh_fn_{0};
        size_t bvh_control_word_{0}; // FunctionControl word of bvh_intersect in extra_functions_
        uint32_t bvh_calls_{0};
        // bvh_intersect is a few thousand instructions; more than one inlined copy only grows the module.
        static constexpr uint32_t kBvhCallsNotInlined = 2;

        // Graphics interface (0 = not declared)
        std::vector<uint32_t> gfx_interface_{};
        std::map<uint64_t, uint32_t> gfx_array_types_{};
        uint32_t gfx_subgroup_lane_var_{0};
        uint32_t gfx_vertex_index_var_{0};
        uint32_t gfx_instance_index_var_{0};
        uint32_t gfx_base_vertex_var_{0};
        uint32_t gfx_base_instance_var_{0};
        std::vector<uint32_t> gfx_attr_in_vars_{};
        uint32_t gfx_frag_coord_var_{0};
        std::array<uint32_t, 7> gfx_bary_vars_{};
        uint32_t gfx_front_facing_var_{0};
        uint32_t gfx_helper_var_{0};
        uint32_t gfx_sample_mask_in_var_{0};
        uint32_t gfx_sample_id_var_{0};
        std::array<std::array<uint32_t, 2>, GraphicsEmitConfig::kMaxParams> gfx_ps_attr_vars_{};
        std::array<uint32_t, 8> gfx_mrt_vars_{};
        uint32_t gfx_frag_depth_var_{0};
        uint32_t gfx_stencil_var_{0};
        uint32_t gfx_sample_mask_out_var_{0};
        uint32_t gfx_position_var_{0};
        uint32_t gfx_clip_var_{0};
        uint32_t gfx_cull_var_{0};
        uint32_t gfx_clip_mask_{0};
        uint32_t gfx_cull_mask_{0};
        std::array<std::array<uint32_t, 2>, GraphicsEmitConfig::kMaxParams> gfx_param_vars_{};
        uint32_t gfx_local_index_var_{0};
        uint32_t gfx_prim_indices_var_{0};
        uint32_t gfx_cull_prim_var_{0};
        uint32_t gfx_prim_id_var_{0};
        uint32_t gfx_invocation_id_var_{0};
        std::array<uint32_t, GraphicsEmitConfig::kMaxParams> gfx_esgs_vars_{};
        std::vector<uint32_t> gfx_gs_out_vars_{};
        uint32_t ring_var_{0};     // ES: its ESGS item; GS: its GSVS ring slice (Private u32 arrays)
        uint32_t ring_dwords_{0};
        uint32_t gs_count_var_{0}; // GS: vertices emitted
        uint32_t gs_cut_var_{0};   // GS: bit i = strip ends after vertex i
    };
} // namespace ame::shader
