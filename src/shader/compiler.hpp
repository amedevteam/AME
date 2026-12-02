#pragma once

#include "shader/resource_tracker.hpp"
#include "shader/xbox_container.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ame::shader
{
    // Compute oracle / runtime ABI:
    //   s[0:1] = 64-bit GPU VA of input SSBO (Vulkan set=0, binding=0, uint[])
    //   s[2:3] = 64-bit GPU VA of output SSBO (Vulkan set=0, binding=1, uint[])
    //   s[4..7] = 4x 32-bit scalar push constants (Vulkan PushConstant { uint params[4]; })
    //   s[user_sgprs] (when tgid_x_en) = WorkgroupId.x
    //   v0 = LocalInvocationId.x
    enum class ShaderStage : uint8_t
    {
        compute,
        vertex,
        pixel,
        mesh,
        geometry,
    };

    enum class IoType : uint8_t
    {
        f32,
        u32,
        i32,
    };

    enum class InterpMode : uint8_t
    {
        perspective,
        linear,
        flat,
    };

    enum class InterpLocation : uint8_t
    {
        center,
        centroid,
        sample,
    };

    // How a module's control flow was emitted.
    enum class CfgForm : uint8_t
    {
        linear,        // no branches
        structured,    // loops and selections (cfg::structurize)
        dispatch_loop, // one loop switching over the native blocks (fallback)
    };

    // Stage state the SPIR-V emitter needs for graphics lowering; built by compileGraphicsStage from the FSSM
    // metadata (see graphics.hpp for the public interface).
    struct GraphicsEmitConfig
    {
        // Hardware VS attribute pre-fetched into VGPRs vgpr..vgpr+channels-1, read from Input `location`.
        struct VertexAttribute
        {
            uint32_t location{0};
            uint8_t vgpr{0};
            uint8_t channels{4};
            IoType type{IoType::f32};
        };

        static constexpr uint32_t kMaxParams = 32;

        // PS
        uint32_t spi_ps_input_addr{0};
        uint32_t db_shader_control{0};
        std::array<IoType, 8> rt_types{};
        uint8_t rt_alpha_only{0}; // GraphicsCompileOptions::render_target_alpha_only
        std::array<uint8_t, kMaxParams> attr_fp16{}; // 0 = f32, 1 = one f16 in the low half, 2 = two packed halves
        std::array<uint32_t, kMaxParams> attr_location{};
        std::array<uint32_t, kMaxParams> attr_high_location{};

        // VS / MS
        std::vector<VertexAttribute> vertex_attributes{};
        bool vertex_id_includes_base{false};
        std::array<uint8_t, kMaxParams> param_fp16{};
        std::array<uint32_t, kMaxParams> param_location{};
        std::array<uint32_t, kMaxParams> param_high_location{};
        uint32_t pa_cl_vs_out_cntl{0};

        // MS
        uint32_t mesh_group_lanes{128};
        uint32_t mesh_max_vertices{0};
        uint32_t mesh_max_primitives{0};

        // Legacy ES (a vertex stage whose LDS writes fill the ESGS ring item) and GS (geometry stage reading the
        // ESGS items of its input vertices from LDS and writing GSVS vertices to LDS, emitted by s_sendmsg).
        // The ESGS item is passed between the stages as uvec4 locations 0..esgs_item_dwords/4-1.
        bool legacy_es{false};
        uint32_t esgs_item_dwords{0}; // ES: ring item size; GS: item stride of the synthesized vertex offsets
        uint32_t gs_input_vertices{0};
        uint32_t gs_input_mode{0};    // spv::ExecutionMode of the input primitive
        uint32_t gs_output_mode{0};   // spv::ExecutionMode of the output topology
        uint32_t gs_max_vertices{0};
        uint32_t gs_instances{1};
        uint32_t gsvs_vertex_dwords{0};
        uint32_t gs_position_row{0xFFFFFFFFu}; // GSVS vertex row exported as gl_Position
        struct GsOutput
        {
            uint32_t location{0};
            uint32_t row{0};
        };
        std::vector<GsOutput> gs_outputs{};
        // GS LDS writes into the GSVS ring: byte offset of the address VGPR within the lane's GSVS area, by
        // instruction source offset (resolved in compileGraphicsStage).
        std::vector<std::pair<size_t, uint32_t>> gsvs_write_offsets{};

        // Interface usage found by the IR pre-scan in compileGraphicsStage.
        struct AttributeUse
        {
            bool used{false};
            bool high_used{false};
            InterpMode mode{InterpMode::perspective};
            InterpLocation location{InterpLocation::center};
        };
        std::array<AttributeUse, kMaxParams> attributes{};
        uint32_t params_written{0}; // bit per exp param
        uint8_t mrts_written{0};
        uint8_t mrtz_components{0}; // EXP enable bits seen on mrtz
        uint8_t pos_written{0};     // bit per pos0..pos3
        bool has_done_export{false};
        bool uses_sample_id{false};
        // PS whose barycentrics are not only consumed by v_interp_* on the initial VGPRs: the barycentric VGPRs
        // get the real I/J (VK_KHR_fragment_shader_barycentric) and v_interp_* is evaluated arithmetically from
        // per-vertex attributes.
        bool barycentric_fallback{false};
    };

    // Optional device capabilities the emitter may use; the defaults suit any Vulkan 1.3 device.
    struct TargetFeatures
    {
        // 4 x 8-bit dot products as OpSDot/OpUDot(AccSat) (SPV_KHR_integer_dot_product, a required Vulkan 1.3
        // feature) instead of per-byte multiplies.
        bool integer_dot_product{true};
        // gather4_l / gather4 / gather4_b as OpImageGather with Lod / Bias (VK_AMD_texture_gather_bias_lod).
        // Without it, they are emulated with four explicit-LOD samples at the footprint's texel centers (the
        // implicit LOD from OpImageQueryLod; see emitImageOp), and the compare forms are unsupported.
        bool gather_bias_lod_amd{false};
        // {buffer,global}_atomic_fmin/fmax[_x2] as OpAtomicFMin/FMaxEXT (VK_EXT_shader_atomic_float2
        // shaderBufferFloat{32,64}AtomicMinMax). Only exact where the driver lowers them to the RDNA2 instruction in
        // fp32-denormal-flush mode (RADV); otherwise a compare-exchange loop reproduces the hardware semantics.
        bool atomic_float32_min_max{false};
        bool atomic_float64_min_max{false};
        // 64-wide subgroups (requiredSubgroupSize 64; AMD only). Without them a wave64 program runs on 32-wide
        // subgroups: compute and mesh invocations each carry two lanes of a wave (lane i in bank 0, lane i + 32
        // in bank 1, so a whole wave fits one subgroup and the workgroup has half as many invocations), and
        // vertex / pixel / geometry waves run as if lanes 32-63 had not been launched.
        bool subgroup64{true};
        // Without subgroup64: lane-local wave64 compute programs may run as half waves instead of dual-banked.
        bool half_waves{true};
        // Compute programs whose lanes cannot observe each other or the wave run one lane per invocation with
        // per-thread control flow and no subgroup operations (AME_SHADER_PER_THREAD=0 also disables it).
        bool per_thread{true};
        // Also run per thread the programs that use wave operations with a value for a lane alone in its wave:
        // reductions, readlane / readfirstlane, the lane index, lane counts and "any lane" tests each see only
        // their own thread, as on a wave with one lane launched. Lane shuffles still need the wave. Off where the
        // translation must match full waves bit for bit (the hardware oracle).
        bool per_thread_wave_ops{false};
        // SPV_KHR_maximal_reconvergence (VK_KHR_shader_maximal_reconvergence): wave32 compute programs whose lanes
        // do interact still run one lane per invocation with per-thread control flow, their wave operations as
        // subgroup operations over the invocations that are active, which maximal reconvergence makes the lanes
        // EXEC holds. Needs requiredSubgroupSize 32. AME_SHADER_SIMT=0 disables it.
        bool maximal_reconvergence{false};
        // Compute through the typed per-thread IR (shader/tir.hpp): kShaderIrEnvironment follows AME_SHADER_IR_CS,
        // kShaderIrOff always uses the emitter, kShaderIrOn the IR where it supports the program.
        uint8_t compute_ir{0};
        // Typed buffer accesses whose format comes from the V# at run time as uniform / storage texel buffers.
        // Without it they become storage buffers and the conversion is done in the shader, from the V# words the
        // runtime copies into the typed buffer table (lowerTypedBuffersToStorage, typed_buffer_table_layout).
        bool texel_buffers{true};
    };

    constexpr uint8_t kShaderIrEnvironment = 0;
    constexpr uint8_t kShaderIrOff = 1;
    constexpr uint8_t kShaderIrOn = 2;

    // Compute push-constant layout:
    //   dwords 0..15:  COMPUTE_USER_DATA_0..15
    //   dwords 16..18: DispatchX thread-dimension bounds (tx, ty, tz); UINT32_MAX when Dispatch/DispatchX uses
    //                  threadgroup dimensions so every lane in the launched workgroup stays active.
    //   dword  19:     reserved (0)
    constexpr uint32_t kComputeUserDataDwords = 16u;
    constexpr uint32_t kComputeDispatchLimitOffsetDwords = 16u;
    constexpr uint32_t kComputePushDwords = 20u;

    struct CompileOptions
    {
        std::array<uint32_t, 3> workgroup_size{32, 1, 1};
        bool wave32{true};
        uint32_t user_sgprs{8};
        bool tgid_x_en{true};
        uint32_t lds_bytes{0};
        // Where the runtime pushes this stage's user data (FSSM mode): ResourcePlan::userData dword d is
        // push-constant dword user_data_offset_dwords + d.
        uint32_t user_data_offset_dwords{0};
        ShaderStage stage{ShaderStage::compute};
        TargetFeatures features{};
        const GraphicsEmitConfig* graphics{nullptr}; // required unless stage == compute
        // false: always emit the dispatch loop (AME_SHADER_CFG=dispatch forces this globally).
        bool structured_cfg{true};
        // Compute runtime ABI: mask initial EXEC with global_id < user_data[16..18] so DispatchX with
        // COMPUTE_DISPATCH_INITIATOR::USE_THREAD_DIMENSIONS (0x20) runs partial trailing waves accurately.
        bool compute_dispatch_thread_limits{false};
    };

    struct CompiledSpirv
    {
        std::vector<uint32_t> words{};
        std::string disassembly{};
        // Native basic blocks behind the module's dispatch loop (0 unless cfg is dispatch_loop). A driver's compile
        // cost for such a module grows with blocks x module size (see VkBackend::createShader).
        uint32_t dispatch_blocks{0};
        CfgForm cfg{CfgForm::linear};
        std::string cfg_fallback{}; // why the structurizer declined (dispatch_loop only)
        // Binding of the guest address table (ResourceBinding::is_address_table), UINT32_MAX when the program has
        // no raw global addresses.
        uint32_t address_table_binding{UINT32_MAX};
        // Binding of the typed buffer table (ResourceBinding::is_typed_buffer_table), UINT32_MAX without one.
        uint32_t typed_buffer_table_binding{UINT32_MAX};
        // requiredSubgroupSize the module was written against (full subgroups when localSize[0] is a multiple),
        // and the LocalSize it declares (halved for dual-bank wave64).
        uint32_t subgroup_size{32};
        std::array<uint32_t, 3> local_size{1, 1, 1};
        // How a wave64 program was laid out on 32-wide subgroups (both false when it runs natively).
        bool dual_bank{false}; // lanes i and i + 32 in one invocation
        bool half_wave{false}; // lane-local program, one half wave per subgroup
        uint32_t thread_blockers{0}; // lane_blocker bits (spirv_emit.hpp): what ties the lanes to their wave
        // The module runs each invocation as a lane alone in its wave and uses no subgroup operation, so it does not
        // depend on subgroup_size or on full subgroups (any wave size, both false above).
        bool per_thread{false};
        // One lane per invocation with per-thread control flow, wave operations as subgroup operations over the
        // active invocations (TargetFeatures::maximal_reconvergence): needs subgroup_size and full subgroups.
        bool simt{false};
        bool tir{false};           // translated through the typed per-thread IR (AME_SHADER_IR_CS)
        std::string tir_decline{}; // why the IR path was not taken (empty when it was, or was not tried)
    };

    std::optional<CompiledSpirv> compileGfx10Compute(std::span<const uint32_t> code,
                                                        const CompileOptions& opts = {},
                                                        std::string* error = nullptr);

    std::optional<CompiledSpirv> compileXboxProgram(const NativeProgram& program, std::string* error = nullptr,
                                                       const TargetFeatures& features = {});

    // A compute PSO's translation: the module and the resource plan the runtime binds it with (lowered as the
    // module is when the target has no texel buffers).
    struct CompiledCompute
    {
        CompiledSpirv spirv{};
        ResourcePlan plan{};
    };
    std::optional<CompiledCompute> compileXboxCompute(const NativeProgram& program, std::string* error = nullptr,
                                                         const TargetFeatures& features = {});

    // The environment variables the translator reads (every std::getenv under src/shader must be listed), and their
    // current values as "NAME=value" lines ("NAME" alone when unset). Persistent translation results are keyed on
    // the latter.
    std::span<const std::string_view> translatorEnvironmentVariables() noexcept;
    std::string translatorEnvironment();
} // namespace ame::shader
