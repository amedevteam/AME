#pragma once

#include "shader/compiler.hpp"
#include "shader/resource_tracker.hpp"
#include "shader/xbox_container.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ame::shader
{
    // Vulkan features / extensions a compiled graphics stage needs (bitmask of graphics_feature values).
    namespace graphics_feature
    {
        constexpr uint32_t mesh_shader = 1u << 0;          // VK_EXT_mesh_shader
        constexpr uint32_t draw_parameters = 1u << 1;      // shaderDrawParameters (BaseVertex / BaseInstance)
        constexpr uint32_t stencil_export = 1u << 2;       // VK_EXT_shader_stencil_export
        constexpr uint32_t sample_rate_shading = 1u << 3;  // sampleRateShading
        constexpr uint32_t clip_distance = 1u << 4;        // shaderClipDistance
        constexpr uint32_t cull_distance = 1u << 5;        // shaderCullDistance
        constexpr uint32_t mesh_derivatives = 1u << 6;     // VK_KHR_compute_shader_derivatives in a mesh shader
        constexpr uint32_t geometry_shader = 1u << 7;      // geometryShader (VK_EXT_shader_object geometry stage)
        constexpr uint32_t float16 = 1u << 8;              // shaderFloat16 (VK_KHR_shader_float16_int8)
    } // namespace graphics_feature

    // User data pushed for a draw (ResourcePlan::userData, push constants): one block of
    // kGraphicsUserDataDwords per hardware user-data register set, indexed by FSSM user-data dword. The
    // geometry front end (hardware VS, NGG mesh, merged ES+GS) uses the first block, PS the second.
    constexpr uint32_t kGraphicsUserDataDwords = 32;

    constexpr uint32_t graphicsUserDataOffsetDwords(ShaderStage stage) noexcept
    {
        return stage == ShaderStage::pixel ? kGraphicsUserDataDwords : 0u;
    }

    struct InterfaceSemantic
    {
        std::string name{};
        uint32_t index{0};
        uint8_t mask{0};          // components of the location this semantic occupies
        uint32_t system_value{0}; // D3D_NAME
    };

    // One vec4 location of the stage's user interface. f16 parameters travel widened to f32; a packed pair uses
    // two locations (`high_half` = the upper f16 of each dword).
    struct InterfaceLocation
    {
        uint32_t location{0};
        uint32_t hw_slot{0}; // VS input: signature register; VS/MS output: exp param; PS input: v_interp attribute
        bool high_half{false};
        IoType type{IoType::f32};
        InterpMode mode{InterpMode::perspective};      // PS inputs only
        InterpLocation sampling{InterpLocation::center}; // PS inputs only
        std::vector<InterfaceSemantic> semantics{};
    };

    struct RenderTargetOutput
    {
        uint32_t index{0};
        IoType type{IoType::f32};
        uint8_t write_mask{0}; // CB_SHADER_MASK nibble
    };

    struct GraphicsInterface
    {
        ShaderStage stage{ShaderStage::vertex};
        bool wave32{false};
        uint32_t subgroup_size{64}; // requiredSubgroupSize (full subgroups) the module was written against
        std::vector<InterfaceLocation> inputs{};
        std::vector<InterfaceLocation> outputs{};
        std::vector<RenderTargetOutput> render_targets{};
        bool writes_position{false};
        bool writes_depth{false};
        bool writes_stencil{false};
        bool writes_sample_mask{false};
        bool may_discard{false};
        bool early_fragment_tests{false};
        uint32_t clip_distances{0};
        uint32_t cull_distances{0};
        uint32_t mesh_workgroup_size{0}; // LocalSize (half the NGG group for dual-bank wave64)
        uint32_t mesh_max_vertices{0};
        uint32_t mesh_max_primitives{0};
        // Legacy ES / GS pair: the ES is a Vertex shader whose outputs are the ESGS item (uvec4 locations
        // 0..esgs_slots-1); the GS is a Geometry shader reading those as per-vertex arrays.
        bool legacy_es{false};
        uint32_t esgs_slots{0};
        uint32_t gs_input_vertices{0};      // 1, 2, 3, 4 or 6
        uint32_t gs_max_output_vertices{0};
        uint32_t gs_invocations{0};
        uint32_t gs_output_topology{0};     // D3D_PRIMITIVE_TOPOLOGY: 1 point list, 3 line strip, 5 triangle strip
        uint32_t required_features{0};
        std::vector<std::string> spirv_extensions{};
    };

    struct GraphicsCompileOptions
    {
        // Numeric class of each bound render target (the exported dwords are reinterpreted, not converted).
        std::array<IoType, 8> render_target_types{};
        // True when the runtime's VertexIndex/InstanceIndex already match D3D SV_VertexID/SV_InstanceID, i.e.
        // the draw's base vertex/instance must not be subtracted.
        bool vertex_id_includes_base{false};
        // Bit i: render target i stores only alpha (A8_UNORM, a one-channel attachment here), so the exported alpha
        // goes to its first channel, as the console's colour block stores it.
        uint8_t render_target_alpha_only{0};
        // Translation through the typed per-thread IR (shader/tir.hpp): kShaderIrEnvironment follows AME_SHADER_IR,
        // kShaderIrOff always uses the emitter, kShaderIrOn the IR where it supports the program (the emitter
        // otherwise). A byte rather than an optional: the options are hashed as raw bytes into translation keys.
        uint8_t shader_ir{0};
        TargetFeatures features{};
    };

    struct CompiledGraphicsStage
    {
        std::vector<uint32_t> spirv{};
        GraphicsInterface interface{};
        ResourcePlan resources{};
        std::string disassembly{};
        uint32_t dispatch_blocks{0}; // as CompiledSpirv::dispatchBlocks
        CfgForm cfg{CfgForm::linear};
        std::string cfg_fallback{};
        bool per_thread{false};      // as CompiledSpirv::per_thread
        uint32_t thread_blockers{0}; // as CompiledSpirv::thread_blockers
        bool tir{false};             // translated through the typed per-thread IR
        std::string tir_decline{};   // why the IR path was not taken (empty when it was, or was not tried)
    };

    // Lowers a hardware VS, PS, NGG mesh, legacy ES or legacy GS program to a SPIR-V 1.5 module for
    // VK_EXT_shader_object: Vertex, Fragment, MeshEXT or Geometry. Descriptors use the compute ResourcePlan.
    // `image_classes`: bindings declared with another sampled type than inferImageClasses gives them.
    std::optional<CompiledGraphicsStage> compileGraphicsStage(const NativeProgram& program,
                                                                  const GraphicsCompileOptions& options = {},
                                                                  std::string* error = nullptr,
                                                                  const ImageClasses& image_classes = {});

    // Geometry shader (SPIR-V 1.5) that turns each triangle of a vertex shader's output into the screen-aligned
    // rectangle the console's RECTLIST topology draws from it: the fourth corner mirrors the vertex opposite the
    // longest edge, with every attribute extrapolated the same way. It passes through Position, the given clip and
    // cull distance counts and one vec4 per output location.
    std::vector<uint32_t> rectListGeometryShader(std::span<const uint32_t> locations, uint32_t clip_distances,
                                                    uint32_t cull_distances);

    struct LocationRemap
    {
        uint32_t from{0};
        uint32_t to{0};
    };

    // Rewrites output Location decorations of a compiled module (leaving input variables untouched), e.g. to link a
    // VS/MS output location to the PS input location carrying the same semantic. Unlisted locations are kept.
    bool remapLocations(std::vector<uint32_t>& spirv, std::span<const LocationRemap> remap,
                         std::string* error = nullptr);
} // namespace ame::shader
