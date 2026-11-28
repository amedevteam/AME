#pragma once

#include "shader/dxbc.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ame::shader
{
    enum class HwStage : uint8_t
    {
        ls,
        hs,
        es,
        gs,
        vs,
        ps,
        ms,
        cs,
    };

    const char* hwStageName(HwStage stage) noexcept;

    struct RootLayoutEntry
    {
        uint32_t root_type{};
        uint32_t table_offset_dwords{};
        uint32_t user_sgprs{};
        uint32_t base_register{};
        uint8_t first_user_data_dword{};
        uint8_t root_slot{};
    };

    struct UsedResourceEntry
    {
        uint8_t resource_type{};
        uint8_t root_type{};
        uint32_t table_offset_dwords{};
        uint32_t lower_bound{};
        uint32_t stride{};
        uint8_t descriptor_dwords{};
        uint8_t first_user_data_dword{};
        uint8_t root_slot{};
    };

    // FSSM graphics stage data (offsets relative to the end of the 0x54-byte stage record, E). Layouts were
    // recovered from the shaders.rpf corpus and cross-checked against the code they describe.

    // PS input (E+0x24, 8 bytes, count at E+0x124): interpolated attribute `attr` reads signature row `sig_row`.
    struct PsInputEntry
    {
        uint8_t usage{};    // 6 = generic, 7 = clip distance
        uint8_t sig_row{};  // ISG1 register
        uint8_t mask{};     // component mask
        uint8_t attr{};     // v_interp attribute index
        uint8_t default_value{};
        uint8_t sig_row2{};
        uint8_t param{};
        uint8_t flags{};    // bit 4: two fp16 values packed per dword
    };

    // Hardware VS attribute (E+0x24, 5 bytes, count at E+0xC4), pre-fetched into VGPRs vgpr..vgpr+3.
    struct VsInputEntry
    {
        uint8_t usage{};
        uint8_t sig_row{}; // ISG1 register
        uint8_t mask{};
        uint8_t vgpr{};
        uint8_t last_channel{};
    };

    // VS/MS parameter export (E+0xC8, 6 bytes, count at E+0x188): `exp param<param>` carries OSG1 row `sig_row`.
    struct VsOutputEntry
    {
        uint8_t usage{}; // 6 = generic, 7 = clip distance, 8 = cull distance
        uint8_t sig_row{};
        uint8_t param{}; // bit 7: per-primitive (mesh)
        uint8_t sig_row2{};
        uint8_t slot{};
        uint8_t flags{}; // bit 0: fp16, bit 1: two fp16 values packed per dword
    };

    // PS colour export patch (E+0x14C, 404 bytes per MRT): the driver overwrites `export_patch_dwords` code dwords
    // at `offset_dwords` with the variant for the bound SPI_SHADER_COL_FORMAT.
    struct PsExportPatch
    {
        uint32_t offset_dwords{0xFFFFFFFFu};
        std::array<std::array<uint32_t, 10>, 10> variants{}; // ZERO, 32_R, 32_GR, 32_AR, FP16, UNORM16, SNORM16,
                                                             // UINT16, SINT16, 32_ABGR
    };

    inline constexpr size_t kPsExportVariant32Abgr = 9;

    struct GraphicsMetadata
    {
        uint8_t d3d_shader_kind{0xFF}; // PSV0 runtime info shader stage (0 PS, 1 VS, 2 GS, 5 CS, 13 MS)

        // PS
        uint32_t spi_ps_input_addr{0};
        uint32_t db_shader_control{0};
        uint32_t cb_shader_mask{0};
        uint32_t export_patch_dwords{0};
        std::vector<PsInputEntry> ps_inputs{};
        std::array<PsExportPatch, 8> mrt_patches{};

        // VS / MS
        std::vector<VsInputEntry> vs_inputs{};
        std::vector<VsOutputEntry> outputs{};
        uint32_t spi_vs_out_config{0};
        uint32_t spi_shader_pos_format{0};
        uint32_t pa_cl_vs_out_cntl{0};

        // MS (E+0x448)
        uint16_t mesh_group_lanes{0};
        uint16_t mesh_max_vertices{0};
        uint16_t mesh_max_primitives{0};
        uint8_t mesh_output_topology{0}; // 1 lines, 2 triangles

        // Legacy ES (the D3D VS feeding a GS): inputs at E+0x24 and outputs at E+0xC8 as for the hardware VS, an
        // output's `param` being its vec4 slot in the ESGS ring item; item size in dwords at E+0x1AC.
        uint32_t esgs_item_dwords{0};

        // Legacy GS: outputs (same 6-byte rows) at E+0x150, count at E+0x210; GSVS ring layout per lane:
        // max_vertices x vertex_dwords (E+0x284, E+0x28C; product at E+0x27C), each vertex holding output
        // signature row r at dwords 4r..4r+3. The D3D geometry info comes from PSV0.
        uint32_t gsvs_vertex_dwords{0};
        uint32_t gsvs_prim_dwords{0};
        uint32_t gs_max_vertices{0};
        uint32_t gs_instances{0};          // E+0x280 (1 in every corpus program)
        uint32_t gs_input_primitive{0};    // D3D_PRIMITIVE (1 point, 2 line, 3 triangle, 6/7 with adjacency)
        uint32_t gs_output_topology{0};    // D3D_PRIMITIVE_TOPOLOGY (1 point list, 3 line strip, 5 triangle strip)
        uint32_t gs_output_stream_mask{0};
        uint16_t gs_max_vertex_count{0};   // PSV0 MaxVertexCount

        // D3D signatures of the container (shared by all programs it holds).
        std::vector<SignatureElement> input_signature{};
        std::vector<SignatureElement> output_signature{};
        std::vector<SignatureElement> primitive_signature{};
    };

    struct NativeProgram
    {
        HwStage stage{HwStage::cs};
        bool wave32{true};
        uint32_t vgpr_count{};
        uint32_t sgpr_count{};
        uint32_t lds_bytes{};
        uint32_t compute_pgm_rsrc2{};
        std::array<uint32_t, 3> threadgroup_size{1, 1, 1};
        std::vector<RootLayoutEntry> root_layout{};
        std::vector<UsedResourceEntry> used_resources{};
        std::vector<uint32_t> code{};
        GraphicsMetadata graphics{};
    };

    // FNV-1a over the code bytes: the program identity `ame-dev validate-shaders` reports ("unique by code hash",
    // the JSON code_hash) and the runtime prints and dumps by (AME_SHADER_DUMP).
    uint64_t programCodeHash(std::span<const uint32_t> code) noexcept;

    // Extracts all native GFX10.3 programs embedded inside an Xbox Series DXBC container (XDAT/XBCH/FSSM or ACCC/FSPX).
    std::optional<std::vector<NativeProgram>> extractXboxPrograms(const DxbcContainer& container,
                                                                     std::string* error = nullptr);
} // namespace ame::shader
