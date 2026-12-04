// 8- and 16-bit integer images through d3d12_xs: the translator declares images as float unless the bound T# has an
// integer format, so the runtime picks the integer view and the shader variant declaring that binding u32 or i32
// (shader::imageClassBindings, Translation::imageView). A float view of an 8_UINT texel turned a stored 1 into 0
// (CS_MaterialTiles' group flags, which gate the tiled lighting draws).
// - Compute: image_store of 1/2/4/8 to R8_UINT, of 0xFFFF >> x to R16_UINT, of -(1 << x) to R8_SINT and of
//   -1000 << x to R16_SINT UAVs, and image_load from an R8_UINT SRV into a buffer; CopyTextureRegion reads the
//   images back exactly.
// - Graphics (with VK_EXT_mesh_shader): the mesh shader loads the R8_UINT SRV and stores it | 0xA500 to an R16_UINT
//   UAV, the pixel shader stores it ^ 0x0F to an R8_UINT UAV.
// - Bounds: a compute program decodes an R8_UINT UAV's width from its T# words with SALU ops and stores to the
//   lanes below it, as CS_PrescalarizeLightLoop bounds its threads by its tile mask's size: all four lanes store.
// - Offline: the variants' SPIR-V passes spirv-val.
// - Inference: a program that only masks its loaded texels and stores masked constants gets its bindings declared
//   u32 (shader::inferImageClasses), so R8_UINT images need no variant. Bound to an R8_UNORM SRV instead, the
//   dispatch needs the float variant: ExecuteCommandLists returns while that variant is still being built
//   (AME_DEBUG_VARIANT_DELAY_MS) and the queue runs the dispatch once it is ready, with exact results. Then a second
//   PSO of the same program, created after the in-memory index is dropped, starts that variant at creation from the
//   translation store, and its dispatch requests nothing new.
// Skips (77) without a usable Vulkan device. Uses a shader cache of its own (removed at the end).

#include "check.hpp"
#include "common/config.hpp"
#include "nt/memory_space.hpp"
#include "shader/compiler.hpp"
#include "shader/graphics.hpp"
#include "shader/spirv_validate.hpp"
#include "xbox/d3d12/compile_counts.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/hle_modules.hpp"
#include "xbox_dxbc.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include <unistd.h>

namespace
{
    namespace d3d = ame::xbox::d3d12;
    namespace sh = ame::shader;
    namespace slots = ame::xbox::d3d12::slots;

    constexpr int kSkip = 77;
    constexpr uint32_t kTexels = 4;   // images are kTexels x 1
    constexpr uint32_t kPitch = 256;  // readback row pitch
    constexpr uint32_t kRtSize = 8;   // render target of the draw

    // DXGI formats.
    constexpr uint32_t kR8G8B8A8Unorm = 28, kR16Uint = 57, kR16Sint = 59, kR8Unorm = 61, kR8Uint = 62, kR8Sint = 64;

    // Descriptor heap slots: the compute table, the graphics table, the mask program's tables (R8_UINT, R8_UNORM).
    constexpr uint32_t kCsTable = 16, kGfxTable = 32, kMaskUintTable = 40, kMaskUnormTable = 44, kHeapSlots = 48;

    // AME_DEBUG_VARIANT_DELAY_MS for the run: a variant build takes at least this long.
    constexpr uint64_t kVariantDelayMs = 400;

    constexpr std::array<uint8_t, kTexels> kSrvTexels = {200, 3, 129, 255};

    // ---- GFX10.3 encodings (RDNA2 ISA 13.x); SGPR n is n, inline integer k is 128 + k, a literal is 255. ----
    constexpr uint32_t kLit = 255, kNull = 125;
    constexpr uint32_t c(uint32_t k) { return 128u + k; }
    constexpr uint32_t vgpr(uint32_t n) { return 256u + n; }
    constexpr uint32_t vop1(uint32_t op, uint32_t vdst, uint32_t src0)
    {
        return 0x7E000000u | (vdst << 17) | (op << 9) | src0;
    }
    constexpr uint32_t vop2(uint32_t op, uint32_t vdst, uint32_t src0, uint32_t vsrc1)
    {
        return (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    }
    std::array<uint32_t, 2> smem(uint32_t op, uint32_t sdata, uint32_t sbase, uint32_t offset)
    {
        return {0xF4000000u | (op << 18) | (sdata << 6) | (sbase >> 1), (kNull << 25) | offset};
    }
    std::array<uint32_t, 2> mubufStore(uint32_t vdata, uint32_t vaddr, uint32_t srsrc)
    {
        return {0xE0000000u | (0x1Cu << 18) | (1u << 12), (c(0) << 24) | ((srsrc >> 2) << 16) | (vdata << 8) | vaddr};
    }
    // image_load / image_store vdata, v[vaddr:vaddr+1], s[srsrc:srsrc+7] dmask:0x1 dim:2D.
    std::array<uint32_t, 2> mimg(uint32_t op, uint32_t vdata, uint32_t vaddr, uint32_t srsrc)
    {
        return {0xF0000000u | (op << 18) | (1u << 12) | (1u << 8) | (1u << 3), ((srsrc >> 2) << 16) | (vdata << 8) | vaddr};
    }
    constexpr uint32_t kImageLoad = 0x00, kImageStore = 0x08;
    constexpr uint32_t kVMov = 0x01, kVLshr = 0x16, kVLshl = 0x1A, kVAnd = 0x1B, kVOr = 0x1C, kVXor = 0x1D;
    constexpr uint32_t kSLoadX4 = 0x02, kSLoadX8 = 0x03;
    constexpr uint32_t kWaitLgkm = 0xBF8CC07Fu, kWaitVm = 0xBF8C3F70u, kEndpgm = 0xBF810000u;
    constexpr uint32_t kSaveExec = 0xBE9E047Eu, kRestoreExec = 0xBEFE041Eu; // s[30:31] <-> exec

    struct Code
    {
        std::vector<uint32_t> w;
        Code& operator<<(uint32_t x)
        {
            w.push_back(x);
            return *this;
        }
        Code& operator<<(const std::array<uint32_t, 2>& x)
        {
            w.insert(w.end(), x.begin(), x.end());
            return *this;
        }
    };

    sh::RootLayoutEntry tableEntry(uint8_t dword, uint8_t slot)
    {
        sh::RootLayoutEntry e{};
        e.root_type = sh::root_entry::table;
        e.first_user_data_dword = dword;
        e.user_sgprs = 1;
        e.root_slot = slot;
        return e;
    }

    sh::UsedResourceEntry usedEntry(uint8_t type, uint8_t dword, uint32_t table_slot, uint8_t descriptor_dwords)
    {
        sh::UsedResourceEntry e{};
        e.resource_type = type; // 0 SRV, 3 UAV
        e.root_type = static_cast<uint8_t>(sh::root_entry::table);
        e.first_user_data_dword = dword;
        e.table_offset_dwords = table_slot * 8u;
        e.descriptor_dwords = descriptor_dwords;
        return e;
    }

    // Compute, one wave32 lane per texel x, the table at user data 0: slots 0..3 the R8_UINT, R16_UINT, R8_SINT and
    // R16_SINT UAVs, slot 4 the R8_UINT SRV, slot 5 the raw buffer UAV its texels go to.
    constexpr uint32_t sop2(uint32_t op, uint32_t sdst, uint32_t ssrc0, uint32_t ssrc1)
    {
        return 0x80000000u | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0;
    }
    constexpr uint32_t kSAddI32 = 0x02, kSAndB32 = 0x0E, kSOrB32 = 0x10, kSLshlB32 = 0x1E, kSLshrB32 = 0x20;

    // The bounds program, one wave32 lane per texel x, the table at user data 0: slot 0 an R8_UINT UAV, slot 1 a raw
    // buffer UAV. It decodes the UAV's width from its T# words as CS_PrescalarizeLightLoop does (bits 62..75, the
    // descriptor's own words, not a binding) and stores it to the buffer; lanes below it store 0x80 | x to the UAV.
    std::vector<uint32_t> boundsProgram()
    {
        Code p;
        p << smem(kSLoadX8, 16, 0, 0x00) << smem(kSLoadX4, 24, 0, 0x20) << kWaitLgkm;
        p << sop2(kSLshrB32, 8, 17, c(30)) << sop2(kSLshlB32, 9, 18, c(2)) << sop2(kSOrB32, 8, 8, 9)
          << sop2(kSAndB32, 8, 8, kLit) << 0x3FFFu << sop2(kSAddI32, 8, 8, c(1)); // s8 = width
        p << vop1(kVMov, 1, 8) << vop2(kVLshl, 9, c(2), 0) << mubufStore(1, 9, 24) // buffer[x] = width
          << vop1(kVMov, 10, vgpr(0)) << vop1(kVMov, 11, c(0)) << vop2(kVOr, 12, kLit, 0) << 0x80u
          << 0x7DA80008u // v_cmpx_gt_u32 s8, v0
          << mimg(kImageStore, 12, 10, 16) << kEndpgm;
        return p.w;
    }

    std::vector<sh::UsedResourceEntry> boundsUsed() { return {usedEntry(3, 0, 0, 8), usedEntry(3, 0, 1, 4)}; }

    std::vector<uint32_t> computeProgram()
    {
        Code p;
        p << smem(kSLoadX8, 16, 0, 0x00) << smem(kSLoadX8, 24, 0, 0x20) << smem(kSLoadX8, 32, 0, 0x40)
          << smem(kSLoadX8, 40, 0, 0x60) << smem(kSLoadX8, 48, 0, 0x80) << smem(kSLoadX4, 56, 0, 0xA0)
          << kWaitLgkm;
        p << vop1(kVMov, 1, c(0))                                        // v[0:1] = (x, 0)
          << vop1(kVMov, 2, c(1)) << vop2(kVLshl, 4, vgpr(0), 2)         // v4 = 1 << x
          << vop1(kVMov, 2, kLit) << 0xFFFFu << vop2(kVLshr, 5, vgpr(0), 2) // v5 = 0xFFFF >> x
          << vop1(kVMov, 2, 0xC1u) << vop2(kVLshl, 6, vgpr(0), 2)       // v6 = -1 << x
          << vop1(kVMov, 2, kLit) << static_cast<uint32_t>(-1000) << vop2(kVLshl, 7, vgpr(0), 2); // v7 = -1000 << x
        p << mimg(kImageStore, 4, 0, 16) << mimg(kImageStore, 5, 0, 24) << mimg(kImageStore, 6, 0, 32)
          << mimg(kImageStore, 7, 0, 40);
        p << mimg(kImageLoad, 8, 0, 48) << kWaitVm << vop2(kVLshl, 9, c(2), 0) // v9 = 4x
          << mubufStore(8, 9, 56) << kEndpgm;
        return p.w;
    }

    std::vector<sh::RootLayoutEntry> computeLayout() { return {tableEntry(0, 0)}; }

    // Through the bindless heap, one wave32 lane per texel x: s[0:1] the heap, s4..s7 root constants holding the
    // heap slots of an SRV (8-bit, any class), an R8_UINT UAV, a raw buffer UAV and an R16_SINT UAV. The SRV texel
    // goes to the buffer, 1 << x to the R8_UINT UAV, -1000 << x to the R16_SINT one. Which class each slot's texels
    // have is known only from its T#, as in the title's tiled lighting (an R8_UINT tile mask, the depth target's
    // stencil).
    std::vector<uint32_t> heapProgram()
    {
        Code p;
        p << 0x8F088504u << 0x8F098505u << 0x8F0A8506u << 0x8F0B8507u // s_lshl_b32 s8..s11, s4..s7, 5
          << 0xF40C0400u << 0x10000000u                              // s_load_dwordx8 s[16:23], s[0:1], s8
          << 0xF40C0600u << 0x12000000u                              // s_load_dwordx8 s[24:31], s[0:1], s9
          << 0xF4080800u << 0x14000000u                              // s_load_dwordx4 s[32:35], s[0:1], s10
          << 0xF40C0A00u << 0x16000000u                              // s_load_dwordx8 s[40:47], s[0:1], s11
          << kWaitLgkm;
        p << vop1(kVMov, 1, c(0)) << mimg(kImageLoad, 8, 0, 16)                                 // v8 = SRV texel x
          << vop1(kVMov, 2, c(1)) << vop2(kVLshl, 4, vgpr(0), 2)                                // v4 = 1 << x
          << vop1(kVMov, 2, kLit) << static_cast<uint32_t>(-1000) << vop2(kVLshl, 5, vgpr(0), 2) // v5 = -1000 << x
          << mimg(kImageStore, 4, 0, 24) << mimg(kImageStore, 5, 0, 40) << kWaitVm
          << vop2(kVLshl, 9, c(2), 0) << mubufStore(8, 9, 32) << kEndpgm;
        return p.w;
    }

    // Through the bindless heap: s4 the slot of a depth/stencil SRV, s5 that of a raw buffer UAV; channel `dmask`
    // (D3D reads stencil from .y) of texel x goes to the buffer.
    std::vector<uint32_t> depthStencilProgram(uint32_t dmask)
    {
        Code p;
        p << 0x8F088504u << 0x8F098505u // s_lshl_b32 s8, s4, 5; s9, s5, 5
          << 0xF40C0400u << 0x10000000u // s_load_dwordx8 s[16:23], s[0:1], s8
          << 0xF4080600u << 0x12000000u // s_load_dwordx4 s[24:27], s[0:1], s9
          << kWaitLgkm << vop1(kVMov, 1, c(0));
        auto load = mimg(kImageLoad, 8, 0, 16);
        load[0] = (load[0] & ~(0xFu << 8)) | (dmask << 8);
        p << load << kWaitVm << vop2(kVLshl, 9, c(2), 0) << mubufStore(8, 9, 24) << kEndpgm;
        return p.w;
    }

    std::vector<sh::RootLayoutEntry> heapLayout()
    {
        std::vector<sh::RootLayoutEntry> l(2);
        l[0].root_type = sh::root_entry::resource_heap;
        l[0].first_user_data_dword = 0;
        l[0].user_sgprs = 1;
        l[1].root_type = sh::root_entry::constants;
        l[1].first_user_data_dword = 4;
        l[1].user_sgprs = 4;
        l[1].root_slot = 0;
        return l;
    }

    std::vector<sh::UsedResourceEntry> computeUsed()
    {
        return {usedEntry(3, 0, 0, 8), usedEntry(3, 0, 1, 8), usedEntry(3, 0, 2, 8), usedEntry(3, 0, 3, 8),
                usedEntry(0, 0, 4, 8), usedEntry(3, 0, 5, 4)};
    }

    sh::NativeProgram computeNative()
    {
        sh::NativeProgram p{};
        p.stage = sh::HwStage::cs;
        p.wave32 = true;
        p.threadgroup_size = {kTexels, 1, 1};
        p.compute_pgm_rsrc2 = 2u << 1;
        p.root_layout = computeLayout();
        p.used_resources = computeUsed();
        p.code = computeProgram();
        return p;
    }

    // The mask program, one wave32 lane per texel x, the table at user data 0: slot 0 an 8-bit SRV, slot 1 an R8_UINT
    // UAV, slot 2 a raw buffer UAV. v9 = texel & 0x7FFFFFFF goes to the buffer, (texel & 15) | 0x80 to the UAV: only
    // integer ops touch the texels, so both images are declared u32.
    std::vector<uint32_t> maskProgram()
    {
        Code p;
        p << smem(kSLoadX8, 16, 0, 0x00) << smem(kSLoadX8, 24, 0, 0x20) << smem(kSLoadX4, 32, 0, 0x40) << kWaitLgkm;
        p << vop1(kVMov, 1, c(0)) << mimg(kImageLoad, 8, 0, 16) << kWaitVm;
        p << vop2(kVAnd, 9, kLit, 8) << 0x7FFFFFFFu                       // v9 = texel & 0x7FFFFFFF
          << vop2(kVAnd, 10, c(15), 8) << vop2(kVOr, 10, kLit, 10) << 0x80u // v10 = (texel & 15) | 0x80
          << mimg(kImageStore, 10, 0, 24) << vop2(kVLshl, 11, c(2), 0)      // v11 = 4x
          << mubufStore(9, 11, 32) << kEndpgm;
        return p.w;
    }

    std::vector<sh::UsedResourceEntry> maskUsed()
    {
        return {usedEntry(0, 0, 0, 8), usedEntry(3, 0, 1, 8), usedEntry(3, 0, 2, 4)};
    }

    sh::NativeProgram maskNative()
    {
        sh::NativeProgram p{};
        p.stage = sh::HwStage::cs;
        p.wave32 = true;
        p.threadgroup_size = {kTexels, 1, 1};
        p.compute_pgm_rsrc2 = 2u << 1;
        p.root_layout = computeLayout();
        p.used_resources = maskUsed();
        p.code = maskProgram();
        return p;
    }

    // Graphics root parameters: 0 the root SRV with the vertex positions, 1 four root constants (the colour), 2 the
    // table: slot 0 the R8_UINT SRV, slot 1 the R16_UINT UAV the mesh shader writes, slot 2 the R8_UINT UAV the pixel
    // shader writes.
    constexpr uint32_t kRootVertices = 0, kRootColour = 1, kRootTable = 2;

    // The mesh test's full-screen triangle (merged-stage user data from s8: s[8:9] the root SRV, s[10:13] the colour,
    // s14 the table); lanes 0..3 first load SRV texel x and store it | 0xA500 to the R16_UINT UAV.
    std::vector<uint32_t> meshProgram()
    {
        Code p;
        p << 0xBE900308u << 0x8811FF09u << 0x00010000u << 0xBE9203C1u << 0xBE9303FFu << 0x11014FACu; // V# s[16:19]
        p << 0x36000AFFu << 0x0000007Fu; // v0 = v5 & 127: the lane
        p << smem(kSLoadX8, 40, 14, 0x00) << smem(kSLoadX8, 48, 14, 0x20) << kWaitLgkm << kSaveExec
          << 0x7DA80084u                 // v_cmpx_gt_u32 4, v0
          << 0xBF880009u                 // s_cbranch_execz over the 9 dwords below
          << vop1(kVMov, 20, vgpr(0)) << vop1(kVMov, 21, c(0)) << mimg(kImageLoad, 22, 20, 40) << kWaitVm
          << vop2(kVOr, 22, kLit, 22) << 0xA500u << mimg(kImageStore, 22, 20, 48) << kRestoreExec;
        p << 0x34020084u << 0x4A0202FFu << 0x00020000u; // v1 = (v0 << 4) + 0x20000
        p << kSaveExec << 0x7DA80083u << 0xBF880003u << 0xE0381000u << 0x80040401u << kWaitVm << kRestoreExec;
        p << vop1(kVMov, 8, 10) << vop1(kVMov, 9, 11) << vop1(kVMov, 10, 12) << vop1(kVMov, 11, 13);
        p << 0xBEFC03FFu << 0x00001003u << 0xBF900009u << 0xBF8C0000u << 0xBF8A0000u; // GS_ALLOC_REQ, barrier
        p << kSaveExec << 0x7DA40080u << 0xBF880004u << vop1(kVMov, 2, kLit) << 0x00200400u << 0xF8000941u
          << 0x00000002u << kRestoreExec;                                              // lane 0: exp prim
        p << kSaveExec << 0x7DA80083u << 0xBF880004u << 0xF80008CFu << 0x07060504u << 0xF800020Fu << 0x0B0A0908u
          << kRestoreExec << kEndpgm;                                                  // lanes 0..2: pos0, param0
        return p.w;
    }

    std::vector<sh::RootLayoutEntry> meshLayout()
    {
        std::vector<sh::RootLayoutEntry> l(2);
        l[0].root_type = sh::root_entry::descriptor;
        l[0].first_user_data_dword = 0;
        l[0].user_sgprs = 2;
        l[0].root_slot = kRootVertices;
        l[1].root_type = sh::root_entry::constants;
        l[1].first_user_data_dword = 2;
        l[1].user_sgprs = 4;
        l[1].root_slot = kRootColour;
        l.push_back(tableEntry(6, kRootTable));
        return l;
    }

    std::vector<sh::UsedResourceEntry> meshUsed()
    {
        sh::UsedResourceEntry vertices{};
        vertices.resource_type = 0;
        vertices.root_type = static_cast<uint8_t>(sh::root_entry::descriptor);
        vertices.root_slot = kRootVertices;
        return {vertices, usedEntry(0, 6, 0, 8), usedEntry(3, 6, 1, 8)};
    }

    // Every pixel stores SRV texels 0..3 ^ 0x0F to the R8_UINT UAV (table at user data 0), then exports attr0 as the
    // mesh test's pixel shader does.
    std::vector<uint32_t> pixelProgram()
    {
        Code p;
        p << smem(kSLoadX8, 16, 0, 0x00) << smem(kSLoadX8, 24, 0, 0x40) << kWaitLgkm << vop1(kVMov, 21, c(0));
        for (uint32_t x = 0; x < kTexels; ++x)
        {
            p << vop1(kVMov, 20, c(x)) << mimg(kImageLoad, 22, 20, 16) << kWaitVm << vop2(kVXor, 22, c(15), 22)
              << mimg(kImageStore, 22, 20, 24);
        }
        p << 0xC8100000u << 0xC8110001u << 0xC8140100u << 0xC8150101u << 0xC8180200u << 0xC8190201u << 0xC81C0300u
          << 0xC81D0301u                         // v_interp_p1/p2_f32 v[4:7], attr0
          << 0x5E080B04u << 0x5E0A0F06u          // v_cvt_pkrtz_f16_f32 v4, v4, v5; v5, v6, v7
          << 0xF8001C0Fu << 0x00000504u << kEndpgm; // exp mrt0 compr vm done
        return p.w;
    }

    template <class I>
    ame::xbox::Guid iidOf()
    {
        ame::xbox::Guid g{};
        std::memcpy(&g, I::kIid, 16);
        return g;
    }

    template <class Fn>
    Fn vtableFn(void* obj, uint32_t slot)
    {
        auto** vtbl = *reinterpret_cast<void***>(obj);
        return reinterpret_cast<Fn>(vtbl[slot]);
    }

    // The variants the runtime can build validate, with u32 and with i32 bindings.
    void checkTranslations()
    {
        const sh::TargetFeatures f = d3d::shaderFeaturesFor(d3d::ShaderTargetFacts::nvidia());
        for (const sh::ImageClasses classes : {sh::ImageClasses{}, sh::ImageClasses{~uint64_t{0}, 0u},
                                               sh::ImageClasses{0u, ~uint64_t{0}}})
        {
            std::string err;
            const auto cs = sh::compileXboxCompute(computeNative(), &err, f, classes);
            if (!cs)
            {
                std::fprintf(stderr, "[FAIL] compute (u32 %llx, i32 %llx): %s\n",
                             static_cast<unsigned long long>(classes.u32),
                             static_cast<unsigned long long>(classes.i32), err.c_str());
                ++g_failures;
                continue;
            }
            CHECK(sh::imageClassBindings(cs->plan) != 0u);
            if (const auto log = sh::validateSpirv(cs->spirv.words, "vulkan1.3"))
            {
                std::fprintf(stderr, "[FAIL] compute (u32 %llx, i32 %llx): spirv-val:\n%s\n",
                             static_cast<unsigned long long>(classes.u32),
                             static_cast<unsigned long long>(classes.i32), log->c_str());
                ++g_failures;
            }
        }

        // Inference: the mask program's images are declared u32; the float override validates too.
        std::string err;
        const auto mask = sh::compileXboxCompute(maskNative(), &err, f);
        sh::ImageClasses to_float{};
        to_float.f32 = ~uint64_t{0};
        const auto mask_fp = sh::compileXboxCompute(maskNative(), &err, f, to_float);
        const auto cs = sh::compileXboxCompute(computeNative(), &err, f);
        CHECK(mask.has_value() && mask_fp.has_value() && cs.has_value());
        if (!mask || !mask_fp || !cs)
        {
            return;
        }
        const uint64_t candidates = sh::imageClassBindings(mask->plan);
        CHECK(std::popcount(candidates) == 2);
        for (const auto& b : mask->plan.bindings)
        {
            if (b.binding < 64u && ((candidates >> b.binding) & 1u) != 0u)
            {
                CHECK(b.stype == sh::SampledType::u32);
            }
        }
        for (const auto& b : mask_fp->plan.bindings)
        {
            CHECK(b.stype == sh::SampledType::f32 || !sh::isImageKind(b.kind));
        }
        CHECK(!sh::validateSpirv(mask->spirv.words, "vulkan1.3").has_value());
        CHECK(!sh::validateSpirv(mask_fp->spirv.words, "vulkan1.3").has_value());
        // The compute program: the SRV it copies to a buffer stays float (data stored to memory is not followed).
        uint32_t float_images = 0;
        for (const auto& b : cs->plan.bindings)
        {
            float_images += sh::isImageKind(b.kind) && b.stype == sh::SampledType::f32 ? 1u : 0u;
        }
        CHECK(float_images == 1u);
    }

    using Hr = ame::xbox::Hresult;
    using Guid = ame::xbox::Guid;
    using FnCreateQueue = Hr(AME_WINABI*)(void*, const d3d::CommandQueueDesc*, const Guid*, void**);
    using FnCreateAlloc = Hr(AME_WINABI*)(void*, uint32_t, const Guid*, void**);
    using FnCreateList = Hr(AME_WINABI*)(void*, uint32_t, uint32_t, void*, void*, const Guid*, void**);
    using FnCreateHeap = Hr(AME_WINABI*)(void*, const d3d::DescriptorHeapDesc*, const Guid*, void**);
    using FnIncrement = uint32_t(AME_WINABI*)(void*, uint32_t);
    using FnCreateCommitted = Hr(AME_WINABI*)(void*, const d3d::HeapProperties*, uint32_t, const d3d::ResourceDesc*,
                                              uint32_t, const void*, const Guid*, void**);
    using FnCreateRtv = void(AME_WINABI*)(void*, void*, const void*, d3d::CpuDescriptorHandle);
    using FnCreateSrv = void(AME_WINABI*)(void*, void*, const d3d::ShaderResourceViewDesc*, d3d::CpuDescriptorHandle);
    using FnCreateUav =
        void(AME_WINABI*)(void*, void*, void*, const d3d::UnorderedAccessViewDesc*, d3d::CpuDescriptorHandle);
    using FnCreateDsv = void(AME_WINABI*)(void*, void*, const d3d::DepthStencilViewDesc*, d3d::CpuDescriptorHandle);
    using FnClearDsv = void(AME_WINABI*)(void*, d3d::CpuDescriptorHandle, uint32_t, float, uint8_t, uint32_t,
                                         const d3d::Rect*);
    using FnCreateComputePso = Hr(AME_WINABI*)(void*, const d3d::ComputePipelineStateDesc*, const Guid*, void**);
    using FnCreatePsoStream = Hr(AME_WINABI*)(void*, const d3d::PipelineStateStreamDesc*, const Guid*, void**);
    using FnCreateFence = Hr(AME_WINABI*)(void*, uint64_t, uint32_t, const Guid*, void**);
    using FnHeapCpu = d3d::CpuDescriptorHandle(AME_WINABI*)(void*);
    using FnHeapGpu = d3d::GpuDescriptorHandle(AME_WINABI*)(void*);
    using FnMap = Hr(AME_WINABI*)(void*, uint32_t, const void*, void**);
    using FnUnmap = void(AME_WINABI*)(void*, uint32_t, const void*);
    using FnGpuVa = uint64_t(AME_WINABI*)(void*);
    using FnClose = Hr(AME_WINABI*)(void*);
    using FnResetList = Hr(AME_WINABI*)(void*, void*, void*);
    using FnResetAlloc = Hr(AME_WINABI*)(void*);
    using FnSetPso = void(AME_WINABI*)(void*, void*);
    using FnSetHeaps = void(AME_WINABI*)(void*, uint32_t, void* const*);
    using FnSetRootTable = void(AME_WINABI*)(void*, uint32_t, d3d::GpuDescriptorHandle);
    using FnSetRootVa = void(AME_WINABI*)(void*, uint32_t, uint64_t);
    using FnSetRootConsts = void(AME_WINABI*)(void*, uint32_t, uint32_t, const void*, uint32_t);
    using FnDispatch = void(AME_WINABI*)(void*, uint32_t, uint32_t, uint32_t);
    using FnSetRts = void(AME_WINABI*)(void*, uint32_t, const d3d::CpuDescriptorHandle*, uint32_t,
                                       const d3d::CpuDescriptorHandle*);
    using FnSetVp = void(AME_WINABI*)(void*, uint32_t, const d3d::Viewport*);
    using FnSetSc = void(AME_WINABI*)(void*, uint32_t, const d3d::Rect*);
    using FnBarrier = void(AME_WINABI*)(void*, uint32_t, const d3d::ResourceBarrier*);
    using FnCopyTex = void(AME_WINABI*)(void*, const d3d::TextureCopyLocation*, uint32_t, uint32_t, uint32_t,
                                        const d3d::TextureCopyLocation*, const d3d::Box*);
    using FnExec = void(AME_WINABI*)(void*, uint32_t, void* const*);
    using FnSignal = Hr(AME_WINABI*)(void*, void*, uint64_t);
    using FnFenceCompleted = uint64_t(AME_WINABI*)(void*);

    struct MeshPsoStream
    {
        uint32_t ms_type, pad1;
        const void* ms;
        uint64_t ms_size;
        uint32_t ps_type, pad2;
        const void* ps;
        uint64_t ps_size;
        uint32_t raster_type;
        d3d::RasterizerDesc raster;
        uint32_t ds_type;
        d3d::DepthStencilDesc1 ds;
        uint32_t pad3;
        uint32_t rt_type;
        d3d::RtFormatArray rt;
        uint32_t dsv_type, dsv_format;
        uint32_t sample_type;
        d3d::SampleDesc sample;
        uint32_t pad4;
    };

    class Runner
    {
    public:
        explicit Runner(d3d::Device* dev) : dev_(dev) {}

        bool run()
        {
            REQUIRE(setUp());
            REQUIRE(runCompute());
            REQUIRE(runInference());
            REQUIRE(runBounds());
            REQUIRE(runHeap());
            if (!dev_->vk->meshShaders())
            {
                std::printf("  graphics: skipped without VK_EXT_mesh_shader\n");
                return true;
            }
            return runGraphics();
        }

    private:
        d3d::Device* dev_;
        void* queue_{nullptr};
        void* alloc_{nullptr};
        void* list_{nullptr};
        void* fence_{nullptr};
        void* heap_{nullptr};
        void* rtv_heap_{nullptr};
        uint64_t fence_value_{0};
        uint32_t inc_{0};
        d3d::CpuDescriptorHandle cpu_{};
        d3d::GpuDescriptorHandle gpu_{};

        void* createBuffer(uint32_t bytes, uint32_t heap_type, uint32_t flags = 0)
        {
            d3d::HeapProperties hp{heap_type, 0, 0, 1, 1};
            d3d::ResourceDesc rd{};
            rd.dimension = d3d::kResourceDimensionBuffer;
            rd.width = bytes;
            rd.height = 1;
            rd.depth_or_array_size = 1;
            rd.mip_levels = 1;
            rd.sample = {1, 0};
            rd.layout = 1;
            rd.flags = flags;
            void* res = nullptr;
            const auto iid = iidOf<slots::ID3D12Resource>();
            CHECK(vtableFn<FnCreateCommitted>(dev_, slots::ID3D12Device::CreateCommittedResource)(
                      dev_, &hp, 0, &rd, 0, nullptr, &iid, &res) == ame::xbox::kHrOk &&
                  res != nullptr);
            return res;
        }

        void* createTexture(uint32_t width, uint32_t height, uint32_t format, uint32_t flags)
        {
            d3d::HeapProperties hp{1u /* DEFAULT */, 0, 0, 1, 1};
            d3d::ResourceDesc rd{};
            rd.dimension = d3d::kResourceDimensionTexture2D;
            rd.width = width;
            rd.height = height;
            rd.depth_or_array_size = 1;
            rd.mip_levels = 1;
            rd.format = format;
            rd.sample = {1, 0};
            rd.flags = flags;
            void* res = nullptr;
            const auto iid = iidOf<slots::ID3D12Resource>();
            CHECK(vtableFn<FnCreateCommitted>(dev_, slots::ID3D12Device::CreateCommittedResource)(
                      dev_, &hp, 0, &rd, 0, nullptr, &iid, &res) == ame::xbox::kHrOk &&
                  res != nullptr);
            return res;
        }

        d3d::CpuDescriptorHandle slot(uint32_t i) const { return {cpu_.ptr + uint64_t{i} * inc_}; }

        void textureUav(void* tex, uint32_t format, uint32_t at)
        {
            d3d::UnorderedAccessViewDesc ud{};
            ud.format = format;
            ud.view_dimension = 4u; // TEXTURE2D
            vtableFn<FnCreateUav>(dev_, slots::ID3D12Device::CreateUnorderedAccessView)(dev_, tex, nullptr, &ud,
                                                                                       slot(at));
        }

        void textureSrv(void* tex, uint32_t format, uint32_t at)
        {
            d3d::ShaderResourceViewDesc sd{};
            sd.format = format;
            sd.view_dimension = 4u; // TEXTURE2D
            sd.shader_4_component_mapping = 0x1688u;
            sd.raw[1] = 1u; // MipLevels
            vtableFn<FnCreateSrv>(dev_, slots::ID3D12Device::CreateShaderResourceView)(dev_, tex, &sd, slot(at));
        }

        void copy(void* tex, void* buf, uint32_t format, bool to_texture)
        {
            d3d::TextureCopyLocation b{};
            b.resource = reinterpret_cast<uint64_t>(buf);
            b.type = d3d::kTextureCopyPlacedFootprint;
            b.placed_footprint.footprint = {format, kTexels, 1u, 1u, kPitch};
            d3d::TextureCopyLocation t{};
            t.resource = reinterpret_cast<uint64_t>(tex);
            t.type = d3d::kTextureCopySubresourceIndex;
            vtableFn<FnCopyTex>(list_, slots::ID3D12GraphicsCommandList::CopyTextureRegion)(
                list_, to_texture ? &t : &b, 0, 0, 0, to_texture ? &b : &t, nullptr);
        }

        void uavBarrier()
        {
            d3d::ResourceBarrier bar{};
            bar.type = 2u; // UAV
            vtableFn<FnBarrier>(list_, slots::ID3D12GraphicsCommandList::ResourceBarrier)(list_, 1, &bar);
        }

        // Runs the recorded list and waits for it; `exec_ms` gets how long ExecuteCommandLists took.
        bool submit(double* exec_ms = nullptr)
        {
            REQUIRE(vtableFn<FnClose>(list_, slots::ID3D12GraphicsCommandList::Close)(list_) == ame::xbox::kHrOk);
            void* lists[1] = {list_};
            const auto t0 = std::chrono::steady_clock::now();
            vtableFn<FnExec>(queue_, slots::ID3D12CommandQueue::ExecuteCommandLists)(queue_, 1, lists);
            if (exec_ms)
            {
                *exec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                after_exec_ = d3d::variantCompileCounts();
            }
            ++fence_value_;
            REQUIRE(vtableFn<FnSignal>(queue_, slots::ID3D12CommandQueue::Signal)(queue_, fence_, fence_value_) ==
                    ame::xbox::kHrOk);
            while (vtableFn<FnFenceCompleted>(fence_, slots::ID3D12Fence::GetCompletedValue)(fence_) <
                       fence_value_ &&
                   !dev_->vk->deviceLost())
            {
            }
            REQUIRE(!dev_->vk->deviceLost());
            REQUIRE(vtableFn<FnResetAlloc>(alloc_, slots::ID3D12CommandAllocator::Reset)(alloc_) ==
                    ame::xbox::kHrOk);
            REQUIRE(vtableFn<FnResetList>(list_, slots::ID3D12GraphicsCommandList::Reset)(list_, alloc_, nullptr) ==
                    ame::xbox::kHrOk);
            return true;
        }

        // Texels 0..3 of a row read back to `buf`, as bytes_per_texel-byte little-endian values.
        std::array<uint32_t, kTexels> readRow(void* buf, uint32_t bytes_per_texel)
        {
            std::array<uint32_t, kTexels> out{};
            uint8_t* p = nullptr;
            CHECK(vtableFn<FnMap>(buf, slots::ID3D12Resource::Map)(buf, 0, nullptr, reinterpret_cast<void**>(&p)) ==
                  ame::xbox::kHrOk);
            if (p)
            {
                for (uint32_t x = 0; x < kTexels; ++x)
                {
                    std::memcpy(&out[x], p + x * bytes_per_texel, bytes_per_texel);
                }
                vtableFn<FnUnmap>(buf, slots::ID3D12Resource::Unmap)(buf, 0, nullptr);
            }
            return out;
        }

        void expectRow(const char* what, const std::array<uint32_t, kTexels>& got,
                       const std::array<uint32_t, kTexels>& want)
        {
            std::printf("  %-34s %04X %04X %04X %04X\n", what, got[0], got[1], got[2], got[3]);
            if (got != want)
            {
                std::fprintf(stderr, "[FAIL] %s: want %04X %04X %04X %04X\n", what, want[0], want[1], want[2],
                             want[3]);
                ++g_failures;
            }
        }

        bool setUp()
        {
            const auto iid_q = iidOf<slots::ID3D12CommandQueue>();
            const auto iid_a = iidOf<slots::ID3D12CommandAllocator>();
            const auto iid_l = iidOf<slots::ID3D12GraphicsCommandList6>();
            const auto iid_f = iidOf<slots::ID3D12Fence>();
            const auto iid_h = iidOf<slots::ID3D12DescriptorHeap>();
            const d3d::CommandQueueDesc qd{d3d::kCommandListTypeDirect, 0, 0, 0};
            REQUIRE(vtableFn<FnCreateQueue>(dev_, slots::ID3D12Device::CreateCommandQueue)(dev_, &qd, &iid_q,
                                                                                           &queue_) ==
                    ame::xbox::kHrOk);
            REQUIRE(vtableFn<FnCreateAlloc>(dev_, slots::ID3D12Device::CreateCommandAllocator)(
                        dev_, d3d::kCommandListTypeDirect, &iid_a, &alloc_) == ame::xbox::kHrOk);
            REQUIRE(vtableFn<FnCreateList>(dev_, slots::ID3D12Device::CreateCommandList)(
                        dev_, 0, d3d::kCommandListTypeDirect, alloc_, nullptr, &iid_l, &list_) == ame::xbox::kHrOk);
            REQUIRE(vtableFn<FnCreateFence>(dev_, slots::ID3D12Device::CreateFence)(dev_, 0, 0, &iid_f, &fence_) ==
                    ame::xbox::kHrOk);
            const d3d::DescriptorHeapDesc hd{d3d::kDescriptorHeapTypeCbvSrvUav, 64u, 1u /* SHADER_VISIBLE */, 0u};
            REQUIRE(vtableFn<FnCreateHeap>(dev_, slots::ID3D12Device::CreateDescriptorHeap)(dev_, &hd, &iid_h,
                                                                                            &heap_) ==
                    ame::xbox::kHrOk);
            const d3d::DescriptorHeapDesc rd{d3d::kDescriptorHeapTypeRtv, 1u, 0u, 0u};
            REQUIRE(vtableFn<FnCreateHeap>(dev_, slots::ID3D12Device::CreateDescriptorHeap)(dev_, &rd, &iid_h,
                                                                                            &rtv_heap_) ==
                    ame::xbox::kHrOk);
            inc_ = vtableFn<FnIncrement>(dev_, slots::ID3D12Device::GetDescriptorHandleIncrementSize)(
                dev_, d3d::kDescriptorHeapTypeCbvSrvUav);
            cpu_ = vtableFn<FnHeapCpu>(heap_, slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart)(heap_);
            gpu_ = vtableFn<FnHeapGpu>(heap_, slots::ID3D12DescriptorHeap::GetGPUDescriptorHandleForHeapStart)(heap_);
            return true;
        }

        // The R8_UINT SRV texture, holding kSrvTexels (uploaded through CopyTextureRegion).
        void* srv_tex_{nullptr};
        d3d::CompileCounts after_exec_{}; // variant compile counts right after submit()'s ExecuteCommandLists

        // A texture holding `texels`, its upload recorded on the list.
        void* uploadTexture(uint32_t format, const std::array<uint8_t, kTexels>& texels)
        {
            void* tex = createTexture(kTexels, 1, format, 0);
            void* upload = createBuffer(kPitch, 2u /* UPLOAD */);
            uint8_t* p = nullptr;
            if (!tex || !upload ||
                vtableFn<FnMap>(upload, slots::ID3D12Resource::Map)(upload, 0, nullptr,
                                                                    reinterpret_cast<void**>(&p)) != ame::xbox::kHrOk)
            {
                CHECK(!"texture upload");
                return nullptr;
            }
            std::memcpy(p, texels.data(), kTexels);
            vtableFn<FnUnmap>(upload, slots::ID3D12Resource::Unmap)(upload, 0, nullptr);
            copy(tex, upload, format, true);
            return tex;
        }

        void rawBufferUav(void* buf, uint32_t at)
        {
            d3d::UnorderedAccessViewDesc ud{};
            ud.format = 39u;        // R32_TYPELESS
            ud.view_dimension = 1u; // BUFFER
            ud.buffer.num_elements = 64u;
            ud.buffer.flags = d3d::kBufferViewFlagRaw;
            vtableFn<FnCreateUav>(dev_, slots::ID3D12Device::CreateUnorderedAccessView)(dev_, buf, nullptr, &ud,
                                                                                       slot(at));
        }

        void* createMaskPso(const std::vector<uint8_t>& dxbc)
        {
            void* pso = nullptr;
            d3d::ComputePipelineStateDesc cd{};
            cd.cs.bytecode = reinterpret_cast<uint64_t>(dxbc.data());
            cd.cs.length = dxbc.size();
            const auto iid_p = iidOf<slots::ID3D12PipelineState>();
            CHECK(vtableFn<FnCreateComputePso>(dev_, slots::ID3D12Device::CreateComputePipelineState)(
                      dev_, &cd, &iid_p, &pso) == ame::xbox::kHrOk &&
                  pso != nullptr);
            return pso;
        }

        // Dispatches the mask program over `table` and checks the buffer and R8_UINT UAV it writes.
        bool runMask(void* pso, uint32_t table, void* uav, void* uav_readback, void* out, const char* what,
                     const std::array<uint32_t, kTexels>& want_out, const std::array<uint32_t, kTexels>& want_uav,
                     double* exec_ms)
        {
            void* heaps[1] = {heap_};
            vtableFn<FnSetHeaps>(list_, slots::ID3D12GraphicsCommandList::SetDescriptorHeaps)(list_, 1, heaps);
            vtableFn<FnSetPso>(list_, slots::ID3D12GraphicsCommandList::SetPipelineState)(list_, pso);
            vtableFn<FnSetRootTable>(list_, slots::ID3D12GraphicsCommandList::SetComputeRootDescriptorTable)(
                list_, 0, d3d::GpuDescriptorHandle{gpu_.ptr + uint64_t{table} * inc_});
            vtableFn<FnDispatch>(list_, slots::ID3D12GraphicsCommandList::Dispatch)(list_, 1, 1, 1);
            uavBarrier();
            copy(uav, uav_readback, kR8Uint, false);
            REQUIRE(submit(exec_ms));
            const std::string name(what);
            expectRow((name + " buffer").c_str(), readRow(out, 4), want_out);
            expectRow((name + " UAV").c_str(), readRow(uav_readback, 1), want_uav);
            return true;
        }

        bool runInference()
        {
            constexpr std::array<uint8_t, kTexels> kUnormTexels = {0, 255, 255, 0}; // exact as floats
            void* unorm_tex = uploadTexture(kR8Unorm, kUnormTexels);
            REQUIRE(unorm_tex && submit());
            std::array<void*, 2> uavs{};
            std::array<void*, 2> readbacks{};
            std::array<void*, 2> outs{};
            for (uint32_t i = 0; i < 2; ++i)
            {
                uavs[i] = createTexture(kTexels, 1, kR8Uint, d3d::kResourceFlagAllowUnorderedAccess);
                readbacks[i] = createBuffer(kPitch, 3u /* READBACK */);
                outs[i] = createBuffer(256, 2u /* UPLOAD */, d3d::kResourceFlagAllowUnorderedAccess);
                REQUIRE(uavs[i] && readbacks[i] && outs[i]);
            }
            textureSrv(srv_tex_, kR8Uint, kMaskUintTable + 0);
            textureUav(uavs[0], kR8Uint, kMaskUintTable + 1);
            rawBufferUav(outs[0], kMaskUintTable + 2);
            textureSrv(unorm_tex, kR8Unorm, kMaskUnormTable + 0);
            textureUav(uavs[1], kR8Uint, kMaskUnormTable + 1);
            rawBufferUav(outs[1], kMaskUnormTable + 2);

            const auto dxbc = ame::test::buildComputeDxbc(maskProgram(), computeLayout(), 2u, kTexels, maskUsed());
            void* pso = createMaskPso(dxbc);
            REQUIRE(pso);
            const d3d::CompileCounts before = d3d::variantCompileCounts();

            // R8_UINT images, as declared: no variant.
            std::array<uint32_t, kTexels> want_out{};
            std::array<uint32_t, kTexels> want_uav{};
            for (uint32_t x = 0; x < kTexels; ++x)
            {
                want_out[x] = kSrvTexels[x];
                want_uav[x] = (kSrvTexels[x] & 15u) | 0x80u;
            }
            double exec_ms = 0.0;
            REQUIRE(runMask(pso, kMaskUintTable, uavs[0], readbacks[0], outs[0], "CS mask R8_UINT SRV", want_out,
                            want_uav, &exec_ms));
            const d3d::CompileCounts uint_done = d3d::variantCompileCounts();
            std::printf("  inferred u32: %llu variant(s) requested\n",
                        static_cast<unsigned long long>(uint_done.requested - before.requested));
            CHECK(uint_done.requested == before.requested);

            // An R8_UNORM SRV: the float variant, built while the queue waits instead of ExecuteCommandLists.
            for (uint32_t x = 0; x < kTexels; ++x)
            {
                want_out[x] = kUnormTexels[x] != 0u ? 0x3F800000u : 0u;
                want_uav[x] = (want_out[x] & 15u) | 0x80u;
            }
            REQUIRE(runMask(pso, kMaskUnormTable, uavs[1], readbacks[1], outs[1], "CS mask R8_UNORM SRV", want_out,
                            want_uav, &exec_ms));
            std::printf("  float variant: ExecuteCommandLists took %.1f ms, %llu variant(s) requested, %llu pending "
                        "after it\n",
                        exec_ms, static_cast<unsigned long long>(after_exec_.requested - uint_done.requested),
                        static_cast<unsigned long long>(after_exec_.requested - after_exec_.finished));
            CHECK(after_exec_.requested == uint_done.requested + 1u);
            CHECK(after_exec_.requested > after_exec_.finished);
            CHECK(exec_ms < static_cast<double>(kVariantDelayMs));

            // A second PSO of the program, with the index of needed variants read back from the translation store.
            {
                std::lock_guard lock(dev_->image_variant_mutex);
                dev_->image_variants.clear();
            }
            const d3d::CompileCounts before_second = d3d::variantCompileCounts();
            void* pso2 = createMaskPso(dxbc);
            REQUIRE(pso2);
            const d3d::CompileCounts created = d3d::variantCompileCounts();
            std::printf("  second PSO: %llu variant(s) started at creation\n",
                        static_cast<unsigned long long>(created.requested - before_second.requested));
            CHECK(created.requested == before_second.requested + 1u);
            REQUIRE(runMask(pso2, kMaskUnormTable, uavs[1], readbacks[1], outs[1], "CS mask R8_UNORM SRV, 2nd PSO",
                            want_out, want_uav, &exec_ms));
            CHECK(d3d::variantCompileCounts().requested == created.requested);
            return true;
        }

        // The heap program reading an R8_UINT and then an R8_UNORM SRV: each read keeps its slot's class.
        bool runHeap()
        {
            constexpr uint32_t kSrvUint = kHeapSlots, kSrvUnorm = kHeapSlots + 1, kUavU8 = kHeapSlots + 2,
                               kUavS16 = kHeapSlots + 3, kOutUint = kHeapSlots + 4, kOutUnorm = kHeapSlots + 5;
            constexpr std::array<uint8_t, kTexels> kUnormTexels = {0, 255, 255, 0};
            void* unorm_tex = uploadTexture(kR8Unorm, kUnormTexels);
            void* u8 = createTexture(kTexels, 1, kR8Uint, d3d::kResourceFlagAllowUnorderedAccess);
            void* s16 = createTexture(kTexels, 1, kR16Sint, d3d::kResourceFlagAllowUnorderedAccess);
            void* u8_readback = createBuffer(kPitch, 3u /* READBACK */);
            void* s16_readback = createBuffer(kPitch, 3u /* READBACK */);
            void* out_uint = createBuffer(256, 2u /* UPLOAD */, d3d::kResourceFlagAllowUnorderedAccess);
            void* out_unorm = createBuffer(256, 2u /* UPLOAD */, d3d::kResourceFlagAllowUnorderedAccess);
            REQUIRE(unorm_tex && u8 && s16 && u8_readback && s16_readback && out_uint && out_unorm && submit());
            textureSrv(srv_tex_, kR8Uint, kSrvUint);
            textureSrv(unorm_tex, kR8Unorm, kSrvUnorm);
            textureUav(u8, kR8Uint, kUavU8);
            textureUav(s16, kR16Sint, kUavS16);
            rawBufferUav(out_uint, kOutUint);
            rawBufferUav(out_unorm, kOutUnorm);

            const auto dxbc = ame::test::buildComputeDxbc(heapProgram(), heapLayout(), 8u, kTexels);
            void* pso = createMaskPso(dxbc);
            REQUIRE(pso);
            void* heaps[1] = {heap_};
            vtableFn<FnSetHeaps>(list_, slots::ID3D12GraphicsCommandList::SetDescriptorHeaps)(list_, 1, heaps);
            vtableFn<FnSetPso>(list_, slots::ID3D12GraphicsCommandList::SetPipelineState)(list_, pso);
            for (const uint32_t srv : {kSrvUint, kSrvUnorm})
            {
                const std::array<uint32_t, 4> consts = {srv, kUavU8, srv == kSrvUint ? kOutUint : kOutUnorm, kUavS16};
                vtableFn<FnSetRootConsts>(list_, slots::ID3D12GraphicsCommandList::SetComputeRoot32BitConstants)(
                    list_, 0, 4, consts.data(), 0);
                vtableFn<FnDispatch>(list_, slots::ID3D12GraphicsCommandList::Dispatch)(list_, 1, 1, 1);
                uavBarrier();
            }
            copy(u8, u8_readback, kR8Uint, false);
            copy(s16, s16_readback, kR16Sint, false);
            REQUIRE(submit());

            expectRow("heap image_load R8_UINT SRV", readRow(out_uint, 4),
                      {kSrvTexels[0], kSrvTexels[1], kSrvTexels[2], kSrvTexels[3]});
            expectRow("heap image_load R8_UNORM SRV", readRow(out_unorm, 4), {0u, 0x3F800000u, 0x3F800000u, 0u});
            expectRow("heap image_store R8_UINT", readRow(u8_readback, 1), {1, 2, 4, 8});
            expectRow("heap image_store R16_SINT", readRow(s16_readback, 2), {0xFC18, 0xF830, 0xF060, 0xE0C0});
            return runHeapDepthStencil();
        }

        // Depth and stencil SRVs of a cleared D32_S8 target through the heap, as the tiled lighting reads the main
        // depth target's stencil.
        bool runHeapDepthStencil()
        {
            constexpr uint32_t kR32G8X24Typeless = 19, kD32S8 = 20, kR32X8X24 = 21, kX32G8X24Uint = 22;
            constexpr uint32_t kStencilSrv = kHeapSlots + 6, kDepthSrv = kHeapSlots + 7, kStencilOut = kHeapSlots + 8,
                               kDepthOut = kHeapSlots + 9;
            constexpr uint8_t kStencil = 0x5A;
            constexpr float kDepth = 0.25f;
            void* ds = createTexture(kTexels, 1, kR32G8X24Typeless, d3d::kResourceFlagAllowDepthStencil);
            void* stencil_out = createBuffer(256, 2u /* UPLOAD */, d3d::kResourceFlagAllowUnorderedAccess);
            void* depth_out = createBuffer(256, 2u /* UPLOAD */, d3d::kResourceFlagAllowUnorderedAccess);
            void* dsv_heap = nullptr;
            const auto iid_h = iidOf<slots::ID3D12DescriptorHeap>();
            const d3d::DescriptorHeapDesc dd{d3d::kDescriptorHeapTypeDsv, 1u, 0u, 0u};
            REQUIRE(ds && stencil_out && depth_out &&
                    vtableFn<FnCreateHeap>(dev_, slots::ID3D12Device::CreateDescriptorHeap)(dev_, &dd, &iid_h,
                                                                                            &dsv_heap) ==
                        ame::xbox::kHrOk);
            const d3d::CpuDescriptorHandle dsv =
                vtableFn<FnHeapCpu>(dsv_heap, slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart)(
                    dsv_heap);
            d3d::DepthStencilViewDesc dsd{};
            dsd.format = kD32S8;
            dsd.view_dimension = 3u; // TEXTURE2D
            vtableFn<FnCreateDsv>(dev_, slots::ID3D12Device::CreateDepthStencilView)(dev_, ds, &dsd, dsv);
            textureSrv(ds, kX32G8X24Uint, kStencilSrv);
            textureSrv(ds, kR32X8X24, kDepthSrv);
            rawBufferUav(stencil_out, kStencilOut);
            rawBufferUav(depth_out, kDepthOut);
            void* stencil_pso = createMaskPso(ame::test::buildComputeDxbc(depthStencilProgram(0x2u), heapLayout(), 8u,
                                                                          kTexels));
            void* depth_pso = createMaskPso(ame::test::buildComputeDxbc(depthStencilProgram(0x1u), heapLayout(), 8u,
                                                                        kTexels));
            REQUIRE(stencil_pso && depth_pso);

            vtableFn<FnClearDsv>(list_, slots::ID3D12GraphicsCommandList::ClearDepthStencilView)(
                list_, dsv, d3d::kClearFlagDepth | d3d::kClearFlagStencil, kDepth, kStencil, 0, nullptr);
            d3d::ResourceBarrier to_srv{};
            to_srv.transition.resource = reinterpret_cast<uint64_t>(ds);
            to_srv.transition.subresource = 0xFFFFFFFFu;
            to_srv.transition.state_before = 0x10u; // DEPTH_WRITE
            to_srv.transition.state_after = 0x40u;  // NON_PIXEL_SHADER_RESOURCE
            vtableFn<FnBarrier>(list_, slots::ID3D12GraphicsCommandList::ResourceBarrier)(list_, 1, &to_srv);
            void* heaps[1] = {heap_};
            vtableFn<FnSetHeaps>(list_, slots::ID3D12GraphicsCommandList::SetDescriptorHeaps)(list_, 1, heaps);
            for (const auto& [pso, srv, out] : {std::tuple{stencil_pso, kStencilSrv, kStencilOut},
                                                std::tuple{depth_pso, kDepthSrv, kDepthOut}})
            {
                vtableFn<FnSetPso>(list_, slots::ID3D12GraphicsCommandList::SetPipelineState)(list_, pso);
                const std::array<uint32_t, 4> consts = {srv, out, 0u, 0u};
                vtableFn<FnSetRootConsts>(list_, slots::ID3D12GraphicsCommandList::SetComputeRoot32BitConstants)(
                    list_, 0, 4, consts.data(), 0);
                vtableFn<FnDispatch>(list_, slots::ID3D12GraphicsCommandList::Dispatch)(list_, 1, 1, 1);
            }
            REQUIRE(submit());
            expectRow("heap stencil SRV .y", readRow(stencil_out, 4), {kStencil, kStencil, kStencil, kStencil});
            const uint32_t depth_bits = std::bit_cast<uint32_t>(kDepth);
            expectRow("heap depth SRV .x", readRow(depth_out, 4), {depth_bits, depth_bits, depth_bits, depth_bits});
            return true;
        }

        // A T#'s own words bound the threads: every lane below its width stores (a fetch whose words fed only SALU
        // left the registers at 0, a width of 1, and CS_PrescalarizeLightLoop lit just the first light cluster).
        bool runBounds()
        {
            constexpr uint32_t kUav = kHeapSlots + 10, kOut = kHeapSlots + 11;
            void* uav = createTexture(kTexels, 1, kR8Uint, d3d::kResourceFlagAllowUnorderedAccess);
            void* readback = createBuffer(kPitch, 3u /* READBACK */);
            void* out = createBuffer(256, 2u /* UPLOAD */, d3d::kResourceFlagAllowUnorderedAccess);
            REQUIRE(uav && readback && out);
            textureUav(uav, kR8Uint, kUav);
            rawBufferUav(out, kOut);
            const auto dxbc = ame::test::buildComputeDxbc(boundsProgram(), computeLayout(), 2u, kTexels, boundsUsed());
            void* pso = createMaskPso(dxbc);
            REQUIRE(pso);
            void* heaps[1] = {heap_};
            vtableFn<FnSetHeaps>(list_, slots::ID3D12GraphicsCommandList::SetDescriptorHeaps)(list_, 1, heaps);
            vtableFn<FnSetPso>(list_, slots::ID3D12GraphicsCommandList::SetPipelineState)(list_, pso);
            vtableFn<FnSetRootTable>(list_, slots::ID3D12GraphicsCommandList::SetComputeRootDescriptorTable)(
                list_, 0, d3d::GpuDescriptorHandle{gpu_.ptr + uint64_t{kUav} * inc_});
            vtableFn<FnDispatch>(list_, slots::ID3D12GraphicsCommandList::Dispatch)(list_, 1, 1, 1);
            uavBarrier();
            copy(uav, readback, kR8Uint, false);
            REQUIRE(submit());
            expectRow("CS width from T# words", readRow(out, 4), {kTexels, kTexels, kTexels, kTexels});
            expectRow("CS lanes below that width", readRow(readback, 1), {0x80, 0x81, 0x82, 0x83});
            return true;
        }

        bool runCompute()
        {
            struct Target
            {
                const char* what;
                uint32_t format;
                uint32_t bytes;
                std::array<uint32_t, kTexels> want;
                void* tex{nullptr};
                void* readback{nullptr};
            };
            std::array<Target, 4> targets = {{
                {"CS image_store R8_UINT", kR8Uint, 1, {1, 2, 4, 8}},
                {"CS image_store R16_UINT", kR16Uint, 2, {0xFFFF, 0x7FFF, 0x3FFF, 0x1FFF}},
                {"CS image_store R8_SINT", kR8Sint, 1, {0xFF, 0xFE, 0xFC, 0xF8}},
                {"CS image_store R16_SINT", kR16Sint, 2,
                 {0xFC18, 0xF830, 0xF060, 0xE0C0}}, // -1000, -2000, -4000, -8000
            }};
            for (uint32_t i = 0; i < targets.size(); ++i)
            {
                auto& t = targets[i];
                t.tex = createTexture(kTexels, 1, t.format, d3d::kResourceFlagAllowUnorderedAccess);
                t.readback = createBuffer(kPitch, 3u /* READBACK */);
                REQUIRE(t.tex && t.readback);
                textureUav(t.tex, t.format, kCsTable + i);
            }
            srv_tex_ = createTexture(kTexels, 1, kR8Uint, 0);
            void* upload = createBuffer(kPitch, 2u /* UPLOAD */);
            void* out = createBuffer(256, 2u /* UPLOAD */, d3d::kResourceFlagAllowUnorderedAccess);
            REQUIRE(srv_tex_ && upload && out);
            {
                uint8_t* p = nullptr;
                REQUIRE(vtableFn<FnMap>(upload, slots::ID3D12Resource::Map)(upload, 0, nullptr,
                                                                            reinterpret_cast<void**>(&p)) ==
                        ame::xbox::kHrOk);
                std::memcpy(p, kSrvTexels.data(), kTexels);
                vtableFn<FnUnmap>(upload, slots::ID3D12Resource::Unmap)(upload, 0, nullptr);
                REQUIRE(vtableFn<FnMap>(out, slots::ID3D12Resource::Map)(out, 0, nullptr,
                                                                         reinterpret_cast<void**>(&p)) ==
                        ame::xbox::kHrOk);
                std::memset(p, 0xCD, 256);
                vtableFn<FnUnmap>(out, slots::ID3D12Resource::Unmap)(out, 0, nullptr);
            }
            textureSrv(srv_tex_, kR8Uint, kCsTable + 4);
            {
                d3d::UnorderedAccessViewDesc ud{};
                ud.format = 39u; // R32_TYPELESS
                ud.view_dimension = 1u; // BUFFER
                ud.buffer.num_elements = 64u;
                ud.buffer.flags = d3d::kBufferViewFlagRaw;
                vtableFn<FnCreateUav>(dev_, slots::ID3D12Device::CreateUnorderedAccessView)(dev_, out, nullptr, &ud,
                                                                                           slot(kCsTable + 5));
            }

            const auto dxbc = ame::test::buildComputeDxbc(computeProgram(), computeLayout(), 2u, kTexels,
                                                          computeUsed());
            void* pso = nullptr;
            d3d::ComputePipelineStateDesc cd{};
            cd.cs.bytecode = reinterpret_cast<uint64_t>(dxbc.data());
            cd.cs.length = dxbc.size();
            const auto iid_p = iidOf<slots::ID3D12PipelineState>();
            REQUIRE(vtableFn<FnCreateComputePso>(dev_, slots::ID3D12Device::CreateComputePipelineState)(
                        dev_, &cd, &iid_p, &pso) == ame::xbox::kHrOk &&
                    pso != nullptr);

            copy(srv_tex_, upload, kR8Uint, true);
            void* heaps[1] = {heap_};
            vtableFn<FnSetHeaps>(list_, slots::ID3D12GraphicsCommandList::SetDescriptorHeaps)(list_, 1, heaps);
            vtableFn<FnSetPso>(list_, slots::ID3D12GraphicsCommandList::SetPipelineState)(list_, pso);
            vtableFn<FnSetRootTable>(list_, slots::ID3D12GraphicsCommandList::SetComputeRootDescriptorTable)(
                list_, 0, d3d::GpuDescriptorHandle{gpu_.ptr + uint64_t{kCsTable} * inc_});
            vtableFn<FnDispatch>(list_, slots::ID3D12GraphicsCommandList::Dispatch)(list_, 1, 1, 1);
            uavBarrier();
            for (const auto& t : targets)
            {
                copy(t.tex, t.readback, t.format, false);
            }
            REQUIRE(submit());

            for (const auto& t : targets)
            {
                expectRow(t.what, readRow(t.readback, t.bytes), t.want);
            }
            expectRow("CS image_load R8_UINT SRV", readRow(out, 4),
                      {kSrvTexels[0], kSrvTexels[1], kSrvTexels[2], kSrvTexels[3]});
            return true;
        }

        bool runGraphics()
        {
            void* ms_out = createTexture(kTexels, 1, kR16Uint, d3d::kResourceFlagAllowUnorderedAccess);
            void* ps_out = createTexture(kTexels, 1, kR8Uint, d3d::kResourceFlagAllowUnorderedAccess);
            void* ms_readback = createBuffer(kPitch, 3u);
            void* ps_readback = createBuffer(kPitch, 3u);
            void* rt = createTexture(kRtSize, kRtSize, kR8G8B8A8Unorm, d3d::kResourceFlagAllowRenderTarget);
            void* vertices = createBuffer(256u * 1024u, 2u);
            REQUIRE(ms_out && ps_out && ms_readback && ps_readback && rt && vertices);
            textureSrv(srv_tex_, kR8Uint, kGfxTable + 0);
            textureUav(ms_out, kR16Uint, kGfxTable + 1);
            textureUav(ps_out, kR8Uint, kGfxTable + 2);
            const d3d::CpuDescriptorHandle rtv =
                vtableFn<FnHeapCpu>(rtv_heap_, slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart)(
                    rtv_heap_);
            vtableFn<FnCreateRtv>(dev_, slots::ID3D12Device::CreateRenderTargetView)(dev_, rt, nullptr, rtv);
            {
                uint8_t* p = nullptr;
                REQUIRE(vtableFn<FnMap>(vertices, slots::ID3D12Resource::Map)(vertices, 0, nullptr,
                                                                              reinterpret_cast<void**>(&p)) ==
                        ame::xbox::kHrOk);
                const float tri[3][4] = {{-1.0f, -1.0f, 0.25f, 1.0f}, {-1.0f, 3.0f, 0.25f, 1.0f},
                                         {3.0f, -1.0f, 0.25f, 1.0f}};
                std::memcpy(p + 0x20000u, tri, sizeof(tri)); // where the mesh test's mesh shader reads them
                vtableFn<FnUnmap>(vertices, slots::ID3D12Resource::Unmap)(vertices, 0, nullptr);
            }

            const auto ms = ame::test::buildMeshDxbc(meshProgram(), meshLayout(), meshUsed(), true);
            const auto ps = ame::test::buildPixelDxbc(pixelProgram(), {tableEntry(0, kRootTable)},
                                                      {usedEntry(0, 0, 0, 8), usedEntry(3, 0, 2, 8)});
            MeshPsoStream st{};
            st.ms_type = d3d::kSubobjectMs;
            st.ms = ms.data();
            st.ms_size = ms.size();
            st.ps_type = d3d::kSubobjectPs;
            st.ps = ps.data();
            st.ps_size = ps.size();
            st.raster_type = d3d::kSubobjectRasterizer;
            st.raster.fill_mode = 3u;
            st.raster.cull_mode = 1u; // NONE
            st.raster.depth_clip_enable = 1u;
            st.ds_type = d3d::kSubobjectDepthStencil1;
            st.rt_type = d3d::kSubobjectRenderTargetFormats;
            st.rt.formats[0] = kR8G8B8A8Unorm;
            st.rt.num_render_targets = 1u;
            st.dsv_type = d3d::kSubobjectDepthStencilFormat;
            st.sample_type = d3d::kSubobjectSampleDesc;
            st.sample = {1u, 0u};
            const d3d::PipelineStateStreamDesc sd{sizeof(st), &st};
            void* pso = nullptr;
            const auto iid_p = iidOf<slots::ID3D12PipelineState>();
            REQUIRE(vtableFn<FnCreatePsoStream>(dev_, slots::ID3D12Device2::CreatePipelineState)(dev_, &sd, &iid_p,
                                                                                                 &pso) ==
                        ame::xbox::kHrOk &&
                    pso != nullptr);

            const d3d::Viewport vp{0.0f, 0.0f, float(kRtSize), float(kRtSize), 0.0f, 1.0f};
            const d3d::Rect sc{0, 0, int32_t(kRtSize), int32_t(kRtSize)};
            const float colour[4] = {0.0f, 1.0f, 0.0f, 1.0f};
            void* heaps[1] = {heap_};
            vtableFn<FnSetHeaps>(list_, slots::ID3D12GraphicsCommandList::SetDescriptorHeaps)(list_, 1, heaps);
            vtableFn<FnSetRts>(list_, slots::ID3D12GraphicsCommandList::OMSetRenderTargets)(list_, 1, &rtv, 0,
                                                                                            nullptr);
            vtableFn<FnSetVp>(list_, slots::ID3D12GraphicsCommandList::RSSetViewports)(list_, 1, &vp);
            vtableFn<FnSetSc>(list_, slots::ID3D12GraphicsCommandList::RSSetScissorRects)(list_, 1, &sc);
            vtableFn<FnSetPso>(list_, slots::ID3D12GraphicsCommandList::SetPipelineState)(list_, pso);
            vtableFn<FnSetRootVa>(list_, slots::ID3D12GraphicsCommandList::SetGraphicsRootShaderResourceView)(
                list_, kRootVertices, vtableFn<FnGpuVa>(vertices, slots::ID3D12Resource::GetGPUVirtualAddress)(vertices));
            vtableFn<FnSetRootConsts>(list_, slots::ID3D12GraphicsCommandList::SetGraphicsRoot32BitConstants)(
                list_, kRootColour, 4, colour, 0);
            vtableFn<FnSetRootTable>(list_, slots::ID3D12GraphicsCommandList::SetGraphicsRootDescriptorTable)(
                list_, kRootTable, d3d::GpuDescriptorHandle{gpu_.ptr + uint64_t{kGfxTable} * inc_});
            vtableFn<FnDispatch>(list_, slots::ID3D12GraphicsCommandList6::DispatchMesh)(list_, 1, 1, 1);
            uavBarrier();
            copy(ms_out, ms_readback, kR16Uint, false);
            copy(ps_out, ps_readback, kR8Uint, false);
            REQUIRE(submit());

            std::array<uint32_t, kTexels> ms_want{};
            std::array<uint32_t, kTexels> ps_want{};
            for (uint32_t x = 0; x < kTexels; ++x)
            {
                ms_want[x] = 0xA500u | kSrvTexels[x];
                ps_want[x] = kSrvTexels[x] ^ 0x0Fu;
            }
            expectRow("MS image_load R8_UINT -> R16_UINT", readRow(ms_readback, 2), ms_want);
            expectRow("PS image_load R8_UINT -> R8_UINT", readRow(ps_readback, 1), ps_want);
            return true;
        }
    };
} // namespace

int main()
{
    checkTranslations();

    // A shader cache of its own: no variant index from an earlier run, and one written by this run.
    const std::filesystem::path cache =
        std::filesystem::temp_directory_path() / ("ame-test-int-images-" + std::to_string(::getpid()));
    ame::ConfigOverride config;
    config->compile.variant_delay_ms = kVariantDelayMs;
    config->shader.cache_path = cache.string();
    struct RemoveCache
    {
        std::filesystem::path dir;
        ~RemoveCache()
        {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } remove_cache{cache};

    ame::nt::MemorySpace mem;
    ame::xbox::HleEnvironment env{};
    env.memory = &mem;
    ame::xbox::hleConfigure(std::move(env));

    d3d::XboxCreateDeviceParameters dev_params{};
    dev_params.version = 1u;
    const auto iid_dev = iidOf<slots::ID3D12Device11>();
    void* raw_dev = nullptr;
    if (d3d::d3d12XboxCreateDevice(nullptr, &dev_params, &iid_dev, &raw_dev) != ame::xbox::kHrOk || !raw_dev ||
        !static_cast<d3d::Device*>(raw_dev)->vk)
    {
        std::printf("[SKIP] no usable Vulkan device\n");
        ame::xbox::hleShutdown();
        return g_failures != 0 ? 1 : kSkip;
    }
    auto* dev = static_cast<d3d::Device*>(raw_dev);
    std::printf("%s:\n", dev->vk->deviceName().c_str());
    Runner(dev).run();

    ame::xbox::hleShutdown();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] test_d3d12_int_images: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] d3d12_int_images: 8- and 16-bit integer images keep their texels in compute and graphics\n");
    return 0;
}
