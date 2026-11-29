# Shader & Hardware Coverage

`ame-dev scan-shaders` produced this census from four sources: `shaders.rpf` (26,503 DXBC containers), `game_scarlett_master.exe` (5), `XboxBvhBuilder.dll` (52) and `amd_fidelityfx_upscaler_xbox.dll` (29).

## Scale

| Metric | Value |
|---|---:|
| DXBC containers / decode errors | 26,589 / 0 |
| GFX10.3 programs / decode errors | 26,781 / 0 |
| Instructions decoded / unknown opcodes | 44,482,875 / 0 |
| Unique opcodes used (of 1,232) | 430 |
| Max VGPRs / SGPRs / LDS bytes | 244 / 107 / 32,768 |
| Programs using `SCRATCH` or `FLAT` | 0 |

## Stages

| Stage | Programs | Wave mode |
|---|---:|---|
| `PS` | 12,103 | 90.7% Wave64 |
| `MS` (NGG mesh) | 9,282 | 100% Wave64 |
| `CS` | 2,770 | 57.8% Wave32 |
| `VS` (hardware, non-NGG) | 2,236 | 100% Wave64 |
| `ES` / `GS` (merged voxelize pairs) | 195 / 195 | Wave64 |
| `LS` / `HS` | 0 | none shipped |

No D3D vertex shader compiles to NGG, so every NGG program is a D3D12 mesh shader. All mesh programs declare 128 threads, 128 vertices and 128 triangle primitives.

The corpus holds 195 legacy ES/GS pairs, all `VS_VoxelizeGeneric_*` with `GS_VoxelizeGeneric_*`. They lower to a vertex shader that feeds private ESGS items and a geometry shader that replays EMIT/CUT as `OpEmitVertex`/`OpEndPrimitive`. The driver builds their copy shader.

## Hardware features (share of programs)

| Feature | Programs | % |
|---|---:|---:|
| `SMEM` descriptor loads | 26,141 | 97.6 |
| `MUBUF` buffer ops | 18,979 | 70.9 |
| `MIMG` image ops | 17,544 | 65.5 |
| `MTBUF` texel buffers | 10,316 | 38.5 |
| `DS` / LDS | 7,195 | 26.9 |
| `GLOBAL` (SGPR base + VGPR offset only) | 553 | 2.1 |
| `image_sample*` | 13,788 | 51.5 |
| `image_load*` | 9,597 | 35.8 |
| `image_gather4*` | 4,113 | 15.4 |
| Any atomic | 1,685 | 6.3 |
| `FP16` / `D16` | 18,610 | 69.5 |
| `VOP3P` packed 16-bit | 13,336 | 49.8 |
| `v_readfirstlane_b32` (bindless waterfall) | 16,995 | 63.5 |
| `SDWA` | 14,964 | 55.9 |
| `s_wqm*` / `s_quadmask*` | 10,333 | 38.6 |
| `v_mbcnt*` | 10,292 | 38.4 |
| `ds_swizzle` / `bpermute` / `permute` | 6,310 | 23.6 |
| `DPP16` / `DPP8` | 4,316 / 2,304 | 16.1 / 8.6 |
| `s_barrier` | 9,697 | 36.2 |
| `s_sendmsg` / `s_sendmsghalt` (mesh alloc/export) | 9,487 | 35.4 |
| Ray tracing (`image_bvh*_intersect_ray`) | 64 | 0.2 |
| `FP64` | 5 | 0.0 |

`SMEM`, `VOP3` and `SOPP` appear in 100% of programs. `VOP2` appears in 99.2% and `SOP1` in 98.3%.

## Validation

`ame-dev validate-shaders --stage all` ran over all four sources with in-process `spirv-val`, Vulkan 1.2 for CS and 1.3 for graphics. Eight jobs took 188 s.

| Stage | Programs | Valid |
|---|---:|---:|
| PS | 12,103 | 12,103 |
| NGG mesh | 9,282 | 9,282 |
| hardware VS | 2,236 | 2,236 |
| CS | 2,770 | 2,770 |
| ES / GS | 390 | 390 |
| **Total** | **26,781** | **100%** |

All 25,599 code-unique programs validate, and none fails decode, lift or emit. The 32-wide subgroup path (`--stage cs,ms --subgroup32`) validates all 12,052 CS/MS programs. Control flow is structured or linear in every stage, with no `dispatch_loop` fallback.

Passing validation does not mean a driver compiles the shader. Three in-game compute shaders, each 2.4 to 3.7 million SPIR-V words, were rejected as too large by the NVIDIA compiler. `ame-dev bench-shaders --driver` measures driver compiles and was not run for this census.

## What this means for translation

1. Nothing uses `SCRATCH`, `FLAT` or tessellation, and no global access comes through a raw 64-bit VGPR pointer. Every `GLOBAL` access is an SGPR base plus a VGPR offset. 97.6% of shaders reach resources through descriptors.
2. Ray tracing stays small. Only 64 programs issue `image_bvh*_intersect_ray`. They map to `VK_KHR_ray_query` and `vkCmdBuildAccelerationStructuresKHR`, which avoids the console BVH layout.
3. On a discrete GPU, emulate UMA by pairing `VK_EXT_external_memory_host` or host-visible BDA with page-level dirty tracking. Use `userfaultfd` on Linux and `MEM_WRITE_WATCH` on Windows. Large VRAM-resident data also needs GPU compute detiling.
4. Compiler priorities are descriptor tracing for `SMEM`, `MUBUF`, `MTBUF` and `MIMG`, with `v_readfirstlane` non-uniform bindless indexing. After that come `VOP3P`, `FP16`/`D16` and `SDWA`. Wave64 control flow and subgroup ops follow (`DPP`, `ds_swizzle`/`bpermute`, `permlane16`, `mbcnt`, `wqm`). Mesh shaders matter too (`MS` plus `s_sendmsg`).

## Host Vulkan requirements

Both the Ada Lovelace GPU and the Radeon test GPUs support the same extensions:

- `VK_EXT_shader_object`, which gives per-stage `VkShaderEXT` and avoids a 27k-PSO explosion
- `VK_EXT_descriptor_buffer`, `VK_EXT_mutable_descriptor_type` and `VK_KHR_buffer_device_address`
- `VK_EXT_external_memory_host`
- `VK_EXT_mesh_shader`
- `VK_KHR_ray_query` and `VK_KHR_acceleration_structure`
- `VK_EXT_subgroup_size_control` and `VK_KHR_shader_float16_int8`
- `VK_KHR_dynamic_rendering`, with `VK_EXT_dynamic_rendering_unused_attachments` and `VK_KHR_dynamic_rendering_local_read`
- `VK_EXT_robustness2`

## Container layout (shaders.rpf)

Every container holds `SFI0 ISG1 OSG1 PSV0 HASH DXIL PRIV`. The DXIL part carries the XDAT table. Entries of kind 0x0D in that table are XBCH/FSSM blobs. `PSV0+0x1C` gives the D3D stage.

| Slot | Hardware stage | D3D stage | Programs |
|---|---|---|---:|
| `0x30` | PS | pixel | 12,101 |
| `0x48` | NGG primitive shader | mesh | 9,282 |
| `0x28` | hardware VS | vertex | 2,041 (+195) |
| `0x18` / `0x20` | legacy ES / GS | vertex / geometry | 195 / 195 |
| `0x60` | CS | compute | 2,689 |

Slots `0x38`, `0x40`, `0x50` and `0x58` are always absent. 26,308 containers hold one FSSM. The 195 D3D vertex shaders used with a GS hold two, one ES and one VS. Per-stage record offsets, initial wave state and the ES/GS lowering details are left out of this summary.
