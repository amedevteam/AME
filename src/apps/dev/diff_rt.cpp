#include "apps/dev/diff_rt.hpp"

#include "common/config.hpp"
#include "apps/dev/diff_runner.hpp"
#include "apps/dev/rt_scene.hpp"
#include "apps/dev/shader_archive.hpp"
#include "common/log.hpp"
#include "shader/compiler.hpp"
#include "shader/tir.hpp"
#include "shader/xdxr_shadow.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <charconv>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ame::dev
{
    namespace
    {
        constexpr uint64_t kDispatchTimeoutNs = 10'000'000'000ull;
        // Guest addresses of the synthetic inputs. Descriptor tables sit below 4 GiB: programs read 32-bit table
        // pointers from user data.
        constexpr uint64_t kBvhVa = 0x2'4000'0000ull;
        constexpr uint64_t kTableVa = 0x0800'0000ull;
        constexpr uint64_t kTableStride = 0x10000ull;
        // What a descriptor table holds where the program expects something other than the TLAS.
        constexpr uint32_t kPoison = 0xBADD0000u;
        constexpr const char* kRayLogLabel = "raylog";

        enum class Candidate : uint8_t
        {
            emulated, // the reference's own translation without the ray log: must match
            cut,      // TargetFeatures::rt_cut_measure: each walk replaced by a placeholder query, must differ
            lift,     // traversals lifted to native ray queries over the shadow tables
        };
        constexpr Candidate kCandidates[] = {Candidate::emulated, Candidate::cut, Candidate::lift};

        const char* candidateName(Candidate c) noexcept
        {
            switch (c)
            {
            case Candidate::emulated: return "emulated";
            case Candidate::cut: return "rt-cut";
            case Candidate::lift: return "lift";
            }
            return "?";
        }

        // Candidates that trace native acceleration structures: their environment holds the shadow tables, a TLAS
        // built from the same scene and the is_as_table range mapping the shadow TLAS to it.
        constexpr bool native(Candidate c) noexcept { return c != Candidate::emulated; }

        // An append-style output: records whose order follows scheduling (atomic slot allocation), compared as a
        // sorted set. Binding `binding`'s bytes from `offset` on, in records of `bytes`.
        struct Keyed
        {
            uint32_t binding{0};
            uint32_t offset{0};
            uint32_t bytes{0};
        };

        // What a program's runs feed it besides the scene: the synthetic resources reach a traversal only once the
        // program's gates (tile lists, counts, screen bounds) pass.
        struct Inputs
        {
            std::optional<std::array<uint32_t, 3>> groups{};
            // Descriptor slots (user-data dword, table byte offset) given the TLAS SRV; empty: every free slot of the
            // tables (makeLayout).
            std::vector<std::pair<uint32_t, uint32_t>> tlas_slots{};
            std::vector<DiffPatch> patches{}; // over every environment's random contents
            std::vector<DiffEnvLayout::TypedFormat> typed_formats{};
            std::vector<Keyed> keyed{};
            rt::Placement place{};
            // Workgroups one after another (DiffRunner::run): for programs whose workgroups race on one location.
            bool serial{false};
            // Recipes only: resource seeds to search (--seeds), for programs whose random user data must stay the
            // recipe's (the first seed is always `--seed`).
            std::optional<uint32_t> seeds{};
            // --device-local (not part of a recipe): set-0 buffers and guest regions in device-local memory.
            bool device_local{false};
            uint32_t address_table_padding{0}; // --address-padding, likewise
            bool given() const noexcept
            {
                return groups.has_value() || !tlas_slots.empty() || !patches.empty() || !typed_formats.empty() ||
                       !keyed.empty() || serial || place.scale != 1.0f || place.offset != std::array<float, 3>{};
            }
        };

        // Inputs found by reading each program's disassembly (shader-info): the options that make its invocations
        // trace rays whose hits reach the outputs. The first entry whose name is in the program's name applies.
        struct Recipe
        {
            std::string_view program;
            std::string_view args;
        };
        constexpr Recipe kRecipes[] = {
            // Gate: b0/b1 count > thread. Index list b10/b11 (UD6 == 16 path); store index = list entry. Ray: cell
            // grid of b4 0x58C (8 x 8 x n) around b4 1428 (centre, half extent) and 1520, tmax b6 0x44.
            {"CS_IrradianceCache_ShadowTrace_ad5ad774",
             "--groups 32x1x1 --tlas 5:0x80 --patch 0:0@4=0x7f000000 --patch 1:0@4=0x7f000000 --patch 6:0x44=1000.0 "
             "--patch 6:0x14=1 --patch 10:0@4=# --patch 11:0@4=# --patch 4:0x58c=8,8 --patch 4:1428=0.0,0.0,0.0,4.0 "
             "--patch 4:1520=4.0"},
            // Gate: b0/b2 lane masks. Ray records (512-byte stride) in b4: origin, tmax (f16, high half of dword 3),
            // direction (f16 x3 at dword 5); the output (b1) is tmax + 0.04 on a hit, else FLT_MAX.
            {"CS_LaserLightShadowRaytracing_c3ab3042",
             "--groups 32x1x1 --tlas 5:0x20 --patch 0:0@4=0xffffffff --patch 2:0@4=0xffffffff "
             "--patch 4:0@512=#%32*0.25,#/32%32*0.25,0.3,0x4C000000,0,0xB800BC00,0x3400,0"},
            // RTShadowTrace32 HT, full-screen (_0c84ea88) and far-only (_e7bb4f6b): camera cbuffer words (matrix
            // rows from 0x8, pixel size at 0x4C) and depth patched so the pixels land inside the room, light
            // inputs (binding 9/10) and the binding 22 mask words cleared; the rays go straight down (-Y). Serial:
            // the per-8x8-tile outputs (texel (x >> 3, y >> 3)) are written by both 8x4 workgroups of the tile from
            // per-wave reductions, so the last workgroup to store wins.
            {"CS_RTShadowTrace32HQ_0c84ea88",
             "--serial --groups 4x8x1 --tlas 5:0x40 --patch 0:0x8=0.5,0.0,3.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 0:0x4c=0.03125,0.03125 --patch 2:0@16=0.5 --patch 10:0x8=0 --patch 10:0x18=0 --patch 10:0x28=-1.0 --patch 22:0xd0=0,0,0,0,0,0,0,0"},
            {"CS_RTShadowTrace32TemporalHQ_0c84ea88",
             "--serial --groups 4x8x1 --tlas 5:0x40 --patch 0:0x8=0.5,0.0,3.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 0:0x4c=0.03125,0.03125 --patch 2:0@16=0.5 --patch 10:0x8=0 --patch 10:0x18=0 --patch 10:0x28=-1.0 --patch 22:0xd0=0,0,0,0,0,0,0,0"},
            {"CS_RTShadowTrace32TemporalHQ_OneOver2RPP_0c84ea88",
             "--serial --groups 4x8x1 --tlas 5:0x40 --patch 2:0x8=0.5,0.0,3.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 2:0x4c=0.03125,0.03125 --patch 3:0@16=0.5 --patch 10:0x8=0 --patch 10:0x18=0 --patch 10:0x28=-1.0 --patch 22:0xd0=0,0,0,0,0,0,0,0"},
            {"CS_RTShadowTrace32TemporalHQ_OneOver4RPP_0c84ea88",
             "--serial --groups 4x8x1 --tlas 5:0x40 --patch 2:0x8=0.5,0.0,3.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 2:0x4c=0.03125,0.03125 --patch 3:0@16=0.5 --patch 9:0x8=0 --patch 9:0x18=0 --patch 9:0x28=-1.0 --patch 22:0xd0=0,0,0,0,0,0,0,0"},
            {"CS_RTShadowTrace32TemporalHQ_OneOver8RPP_0c84ea88",
             "--serial --groups 4x8x1 --tlas 5:0x40 --patch 2:0x8=0.5,0.0,3.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 2:0x4c=0.03125,0.03125 --patch 3:0@16=0.5 --patch 9:0x8=0 --patch 9:0x18=0 --patch 9:0x28=-1.0 --patch 22:0xd0=0,0,0,0,0,0,0,0"},
            {"CS_RTShadowTrace32HQFarOnly_e7bb4f6b",
             "--serial --groups 4x8x1 --tlas 5:0x20 --patch 0:0x8=0.5,0.0,3.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 0:0x4c=0.03125,0.03125 --patch 2:0@16=0.5 --patch 10:0x8=0 --patch 10:0x18=0 --patch 10:0x28=-1.0 --patch 22:0xd0=0,0,0,0,0,0,0,0"},
            {"CS_RTShadowTrace32TemporalHQFarOnly_e7bb4f6b",
             "--serial --groups 4x8x1 --tlas 5:0x20 --patch 0:0x8=0.5,0.0,3.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 0:0x4c=0.03125,0.03125 --patch 2:0@16=0.5 --patch 10:0x8=0 --patch 10:0x18=0 --patch 10:0x28=-1.0 --patch 22:0xd0=0,0,0,0,0,0,0,0"},
            {"CS_RTShadowTrace32TemporalHQ_OneOver2RPPFarOnly_e7bb4f6b",
             "--serial --groups 4x8x1 --tlas 5:0x20 --patch 2:0x8=0.5,0.0,3.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 2:0x4c=0.03125,0.03125 --patch 3:0@16=0.5 --patch 10:0x8=0 --patch 10:0x18=0 --patch 10:0x28=-1.0 --patch 22:0xd0=0,0,0,0,0,0,0,0"},
            {"CS_RTShadowTrace32TemporalHQ_OneOver4RPPFarOnly_e7bb4f6b",
             "--serial --groups 4x8x1 --tlas 5:0x20 --patch 2:0x8=0.5,0.0,3.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 2:0x4c=0.03125,0.03125 --patch 3:0@16=0.5 --patch 9:0x8=0 --patch 9:0x18=0 --patch 9:0x28=-1.0 --patch 22:0xd0=0,0,0,0,0,0,0,0"},
            {"CS_RTShadowTrace32TemporalHQ_OneOver8RPPFarOnly_e7bb4f6b",
             "--serial --groups 4x8x1 --tlas 5:0x20 --patch 2:0x8=0.5,0.0,3.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 2:0x4c=0.03125,0.03125 --patch 3:0@16=0.5 --patch 9:0x8=0 --patch 9:0x18=0 --patch 9:0x28=-1.0 --patch 22:0xd0=0,0,0,0,0,0,0,0"},
            // ShadowTrace with near/far TLASes: the base gates (index lists in b11/b12), ray direction -b2 0x110.
            {"CS_IrradianceCache_ShadowTrace_WithFar_ad5ad774",
             "--groups 32x1x1 --tlas 5:0x60,5:0x80 --patch 0:0@4=0x7f000000 --patch 1:0@4=0x7f000000 --patch "
             "6:0x44=1000.0 --patch 6:0x14=1 --patch 11:0@4=# --patch 12:0@4=# --patch 4:0x58c=8,8 --patch "
             "4:1428=0.0,0.0,0.0,4.0 --patch 4:1520=4.0 --patch 2:0x110=0.3,-0.8,0.5"},
            // Gate b0/b1 > thread; packed cell list b2/b4 inside the b3 0x3EC bounds; froxel depth b3 0x3F8 times b6
            // rows; tmax b8 0x48.
            {"CS_GatherAlphaVBuffer_e491b82f",
             "--groups 32x1x1 --tlas 5:0x60 --patch 0:0@4=0x7f000000 --patch 1:0@4=0x7f000000 --patch 2:0@4=# "
             "--patch 4:0@4=# --patch 3:0x3ec=1024,1,1,2.0,1.0 --patch "
             "6:0x10=1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0 --patch 8:0x48=100.0"},
            // As GatherAlphaVBuffer (rows b8, tmax b5); b3 0x7C8 = 0.5 splits lanes between the far path and near +
            // continuation.
            {"CS_GatherAlphaVBuffer_WithFar_e491b82f",
             "--groups 32x1x1 --tlas 5:0x20,5:0x60 --patch 0:0@4=0x7f000000 --patch 1:0@4=0x7f000000 --patch "
             "2:0@4=# --patch 4:0@4=# --patch 3:0x3ec=1024,1,1,2.0,1.0 --patch 3:0x7c8=0.5 --patch "
             "8:0x10=1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0 --patch 5:0x48=100.0"},
            // Workgroup k shades row k: b0/b1 word k = k << 5 (count field 0 = all 32 lanes, list base 32k); pixel list
            // b2/b5 entry i = x | y << 16 (i % 32, i / 32). Output index 3 * (x + pitch * y): pitch is b4 row 6 .x
            // (user data 6 = 6 under seed 1) = 32, rows 0-2 keep 3.0 so b4 0x20 != 0x50 takes the jitter path. Normal
            // word must match 0x88000000; b4 rows set unit pixel multipliers; b7 cascade/clip tests fail; light
            // direction -b11 0x110. tmax is user data 8 (random per seed: the recipe keeps seed 1).
            {"CS_RaytraceShadows_Mixed_22f3acbc",
             "--seeds 1 --groups 32x1x1 --tlas 5:0x20,5:0x80 --patch 0:0@4=#<<5 --patch 1:0@4=#<<5 --patch "
             "2:0@4=#%32|#/32<<16 --patch 5:0@4=#%32|#/32<<16 --patch 3:0@16=0x88800800 --patch 9:0@16=1.0 --patch "
             "8:0x10=1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0 --patch 8:0x4c=0.0625,0.0625 --patch 6:0@4=0 --patch "
             "10:0@4=0 --patch 7:0=0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0 --patch "
             "7:0x90=0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,100.0,100.0,0.0,0.0,100.0,100.0,0.0,0.0,100.0,100.0 "
             "--patch 7:0x250=0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0 --patch "
             "4:0@16=1.0,1.0,1.0,1.0 --patch 4:0=3.0,1.0,1.0,1.0,3.0,1.0,1.0,1.0,3.0,1.0,1.0,1.0 --patch 4:0x60=32.0 "
             "--patch 11:0x110=0.0,0.5,0.85"},
            // Same layout as RaytraceShadows_Mixed.
            {"CS_RaytraceShadows_Shared_9fc54f22",
             "--seeds 1 --groups 32x1x1 --tlas 5:0x20,5:0x80 --patch 0:0@4=#<<5 --patch 1:0@4=#<<5 --patch "
             "2:0@4=#%32|#/32<<16 --patch 5:0@4=#%32|#/32<<16 --patch 3:0@16=0x88800800 --patch 9:0@16=1.0 --patch "
             "8:0x10=1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0 --patch 8:0x4c=0.0625,0.0625 --patch 6:0@4=0 --patch "
             "10:0@4=0 --patch 7:0=0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0 --patch "
             "7:0x90=0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,100.0,100.0,0.0,0.0,100.0,100.0,0.0,0.0,100.0,100.0 "
             "--patch 7:0x250=0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0 --patch "
             "4:0@16=1.0,1.0,1.0,1.0 --patch 4:0=3.0,1.0,1.0,1.0,3.0,1.0,1.0,1.0,3.0,1.0,1.0,1.0 --patch 4:0x60=32.0 "
             "--patch 11:0x110=0.0,0.5,0.85"},
            // Eight probes, two workgroups each (probe = group / 2): the probe list b6 is rg32u {cell, atlas tile}
            // (0x00A8 loads xy); cells (4..5)^3 around 292 = (0.5, 0.5, 0.5) in b1's 8x8 grid, tiles tx | ty << 7 in a
            // 3x3 layout (10x10 texels each in the 32x32 atlas; per-tile buffers at tile * 64). b3 0x190 < 0 skips the
            // image tmax; tmax b3 0x44.
            {"CS_IrradianceCache_GatherVBuffer_cc76bb5a",
             "--groups 16x1x1 --tlas 5:0x80,5:0xC0 --format 6=rg32u --patch 0:0@8=292|#%2|#/2%2<<3|#/4<<6,#%3|#/3<<7 "
             "--patch 6:0@8=292|#%2|#/2%2<<3|#/4<<6,#%3|#/3<<7 --patch 1:0x58c=8,8 --patch 1:1428=0.0,0.0,0.0,4.0 "
             "--patch 1:1520=4.0 --patch 3:0x8=0.0 --patch 3:0x44=20.0 --patch 3:0x190=0x80000000"},
            // As the base (list b8 rg32u) with probe word bit 31 (far cascade 4: centre 1492/1584, gate b3 0x1D0);
            // probes inside |origin| < b1 0x7C8 take the near and far traces.
            {"CS_IrradianceCache_GatherVBuffer_WithFar_cc76bb5a",
             "--groups 16x1x1 --tlas 5:0x40,5:0x80,5:0xC0 --format 8=rg32u --patch "
             "0:0@8=0x80000124|#%2|#/2%2<<3|#/4<<6,#%3|#/3<<7 --patch "
             "8:0@8=0x80000124|#%2|#/2%2<<3|#/4<<6,#%3|#/3<<7 --patch 1:0x58c=8,8 --patch 1:1492=0.0,0.0,0.0,4.0 "
             "--patch 1:1584=4.0 --patch 1:0x7c8=2.0 --patch 3:0x8=0.0 --patch 3:0x44=20.0 --patch "
             "3:0x1d0=0x80000000"},
            // One probe at 16x16 rays (b1 0x588): cell 292 in the b1 0x408 grid; b3 0x140 < 0 skips the image tmax;
            // tmax b3 0x40.
            {"CS_Primary_GatherVBuffer_cc76bb5a",
             "--groups 8x1x1 --tlas 5:0x80,5:0xC0 --patch 4:0=292 --patch 8:0=292 --patch "
             "1:0x408=8,8,0.0,0.0,0.0,4.0 --patch 1:0x46c=4.0 --patch 1:0x588=16 --patch 3:0x8=0.0 --patch "
             "3:0x40=20.0 --patch 3:0x140=0x80000000"},
            // Primary with the far cascade (probe word bit 31, centre 0x450/0x4AC, gate b2 0x180); |origin| < b0 0x7C8:
            // near trace, then the far continuation of the misses.
            {"CS_Primary_GatherVBuffer_WithFar_cc76bb5a",
             "--groups 8x1x1 --tlas 5:0x40,5:0x80,5:0xC0 --patch 3:0=0x80000124 --patch 6:0=0x80000124 --patch "
             "0:0x408=8,8 --patch 0:0x450=0.0,0.0,0.0,4.0 --patch 0:0x4ac=4.0 --patch 0:0x588=16 --patch "
             "0:0x7c8=2.0 --patch 2:0x8=0.0 --patch 2:0x40=20.0 --patch 2:0x180=0x80000000"},
            // 32x32 pixels < b0 size; depth b4 0.5 linearised by b1 0x8; identity rows; normal image b2 = 3 packed f16
            // directions; the b6 cascade test fails so tmax = b0 0xA4. The walk's iteration limit (b0 word
            // (b15 word 15 + 116) / 4 + 1) set to the default 65535, which a lift takes as never reached.
            {"CS_DeferredGather_Mixed_Wave32_668928d8",
             "--groups 4x8x1 --tlas 5:0x20 --patch 0:0=32.0,32.0,0.03125,0.03125 --patch 0:0x144=0 --patch "
             "0:0xa4=20.0 --patch 1:0x8=1.0,0.0 --patch 1:0x10=1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0 --patch "
             "1:0x44=32.0,32.0,0.03125,0.03125 --patch 4:0@16=0.5 --patch 5:0@16=0.0 --patch 2:0@48=0x3B333800 "
             "--patch 2:16@48=0x34003A00 --patch 2:32@48=0x3B333B9A --patch 6:0x4b0=0.0,0.0,0.0,100.0 --patch "
             "6:0x50c=100.0 --patch 6:0x72c=1 --patch 15:60=0 --patch 0:0x78=65535"},
            // Same layout as DeferredGather_Mixed.
            {"CS_DeferredGather_Shared_Wave32_93b27ba0",
             "--groups 4x8x1 --tlas 5:0x20 --patch 0:0=32.0,32.0,0.03125,0.03125 --patch 0:0x144=0 --patch "
             "0:0xa4=20.0 --patch 1:0x8=1.0,0.0 --patch 1:0x10=1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0 --patch "
             "1:0x44=32.0,32.0,0.03125,0.03125 --patch 4:0@16=0.5 --patch 5:0@16=0.0 --patch 2:0@48=0x3B333800 "
             "--patch 2:16@48=0x34003A00 --patch 2:32@48=0x3B333B9A --patch 6:0x4b0=0.0,0.0,0.0,100.0 --patch "
             "6:0x50c=100.0 --patch 6:0x72c=1"},
            // 16x16 pixels; the screen-space march must end in a deep occluded hit to reach RT: constant-depth
            // projection (b9 0x160) against scene depth b6 = 1.0; 3 normals in b4; tmax 2 * b10 0x70C * linear depth;
            // b10 0x7C8 splits the far/near TLAS. Traversal 2 is not reached.
            {"CS_PPR_Raytrace_20903719",
             "--seeds 1 --groups 2x4x1 --tlas 5:0x0,5:0x20 --patch 0:0=16.0,16.0 --patch 1:0@16=0.5 --patch "
             "4:0@48=0.5,0.5,0.5,0.0 --patch 4:16@48=0.1,0.9,0.3,0.0 --patch 4:32@48=0.9,0.2,0.7,0.0 --patch "
             "6:0@16=1.0 --patch 7:4@16=0.0 --patch 3:0x8=1.0,0.0,1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0 --patch "
             "3:0x48=1.0,0.0625,0.0625 --patch 9:0x54=1.0 --patch "
             "9:0x160=0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.5,1.0 --patch 10:0x70c=10 "
             "--patch 10:0x7c8=2.5"},
            // One light per thread (b0, 512-byte records): spot lights at x = 4.5 aimed at -x, y = k * 0.1; the output
            // (b1 + 4) is nonzero only if more than 6 of 8 rays hit back faces, i.e. lights behind the x = +4 wall.
            {"CS_ComputeClosestDepth_b7f77d55",
             "--groups 2x1x1 --tlas 5:0x0 --patch "
             "0:0@512=4.5,#*0.1,0.0,0x3C003C00,0,0xBC00,0x40000000,0,0x3C00,0,0,0 --patch 0:104@512=0,0"},
            // LOD lights: uv gate b1 0x4C/0x50, depth b2 != 0, stencil b4 .y bit 3 clear, distance range b5 0x80, one
            // light (b5 0x3C); light 0's AABB as rgb32f in b8/b9; b11 light 0 at (0, 0, 3.5), radius 100, white; view
            // rays from z = -3.
            {"CS_RTDistantLODLightShadow_1f264f64",
             "--seeds 1 --groups 2x4x1 --tlas 5:0x20,5:0x40 --format 8=rgb32f --format 9=rgb32f "
             "--patch 1:0x8=0.5,0.0,3.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 1:0x4c=0.03125,0.03125 --patch 2:0@16=0.5 "
             "--patch 4:4@16=0 --patch 5:0x80=0.0,1000.0 --patch 5:0x3c=1 "
             "--patch 8:0=-1000000.0,-1000000.0,-1000000.0,1000000.0,1000000.0,1000000.0 "
             "--patch 9:0=-1000000.0,-1000000.0,-1000000.0,1000000.0,1000000.0,1000000.0 "
             "--patch 11:0=0.0,0.0,3.5,100.0,0,0,0,0 --patch 11:0x38=255.0 --patch 11:0x40=0,0,0,0,0x00ffffff"},
            // Distant tiles: workgroup x (s7) is the tile number, so the dispatch is 8x1x1; b2/b4 list 16x16-pixel
            // tiles with flags 6 (force the trace); surfaces on y = -3 near z = 200, where the scene is moved because
            // hits only fade in beyond 140 units; light b9 (0, -0.001, 0) so the rays come from above (a floor seen
            // from below is culled).
            {"CS_RTDistantShadowTrace32_Tiled_d6296256",
             "--seeds 1 --groups 8x1x1 --tlas 5:0x60 --scene-offset 0,0,200 --patch 0:0x8=0.5,0.0,3.0,0.0,0.0,0.0,0.0,-3.0,0.0,3.0,200.0 "
             "--patch 0:0x44=32.0,32.0,0.03125,0.03125 --patch 1:0=0 --patch 3:0=0 --patch 2:0=0x60000,0x60001,0x60100,0x60101 "
             "--patch 4:0=0x60000,0x60001,0x60100,0x60101 --patch 7:0@16=0.5 --patch 9:0x8=0 --patch 9:0x18=-0.001 --patch 9:0x28=0"},
            // Same layout as Trace32_Tiled; the leak-plug traversal is not reached.
            {"CS_RTDistantShadowTraceLeakPlug32_Tiled_d6296256",
             "--seeds 1 --groups 8x1x1 --tlas 5:0x60 --scene-offset 0,0,200 --patch 0:0x8=0.5,0.0,3.0,0.0,0.0,0.0,0.0,-3.0,0.0,3.0,200.0 "
             "--patch 0:0x44=32.0,32.0,0.03125,0.03125 --patch 1:0=0 --patch 3:0=0 --patch 2:0=0x60000,0x60001,0x60100,0x60101 "
             "--patch 4:0=0x60000,0x60001,0x60100,0x60101 --patch 7:0@16=0.5 --patch 9:0x8=0 --patch 9:0x18=-0.001 --patch 9:0x28=0"},
            // Both TemporalUpsample4X32 programs (plain and LeakPlug): as Trace32_Tiled with tile base b0, cbuffer b2,
            // tiles b3/b4, depth b6, light b11.
            {"TemporalUpsample4X32_Tiled_d6296256",
             "--seeds 1 --groups 8x1x1 --tlas 5:0x60 --scene-offset 0,0,200 --patch 2:0x8=0.5,0.0,3.0,0.0,0.0,0.0,0.0,-3.0,0.0,3.0,200.0 "
             "--patch 2:0x44=32.0,32.0,0.03125,0.03125 --patch 1:0=0 --patch 0:0=0 --patch 3:0=0x60000,0x60001,0x60100,0x60101 "
             "--patch 4:0=0x60000,0x60001,0x60100,0x60101 --patch 6:0@16=0.5 --patch 11:0x8=0 --patch 11:0x18=-0.001 --patch 11:0x28=0"},
            // One probe per workgroup (64 rays, wave64): probe records b3 (12 bytes: pixel x | y << 13, depth, flags 0)
            // through the b7 rows (0x10) and pixel size (0x4C) to (2 ndc.x, 2 ndc.y, -3); ray words b2 (13-bit
            // octahedral pair, index probe * 128 + lane); b9 0x64 = 0 drops the view bias, 0x78 the walk cap, tmax b9
            // 0xA4 = 5 so near misses take the b8 fallback trace and hits the b8 continuation; the b6 cascade test
            // fails as in DeferredGather. The texel views are patched, not their ssbo aliases: the program reads the
            // texels.
            {"CS_ScreenProbes_TraceRays_BVH_Shared_ShaderBinning_1b4df702",
             "--seeds 1 --groups 4x1x1 --tlas 5:0x20,5:0x80 --patch 3:0@12=#%2<<4|8|#/2%2<<17|0x10000,1.0,0 --patch "
             "2:0@4=#%8<<10|#/8%8<<23|0x400200 --patch 7:0x10=2.0,0.0,0.0,0.0,2.0,0.0,0.0,0.0,-3.0 --patch "
             "7:0x4c=0.03125,0.03125 --patch 9:0x64=0.0 --patch 9:0x78=4096 --patch 9:0xa4=5.0 --patch "
             "6:0x4b0=0.0,0.0,0.0,100.0 --patch 6:0x50c=100.0 --patch 6:0x72c=1"},
            // Same layout as ScreenProbes BVH_Shared.
            {"CS_ScreenProbes_TraceRays_BVH_Mixed_ShaderBinning_1b4df702",
             "--seeds 1 --groups 4x1x1 --tlas 5:0x20,5:0x80 --patch 3:0@12=#%2<<4|8|#/2%2<<17|0x10000,1.0,0 --patch "
             "2:0@4=#%8<<10|#/8%8<<23|0x400200 --patch 7:0x10=2.0,0.0,0.0,0.0,2.0,0.0,0.0,0.0,-3.0 --patch "
             "7:0x4c=0.03125,0.03125 --patch 9:0x64=0.0 --patch 9:0x78=4096 --patch 9:0xa4=5.0 --patch "
             "6:0x4b0=0.0,0.0,0.0,100.0 --patch 6:0x50c=100.0 --patch 6:0x72c=1"},
            // As BVH_Shared (camera b8, cascades b9, constants b10); probes at x = -3.4, -1.4, 0.6, 2.6 so that
            // |origin| against b9 0x7C8 = 3.5 sends two probes down the far path and two down near + far continuation.
            {"CS_ScreenProbes_TraceRays_BVH_Shared_ShaderBinning_WithFar_1b4df702",
             "--seeds 1 --groups 4x1x1 --tlas 5:0x0,5:0x20,5:0x80 --patch 3:0@12=#<<3|2|0x20000,1.0,0 --patch "
             "2:0@4=#%8<<10|#/8%8<<23|0x400200 --patch 8:0x10=4.0,0.0,0.0,0.0,2.0,0.0,0.0,0.0,-3.0 --patch "
             "8:0x4c=0.03125,0.03125 --patch 10:0x64=0.0 --patch 10:0x78=4096 --patch 10:0xa4=5.0 --patch "
             "9:0x4b0=0.0,0.0,0.0,100.0 --patch 9:0x50c=100.0 --patch 9:0x72c=1 --patch 9:0x7c8=3.5"},
            // Same layout as ScreenProbes BVH_Shared WithFar.
            {"CS_ScreenProbes_TraceRays_BVH_Mixed_ShaderBinning_WithFar_1b4df702",
             "--seeds 1 --groups 4x1x1 --tlas 5:0x0,5:0x20,5:0x80 --patch 3:0@12=#<<3|2|0x20000,1.0,0 --patch "
             "2:0@4=#%8<<10|#/8%8<<23|0x400200 --patch 8:0x10=4.0,0.0,0.0,0.0,2.0,0.0,0.0,0.0,-3.0 --patch "
             "8:0x4c=0.03125,0.03125 --patch 10:0x64=0.0 --patch 10:0x78=4096 --patch 10:0xa4=5.0 --patch "
             "9:0x4b0=0.0,0.0,0.0,100.0 --patch 9:0x50c=100.0 --patch 9:0x72c=1 --patch 9:0x7c8=3.5"},
            // Ray-binned (wave32): bin word b1[workgroup] = list offset (count bits 27+ = 0: 32 lanes); list b3 = probe
            // | ray << 16 (32 rays of probe k / 32); probes b5, rays b6, camera b7, constants b8, cascades b11 as in
            // BVH_Shared. The texel bindings (b1, b3, b6) are the ones read, not their ssbo aliases.
            {"CS_ScreenProbes_TraceRays_RayBinning_BVH_Shared_ShaderBinning_ff46f98f",
             "--seeds 1 --groups 4x1x1 --tlas 5:0x60,5:0xc0 --patch 1:0@4=#<<5 --patch 3:0@4=#/32|#%32<<16 --patch "
             "5:0@12=#%2<<4|8|#/2%2<<17|0x10000,1.0,0 --patch 6:0@4=#%4<<11|#/4%8<<23|0x400400 --patch "
             "7:0x10=2.0,0.0,0.0,0.0,2.0,0.0,0.0,0.0,-3.0 --patch 7:0x4c=0.03125,0.03125 --patch 8:0x64=0.0 --patch "
             "8:0x78=4096 --patch 8:0xa4=5.0 --patch 11:0x4b0=0.0,0.0,0.0,100.0 --patch 11:0x50c=100.0 --patch "
             "11:0x72c=1"},
            // Same layout as RayBinning BVH_Shared.
            {"CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_43a82a92",
             "--seeds 1 --groups 4x1x1 --tlas 5:0x60,5:0xc0 --patch 1:0@4=#<<5 --patch 3:0@4=#/32|#%32<<16 --patch "
             "5:0@12=#%2<<4|8|#/2%2<<17|0x10000,1.0,0 --patch 6:0@4=#%4<<11|#/4%8<<23|0x400400 --patch "
             "7:0x10=2.0,0.0,0.0,0.0,2.0,0.0,0.0,0.0,-3.0 --patch 7:0x4c=0.03125,0.03125 --patch 8:0x64=0.0 --patch "
             "8:0x78=4096 --patch 8:0xa4=5.0 --patch 11:0x4b0=0.0,0.0,0.0,100.0 --patch 11:0x50c=100.0 --patch "
             "11:0x72c=1"},
            // RayBinning with the far split: probes at x = -3.4 .. 2.6 against b11 0x7C8 = 3.5 as in BVH_Shared
            // WithFar.
            {"CS_ScreenProbes_TraceRays_RayBinning_BVH_Shared_ShaderBinning_WithFar_ff46f98f",
             "--seeds 1 --groups 4x1x1 --tlas 5:0x20,5:0x60,5:0xc0 --patch 1:0@4=#<<5 --patch 3:0@4=#/32|#%32<<16 "
             "--patch 5:0@12=#<<3|2|0x20000,1.0,0 --patch 6:0@4=#%4<<11|#/4%8<<23|0x400400 --patch "
             "7:0x10=4.0,0.0,0.0,0.0,2.0,0.0,0.0,0.0,-3.0 --patch 7:0x4c=0.03125,0.03125 --patch 8:0x64=0.0 --patch "
             "8:0x78=4096 --patch 8:0xa4=5.0 --patch 11:0x4b0=0.0,0.0,0.0,100.0 --patch 11:0x50c=100.0 --patch "
             "11:0x72c=1 --patch 11:0x7c8=3.5"},
            // Same layout as RayBinning BVH_Shared WithFar.
            {"CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar_43a82a92",
             "--seeds 1 --groups 4x1x1 --tlas 5:0x20,5:0x60,5:0xc0 --patch 1:0@4=#<<5 --patch 3:0@4=#/32|#%32<<16 "
             "--patch 5:0@12=#<<3|2|0x20000,1.0,0 --patch 6:0@4=#%4<<11|#/4%8<<23|0x400400 --patch "
             "7:0x10=4.0,0.0,0.0,0.0,2.0,0.0,0.0,0.0,-3.0 --patch 7:0x4c=0.03125,0.03125 --patch 8:0x64=0.0 --patch "
             "8:0x78=4096 --patch 8:0xa4=5.0 --patch 11:0x4b0=0.0,0.0,0.0,100.0 --patch 11:0x50c=100.0 --patch "
             "11:0x72c=1 --patch 11:0x7c8=3.5"},
            // Wave64 build of DeferredGather_Mixed_Wave32 (same bindings and inputs); 8x8 workgroups, so 4x4 groups
            // cover the 32x32 pixels.
            {"CS_DeferredGather_Mixed_21653e30",
             "--groups 4x4x1 --tlas 5:0x20 --patch 0:0=32.0,32.0,0.03125,0.03125 --patch 0:0x144=0 --patch 0:0xa4=20.0 "
             "--patch 1:0x8=1.0,0.0 --patch 1:0x10=1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0 --patch "
             "1:0x44=32.0,32.0,0.03125,0.03125 --patch 4:0@16=0.5 --patch 5:0@16=0.0 --patch 2:0@48=0x3B333800 --patch "
             "2:16@48=0x34003A00 --patch 2:32@48=0x3B333B9A --patch 6:0x4b0=0.0,0.0,0.0,100.0 --patch 6:0x50c=100.0 "
             "--patch 6:0x72c=1"},
            // Same layout as DeferredGather_Mixed_21653e30.
            {"CS_DeferredGather_Shared_21653e30",
             "--groups 4x4x1 --tlas 5:0x20 --patch 0:0=32.0,32.0,0.03125,0.03125 --patch 0:0x144=0 --patch 0:0xa4=20.0 "
             "--patch 1:0x8=1.0,0.0 --patch 1:0x10=1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0 --patch "
             "1:0x44=32.0,32.0,0.03125,0.03125 --patch 4:0@16=0.5 --patch 5:0@16=0.0 --patch 2:0@48=0x3B333800 --patch "
             "2:16@48=0x34003A00 --patch 2:32@48=0x3B333B9A --patch 6:0x4b0=0.0,0.0,0.0,100.0 --patch 6:0x50c=100.0 "
             "--patch 6:0x72c=1"},
            // 4x4 tile list b1 -> light b3[0] (point light behind the octahedra, main TLAS path, not the per-light
            // one); constant GBuffer depth/normal/material. Tiles whose shadow varies (variance threshold b45[3] = 0)
            // take an atlas slot from counter b44[0] (capacity b0 0x54 = 16, atlas width b0 0x50 = 4 tiles); the slot
            // lands in tile images b47/b48 and 8x8 atlas blocks in b50/b51, compared keyed (texels, 8-texel rows).
            {"CS_TraceShadowRays_Half_8988d8a5",
             "--groups 16x1x1 --tlas 5:0x60 --patch 0:0x88=0 --patch 0:0x50=4,16 --patch 0:0xc4=0.0 --patch "
             "1:0=0,1,2,3,2048,2049,2050,2051,4096,4097,4098,4099,6144,6145,6146,6147 --patch 3:0=0.0,0.0,-3.0 --patch "
             "3:0x18=0x10000000 --patch 3:0x54=0 --patch 3:0x60=0 --patch 3:0x68=0,0x200000 --patch 5:0=0,0 --patch "
             "4:0@16=0 --patch 6:0x8=1.0,0.0,1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0 --patch "
             "6:0x44=32.0,32.0,0.03125,0.03125 --patch 11:0@16=0.5 --patch 8:4@16=0.5,0.5,0.5 --patch 9:12@16=0.0 "
             "--patch 12:4@16=0.0 --patch 44:0=0,0,0,0,0 --patch 45:0xc=0.0 --keyed 46:0=12 --keyed 47:0=16 --keyed "
             "48:0=16 --keyed 50:0=128 --keyed 51:0=128"},
            // As Half (list b1 at UD5+0x1A0, records b46 at UD5+0x1C0, 2x2-tile workgroups so the list steps by 2).
            {"CS_TraceShadowRays_Quarter_2d98e5c6",
             "--groups 4x1x1 --tlas 5:0x60 --patch 0:0x88=0 --patch 0:0x50=4,16 --patch 0:0xc4=0.0 --patch "
             "1:0=0,2,4096,4098 --patch 3:0=0.0,0.0,-3.0 --patch 3:0x18=0x10000000 --patch 3:0x54=0 --patch 3:0x60=0 "
             "--patch 3:0x68=0,0x200000 --patch 5:0=0,0 --patch 2:0@16=0 --patch "
             "4:0x8=1.0,0.0,1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0 --patch 4:0x44=32.0,32.0,0.03125,0.03125 --patch "
             "12:0@16=0.5 --patch 10:4@16=0.5,0.5,0.5 --patch 11:12@16=0.0 --patch 8:4@16=0.0 --patch 44:0=0,0,0,0,0 "
             "--patch 45:0xc=0.0 --keyed 46:0=12 --keyed 47:0=16 --keyed 48:0=16 --keyed 50:0=128 --keyed 51:0=128"},
            // As Half (list b2, 2x2-tile workgroups so the list steps by 2).
            {"CS_TraceShadowRays_Eighth_db2f6be8",
             "--groups 4x1x1 --tlas 5:0x60 --patch 0:0x88=0 --patch 0:0x50=4,16 --patch 0:0xc4=0.0 --patch "
             "2:0=0,2,4096,4098 --patch 3:0=0.0,0.0,-3.0 --patch 3:0x18=0x10000000 --patch 3:0x54=0 --patch 3:0x60=0 "
             "--patch 3:0x68=0,0x200000 --patch 1:0=0,0 --patch 5:0@16=0 --patch "
             "7:0x8=1.0,0.0,1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0 --patch 7:0x44=32.0,32.0,0.03125,0.03125 --patch "
             "10:0@16=0.5 --patch 12:4@16=0.5,0.5,0.5 --patch 11:12@16=0.0 --patch 9:4@16=0.0 --patch 44:0=0,0,0,0,0 "
             "--patch 45:0xc=0.0 --keyed 46:0=12 --keyed 47:0=16 --keyed 48:0=16 --keyed 50:0=128 --keyed 51:0=128"},
            // As Half (list b1 at UD5+0x1A0, view b14, depth b9, normal b7, material b6; append bindings b45..b52).
            {"CS_TraceShadowRays_FullAdaptive_ae7b9cf0",
             "--groups 16x1x1 --tlas 5:0x60 --patch 0:0x88=0 --patch 0:0x50=4,16 --patch 0:0xc4=0.0 --patch "
             "1:0=0,1,2,3,2048,2049,2050,2051,4096,4097,4098,4099,6144,6145,6146,6147 --patch 3:0=0.0,0.0,-3.0 --patch "
             "3:0x18=0x10000000 --patch 3:0x54=0 --patch 3:0x60=0 --patch 3:0x68=0,0x200000 --patch 4:0=0,0 --patch "
             "2:0@16=0 --patch 14:0x8=1.0,0.0,1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0 --patch "
             "14:0x44=32.0,32.0,0.03125,0.03125 --patch 9:0@16=0.5 --patch 7:4@16=0.5,0.5,0.5 --patch 6:12@16=0.0 "
             "--patch 11:4@16=0.0 --patch 45:0=0,0,0,0,0 --patch 46:0xc=0.0 --keyed 47:0=12 --keyed 48:0=16 --keyed "
             "49:0=16 --keyed 51:0=128 --keyed 52:0=128"},
            // As Half (wave64, list b2 at UD5+0x1A0, view b14, depth b9, normal b6, material b7).
            {"CS_TraceShadowRays_Full_457a0336",
             "--groups 16x1x1 --tlas 5:0x60 --patch 0:0x88=0 --patch 0:0x50=4,16 --patch 0:0xc4=0.0 --patch "
             "2:0=0,1,2,3,2048,2049,2050,2051,4096,4097,4098,4099,6144,6145,6146,6147 --patch 3:0=0.0,0.0,-3.0 --patch "
             "3:0x18=0x10000000 --patch 3:0x54=0 --patch 3:0x60=0 --patch 3:0x68=0,0x200000 --patch 1:0=0,0 --patch "
             "5:0@16=0 --patch 14:0x8=1.0,0.0,1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0 --patch "
             "14:0x44=32.0,32.0,0.03125,0.03125 --patch 9:0@16=0.5 --patch 6:4@16=0.5,0.5,0.5 --patch 7:12@16=0.0 "
             "--patch 11:4@16=0.0 --patch 44:0=0,0,0,0,0 --patch 45:0xc=0.0 --keyed 46:0=12 --keyed 47:0=16 --keyed "
             "48:0=16 --keyed 50:0=128 --keyed 51:0=128"},
            // Half's inputs on the compact layout: tile list b1 = (previous slot 0, x | y << 11); counter b25,
            // threshold b29[3], records b26, tile image b30, atlas b27/b28 (zeroed: the checkerboard writes half of
            // each row); pixels cover x < 0 only, so the scene moves to x - 1; b4 0x1FC = 0 disables the light's clip
            // box.
            {"CS_TraceShadowRays_Checkerboard_c568be8a",
             "--groups 16x1x1 --tlas 5:0x60 --patch 12:0x50=4,16 --patch 12:0x88=0 --patch 12:0xc4=0.0 --patch 1:0@8=0 "
             "--patch 1:4@8=#%4|#/4<<11 --patch 4:0=0.0,0.0,-3.0 --patch 4:0x18=0x10000000 --patch 4:0x54=0 --patch "
             "4:0x60=0 --patch 4:0x68=0,0x200000 --patch 4:0x1fc=0 --patch 24:0=0,0 --patch "
             "0:0x8=1.0,0.0,1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0 --patch 0:0x44=32.0,32.0,0.03125,0.03125 --patch "
             "5:0@16=0.5 --patch 7:4@16=0.5,0.5,0.5 --patch 6:12@16=0.0 --patch 11:4@16=0.0 --patch 25:0=0,0,0,0,0 "
             "--patch 29:0xc=0.0 --patch 27:0@16=0,0,0,0 --patch 28:0@16=0,0,0,0 --keyed 26:0=12 --keyed 30:0=16 "
             "--keyed 27:0=128 --keyed 28:0=128 --scene-offset -1.0,0.0,0.0"},
            // As Checkerboard (b9 = b0, b3 light, depth b4, normal b6, material b5).
            {"CS_TraceShadowRays_Fullres_f554d195",
             "--groups 16x1x1 --tlas 5:0x60 --patch 9:0x50=4,16 --patch 9:0x88=0 --patch 9:0xc4=0.0 --patch 1:0@8=0 "
             "--patch 1:4@8=#%4|#/4<<11 --patch 3:0=0.0,0.0,-3.0 --patch 3:0x18=0x10000000 --patch 3:0x54=0 --patch "
             "3:0x60=0 --patch 3:0x68=0,0x200000 --patch 3:0x1fc=0 --patch 24:0=0,0 --patch "
             "0:0x8=1.0,0.0,1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0 --patch 0:0x44=32.0,32.0,0.03125,0.03125 --patch "
             "4:0@16=0.5 --patch 6:4@16=0.5,0.5,0.5 --patch 5:12@16=0.0 --patch 18:4@16=0.0 --patch 25:0=0,0,0,0,0 "
             "--patch 29:0xc=0.0 --patch 27:0@16=0,0,0,0 --patch 28:0@16=0,0,0,0 --keyed 26:0=12 --keyed 30:0=16 "
             "--keyed 27:0=128 --keyed 28:0=128 --scene-offset -1.0,0.0,0.0"},
            // 256 particles (count b2, offset b3 = 0): previous position b5 at z = -3, current b1 at z = 3 with
            // the life fields that keep them alive; emitter b8 loops off; hits pass the geometry table check
            // (b10 dwords 1/2 = 0 = b16 0x710) and change the particle written back to b1.
            {"CS_CollisionRaytraced_2776e795",
             "--groups 4 --tlas 5:0x60 --format 2=r32u --patch 2:0@4=256 --patch 3:8@12=0 --patch "
             "8:0x37c@1420=-1.0,2.0 --patch 8:0x4e4@1420=0 --patch 11:0xd0=0.0,0.0,0.0,0 --patch "
             "5:0@12=#%16*0.25,#/16%16*0.25,-3.0 --patch "
             "1:0@96=#%16*0.25,#/16%16*0.25,3.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0,0.5,0.0,0,0,0,0.0,0.0 "
             "--scene-offset 2.0,2.0,0.0 --patch 10:4@116=0,0 --patch 16:0x710=0"},
            // Tile list b3 (UD5+0x20; 0x10000-packed x/y base) and cb b1 0x0..0x50 all 1.0 (no jitter, 16x16 tile over
            // 8 workgroups); VBuffer word b0 0x80800800 (bit 31, normal +z) with depth b5 1.0 and camera rows b4 put
            // the origins on z = -3, and the reflected rays go +z. The reprojection matrix b14 0x160 fails, so v22 = 0.
            // Traversal 0 needs UD6 == 2 (random, seed-dependent); hit lanes retrace against UD5+0xC0 (traversal 2).
            {"CS_RaytraceVBuffer_ShaderBinning_cc9d9f89",
             "--serial --seeds 1 --groups 8x1x1 --tlas 5:0x60,5:0xC0 --patch 1:0=1.0 --patch 1:0x10=1.0 --patch 1:0x20=1.0 --patch 1:0x30=1.0 --patch 1:0x40=1.0 --patch 1:0x50=1.0 --patch 3:0=0 --patch 2:0=0 --patch 0:0@16=0x80800800 --patch 5:0@16=1.0 --patch 4:0x10=3.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 4:0x4c=0.0625,0.0625 --patch 14:0x160=0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0"},
            // Same layout as ShaderBinning (matrix b13), with near/far/second TLASes at UD5 0x40/0x60/0xC0.
            {"CS_RaytraceVBuffer_ShaderBinning_WithFar_cc9d9f89",
             "--serial --seeds 1 --groups 8x1x1 --tlas 5:0x40,5:0x60,5:0xC0 --patch 1:0=1.0 --patch 1:0x10=1.0 --patch 1:0x20=1.0 --patch 1:0x30=1.0 --patch 1:0x40=1.0 --patch 1:0x50=1.0 --patch 3:0=0 --patch 2:0=0 --patch 0:0@16=0x80800800 --patch 5:0@16=1.0 --patch 4:0x10=3.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 4:0x4c=0.0625,0.0625 --patch 13:0x160=0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0"},
            // Ray bins: b0/b1 word per workgroup = count (bits 27+, 0 = all 32 lanes) | base 32 * k; pixel list b2/b3
            // packs x | y << 16 over 16x16 pixels. Then as ShaderBinning: word b4, depth b7, camera b6, cb b5, matrix
            // b16.
            {"CS_RaytraceVBuffer_RayBinning_ShaderBinning_Shared_507353b4",
             "--serial --seeds 1 --groups 8x1x1 --tlas 5:0x80,5:0xE0 --patch 5:0=1.0 --patch 5:0x10=1.0 --patch 5:0x20=1.0 --patch 5:0x30=1.0 --patch 5:0x40=1.0 --patch 5:0x50=1.0 --patch 0:0@4=#<<5 --patch 1:0@4=#<<5 --patch 2:0@4=#%16|#/16<<16 --patch 3:0@4=#%16|#/16<<16 --patch 4:0@16=0x80800800 --patch 7:0@16=1.0 --patch 6:0x10=3.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 6:0x4c=0.0625,0.0625 --patch 16:0x160=0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0"},
            // Same layout as RayBinning_Shared (ShortStack walks); the hit lanes retrace against the UD5+0xE0 TLAS.
            {"CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_ca043b62",
             "--serial --seeds 1 --groups 8x1x1 --tlas 5:0x80,5:0xE0 --patch 5:0=1.0 --patch 5:0x10=1.0 --patch 5:0x20=1.0 --patch 5:0x30=1.0 --patch 5:0x40=1.0 --patch 5:0x50=1.0 --patch 0:0@4=#<<5 --patch 1:0@4=#<<5 --patch 2:0@4=#%16|#/16<<16 --patch 3:0@4=#%16|#/16<<16 --patch 4:0@16=0x80800800 --patch 7:0@16=1.0 --patch 6:0x10=3.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 6:0x4c=0.0625,0.0625 --patch 16:0x160=0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0"},
            // As RayBinning_Shared (matrix b15) with TLASes at UD5 0x20/0x80/0xE0; plain and Mixed WithFar share it.
            {"CS_RaytraceVBuffer_RayBinning_ShaderBinning_Shared_WithFar_507353b4",
             "--serial --seeds 1 --groups 8x1x1 --tlas 5:0x20,5:0x80,5:0xE0 --patch 5:0=1.0 --patch 5:0x10=1.0 --patch 5:0x20=1.0 --patch 5:0x30=1.0 --patch 5:0x40=1.0 --patch 5:0x50=1.0 --patch 0:0@4=#<<5 --patch 1:0@4=#<<5 --patch 2:0@4=#%16|#/16<<16 --patch 3:0@4=#%16|#/16<<16 --patch 4:0@16=0x80800800 --patch 7:0@16=1.0 --patch 6:0x10=3.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 6:0x4c=0.0625,0.0625 --patch 15:0x160=0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0"},
            {"CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar_ca043b62",
             "--serial --seeds 1 --groups 8x1x1 --tlas 5:0x20,5:0x80,5:0xE0 --patch 5:0=1.0 --patch 5:0x10=1.0 --patch 5:0x20=1.0 --patch 5:0x30=1.0 --patch 5:0x40=1.0 --patch 5:0x50=1.0 --patch 0:0@4=#<<5 --patch 1:0@4=#<<5 --patch 2:0@4=#%16|#/16<<16 --patch 3:0@4=#%16|#/16<<16 --patch 4:0@16=0x80800800 --patch 7:0@16=1.0 --patch 6:0x10=3.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 6:0x4c=0.0625,0.0625 --patch 15:0x160=0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0"},
            // RTShadowTrace32 _Tiled (bfd3b062), normal-depth path: tiles from the b4+0x780 list with flag 0x80; depth
            // (UD5+0xE0) 0 in tile row 0 (sky path) and 0.5 in row 1 (normal path); the history depth (UD4+0x5A0)
            // equals it only in tile column 1, so both temporal branches run; material word bit 13 (UD4+0x100) and a
            // back-face wall 0.13-0.36 in front of the origins (scene x2, moved to z + 5.2) take the near-hit
            // continuation; misses go to the far TLAS (UD5+0x20). --serial: both 8x4 workgroups of an 8x8 tile store
            // per-tile texels.
            {"CS_RTShadowTrace32HQ_Tiled_bfd3b062",
             "--groups 32x1x1 --tlas 5:0x60,5:0x20 --patch 1:0=0 --patch 3:0=0 --patch 2:0=0x800000,0x800001,0x800100,0x800101 --patch 4:0=0x800000,0x800001,0x800100,0x800101 --patch 0:8=10.0,9.0,6.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 0:68=32.0,32.0,0.03125,0.03125 --patch 15:8=-0.2 --patch 15:0x18=-0.1 --patch 15:0x28=-0.975 --patch 9:0xb8=1.0,1.0 --patch 9:0xc8=1.0,1.0 --patch 27:0xd0=0,0,0,0,0,0,0,0 --patch 27:0x100=1000.0,2000.0 --patch 6:0@16=#/512%2*0.5 --patch 10:0@16=100.0,100.0 --patch 8:0@16=#/16%2*0.5 --patch 41:0@116=0x2000 --scene-scale 2.0 --scene-offset 0,0,5.196 --serial"},
            {"TemporalHQ_OneOver2RPP_Tiled_bfd3b062",
             "--groups 16x1x1 --tlas 5:0x60,5:0x20 --patch 1:0=0 --patch 3:0=0 --patch 2:0=0x800000,0x800001,0x800100,0x800101 --patch 4:0=0x800000,0x800001,0x800100,0x800101 --patch 0:8=10.0,9.0,6.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 0:68=32.0,32.0,0.03125,0.03125 --patch 15:8=-0.2 --patch 15:0x18=-0.1 --patch 15:0x28=-0.975 --patch 5:0xb8=1.0,1.0 --patch 5:0xc8=1.0,1.0 --patch 27:0xd0=0,0,0,0,0,0,0,0 --patch 27:0x100=1000.0,2000.0 --patch 7:0@16=#/512%2*0.5 --patch 10:0@16=100.0,100.0 --patch 9:0@16=#/16%2*0.5 --patch 41:0@116=0x2000 --scene-scale 2.0 --scene-offset 0,0,5.196 --serial"},
            {"TemporalHQ_Tiled_bfd3b062",
             "--groups 32x1x1 --tlas 5:0x60,5:0x20 --patch 1:0=0 --patch 3:0=0 --patch 2:0=0x800000,0x800001,0x800100,0x800101 --patch 4:0=0x800000,0x800001,0x800100,0x800101 --patch 0:8=10.0,9.0,6.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 0:68=32.0,32.0,0.03125,0.03125 --patch 15:8=-0.2 --patch 15:0x18=-0.1 --patch 15:0x28=-0.975 --patch 9:0xb8=1.0,1.0 --patch 9:0xc8=1.0,1.0 --patch 27:0xd0=0,0,0,0,0,0,0,0 --patch 27:0x100=1000.0,2000.0 --patch 6:0@16=#/512%2*0.5 --patch 10:0@16=100.0,100.0 --patch 8:0@16=#/16%2*0.5 --patch 41:0@116=0x2000 --scene-scale 2.0 --scene-offset 0,0,5.196 --serial"},
            // As above at 1/4 and 1/8 rays per pixel (one workgroup per 16x8 pixels, no shared tile texels): unscaled
            // scene moved to z + 1.17 so the z = lo wall is the back face just in front of the origins.
            {"OneOver4RPP_Tiled_bfd3b062",
             "--groups 8x1x1 --tlas 5:0x60,5:0x20 --patch 1:0=0 --patch 3:0=0 --patch 2:0=0x800000,0x800001,0x800100,0x800101 --patch 4:0=0x800000,0x800001,0x800100,0x800101 --patch 0:8=10.0,9.0,6.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 0:68=32.0,32.0,0.03125,0.03125 --patch 15:8=-0.2 --patch 15:0x18=-0.1 --patch 15:0x28=-0.975 --patch 5:0xb8=1.0,1.0 --patch 5:0xc8=1.0,1.0 --patch 27:0xd0=0,0,0,0,0,0,0,0 --patch 27:0x100=1000.0,2000.0 --patch 7:0@16=#/512%2*0.5 --patch 10:0@16=100.0,100.0 --patch 9:0@16=#/16%2*0.5 --patch 40:0@116=0x2000 --scene-offset 0,0,1.17"},
            {"OneOver8RPP_Tiled_bfd3b062",
             "--groups 4x1x1 --tlas 5:0x60,5:0x20 --patch 1:0=0 --patch 2:0=0 --patch 3:0=0x800000,0x800001,0x800100,0x800101 --patch 4:0=0x800000,0x800001,0x800100,0x800101 --patch 0:8=10.0,9.0,6.0,0.0,0.0,0.0,3.0,0.0,0.0,0.0,-3.0 --patch 0:68=32.0,32.0,0.03125,0.03125 --patch 15:8=-0.2 --patch 15:0x18=-0.1 --patch 15:0x28=-0.975 --patch 5:0xb8=1.0,1.0 --patch 5:0xc8=1.0,1.0 --patch 27:0xd0=0,0,0,0,0,0,0,0 --patch 27:0x100=1000.0,2000.0 --patch 7:0@16=#/512%2*0.5 --patch 10:0@16=100.0,100.0 --patch 9:0@16=#/16%2*0.5 --patch 39:0@116=0x2000 --scene-offset 0,0,1.17"},
            // FarOnly (878e50eb): the far-camera rows of the old recipe, far TLAS only, same depth / history split; no
            // continuation traversals exist. --serial on the full-res and 1/2-rate programs (shared per-tile texels).
            {"CS_RTShadowTrace32HQ_TiledFarOnly_878e50eb",
             "--groups 32x1x1 --tlas 5:0x20 --patch 1:0=0 --patch 3:0=0 --patch 2:0=0x800000,0x800001,0x800100,0x800101 --patch 4:0=0x800000,0x800001,0x800100,0x800101 --patch 0:8=2000.0,9.0,0.03,0.0,0.0,0.0,0.015,0.0,0.0,0.0,-0.015 --patch 0:68=32.0,32.0,0.03125,0.03125 --patch 15:8=-0.2 --patch 15:0x18=-0.1 --patch 15:0x28=-0.975 --patch 9:0xb8=1.0,1.0 --patch 9:0xc8=1.0,1.0 --patch 27:0xd0=0,0,0,0,0,0,0,0 --patch 27:0x100=1000.0,2000.0 --patch 6:0@16=#/512%2*0.5 --patch 10:0@16=100.0,100.0 --patch 8:0@16=#/16%2*0.5 --patch 40:0@116=0x2000 --serial"},
            {"TemporalHQ_TiledFarOnly_878e50eb",
             "--groups 32x1x1 --tlas 5:0x20 --patch 1:0=0 --patch 3:0=0 --patch 2:0=0x800000,0x800001,0x800100,0x800101 --patch 4:0=0x800000,0x800001,0x800100,0x800101 --patch 0:8=2000.0,9.0,0.03,0.0,0.0,0.0,0.015,0.0,0.0,0.0,-0.015 --patch 0:68=32.0,32.0,0.03125,0.03125 --patch 15:8=-0.2 --patch 15:0x18=-0.1 --patch 15:0x28=-0.975 --patch 9:0xb8=1.0,1.0 --patch 9:0xc8=1.0,1.0 --patch 27:0xd0=0,0,0,0,0,0,0,0 --patch 27:0x100=1000.0,2000.0 --patch 6:0@16=#/512%2*0.5 --patch 10:0@16=100.0,100.0 --patch 8:0@16=#/16%2*0.5 --patch 40:0@116=0x2000 --serial"},
            {"OneOver2RPP_TiledFarOnly_878e50eb",
             "--groups 16x1x1 --tlas 5:0x20 --patch 1:0=0 --patch 3:0=0 --patch 2:0=0x800000,0x800001,0x800100,0x800101 --patch 4:0=0x800000,0x800001,0x800100,0x800101 --patch 0:8=2000.0,9.0,0.03,0.0,0.0,0.0,0.015,0.0,0.0,0.0,-0.015 --patch 0:68=32.0,32.0,0.03125,0.03125 --patch 15:8=-0.2 --patch 15:0x18=-0.1 --patch 15:0x28=-0.975 --patch 5:0xb8=1.0,1.0 --patch 5:0xc8=1.0,1.0 --patch 27:0xd0=0,0,0,0,0,0,0,0 --patch 27:0x100=1000.0,2000.0 --patch 7:0@16=#/512%2*0.5 --patch 10:0@16=100.0,100.0 --patch 9:0@16=#/16%2*0.5 --patch 40:0@116=0x2000 --serial"},
            {"OneOver4RPP_TiledFarOnly_878e50eb",
             "--groups 8x1x1 --tlas 5:0x20 --patch 1:0=0 --patch 3:0=0 --patch 2:0=0x800000,0x800001,0x800100,0x800101 --patch 4:0=0x800000,0x800001,0x800100,0x800101 --patch 0:8=2000.0,9.0,0.03,0.0,0.0,0.0,0.015,0.0,0.0,0.0,-0.015 --patch 0:68=32.0,32.0,0.03125,0.03125 --patch 16:8=-0.2 --patch 16:0x18=-0.1 --patch 16:0x28=-0.975 --patch 5:0xb8=1.0,1.0 --patch 5:0xc8=1.0,1.0 --patch 27:0xd0=0,0,0,0,0,0,0,0 --patch 27:0x100=1000.0,2000.0 --patch 7:0@16=#/512%2*0.5 --patch 10:0@16=100.0,100.0 --patch 9:0@16=#/16%2*0.5 --patch 39:0@116=0x2000"},
            {"OneOver8RPP_TiledFarOnly_878e50eb",
             "--groups 4x1x1 --tlas 5:0x20 --patch 1:0=0 --patch 2:0=0 --patch 3:0=0x800000,0x800001,0x800100,0x800101 --patch 4:0=0x800000,0x800001,0x800100,0x800101 --patch 0:8=2000.0,9.0,0.03,0.0,0.0,0.0,0.015,0.0,0.0,0.0,-0.015 --patch 0:68=32.0,32.0,0.03125,0.03125 --patch 16:8=-0.2 --patch 16:0x18=-0.1 --patch 16:0x28=-0.975 --patch 5:0xb8=1.0,1.0 --patch 5:0xc8=1.0,1.0 --patch 27:0xd0=0,0,0,0,0,0,0,0 --patch 27:0x100=1000.0,2000.0 --patch 7:0@16=#/512%2*0.5 --patch 11:0@16=100.0,100.0 --patch 9:0@16=#/16%2*0.5 --patch 39:0@116=0x2000"},
        };

        struct Options
        {
            std::filesystem::path input{};
            std::string name_filter{};
            std::optional<std::filesystem::path> names_file{};
            std::string device{};
            std::optional<std::filesystem::path> json_out{};
            std::vector<Candidate> candidates{Candidate::emulated, Candidate::cut, Candidate::lift};
            std::vector<rt::SceneMode> scenes{rt::SceneMode::clean, rt::SceneMode::edges, rt::SceneMode::empty};
            uint64_t seed{1};
            uint32_t seeds{16}; // tried from `seed` on
            uint32_t report{8}; // mismatches printed per output
            std::string dump_dir{};  // outputs per scene and run, candidates' SPIR-V (dumpOutputs, dumpFile)
            uint32_t sample_rays{0}; // logged rays of the clean reference run printed, with the CPU walk
            bool describe{false};
            bool box16{false};
            bool recipes{true}; // the built-in inputs of a program without --groups / --tlas / --patch
            Inputs inputs{};
            bool device_local{false};
            uint32_t address_table_padding{0};
            uint32_t time_repeats{0}; // --time: dispatches timed per candidate and scene after the comparison
            std::optional<std::array<uint32_t, 3>> time_groups{};
        };

        bool isInputOption(std::string_view arg)
        {
            return arg == "--groups" || arg == "--tlas" || arg == "--patch" || arg == "--format" || arg == "--keyed" ||
                   arg == "--scene-scale" || arg == "--scene-offset";
        }

        bool parseInputOption(std::string_view arg, std::string_view v, Inputs& in)
        {
            if (arg == "--groups")
            {
                std::array<uint32_t, 3> g{};
                if (!parseDiffGroups(v, g)) return false;
                in.groups = g;
                return true;
            }
            if (arg == "--patch") return parseDiffPatch(v, in.patches.emplace_back());
            const auto parseFloat = [](std::string_view w, float& out) {
                const auto [end, ec] = std::from_chars(w.data(), w.data() + w.size(), out);
                return ec == std::errc{} && end == w.data() + w.size();
            };
            if (arg == "--scene-scale") return parseFloat(v, in.place.scale) && in.place.scale > 0.0f;
            if (arg == "--scene-offset")
            {
                std::vector<float> xyz;
                if (!parseDiffList(v, xyz, parseFloat) || xyz.size() != 3u) return false;
                std::copy(xyz.begin(), xyz.end(), in.place.offset.begin());
                return true;
            }
            if (arg == "--keyed")
            {
                // B[:OFF]=BYTES
                Keyed k{};
                const size_t eq = v.find('='), colon = v.find(':');
                if (eq == std::string_view::npos || !parseDiffNumber(v.substr(eq + 1), k.bytes) || k.bytes == 0u) return false;
                if (colon != std::string_view::npos && colon < eq)
                {
                    if (!parseDiffNumber(v.substr(colon + 1, eq - colon - 1), k.offset)) return false;
                }
                if (!parseDiffNumber(v.substr(0, std::min(colon, eq)), k.binding)) return false;
                in.keyed.push_back(k);
                return true;
            }
            if (arg == "--format")
            {
                const size_t eq = v.find('=');
                DiffEnvLayout::TypedFormat f{};
                if (eq == std::string_view::npos || !parseDiffNumber(v.substr(0, eq), f.binding) ||
                    !parseDiffFormat(v.substr(eq + 1), f))
                {
                    return false;
                }
                in.typed_formats.push_back(f);
                return true;
            }
            std::vector<std::pair<uint32_t, uint32_t>> slots;
            const bool ok = parseDiffList(v, slots, [](std::string_view s, std::pair<uint32_t, uint32_t>& p) {
                const size_t colon = s.find(':');
                return colon != std::string_view::npos && parseDiffNumber(s.substr(0, colon), p.first) &&
                       parseDiffNumber(s.substr(colon + 1), p.second) && p.first < shader::kComputeUserDataDwords &&
                       p.second % 4u == 0u;
            });
            in.tlas_slots.insert(in.tlas_slots.end(), slots.begin(), slots.end());
            return ok;
        }

        // The inputs a program runs with: the command line's, or else its recipe's.
        Inputs programInputs(const Options& opt, std::string_view name, std::string& recipe)
        {
            if (opt.inputs.given() || !opt.recipes) return opt.inputs;
            for (const Recipe& r : kRecipes)
            {
                if (name.find(r.program) == std::string_view::npos) continue;
                Inputs in{};
                std::string_view rest = r.args;
                while (!rest.empty())
                {
                    const size_t a_end = rest.find(' ');
                    const std::string_view arg = rest.substr(0, a_end);
                    rest = a_end == std::string_view::npos ? std::string_view{} : rest.substr(a_end + 1);
                    if (arg == "--serial")
                    {
                        in.serial = true;
                        continue;
                    }
                    const size_t v_end = rest.find(' ');
                    const std::string_view v = rest.substr(0, v_end);
                    rest = v_end == std::string_view::npos ? std::string_view{} : rest.substr(v_end + 1);
                    uint32_t seeds = 0;
                    if (arg == "--seeds" && parseDiffNumber(v, seeds) && seeds != 0u)
                    {
                        in.seeds = seeds;
                        continue;
                    }
                    if (!isInputOption(arg) || !parseInputOption(arg, v, in))
                    {
                        recipe = "bad recipe: " + std::string(r.args);
                        return {};
                    }
                }
                recipe = r.args;
                return in;
            }
            return opt.inputs;
        }

        // A descriptor slot the program loads words of: where its table pointer is and where in the table.
        struct Slot
        {
            uint32_t user_data_dword{0};
            uint32_t offset{0};
            uint32_t binding{0};
            bool operator==(const Slot& o) const noexcept
            {
                return user_data_dword == o.user_data_dword && offset == o.offset;
            }
        };

        std::vector<Slot> descriptorWordSlots(const shader::ResourcePlan& plan)
        {
            std::vector<Slot> slots;
            for (const auto& [offset, info] : plan.inst_map)
            {
                if (!info.loads_descriptor_words) continue;
                const shader::ResourceBinding* b = plan.findBinding(info.binding);
                if (b == nullptr || b->is_root_descriptor || b->is_array) continue;
                const Slot s{b->user_data_dword, b->table_offset_bytes, b->binding};
                if (std::find(slots.begin(), slots.end(), s) == slots.end()) slots.push_back(s);
            }
            std::sort(slots.begin(), slots.end(), [](const Slot& a, const Slot& b) {
                return std::pair(a.user_data_dword, a.offset) < std::pair(b.user_data_dword, b.offset);
            });
            return slots;
        }

        constexpr uint32_t kTableBytes = 0x1000;

        // Guest memory and user data of one run: a descriptor table for every user-data dword in `slots` and
        // `tlas`, the acceleration structure image and, for the reference, the ray log. Descriptor words of
        // bound resources (`slots`) are poison. The TLAS SRV goes into the `tlas` slots, or without any into every
        // other 16-byte slot: programs read it with plain loads the resource analysis does not name.
        DiffEnvLayout makeLayout(std::span<const Slot> slots, std::span<const Slot> tlas, const rt::GuestBvh& bvh,
                                 size_t ray_log_bytes, const Inputs& in)
        {
            DiffEnvLayout layout{};
            layout.device_local = in.device_local;
            layout.address_table_padding = in.address_table_padding;
            layout.patches = in.patches;
            layout.typed_formats = in.typed_formats;
            std::vector<uint32_t> dwords;
            for (const auto* set : {&slots, &tlas})
            {
                for (const Slot& s : *set) dwords.push_back(s.user_data_dword);
            }
            std::sort(dwords.begin(), dwords.end());
            dwords.erase(std::unique(dwords.begin(), dwords.end()), dwords.end());
            const auto desc = rt::tlasDescriptor(bvh.tlas_va);
            for (const uint32_t dword : dwords)
            {
                DiffGuestRegion& g = layout.guest.emplace_back();
                g.va = kTableVa + kTableStride * dword;
                g.words.resize(kTableBytes / 4u);
                for (size_t w = 0; w < g.words.size(); ++w) g.words[w] = kPoison | static_cast<uint32_t>(w & 0xFFFFu);
                if (tlas.empty())
                {
                    for (uint32_t at = 0; at < kTableBytes; at += 16u)
                    {
                        const bool taken = std::any_of(slots.begin(), slots.end(), [&](const Slot& s) {
                            return s.user_data_dword == dword && at + 16u > s.offset && at < s.offset + 32u;
                        });
                        if (!taken) std::copy(desc.begin(), desc.end(), g.words.begin() + at / 4u);
                    }
                }
                for (const Slot& s : tlas)
                {
                    if (s.user_data_dword == dword && s.offset + 16u <= kTableBytes)
                    {
                        std::copy(desc.begin(), desc.end(), g.words.begin() + s.offset / 4u);
                    }
                }
                layout.user_data.emplace_back(dword, static_cast<uint32_t>(g.va));
            }
            layout.guest.push_back({bvh.base_va, bvh.words, {}});
            if (ray_log_bytes != 0u)
            {
                layout.guest.push_back({shader::tir::kRayLogVa, std::vector<uint32_t>(ray_log_bytes / 4u, 0u), kRayLogLabel});
            }
            return layout;
        }

        struct Mismatch
        {
            std::string output{};
            size_t offset{0}; // bytes
            uint32_t a{0};
            uint32_t b{0};
            int64_t x{-1}; // image outputs: the pixel
            int64_t y{-1};
            // The logged rays of the invocation that maps to the pixel when pixel = dispatch thread.
            std::vector<std::pair<uint32_t, shader::tir::RayLogEntry>> rays{};
            std::vector<rt::Hit> cpu{}; // the CPU walk of each of those rays
        };

        struct Comparison
        {
            size_t dwords{0};      // compared
            size_t differing{0};   // dwords
            size_t pixels{0};      // image pixels with a differing dword
            // Differing dwords that are finite floats within kNear of each other (relative, absolute below 1): the
            // precision of a native intersection's distances and barycentrics against the RDNA2 model.
            size_t near{0};
            std::vector<Mismatch> shown{};
            struct Output
            {
                std::string label;
                size_t differing; // dwords
                size_t dwords;
            };
            std::vector<Output> outputs{}; // those that differ
        };

        constexpr float kNear = 0x1p-18f;

        bool floatNear(uint32_t a, uint32_t b) noexcept
        {
            const float x = std::bit_cast<float>(a), y = std::bit_cast<float>(b);
            if (!std::isfinite(x) || !std::isfinite(y)) return false;
            return std::fabs(x - y) <= kNear * std::max({1.0f, std::fabs(x), std::fabs(y)});
        }

        const DiffOutput* findOutput(const std::vector<DiffOutput>& outs, std::string_view label)
        {
            for (const DiffOutput& o : outs)
            {
                if (o.label == label) return &o;
            }
            return nullptr;
        }

        uint32_t word(const DiffOutput& o, size_t w) noexcept
        {
            uint32_t v;
            std::memcpy(&v, o.bytes.data() + w * 4u, sizeof(v));
            return v;
        }

        struct Dispatch
        {
            std::array<uint32_t, 3> groups{};
            std::array<uint32_t, 3> size{}; // threads per workgroup
        };

        // Sorts the records of the keyed outputs, so that two runs compare equal when they appended the same records
        // in another order. Mismatch offsets in those outputs are then positions in the sorted records.
        void sortKeyed(std::vector<DiffOutput>& outs, std::span<const Keyed> keyed)
        {
            for (const Keyed& k : keyed)
            {
                const std::string label = "b" + std::to_string(k.binding);
                for (DiffOutput& o : outs)
                {
                    if (o.label != label || o.bytes.size() <= k.offset) continue;
                    const size_t n = (o.bytes.size() - k.offset) / k.bytes;
                    std::vector<std::vector<uint8_t>> records(n);
                    uint8_t* at = o.bytes.data() + k.offset;
                    for (size_t r = 0; r < n; ++r) records[r].assign(at + r * k.bytes, at + (r + 1) * k.bytes);
                    std::sort(records.begin(), records.end());
                    for (size_t r = 0; r < n; ++r) std::copy(records[r].begin(), records[r].end(), at + r * k.bytes);
                }
            }
        }

        // Every output but the ray log, bit for bit (no NaN folding: a lift must reproduce the payloads).
        Comparison compare(const std::vector<DiffOutput>& ref, const std::vector<DiffOutput>& cand, uint32_t report,
                           const Dispatch& d, const rt::GuestBvh& bvh)
        {
            Comparison c{};
            const DiffOutput* log = findOutput(ref, std::string("guest.") + kRayLogLabel);
            for (const DiffOutput& a : ref)
            {
                if (&a == log) continue;
                const DiffOutput* b = findOutput(cand, a.label);
                const size_t words = a.bytes.size() / 4u;
                c.dwords += words;
                if (b == nullptr || b->bytes.size() != a.bytes.size())
                {
                    c.differing += words;
                    c.outputs.push_back({a.label, words, words});
                    c.shown.push_back({a.label + " (missing in the candidate)"});
                    continue;
                }
                const size_t differing_before = c.differing;
                uint32_t shown = 0;
                size_t last_texel = SIZE_MAX;
                // Near floats are listed only when nothing else differs.
                bool only_near = true;
                for (size_t w = 0; w < words && only_near; ++w)
                {
                    const uint32_t va = word(a, w), vb = word(*b, w);
                    only_near = va == vb || floatNear(va, vb);
                }
                for (size_t w = 0; w < words; ++w)
                {
                    const uint32_t va = word(a, w), vb = word(*b, w);
                    if (va == vb) continue;
                    ++c.differing;
                    const bool near = floatNear(va, vb);
                    if (near) ++c.near;
                    const size_t texel = a.texel_bytes != 0u ? w * 4u / a.texel_bytes : SIZE_MAX;
                    if (texel != SIZE_MAX && texel != last_texel) ++c.pixels;
                    const bool new_texel = texel != last_texel;
                    last_texel = texel;
                    if (shown >= report || (texel != SIZE_MAX && !new_texel) || (near && !only_near)) continue;
                    ++shown;
                    Mismatch m{a.label, w * 4u, va, vb};
                    if (texel != SIZE_MAX && a.width != 0u)
                    {
                        m.x = static_cast<int64_t>(texel % a.width);
                        m.y = static_cast<int64_t>(texel / a.width);
                    }
                    // pixel = dispatch thread: the invocation (x, y) of a 2D dispatch.
                    if (log != nullptr && m.x >= 0)
                    {
                        const auto x = static_cast<uint32_t>(m.x), y = static_cast<uint32_t>(m.y);
                        const uint32_t gx = x / d.size[0], gy = y / d.size[1];
                        if (gx < d.groups[0] && gy < d.groups[1])
                        {
                            const size_t inv = (size_t{gy} * shader::tir::kRayLogGroupsX + gx) * d.size[0] * d.size[1] * d.size[2] +
                                               size_t{y % d.size[1]} * d.size[0] + x % d.size[0];
                            for (uint32_t t = 0; t < shader::tir::kRayLogSlots; ++t)
                            {
                                const size_t at = (inv * shader::tir::kRayLogSlots + t) * sizeof(shader::tir::RayLogEntry);
                                if (at + sizeof(shader::tir::RayLogEntry) > log->bytes.size()) break;
                                shader::tir::RayLogEntry e{};
                                std::memcpy(&e, log->bytes.data() + at, sizeof(e));
                                if (e.stored == 0u) continue;
                                m.rays.emplace_back(t, e);
                                rt::Ray r{};
                                std::copy(std::begin(e.origin), std::end(e.origin), r.origin.begin());
                                std::copy(std::begin(e.dir), std::end(e.dir), r.dir.begin());
                                r.tmax = e.tmax;
                                m.cpu.push_back(rt::traceXdxr(bvh, r));
                            }
                        }
                    }
                    c.shown.push_back(std::move(m));
                }
                if (c.differing != differing_before) c.outputs.push_back({a.label, c.differing - differing_before, words});
            }
            return c;
        }

        // Logged traversals of any invocation: how many invocations stored a ray per traversal slot.
        std::array<uint32_t, shader::tir::kRayLogSlots> rayLogCounts(const std::vector<DiffOutput>& outs)
        {
            std::array<uint32_t, shader::tir::kRayLogSlots> n{};
            const DiffOutput* log = findOutput(outs, std::string("guest.") + kRayLogLabel);
            if (log == nullptr) return n;
            const size_t entries = log->bytes.size() / sizeof(shader::tir::RayLogEntry);
            for (size_t i = 0; i < entries; ++i)
            {
                uint32_t stored;
                std::memcpy(&stored, log->bytes.data() + i * sizeof(shader::tir::RayLogEntry) + 28u, sizeof(stored));
                n[i % shader::tir::kRayLogSlots] += stored != 0u;
            }
            return n;
        }

        std::string describeRay(uint32_t slot, const shader::tir::RayLogEntry& e, const rt::Hit& h);

        // The first `count` logged rays (invocation order), each with the CPU walk of the scene.
        void sampleRays(const std::vector<DiffOutput>& outs, const rt::GuestBvh& bvh, uint32_t count,
                        std::vector<std::string>& out)
        {
            const DiffOutput* log = findOutput(outs, std::string("guest.") + kRayLogLabel);
            if (log == nullptr) return;
            const size_t entries = log->bytes.size() / sizeof(shader::tir::RayLogEntry);
            for (size_t i = 0; i < entries && out.size() < count; ++i)
            {
                shader::tir::RayLogEntry e{};
                std::memcpy(&e, log->bytes.data() + i * sizeof(e), sizeof(e));
                if (e.stored == 0u) continue;
                rt::Ray r{};
                std::copy(std::begin(e.origin), std::end(e.origin), r.origin.begin());
                std::copy(std::begin(e.dir), std::end(e.dir), r.dir.begin());
                r.tmax = e.tmax;
                out.push_back("invocation " + std::to_string(i / shader::tir::kRayLogSlots) + " " +
                              describeRay(static_cast<uint32_t>(i % shader::tir::kRayLogSlots), e, rt::traceXdxr(bvh, r)));
            }
        }

        std::string hex32(uint32_t v)
        {
            char buf[16];
            std::snprintf(buf, sizeof(buf), "0x%08X", v);
            return buf;
        }

        std::string describeMismatch(const Mismatch& m)
        {
            std::string s = m.output;
            if (m.x >= 0)
            {
                s += " (" + std::to_string(m.x) + "," + std::to_string(m.y) + ")";
            }
            else
            {
                s += "+" + hexOffset(m.offset);
            }
            return s + " " + hex32(m.a) + " vs " + hex32(m.b);
        }

        std::string describeRay(uint32_t slot, const shader::tir::RayLogEntry& e, const rt::Hit& h)
        {
            char buf[320];
            std::snprintf(buf, sizeof(buf),
                          "traversal %u: origin (%.9g %.9g %.9g) dir (%.9g %.9g %.9g) tmax %.9g; CPU walk: ", slot,
                          e.origin[0], e.origin[1], e.origin[2], e.dir[0], e.dir[1], e.dir[2], e.tmax);
            std::string s = buf;
            if (!h.hit) return s + "miss";
            std::snprintf(buf, sizeof(buf), "instance %u geometry %u primitive %u t %.9g uv (%.9g %.9g)%s%s", h.instance,
                          h.geometry, h.primitive, h.t, h.u, h.v, h.tie ? ", tie" : "", h.near_edge ? ", near an edge" : "");
            return s + buf;
        }

        struct RunResult
        {
            rt::SceneMode scene{};
            Candidate candidate{};
            std::string status{}; // "identical", "different", or what failed
            bool expected{true};  // the self-check's expectation held
            bool declined{false}; // the lift did not take the program (status says why); no run
            // The lift's results follow the query's candidate order (RtCoverage::order_dependent): its outputs may
            // differ from the console's walk, which picks candidates in another order.
            bool order_dependent{false};
            Comparison cmp{};
            double median_ms{-1.0}; // --time
        };

        struct ProgramReport
        {
            std::string name{};
            uint64_t code_hash{0};
            std::string error{};
            shader::RtCoverage rt{};
            std::vector<Slot> slots{};
            std::array<uint32_t, 3> groups{};
            uint64_t seed{0}; // the resource seed the runs used
            std::vector<RunResult> runs{};
            // Per scene: dwords where the reference differs from its run on the empty scene (0: the outputs do
            // not depend on what the rays hit).
            std::vector<std::pair<rt::SceneMode, size_t>> scene_dependence{};
            std::array<uint32_t, shader::tir::kRayLogSlots> rays_logged{};
            std::vector<std::string> sample_rays{};
            std::vector<std::string> bindings{}; // --describe: where each binding's descriptor comes from
            std::string outputs{};               // the outputs compared, with their sizes
            std::string recipe{};                // the built-in inputs the runs used
        };

        DiffRunStatus runOnce(DiffRunner& runner, DiffRunner::Env& env, const DiffRunner::Pipeline& pipe,
                              const std::array<uint32_t, 3>& groups, bool serial, std::vector<DiffOutput>& out,
                              std::string& err)
        {
            return runner.run(env, pipe, groups, kDispatchTimeoutNs, out, &err, serial);
        }

        const char* statusName(DiffRunStatus s) noexcept
        {
            switch (s)
            {
            case DiffRunStatus::ok: return "ok";
            case DiffRunStatus::failed: return "dispatch failed";
            case DiffRunStatus::timeout: return "timeout";
            case DiffRunStatus::device_lost: return "device lost";
            case DiffRunStatus::refused: return "not run";
            }
            return "?";
        }

        // <dir>/<program hash>.<name>
        void dumpFile(const std::string& dir, uint64_t code_hash, const std::string& name, std::span<const std::byte> bytes)
        {
            if (dir.empty()) return;
            char hash[17];
            std::snprintf(hash, sizeof(hash), "%016" PRIx64, code_hash);
            std::filesystem::create_directories(dir);
            std::ofstream f(std::filesystem::path(dir) / (std::string(hash) + "." + name), std::ios::binary);
            f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }

        // <hash>.<scene>[.<candidate>].<output>.bin
        void dumpOutputs(const std::string& dir, uint64_t code_hash, rt::SceneMode mode, const char* candidate,
                         const std::vector<DiffOutput>& outs)
        {
            for (const DiffOutput& o : outs)
            {
                std::string name = rt::sceneModeName(mode);
                if (candidate != nullptr) name += std::string(".") + candidate;
                dumpFile(dir, code_hash, name + "." + o.label + ".bin", std::as_bytes(std::span(o.bytes)));
            }
        }

        ProgramReport processProgram(DiffRunner& runner, const Options& opt, const DiffJob& job)
        {
            ProgramReport rep{};
            rep.name = job.name;
            rep.code_hash = job.code_hash;
            Inputs in = programInputs(opt, job.name, rep.recipe);
            in.device_local = opt.device_local;
            in.address_table_padding = opt.address_table_padding;
            if (rep.recipe.starts_with("bad recipe"))
            {
                rep.error = std::move(rep.recipe);
                return rep;
            }
            Dispatch d{};
            for (size_t k = 0; k < 3u; ++k) d.size[k] = std::max<uint32_t>(1u, job.program.threadgroup_size[k]);
            // Enough workgroups to cover the 32 x 32 storage images when pixel = dispatch thread.
            d.groups = in.groups.value_or(std::array<uint32_t, 3>{(32u + d.size[0] - 1u) / d.size[0],
                                                                   (32u + d.size[1] - 1u) / d.size[1], 1u});
            rep.groups = d.groups;
            constexpr uint32_t kRow = shader::tir::kRayLogGroupsX;
            if (d.groups[0] > kRow || d.groups[1] > kRow)
            {
                rep.error = "the ray log numbers workgroups in rows of " + std::to_string(kRow);
                return rep;
            }
            // Invocations the ray log has room for: up to the last workgroup's number.
            const size_t invocations = ((size_t{d.groups[2] - 1u} * kRow + d.groups[1] - 1u) * kRow + d.groups[0]) *
                                       d.size[0] * d.size[1] * d.size[2];

            shader::TargetFeatures base = runner.targetFeatures();
            base.compute_ir = shader::kShaderIrOn;
            shader::TargetFeatures ref_features = base;
            ref_features.rt_ray_log = true;
            std::string err;
            auto reference = shader::compileXboxCompute(job.program, &err, ref_features);
            if (!reference)
            {
                rep.error = "reference: " + err;
                return rep;
            }
            rep.rt = reference->spirv.rt;
            if (!reference->spirv.tir || reference->spirv.rt.traversals == 0u)
            {
                rep.error = reference->spirv.tir ? "no XboxRayQuery traversal found" : "not translated through TIR";
                return rep;
            }
            rep.slots = descriptorWordSlots(reference->plan);
            std::vector<Slot> tlas;
            for (const auto& [dword, offset] : in.tlas_slots) tlas.push_back({dword, offset, 0u});
            if (opt.describe)
            {
                static constexpr const char* kKinds[] = {"unknown",       "ssbo_ro", "ssbo_rw",
                                                         "storage_image", "sampled_image", "sampler",
                                                         "uniform_texel_buffer", "storage_texel_buffer"};
                for (const shader::ResourceBinding& b : reference->plan.bindings)
                {
                    const auto k = static_cast<size_t>(b.kind);
                    char buf[200];
                    std::snprintf(buf, sizeof(buf), "binding %u: %s, %s user data %u + 0x%X%s%s, stride %u", b.binding,
                                  k < std::size(kKinds) ? kKinds[k] : "?",
                                  b.is_root_descriptor ? "root descriptor at" : "descriptor at", b.user_data_dword,
                                  b.table_offset_bytes, b.is_address_table ? " (address table)" : "",
                                  b.runtime_stride ? ", runtime stride" : "", b.stride_bytes);
                    rep.bindings.emplace_back(buf);
                }
                return rep;
            }
            if (rep.slots.empty() && tlas.empty())
            {
                rep.error = "no descriptor table to put the TLAS in (--tlas UD:OFFSET)";
                return rep;
            }

            struct Compiled
            {
                Candidate kind;
                std::optional<shader::CompiledCompute> code;
            };
            std::vector<Compiled> candidates;
            for (const Candidate c : opt.candidates)
            {
                shader::TargetFeatures f = base;
                f.rt_cut_measure = c == Candidate::cut;
                f.rt_native = c == Candidate::lift;
                if (native(c) && !runner.rayQuery())
                {
                    rep.runs.push_back({opt.scenes.front(), c, "the device has no ray queries", false});
                    continue;
                }
                auto code = shader::compileXboxCompute(job.program, &err, f);
                if (!code)
                {
                    rep.runs.push_back({opt.scenes.front(), c, "compile failed: " + err, false});
                    continue;
                }
                if (c == Candidate::lift && code->spirv.rt.lifted == 0u)
                {
                    RunResult r{opt.scenes.front(), c, "declined: " + code->spirv.rt.lift_decline};
                    r.declined = true;
                    rep.runs.push_back(std::move(r));
                    continue;
                }
                dumpFile(opt.dump_dir, job.code_hash, std::string(candidateName(c)) + ".spv",
                         std::as_bytes(std::span(code->spirv.words)));
                candidates.push_back({c, std::move(code)});
            }

            const rt::XdxrOptions xo{.box16 = opt.box16};
            const size_t ray_log_bytes = invocations * shader::tir::kRayLogSlots * sizeof(shader::tir::RayLogEntry);
            // The resource contents decide whether invocations get past the program's early outs to a traversal:
            // of the seeds tried, the one under which the reference logs the most rays on the clean scene.
            uint64_t seed = opt.seed ^ job.code_hash;
            {
                const rt::GuestBvh xdxr = rt::writeXdxr(rt::makeScene(rt::SceneMode::clean, in.place), kBvhVa, xo);
                const DiffEnvLayout layout = makeLayout(rep.slots, tlas, xdxr, ray_log_bytes, in);
                uint32_t best = 0;
                std::vector<DiffOutput> out;
                for (uint32_t k = 0; k < in.seeds.value_or(opt.seeds); ++k)
                {
                    const uint64_t s = (opt.seed + k) ^ job.code_hash;
                    const auto env = runner.createEnv(reference->plan, s, layout, &err);
                    const auto pipe = env ? runner.createPipeline(*env, reference->spirv, &err) : nullptr;
                    if (!pipe || runOnce(runner, *env, *pipe, d.groups, in.serial, out, err) != DiffRunStatus::ok) break;
                    const auto counts = rayLogCounts(out);
                    uint32_t n = 0;
                    for (const uint32_t c : counts) n += c;
                    if (n > best)
                    {
                        best = n;
                        seed = s;
                        rep.seed = opt.seed + k;
                    }
                }
                if (!runner.usable()) return rep;
            }
            std::vector<std::pair<rt::SceneMode, std::vector<DiffOutput>>> references;
            for (const rt::SceneMode mode : opt.scenes)
            {
                const rt::Scene scene = rt::makeScene(mode, in.place);
                const rt::GuestBvh xdxr = rt::writeXdxr(scene, kBvhVa, xo);
                const DiffEnvLayout ref_layout = makeLayout(rep.slots, tlas, xdxr, ray_log_bytes, in);
                const auto env = runner.createEnv(reference->plan, seed, ref_layout, &err);
                const auto pipe = env ? runner.createPipeline(*env, reference->spirv, &err) : nullptr;
                if (!pipe)
                {
                    rep.error = "reference environment: " + err;
                    return rep;
                }
                std::vector<DiffOutput> ref_out, again;
                DiffRunStatus st = runOnce(runner, *env, *pipe, d.groups, in.serial, ref_out, err);
                if (st == DiffRunStatus::ok) st = runOnce(runner, *env, *pipe, d.groups, in.serial, again, err);
                sortKeyed(ref_out, in.keyed);
                sortKeyed(again, in.keyed);
                if (st != DiffRunStatus::ok)
                {
                    rep.error = std::string("reference: ") + statusName(st) + (err.empty() ? "" : ": " + err);
                    return rep;
                }
                if (const Comparison c = compare(ref_out, again, 0u, d, xdxr); c.differing != 0u)
                {
                    rep.error = "reference unstable on the " + std::string(rt::sceneModeName(mode)) + " scene (" +
                                std::to_string(c.differing) + " dwords)";
                    return rep;
                }
                if (mode == rt::SceneMode::clean)
                {
                    rep.rays_logged = rayLogCounts(ref_out);
                    for (const DiffOutput& o : ref_out)
                    {
                        rep.outputs += (rep.outputs.empty() ? "" : ", ") + o.label + " (" + std::to_string(o.bytes.size()) + " bytes)";
                    }
                    sampleRays(ref_out, xdxr, opt.sample_rays, rep.sample_rays);
                }

                for (const Compiled& cand : candidates)
                {
                    RunResult r{mode, cand.kind};
                    r.order_dependent = cand.kind == Candidate::lift && cand.code->spirv.rt.order_dependent;
                    DiffEnvLayout layout = ref_layout;
                    std::unique_ptr<DiffRunner::Accel> accel;
                    if (native(cand.kind))
                    {
                        const rt::GuestBvh shadow = rt::writeShadow(scene, kBvhVa);
                        layout = makeLayout(rep.slots, tlas, shadow, 0u, in);
                        accel = runner.buildAccel(scene.meshes, scene.instances, &err);
                        if (accel)
                        {
                            const uint64_t bytes = shader::xdxr_shadow::kHeaderBytes +
                                                   uint64_t{shader::xdxr_shadow::kInstanceBytes} * scene.instances.size();
                            layout.as_table.push_back({shadow.tlas_va, bytes, accel->tlas()});
                        }
                        if (!accel)
                        {
                            r.status = "acceleration structure build: " + err;
                            r.expected = false;
                            rep.runs.push_back(std::move(r));
                            continue;
                        }
                    }
                    else
                    {
                        layout.guest.pop_back(); // the ray log
                    }
                    const auto cenv = runner.createEnv(cand.code->plan, seed, layout, &err);
                    const auto cpipe = cenv ? runner.createPipeline(*cenv, cand.code->spirv, &err) : nullptr;
                    std::vector<DiffOutput> out;
                    if (!cpipe)
                    {
                        r.status = "candidate environment: " + err;
                    }
                    else if (const DiffRunStatus cs = runOnce(runner, *cenv, *cpipe, d.groups, in.serial, out, err);
                             cs != DiffRunStatus::ok)
                    {
                        r.status = std::string(statusName(cs)) + (err.empty() ? "" : ": " + err);
                    }
                    else
                    {
                        sortKeyed(out, in.keyed);
                        r.cmp = compare(ref_out, out, opt.report, d, xdxr);
                        r.status = r.cmp.differing == 0u ? "identical" : "different";
                        dumpOutputs(opt.dump_dir, job.code_hash, mode, candidateName(cand.kind), out);
                        std::vector<double> ms;
                        if (opt.time_repeats != 0u &&
                            runner.time(*cenv, *cpipe, opt.time_groups.value_or(d.groups), opt.time_repeats,
                                        kDispatchTimeoutNs, ms, &err) == DiffRunStatus::ok &&
                            !ms.empty())
                        {
                            std::sort(ms.begin(), ms.end());
                            r.median_ms = ms[ms.size() / 2u];
                        }
                    }
                    const bool identical = r.status == "identical";
                    // A cut loses the hits, so it must differ wherever there are hits to lose.
                    r.expected = cand.kind != Candidate::cut ? identical
                                 : mode == rt::SceneMode::empty ? r.cmp.dwords != 0u
                                                                : r.status == "different";
                    rep.runs.push_back(std::move(r));
                    if (!runner.usable()) return rep;
                }
                dumpOutputs(opt.dump_dir, job.code_hash, mode, nullptr, ref_out);
                references.emplace_back(mode, std::move(ref_out));
            }
            const auto empty = std::find_if(references.begin(), references.end(),
                                            [](const auto& r) { return r.first == rt::SceneMode::empty; });
            if (empty != references.end())
            {
                const rt::GuestBvh none{};
                for (const auto& [mode, out] : references)
                {
                    if (mode == rt::SceneMode::empty) continue;
                    rep.scene_dependence.emplace_back(mode, compare(empty->second, out, 0u, d, none).differing);
                }
            }
            return rep;
        }

        void printReport(const ProgramReport& rep)
        {
            std::printf("\n%s (%016" PRIx64 ")\n", rep.name.c_str(), rep.code_hash);
            std::printf("  traversals %u (%u ShortStack), %u intersect sites\n",
                        rep.rt.traversals, rep.rt.short_stack, rep.rt.sites);
            for (const Slot& s : rep.slots)
            {
                std::printf("  descriptor words loaded: user data %u + 0x%X (binding %u)\n", s.user_data_dword, s.offset,
                            s.binding);
            }
            for (const std::string& b : rep.bindings) std::printf("  %s\n", b.c_str());
            if (!rep.error.empty())
            {
                std::printf("  error: %s\n", rep.error.c_str());
                return;
            }
            if (rep.runs.empty()) return;
            std::printf("  %ux%ux%u workgroups, resource seed %" PRIu64 "\n", rep.groups[0], rep.groups[1], rep.groups[2], rep.seed);
            for (uint32_t t = 0; t < shader::tir::kRayLogSlots; ++t)
            {
                if (rep.rays_logged[t] != 0u) std::printf("  traversal %u: %u invocations logged a ray (clean scene)\n", t, rep.rays_logged[t]);
            }
            if (!rep.recipe.empty()) std::printf("  recipe: %s\n", rep.recipe.c_str());
            if (!rep.outputs.empty()) std::printf("  outputs: %s\n", rep.outputs.c_str());
            for (const std::string& r : rep.sample_rays) std::printf("    %s\n", r.c_str());
            for (const auto& [mode, n] : rep.scene_dependence)
            {
                std::printf("  %s vs empty scene: %zu reference dwords differ%s\n", rt::sceneModeName(mode), n,
                            n == 0u ? "  [SCENE CHECK FAILED: the outputs do not depend on what the rays hit]"
                                    : "  [scene check ok]");
            }
            for (const RunResult& r : rep.runs)
            {
                std::printf("  %-6s %-9s %s", rt::sceneModeName(r.scene), candidateName(r.candidate), r.status.c_str());
                if (r.cmp.differing != 0u)
                {
                    std::printf(": %zu of %zu dwords, %zu pixels", r.cmp.differing, r.cmp.dwords, r.cmp.pixels);
                    if (r.cmp.near != 0u) std::printf(", %zu floats within 2^-18", r.cmp.near);
                }
                const bool unchecked = r.candidate == Candidate::cut && r.scene == rt::SceneMode::empty && r.expected;
                const char* verdict = r.declined                       ? "  [declined]"
                                      : unchecked                      ? "  [no hits to lose]"
                                      : r.candidate == Candidate::lift ? (r.expected                       ? "  [lift ok]"
                                                                          : r.cmp.differing != 0u && r.cmp.near == r.cmp.differing ? "  [LIFT FLOAT-NEAR]"
                                                                          : r.order_dependent && r.cmp.differing != 0u ? "  [LIFT ORDER-DEPENDENT]"
                                                                                                          : "  [LIFT MISMATCH]")
                                      : r.expected                     ? "  [self-check ok]"
                                                                       : "  [SELF-CHECK FAILED]";
                std::printf("%s", verdict);
                if (r.median_ms >= 0.0) std::printf("  %.3f ms", r.median_ms);
                std::printf("\n");
                if (r.candidate == Candidate::cut) continue; // its mismatches are the point
                if (r.order_dependent)
                {
                    for (const Comparison::Output& o : r.cmp.outputs)
                    {
                        std::printf("    %s: %zu of %zu dwords differ\n", o.label.c_str(), o.differing, o.dwords);
                    }
                }
                for (const Mismatch& m : r.cmp.shown)
                {
                    std::printf("    %s\n", describeMismatch(m).c_str());
                    for (size_t k = 0; k < m.rays.size(); ++k)
                    {
                        std::printf("      %s\n", describeRay(m.rays[k].first, m.rays[k].second, m.cpu[k]).c_str());
                    }
                }
            }
        }

        bool writeJson(const std::filesystem::path& path, const DiffRunner& runner, const std::vector<ProgramReport>& reps)
        {
            std::ofstream o(path, std::ios::trunc);
            if (!o) return false;
            o << "{\n  \"device\": \"" << jsonEscape(runner.deviceName()) << "\",\n  \"programs\": [\n";
            for (size_t p = 0; p < reps.size(); ++p)
            {
                const ProgramReport& rep = reps[p];
                char hash[24];
                std::snprintf(hash, sizeof(hash), "%016" PRIx64, rep.code_hash);
                o << "    {\"name\": \"" << jsonEscape(rep.name) << "\", \"code_hash\": \"" << hash
                  << "\", \"traversals\": " << rep.rt.traversals << ", \"short_stack\": " << rep.rt.short_stack
;
                if (!rep.error.empty()) o << ", \"error\": \"" << jsonEscape(rep.error) << "\"";
                o << ", \"scene_dependence\": {";
                for (size_t k = 0; k < rep.scene_dependence.size(); ++k)
                {
                    o << (k ? ", " : "") << "\"" << rt::sceneModeName(rep.scene_dependence[k].first)
                      << "\": " << rep.scene_dependence[k].second;
                }
                o << "}, \"runs\": [";
                for (size_t k = 0; k < rep.runs.size(); ++k)
                {
                    const RunResult& r = rep.runs[k];
                    o << (k ? ",\n" : "\n") << "      {\"scene\": \"" << rt::sceneModeName(r.scene) << "\", \"candidate\": \""
                      << candidateName(r.candidate) << "\", \"status\": \"" << jsonEscape(r.status)
                      << "\", \"declined\": " << (r.declined ? "true" : "false") << ", \"expected\": " << (r.expected ? "true" : "false") << ", \"compared_dwords\": " << r.cmp.dwords
                      << ", \"differing_dwords\": " << r.cmp.differing << ", \"differing_pixels\": " << r.cmp.pixels
                      << ", \"order_dependent\": " << (r.order_dependent ? "true" : "false") << ", \"differing_outputs\": {";
                    for (size_t q = 0; q < r.cmp.outputs.size(); ++q)
                    {
                        o << (q ? ", " : "") << "\"" << jsonEscape(r.cmp.outputs[q].label) << "\": " << r.cmp.outputs[q].differing;
                    }
                    o << "}, \"mismatches\": [";
                    for (size_t m = 0; m < r.cmp.shown.size(); ++m)
                    {
                        const Mismatch& mm = r.cmp.shown[m];
                        o << (m ? ", " : "") << "{\"output\": \"" << jsonEscape(mm.output) << "\", \"offset\": " << mm.offset
                          << ", \"x\": " << mm.x << ", \"y\": " << mm.y << ", \"reference\": \"" << hex32(mm.a)
                          << "\", \"candidate\": \"" << hex32(mm.b) << "\", \"rays\": [";
                        for (size_t q = 0; q < mm.rays.size(); ++q)
                        {
                            const auto& e = mm.rays[q].second;
                            const rt::Hit& h = mm.cpu[q];
                            o << (q ? ", " : "") << "{\"traversal\": " << mm.rays[q].first << ", \"origin\": [" << e.origin[0]
                              << ", " << e.origin[1] << ", " << e.origin[2] << "], \"dir\": [" << e.dir[0] << ", " << e.dir[1]
                              << ", " << e.dir[2] << "], \"tmax\": " << e.tmax << ", \"cpu_hit\": " << (h.hit ? "true" : "false")
                              << ", \"instance\": " << h.instance << ", \"primitive\": " << h.primitive << ", \"t\": " << h.t
                              << ", \"tie\": " << (h.tie ? "true" : "false")
                              << ", \"near_edge\": " << (h.near_edge ? "true" : "false") << "}";
                        }
                        o << "]}";
                    }
                    o << "]}";
                }
                o << "]}" << (p + 1 < reps.size() ? "," : "") << "\n";
            }
            o << "  ]\n}\n";
            return static_cast<bool>(o);
        }

        std::optional<int> parseOptions(int argc, char** argv, Options& opt)
        {
            opt.device = ame::config().vk.device;
            for (int a = 2; a < argc; ++a)
            {
                const std::string_view arg = argv[a];
                const auto value = [&]() -> const char* {
                    if (a + 1 >= argc)
                    {
                        std::fprintf(stderr, "error: %s needs a value\n", argv[a]);
                        return nullptr;
                    }
                    return argv[++a];
                };
                bool ok = true;
                const char* v = nullptr;
                if (arg == "--help" || arg == "-h")
                {
                    printDiffRtUsage(argv[0]);
                    return 0;
                }
                if (arg == "--describe") opt.describe = true;
                else if (arg == "--box16") opt.box16 = true;
                else if (arg == "--no-recipes") opt.recipes = false;
                else if (arg == "--serial") opt.inputs.serial = true;
                else if (arg == "--device-local") opt.device_local = true;
                else if (arg == "--time" || arg == "--time-groups" || arg == "--address-padding")
                {
                    if ((v = value()) == nullptr) return 1;
                    if (arg == "--time") ok = parseDiffNumber(v, opt.time_repeats);
                    else if (arg == "--address-padding") ok = parseDiffNumber(v, opt.address_table_padding);
                    else ok = parseDiffGroups(v, opt.time_groups.emplace());
                }
                else if (isInputOption(arg))
                {
                    if ((v = value()) == nullptr) return 1;
                    ok = parseInputOption(arg, v, opt.inputs);
                }
                else if (arg == "--name" || arg == "--names" || arg == "--device" || arg == "--out" || arg == "--dump-dir" || arg == "--seed" ||
                         arg == "--report" || arg == "--seeds" || arg == "--sample-rays" || arg == "--candidates" || arg == "--scenes")
                {
                    if ((v = value()) == nullptr) return 1;
                    if (arg == "--name") opt.name_filter = v;
                    else if (arg == "--names") opt.names_file = v;
                    else if (arg == "--device") opt.device = v;
                    else if (arg == "--out") opt.json_out = v;
                    else if (arg == "--dump-dir") opt.dump_dir = v;
                    else if (arg == "--seed") ok = parseDiffNumber(v, opt.seed);
                    else if (arg == "--report") ok = parseDiffNumber(v, opt.report);
                    else if (arg == "--sample-rays") ok = parseDiffNumber(v, opt.sample_rays);
                    else if (arg == "--seeds") ok = parseDiffNumber(v, opt.seeds) && opt.seeds != 0u;
                    else if (arg == "--candidates")
                    {
                        ok = parseDiffList(v, opt.candidates, [](std::string_view s, Candidate& c) {
                            for (const Candidate k : kCandidates)
                            {
                                if (s != candidateName(k)) continue;
                                c = k;
                                return true;
                            }
                            return false;
                        });
                    }
                    else
                    {
                        ok = parseDiffList(v, opt.scenes, [](std::string_view s, rt::SceneMode& m) {
                            for (const rt::SceneMode k : {rt::SceneMode::clean, rt::SceneMode::edges, rt::SceneMode::empty,
                                                          rt::SceneMode::crowd})
                            {
                                if (s != rt::sceneModeName(k)) continue;
                                m = k;
                                return true;
                            }
                            return false;
                        });
                    }
                }
                else if (arg.starts_with("-"))
                {
                    std::fprintf(stderr, "error: unknown option '%s'\n", argv[a]);
                    return 1;
                }
                else if (opt.input.empty())
                {
                    opt.input = argv[a];
                }
                else
                {
                    std::fprintf(stderr, "error: more than one archive given\n");
                    return 1;
                }
                if (!ok)
                {
                    std::fprintf(stderr, "error: bad value '%s' for %.*s\n", v, int(arg.size()), arg.data());
                    return 1;
                }
            }
            if (opt.input.empty() || (opt.name_filter.empty() && !opt.names_file))
            {
                printDiffRtUsage(argv[0]);
                return 1;
            }
            if (opt.device.empty()) opt.device = "AMD";
            return std::nullopt;
        }
    } // namespace

    void printDiffRtUsage(const char* argv0)
    {
        std::fprintf(stderr,
                     "Usage: %s diff-rt <shaders.rpf> --name SUBSTR [options]\n"
                     "\n"
                     "Runs ray tracing compute programs (through TIR) on synthetic two-level scenes. The reference is\n"
                     "the emulated walk over a CPU-written XDXR structure in XboxBvhBuilder's layout; each candidate\n"
                     "runs on the same inputs and every output is compared bit for bit. Mismatching pixels are\n"
                     "reported with the world rays the reference's invocation at that pixel traced (pixel = dispatch\n"
                     "thread) and the CPU walk of each.\n"
                     "\n"
                     "Candidates:\n"
                     "  emulated   the reference translation without the ray log (self-check: must be identical)\n"
                     "  rt-cut     each traversal cut to a placeholder ray query (self-check: must differ)\n"
                     "  lift       traversals lifted to native ray queries over the shadow tables and a Vulkan TLAS\n"
                     "             ([LIFT FLOAT-NEAR]: only floats within 2^-18 differ; [LIFT ORDER-DEPENDENT]: the lift's\n"
                     "             results follow the query's candidate order, the differing outputs are listed)\n"
                     "Scenes: clean (no edge is hit exactly), edges (watertight integer grids), empty (every\n"
                     "instance masked off; the other scenes are also compared against it to show the outputs depend\n"
                     "on what the rays hit), crowd (clean plus 1,728 small instances, for --time).\n"
                     "\n"
                     "Options:\n"
                     "  --name SUBSTR         programs whose name contains SUBSTR\n"
                     "  --names FILE          the programs named in FILE, one per line\n"
                     "  --device NAME         Vulkan device index or name substring (default $AME_VK_DEVICE, else AMD)\n"
                     "  --candidates LIST     comma-separated (default emulated,rt-cut,lift)\n"
                     "  --scenes LIST         comma-separated (default clean,edges,empty)\n"
                     "  --groups N|XxYxZ      workgroups (default: enough to cover 32 x 32 pixels)\n"
                     "  --tlas UD:OFF[,...]   put the TLAS SRV only at these descriptor slots (user-data dword, byte\n"
                     "                        offset); default: every 16-byte slot of the tables the program reads\n"
                     "                        descriptor words from, except those words (poison)\n"
                     "  --no-recipes          ignore the built-in inputs of known programs\n"
                     "                        (they apply when no --groups/--tlas/--patch/--format/--keyed/--serial/\n"
                     "                        --scene-* is given)\n"
                     "  --serial              run the workgroups one after another (x, y, z order, a barrier between):\n"
                     "                        for programs whose workgroups write the same locations\n"
                     "  --keyed B[:OFF]=BYTES  binding B holds appended records of BYTES from byte OFF, in an order\n"
                     "                        that follows scheduling: compared sorted\n"
                     "  --format B=FMT        typed buffer B in FMT instead of 32-bit single channel: r32f r32u r32i\n"
                     "                        rg32f rg32u rgb32f rgb32u rgba32f rgba32u rg16f rgba16f rg16u rgba16u\n"
                     "  --scene-scale S, --scene-offset X,Y,Z  scale the scene's instances by S, then move them\n"
                     "  --patch B:OFF[@STRIDE]=W,...  write words (integers, or floats with a '.') into binding B's\n"
                     "                        initial contents from byte OFF, every STRIDE bytes when given; a word\n"
                     "                        #[/DIV][%%MOD][*SCALE] is the repetition number k: (k / DIV) %% MOD, as\n"
                     "                        an integer, or times SCALE as a float; integer terms take <<SHIFT and\n"
                     "                        are ORed with '|' (\"#%%32|#/32<<16\" packs x and y halves)\n"
                     "  --box16               Box16 nodes in the XDXR structures (the builder uses Box32 here)\n"
                     "  --report N            mismatches printed per output (default 8)\n"
                     "  --dump-dir DIR        write each scene's outputs (reference and candidates) and the candidates' SPIR-V\n"
                     "                        to DIR\n"
                     "  --sample-rays N       print the first N rays the reference logged on the clean scene\n"
                     "  --seed N              first seed of the other resources' contents (default 1)\n"
                     "  --seeds N             seeds tried; the runs use the one under which the reference traces the\n"
                     "                        most rays on the clean scene (default 16)\n"
                     "  --time N              after each comparison, time N dispatches of the candidate and print the\n"
                     "                        median GPU time (the emulated candidate times the console walk)\n"
                     "  --time-groups XxYxZ   workgroups of the timed dispatches (default --groups)\n"
                     "  --device-local        buffers and guest memory in device-local memory (default host memory, as\n"
                     "                        the title's guest memory is on a discrete GPU)\n"
                     "  --address-padding N   N unused ranges in the address table around the guest regions, so raw\n"
                     "                        guest accesses search a table of the title's size (8-10K ranges in game)\n"
                     "  --out FILE            write a JSON report\n"
                     "  --describe            print the programs' traversals and descriptor slots, run nothing\n",
                     argv0);
    }

    int cmdDiffRt(int argc, char** argv)
    {
        Options opt{};
        if (const auto rc = parseOptions(argc, argv, opt)) return *rc;
        size_t programs = 0;
        const auto jobs = loadDiffJobs(opt.input, opt.name_filter, opt.names_file, shader::HwStage::cs, programs);
        if (!jobs) return 1;
        std::string err;
        const auto runner = DiffRunner::create(opt.device, &err);
        if (!runner)
        {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
        std::printf("Device: %s (ray query: %s); %zu programs\n", runner->deviceName().c_str(),
                    runner->rayQuery() ? "yes" : "no", jobs->size());
        std::vector<ProgramReport> reports;
        bool failed = false;
        for (const DiffJob& job : *jobs)
        {
            reports.push_back(processProgram(*runner, opt, job));
            printReport(reports.back());
            std::fflush(stdout);
            for (const RunResult& r : reports.back().runs) failed |= !r.expected;
            for (const auto& [mode, n] : reports.back().scene_dependence) failed |= n == 0u;
            failed |= !reports.back().error.empty();
            if (!runner->usable()) break;
        }
        int rc = failed ? 1 : 0;
        if (opt.json_out)
        {
            if (writeJson(*opt.json_out, *runner, reports)) std::printf("\nJSON report: %s\n", opt.json_out->string().c_str());
            else
            {
                std::fprintf(stderr, "error: failed to write %s\n", opt.json_out->string().c_str());
                rc = 1;
            }
        }
        if (!runner->usable())
        {
            log::flush();
            std::fflush(stdout);
            std::fflush(stderr);
            std::_Exit(2);
        }
        return rc;
    }
} // namespace ame::dev
