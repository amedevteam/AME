#pragma once

#include "common/env.hpp"

#include <atomic>
#include <bitset>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// The runtime's settings, read once from the environment (AME_* variables) when config() is first called, and
// immutable after that. Every setting is one row of the tables below: its field, variable, default, accepted values
// and meaning, so the struct, the loader, the startup log line, the translation cache key and the documentation check
// (test_config) cannot drift apart. Code reads `config().group.field`; tests swap in a modified copy with
// ConfigOverride.
namespace ame
{
    enum class SimtMode : uint8_t
    {
        off,
        on,
        full,
    };

    enum class CompileHoldMode : uint8_t
    {
        off,
        loading,
        scene,
        always,
    };

    enum class CompileTier : uint8_t
    {
        automatic,
        low,
        standard,
        high,
        workstation,
    };

    enum class PresentMode : uint8_t
    {
        fifo,
        mailbox,
        immediate,
    };

    enum class HdrMode
    {
        automatic,
        off,
        on,
    };

    enum class UpscalerMode : uint8_t
    {
        native = 0,
        noop = 1,
        passthrough = 2,
    };

    // AME_WATCHDOG: hold = hold the title's watchdog while work is in flight, off = always hold it, normal = leave it
    // alone.
    enum class WatchdogMode
    {
        normal,
        hold,
        off,
    };

    enum class BcpackDecoder : uint8_t
    {
        both, // the port, the DLL when the port cannot decode a block
        native,
        dll,
    };

    enum class WriteTrackerMode : uint8_t
    {
        automatic,
        uffd,
        soft_dirty,
        off,
    };

    enum class D3d12TraceMode : uint8_t
    {
        off,
        all,
        snap, // only the calls of an armed pass dump
    };

    enum class VkValidation : uint8_t
    {
        off,
        full,
        threads, // only the layer's thread-safety checks (external synchronization), cheap enough for a game run
    };

    // A comma-separated list of hex program hashes (with or without 0x) and keywords.
    struct HashList
    {
        std::string text{};
        std::vector<uint64_t> hashes{}; // sorted
        std::vector<std::string_view> words{};

        bool empty() const noexcept { return hashes.empty() && words.empty(); }
        bool contains(uint64_t hash) const noexcept;
        bool has(std::string_view word) const noexcept;
        bool operator==(const HashList& o) const noexcept { return text == o.text; }
    };

    // Guest memory to log: [+]<hex va>[:bytes],... ('+': relative to the title image base).
    struct PeekList
    {
        struct Peek
        {
            uint64_t va{0};
            uint32_t bytes{4};
            bool relative{false};
        };
        std::string text{};
        std::vector<Peek> peeks{};
        bool operator==(const PeekList& o) const noexcept { return text == o.text; }
    };

    // AME_RENDERDOC_CAPTURE=<PresentX>[+count].
    struct CaptureFrames
    {
        std::string text{};
        uint64_t first{0}; // 0: no scripted capture
        uint64_t count{1};
        bool operator==(const CaptureFrames& o) const noexcept { return text == o.text; }
    };

    // AME_TRACE_DUMP=<dir>,<first>,<last>[,<clock program hash>] or <dir>,snap[,<frames>].
    struct TraceDumpSpec
    {
        std::string text{};
        std::string dir{}; // empty: no dumps
        uint32_t first{1};
        uint32_t last{0};
        uint64_t clock{0};
        bool snap{false};   // dump the frames an F9 snapshot arms instead of a dispatch window
        uint32_t frames{2}; // snap: the snapshot's frame and the frames before it
        bool operator==(const TraceDumpSpec& o) const noexcept { return text == o.text; }
    };

    namespace env
    {
        // How a row's value is parsed (the field's type picks the rest).
        struct Flag
        {
        };
        template <typename T>
        struct Range
        {
            T min{0};
            T max{std::numeric_limits<T>::max()};
        };
        struct Text
        {
        };
        struct Float
        {
        };
        struct Hashes
        {
            std::string_view words[2]{};
        };
        struct Custom
        {
        };
    } // namespace env

    namespace config_choices
    {
        inline constexpr env::Choice<SimtMode> kSimt[] = {
            {"0", SimtMode::off}, {"off", SimtMode::off}, {"1", SimtMode::on}, {"on", SimtMode::on},
            {"full", SimtMode::full},
        };
        inline constexpr env::Choice<bool> kShaderCfg[] = {{"structured", false}, {"dispatch", true}};
        inline constexpr env::Choice<CompileHoldMode> kCompileHold[] = {
            {"loading", CompileHoldMode::loading}, {"always", CompileHoldMode::always}, {"1", CompileHoldMode::always},
            {"scene", CompileHoldMode::scene},     {"off", CompileHoldMode::off},       {"0", CompileHoldMode::off},
        };
        inline constexpr env::Choice<CompileTier> kCompileTier[] = {
            {"auto", CompileTier::automatic}, {"low", CompileTier::low},
            {"standard", CompileTier::standard}, {"high", CompileTier::high},
            {"workstation", CompileTier::workstation},
        };
        inline constexpr env::Choice<PresentMode> kPresentMode[] = {
            {"fifo", PresentMode::fifo}, {"mailbox", PresentMode::mailbox}, {"immediate", PresentMode::immediate}};
        inline constexpr env::Choice<HdrMode> kHdr[] = {
            {"0", HdrMode::off}, {"off", HdrMode::off}, {"auto", HdrMode::automatic},
            {"1", HdrMode::on},  {"on", HdrMode::on},
        };
        inline constexpr env::Choice<UpscalerMode> kUpscaler[] = {
            {"native", UpscalerMode::native}, {"noop", UpscalerMode::noop},
            {"passthrough", UpscalerMode::passthrough}};
        inline constexpr env::Choice<WatchdogMode> kWatchdog[] = {
            {"hold", WatchdogMode::hold}, {"off", WatchdogMode::off}, {"normal", WatchdogMode::normal}};
        inline constexpr env::Choice<BcpackDecoder> kBcpack[] = {
            {"both", BcpackDecoder::both}, {"native", BcpackDecoder::native}, {"dll", BcpackDecoder::dll}};
        inline constexpr env::Choice<bool> kGamepadButtons[] = {{"position", false}, {"label", true}};
        inline constexpr env::Choice<WriteTrackerMode> kWriteTracker[] = {
            {"auto", WriteTrackerMode::automatic}, {"uffd", WriteTrackerMode::uffd},
            {"soft-dirty", WriteTrackerMode::soft_dirty}, {"off", WriteTrackerMode::off}};
        inline constexpr env::Choice<uint32_t> kMinSsboAlign[] = {{"16", 16u}, {"64", 64u}};
        inline constexpr env::Choice<bool> kSyncBackend[] = {{"native", false}, {"portable", true}};
        inline constexpr env::Choice<D3d12TraceMode> kD3d12Trace[] = {
            {"0", D3d12TraceMode::off}, {"off", D3d12TraceMode::off}, {"1", D3d12TraceMode::all},
            {"on", D3d12TraceMode::all}, {"snap", D3d12TraceMode::snap},
        };
        inline constexpr env::Choice<VkValidation> kVkValidation[] = {
            {"0", VkValidation::off},  {"off", VkValidation::off},  {"false", VkValidation::off},
            {"1", VkValidation::full}, {"on", VkValidation::full},  {"true", VkValidation::full},
            {"threads", VkValidation::threads},
        };
    } // namespace config_choices

    // Row flags.
    inline constexpr uint32_t kConfigTranslation = 1; // changes translated SPIR-V: part of the translation cache key

    // X(type, field, variable, default, how it is parsed, flags, meaning)
#define AME_CONFIG_SHADER(X)                                                                                           \
    X(bool, explain_blockers, "AME_SHADER_EXPLAIN_BLOCKERS", false, env::Flag{}, kConfigTranslation,                   \
      "print the instructions behind each program's lane blockers while translating")                                  \
    X(bool, per_thread, "AME_SHADER_PER_THREAD", true, env::Flag{}, kConfigTranslation,                                \
      "per-thread compute and TIR where the program allows it")                                                        \
    X(SimtMode, simt, "AME_SHADER_SIMT", SimtMode::off, config_choices::kSimt, kConfigTranslation,                     \
      "lanes as invocations (1) and its experimental ops (full)")                                                      \
    X(bool, ssa, "AME_SHADER_SSA", true, env::Flag{}, kConfigTranslation, "SSA promotion of the register file")        \
    X(bool, ir, "AME_SHADER_IR", false, env::Flag{}, kConfigTranslation, "VS and PS through the typed IR (TIR)")       \
    X(bool, ir_cs, "AME_SHADER_IR_CS", false, env::Flag{}, kConfigTranslation, "compute through TIR as well")          \
    X(bool, ir_quad, "AME_SHADER_IR_QUAD", false, env::Flag{}, kConfigTranslation,                                     \
      "TIR decides PS branches and s_wqm per 2x2 quad")                                                                \
    X(bool, address_misses, "AME_ADDRESS_MISSES", false, env::Flag{}, kConfigTranslation,                              \
      "count guest address lookups that miss the address table")                                                       \
    X(bool, inline_lookup, "AME_SHADER_INLINE", false, env::Flag{}, kConfigTranslation,                                \
      "leave the address lookup for the driver to inline")                                                             \
    X(uint32_t, loop_budget, "AME_SHADER_LOOP_BUDGET", 1u << 20, env::Range<uint32_t>{}, kConfigTranslation,           \
      "loop turns an invocation may take before every loop is left (0: unlimited)")                                    \
    X(bool, dispatch_cfg, "AME_SHADER_CFG", false, config_choices::kShaderCfg, kConfigTranslation,                     \
      "structured control flow or the dispatch-loop fallback for every program")                                       \
    X(std::string, spirv_opt, "AME_SPIRV_OPT", "0", env::Text{}, kConfigTranslation,                                   \
      "spirv-opt post-pass: 0, 1 or a list of spirv-opt passes")                                                       \
    X(std::optional<std::string>, cache_path, "AME_SHADER_CACHE_PATH", std::nullopt, env::Text{}, 0,                   \
      "driver binary cache directory (empty or 0 disables)")

#define AME_CONFIG_VK(X)                                                                                               \
    X(std::string, device, "AME_VK_DEVICE", "", env::Text{}, 0, "render device: name substring or index")              \
    X(VkValidation, validation, "AME_VK_VALIDATION", VkValidation::off, config_choices::kVkValidation, 0,               \
      "Khronos validation layer (threads: only its thread-safety checks)")                                             \
    X(bool, robust_buffers, "AME_VK_ROBUST_BUFFERS", true, env::Flag{}, 0,                                             \
      "create the device with robustBufferAccess")                                                                     \
    X(uint32_t, min_ssbo_align, "AME_VK_MIN_SSBO_ALIGN", 0, config_choices::kMinSsboAlign, 0,                          \
      "storage buffer offset alignment to bind with, if above the device's (0: the device's)")                         \
    X(bool, address_report, "AME_VK_ADDRESS_REPORT", false, env::Flag{}, 0,                                            \
      "record address bindings of Vulkan objects for fault reports")                                                   \
    X(bool, memory_log, "AME_VK_MEMORY_LOG", false, env::Flag{}, 0,                                                    \
      "log each device memory allocation, free and priority change before the driver sees it")                         \
    X(bool, descriptor_audit, "AME_DESCRIPTOR_AUDIT", false, env::Flag{}, 0,                                           \
      "log descriptor memory that names a destroyed image view, and who wrote it")                                     \
    X(std::optional<uint32_t>, submit_split, "AME_SUBMIT_SPLIT", std::nullopt, env::Range<uint32_t>{}, 0,              \
      "draws and dispatches per submission (default 16 on integrated GPUs, else 0 = off)")                             \
    X(uint64_t, vram_budget_mib, "AME_VRAM_BUDGET_MIB", 0, (env::Range<uint64_t>{0, UINT64_MAX >> 20}), 0,             \
      "cap of the device-local budget in MiB (0: no cap)")                                                             \
    X(uint64_t, slab_mib, "AME_VK_SLAB_MIB", 64, (env::Range<uint64_t>{1, 256}), 0,                                    \
      "size of the long-lived imports of xmem's backing (rounded down to a power of two)")                             \
    X(uint32_t, bindless_pool_slots, "AME_BINDLESS_POOL_SLOTS", 0, (env::Range<uint32_t>{0, 1u << 24}), 0,             \
      "bindless resource pool slots (0: from the device's limits and a 64 MiB budget)")                                \
    X(bool, zero_copy_images, "AME_ZERO_COPY_IMAGES", true, env::Flag{}, 0, "zero-copy UMA images on RADV iGPUs")      \
    X(bool, cpu_detile, "AME_CPU_DETILE", true, env::Flag{}, 0, "parallel CPU detiling of block slabs")                \
    X(bool, upload_hash, "AME_UPLOAD_HASH", false, env::Flag{}, 0, "hash texture uploads for the re-upload log")       \
    X(bool, gpu_wait, "AME_GPU_WAIT", true, env::Flag{}, 0, "honour Wait32/64BitValueX (0: log only)")                 \
    X(uint32_t, gpu_wait_timeout_ms, "AME_GPU_WAIT_TIMEOUT_MS", 0, env::Range<uint32_t>{}, 0,                          \
      "release a held wait after this long without queue progress (0: never; a 2000 ms stall is logged)")              \
    X(bool, rt_native, "AME_RT_NATIVE", true, env::Flag{}, 0,                                                          \
      "native ray tracing: traversals lifted to ray queries, the HLE BVH builder (0: emulated)")                       \
    X(bool, subgroup32, "AME_SHADER_SUBGROUP32", false, env::Flag{}, 0, "translate for 32-wide subgroups")             \
    X(bool, gather_lod, "AME_SHADER_GATHER_LOD", true, env::Flag{}, 0, "use VK_AMD_texture_gather_bias_lod")           \
    X(bool, float_atomics, "AME_SHADER_FLOAT_ATOMICS", true, env::Flag{}, 0, "use native float min/max atomics")       \
    X(bool, narrow_stores, "AME_SHADER_NARROW_STORES", true, env::Flag{}, 0, "native 8- and 16-bit buffer stores")     \
    X(std::optional<bool>, texel_buffers, "AME_SHADER_TEXEL_BUFFERS", std::nullopt, env::Flag{}, 0,                    \
      "typed buffers as texel buffers (default on RADV only)")                                                         \
    X(bool, retire_overwritten, "AME_RETIRE_OVERWRITTEN", true, env::Flag{}, 0,                                        \
      "retire sampled images whose guest memory a new texture overwrote")                                              \
    X(bool, image_evict, "AME_IMAGE_EVICT", true, env::Flag{}, 0,                                                      \
      "evict idle sampled images to keep VRAM under the budget")                                                       \
    X(bool, force_rgb9e5_substitute, "AME_FORCE_RGB9E5_SUBSTITUTE", false, env::Flag{}, 0,                             \
      "substitute RGB9E5 on every device")                                                                             \
    X(bool, debug_no_retire, "AME_DEBUG_NO_RETIRE", false, env::Flag{}, 0,                                             \
      "never destroy retired guest imports and address tables")

#define AME_CONFIG_COMPILE(X)                                                                                          \
    X(CompileHoldMode, hold, "AME_COMPILE_HOLD", CompileHoldMode::loading, config_choices::kCompileHold, 0,            \
      "which PresentX frames hold the title for pending PSO compiles")                                                 \
    X(CompileTier, tier, "AME_COMPILE_TIER", CompileTier::automatic, config_choices::kCompileTier, 0,                  \
      "compile admission tier")                                                                                        \
    X(uint64_t, budget_mib, "AME_COMPILE_BUDGET_MIB", 0, (env::Range<uint64_t>{0, UINT64_MAX >> 20}), 0,               \
      "concurrent compile heap budget in MiB (0: the tier's)")                                                         \
    X(std::optional<uint32_t>, max_jobs, "AME_COMPILE_MAX_JOBS", std::nullopt, env::Range<uint32_t>{}, 0,              \
      "concurrent gated compiles (0: unlimited)")                                                                      \
    X(std::optional<uint64_t>, max_words, "AME_COMPILE_MAX_WORDS", std::nullopt, env::Range<uint64_t>{}, 0,            \
      "larger SPIR-V modules are not compiled (0: no limit)")                                                          \
    X(std::optional<uint32_t>, threads, "AME_COMPILE_THREADS", std::nullopt, env::Range<uint32_t>{}, 0,                \
      "driver compile workers (0: compile on the creating thread)")                                                    \
    X(uint64_t, delay_ms, "AME_DEBUG_COMPILE_DELAY_MS", 0, env::Range<uint64_t>{}, 0, "stall PSO creation this long")  \
    X(uint64_t, delay_at, "AME_DEBUG_COMPILE_DELAY_AT", 0, env::Range<uint64_t>{}, 0,                                  \
      "stall only the n-th PSO creation (0: every one)")                                                              \
    X(uint64_t, variant_delay_ms, "AME_DEBUG_VARIANT_DELAY_MS", 0, env::Range<uint64_t>{}, 0,                          \
      "stall each shader variant build this long")

#define AME_CONFIG_PRESENT(X)                                                                                          \
    X(PresentMode, mode, "AME_PRESENT_MODE", PresentMode::fifo, config_choices::kPresentMode, 0, "present mode")       \
    X(std::optional<std::string>, device, "AME_PRESENT_DEVICE", std::nullopt, env::Text{}, 0,                          \
      "presenting device: render (or empty), name substring or index")                                                 \
    X(bool, overlay, "AME_OVERLAY", true, env::Flag{}, 0,                                                              \
      "automatic overlays (compile progress, logo, notifications)")                                                    \
    X(bool, debug_overlay, "AME_DEBUG_OVERLAY", false, env::Flag{}, 0, "start with the F12 debug HUD on")              \
    X(std::string, screenshot_dir, "AME_SCREENSHOT_DIR", "ame-screenshots", env::Text{}, 0,                            \
      "directory of F10 screenshots")                                                                                  \
    X(HdrMode, hdr, "AME_HDR", HdrMode::off, config_choices::kHdr, 0, "HDR answer to the title")                       \
    X(std::string, hdr_luminance, "AME_HDR_LUMINANCE", "", env::Text{}, 0,                                             \
      "luminance override in nits: min,max[,max_full_frame]")                                                          \
    X(UpscalerMode, upscaler, "AME_UPSCALER", UpscalerMode::native, config_choices::kUpscaler, 0,                      \
      "FidelityFX upscaler HLE stub")                                                                                  \
    X(std::string, dump, "AME_PRESENT_DUMP", "", env::Text{}, 0, "PNG dumps of frames: <dir>[,every=N][,...]")         \
    X(uint64_t, dump_readback_mib, "AME_PRESENT_DUMP_READBACK_MIB", 2048, (env::Range<uint64_t>{0, UINT64_MAX >> 20}), \
      0, "MiB of dump readbacks a submission holds before it is cut and they are written (0: every draw)")             \
    X(PeekList, snap_peek, "AME_SNAP_PEEK", PeekList{}, env::Custom{}, 0,                                              \
      "guest memory logged with each dumped frame: <va>[:bytes],...")

#define AME_CONFIG_XBOX(X)                                                                                             \
    X(WatchdogMode, watchdog, "AME_WATCHDOG", WatchdogMode::hold, config_choices::kWatchdog, 0,                        \
      "the title's watchdog during PSO creation")                                                                      \
    X(BcpackDecoder, bcpack_decoder, "AME_BCPACK_DECODER", BcpackDecoder::both, config_choices::kBcpack, 0,            \
      "BCPack decoder")                                                                                                \
    X(std::string, dstorage_dump, "AME_DSTORAGE_DUMP", "", env::Text{}, 0,                                             \
      "save the first 64 compressed requests per options value here")                                                  \
    X(bool, audio_trace, "AME_AUDIO_TRACE", false, env::Flag{}, 0, "log SHAPE, ACP and XApu commands")                 \
    X(std::string, audio_capture, "AME_AUDIO_CAPTURE", "", env::Text{}, 0, "record the endpoint mix to this WAV")      \
    X(PeekList, peek, "AME_PEEK", PeekList{}, env::Custom{}, 0,                                                        \
      "title globals logged when they change: [+]<va>[:bytes],...")

#define AME_CONFIG_PLATFORM(X)                                                                                         \
    X(WriteTrackerMode, write_tracker, "AME_WRITE_TRACKER", WriteTrackerMode::automatic,                               \
      config_choices::kWriteTracker, 0, "how CPU writes to textures are found")                                        \
    X(bool, write_tracker_producer, "AME_WRITE_TRACKER_PRODUCER", true, env::Flag{}, 0,                                \
      "the write tracker's fault producer thread")                                                                     \
    X(bool, harvest_fault_gate, "AME_HARVEST_FAULT_GATE", true, env::Flag{}, 0,                                        \
      "skip guest-write harvests when no page faulted since the last")                                                 \
    X(bool, portable_sync, "AME_SYNC_BACKEND", false, config_choices::kSyncBackend, 0, "sync backend")                 \
    X(bool, gamepad_buttons_by_label, "AME_GAMEPAD_BUTTONS", false, config_choices::kGamepadButtons, 0,                \
      "map face buttons by position or by SDL label")                                                                  \
    X(std::string, input_script, "AME_INPUT_SCRIPT", "", env::Text{}, 0, "play this input script")                     \
    X(std::string, input_record, "AME_INPUT_RECORD", "", env::Text{}, 0, "record input to this script")                \
    X(std::string, xdg_cache_home, "XDG_CACHE_HOME", "", env::Text{}, 0, "")                                           \
    X(std::string, home, "HOME", "", env::Text{}, 0, "")                                                               \
    X(std::string, local_app_data, "LOCALAPPDATA", "", env::Text{}, 0, "")

#define AME_CONFIG_DEBUG(X)                                                                                            \
    X(D3d12TraceMode, d3d12_trace, "AME_D3D12_TRACE", D3d12TraceMode::off, config_choices::kD3d12Trace, 0,             \
      "log d3d12_xs calls")                                                                                            \
    X(uint32_t, mem_stats, "AME_MEM_STATS", 0, (env::Range<uint32_t>{0, INT32_MAX}), 0,                                \
      "per-category memory report every n seconds")                                                                    \
    X(bool, log_sync, "AME_LOG_SYNC", false, env::Flag{}, 0,                                                           \
      "write each log line from its own thread instead of queueing it for the writer thread")                          \
    X(uint32_t, thread_dump, "AME_THREAD_DUMP", 0, env::Range<uint32_t>{}, 0, "guest thread dump every n seconds")     \
    X(bool, gpu_markers, "AME_GPU_MARKERS", false, env::Flag{}, 0, "buffer markers after every command")               \
    X(uint32_t, gpu_profile, "AME_GPU_PROFILE", 0, env::Range<uint32_t>{}, 0,                                          \
      "GPU timing report every n frames (1: 600)")                                                                     \
    X(std::string, hang_file, "AME_HANG_FILE", "", env::Text{}, 0, "command run on a queue stall")                     \
    X(uint32_t, hang_file_ms, "AME_HANG_FILE_MS", 1500, env::Range<uint32_t>{}, 0, "queue stall that runs it")         \
    X(std::string, aftermath, "AME_AFTERMATH", "", env::Text{}, 0, "Nsight Aftermath library")                         \
    X(std::string, aftermath_dir, "AME_AFTERMATH_DIR", "scratch/aftermath", env::Text{}, 0,                            \
      "Aftermath dump directory")                                                                                      \
    X(HashList, aftermath_save, "AME_AFTERMATH_SAVE", HashList{}, env::Hashes{}, 0,                                    \
      "keep these programs' SPIR-V for the Aftermath decoder")                                                         \
    X(std::string, renderdoc, "AME_RENDERDOC", "", env::Text{}, 0, "RenderDoc library or bin directory")               \
    X(CaptureFrames, renderdoc_capture, "AME_RENDERDOC_CAPTURE", CaptureFrames{}, env::Custom{}, 0,                    \
      "scripted capture: <PresentX>[+count]")                                                                          \
    X(std::string, renderdoc_capture_dir, "AME_RENDERDOC_CAPTURE_DIR", "", env::Text{}, 0,                             \
      "RenderDoc capture location")                                                                                    \
    X(HashList, shader_dump, "AME_SHADER_DUMP", HashList{}, (env::Hashes{{"all", "failing"}}), 0,                      \
      "dump translated programs: all, failing or hashes")                                                              \
    X(std::string, shader_dump_path, "AME_SHADER_DUMP_PATH", "scratch/shader_dump", env::Text{}, 0,                    \
      "shader dump directory")                                                                                         \
    X(bool, texture_log, "AME_TEXTURE_LOG", false, env::Flag{}, 0, "log each distinct texture upload")                 \
    X(bool, rgb9e5_trace, "AME_RGB9E5_TRACE", false, env::Flag{}, 0, "log RGB9E5 substitutions")                       \
    X(bool, image_alias_log, "AME_IMAGE_ALIAS_LOG", false, env::Flag{}, 0, "log image aliasing")                       \
    X(bool, trace_root_tables, "AME_TRACE_ROOT_TABLES", false, env::Flag{}, 0, "log root table mismatches")            \
    X(HashList, trace_programs, "AME_TRACE_PROGRAMS", HashList{}, (env::Hashes{{"all"}}), 0,                           \
      "log the first dispatch of these programs (all: every one) and indirect draws")                                  \
    X(HashList, skip_programs, "AME_SKIP_PROGRAMS", HashList{}, env::Hashes{}, 0, "drop dispatches of these programs") \
    X(bool, occlusion_visible, "AME_OCCLUSION_VISIBLE", false, env::Flag{}, 0,                                      \
      "resolve every occlusion query as visible (diagnostic)")                                                         \
    X(HashList, trace_draw_ps, "AME_TRACE_DRAW_PS", HashList{}, env::Hashes{}, 0,                                      \
      "dump only the draws of these pixel shaders")                                                                    \
    X(std::string, trace_pixels, "AME_TRACE_PIXELS", "", env::Text{}, 0,                                               \
      "traced draws read only these target pixels and log the draws that change them: x,y[;x,y...]")                   \
    X(TraceDumpSpec, trace_dump, "AME_TRACE_DUMP", TraceDumpSpec{}, env::Custom{}, 0,                                  \
      "dump traced dispatches: <dir>,<first>,<last>[,<clock hash>] or <dir>,snap[,<frames>]")                          \
    X(HashList, white_programs, "AME_WHITE_PROGRAMS", HashList{}, (env::Hashes{{"refused"}}), 0,                       \
      "programs whose output is replaced by a constant (refused: refused compiles)")                                   \
    X(float, white_value, "AME_WHITE_VALUE", 1.0f, env::Float{}, 0, "the constant AME_WHITE_PROGRAMS writes")          \
    X(bool, bvh_check, "AME_BVH_CHECK", false, env::Flag{}, 0, "check XboxBvhBuilder build chains on the CPU")         \
    X(std::string, bvh_check_dir, "AME_BVH_CHECK_DIR", "", env::Text{}, 0, "dump BVH check data here")                 \
    X(bool, bvh_serialize, "AME_BVH_SERIALIZE", true, env::Flag{}, 0, "barrier before every BVH build-chain kernel")   \
    X(uint32_t, bvh_log, "AME_BVH_LOG", 0, env::Range<uint32_t>{}, 0,                                                  \
      "log XboxBvhBuilder calls (n > 1: detailed lines per export)")                                                   \
    X(bool, serialize_dispatches, "AME_SERIALIZE_DISPATCHES", false, env::Flag{}, 0,                                   \
      "barrier before every dispatch")                                                                                 \
    X(std::string, shaders_rpf, "AME_SHADERS_RPF", "", env::Text{}, 0, "shader corpus for ame-dev and tests")

#define AME_CONFIG_GROUPS(G)                                                                                           \
    G(shader, AME_CONFIG_SHADER)                                                                                       \
    G(vk, AME_CONFIG_VK)                                                                                               \
    G(compile, AME_CONFIG_COMPILE)                                                                                     \
    G(present, AME_CONFIG_PRESENT)                                                                                     \
    G(xbox, AME_CONFIG_XBOX)                                                                                           \
    G(platform, AME_CONFIG_PLATFORM)                                                                                   \
    G(debug, AME_CONFIG_DEBUG)

#define AME_CONFIG_COUNT_FIELD(type, field, var, def, spec, flags, doc) +1
#define AME_CONFIG_COUNT_GROUP(group, rows) rows(AME_CONFIG_COUNT_FIELD)
    inline constexpr size_t kConfigRows = 0 AME_CONFIG_GROUPS(AME_CONFIG_COUNT_GROUP);
#undef AME_CONFIG_COUNT_GROUP
#undef AME_CONFIG_COUNT_FIELD

    struct Config
    {
#define AME_CONFIG_DECLARE_FIELD(type, field, var, def, spec, flags, doc) type field = def;
#define AME_CONFIG_DECLARE_GROUP(group, rows)                                                                          \
    struct                                                                                                             \
    {                                                                                                                  \
        rows(AME_CONFIG_DECLARE_FIELD)                                                                                 \
    } group;
        AME_CONFIG_GROUPS(AME_CONFIG_DECLARE_GROUP)
#undef AME_CONFIG_DECLARE_GROUP
#undef AME_CONFIG_DECLARE_FIELD

        // Whether `variable` was set (non-empty) in the environment the config was loaded from.
        bool isSet(std::string_view variable) const noexcept;

        std::bitset<kConfigRows> set_{};
    };

    struct ConfigField
    {
        std::string_view variable;
        std::string_view group;
        std::string_view field;
        uint32_t flags;
        std::string_view doc;
    };
    std::span<const ConfigField> configFields() noexcept;

    // Loads the settings from `get` (std::getenv for the runtime), logging a warning for every value it does not
    // accept.
    Config loadConfig(const char* (*get)(const char*));
    // "NAME=value" for every setting that differs from its default, space-separated.
    std::string nonDefaultSettings(const Config& c);
    // "NAME=value\n" for every setting flagged kConfigTranslation.
    std::string translationSettings(const Config& c);

    namespace detail
    {
        inline std::atomic<const Config*> g_active_config{nullptr};
        const Config& loadEnvironmentConfig() noexcept;
        // Whether this thread is inside loadEnvironmentConfig (whose own log lines must not call config() again).
        bool loadingEnvironmentConfig() noexcept;
    } // namespace detail

    // The settings: loaded from the environment on first use (which logs the non-default ones), or a ConfigOverride's.
    inline const Config& config() noexcept
    {
        if (const Config* c = detail::g_active_config.load(std::memory_order_acquire))
        {
            return *c;
        }
        return detail::loadEnvironmentConfig();
    }

    // Replaces config() for its lifetime with a copy that the holder may change. For tests and the offline tools:
    // create it before any thread that reads the config starts.
    class ConfigOverride
    {
      public:
        ConfigOverride() : config_(ame::config()), previous_(&ame::config())
        {
            detail::g_active_config.store(&config_, std::memory_order_release);
        }
        ~ConfigOverride() { detail::g_active_config.store(previous_, std::memory_order_release); }
        ConfigOverride(const ConfigOverride&) = delete;
        ConfigOverride& operator=(const ConfigOverride&) = delete;

        Config& operator*() noexcept { return config_; }
        Config* operator->() noexcept { return &config_; }

      private:
        Config config_;
        const Config* previous_;
    };
} // namespace ame
