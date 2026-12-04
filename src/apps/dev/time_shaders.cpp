#include "apps/dev/time_shaders.hpp"

#include "apps/dev/diff_runner.hpp"
#include "common/config.hpp"
#include "common/log.hpp"
#include "shader/compiler.hpp"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ame::dev
{
    namespace
    {
        constexpr uint64_t kTimeoutNs = 30'000'000'000ull;
        constexpr uint64_t kSpillVa = 0x7F000000ull; // where --user-data past the inline dwords lives

        enum class Placement : uint8_t
        {
            host,
            device,
            both,
        };

        struct Options
        {
            std::filesystem::path input{};
            std::string name_filter{};
            std::string device{};
            std::array<uint32_t, 3> groups{1, 1, 1};
            std::vector<DiffPatch> patches{};
            std::vector<DiffEnvLayout::TypedFormat> formats{};
            std::vector<std::pair<uint32_t, uint32_t>> user_data{};
            uint64_t buffer_bytes{0};
            Placement placement{Placement::both};
            uint32_t repeats{10};
            uint64_t seed{1};
        };

        const char* kindName(shader::ResourceKind k) noexcept
        {
            switch (k)
            {
            case shader::ResourceKind::ssbo_ro: return "ssbo_ro";
            case shader::ResourceKind::ssbo_rw: return "ssbo_rw";
            case shader::ResourceKind::storage_image: return "storage_image";
            case shader::ResourceKind::sampled_image: return "sampled_image";
            case shader::ResourceKind::sampler: return "sampler";
            case shader::ResourceKind::uniform_texel_buffer: return "uniform_texel_buffer";
            case shader::ResourceKind::storage_texel_buffer: return "storage_texel_buffer";
            default: return "unknown";
            }
        }

        // The set-0 bindings, so that --patch and --format can name them.
        void printBindings(const shader::ResourcePlan& plan)
        {
            for (const shader::ResourceBinding& b : plan.bindings)
            {
                if (b.is_array) continue;
                std::printf("  b%u %s user data %u +%u%s%s%s%s\n", b.binding, kindName(b.kind), b.user_data_dword,
                            b.table_offset_bytes, b.is_root_descriptor ? " root descriptor" : "",
                            b.typed_table_slot != UINT32_MAX ? " typed" : "", b.is_address_table ? " address table" : "",
                            b.is_typed_buffer_table ? " typed buffer table" : "");
            }
        }

        // Prints the median, minimum and maximum dispatch time; false (printed) when the program did not run.
        bool timeOnce(DiffRunner& runner, const Options& opt, const DiffJob& job, const shader::CompiledCompute& c,
                      bool device_local)
        {
            DiffEnvLayout layout{};
            layout.patches = opt.patches;
            layout.typed_formats = opt.formats;
            // User data past the inline dwords goes where the runtime puts it: a spill table in guest memory that
            // user-data dwords 0-1 point at.
            std::vector<uint32_t> spill;
            for (const auto& [dword, value] : opt.user_data)
            {
                if (dword < shader::kComputeUserDataDwords)
                {
                    layout.user_data.emplace_back(dword, value);
                    continue;
                }
                spill.resize(std::max<size_t>(spill.size(), dword - shader::kComputeUserDataDwords + 1u), 0u);
                spill[dword - shader::kComputeUserDataDwords] = value;
            }
            if (!spill.empty())
            {
                layout.guest.push_back({kSpillVa, std::move(spill), {}});
                layout.user_data.emplace_back(0u, static_cast<uint32_t>(kSpillVa));
                layout.user_data.emplace_back(1u, static_cast<uint32_t>(kSpillVa >> 32));
            }
            layout.buffer_bytes = opt.buffer_bytes;
            layout.device_local = device_local;
            std::string err;
            const auto env = runner.createEnv(c.plan, opt.seed ^ job.code_hash, layout, &err);
            const auto pipe = env ? runner.createPipeline(*env, c.spirv, &err) : nullptr;
            std::vector<double> ms;
            // The first dispatch also pays for first-touch costs; only the ones after it count.
            if (!pipe || runner.time(*env, *pipe, opt.groups, opt.repeats + 1u, kTimeoutNs, ms, &err) != DiffRunStatus::ok)
            {
                std::printf("  %-6s failed: %s\n", device_local ? "device" : "host", err.c_str());
                return false;
            }
            ms.erase(ms.begin());
            std::sort(ms.begin(), ms.end());
            std::printf("  %-6s median %9.3f ms  min %9.3f ms  max %9.3f ms  (%zu dispatches)\n",
                        device_local ? "device" : "host", ms[ms.size() / 2], ms.front(), ms.back(), ms.size());
            return true;
        }

        std::optional<int> parseOptions(int argc, char** argv, Options& opt)
        {
            opt.device = ame::config().vk.device;
            for (int a = 2; a < argc; ++a)
            {
                const std::string_view arg = argv[a];
                if (arg == "--help" || arg == "-h")
                {
                    printTimeShadersUsage(argv[0]);
                    return 0;
                }
                if (!arg.starts_with("-"))
                {
                    if (!opt.input.empty())
                    {
                        std::fprintf(stderr, "error: more than one archive given\n");
                        return 1;
                    }
                    opt.input = argv[a];
                    continue;
                }
                if (a + 1 >= argc)
                {
                    std::fprintf(stderr, "error: %s needs a value\n", argv[a]);
                    return 1;
                }
                const std::string_view v = argv[++a];
                bool ok = true;
                if (arg == "--name") opt.name_filter = v;
                else if (arg == "--device") opt.device = v;
                else if (arg == "--groups") ok = parseDiffGroups(v, opt.groups);
                else if (arg == "--patch") ok = parseDiffPatch(v, opt.patches.emplace_back());
                else if (arg == "--buffer-bytes") ok = parseDiffNumber(v, opt.buffer_bytes) && opt.buffer_bytes % 4u == 0u;
                else if (arg == "--repeat") ok = parseDiffNumber(v, opt.repeats) && opt.repeats != 0u;
                else if (arg == "--seed") ok = parseDiffNumber(v, opt.seed);
                else if (arg == "--format")
                {
                    const size_t eq = v.find('=');
                    DiffEnvLayout::TypedFormat f{};
                    ok = eq != std::string_view::npos && parseDiffNumber(v.substr(0, eq), f.binding) &&
                         parseDiffFormat(v.substr(eq + 1), f);
                    if (ok) opt.formats.push_back(f);
                }
                else if (arg == "--user-data")
                {
                    const size_t eq = v.find('=');
                    std::pair<uint32_t, uint32_t> d{};
                    ok = eq != std::string_view::npos && parseDiffNumber(v.substr(0, eq), d.first) &&
                         parseDiffNumber(v.substr(eq + 1), d.second);
                    if (ok) opt.user_data.push_back(d);
                }
                else if (arg == "--placement")
                {
                    ok = v == "host" || v == "device" || v == "both";
                    opt.placement = v == "host" ? Placement::host : v == "device" ? Placement::device : Placement::both;
                }
                else
                {
                    std::fprintf(stderr, "error: unknown option '%.*s'\n", int(arg.size()), arg.data());
                    return 1;
                }
                if (!ok)
                {
                    std::fprintf(stderr, "error: bad value '%.*s' for %.*s\n", int(v.size()), v.data(), int(arg.size()),
                                 arg.data());
                    return 1;
                }
            }
            if (opt.input.empty() || opt.name_filter.empty())
            {
                printTimeShadersUsage(argv[0]);
                return 1;
            }
            return std::nullopt;
        }
    } // namespace

    void printTimeShadersUsage(const char* argv0)
    {
        std::fprintf(stderr,
                     "Usage: %s time-shaders <archive> --name SUBSTR [options]\n"
                     "\n"
                     "Translates each compute program whose name contains SUBSTR as the runtime does on the device and\n"
                     "times its dispatch on synthetic resources (diff-shaders' environment), with the set-0 buffers in\n"
                     "host memory (as imported guest memory is on a discrete GPU) and in device-local memory.\n"
                     "\n"
                     "Options:\n"
                     "  --device NAME         Vulkan device index or name substring (default $AME_VK_DEVICE, else the first)\n"
                     "  --groups N|XxYxZ      workgroups per dispatch (default 1)\n"
                     "  --buffer-bytes N      bytes of each set-0 buffer (default 64 KiB)\n"
                     "  --patch B:OFF[@STRIDE]=W,...  initial words of binding B (diff-rt syntax)\n"
                     "  --format B=FMT        typed buffer format of binding B (r8u, r16f, r16u, r32f, rg16f, rgba16f, ...)\n"
                     "  --user-data D=V       user-data dword D set to V (past the inline dwords: in a spill table, as\n"
                     "                        the runtime passes them)\n"
                     "  --placement host|device|both  where the buffers live (default both)\n"
                     "  --repeat N            timed dispatches, each after the one before (default 10; one more runs\n"
                     "                        first and is not counted)\n"
                     "  --seed N              seed of the resource contents (default 1)\n",
                     argv0);
    }

    int cmdTimeShaders(int argc, char** argv)
    {
        Options opt{};
        if (const auto rc = parseOptions(argc, argv, opt))
        {
            return *rc;
        }
        size_t programs = 0;
        const auto jobs = loadDiffJobs(opt.input, opt.name_filter, std::nullopt, shader::HwStage::cs, programs);
        if (!jobs)
        {
            return 1;
        }
        std::string err;
        const auto runner = DiffRunner::create(opt.device, &err);
        if (!runner)
        {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
        std::printf("Device: %s; %ux%ux%u workgroups, %" PRIu64 "-byte buffers\n", runner->deviceName().c_str(),
                    opt.groups[0], opt.groups[1], opt.groups[2],
                    opt.buffer_bytes != 0u ? opt.buffer_bytes : uint64_t{64u * 1024u});
        int rc = 0;
        for (const DiffJob& job : *jobs)
        {
            // As the runtime translates (shaderFeaturesFor).
            shader::TargetFeatures features = runner->targetFeatures();
            features.per_thread_wave_ops = true;
            auto compiled = shader::compileXboxCompute(job.program, &err, features);
            std::printf("%s (%016" PRIx64 ")\n", job.name.c_str(), job.code_hash);
            if (!compiled)
            {
                std::printf("  translation failed: %s\n", err.c_str());
                rc = 1;
                continue;
            }
            printBindings(compiled->plan);
            for (const bool device_local : {false, true})
            {
                if (opt.placement != Placement::both && device_local != (opt.placement == Placement::device)) continue;
                if (!timeOnce(*runner, opt, job, *compiled, device_local)) rc = 1;
                if (!runner->usable())
                {
                    log::flush();
                    std::fflush(stdout);
                    std::_Exit(2);
                }
            }
        }
        return rc;
    }
} // namespace ame::dev
