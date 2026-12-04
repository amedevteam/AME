#include "apps/dev/diff_shaders.hpp"

#include "common/config.hpp"
#include "apps/dev/diff_runner.hpp"
#include "apps/dev/shader_archive.hpp"
#include "common/log.hpp"
#include "shader/compiler.hpp"
#include "shader/dxbc.hpp"
#include "shader/lane_analysis.hpp"
#include "shader/xbox_container.hpp"

#include <algorithm>
#include <array>
#include <atomic>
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
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace ame::dev
{
    namespace
    {
        constexpr uint64_t kDispatchTimeoutNs = 5'000'000'000ull;
        // Loop turns per invocation when AME_SHADER_LOOP_BUDGET is not set: random inputs can keep a search loop
        // from ever finding its exit, and the translator's own default lets such a dispatch run for too long.
        constexpr const char* kLoopBudgetEnv = "AME_SHADER_LOOP_BUDGET";
        constexpr uint32_t kDefaultLoopBudget = 65536;

        enum class Result : uint8_t
        {
            identical,
            different,
            unstable, // one model wrote different results in two runs: nothing to compare against
            not_per_thread,
            compile_failed,
            dispatch_failed,
            timeout,
            not_run, // the run stopped before this program (a timeout or a lost device)
        };

        constexpr size_t kResultCount = 8;

        const char* resultName(Result r) noexcept
        {
            switch (r)
            {
            case Result::identical: return "identical";
            case Result::different: return "different";
            case Result::unstable: return "unstable";
            case Result::not_per_thread: return "not-per-thread";
            case Result::compile_failed: return "compile-failed";
            case Result::dispatch_failed: return "dispatch-failed";
            case Result::timeout: return "timeout";
            case Result::not_run: return "not-run";
            }
            return "?";
        }

        struct Options
        {
            std::filesystem::path input{};
            std::string name_filter{};
            std::optional<std::filesystem::path> names_file{};
            std::string device{};
            unsigned jobs{0};
            std::optional<std::filesystem::path> json_out{};
            std::optional<std::filesystem::path> dump_dir{};
            std::array<uint32_t, 3> groups{2, 1, 1};
            uint64_t seed{1};
            bool self_check{true};
            // DispatchX thread limits that leave out half of the last workgroup in each dimension.
            bool partial_limits{false};
            // Every float add / sub / mul of both modules NoContraction, so the driver cannot fuse them differently
            // in the two forms.
            bool no_contraction{false};
            // Candidate: the wave64 program in two banks of 32 lanes (as on the RTX), not per thread; the reference
            // keeps 64-wide subgroups, so this needs the Radeon.
            bool dual_bank{false};
            // Candidate: the wave64 program in TIR on 32-wide subgroups, each wave split in two (as on the RTX);
            // the reference keeps 64-wide subgroups where the device has them.
            bool split{false};
            bool recipes{true}; // the built-in inputs of known programs (kRecipes)
        };

        using Job = DiffJob;

        struct ProgramResult
        {
            Result result{Result::not_run};
            std::string reason{};
            uint32_t thread_blockers{0};
            const char* reference_layout{""};
            const char* candidate_layout{""}; // per_thread, simt or dual_bank
            size_t compared_dwords{0};
            size_t written_dwords{0}; // of those, the ones the reference changed
            DiffDifference diff{};
            std::string_view recipe{}; // the built-in inputs the runs used
        };

        // Inputs found by reading each program's disassembly (shader-info) that make its output independent of the
        // order its waves run in, in diff-rt's --groups / --patch syntax. The first entry whose name is in the
        // program's name applies.
        struct Recipe
        {
            std::string_view program;
            std::string_view args;
        };
        constexpr Recipe kRecipes[] = {
            // In-place backward compaction: b0 word 8 counts the records (1024 per loop turn); lane t of turn k moves
            // b2[s - 1024k - t] (0xFFFFFFFF: no record) to b2[s - base - rank], s = b1 word 2 * word 3 - 1, where
            // base is the wave's LDS ds_add_rtn result and so follows the order the waves run in. One workgroup
            // (they all compact the same records); s = 4095 keeps 4 turns of loads in bounds, and every 64-record
            // block the same (lane numbers, the turn in bits 8+, 20 lanes without a record) so that the order of
            // the blocks does not show.
            {"CS_CompactVectorizedClassification_9bab7524",
             "--groups 1x1x1 --patch 0:32=4096 --patch 1:8=1024,4 --patch 2:0@4=#%64|#/1024<<8 --patch "
             "2:4@16=0xffffffff --patch 2:40@256=0xffffffff,0xffffffff,0xffffffff --patch 2:200@256=0xffffffff"},
            // Same layout as the 9bab7524 one.
            {"CS_CompactVectorizedClassification_92c2c97a",
             "--groups 1x1x1 --patch 0:32=4096 --patch 1:8=1024,4 --patch 2:0@4=#%64|#/1024<<8 --patch "
             "2:4@16=0xffffffff --patch 2:40@256=0xffffffff,0xffffffff,0xffffffff --patch 2:200@256=0xffffffff"},
        };

        // The recipe's workgroups and patches for `name`, or else none and the command line's workgroups; false on
        // a recipe that does not parse.
        bool recipeInputs(const Options& opt, std::string_view name, std::array<uint32_t, 3>& groups,
                          std::vector<DiffPatch>& patches, std::string_view& recipe)
        {
            groups = opt.groups;
            if (!opt.recipes) return true;
            for (const Recipe& r : kRecipes)
            {
                if (name.find(r.program) == std::string_view::npos) continue;
                recipe = r.args;
                std::string_view rest = r.args;
                while (!rest.empty())
                {
                    const size_t a_end = rest.find(' ');
                    if (a_end == std::string_view::npos) return false;
                    const std::string_view arg = rest.substr(0, a_end);
                    rest = rest.substr(a_end + 1);
                    const size_t v_end = rest.find(' ');
                    const std::string_view v = rest.substr(0, v_end);
                    rest = v_end == std::string_view::npos ? std::string_view{} : rest.substr(v_end + 1);
                    const bool ok = arg == "--groups"  ? parseDiffGroups(v, groups)
                                    : arg == "--patch" ? parseDiffPatch(v, patches.emplace_back())
                                                       : false;
                    if (!ok) return false;
                }
                return true;
            }
            return true;
        }

        // False (with `r` filled in) when the run did not produce outputs.
        bool runOnce(DiffRunner& runner, DiffRunner::Env& env, const DiffRunner::Pipeline& pipeline,
                     const std::array<uint32_t, 3>& groups, std::vector<DiffOutput>& outputs, ProgramResult& r)
        {
            std::string err;
            switch (runner.run(env, pipeline, groups, kDispatchTimeoutNs, outputs, &err))
            {
            case DiffRunStatus::ok: return true;
            case DiffRunStatus::timeout: r.result = Result::timeout; break;
            case DiffRunStatus::refused: r.result = Result::not_run; break;
            case DiffRunStatus::device_lost:
            case DiffRunStatus::failed: r.result = Result::dispatch_failed; break;
            }
            r.reason = err;
            return false;
        }

        // Next to dumpDiffOutputs' files: both modules (as dispatched) and the program's disassembly.
        void dumpTranslations(const std::filesystem::path& dir, const Job& job, const shader::CompiledSpirv& reference,
                              const shader::CompiledSpirv& candidate)
        {
            char hash[24];
            std::snprintf(hash, sizeof(hash), "%016" PRIx64, job.code_hash);
            const std::filesystem::path sub = dir / hash;
            std::error_code ec;
            std::filesystem::create_directories(sub, ec);
            for (const auto& [which, c] : {std::pair{"reference", &reference}, std::pair{"candidate", &candidate}})
            {
                std::ofstream(sub / (std::string(which) + ".spv"), std::ios::binary)
                    .write(reinterpret_cast<const char*>(c->words.data()),
                           static_cast<std::streamsize>(c->words.size() * sizeof(uint32_t)));
            }
            std::ofstream(sub / "isa.txt") << reference.disassembly;
        }

        ProgramResult processProgram(DiffRunner& runner, const Options& opt, const Job& job)
        {
            ProgramResult r{};
            shader::TargetFeatures features = runner.targetFeatures();
            std::string err;
            features.per_thread = false;
            auto reference = shader::compileXboxCompute(job.program, &err, features);
            if (!reference)
            {
                r.result = Result::compile_failed;
                r.reason = "reference: " + err;
                return r;
            }
            if (opt.dual_bank)
            {
                features.subgroup64 = false;
            }
            else if (opt.split)
            {
                features.subgroup64 = false;
                features.per_thread = true;
            }
            else
            {
                features.per_thread = true;
                features.per_thread_wave_ops = true;
            }
            auto candidate = shader::compileXboxCompute(job.program, &err, features);
            if (!candidate)
            {
                r.result = Result::compile_failed;
                r.reason = "candidate: " + err;
                return r;
            }
            r.thread_blockers = candidate->spirv.thread_blockers;
            r.reference_layout = reference->spirv.per_thread ? "per_thread"
                                 : reference->spirv.dual_bank ? "dual_bank"
                                 : reference->spirv.half_wave ? "half_wave"
                                                              : "native";
            const bool split_ok = candidate->spirv.tir && candidate->spirv.simt && candidate->spirv.subgroup_size == 32u;
            if (opt.dual_bank ? !candidate->spirv.dual_bank || reference->spirv.subgroup_size != 64u
                : opt.split   ? !split_ok
                              : !candidate->spirv.per_thread && !candidate->spirv.simt)
            {
                r.result = Result::not_per_thread;
                return r;
            }
            r.candidate_layout = opt.dual_bank ? "dual_bank"
                                 : opt.split   ? "tir_split"
                                 : candidate->spirv.tir ? (candidate->spirv.simt ? "tir_subgroup" : "tir_per_thread")
                                 : candidate->spirv.simt ? "simt"
                                                         : "per_thread";
            r.result = Result::dispatch_failed;
            if (reference->spirv.per_thread)
            {
                r.reason = "the reference came out per thread";
                return r;
            }

            // Both translations come from one resource analysis, so one environment serves both.
            DiffEnvLayout layout{};
            std::array<uint32_t, 3> groups{};
            if (!recipeInputs(opt, job.name, groups, layout.patches, r.recipe))
            {
                r.reason = "bad recipe: " + std::string(r.recipe);
                return r;
            }
            if (opt.partial_limits)
            {
                for (size_t c = 0; c < 3u; ++c)
                {
                    const uint32_t ws = std::max<uint32_t>(1u, job.program.threadgroup_size[c]);
                    layout.thread_limits[c] = groups[c] * ws - ws / 2u;
                }
            }
            const auto env = runner.createEnv(reference->plan, opt.seed ^ job.code_hash, layout, &err);
            if (!env)
            {
                r.reason = "environment: " + err;
                return r;
            }
            if (opt.no_contraction)
            {
                addNoContraction(reference->spirv.words);
                addNoContraction(candidate->spirv.words);
            }
            const auto pipe_a = runner.createPipeline(*env, reference->spirv, &err);
            if (!pipe_a)
            {
                r.reason = "reference: " + err;
                return r;
            }
            const auto pipe_b = runner.createPipeline(*env, candidate->spirv, &err);
            if (!pipe_b)
            {
                r.reason = "candidate: " + err;
                return r;
            }

            std::vector<DiffOutput> out_a;
            std::vector<DiffOutput> out_b;
            std::vector<DiffOutput> again;
            if (!runOnce(runner, *env, *pipe_a, groups, out_a, r) || !runOnce(runner, *env, *pipe_b, groups, out_b, r))
            {
                return r;
            }
            for (const DiffOutput& o : out_a)
            {
                r.compared_dwords += o.bytes.size() / sizeof(uint32_t);
                r.written_dwords += o.written_dwords;
            }
            if (opt.self_check)
            {
                for (const bool is_reference : {true, false})
                {
                    if (!runOnce(runner, *env, is_reference ? *pipe_a : *pipe_b, groups, again, r))
                    {
                        return r;
                    }
                    if (const auto d = compareDiffOutputs(is_reference ? out_a : out_b, again))
                    {
                        r.result = Result::unstable;
                        r.reason = is_reference ? "reference" : "candidate";
                        r.diff = *d;
                        return r;
                    }
                }
            }
            if (const auto d = compareDiffOutputs(out_a, out_b))
            {
                r.result = Result::different;
                r.diff = *d;
                if (opt.dump_dir)
                {
                    dumpDiffOutputs(*opt.dump_dir, job, out_a, out_b);
                    dumpTranslations(*opt.dump_dir, job, reference->spirv, candidate->spirv);
                }
                return r;
            }
            r.result = Result::identical;
            return r;
        }

        std::string blockerNames(uint32_t bits)
        {
            static constexpr std::pair<uint32_t, const char*> kNames[] = {
                {shader::lane_blocker::cross_lane, "cross_lane"},
                {shader::lane_blocker::dpp, "dpp"},
                {shader::lane_blocker::derivatives, "derivatives"},
                {shader::lane_blocker::read_first_lane, "read_first_lane"},
                {shader::lane_blocker::vcc_branch, "vcc_branch"},
                {shader::lane_blocker::scc_of_mask, "scc_of_mask"},
                {shader::lane_blocker::mask_as_number, "mask_as_number"},
                {shader::lane_blocker::number_as_mask, "number_as_mask"},
                {shader::lane_blocker::partial_mask, "partial_mask"},
                {shader::lane_blocker::lane_shuffle, "lane_shuffle"},
                {shader::lane_blocker::wave_reduction, "wave_reduction"},
                {shader::lane_blocker::late_wqm, "late_wqm"},
                {shader::lane_blocker::quad_permute, "quad_permute"},
                {shader::lane_blocker::lds_lockstep, "lds_lockstep"},
            };
            std::string out;
            for (const auto& [bit, name] : kNames)
            {
                if ((bits & bit) != 0u)
                {
                    out += (out.empty() ? "" : "|") + std::string(name);
                }
            }
            return out.empty() ? "none" : out;
        }

        std::string hex32(uint32_t v)
        {
            char buf[16];
            std::snprintf(buf, sizeof(buf), "0x%08X", v);
            return buf;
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
                if (arg == "--help" || arg == "-h")
                {
                    printDiffShadersUsage(argv[0]);
                    return 0;
                }
                if (arg == "--no-self-check")
                {
                    opt.self_check = false;
                }
                else if (arg == "--no-contraction")
                {
                    opt.no_contraction = true;
                }
                else if (arg == "--partial-limits")
                {
                    opt.partial_limits = true;
                }
                else if (arg == "--dual-bank")
                {
                    opt.dual_bank = true;
                }
                else if (arg == "--split")
                {
                    opt.split = true;
                }
                else if (arg == "--no-recipes")
                {
                    opt.recipes = false;
                }
                else if (arg == "--name" || arg == "--names" || arg == "--device" || arg == "--out" ||
                         arg == "--dump-dir")
                {
                    const char* v = value();
                    if (v == nullptr) return 1;
                    if (arg == "--name") opt.name_filter = v;
                    else if (arg == "--names") opt.names_file = v;
                    else if (arg == "--device") opt.device = v;
                    else if (arg == "--dump-dir") opt.dump_dir = v;
                    else opt.json_out = v;
                }
                else if (arg == "--jobs" || arg == "-j" || arg == "--seed" || arg == "--groups")
                {
                    const char* v = value();
                    if (v == nullptr) return 1;
                    const bool ok = arg == "--seed" ? parseDiffNumber(v, opt.seed)
                                    : arg == "--groups" ? parseDiffGroups(v, opt.groups)
                                                        : parseDiffNumber(v, opt.jobs);
                    if (!ok)
                    {
                        std::fprintf(stderr, "error: bad value '%s' for %.*s\n", v, int(arg.size()), arg.data());
                        return 1;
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
            }
            if (opt.input.empty())
            {
                printDiffShadersUsage(argv[0]);
                return 1;
            }
            // The Radeon unless told otherwise: its 64-wide subgroups make the wave-emulated run the reference.
            if (opt.device.empty())
            {
                opt.device = "AMD";
            }
            return std::nullopt;
        }

        std::string describeDifference(const DiffDifference& d)
        {
            return d.output + "+" + hexOffset(d.offset) + " " + hex32(d.a) + " vs " + hex32(d.b) + ", " +
                   std::to_string(d.words) + " dwords in " + std::to_string(d.outputs) + " resources" +
                   (d.reordered ? ", same values reordered" : "");
        }

        bool writeJson(const std::filesystem::path& path, const Options& opt, const DiffRunner& runner,
                       const std::vector<Job>& jobs, const std::vector<ProgramResult>& results,
                       const std::vector<size_t>& order, const std::array<size_t, kResultCount>& counts,
                       size_t programs)
        {
            std::ofstream o(path, std::ios::trunc);
            if (!o) return false;
            const shader::TargetFeatures features = runner.targetFeatures();
            o << "{\n  \"device\": \"" << jsonEscape(runner.deviceName()) << "\", \"subgroup64\": "
              << (features.subgroup64 ? "true" : "false") << ", \"texel_buffers\": "
              << (features.texel_buffers ? "true" : "false") << ",\n  \"seed\": " << opt.seed << ", \"groups\": ["
              << opt.groups[0] << ", " << opt.groups[1] << ", " << opt.groups[2] << "], \"self_check\": "
              << (opt.self_check ? "true" : "false") << ", \"no_contraction\": " << (opt.no_contraction ? "true" : "false")
              << ", \"loop_budget\": \"" << ame::config().shader.loop_budget
              << "\",\n  \"programs\": " << programs << ", \"unique_programs\": " << jobs.size() << ",\n  \"counts\": {";
            for (size_t i = 0; i < kResultCount; ++i)
            {
                o << (i ? ", " : "") << "\"" << resultName(static_cast<Result>(i)) << "\": " << counts[i];
            }
            o << "},\n  \"shaders\": [\n";
            for (size_t n = 0; n < order.size(); ++n)
            {
                const Job& job = jobs[order[n]];
                const ProgramResult& r = results[order[n]];
                char hash[24];
                std::snprintf(hash, sizeof(hash), "%016" PRIx64, job.code_hash);
                o << "    {\"name\": \"" << jsonEscape(job.name) << "\", \"code_hash\": \"" << hash << "\", \"wave\": "
                  << (job.program.wave32 ? 32 : 64) << ", \"thread_blockers\": " << r.thread_blockers
                  << ", \"duplicates\": " << job.duplicates << ", \"result\": \"" << resultName(r.result) << "\"";
                if (r.reference_layout[0] != '\0')
                {
                    o << ", \"reference_layout\": \"" << r.reference_layout << "\"";
                }
                if (r.candidate_layout[0] != '\0')
                {
                    o << ", \"candidate_layout\": \"" << r.candidate_layout << "\"";
                }
                if (!r.reason.empty())
                {
                    o << ", \"reason\": \"" << jsonEscape(r.reason) << "\"";
                }
                if (!r.recipe.empty())
                {
                    o << ", \"recipe\": \"" << jsonEscape(r.recipe) << "\"";
                }
                if (r.result == Result::identical || r.result == Result::different)
                {
                    o << ", \"compared_dwords\": " << r.compared_dwords << ", \"written_dwords\": " << r.written_dwords;
                }
                if (r.result == Result::different || r.result == Result::unstable)
                {
                    o << ", \"first_difference\": {\"resource\": \"" << jsonEscape(r.diff.output) << "\", \"offset\": "
                      << r.diff.offset << ", \"a\": \"" << hex32(r.diff.a) << "\", \"b\": \"" << hex32(r.diff.b)
                      << "\"}, \"differing_dwords\": " << r.diff.words << ", \"differing_resources\": " << r.diff.outputs
                      << ", \"reordered_only\": " << (r.diff.reordered ? "true" : "false");
                }
                o << "}" << (n + 1 < order.size() ? "," : "") << "\n";
            }
            o << "  ]\n}\n";
            return static_cast<bool>(o);
        }
    } // namespace

    void printDiffShadersUsage(const char* argv0)
    {
        std::fprintf(stderr,
                     "Usage: %s diff-shaders <shaders.rpf> [options]\n"
                     "\n"
                     "Runs each compute program wave-emulated (the reference) and per thread with wave operations per\n"
                     "thread (the candidate) on the same synthetic resources and compares what they wrote.\n"
                     "\n"
                     "Options:\n"
                     "  --name SUBSTR         only programs whose name (or <file>@<offset>) contains SUBSTR\n"
                     "  --names FILE          only the programs named in FILE, one per line\n"
                     "  --device NAME         Vulkan device index or name substring (default $AME_VK_DEVICE, else AMD)\n"
                     "  --jobs N, -j N        translation and driver compile threads (default: up to 8); dispatches\n"
                     "                        are serialized\n"
                     "  --out FILE            write the JSON report to FILE\n"
                     "  --groups N|XxYxZ      workgroups to dispatch (default 2; a recipe sets its own)\n"
                     "  --seed N              seed of the resource contents (default 1)\n"
                     "  --no-self-check       do not run each model twice to rule out results that vary by themselves\n"
                     "  --no-contraction      decorate every float add / sub / mul NoContraction in both modules\n"
                     "  --partial-limits      DispatchX thread limits that cut the last workgroup of each dimension in\n"
                     "                        half (default: every lane runs)\n"
                     "  --dual-bank           compare wave64 programs with 64-wide subgroups against their two-bank\n"
                     "                        form with 32-wide subgroups (the RTX form); needs 64-wide subgroups\n"
                     "  --split               compare wave64 programs against their TIR form on 32-wide subgroups, each\n"
                     "                        wave split in two (the RTX form; with AME_SHADER_IR_CS=1)\n"
                     "  --dump-dir DIR        write both runs' resources, both modules and the disassembly of each\n"
                     "                        differing program to DIR/<code hash>/\n"
                     "  --no-recipes          ignore the built-in inputs (workgroups, resource patches) of known\n"
                     "                        programs\n"
                     "\n"
                     "A dispatch gets %u s; a timeout or a lost device ends the run, and the remaining programs are\n"
                     "reported as not-run. %s is set to %u unless the environment sets it.\n",
                     argv0, unsigned(kDispatchTimeoutNs / 1'000'000'000ull), kLoopBudgetEnv, kDefaultLoopBudget);
    }

    int cmdDiffShaders(int argc, char** argv)
    {
        Options opt{};
        if (const auto rc = parseOptions(argc, argv, opt))
        {
            return *rc;
        }
        ConfigOverride settings;
        if (!settings->isSet(kLoopBudgetEnv))
        {
            settings->shader.loop_budget = kDefaultLoopBudget;
        }

        size_t programs = 0;
        const auto jobs = loadDiffJobs(opt.input, opt.name_filter, opt.names_file, shader::HwStage::cs, programs);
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
        const shader::TargetFeatures features = runner->targetFeatures();
        std::printf("Device: %s (64-wide subgroups: %s, texel buffers: %s)\n", runner->deviceName().c_str(),
                    features.subgroup64 ? "yes" : "no", features.texel_buffers ? "yes" : "no");
        std::printf("Compute programs: %zu, %zu distinct by code; seed %" PRIu64 ", %ux%ux%u workgroups, loop budget %u\n",
                    programs, jobs->size(), opt.seed, opt.groups[0], opt.groups[1], opt.groups[2],
                    ame::config().shader.loop_budget);
        std::fflush(stdout);

        std::vector<ProgramResult> results(jobs->size());
        const unsigned threads = opt.jobs ? opt.jobs : std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
        std::atomic<size_t> next{0};
        std::atomic<size_t> done{0};
        std::atomic<bool> stop{false};
        std::vector<std::thread> workers;
        workers.reserve(threads);
        for (unsigned t = 0; t < threads; ++t)
        {
            workers.emplace_back([&]() {
                for (size_t i; !stop.load() && (i = next.fetch_add(1)) < jobs->size();)
                {
                    results[i] = processProgram(*runner, opt, (*jobs)[i]);
                    if (!runner->usable() && !stop.exchange(true))
                    {
                        std::fprintf(stderr, "stopping at %s: %s\n", (*jobs)[i].name.c_str(), results[i].reason.c_str());
                    }
                    if (const size_t n = done.fetch_add(1) + 1; n % 100 == 0)
                    {
                        std::fprintf(stderr, "  %zu / %zu\n", n, jobs->size());
                    }
                }
            });
        }
        for (auto& w : workers) w.join();

        std::array<size_t, kResultCount> counts{};
        std::vector<size_t> order(jobs->size());
        for (size_t i = 0; i < order.size(); ++i)
        {
            order[i] = i;
            ++counts[static_cast<size_t>(results[i].result)];
        }
        // "different" first, then the other results; by name within one result.
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const auto key = [&](size_t i) {
                return std::tuple(results[i].result != Result::different, results[i].result,
                                  std::string_view((*jobs)[i].name));
            };
            return key(a) < key(b);
        });

        std::printf("\n");
        for (size_t i = 0; i < kResultCount; ++i)
        {
            std::printf("  %-16s %zu\n", resultName(static_cast<Result>(i)), counts[i]);
        }
        const size_t silent = static_cast<size_t>(std::count_if(results.begin(), results.end(), [](const ProgramResult& r) {
            return r.result == Result::identical && r.written_dwords == 0;
        }));
        std::printf("\nOf the identical programs, %zu left every writable resource as it was in the reference run.\n", silent);
        for (const Result shown : {Result::different, Result::unstable, Result::timeout})
        {
            if (counts[static_cast<size_t>(shown)] == 0) continue;
            std::printf("\n%s:\n", resultName(shown));
            for (const size_t i : order)
            {
                const ProgramResult& r = results[i];
                if (r.result != shown) continue;
                std::printf("  %s  blockers 0x%X (%s)", (*jobs)[i].name.c_str(), r.thread_blockers,
                            blockerNames(r.thread_blockers).c_str());
                if (shown != Result::timeout)
                {
                    std::printf("  %s%s%s", r.reason.c_str(), r.reason.empty() ? "" : ": ",
                                describeDifference(r.diff).c_str());
                }
                std::printf("\n");
            }
        }
        std::map<std::string, size_t> failures;
        for (const ProgramResult& r : results)
        {
            if (r.result == Result::compile_failed || r.result == Result::dispatch_failed)
            {
                ++failures[std::string(resultName(r.result)) + ": " + r.reason];
            }
        }
        if (!failures.empty())
        {
            std::printf("\nfailures by reason:\n");
            for (const auto& [reason, n] : failures)
            {
                std::printf("  %5zu  %s\n", n, reason.c_str());
            }
        }

        int rc = 0;
        if (opt.json_out)
        {
            if (writeJson(*opt.json_out, opt, *runner, *jobs, results, order, counts, programs))
            {
                std::printf("\nJSON report: %s\n", opt.json_out->string().c_str());
            }
            else
            {
                std::fprintf(stderr, "error: failed to write %s\n", opt.json_out->string().c_str());
                rc = 1;
            }
        }
        if (!runner->usable())
        {
            // The device may still be busy with the dispatch that hung; tearing it down could wait on that forever.
            log::flush();
            std::fflush(stdout);
            std::fflush(stderr);
            std::_Exit(2);
        }
        return rc;
    }
} // namespace ame::dev
