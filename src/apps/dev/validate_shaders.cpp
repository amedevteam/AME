#include "apps/dev/validate_shaders.hpp"

#include "apps/dev/shader_archive.hpp"
#include "common/config.hpp"
#include "common/hash.hpp"
#include "shader/compiler.hpp"
#include "shader/dxbc.hpp"
#include "shader/graphics.hpp"
#include "shader/gfx10_isa.hpp"
#include "shader/ir.hpp"
#include "shader/resource_tracker.hpp"
#include "shader/spirv_validate.hpp"
#include "shader/xbox_container.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace ame::dev
{
    namespace
    {
        enum class Verdict : uint8_t
        {
            ok,
            decode_failed,
            lift_failed,
            emit_failed,
            validation_failed,
        };

        constexpr size_t kVerdictCount = 5;

        const char* verdictName(Verdict v) noexcept
        {
            switch (v)
            {
            case Verdict::ok: return "ok";
            case Verdict::decode_failed: return "decode_failed";
            case Verdict::lift_failed: return "lift_failed";
            case Verdict::emit_failed: return "emit_failed";
            case Verdict::validation_failed: return "validation_failed";
            }
            return "?";
        }

        struct Options
        {
            std::vector<std::filesystem::path> inputs{};
            std::set<shader::HwStage> stages{};
            unsigned jobs{0};
            std::optional<std::filesystem::path> json_out{};
            std::optional<std::filesystem::path> dump_dir{};
            bool dump_all{false}; // --dump-all: every selected program, not only the failing ones
            // Empty: vulkan1.2 for compute, vulkan1.3 for graphics (mesh shaders need SPIR-V 1.4+ environments).
            std::string target_env{};
            std::string name_filter{};
            std::optional<size_t> min_ok{};
            size_t top{25};
            bool skip_if_missing{false};
            // The GPU whose translation to check (--target nvidia|radv): the features VkBackend derives there.
            bool target_radv{false};
            // Translate for a device without 64-wide subgroups (as on NVIDIA): wave64 compute / mesh dual-banked.
            bool subgroup32{false};
            bool rt_cut{false}; // TargetFeatures::rt_cut_measure
            bool rt_native{false}; // TargetFeatures::rt_native
            // Runtime-format typed buffers as storage buffers with in-shader conversion (as on NVIDIA).
            bool no_texel_buffers{false};
            bool strict_waves{false};
            // Compute without the DispatchX thread limits the runtime masks EXEC with (compileXboxProgram).
            bool no_dispatch_limits{false};
        };

        constexpr size_t kFallbackSources = static_cast<size_t>(shader::FallbackSource::root_pointer) + 1u;

        shader::TargetFeatures toolFeatures(const Options& opt)
        {
            shader::TargetFeatures f = xbox::d3d12::shaderFeaturesFor(
                opt.target_radv ? xbox::d3d12::ShaderTargetFacts::radv() : xbox::d3d12::ShaderTargetFacts::nvidia());
            if (opt.subgroup32) f.subgroup64 = false;
            f.rt_cut_measure = opt.rt_cut;
            f.rt_native = opt.rt_native;
            if (opt.no_texel_buffers) f.texel_buffers = false;
            f.per_thread_wave_ops = !opt.strict_waves;
            return f;
        }

        const char* fallbackSourceName(shader::FallbackSource s) noexcept
        {
            switch (s)
            {
            case shader::FallbackSource::none: return "none";
            case shader::FallbackSource::unknown: return "computed";
            case shader::FallbackSource::loaded: return "loaded_from_memory";
            case shader::FallbackSource::driver_user_data: return "driver_user_data";
            case shader::FallbackSource::root_pointer: return "root_pointer_dynamic_offset";
            }
            return "?";
        }

        struct ShaderResult
        {
            std::string label{};
            size_t file_offset{0};
            shader::HwStage stage{shader::HwStage::cs};
            bool wave32{true};
            uint64_t code_hash{0};
            size_t code_dwords{0};
            Verdict status{Verdict::ok};
            std::string reason{};   // Normalized bucket key
            std::string detail{};   // Raw first error line
            std::vector<std::string> unsupported_ops{};
            std::vector<uint16_t> live_in_vgprs{};
            std::vector<uint16_t> live_in_sgprs{};
            size_t fallback_bindings{0};
            std::array<size_t, kFallbackSources> fallback_by_source{}; // indexed by shader::FallbackSource
            size_t root_descriptor_bindings{0};
            size_t root_constant_reads{0}; // ResourcePlan::userData entries
            bool raw_addresses{false};     // GLOBAL accesses through the address table
            bool uses_dpp{false};
            size_t spirv_words{0};
            uint32_t dispatch_blocks{0};
            shader::CfgForm cfg{shader::CfgForm::linear};
            std::string cfg_fallback{};
            uint8_t wave_layout{0}; // 0 native, 1 dual-bank, 2 half wave (wave64 on 32-wide subgroups), 3 per thread, 4 simt
            uint32_t thread_blockers{0}; // shader::lane_blocker bits
            uint64_t spirv_hash{0};
            bool tir{false};          // translated through the typed per-thread IR (AME_SHADER_IR)
            std::string tir_decline{}; // why the IR path was not taken
            shader::RtCoverage rt{};
            std::vector<uint32_t> invalid_spirv{}; // Retained only for --dump
        };

        void countBindings(const shader::ResourcePlan& plan, ShaderResult& r)
        {
            r.fallback_bindings = 0;
            r.fallback_by_source = {};
            r.root_descriptor_bindings = 0;
            for (const auto& b : plan.bindings)
            {
                if (b.is_fallback)
                {
                    ++r.fallback_bindings;
                    ++r.fallback_by_source[static_cast<size_t>(b.fallback)];
                }
                if (b.is_root_descriptor) ++r.root_descriptor_bindings;
            }
            r.root_constant_reads = plan.user_data.size();
            r.raw_addresses = plan.addressTable() != nullptr;
        }

        struct ContainerResult
        {
            std::vector<ShaderResult> shaders{};
            bool extract_failed{false};
            std::string extract_error{};
        };

        struct InputContainer
        {
            std::string label{}; // Archive name, or "<file>@<offset>" for unnamed blobs
            ArchiveShader shader{};
        };

        std::optional<shader::HwStage> parseStage(std::string_view s) noexcept
        {
            static constexpr std::pair<std::string_view, shader::HwStage> kStages[] = {
                {"ls", shader::HwStage::ls}, {"hs", shader::HwStage::hs}, {"es", shader::HwStage::es},
                {"gs", shader::HwStage::gs}, {"vs", shader::HwStage::vs}, {"ps", shader::HwStage::ps},
                {"ms", shader::HwStage::ms}, {"ngg", shader::HwStage::ms}, {"cs", shader::HwStage::cs},
            };
            for (const auto& [name, st] : kStages)
            {
                if (s.size() == name.size() &&
                    std::equal(s.begin(), s.end(), name.begin(), [](char a, char b) {
                        return std::tolower(static_cast<unsigned char>(a)) == b;
                    }))
                {
                    return st;
                }
            }
            return std::nullopt;
        }

        bool isWordChar(char c) noexcept
        {
            return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_';
        }

        // Collapses per-shader noise (offsets, ids, quoted names) so identical failure causes share a bucket, while
        // keeping digits embedded in identifiers such as opcode names (v_cvt_f32_f16).
        std::string normalizeReason(std::string_view msg)
        {
            std::string out;
            out.reserve(msg.size());
            for (size_t i = 0; i < msg.size();)
            {
                const char c = msg[i];
                if (c == '\'')
                {
                    const size_t close = msg.find('\'', i + 1);
                    if (close != std::string_view::npos)
                    {
                        out += "'_'";
                        i = close + 1;
                        continue;
                    }
                }
                const bool boundary = out.empty() || !isWordChar(out.back());
                if (boundary && std::isdigit(static_cast<unsigned char>(c)) != 0)
                {
                    size_t j = i;
                    if (c == '0' && j + 1 < msg.size() && (msg[j + 1] == 'x' || msg[j + 1] == 'X'))
                    {
                        j += 2;
                        while (j < msg.size() && std::isxdigit(static_cast<unsigned char>(msg[j])) != 0) ++j;
                    }
                    else
                    {
                        while (j < msg.size() && std::isdigit(static_cast<unsigned char>(msg[j])) != 0) ++j;
                    }
                    if (j >= msg.size() || !isWordChar(msg[j]))
                    {
                        out += 'N';
                        i = j;
                        continue;
                    }
                }
                out += c;
                ++i;
            }
            constexpr size_t kMaxReason = 160;
            if (out.size() > kMaxReason)
            {
                out.resize(kMaxReason);
                out += "...";
            }
            return out;
        }

        std::string trim(std::string_view s)
        {
            while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())) != 0) s.remove_prefix(1);
            while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())) != 0) s.remove_suffix(1);
            return std::string(s);
        }

        // spirv-val reports "error: line N: <message>" followed by the offending instruction; keep only the message.
        std::string firstSpirvValError(const std::string& log)
        {
            std::istringstream iss(log);
            std::string line;
            while (std::getline(iss, line))
            {
                std::string_view v = line;
                if (!v.starts_with("error:")) continue;
                v.remove_prefix(6);
                std::string t = trim(v);
                v = t;
                if (v.starts_with("line "))
                {
                    if (const size_t colon = v.find(':'); colon != std::string_view::npos)
                    {
                        v.remove_prefix(colon + 1);
                    }
                }
                return trim(v);
            }
            for (std::istringstream again(log); std::getline(again, line);)
            {
                if (!trim(line).empty()) return trim(line);
            }
            return {};
        }

        std::string targetEnvFor(const Options& opt, shader::HwStage stage)
        {
            if (!opt.target_env.empty()) return opt.target_env;
            return stage == shader::HwStage::cs ? "vulkan1.2" : "vulkan1.3";
        }

        bool usesDpp(std::span<const shader::gfx10::Instruction> insts) noexcept
        {
            using E = shader::gfx10::Encoding;
            for (const auto& inst : insts)
            {
                if ((inst.enc == E::vop1 || inst.enc == E::vop2 || inst.enc == E::vopc) && inst.word_count >= 2)
                {
                    const uint32_t src0 = inst.words[0] & 0x1FFu;
                    if (src0 == 0xFAu || src0 == 0xE9u || src0 == 0xEAu) return true;
                }
            }
            return false;
        }

        // The lifter stops at the first unsupported instruction, so lift each distinct opcode in isolation to
        // recover the complete set of lift blockers for this program.
        std::vector<std::string> probeUnsupportedOps(std::span<const shader::gfx10::Instruction> insts)
        {
            std::set<shader::gfx10::OpId> seen;
            std::vector<std::string> out;
            for (const auto& inst : insts)
            {
                if (!seen.insert(inst.id).second) continue;
                std::string err;
                if (!shader::ir::liftProgram(std::span(&inst, 1), &err) && err.starts_with("Unsupported"))
                {
                    out.emplace_back(inst.name.empty() ? "<unnamed>" : std::string(inst.name));
                }
            }
            std::sort(out.begin(), out.end());
            return out;
        }

        // Registers read before any write in program order: an approximation of the initial wave state a stage
        // relies on (control flow is ignored, so a write on one path hides a read on another).
        void collectLiveIns(std::span<const shader::gfx10::Instruction> insts, ShaderResult& r)
        {
            using K = shader::gfx10::Operand::Kind;
            std::array<bool, 256> v_written{};
            std::array<bool, 128> s_written{};
            std::set<uint16_t> live_v;
            std::set<uint16_t> live_s;
            auto read = [&](const shader::gfx10::Operand& op) {
                for (uint16_t d = 0; d < std::max<uint8_t>(op.dwords, 1); ++d)
                {
                    const uint16_t reg = static_cast<uint16_t>(op.reg + d);
                    if (op.type == K::vgpr && reg < v_written.size() && !v_written[reg]) live_v.insert(reg);
                    if (op.type == K::sgpr && reg < s_written.size() && !s_written[reg]) live_s.insert(reg);
                }
            };
            auto write = [&](const shader::gfx10::Operand& op) {
                for (uint16_t d = 0; d < std::max<uint8_t>(op.dwords, 1); ++d)
                {
                    const uint16_t reg = static_cast<uint16_t>(op.reg + d);
                    if (op.type == K::vgpr && reg < v_written.size()) v_written[reg] = true;
                    if (op.type == K::sgpr && reg < s_written.size()) s_written[reg] = true;
                }
            };
            for (const auto& inst : insts)
            {
                for (uint8_t i = 0; i < inst.src_count; ++i) read(inst.src[i]);
                write(inst.dst);
                write(inst.sdst);
            }
            r.live_in_vgprs.assign(live_v.begin(), live_v.end());
            r.live_in_sgprs.assign(live_s.begin(), live_s.end());
        }

        void setFailure(ShaderResult& r, Verdict v, std::string_view detail)
        {
            r.status = v;
            r.detail = trim(detail);
            r.reason = normalizeReason(r.detail);
        }

        ShaderResult processProgram(const Options& opt, const shader::NativeProgram& prog, std::string label,
                                      size_t file_offset)
        {
            ShaderResult r{};
            r.label = std::move(label);
            r.file_offset = file_offset;
            r.stage = prog.stage;
            r.wave32 = prog.wave32;
            r.code_hash = shader::programCodeHash(prog.code);
            r.code_dwords = prog.code.size();

            std::string err;
            auto decoded = shader::gfx10::decodeProgram(prog.code, &err);
            if (!decoded)
            {
                setFailure(r, Verdict::decode_failed, err);
                return r;
            }
            r.uses_dpp = usesDpp(*decoded);
            collectLiveIns(*decoded, r);

            const bool graphics = prog.stage != shader::HwStage::cs;
            if (!graphics)
            {
                countBindings(
                    shader::analyzeResources(*decoded, prog.root_layout, prog.used_resources, prog.compute_pgm_rsrc2), r);
            }

            if (!shader::ir::liftProgram(*decoded, &err))
            {
                setFailure(r, Verdict::lift_failed, err);
                r.unsupported_ops = probeUnsupportedOps(*decoded);
                return r;
            }

            err.clear();
            std::vector<uint32_t> words;
            if (graphics)
            {
                shader::GraphicsCompileOptions gopts{};
                gopts.features = toolFeatures(opt);
                auto compiled = shader::compileGraphicsStage(prog, gopts, &err);
                if (!compiled)
                {
                    setFailure(r, Verdict::emit_failed, err);
                    return r;
                }
                countBindings(compiled->resources, r);
                r.dispatch_blocks = compiled->dispatch_blocks;
                r.cfg = compiled->cfg;
                r.cfg_fallback = compiled->cfg_fallback;
                r.thread_blockers = compiled->thread_blockers;
                r.tir = compiled->tir;
                r.tir_decline = compiled->tir_decline;
                if (compiled->per_thread)
                {
                    r.wave_layout = 3u;
                }
                else if (!prog.wave32 && !gopts.features.subgroup64)
                {
                    r.wave_layout = prog.stage == shader::HwStage::ms ? 1u : 2u;
                }
                words = std::move(compiled->spirv);
            }
            else
            {
                const shader::TargetFeatures features = toolFeatures(opt);
                // The runtime's translation (compileXboxCompute) unless --no-dispatch-limits.
                std::optional<shader::CompiledSpirv> compiled;
                if (opt.no_dispatch_limits)
                {
                    compiled = shader::compileXboxProgram(prog, &err, features);
                }
                else if (auto c = shader::compileXboxCompute(prog, &err, features))
                {
                    compiled = std::move(c->spirv);
                }
                if (!compiled)
                {
                    setFailure(r, Verdict::emit_failed, err);
                    return r;
                }
                r.dispatch_blocks = compiled->dispatch_blocks;
                r.cfg = compiled->cfg;
                r.cfg_fallback = compiled->cfg_fallback;
                r.wave_layout = compiled->per_thread ? 3u : compiled->simt ? 4u : compiled->dual_bank ? 1u : compiled->half_wave ? 2u : 0u;
                r.thread_blockers = compiled->thread_blockers;
                r.tir = compiled->tir;
                r.tir_decline = compiled->tir_decline;
                r.rt = compiled->rt;
                words = std::move(compiled->words);
            }
            r.spirv_words = words.size();
            r.spirv_hash = fnv1a(words);

            if (auto log = shader::validateSpirv(words, targetEnvFor(opt, prog.stage)))
            {
                const std::string first = firstSpirvValError(*log);
                setFailure(r, Verdict::validation_failed, first);
                r.detail = trim(*log);
                if (opt.dump_dir) r.invalid_spirv = std::move(words);
            }
            return r;
        }

        std::string sanitizeFileName(std::string_view s)
        {
            std::string out;
            for (const char c : s)
            {
                out += (isWordChar(c) || c == '-' || c == '.') ? c : '_';
            }
            return out;
        }

        ContainerResult processContainer(const Options& opt, const InputContainer& in)
        {
            ContainerResult cr{};
            std::string err;
            auto container = shader::DxbcContainer::parse(in.shader.dxbc, &err);
            if (!container)
            {
                cr.extract_failed = true;
                cr.extract_error = err;
                return cr;
            }
            auto programs = shader::extractXboxPrograms(*container, &err);
            if (!programs)
            {
                cr.extract_failed = true;
                cr.extract_error = err;
                return cr;
            }

            for (size_t p = 0; p < programs->size(); ++p)
            {
                const auto& prog = (*programs)[p];
                if (!opt.stages.empty() && opt.stages.count(prog.stage) == 0) continue;
                std::string label = in.label;
                if (programs->size() > 1)
                {
                    label += "#" + std::to_string(p) + ":" + shader::hwStageName(prog.stage);
                }
                cr.shaders.push_back(processProgram(opt, prog, std::move(label), in.shader.file_offset));

                auto& r = cr.shaders.back();
                if (opt.dump_dir && (r.status != Verdict::ok || opt.dump_all))
                {
                    // Archive names repeat across shader packs, so the offset keeps dump files distinct.
                    std::string stem = sanitizeFileName(r.label);
                    if (!in.shader.name.empty()) stem += "_" + hexOffset(in.shader.file_offset);
                    std::ofstream dxbc(*opt.dump_dir / (stem + ".dxbc"), std::ios::binary | std::ios::trunc);
                    dxbc.write(reinterpret_cast<const char*>(in.shader.dxbc.data()),
                               static_cast<std::streamsize>(in.shader.dxbc.size()));
                    if (!r.invalid_spirv.empty())
                    {
                        std::ofstream spv(*opt.dump_dir / (stem + ".spv"), std::ios::binary | std::ios::trunc);
                        spv.write(reinterpret_cast<const char*>(r.invalid_spirv.data()),
                                  static_cast<std::streamsize>(r.invalid_spirv.size() * sizeof(uint32_t)));
                        r.invalid_spirv = {};
                    }
                }
            }
            return cr;
        }

        struct Bucket
        {
            Verdict status{};
            std::string reason{};
            std::vector<const ShaderResult*> shaders{};
        };

        struct OpBlocker
        {
            std::string op{};
            size_t shaders{0};
            size_t sole_blocker{0};
        };

        struct UnlockStep
        {
            std::string op{};
            size_t newly_unlocked{0};
            size_t cumulative_unlocked{0};
        };

        struct StageStats
        {
            size_t programs{0};
            std::array<size_t, kVerdictCount> counts{};
            std::map<uint16_t, size_t> live_in_vgprs{};
            std::map<uint16_t, size_t> live_in_sgprs{};
            std::array<size_t, 3> ok_by_cfg{};                   // indexed by shader::CfgForm
            std::array<size_t, 5> ok_by_wave_layout{};           // indexed by ShaderResult::wave_layout
            std::map<std::string, size_t> cfg_fallback_reasons{}; // ok programs left on the dispatch loop
            size_t ok_words{0};
            size_t tir_programs{0}; // ok programs translated through the IR
            size_t tir_words{0};
            std::map<std::string, size_t> tir_declines{};
            // Ray tracing (docs/native_raytracing.md): ok programs with intersect sites, those of them in TIR, and
            // the TIR programs' traversal loops.
            size_t rt_programs{0};
            size_t rt_tir_programs{0};
            size_t rt_sites{0};
            shader::RtCoverage rt{};
            size_t rt_lifted_programs{0};
            size_t rt_order_dependent{0}; // lifted programs whose results follow the query's candidate order
            std::map<std::string, size_t> lift_declines{}; // rt_native: why programs with traversals did not lift
            // rt_native, per program with traversals: its label, traversals lifted, the decline (or the lift's
            // assumptions) and whether the lift is order-dependent.
            std::vector<std::tuple<std::string, uint32_t, std::string, bool>> lift_programs{};
        };

        struct Census
        {
            size_t containers{0};
            std::map<shader::HwStage, StageStats> stages{};
            size_t extract_failures{0};
            std::vector<std::pair<std::string, std::string>> extract_examples{};
            std::vector<const ShaderResult*> all{};
            std::array<size_t, kVerdictCount> counts{};
            size_t unique_programs{0};
            size_t unique_ok{0};
            size_t ok_with_fallback_bindings{0};
            std::array<size_t, kFallbackSources> fallback_by_source{}; // bindings in ok programs
            size_t ok_with_root_descriptors{0};
            size_t ok_reading_root_constants{0};
            size_t ok_with_raw_addresses{0};
            size_t ok_with_dpp{0};
            size_t ok_clean{0};
            size_t lift_blocked{0};
            std::vector<Bucket> buckets{};
            std::vector<OpBlocker> blockers{};
            std::vector<UnlockStep> unlock_order{};
        };

        Census buildCensus(const std::vector<InputContainer>& inputs, const std::vector<ContainerResult>& results)
        {
            Census c{};
            c.containers = inputs.size();
            std::map<std::pair<Verdict, std::string>, std::vector<const ShaderResult*>> by_reason;
            std::set<uint64_t> unique_all;
            std::set<uint64_t> unique_ok;
            std::map<std::string, OpBlocker> blockers;
            std::vector<const std::vector<std::string>*> blocked_sets;

            for (size_t i = 0; i < results.size(); ++i)
            {
                const auto& cr = results[i];
                if (cr.extract_failed)
                {
                    ++c.extract_failures;
                    if (c.extract_examples.size() < 10)
                    {
                        c.extract_examples.emplace_back(inputs[i].label, cr.extract_error);
                    }
                    continue;
                }
                for (const auto& r : cr.shaders)
                {
                    c.all.push_back(&r);
                    ++c.counts[static_cast<size_t>(r.status)];
                    auto& st = c.stages[r.stage];
                    ++st.programs;
                    ++st.counts[static_cast<size_t>(r.status)];
                    for (const uint16_t v : r.live_in_vgprs) ++st.live_in_vgprs[v];
                    for (const uint16_t sg : r.live_in_sgprs) ++st.live_in_sgprs[sg];
                    unique_all.insert(r.code_hash);
                    if (r.status == Verdict::ok)
                    {
                        unique_ok.insert(r.code_hash);
                        if (r.fallback_bindings > 0) ++c.ok_with_fallback_bindings;
                        for (size_t k = 0; k < kFallbackSources; ++k) c.fallback_by_source[k] += r.fallback_by_source[k];
                        if (r.root_descriptor_bindings > 0) ++c.ok_with_root_descriptors;
                        if (r.root_constant_reads > 0) ++c.ok_reading_root_constants;
                        if (r.raw_addresses) ++c.ok_with_raw_addresses;
                        if (r.uses_dpp) ++c.ok_with_dpp;
                        if (r.fallback_bindings == 0 && !r.uses_dpp) ++c.ok_clean;
                        ++st.ok_by_cfg[static_cast<size_t>(r.cfg)];
                        if (!r.wave32) ++st.ok_by_wave_layout[r.wave_layout];
                        if (r.cfg == shader::CfgForm::dispatch_loop) ++st.cfg_fallback_reasons[r.cfg_fallback];
                        st.ok_words += r.spirv_words;
                        if (r.tir)
                        {
                            ++st.tir_programs;
                            st.tir_words += r.spirv_words;
                        }
                        else if (!r.tir_decline.empty())
                        {
                            ++st.tir_declines[r.tir_decline];
                        }
                        if (r.rt.sites != 0u)
                        {
                            ++st.rt_programs;
                            st.rt_sites += r.rt.sites;
                            if (r.tir) ++st.rt_tir_programs;
                            st.rt.traversals += r.rt.traversals;
                            st.rt.short_stack += r.rt.short_stack;
                            st.rt.one_exit += r.rt.one_exit;
                            st.rt.any_hit += r.rt.any_hit;
                            st.rt.live_outs += r.rt.live_outs;
                            st.rt.live_outs_unknown += r.rt.live_outs_unknown;
                            st.rt.classified += r.rt.classified;
                            st.rt.tir_sites += r.rt.tir_sites;
                            st.rt.sites_outside += r.rt.sites_outside;
                            st.rt.lifted += r.rt.lifted;
                            if (r.rt.lifted != 0u) ++st.rt_lifted_programs;
                            if (r.rt.lifted != 0u && r.rt.order_dependent) ++st.rt_order_dependent;
                            if (r.rt.lifted == 0u && !r.rt.lift_decline.empty()) ++st.lift_declines[r.rt.lift_decline];
                            if (r.rt.lifted != 0u || !r.rt.lift_decline.empty())
                                st.lift_programs.emplace_back(r.label, r.rt.lifted, r.rt.lift_decline, r.rt.order_dependent);
                        }
                        continue;
                    }
                    by_reason[{r.status, r.reason}].push_back(&r);
                    if (r.status == Verdict::lift_failed && !r.unsupported_ops.empty())
                    {
                        ++c.lift_blocked;
                        blocked_sets.push_back(&r.unsupported_ops);
                        for (const auto& op : r.unsupported_ops)
                        {
                            auto& b = blockers[op];
                            b.op = op;
                            ++b.shaders;
                            if (r.unsupported_ops.size() == 1) ++b.sole_blocker;
                        }
                    }
                }
            }
            c.unique_programs = unique_all.size();
            c.unique_ok = unique_ok.size();

            for (auto& [key, list] : by_reason)
            {
                c.buckets.push_back({key.first, key.second, std::move(list)});
            }
            std::stable_sort(c.buckets.begin(), c.buckets.end(), [](const Bucket& a, const Bucket& b) {
                return a.shaders.size() > b.shaders.size();
            });

            for (auto& [op, b] : blockers) c.blockers.push_back(b);
            std::stable_sort(c.blockers.begin(), c.blockers.end(), [](const OpBlocker& a, const OpBlocker& b) {
                return a.shaders != b.shaders ? a.shaders > b.shaders : a.sole_blocker > b.sole_blocker;
            });

            // Greedy set cover: repeatedly add the opcode that fully unblocks the most remaining shaders, falling
            // back to the most widely used one when no single addition unblocks anything.
            std::set<std::string> chosen;
            std::vector<bool> unlocked(blocked_sets.size(), false);
            size_t cumulative = 0;
            while (chosen.size() < blockers.size() && cumulative < blocked_sets.size())
            {
                std::map<std::string, std::pair<size_t, size_t>> gain; // op -> (unlocks, uses)
                for (size_t i = 0; i < blocked_sets.size(); ++i)
                {
                    if (unlocked[i]) continue;
                    std::vector<const std::string*> missing;
                    for (const auto& op : *blocked_sets[i])
                    {
                        if (chosen.count(op) == 0) missing.push_back(&op);
                    }
                    for (const auto* op : missing) ++gain[*op].second;
                    if (missing.size() == 1) ++gain[*missing[0]].first;
                }
                if (gain.empty()) break;
                const auto best = std::max_element(gain.begin(), gain.end(), [](const auto& a, const auto& b) {
                    return a.second < b.second; // map order keeps ties deterministic (first name wins)
                });
                chosen.insert(best->first);
                size_t newly = 0;
                for (size_t i = 0; i < blocked_sets.size(); ++i)
                {
                    if (unlocked[i]) continue;
                    if (std::all_of(blocked_sets[i]->begin(), blocked_sets[i]->end(),
                                    [&](const std::string& op) { return chosen.count(op) != 0; }))
                    {
                        unlocked[i] = true;
                        ++newly;
                    }
                }
                cumulative += newly;
                c.unlock_order.push_back({best->first, newly, cumulative});
            }
            return c;
        }

        void printCensus(const Census& c, const Options& opt, double seconds)
        {
            const size_t total = c.all.size();
            auto pct = [&](size_t n) {
                return total ? 100.0 * static_cast<double>(n) / static_cast<double>(total) : 0.0;
            };

            std::printf("\n=== SHADER BATCH VALIDATION (spirv-val --target-env %s) ===\n",
                        opt.target_env.empty() ? "vulkan1.2 (cs) / vulkan1.3 (graphics)" : opt.target_env.c_str());
            std::printf("  DXBC containers:        %zu (extract failures: %zu)\n", c.containers, c.extract_failures);
            std::printf("  Programs validated:     %zu (%zu unique by code hash)\n", total, c.unique_programs);
            for (size_t v = 0; v < kVerdictCount; ++v)
            {
                std::printf("  %-22s  %6zu  (%5.1f%%)\n", verdictName(static_cast<Verdict>(v)), c.counts[v],
                            pct(c.counts[v]));
            }
            std::printf("  ok (unique code):       %zu\n", c.unique_ok);
            std::printf("  ok w/ fallback binding: %zu  (descriptor provenance not traced to root table/oracle)\n",
                        c.ok_with_fallback_bindings);
            std::printf("    fallback bindings by source:");
            for (size_t k = 1; k < kFallbackSources; ++k)
            {
                std::printf(" %s %zu", fallbackSourceName(static_cast<shader::FallbackSource>(k)),
                            c.fallback_by_source[k]);
            }
            std::printf("\n");
            std::printf("  ok w/ root descriptor:  %zu\n", c.ok_with_root_descriptors);
            std::printf("  ok reading root consts: %zu\n", c.ok_reading_root_constants);
            std::printf("  ok w/ raw addresses:    %zu  (global VAs through the address table)\n", c.ok_with_raw_addresses);
            std::printf("  ok w/ DPP lane ops:     %zu\n", c.ok_with_dpp);
            std::printf("  ok, neither of above:   %zu\n", c.ok_clean);
            std::printf("  Elapsed:                %.1f s\n", seconds);

            std::printf("\nPer stage:\n  %-5s %8s", "stage", "programs");
            for (size_t v = 0; v < kVerdictCount; ++v) std::printf(" %17s", verdictName(static_cast<Verdict>(v)));
            std::printf("\n");
            for (const auto& [stage, st] : c.stages)
            {
                std::printf("  %-5s %8zu", shader::hwStageName(stage), st.programs);
                for (size_t v = 0; v < kVerdictCount; ++v) std::printf(" %17zu", st.counts[v]);
                std::printf("\n");
            }

            std::printf("\nControl flow of ok programs by stage:\n  %-5s %8s %10s %13s\n", "stage", "linear", "structured",
                        "dispatch_loop");
            for (const auto& [stage, st] : c.stages)
            {
                std::printf("  %-5s %8zu %10zu %13zu", shader::hwStageName(stage), st.ok_by_cfg[0], st.ok_by_cfg[1],
                            st.ok_by_cfg[2]);
                for (const auto& [why, n] : st.cfg_fallback_reasons) std::printf("  [%s: %zu]", why.c_str(), n);
                std::printf("\n");
            }

            std::printf("\nWave64 ok programs by layout:\n  %-5s %8s %10s %10s %10s\n", "stage", "native", "dual_bank",
                        "half_wave", "per_thread");
            for (const auto& [stage, st] : c.stages)
            {
                std::printf("  %-5s %8zu %10zu %10zu %10zu\n", shader::hwStageName(stage), st.ok_by_wave_layout[0],
                            st.ok_by_wave_layout[1], st.ok_by_wave_layout[2], st.ok_by_wave_layout[3]);
            }

            // AME_SHADER_IR: how much of each stage the typed per-thread IR translates, and why it declines the rest.
            for (const auto& [stage, st] : c.stages)
            {
                if (st.tir_programs == 0u && st.tir_declines.empty()) continue;
                const size_t ok = st.counts[static_cast<size_t>(Verdict::ok)];
                std::printf("\nTIR %s: %zu of %zu ok programs (%.1f%%), %zu of %zu SPIR-V words in them\n",
                            shader::hwStageName(stage), st.tir_programs, ok,
                            ok != 0u ? 100.0 * static_cast<double>(st.tir_programs) / static_cast<double>(ok) : 0.0,
                            st.tir_words, st.ok_words);
                std::vector<std::pair<size_t, std::string>> ranked;
                for (const auto& [why, n] : st.tir_declines) ranked.emplace_back(n, why);
                std::sort(ranked.begin(), ranked.end(), std::greater<>());
                for (size_t i = 0; i < ranked.size() && i < opt.top; ++i)
                {
                    std::printf("  %6zu  %s\n", ranked[i].first, ranked[i].second.c_str());
                }
            }

            // Ray tracing: the XboxRayQuery traversal loops a native ray query lift would replace.
            for (const auto& [stage, st] : c.stages)
            {
                if (st.rt_programs == 0u) continue;
                std::printf("\nRay tracing %s: %zu ok programs with %zu intersect sites, %zu of them in TIR\n",
                            shader::hwStageName(stage), st.rt_programs, st.rt_sites, st.rt_tir_programs);
                std::printf("  intersect sites in TIR %u, %u of them outside any traversal loop\n", st.rt.tir_sites,
                            st.rt.sites_outside);
                std::printf("  traversals %u (ShortStack %u, HT %u), one exit %u, any-hit reads %u\n", st.rt.traversals,
                            st.rt.short_stack, st.rt.traversals - st.rt.short_stack, st.rt.one_exit, st.rt.any_hit);
                std::printf("  exported values %u, %u of no known kind; traversals with every export known %u\n",
                            st.rt.live_outs, st.rt.live_outs_unknown, st.rt.classified);
                if (st.rt_lifted_programs == 0u && st.lift_declines.empty()) continue;
                std::printf("  lifted to native ray queries: %u traversals in %zu programs, %zu of them order-dependent\n",
                            st.rt.lifted, st.rt_lifted_programs, st.rt_order_dependent);
                std::vector<std::pair<size_t, std::string>> ranked;
                for (const auto& [why, n] : st.lift_declines) ranked.emplace_back(n, why);
                std::sort(ranked.begin(), ranked.end(), std::greater<>());
                for (size_t i = 0; i < ranked.size() && i < opt.top; ++i)
                {
                    std::printf("  %6zu  %s\n", ranked[i].first, ranked[i].second.c_str());
                }
                std::vector<std::tuple<std::string, uint32_t, std::string, bool>> progs = st.lift_programs;
                std::sort(progs.begin(), progs.end());
                for (const auto& [label, lifted, why, order] : progs)
                {
                    const char* tag = order ? " [order-dependent]" : "";
                    if (lifted != 0u && !why.empty()) std::printf("    lifted %3u  %s%s (%s)\n", lifted, label.c_str(), tag, why.c_str());
                    else if (lifted != 0u) std::printf("    lifted %3u  %s%s\n", lifted, label.c_str(), tag);
                    else std::printf("    declined    %s: %s\n", label.c_str(), why.c_str());
                }
            }

            // Registers read before written, i.e. the initial wave state each stage relies on (>= 1% of programs).
            std::printf("\nLive-in registers by stage (programs reading the register before writing it):\n");
            for (const auto& [stage, st] : c.stages)
            {
                auto print_regs = [&](const char* prefix, const std::map<uint16_t, size_t>& regs) {
                    std::printf("  %-3s %s:", shader::hwStageName(stage), prefix);
                    for (const auto& [reg, n] : regs)
                    {
                        if (n * 100 >= st.programs) std::printf(" %s%u=%zu", prefix, unsigned(reg), n);
                    }
                    std::printf("\n");
                };
                print_regs("v", st.live_in_vgprs);
                print_regs("s", st.live_in_sgprs);
            }

            if (!c.extract_examples.empty())
            {
                std::printf("\nExtract failures (first %zu):\n", c.extract_examples.size());
                for (const auto& [name, err] : c.extract_examples)
                {
                    std::printf("  - %s: %s\n", name.c_str(), err.c_str());
                }
            }

            std::printf("\nTop failure buckets (%zu total):\n", c.buckets.size());
            for (size_t i = 0; i < std::min(opt.top, c.buckets.size()); ++i)
            {
                const auto& b = c.buckets[i];
                std::printf("  %5zu  %-17s  %s\n", b.shaders.size(), verdictName(b.status), b.reason.c_str());
                for (size_t e = 0; e < std::min<size_t>(3, b.shaders.size()); ++e)
                {
                    std::printf("         e.g. %s\n", b.shaders[e]->label.c_str());
                }
            }

            if (!c.blockers.empty())
            {
                std::printf("\nLift blockers by opcode (%zu shaders blocked; per-opcode isolated lift probe):\n",
                            c.lift_blocked);
                std::printf("  %-32s  %8s  %12s\n", "opcode", "shaders", "sole blocker");
                for (size_t i = 0; i < std::min(opt.top, c.blockers.size()); ++i)
                {
                    const auto& b = c.blockers[i];
                    std::printf("  %-32s  %8zu  %12zu\n", b.op.c_str(), b.shaders, b.sole_blocker);
                }

                std::printf("\nGreedy unlock order (shaders that would pass the lifter, cumulative):\n");
                for (size_t i = 0; i < std::min(opt.top, c.unlock_order.size()); ++i)
                {
                    const auto& s = c.unlock_order[i];
                    std::printf("  %2zu. %-32s  +%-5zu  = %zu\n", i + 1, s.op.c_str(), s.newly_unlocked,
                                s.cumulative_unlocked);
                }
            }
        }

        bool writeJson(const Census& c, const Options& opt, const std::filesystem::path& path)
        {
            std::ofstream o(path, std::ios::binary | std::ios::trunc);
            if (!o) return false;

            o << "{\n  \"target_env\": \"" << jsonEscape(opt.target_env.empty() ? "auto" : opt.target_env) << "\",\n";
            o << "  \"containers\": " << c.containers << ",\n";
            o << "  \"extract_failures\": " << c.extract_failures << ",\n";
            o << "  \"programs\": " << c.all.size() << ",\n";
            o << "  \"unique_programs\": " << c.unique_programs << ",\n";
            o << "  \"counts\": {";
            for (size_t v = 0; v < kVerdictCount; ++v)
            {
                o << (v ? ", " : "") << "\"" << verdictName(static_cast<Verdict>(v)) << "\": " << c.counts[v];
            }
            o << "},\n";
            o << "  \"unique_ok\": " << c.unique_ok << ",\n";
            o << "  \"ok_with_fallback_bindings\": " << c.ok_with_fallback_bindings << ",\n";
            o << "  \"fallback_bindings_by_source\": {";
            for (size_t k = 1; k < kFallbackSources; ++k)
            {
                o << (k > 1 ? ", " : "") << "\"" << fallbackSourceName(static_cast<shader::FallbackSource>(k))
                  << "\": " << c.fallback_by_source[k];
            }
            o << "},\n";
            o << "  \"ok_with_root_descriptors\": " << c.ok_with_root_descriptors << ",\n";
            o << "  \"ok_reading_root_constants\": " << c.ok_reading_root_constants << ",\n";
            o << "  \"ok_with_raw_addresses\": " << c.ok_with_raw_addresses << ",\n";
            o << "  \"ok_with_dpp\": " << c.ok_with_dpp << ",\n";
            o << "  \"ok_clean\": " << c.ok_clean << ",\n";

            o << "  \"buckets\": [\n";
            for (size_t i = 0; i < c.buckets.size(); ++i)
            {
                const auto& b = c.buckets[i];
                o << "    {\"status\": \"" << verdictName(b.status) << "\", \"reason\": \"" << jsonEscape(b.reason)
                  << "\", \"count\": " << b.shaders.size() << ", \"examples\": [";
                for (size_t e = 0; e < std::min<size_t>(10, b.shaders.size()); ++e)
                {
                    o << (e ? ", " : "") << "\"" << jsonEscape(b.shaders[e]->label) << "\"";
                }
                o << "]}" << (i + 1 < c.buckets.size() ? "," : "") << "\n";
            }
            o << "  ],\n";

            o << "  \"lift_blockers\": [\n";
            for (size_t i = 0; i < c.blockers.size(); ++i)
            {
                const auto& b = c.blockers[i];
                o << "    {\"op\": \"" << jsonEscape(b.op) << "\", \"shaders\": " << b.shaders
                  << ", \"sole_blocker\": " << b.sole_blocker << "}" << (i + 1 < c.blockers.size() ? "," : "")
                  << "\n";
            }
            o << "  ],\n";

            o << "  \"unlock_order\": [\n";
            for (size_t i = 0; i < c.unlock_order.size(); ++i)
            {
                const auto& s = c.unlock_order[i];
                o << "    {\"op\": \"" << jsonEscape(s.op) << "\", \"newly_unlocked\": " << s.newly_unlocked
                  << ", \"cumulative\": " << s.cumulative_unlocked << "}"
                  << (i + 1 < c.unlock_order.size() ? "," : "") << "\n";
            }
            o << "  ],\n";

            o << "  \"shaders\": [\n";
            for (size_t i = 0; i < c.all.size(); ++i)
            {
                const auto& r = *c.all[i];
                char hash[24];
                std::snprintf(hash, sizeof(hash), "%016" PRIx64, r.code_hash);
                char spirv_hash[24];
                std::snprintf(spirv_hash, sizeof(spirv_hash), "%016" PRIx64, r.spirv_hash);
                o << "    {\"name\": \"" << jsonEscape(r.label) << "\", \"offset\": " << r.file_offset
                  << ", \"stage\": \"" << shader::hwStageName(r.stage) << "\", \"wave\": " << (r.wave32 ? 32 : 64) << ", \"code_hash\": \"" << hash
                  << "\", \"code_dwords\": " << r.code_dwords << ", \"status\": \"" << verdictName(r.status)
                  << "\"";
                if (r.status != Verdict::ok)
                {
                    o << ", \"reason\": \"" << jsonEscape(r.reason) << "\", \"detail\": \"" << jsonEscape(r.detail)
                      << "\"";
                }
                if (!r.unsupported_ops.empty())
                {
                    o << ", \"unsupported_ops\": [";
                    for (size_t k = 0; k < r.unsupported_ops.size(); ++k)
                    {
                        o << (k ? ", " : "") << "\"" << jsonEscape(r.unsupported_ops[k]) << "\"";
                    }
                    o << "]";
                }
                o << ", \"fallback_bindings\": " << r.fallback_bindings << ", \"root_descriptor_bindings\": "
                  << r.root_descriptor_bindings << ", \"root_constant_reads\": " << r.root_constant_reads
                  << ", \"raw_addresses\": " << (r.raw_addresses ? "true" : "false") << ", \"uses_dpp\": "
                  << (r.uses_dpp ? "true" : "false") << ", \"spirv_words\": " << r.spirv_words
                  << ", \"dispatch_blocks\": " << r.dispatch_blocks << ", \"cfg\": \""
                  << (r.cfg == shader::CfgForm::linear       ? "linear"
                      : r.cfg == shader::CfgForm::structured ? "structured"
                                                              : "dispatch_loop")
                  << "\""
                  << (r.cfg_fallback.empty() ? "" : ", \"cfg_fallback\": \"" + jsonEscape(r.cfg_fallback) + "\"")
                  << ", \"wave_layout\": \"" << (r.wave_layout == 1u   ? "dual_bank"
                      : r.wave_layout == 2u ? "half_wave"
                      : r.wave_layout == 3u ? "per_thread"
                      : r.wave_layout == 4u ? "simt"
                                            : "native")
                  << "\", \"thread_blockers\": " << r.thread_blockers << ", \"rt_sites\": " << r.rt.sites
                  << ", \"tir\": " << (r.tir ? "true" : "false")
                  << (r.tir_decline.empty() ? "" : ", \"tir_decline\": \"" + jsonEscape(r.tir_decline) + "\"")
                  << ", \"spirv_hash\": \"" << spirv_hash << "\"}"
                  << (i + 1 < c.all.size() ? "," : "") << "\n";
            }
            o << "  ]\n}\n";
            return static_cast<bool>(o);
        }

        bool parseUnsigned(std::string_view s, size_t& out)
        {
            if (s.empty()) return false;
            size_t v = 0;
            for (const char ch : s)
            {
                if (ch < '0' || ch > '9') return false;
                v = v * 10 + static_cast<size_t>(ch - '0');
            }
            out = v;
            return true;
        }

        // Returns an exit code on failure, nullopt on success.
        std::optional<int> parseOptions(int argc, char** argv, Options& opt)
        {
            bool stage_given = false;
            for (int a = 2; a < argc; ++a)
            {
                const std::string_view arg = argv[a];
                auto value = [&]() -> const char* { return (a + 1 < argc) ? argv[++a] : nullptr; };
                auto need = [&](const char* v) -> bool {
                    if (v == nullptr) std::fprintf(stderr, "error: %.*s requires a value\n", int(arg.size()), arg.data());
                    return v != nullptr;
                };

                if (arg == "-h" || arg == "--help")
                {
                    printValidateShadersUsage(argv[0]);
                    return 0;
                }
                if (arg == "--stage")
                {
                    const char* v = value();
                    if (!need(v)) return 1;
                    stage_given = true;
                    std::string_view list = v;
                    while (!list.empty())
                    {
                        const size_t comma = list.find(',');
                        const std::string_view item = list.substr(0, comma);
                        if (item == "all")
                        {
                            opt.stages.clear();
                        }
                        else if (const auto st = parseStage(item))
                        {
                            opt.stages.insert(*st);
                        }
                        else
                        {
                            std::fprintf(stderr, "error: unknown stage '%.*s'\n", int(item.size()), item.data());
                            return 1;
                        }
                        list = (comma == std::string_view::npos) ? std::string_view{} : list.substr(comma + 1);
                    }
                }
                else if (arg == "--jobs" || arg == "-j")
                {
                    const char* v = value();
                    size_t n = 0;
                    if (!need(v) || !parseUnsigned(v, n))
                    {
                        std::fprintf(stderr, "error: --jobs expects a non-negative integer\n");
                        return 1;
                    }
                    opt.jobs = static_cast<unsigned>(n);
                }
                else if (arg == "--min-ok" || arg == "--top")
                {
                    const char* v = value();
                    size_t n = 0;
                    if (!need(v) || !parseUnsigned(v, n))
                    {
                        std::fprintf(stderr, "error: %.*s expects a non-negative integer\n", int(arg.size()),
                                     arg.data());
                        return 1;
                    }
                    if (arg == "--top") opt.top = n;
                    else opt.min_ok = n;
                }
                else if (arg == "--out" || arg == "--dump" || arg == "--target-env" || arg == "--name")
                {
                    const char* v = value();
                    if (!need(v)) return 1;
                    if (arg == "--out") opt.json_out = v;
                    else if (arg == "--dump") opt.dump_dir = v;
                    else if (arg == "--target-env") opt.target_env = v;
                    else opt.name_filter = v;
                }
                else if (arg == "--skip-if-missing")
                {
                    opt.skip_if_missing = true;
                }
                else if (arg == "--dump-all")
                {
                    opt.dump_all = true;
                }
                else if (arg == "--target" && a + 1 < argc && (std::string_view(argv[a + 1]) == "nvidia" ||
                                                               std::string_view(argv[a + 1]) == "radv"))
                {
                    opt.target_radv = std::string_view(argv[++a]) == "radv";
                }
                else if (arg == "--rt-cut")
                {
                    opt.rt_cut = true;
                }
                else if (arg == "--rt-native")
                {
                    opt.rt_native = true;
                }
                else if (arg == "--subgroup32")
                {
                    opt.subgroup32 = true;
                }
                else if (arg == "--no-texel-buffers")
                {
                    opt.no_texel_buffers = true;
                }
                else if (arg == "--strict-waves")
                {
                    opt.strict_waves = true;
                }
                else if (arg == "--no-dispatch-limits")
                {
                    opt.no_dispatch_limits = true;
                }
                else if (arg.starts_with("-"))
                {
                    std::fprintf(stderr, "error: unknown option '%s'\n", argv[a]);
                    return 1;
                }
                else
                {
                    opt.inputs.emplace_back(argv[a]);
                }
            }

            if (!stage_given) opt.stages.insert(shader::HwStage::cs);
            if (opt.inputs.empty())
            {
                if (const std::string& rpf = ame::config().debug.shaders_rpf; !rpf.empty())
                {
                    opt.inputs.emplace_back(rpf);
                }
            }
            const bool missing = opt.inputs.empty() || std::any_of(opt.inputs.begin(), opt.inputs.end(), [](const auto& p) {
                std::error_code ec;
                return !std::filesystem::is_regular_file(p, ec);
            });
            if (missing)
            {
                if (opt.skip_if_missing)
                {
                    std::printf("SKIP: no shader archive (pass a path or set AME_SHADERS_RPF)\n");
                    return kValidateSkipExitCode;
                }
                if (opt.inputs.empty())
                {
                    std::fprintf(stderr, "error: no shader archive given (pass a path or set AME_SHADERS_RPF)\n");
                }
                else
                {
                    std::fprintf(stderr, "error: shader archive not found\n");
                }
                return 1;
            }
            return std::nullopt;
        }
    } // namespace

    void printValidateShadersUsage(const char* argv0)
    {
        std::fprintf(stderr,
                     "usage: %s validate-shaders [archive...] [options]\n"
                     "\n"
                     "  archive               shaders.rpf / DLL / EXE / .dxbc (default: $AME_SHADERS_RPF)\n"
                     "  --stage LIST          comma-separated hw stages (cs,ps,vs,ms,es,gs,...|all; ngg = ms), default cs\n"
                     "  --jobs N, -j N        worker threads (default: hardware concurrency)\n"
                     "  --out FILE            write the full JSON report (per-shader results included)\n"
                     "  --dump DIR            write failing shaders into DIR (.dxbc container, plus .spv if spirv-val rejected it)\n"
                     "  --dump-all            with --dump, write every selected shader, not only the failing ones\n"
                     "  --target-env ENV      SPIRV-Tools (in-process spirv-val) target environment (default vulkan1.2 for cs, vulkan1.3 otherwise)\n"
                     "  --name SUBSTR         only programs whose name (or <file>@<offset>) contains SUBSTR\n"
                     "  --top N               rows per table in the text summary (default 25)\n"
                     "  --min-ok N            exit 1 when fewer than N programs validate\n"
                     "  --target nvidia|radv  translate with the features the runtime uses on that GPU (default nvidia:\n"
                     "                        32-wide subgroups, typed buffers as storage buffers)\n"
                     "  --subgroup32          translate for 32-wide subgroups only (NVIDIA): wave64 compute/mesh dual-banked\n"
                     "  --rt-cut              TIR programs: ray tracing traversal loops become native ray queries with\n"
                     "                        placeholder results (validates the ray query code; wrong output)\n"
                     "  --rt-native           TIR programs: lift ray tracing traversals to native ray queries\n"
                     "                        (TargetFeatures::rt_native; programs that do not lift keep the walk)\n"
                     "  --no-texel-buffers    runtime-format typed buffers as storage buffers, converted in the shader (NVIDIA)\n"
                     "  --strict-waves        run compute per thread only where lanes provably cannot observe the wave\n"
                     "  --no-dispatch-limits  compute without the runtime's DispatchX thread-limit EXEC mask\n"
                     "  --skip-if-missing     exit %d instead of failing when no archive is available\n",
                     argv0, kValidateSkipExitCode);
    }

    int cmdValidateShaders(int argc, char** argv)
    {
        Options opt{};
        if (const auto rc = parseOptions(argc, argv, opt))
        {
            return *rc;
        }

        std::error_code ec;
        if (opt.dump_dir)
        {
            std::filesystem::create_directories(*opt.dump_dir, ec);
        }

        std::vector<InputContainer> inputs;
        for (const auto& path : opt.inputs)
        {
            std::string err;
            auto buf = readWholeFile(path, &err);
            if (!buf)
            {
                std::fprintf(stderr, "error: %s\n", err.c_str());
                return 1;
            }
            size_t kept = 0;
            for (auto& s : collectDxbcContainers(*buf))
            {
                std::string label =
                    s.name.empty() ? path.filename().string() + "@" + hexOffset(s.file_offset) : s.name;
                if (!opt.name_filter.empty() && label.find(opt.name_filter) == std::string::npos) continue;
                inputs.push_back({std::move(label), std::move(s)});
                ++kept;
            }
            std::printf("Loaded %s: %zu DXBC containers\n", path.filename().string().c_str(), kept);
        }

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<ContainerResult> results(inputs.size());
        const unsigned jobs = opt.jobs ? opt.jobs : std::max(1u, std::thread::hardware_concurrency());
        std::atomic<size_t> next{0};
        std::vector<std::thread> workers;
        workers.reserve(jobs);
        for (unsigned t = 0; t < jobs; ++t)
        {
            workers.emplace_back([&]() {
                for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < inputs.size();)
                {
                    results[i] = processContainer(opt, inputs[i]);
                }
            });
        }
        for (auto& w : workers) w.join();
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        const Census c = buildCensus(inputs, results);
        printCensus(c, opt, seconds);

        if (opt.json_out)
        {
            if (!writeJson(c, opt, *opt.json_out))
            {
                std::fprintf(stderr, "error: failed to write %s\n", opt.json_out->string().c_str());
                return 1;
            }
            std::printf("\nJSON report: %s\n", opt.json_out->string().c_str());
        }

        const size_t ok = c.counts[static_cast<size_t>(Verdict::ok)];
        if (opt.min_ok && ok < *opt.min_ok)
        {
            std::fprintf(stderr, "\nFAIL: %zu programs validated, below the floor of %zu\n", ok, *opt.min_ok);
            return 1;
        }
        return 0;
    }
} // namespace ame::dev
