#include "apps/dev/diff_graphics.hpp"

#include "common/config.hpp"
#include "apps/dev/diff_runner.hpp"
#include "apps/dev/shader_archive.hpp"
#include "common/log.hpp"
#include "shader/graphics.hpp"
#include "shader/spirv_optimize.hpp"
#include "shader/spirv_validate.hpp"

#include <spirv/unified1/spirv.hpp>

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
#include <functional>
#include <map>
#include <optional>
#include <span>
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
        constexpr uint64_t kDrawTimeoutNs = 5'000'000'000ull;
        // As diff-shaders: random inputs can keep a search loop from finding its exit.
        constexpr const char* kLoopBudgetEnv = "AME_SHADER_LOOP_BUDGET";
        constexpr uint32_t kDefaultLoopBudget = 65536;
        // The draw covers the target with a grid of quads, two triangles each, every other quad wound the other
        // way: flat inputs change per triangle and FrontFacing per quad.
        constexpr uint32_t kGridCells = 4;
        constexpr uint32_t kGridVertices = kGridCells * kGridCells * 6u;
        // What the runtime pushes for a draw (kGraphicsPushBytes in d3d12x_internal.hpp).
        constexpr uint32_t kGraphicsPushDwords = 2u * shader::kGraphicsUserDataDwords;

        enum class Result : uint8_t
        {
            identical,
            different,
            unstable, // one translation drew different results in two runs: nothing to compare against
            not_ir,   // the IR declined the program
            compile_failed,
            run_failed,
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
            case Result::not_ir: return "not_ir";
            case Result::compile_failed: return "compile_failed";
            case Result::run_failed: return "run_failed";
            case Result::timeout: return "timeout";
            case Result::not_run: return "not_run";
            }
            return "?";
        }

        // What the reference (the emitter) is compared against. The emitter forms measure the noise floor: the
        // same program in another module form, where any difference comes from the driver, not the translation.
        enum class Candidate : uint8_t
        {
            ir,          // the typed IR
            emitter,     // the reference module again, as a second pipeline
            emitter_opt, // the reference module through spirv-opt's default passes (float folding off)
        };

        struct Options
        {
            std::filesystem::path input{};
            std::string name_filter{};
            std::optional<std::filesystem::path> names_file{};
            std::string device{};
            unsigned jobs{0};
            std::optional<std::filesystem::path> json_out{};
            std::optional<std::filesystem::path> dump_dir{};
            shader::HwStage stage{shader::HwStage::ps};
            uint32_t size{64};
            uint64_t seed{1};
            bool self_check{true};
            Candidate candidate{Candidate::ir};
            // Decorate every float add / sub / mul of both modules NoContraction, so the driver cannot fuse them
            // differently in the two forms.
            bool no_contraction{false};
            // Flat inputs carry floats in every component instead of small integers (denormals when read as
            // floats) in the odd ones.
            bool flat_floats{false};
            // Only the jobs (distinct programs, in archive order) whose index is shard_index modulo shard_count.
            uint32_t shard_index{0};
            uint32_t shard_count{1};
        };

        struct ProgramResult
        {
            Result result{Result::not_run};
            std::string reason{};
            std::string tir_decline{};
            size_t compared_dwords{0};
            size_t written_dwords{0}; // of those, the ones the reference changed from their initial value
            DiffDifference diff{};
            std::string where{}; // of the first difference
        };

        std::string hex32(uint32_t v)
        {
            char buf[16];
            std::snprintf(buf, sizeof(buf), "0x%08X", v);
            return buf;
        }

        std::string floatText(float f)
        {
            char buf[32];
            const auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), f);
            return ec == std::errc{} ? std::string(buf, end) : "0";
        }

        uint32_t hashWord(uint64_t seed, uint64_t index) noexcept
        {
            uint64_t x = seed * 0x9E3779B97F4A7C15ull + index * 0xBF58476D1CE4E5B9ull;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
            return static_cast<uint32_t>(x ^ (x >> 31));
        }

        struct VertexOutput
        {
            uint32_t location{0};
            bool flat{false};
        };

        // SPIR-V assembly of the vertex shader feeding the pixel shader under test: vertex v of the grid writes
        // Position and, per output location, h = v * K + base(location, component) turned into floats in [-2, 2)
        // on a 1/256 grid; flat locations carry small integers (as float bits) in their odd components instead.
        std::string gridVertexShader(std::span<const VertexOutput> outputs, uint64_t seed)
        {
            std::string t;
            const auto line = [&](const std::string& s) { t += s + "\n"; };
            const auto u = [](uint32_t v) { return std::to_string(v); };
            line("OpCapability Shader");
            line("OpMemoryModel Logical GLSL450");
            std::string entry = "OpEntryPoint Vertex %main \"main\" %vid %pos";
            for (const VertexOutput& o : outputs) entry += " %o_" + u(o.location);
            line(entry);
            line("OpDecorate %vid BuiltIn VertexIndex");
            line("OpDecorate %pos BuiltIn Position");
            for (const VertexOutput& o : outputs) line("OpDecorate %o_" + u(o.location) + " Location " + u(o.location));
            line("%void = OpTypeVoid");
            line("%fn = OpTypeFunction %void");
            line("%i32 = OpTypeInt 32 1");
            line("%u32 = OpTypeInt 32 0");
            line("%f32 = OpTypeFloat 32");
            line("%v2f = OpTypeVector %f32 2");
            line("%v4f = OpTypeVector %f32 4");
            line("%v4u = OpTypeVector %u32 4");
            line("%n = OpConstant %u32 " + u(kGridVertices));
            line("%arr = OpTypeArray %v2f %n");
            line("%p_in_i32 = OpTypePointer Input %i32");
            line("%p_out_v4f = OpTypePointer Output %v4f");
            line("%p_fn_arr = OpTypePointer Function %arr");
            line("%p_fn_v2f = OpTypePointer Function %v2f");
            line("%vid = OpVariable %p_in_i32 Input");
            line("%pos = OpVariable %p_out_v4f Output");
            for (const VertexOutput& o : outputs) line("%o_" + u(o.location) + " = OpVariable %p_out_v4f Output");

            // Grid corners: x and y take kGridCells + 1 values each.
            for (uint32_t i = 0; i <= kGridCells; ++i)
            {
                line("%grid" + u(i) + " = OpConstant %f32 " + floatText(-1.0f + 2.0f * static_cast<float>(i) / kGridCells));
            }
            std::string table = "%table = OpConstantComposite %arr";
            uint32_t corner = 0;
            for (uint32_t cy = 0; cy < kGridCells; ++cy)
            {
                for (uint32_t cx = 0; cx < kGridCells; ++cx)
                {
                    std::array<std::pair<uint32_t, uint32_t>, 6> v{{{cx, cy}, {cx + 1, cy}, {cx, cy + 1},
                                                                    {cx + 1, cy}, {cx + 1, cy + 1}, {cx, cy + 1}}};
                    if (((cx + cy) & 1u) != 0u)
                    {
                        std::swap(v[1], v[2]);
                        std::swap(v[4], v[5]);
                    }
                    for (const auto& [x, y] : v)
                    {
                        line("%corner" + u(corner) + " = OpConstantComposite %v2f %grid" + u(x) + " %grid" + u(y));
                        table += " %corner" + u(corner++);
                    }
                }
            }
            line(table);
            line("%half = OpConstant %f32 0.5");
            line("%one = OpConstant %f32 1");
            line("%zw = OpConstantComposite %v2f %half %one");
            // Only per-location names end in _<digits>, so no two names collide.
            const auto uvec = [&](const std::string& name, std::array<uint32_t, 4> v) {
                const std::array<char, 4> xyzw{'x', 'y', 'z', 'w'};
                std::string composite = "%" + name + " = OpConstantComposite %v4u";
                for (uint32_t c = 0; c < 4; ++c)
                {
                    line("%" + name + xyzw[c] + " = OpConstant %u32 " + u(v[c]));
                    composite += " %" + name + xyzw[c];
                }
                line(composite);
            };
            uvec("mul", {0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du, 0x27D4EB2Fu});
            uvec("shift", {8, 8, 8, 8});
            uvec("mask", {1023, 1023, 1023, 1023});
            uvec("small", {63, 63, 63, 63});
            line("%inv256 = OpConstant %f32 0.00390625");
            line("%scale = OpConstantComposite %v4f %inv256 %inv256 %inv256 %inv256");
            line("%ftwo = OpConstant %f32 2");
            line("%two = OpConstantComposite %v4f %ftwo %ftwo %ftwo %ftwo");
            for (const VertexOutput& o : outputs)
            {
                std::array<uint32_t, 4> base{};
                for (uint32_t c = 0; c < 4; ++c) base[c] = hashWord(seed, o.location * 4u + c);
                uvec("base_" + u(o.location), base);
            }

            line("%main = OpFunction %void None %fn");
            line("%entry = OpLabel");
            line("%tv = OpVariable %p_fn_arr Function %table");
            line("%v = OpLoad %i32 %vid");
            line("%pp = OpAccessChain %p_fn_v2f %tv %v");
            line("%xy = OpLoad %v2f %pp");
            line("%p4 = OpVectorShuffle %v4f %xy %zw 0 1 2 3");
            line("OpStore %pos %p4");
            line("%vu = OpBitcast %u32 %v");
            line("%vv = OpCompositeConstruct %v4u %vu %vu %vu %vu");
            line("%h = OpIMul %v4u %vv %mul");
            for (const VertexOutput& o : outputs)
            {
                const std::string l = "_" + u(o.location);
                line("%hashed" + l + " = OpIAdd %v4u %h %base" + l);
                line("%shifted" + l + " = OpShiftRightLogical %v4u %hashed" + l + " %shift");
                line("%masked" + l + " = OpBitwiseAnd %v4u %shifted" + l + " %mask");
                line("%float" + l + " = OpConvertUToF %v4f %masked" + l);
                line("%scaled" + l + " = OpFMul %v4f %float" + l + " %scale");
                line("%value" + l + " = OpFSub %v4f %scaled" + l + " %two");
                if (o.flat)
                {
                    line("%int" + l + " = OpBitwiseAnd %v4u %shifted" + l + " %small");
                    line("%bits" + l + " = OpBitcast %v4f %int" + l);
                    line("%mixed" + l + " = OpVectorShuffle %v4f %value" + l + " %bits" + l + " 0 5 2 7");
                    line("OpStore %o" + l + " %mixed" + l);
                }
                else
                {
                    line("OpStore %o" + l + " %value" + l);
                }
            }
            line("OpReturn");
            line("OpFunctionEnd");
            return t;
        }

        // Bytes of the module's push-constant block (0 when it has none), from its member offsets and types.
        uint32_t pushConstantBytes(std::span<const uint32_t> spirv)
        {
            struct Type
            {
                spv::Op op{spv::OpNop};
                std::vector<uint32_t> operands{};
            };
            std::unordered_map<uint32_t, Type> types;
            std::unordered_map<uint32_t, uint32_t> constants;
            std::unordered_map<uint32_t, uint32_t> array_strides;
            std::map<std::pair<uint32_t, uint32_t>, uint32_t> member_offsets;
            uint32_t block = 0;
            for (size_t i = 5; i < spirv.size();)
            {
                const uint32_t words = spirv[i] >> 16;
                const auto op = static_cast<spv::Op>(spirv[i] & 0xFFFFu);
                if (words == 0u || i + words > spirv.size()) break;
                const std::span<const uint32_t> ops = spirv.subspan(i + 1, words - 1u);
                switch (op)
                {
                case spv::OpTypeInt:
                case spv::OpTypeFloat:
                case spv::OpTypeVector:
                case spv::OpTypeMatrix:
                case spv::OpTypeArray:
                case spv::OpTypeStruct:
                case spv::OpTypePointer:
                    types[ops[0]] = {op, std::vector<uint32_t>(ops.begin() + 1, ops.end())};
                    break;
                case spv::OpConstant:
                    if (ops.size() >= 3u) constants[ops[1]] = ops[2];
                    break;
                case spv::OpDecorate:
                    if (ops.size() >= 3u && ops[1] == spv::DecorationArrayStride) array_strides[ops[0]] = ops[2];
                    break;
                case spv::OpMemberDecorate:
                    if (ops.size() >= 4u && ops[2] == spv::DecorationOffset) member_offsets[{ops[0], ops[1]}] = ops[3];
                    break;
                case spv::OpVariable:
                    if (ops.size() >= 3u && ops[2] == spv::StorageClassPushConstant)
                    {
                        const auto ptr = types.find(ops[0]);
                        if (ptr != types.end() && ptr->second.operands.size() >= 2u) block = ptr->second.operands[1];
                    }
                    break;
                default: break;
                }
                i += words;
            }
            const auto size = [&](const auto& self, uint32_t id, uint32_t depth) -> uint32_t {
                const auto it = types.find(id);
                if (it == types.end() || depth > 8u) return 0u;
                const Type& t = it->second;
                switch (t.op)
                {
                case spv::OpTypeInt:
                case spv::OpTypeFloat: return t.operands[0] / 8u;
                case spv::OpTypeVector:
                case spv::OpTypeMatrix: return self(self, t.operands[0], depth + 1) * t.operands[1];
                case spv::OpTypeArray:
                {
                    const auto stride = array_strides.find(id);
                    const uint32_t element =
                        stride != array_strides.end() ? stride->second : self(self, t.operands[0], depth + 1);
                    return element * constants[t.operands[1]];
                }
                case spv::OpTypeStruct:
                {
                    uint32_t end = 0;
                    for (uint32_t m = 0; m < t.operands.size(); ++m)
                    {
                        end = std::max(end, member_offsets[{id, m}] + self(self, t.operands[m], depth + 1));
                    }
                    return end;
                }
                default: return 0u;
                }
            };
            return block != 0u ? size(size, block, 0) : 0u;
        }

        // One captured output of a vertex shader inside a transform feedback record.
        struct XfbSlot
        {
            uint32_t key{0}; // 0 Position, 1 ClipDistance, 2 CullDistance, 3 PointSize, kLocationKey + location
            uint32_t offset{0};
            uint32_t bytes{0};

            bool operator==(const XfbSlot&) const = default;
        };

        constexpr uint32_t kLocationKey = 16;

        std::string slotName(const XfbSlot& s)
        {
            static constexpr const char* kBuiltins[] = {"position", "clip", "cull", "point_size"};
            return s.key < kLocationKey ? kBuiltins[std::min<uint32_t>(s.key, 3u)] : "o" + std::to_string(s.key - kLocationKey);
        }

        // Captures every Output variable of a vertex shader with transform feedback (buffer 0): Position, the clip /
        // cull distances and the locations in ascending order, packed. Returns the record layout.
        std::optional<std::vector<XfbSlot>> addTransformFeedback(std::vector<uint32_t>& spirv, std::string* error)
        {
            std::unordered_map<uint32_t, std::pair<spv::Op, std::vector<uint32_t>>> types;
            std::unordered_map<uint32_t, uint32_t> constants;
            std::unordered_map<uint32_t, uint32_t> keys;
            std::vector<std::pair<uint32_t, uint32_t>> outputs; // variable, pointer type
            size_t capability_end = 0;
            size_t entry_end = 0;
            size_t annotations_end = 0;
            uint32_t entry = 0;
            for (size_t i = 5; i < spirv.size();)
            {
                const uint32_t words = spirv[i] >> 16;
                const auto op = static_cast<spv::Op>(spirv[i] & 0xFFFFu);
                if (words == 0u || i + words > spirv.size()) break;
                const std::span<const uint32_t> ops = std::span<const uint32_t>(spirv).subspan(i + 1, words - 1u);
                switch (op)
                {
                case spv::OpCapability:
                    if (capability_end == 0u) capability_end = i + words;
                    break;
                case spv::OpEntryPoint:
                    entry = ops[1];
                    entry_end = i + words;
                    break;
                case spv::OpTypeFloat:
                case spv::OpTypeInt:
                case spv::OpTypeVector:
                case spv::OpTypeArray:
                case spv::OpTypePointer:
                    types[ops[0]] = {op, std::vector<uint32_t>(ops.begin() + 1, ops.end())};
                    break;
                case spv::OpConstant:
                    if (ops.size() >= 3u) constants[ops[1]] = ops[2];
                    break;
                case spv::OpDecorate:
                    if (ops.size() >= 3u && ops[1] == spv::DecorationLocation) keys[ops[0]] = kLocationKey + ops[2];
                    if (ops.size() >= 3u && ops[1] == spv::DecorationBuiltIn)
                    {
                        keys[ops[0]] = ops[2] == spv::BuiltInPosition       ? 0u
                                       : ops[2] == spv::BuiltInClipDistance ? 1u
                                       : ops[2] == spv::BuiltInCullDistance ? 2u
                                                                            : 3u;
                    }
                    break;
                case spv::OpVariable:
                    if (ops.size() >= 3u && ops[2] == spv::StorageClassOutput) outputs.emplace_back(ops[1], ops[0]);
                    break;
                default: break;
                }
                // Annotations end where the first declaration that is not a preamble instruction starts.
                if (!isSpirvPreamble(op) && annotations_end == 0u) annotations_end = i;
                i += words;
            }
            if (capability_end == 0u || entry_end == 0u || annotations_end == 0u)
            {
                if (error != nullptr) *error = "unexpected module layout";
                return std::nullopt;
            }
            const auto size = [&](const auto& self, uint32_t id, uint32_t depth) -> uint32_t {
                const auto it = types.find(id);
                if (it == types.end() || depth > 4u) return 0u;
                const auto& [op, operands] = it->second;
                switch (op)
                {
                case spv::OpTypeFloat:
                case spv::OpTypeInt: return operands[0] / 8u;
                case spv::OpTypeVector: return self(self, operands[0], depth + 1) * operands[1];
                case spv::OpTypeArray: return self(self, operands[0], depth + 1) * constants[operands[1]];
                case spv::OpTypePointer: return self(self, operands[1], depth + 1);
                default: return 0u;
                }
            };
            std::vector<std::pair<XfbSlot, uint32_t>> slots; // slot, variable
            for (const auto& [var, ptr] : outputs)
            {
                const auto key = keys.find(var);
                const uint32_t bytes = size(size, ptr, 0);
                if (key == keys.end() || bytes == 0u || bytes % 4u != 0u)
                {
                    if (error != nullptr) *error = "output %" + std::to_string(var) + " cannot be captured";
                    return std::nullopt;
                }
                slots.push_back({{key->second, 0u, bytes}, var});
            }
            std::sort(slots.begin(), slots.end(), [](const auto& a, const auto& b) { return a.first.key < b.first.key; });
            uint32_t stride = 0;
            for (auto& [slot, var] : slots)
            {
                slot.offset = stride;
                stride += slot.bytes;
            }

            std::vector<uint32_t> decorations;
            for (const auto& [slot, var] : slots)
            {
                for (const auto& [decoration, value] : {std::pair{spv::DecorationXfbBuffer, 0u},
                                                        std::pair{spv::DecorationXfbStride, stride},
                                                        std::pair{spv::DecorationOffset, slot.offset}})
                {
                    decorations.insert(decorations.end(), {(4u << 16) | spv::OpDecorate, var,
                                                           static_cast<uint32_t>(decoration), value});
                }
            }
            spirv.insert(spirv.begin() + static_cast<ptrdiff_t>(annotations_end), decorations.begin(), decorations.end());
            spirv.insert(spirv.begin() + static_cast<ptrdiff_t>(entry_end),
                         {(3u << 16) | spv::OpExecutionMode, entry, static_cast<uint32_t>(spv::ExecutionModeXfb)});
            spirv.insert(spirv.begin() + static_cast<ptrdiff_t>(capability_end),
                         {(2u << 16) | spv::OpCapability, static_cast<uint32_t>(spv::CapabilityTransformFeedback)});
            std::vector<XfbSlot> layout;
            for (const auto& [slot, var] : slots) layout.push_back(slot);
            return layout;
        }

        VkFormat ioVec4Format(shader::IoType t) noexcept
        {
            return t == shader::IoType::u32 ? VK_FORMAT_R32G32B32A32_UINT
                   : t == shader::IoType::i32 ? VK_FORMAT_R32G32B32A32_SINT
                                              : VK_FORMAT_R32G32B32A32_SFLOAT;
        }

        // Empty when the two translations have the same interface.
        std::string interfaceMismatch(const shader::GraphicsInterface& a, const shader::GraphicsInterface& b)
        {
            const auto targets = [](const shader::GraphicsInterface& i) {
                std::vector<std::tuple<uint32_t, shader::IoType, uint8_t>> v;
                for (const auto& rt : i.render_targets) v.emplace_back(rt.index, rt.type, rt.write_mask);
                return v;
            };
            const auto locations = [](const std::vector<shader::InterfaceLocation>& l) {
                std::vector<std::tuple<uint32_t, shader::IoType, shader::InterpMode>> v;
                for (const auto& x : l) v.emplace_back(x.location, x.type, x.mode);
                return v;
            };
            if (targets(a) != targets(b)) return "render targets";
            if (a.writes_depth != b.writes_depth) return "depth export";
            if (a.writes_stencil != b.writes_stencil) return "stencil export";
            if (locations(a.inputs) != locations(b.inputs)) return "inputs";
            if (locations(a.outputs) != locations(b.outputs)) return "outputs";
            if (a.writes_position != b.writes_position || a.clip_distances != b.clip_distances ||
                a.cull_distances != b.cull_distances)
            {
                return "position / clip / cull";
            }
            return {};
        }

        // Empty when both translations bind the same descriptors.
        std::string planMismatch(const shader::ResourcePlan& a, const shader::ResourcePlan& b)
        {
            const auto key = [](const shader::ResourcePlan& p) {
                std::vector<std::tuple<uint32_t, shader::ResourceKind, bool, shader::ImageDim, shader::SampledType, bool, bool>> v;
                for (const auto& r : p.bindings)
                {
                    v.emplace_back(r.binding, r.kind, r.is_array, r.dim, r.stype, r.atomic_image, r.atomic64);
                }
                return v;
            };
            if (key(a) != key(b))
            {
                return "resource plans differ (" + std::to_string(a.bindings.size()) + " vs " +
                       std::to_string(b.bindings.size()) + " bindings)";
            }
            return {};
        }

        struct Translations
        {
            shader::CompiledGraphicsStage reference{};
            shader::CompiledGraphicsStage candidate{};
        };

        // Next to dumpDiffOutputs' files: both modules (as drawn) and the program's disassembly.
        void dumpTranslations(const std::filesystem::path& dir, const DiffJob& job, const Translations& t)
        {
            char hash[24];
            std::snprintf(hash, sizeof(hash), "%016" PRIx64, job.code_hash);
            const std::filesystem::path sub = dir / hash;
            std::error_code ec;
            std::filesystem::create_directories(sub, ec);
            for (const auto& [which, c] : {std::pair{"reference", &t.reference}, std::pair{"candidate", &t.candidate}})
            {
                std::ofstream(sub / (std::string(which) + ".spv"), std::ios::binary)
                    .write(reinterpret_cast<const char*>(c->spirv.data()),
                           static_cast<std::streamsize>(c->spirv.size() * sizeof(uint32_t)));
            }
            std::ofstream(sub / "isa.txt") << t.reference.disassembly;
        }

        // Both translations, or nullopt with `r` saying why they cannot be compared by drawing.
        std::optional<Translations> translate(const DiffRunner& runner, const Options& opt, const DiffJob& job,
                                              ProgramResult& r)
        {
            shader::GraphicsCompileOptions gopts{};
            gopts.features = runner.targetFeatures();
            // As the runtime translates (shaderFeaturesFor).
            gopts.features.per_thread_wave_ops = true;
            std::string err;
            gopts.shader_ir = shader::kShaderIrOff;
            auto reference = shader::compileGraphicsStage(job.program, gopts, &err);
            if (!reference)
            {
                r.result = Result::compile_failed;
                r.reason = "reference: " + err;
                return std::nullopt;
            }
            gopts.shader_ir = opt.candidate == Candidate::ir ? shader::kShaderIrOn : shader::kShaderIrOff;
            auto candidate = shader::compileGraphicsStage(job.program, gopts, &err);
            if (!candidate)
            {
                r.result = Result::compile_failed;
                r.reason = "candidate: " + err;
                return std::nullopt;
            }
            if (opt.candidate == Candidate::emitter_opt)
            {
                auto optimized = shader::optimizeSpirv(candidate->spirv, shader::SpirvOptimizeOptions{}, &err);
                if (!optimized)
                {
                    r.result = Result::compile_failed;
                    r.reason = "candidate: spirv-opt: " + err;
                    return std::nullopt;
                }
                candidate->spirv = std::move(*optimized);
            }
            if (opt.no_contraction)
            {
                addNoContraction(reference->spirv);
                addNoContraction(candidate->spirv);
            }
            if (opt.candidate == Candidate::ir && !candidate->tir)
            {
                r.result = Result::not_ir;
                r.tir_decline = candidate->tir_decline;
                return std::nullopt;
            }
            if (const std::string m = interfaceMismatch(reference->interface, candidate->interface); !m.empty())
            {
                r.result = Result::different;
                r.reason = "interface: " + m;
                return std::nullopt;
            }
            if (const std::string m = planMismatch(reference->resources, candidate->resources); !m.empty())
            {
                r.result = Result::different;
                r.reason = m;
                return std::nullopt;
            }
            r.result = Result::run_failed;
            for (const auto* c : {&*reference, &*candidate})
            {
                if (const uint32_t bytes = pushConstantBytes(c->spirv); bytes > kGraphicsPushDwords * 4u)
                {
                    r.reason = std::string(c == &*reference ? "reference" : "candidate") + " declares " +
                               std::to_string(bytes) + " bytes of push constants";
                    return std::nullopt;
                }
            }
            return Translations{std::move(*reference), std::move(*candidate)};
        }

        DiffEnvLayout graphicsLayout(shader::ShaderStage stage)
        {
            DiffEnvLayout layout{};
            layout.stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
            layout.push_dwords = kGraphicsPushDwords;
            layout.user_data_offset_dwords = shader::graphicsUserDataOffsetDwords(stage);
            layout.user_data_dwords = shader::kGraphicsUserDataDwords;
            layout.mip_levels = 4;
            return layout;
        }

        struct Draw
        {
            uint32_t vertices{0};
            uint32_t instances{1};
        };

        // False (with `r` filled in) when the draw did not produce outputs.
        bool drawOnce(DiffRunner& runner, DiffRunner::Env& env, const DiffRunner::Pipeline& pipeline, const Draw& draw,
                      std::vector<DiffOutput>& outputs, ProgramResult& r)
        {
            std::string err;
            switch (runner.draw(env, pipeline, draw.vertices, draw.instances, kDrawTimeoutNs, outputs, &err))
            {
            case DiffRunStatus::ok: return true;
            case DiffRunStatus::timeout: r.result = Result::timeout; break;
            case DiffRunStatus::refused: r.result = Result::not_run; break;
            case DiffRunStatus::device_lost:
            case DiffRunStatus::failed: r.result = Result::run_failed; break;
            }
            r.reason = err;
            return false;
        }

        // Where in an output the byte at `offset` is: "rt0 (12,3).y" for a render target, "xfb vertex 5 o3.x" for a
        // transform feedback record, "b4+0x10" for a resource.
        using Locator = std::function<std::string(const DiffOutput& output, size_t offset)>;

        // Draws both pipelines (each twice with the self-check) and compares what they wrote.
        void compareDraws(DiffRunner& runner, DiffRunner::Env& env, const DiffRunner::Pipeline& reference,
                          const DiffRunner::Pipeline& candidate, const Draw& draw, const Options& opt, const DiffJob& job,
                          const Locator& locate, ProgramResult& r)
        {
            std::vector<DiffOutput> out_a;
            std::vector<DiffOutput> out_b;
            std::vector<DiffOutput> again;
            if (!drawOnce(runner, env, reference, draw, out_a, r) || !drawOnce(runner, env, candidate, draw, out_b, r))
            {
                return;
            }
            for (const DiffOutput& o : out_a)
            {
                r.compared_dwords += o.bytes.size() / sizeof(uint32_t);
                r.written_dwords += o.written_dwords;
            }
            const auto where = [&](const DiffDifference& d) {
                for (const DiffOutput& o : out_a)
                {
                    if (o.label == d.output) return locate(o, d.offset);
                }
                return d.output + "+" + hexOffset(d.offset);
            };
            if (opt.self_check)
            {
                for (const bool is_reference : {true, false})
                {
                    if (!drawOnce(runner, env, is_reference ? reference : candidate, draw, again, r))
                    {
                        return;
                    }
                    if (const auto d = compareDiffOutputs(is_reference ? out_a : out_b, again))
                    {
                        r.result = Result::unstable;
                        r.reason = is_reference ? "reference" : "candidate";
                        r.diff = *d;
                        r.where = where(*d);
                        return;
                    }
                }
            }
            if (const auto d = compareDiffOutputs(out_a, out_b))
            {
                r.result = Result::different;
                r.diff = *d;
                r.where = where(*d);
                if (opt.dump_dir) dumpDiffOutputs(*opt.dump_dir, job, out_a, out_b);
                return;
            }
            r.result = Result::identical;
        }

        ProgramResult processPixelShader(DiffRunner& runner, const Options& opt, const DiffJob& job)
        {
            ProgramResult r{};
            const auto t = translate(runner, opt, job, r);
            if (!t)
            {
                return r;
            }
            std::string err;
            const shader::GraphicsInterface& gi = t->reference.interface;
            std::vector<VertexOutput> vs_outputs;
            for (const auto& in : gi.inputs)
            {
                vs_outputs.push_back({in.location, in.mode == shader::InterpMode::flat && !opt.flat_floats});
            }
            const auto vs = shader::assembleSpirv(gridVertexShader(vs_outputs, opt.seed), "vulkan1.3", &err);
            if (!vs)
            {
                r.reason = "vertex shader: " + err;
                return r;
            }
            if (const auto invalid = shader::validateSpirv(*vs, "vulkan1.3"))
            {
                r.reason = "vertex shader: " + *invalid;
                return r;
            }

            DiffEnvLayout layout = graphicsLayout(shader::ShaderStage::pixel);
            layout.extent = {opt.size, opt.size};
            DiffGraphicsPipelineDesc desc{};
            desc.vertex = *vs;
            desc.fragment_subgroup_size = gi.subgroup_size;
            for (const auto& rt : gi.render_targets)
            {
                if (rt.index >= layout.color_formats.size()) continue;
                layout.color_formats[rt.index] = ioVec4Format(rt.type);
                desc.write_masks[rt.index] = rt.write_mask;
            }
            layout.depth_format = gi.writes_stencil ? VK_FORMAT_D32_SFLOAT_S8_UINT
                                  : gi.writes_depth ? VK_FORMAT_D32_SFLOAT
                                                    : VK_FORMAT_UNDEFINED;

            const auto env = runner.createEnv(t->reference.resources, opt.seed ^ job.code_hash, layout, &err);
            if (!env)
            {
                r.reason = "environment: " + err;
                return r;
            }
            desc.fragment = t->reference.spirv;
            const auto pipe_a = runner.createGraphicsPipeline(*env, desc, &err);
            if (!pipe_a)
            {
                r.reason = "reference: " + err;
                return r;
            }
            desc.fragment = t->candidate.spirv;
            const auto pipe_b = runner.createGraphicsPipeline(*env, desc, &err);
            if (!pipe_b)
            {
                r.reason = "candidate: " + err;
                return r;
            }
            const auto locate = [&](const DiffOutput& o, size_t offset) {
                if (o.texel_bytes == 0u) return o.label + "+" + hexOffset(offset);
                const size_t texel = offset / o.texel_bytes;
                const size_t width = o.width != 0u ? o.width : opt.size;
                std::string s = o.label + " (" + std::to_string(texel % width) + "," + std::to_string(texel / width) + ")";
                if (o.texel_bytes > 4u) s += std::string(".") + "xyzw"[(offset % o.texel_bytes) / 4u];
                return s;
            };
            compareDraws(runner, *env, *pipe_a, *pipe_b, {kGridVertices, 1}, opt, job, locate, r);
            if (r.result == Result::different && opt.dump_dir) dumpTranslations(*opt.dump_dir, job, *t);
            return r;
        }

        ProgramResult processVertexShader(DiffRunner& runner, const Options& opt, const DiffJob& job)
        {
            ProgramResult r{};
            auto t = translate(runner, opt, job, r);
            if (!t)
            {
                return r;
            }
            if (!runner.transformFeedback())
            {
                r.reason = "the device has no transform feedback";
                return r;
            }
            std::string err;
            const auto reference_slots = addTransformFeedback(t->reference.spirv, &err);
            const auto candidate_slots = reference_slots ? addTransformFeedback(t->candidate.spirv, &err) : std::nullopt;
            if (!reference_slots || !candidate_slots)
            {
                r.reason = std::string(reference_slots ? "candidate" : "reference") + ": " + err;
                return r;
            }
            if (*reference_slots != *candidate_slots)
            {
                r.result = Result::different;
                r.reason = "interface: captured outputs";
                return r;
            }
            const std::vector<XfbSlot>& slots = *reference_slots;
            const uint32_t stride = slots.empty() ? 0u : slots.back().offset + slots.back().bytes;
            if (stride == 0u)
            {
                r.reason = "no outputs to capture";
                return r;
            }

            // Vertex attributes in vertex buffer binding 0, one vec4 each: floats in [-2, 2) on a 1/256 grid or
            // small integers.
            const shader::GraphicsInterface& gi = t->reference.interface;
            // A non-indexed triangle list: transform feedback captures every vertex once, in order, and points would
            // need a PointSize output.
            const Draw draw{48, 2};
            DiffGraphicsPipelineDesc desc{};
            desc.vertex_stride = static_cast<uint32_t>(gi.inputs.size() * 16u);
            DiffEnvLayout layout = graphicsLayout(shader::ShaderStage::vertex);
            layout.extent = {1, 1};
            layout.xfb_stride = stride;
            layout.xfb_vertices = draw.vertices * draw.instances;
            for (uint32_t a = 0; a < gi.inputs.size(); ++a)
            {
                desc.attributes.push_back({gi.inputs[a].location, 0, ioVec4Format(gi.inputs[a].type), a * 16u});
            }
            for (uint32_t v = 0; v < draw.vertices; ++v)
            {
                for (uint32_t a = 0; a < gi.inputs.size(); ++a)
                {
                    for (uint32_t c = 0; c < 4; ++c)
                    {
                        const uint32_t h = hashWord(opt.seed ^ job.code_hash, (v * 64u + a) * 4u + c) >> 8;
                        const float f = static_cast<float>(h & 1023u) / 256.0f - 2.0f;
                        uint32_t bits = h & 63u;
                        if (gi.inputs[a].type == shader::IoType::f32) std::memcpy(&bits, &f, sizeof(bits));
                        layout.vertex_data.push_back(bits);
                    }
                }
            }

            const auto env = runner.createEnv(t->reference.resources, opt.seed ^ job.code_hash, layout, &err);
            if (!env)
            {
                r.reason = "environment: " + err;
                return r;
            }
            desc.vertex_subgroup_size = gi.subgroup_size;
            desc.vertex = t->reference.spirv;
            const auto pipe_a = runner.createGraphicsPipeline(*env, desc, &err);
            if (!pipe_a)
            {
                r.reason = "reference: " + err;
                return r;
            }
            desc.vertex = t->candidate.spirv;
            const auto pipe_b = runner.createGraphicsPipeline(*env, desc, &err);
            if (!pipe_b)
            {
                r.reason = "candidate: " + err;
                return r;
            }
            const auto locate = [&](const DiffOutput& o, size_t offset) {
                if (o.label != "xfb") return o.label + "+" + hexOffset(offset);
                const uint32_t within = static_cast<uint32_t>(offset % stride);
                std::string s = "xfb vertex " + std::to_string(offset / stride);
                for (const XfbSlot& slot : slots)
                {
                    if (within < slot.offset || within >= slot.offset + slot.bytes) continue;
                    const uint32_t component = (within - slot.offset) / 4u;
                    s += " " + slotName(slot) +
                         (slot.key < kLocationKey && slot.key != 0u ? "[" + std::to_string(component) + "]"
                                                                    : std::string(".") + "xyzw"[component & 3u]);
                }
                return s;
            };
            compareDraws(runner, *env, *pipe_a, *pipe_b, draw, opt, job, locate, r);
            if (r.result == Result::different && opt.dump_dir) dumpTranslations(*opt.dump_dir, job, *t);
            return r;
        }

        std::string describeDifference(const ProgramResult& r)
        {
            const DiffDifference& d = r.diff;
            return r.where + " " + hex32(d.a) + " vs " + hex32(d.b) + ", " + std::to_string(d.words) + " dwords in " +
                   std::to_string(d.outputs) + " outputs";
        }

        template <typename T>
        bool parseNumber(std::string_view s, T& out)
        {
            const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
            return ec == std::errc{} && end == s.data() + s.size();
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
                    printDiffGraphicsUsage(argv[0]);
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
                else if (arg == "--flat-floats")
                {
                    opt.flat_floats = true;
                }
                else if (arg == "--name" || arg == "--names" || arg == "--device" || arg == "--out" ||
                         arg == "--dump-dir" || arg == "--stage" || arg == "--candidate" || arg == "--shard")
                {
                    const char* v = value();
                    if (v == nullptr) return 1;
                    if (arg == "--stage")
                    {
                        const std::string_view stage = v;
                        if (stage != "ps" && stage != "vs")
                        {
                            std::fprintf(stderr, "error: --stage takes ps or vs\n");
                            return 1;
                        }
                        opt.stage = stage == "ps" ? shader::HwStage::ps : shader::HwStage::vs;
                    }
                    else if (arg == "--shard")
                    {
                        const std::string_view sv = v;
                        const size_t slash = sv.find('/');
                        if (slash == std::string_view::npos || !parseNumber(sv.substr(0, slash), opt.shard_index) ||
                            !parseNumber(sv.substr(slash + 1), opt.shard_count) || opt.shard_count == 0u ||
                            opt.shard_index >= opt.shard_count)
                        {
                            std::fprintf(stderr, "error: --shard takes I/N with I < N\n");
                            return 1;
                        }
                    }
                    else if (arg == "--candidate")
                    {
                        const std::string_view c = v;
                        if (c != "ir" && c != "emitter" && c != "emitter-opt")
                        {
                            std::fprintf(stderr, "error: --candidate takes ir, emitter or emitter-opt\n");
                            return 1;
                        }
                        opt.candidate = c == "ir" ? Candidate::ir : c == "emitter" ? Candidate::emitter : Candidate::emitter_opt;
                    }
                    else if (arg == "--name") opt.name_filter = v;
                    else if (arg == "--names") opt.names_file = v;
                    else if (arg == "--device") opt.device = v;
                    else if (arg == "--dump-dir") opt.dump_dir = v;
                    else opt.json_out = v;
                }
                else if (arg == "--jobs" || arg == "-j" || arg == "--seed" || arg == "--size")
                {
                    const char* v = value();
                    if (v == nullptr) return 1;
                    const bool ok = arg == "--seed"   ? parseNumber(v, opt.seed)
                                    : arg == "--size" ? parseNumber(v, opt.size) && opt.size >= 8u && opt.size <= 4096u
                                                      : parseNumber(v, opt.jobs);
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
                printDiffGraphicsUsage(argv[0]);
                return 1;
            }
            return std::nullopt;
        }

        bool writeJson(const std::filesystem::path& path, const Options& opt, const DiffRunner& runner,
                       const std::vector<DiffJob>& jobs, const std::vector<ProgramResult>& results,
                       const std::vector<size_t>& order, const std::array<size_t, kResultCount>& counts,
                       size_t programs)
        {
            std::ofstream o(path, std::ios::trunc);
            if (!o) return false;
            const shader::TargetFeatures features = runner.targetFeatures();
            o << "{\n  \"device\": \"" << jsonEscape(runner.deviceName()) << "\", \"subgroup64\": "
              << (features.subgroup64 ? "true" : "false") << ", \"texel_buffers\": "
              << (features.texel_buffers ? "true" : "false") << ",\n  \"stage\": \""
              << (opt.stage == shader::HwStage::ps ? "ps" : "vs") << "\", \"seed\": " << opt.seed << ", \"size\": " << opt.size
              << ", \"self_check\": " << (opt.self_check ? "true" : "false") << ", \"candidate\": \""
              << (opt.candidate == Candidate::ir ? "ir" : opt.candidate == Candidate::emitter ? "emitter" : "emitter-opt")
              << "\", \"no_contraction\": " << (opt.no_contraction ? "true" : "false")
              << ", \"flat_floats\": " << (opt.flat_floats ? "true" : "false") << ", \"loop_budget\": \""
              << ame::config().shader.loop_budget << "\",\n  \"programs\": " << programs
              << ", \"unique_programs\": " << jobs.size() << ",\n  \"counts\": {";
            for (size_t i = 0; i < kResultCount; ++i)
            {
                o << (i ? ", " : "") << "\"" << resultName(static_cast<Result>(i)) << "\": " << counts[i];
            }
            o << "},\n  \"shaders\": [\n";
            for (size_t n = 0; n < order.size(); ++n)
            {
                const DiffJob& job = jobs[order[n]];
                const ProgramResult& r = results[order[n]];
                char hash[24];
                std::snprintf(hash, sizeof(hash), "%016" PRIx64, job.code_hash);
                o << "    {\"name\": \"" << jsonEscape(job.name) << "\", \"code_hash\": \"" << hash << "\", \"wave\": "
                  << (job.program.wave32 ? 32 : 64) << ", \"duplicates\": " << job.duplicates << ", \"result\": \""
                  << resultName(r.result) << "\"";
                if (!r.reason.empty())
                {
                    o << ", \"reason\": \"" << jsonEscape(r.reason) << "\"";
                }
                if (!r.tir_decline.empty())
                {
                    o << ", \"tir_decline\": \"" << jsonEscape(r.tir_decline) << "\"";
                }
                if (r.result == Result::identical || r.result == Result::different)
                {
                    o << ", \"compared_dwords\": " << r.compared_dwords << ", \"written_dwords\": " << r.written_dwords;
                }
                if ((r.result == Result::different || r.result == Result::unstable) && r.diff.words != 0u)
                {
                    o << ", \"first_difference\": {\"output\": \"" << jsonEscape(r.diff.output) << "\", \"offset\": "
                      << r.diff.offset << ", \"where\": \"" << jsonEscape(r.where) << "\"";
                    o << ", \"reference\": \"" << hex32(r.diff.a) << "\", \"candidate\": \"" << hex32(r.diff.b)
                      << "\"}, \"differing_dwords\": " << r.diff.words << ", \"differing_outputs\": " << r.diff.outputs;
                }
                o << "}" << (n + 1 < order.size() ? "," : "") << "\n";
            }
            o << "  ]\n}\n";
            return static_cast<bool>(o);
        }
    } // namespace

    void printDiffGraphicsUsage(const char* argv0)
    {
        std::fprintf(stderr,
                     "Usage: %s diff-graphics <shaders.rpf> [options]\n"
                     "\n"
                     "Translates each pixel (or vertex) shader through the SPIR-V emitter (the reference) and the\n"
                     "typed IR (the candidate), draws both over the same synthetic inputs and resources and compares\n"
                     "the render targets, depth / stencil (vertex shaders: every output, captured with transform\n"
                     "feedback) and writable resources bit for bit. Programs the IR declines are reported as not_ir.\n"
                     "\n"
                     "Options:\n"
                     "  --stage ps|vs         the pixel (default) or vertex shaders\n"
                     "  --name SUBSTR         only programs whose name (or <file>@<offset>) contains SUBSTR\n"
                     "  --shard I/N           only every Nth distinct program, starting with the Ith\n"
                     "  --names FILE          only the programs named in FILE, one per line\n"
                     "  --device NAME         Vulkan device index or name substring (default $AME_VK_DEVICE, else the\n"
                     "                        first device)\n"
                     "  --jobs N, -j N        translation and driver compile threads (default: up to 8); draws are\n"
                     "                        serialized\n"
                     "  --out FILE            write the JSON report to FILE\n"
                     "  --size N              render target width and height in pixels (default 64)\n"
                     "  --seed N              seed of the inputs and resource contents (default 1)\n"
                     "  --no-self-check       do not draw each translation twice to rule out results that vary by\n"
                     "                        themselves\n"
                     "  --candidate KIND      what the emitter is compared against: ir (default), emitter (its own\n"
                     "                        module as a second pipeline) or emitter-opt (its module through\n"
                     "                        spirv-opt); the emitter kinds measure the driver's noise floor\n"
                     "  --no-contraction      decorate every float add / sub / mul NoContraction in both modules\n"
                     "  --flat-floats         flat inputs get floats in every component (default: small integers in\n"
                     "                        the odd ones, denormals where the shader reads them as floats)\n"
                     "  --dump-dir DIR        write both draws' outputs, both modules and the disassembly of\n"
                     "                        each differing program to DIR/<code hash>/\n"
                     "\n"
                     "A draw gets %u s; a timeout or a lost device ends the run, and the remaining programs are\n"
                     "reported as not_run. %s is set to %u unless the environment sets it.\n",
                     argv0, unsigned(kDrawTimeoutNs / 1'000'000'000ull), kLoopBudgetEnv, kDefaultLoopBudget);
    }

    int cmdDiffGraphics(int argc, char** argv)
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
        auto jobs = loadDiffJobs(opt.input, opt.name_filter, opt.names_file, opt.stage, programs);
        if (!jobs)
        {
            return 1;
        }
        if (opt.shard_count > 1u)
        {
            std::vector<DiffJob> mine;
            for (size_t i = opt.shard_index; i < jobs->size(); i += opt.shard_count) mine.push_back(std::move((*jobs)[i]));
            *jobs = std::move(mine);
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
        if (opt.stage == shader::HwStage::ps)
        {
            std::printf("Pixel shaders: %zu, %zu distinct by code; seed %" PRIu64 ", %ux%u targets, loop budget %u\n",
                        programs, jobs->size(), opt.seed, opt.size, opt.size, ame::config().shader.loop_budget);
        }
        else
        {
            std::printf("Vertex shaders: %zu, %zu distinct by code; seed %" PRIu64 ", loop budget %u\n", programs,
                        jobs->size(), opt.seed, ame::config().shader.loop_budget);
        }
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
                    results[i] = opt.stage == shader::HwStage::ps ? processPixelShader(*runner, opt, (*jobs)[i])
                                                                   : processVertexShader(*runner, opt, (*jobs)[i]);
                    if (!runner->usable() && !stop.exchange(true))
                    {
                        std::fprintf(stderr, "stopping at %s: %s\n", (*jobs)[i].name.c_str(), results[i].reason.c_str());
                    }
                    if (const size_t n = done.fetch_add(1) + 1; n % 500 == 0)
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
        std::printf("\nOf the identical programs, %zu left every output as it started in the reference draw.\n", silent);
        for (const Result shown : {Result::different, Result::unstable, Result::timeout})
        {
            if (counts[static_cast<size_t>(shown)] == 0) continue;
            std::printf("\n%s:\n", resultName(shown));
            for (const size_t i : order)
            {
                const ProgramResult& r = results[i];
                if (r.result != shown) continue;
                std::printf("  %s", (*jobs)[i].name.c_str());
                if (shown != Result::timeout)
                {
                    std::printf("  %s%s%s", r.reason.c_str(), r.reason.empty() || r.diff.words == 0u ? "" : ": ",
                                r.diff.words == 0u ? "" : describeDifference(r).c_str());
                }
                std::printf("\n");
            }
        }
        std::map<std::string, size_t> buckets;
        for (const ProgramResult& r : results)
        {
            if (r.result == Result::compile_failed || r.result == Result::run_failed)
            {
                ++buckets[std::string(resultName(r.result)) + ": " + r.reason];
            }
            else if (r.result == Result::not_ir)
            {
                // The decline reason without the instruction it names.
                ++buckets["not_ir: " + r.tir_decline.substr(0, r.tir_decline.find(": "))];
            }
        }
        if (!buckets.empty())
        {
            std::printf("\nnot_ir and failures by reason:\n");
            for (const auto& [reason, n] : buckets)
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
            // The device may still be busy with the draw that hung; tearing it down could wait on that forever.
            log::flush();
            std::fflush(stdout);
            std::fflush(stderr);
            std::_Exit(2);
        }
        return rc;
    }
} // namespace ame::dev
