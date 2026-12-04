#include "apps/dev/bench_shaders.hpp"

#include "apps/dev/shader_archive.hpp"
#include "common/config.hpp"
#include "common/log.hpp"
#include "common/text.hpp"
#include "shader/compiler.hpp"
#include "shader/dxbc.hpp"
#include "shader/gfx10_isa.hpp"
#include "shader/graphics.hpp"
#include "shader/resource_tracker.hpp"
#include "shader/spirv_optimize.hpp"
#include "shader/spirv_validate.hpp"
#include "shader/xbox_container.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <spirv/unified1/spirv.hpp>

#include <linux/perf_event.h>
#include <malloc.h>
#include <poll.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace ame::dev
{
    namespace
    {
        namespace d3d = xbox::d3d12;

        struct Options
        {
            std::vector<std::filesystem::path> inputs{};
            std::set<shader::HwStage> stages{};
            std::string name_filter{};
            std::set<std::string> names{};
            std::set<uint64_t> hashes{}; // programCodeHash, as in the runtime's compile log lines
            std::string passes{"1"};
            unsigned jobs{0};
            bool driver{false};
            bool driver_after_only{false};
            bool driver_before_only{false};
            unsigned driver_timeout_s{600};
            std::string device{};
            std::optional<std::filesystem::path> out{};
            std::optional<std::filesystem::path> dump_dir{};
            std::optional<std::filesystem::path> after_from{};
            std::optional<bool> target_radv{}; // --target nvidia|radv; unset: follows --device, else nvidia
            bool subgroup32{false}; // translate as for a device without 64-wide subgroups
            bool no_texel_buffers{false}; // runtime-format typed buffers as storage buffers (as on NVIDIA)
            bool strict_waves{false};     // TargetFeatures::per_thread_wave_ops off
            bool no_dispatch_limits{false}; // compute without the runtime's DispatchX thread limits
            bool rt_cut{false};             // TargetFeatures::rt_cut_measure
            bool rt_native{false};          // TargetFeatures::rt_native
            bool int_images{false};         // every shader::imageClassBindings binding declared u32
            bool stats{false};              // driver statistics of compute programs (pipeline executables)
        };

        struct DriverResult
        {
            bool ran{false};
            bool timed_out{false};
            int vk_result{0};
            double cpu_ms{0};
            long peak_kib{0};
            long kept_kib{0}; // RSS growth still there after the compile and a heap trim, with the shader alive
            uint64_t instructions{0}; // retired, user + kernel; steadier than time on a busy machine
            // --stats: the driver's statistics of the program compiled as a compute pipeline, "name=value;..."
            // (NVIDIA: register count, local memory per thread, ...). Fixed size: the result crosses a pipe.
            char stats[768]{};
        };

        // What the driver compile needs besides the module: the stage, its descriptor set and subgroup setup, as
        // d3d12_xs creates them (buildComputePipeline in device.cpp, make_shader in GraphicsPipeline.cpp).
        struct DriverTarget
        {
            VkShaderStageFlagBits stage{VK_SHADER_STAGE_COMPUTE_BIT};
            VkShaderStageFlags next_stage{0};
            VkShaderStageFlags layout_stages{VK_SHADER_STAGE_COMPUTE_BIT};
            VkShaderCreateFlagsEXT flags{0};
            uint32_t subgroup_size{32};
            uint32_t push_bytes{0};
            std::vector<shader::ResourceBinding> bindings{};
        };

        struct ProgramResult
        {
            std::string label{};
            shader::NativeProgram program{};
            bool compiled{false};
            bool opt_ok{false};
            bool valid{false};
            std::string error{};
            uint32_t dispatch_blocks{0};
            DriverTarget target{};
            std::string disassembly{}; // with --dump
            std::vector<uint32_t> before{};
            std::vector<uint32_t> after{};
            size_t words_before{0};
            size_t words_after{0};
            uint32_t private_words{0}; // elements of Private arrays (the s_getpc code table)
            uint32_t class_bindings{0};     // image bindings that may take integer variants (imageClassBindings)
            uint32_t bindless_unsampled{0}; // image instructions through a bindless array without a sampler
            // Of class_bindings, those translated with an integer sampled type (bits by binding).
            uint64_t u32_declared{0};
            uint64_t i32_declared{0};
            double translate_ms{0};
            double opt_ms{0};
            uint64_t opt_instructions{0};
            DriverResult drv_before{};
            DriverResult drv_after{};
        };

        double threadCpuMs()
        {
            timespec ts{};
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
            return static_cast<double>(ts.tv_sec) * 1e3 + static_cast<double>(ts.tv_nsec) * 1e-6;
        }

        double processCpuMs()
        {
            rusage ru{};
            getrusage(RUSAGE_SELF, &ru);
            const auto ms = [](const timeval& tv) {
                return static_cast<double>(tv.tv_sec) * 1e3 + static_cast<double>(tv.tv_usec) * 1e-3;
            };
            return ms(ru.ru_utime) + ms(ru.ru_stime);
        }

        // Counts this thread's retired instructions (needs perf_event_paranoid <= 2); -1 when unavailable.
        int openInstructionCounter()
        {
            perf_event_attr attr{};
            attr.size = sizeof(attr);
            attr.type = PERF_TYPE_HARDWARE;
            attr.config = PERF_COUNT_HW_INSTRUCTIONS;
            attr.disabled = 1;
            attr.inherit = 1;
            return static_cast<int>(syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0));
        }

        long procStatusKib(const char* key)
        {
            std::ifstream f("/proc/self/status");
            std::string line;
            const size_t n = std::char_traits<char>::length(key);
            while (std::getline(f, line))
            {
                if (line.compare(0, n, key) == 0) return std::strtol(line.c_str() + n + 1, nullptr, 10);
            }
            return -1;
        }

        std::optional<shader::HwStage> parseStage(std::string_view s)
        {
            static constexpr std::pair<std::string_view, shader::HwStage> kStages[] = {
                {"es", shader::HwStage::es}, {"gs", shader::HwStage::gs}, {"vs", shader::HwStage::vs},
                {"ps", shader::HwStage::ps}, {"ms", shader::HwStage::ms}, {"cs", shader::HwStage::cs},
            };
            for (const auto& [name, st] : kStages)
            {
                if (s == name) return st;
            }
            return std::nullopt;
        }

        // Total length of the module's Private-storage arrays. RADV expands their initializers into one store per
        // element, which dominates its compile time for programs with a large s_getpc code table.
        uint32_t privateArrayWords(std::span<const uint32_t> words)
        {
            std::map<uint32_t, uint32_t> constants, array_len, pointee;
            uint32_t total = 0;
            for (size_t i = 5; i < words.size();)
            {
                const uint32_t wc = words[i] >> 16;
                const auto op = static_cast<spv::Op>(words[i] & 0xFFFFu);
                if (wc == 0 || i + wc > words.size()) break;
                if (op == spv::OpConstant && wc == 4) constants[words[i + 2]] = words[i + 3];
                else if (op == spv::OpTypeArray && wc == 4) array_len[words[i + 1]] = constants[words[i + 3]];
                else if (op == spv::OpTypePointer && wc == 4 && words[i + 2] == spv::StorageClassPrivate)
                {
                    pointee[words[i + 1]] = words[i + 3];
                }
                else if (op == spv::OpVariable && wc >= 4 && words[i + 3] == spv::StorageClassPrivate)
                {
                    if (const auto p = pointee.find(words[i + 1]); p != pointee.end())
                    {
                        if (const auto a = array_len.find(p->second); a != array_len.end()) total += a->second;
                    }
                }
                i += wc;
            }
            return total;
        }

        std::string fileStem(std::string_view label)
        {
            std::string stem;
            for (const char c : label) stem += (std::isalnum(static_cast<unsigned char>(c)) || c == '-') ? c : '_';
            return stem;
        }

        // The features the runtime translates with on the target GPU (VkBackend::shaderFeatures), so the modules
        // measured are the ones the title compiles there.
        shader::TargetFeatures toolFeatures(const Options& opt)
        {
            const bool radv = opt.target_radv.value_or(containsIcase(opt.device, "amd") ||
                                                       containsIcase(opt.device, "radeon") ||
                                                       containsIcase(opt.device, "radv"));
            shader::TargetFeatures f =
                d3d::shaderFeaturesFor(radv ? d3d::ShaderTargetFacts::radv() : d3d::ShaderTargetFacts::nvidia());
            if (opt.subgroup32) f.subgroup64 = false;
            if (opt.no_texel_buffers) f.texel_buffers = false;
            f.per_thread_wave_ops = !opt.strict_waves;
            f.rt_cut_measure = opt.rt_cut;
            f.rt_native = opt.rt_native;
            return f;
        }

        // --int-images: the largest variant the runtime can build, every candidate binding bound to a UINT format.
        shader::ImageClasses imageClasses(const Options& opt)
        {
            return opt.int_images ? shader::ImageClasses{~uint64_t{0}, 0u} : shader::ImageClasses{};
        }

        void countImageClasses(const shader::ResourcePlan& plan, ProgramResult& r)
        {
            const uint64_t candidates = shader::imageClassBindings(plan);
            r.class_bindings = static_cast<uint32_t>(std::popcount(candidates));
            for (const auto& [off, info] : plan.inst_map)
            {
                if (info.resolved && info.indexed && shader::isImageKind(info.kind) && !info.has_sampler)
                {
                    ++r.bindless_unsampled;
                }
            }
        }

        void countIntDeclared(const shader::ResourcePlan& plan, ProgramResult& r)
        {
            const uint64_t candidates = shader::imageClassBindings(plan);
            r.u32_declared = r.i32_declared = 0;
            for (const auto& b : plan.bindings)
            {
                if (b.binding < 64u && ((candidates >> b.binding) & 1u) != 0u)
                {
                    r.u32_declared |= b.stype == shader::SampledType::u32 ? uint64_t{1} << b.binding : 0u;
                    r.i32_declared |= b.stype == shader::SampledType::i32 ? uint64_t{1} << b.binding : 0u;
                }
            }
        }

        void compileAndOptimize(const Options& opt, ProgramResult& r,
                                  const shader::SpirvOptimizeOptions& opt_opts)
        {
            std::string err;
            const double translate_t0 = threadCpuMs();
            if (r.program.stage == shader::HwStage::cs)
            {
                const shader::TargetFeatures features = toolFeatures(opt);
                // The runtime's translation (compileXboxCompute) unless --no-dispatch-limits.
                std::optional<shader::CompiledSpirv> c;
                if (opt.no_dispatch_limits)
                {
                    c = shader::compileXboxProgram(r.program, &err, features);
                }
                else if (auto cc = shader::compileXboxCompute(r.program, &err, features, imageClasses(opt)))
                {
                    c = std::move(cc->spirv);
                    countIntDeclared(cc->plan, r);
                }
                if (!c)
                {
                    r.error = err;
                    return;
                }
                r.dispatch_blocks = c->dispatch_blocks;
                r.before = std::move(c->words);
                if (opt.dump_dir) r.disassembly = std::move(c->disassembly);
                std::string derr;
                if (auto decoded = shader::gfx10::decodeProgram(r.program.code, &derr))
                {
                    auto plan = shader::analyzeResources(*decoded, r.program.root_layout, r.program.used_resources,
                                                          r.program.compute_pgm_rsrc2);
                    shader::lowerPlanForTarget(plan, features);
                    countImageClasses(plan, r);
                    shader::applyImageClasses(plan, imageClasses(opt));
                    r.target.bindings = std::move(plan.bindings);
                }
                r.target.subgroup_size = c->subgroup_size;
                if (c->local_size[0] % c->subgroup_size == 0u)
                {
                    r.target.flags = VK_SHADER_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
                }
                r.target.push_bytes = d3d::kUserDataDwords * 4u;
            }
            else
            {
                shader::GraphicsCompileOptions gopts{};
                gopts.features = toolFeatures(opt);
                auto c = shader::compileGraphicsStage(r.program, gopts, &err, imageClasses(opt));
                if (!c)
                {
                    r.error = err;
                    return;
                }
                r.dispatch_blocks = c->dispatch_blocks;
                r.before = std::move(c->spirv);
                if (opt.dump_dir) r.disassembly = std::move(c->disassembly);
                countImageClasses(c->resources, r);
                countIntDeclared(c->resources, r);
                auto& t = r.target;
                const auto& iface = c->interface;
                t.bindings = std::move(c->resources.bindings);
                t.subgroup_size = iface.subgroup_size;
                t.layout_stages = VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_MESH_BIT_EXT;
                t.push_bytes = d3d::kGraphicsPushBytes;
                switch (iface.stage)
                {
                case shader::ShaderStage::pixel:
                    t.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
                    break;
                case shader::ShaderStage::mesh:
                    t.stage = VK_SHADER_STAGE_MESH_BIT_EXT;
                    t.next_stage = VK_SHADER_STAGE_FRAGMENT_BIT;
                    t.flags = VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT;
                    if (iface.mesh_workgroup_size % iface.subgroup_size == 0u)
                    {
                        t.flags |= VK_SHADER_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
                    }
                    break;
                case shader::ShaderStage::geometry:
                    t.stage = VK_SHADER_STAGE_GEOMETRY_BIT;
                    t.next_stage = VK_SHADER_STAGE_FRAGMENT_BIT;
                    break;
                default:
                    t.stage = VK_SHADER_STAGE_VERTEX_BIT;
                    t.next_stage = iface.legacy_es ? VK_SHADER_STAGE_GEOMETRY_BIT : VK_SHADER_STAGE_FRAGMENT_BIT;
                    break;
                }
            }
            r.translate_ms = threadCpuMs() - translate_t0;
            r.compiled = true;
            r.words_before = r.before.size();
            r.private_words = privateArrayWords(r.before);
            const int counter = openInstructionCounter();
            if (counter >= 0) ioctl(counter, PERF_EVENT_IOC_ENABLE, 0);
            const double t0 = threadCpuMs();
            auto out = shader::optimizeSpirv(r.before, opt_opts, &err);
            r.opt_ms = threadCpuMs() - t0;
            if (counter >= 0)
            {
                ioctl(counter, PERF_EVENT_IOC_DISABLE, 0);
                if (read(counter, &r.opt_instructions, sizeof(r.opt_instructions)) != sizeof(r.opt_instructions))
                {
                    r.opt_instructions = 0;
                }
                close(counter);
            }
            if (!out)
            {
                r.error = err;
                return;
            }
            r.opt_ok = true;
            r.after = std::move(*out);
            if (opt.after_from)
            {
                // Hand-edited modules (e.g. from --dump) stand in for the optimizer output.
                if (auto buf = readWholeFile(*opt.after_from / (fileStem(r.label) + ".after.spv")))
                {
                    r.after.assign(buf->size() / sizeof(uint32_t), 0u);
                    std::memcpy(r.after.data(), buf->data(), r.after.size() * sizeof(uint32_t));
                }
            }
            r.words_after = r.after.size();
            const char* env = r.program.stage == shader::HwStage::cs ? "vulkan1.2" : "vulkan1.3";
            if (auto log = shader::validateSpirv(r.after, env))
            {
                r.error = log->substr(0, log->find('\n'));
                return;
            }
            r.valid = true;
        }

        void dumpModules(const Options& opt, const ProgramResult& r)
        {
            if (!opt.dump_dir || !r.compiled) return;
            const std::string stem = fileStem(r.label);
            const auto write = [&](const char* suffix, const std::vector<uint32_t>& words) {
                if (words.empty()) return;
                std::ofstream f(*opt.dump_dir / (stem + suffix), std::ios::binary | std::ios::trunc);
                f.write(reinterpret_cast<const char*>(words.data()),
                        static_cast<std::streamsize>(words.size() * sizeof(uint32_t)));
            };
            write(".before.spv", r.before);
            write(".after.spv", r.after);
            if (!r.disassembly.empty())
            {
                std::ofstream(*opt.dump_dir / (stem + ".isa.txt"), std::ios::trunc) << r.disassembly;
            }
        }

        // Shader objects have no executables to query, so the module is compiled a second time as a compute pipeline
        // with the same layout and subgroup size, and its statistics are kept as text.
        void pipelineStatistics(d3d::VkBackend& vk, const VkShaderCreateInfoEXT& si,
                                const std::vector<VkDescriptorSetLayout>& set_layouts, const VkPushConstantRange& pc,
                                DriverResult& res)
        {
            const VkDevice dev = vk.device();
            const auto get_props = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
                vkGetDeviceProcAddr(dev, "vkGetPipelineExecutablePropertiesKHR"));
            const auto get_stats = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
                vkGetDeviceProcAddr(dev, "vkGetPipelineExecutableStatisticsKHR"));
            if (get_props == nullptr || get_stats == nullptr)
            {
                std::snprintf(res.stats, sizeof(res.stats), "unsupported");
                return;
            }
            VkPipelineLayoutCreateInfo li{};
            li.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            li.setLayoutCount = static_cast<uint32_t>(set_layouts.size());
            li.pSetLayouts = set_layouts.data();
            li.pushConstantRangeCount = 1;
            li.pPushConstantRanges = &pc;
            VkPipelineLayout layout = VK_NULL_HANDLE;
            if (vkCreatePipelineLayout(dev, &li, nullptr, &layout) != VK_SUCCESS) return;
            VkShaderModuleCreateInfo mi{};
            mi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            mi.codeSize = si.codeSize;
            mi.pCode = static_cast<const uint32_t*>(si.pCode);
            VkComputePipelineCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            ci.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
            ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            ci.stage.pNext = si.pNext; // the required subgroup size, where the stage takes it
            VkShaderModule module = VK_NULL_HANDLE;
            if (vkCreateShaderModule(dev, &mi, nullptr, &module) != VK_SUCCESS)
            {
                vkDestroyPipelineLayout(dev, layout, nullptr);
                return;
            }
            if ((si.flags & VK_SHADER_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT) != 0u)
            {
                ci.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
            }
            ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            ci.stage.module = module;
            ci.stage.pName = si.pName;
            ci.layout = layout;
            VkPipeline pipeline = VK_NULL_HANDLE;
            if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline) == VK_SUCCESS)
            {
                VkPipelineInfoKHR pi{};
                pi.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
                pi.pipeline = pipeline;
                uint32_t count = 0;
                get_props(dev, &pi, &count, nullptr);
                std::string text;
                for (uint32_t e = 0; e < count; ++e)
                {
                    VkPipelineExecutableInfoKHR ei{};
                    ei.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
                    ei.pipeline = pipeline;
                    ei.executableIndex = e;
                    uint32_t n = 0;
                    get_stats(dev, &ei, &n, nullptr);
                    std::vector<VkPipelineExecutableStatisticKHR> stats(n);
                    for (auto& st : stats) st.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
                    get_stats(dev, &ei, &n, stats.data());
                    for (const auto& st : stats)
                    {
                        char v[64];
                        switch (st.format)
                        {
                        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
                            std::snprintf(v, sizeof(v), "%u", st.value.b32);
                            break;
                        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
                            std::snprintf(v, sizeof(v), "%lld", static_cast<long long>(st.value.i64));
                            break;
                        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
                            std::snprintf(v, sizeof(v), "%llu", static_cast<unsigned long long>(st.value.u64));
                            break;
                        default:
                            std::snprintf(v, sizeof(v), "%g", st.value.f64);
                            break;
                        }
                        std::string name = st.name;
                        std::replace(name.begin(), name.end(), ' ', '_');
                        text += (text.empty() ? "" : ";") + name + "=" + v;
                    }
                }
                std::snprintf(res.stats, sizeof(res.stats), "%s", text.empty() ? "none" : text.c_str());
                vkDestroyPipeline(dev, pipeline, nullptr);
            }
            else
            {
                std::snprintf(res.stats, sizeof(res.stats), "pipeline_failed");
            }
            vkDestroyShaderModule(dev, module, nullptr);
            vkDestroyPipelineLayout(dev, layout, nullptr);
        }

        // Child side of a driver compile: a fresh device per compile, so the peak is that compile's alone.
        DriverResult driverCompileChild(const Options& opt, const DriverTarget& t, std::span<const uint32_t> words)
        {
            DriverResult res{};
            log::minLevel() = log::Level::warn; // device creation logs once per compile otherwise
            d3d::VkConfig cfg{};
            cfg.preferred_device = opt.device;
            cfg.pipeline_statistics = opt.stats;
            std::string err;
            auto vk = d3d::VkBackend::create(cfg, &err);
            if (!vk)
            {
                std::fprintf(stderr, "error: Vulkan: %s\n", err.c_str());
                res.vk_result = -1000;
                return res;
            }
            if (!vk->supportsSubgroupSize(t.subgroup_size))
            {
                res.vk_result = -1001;
                return res;
            }

            std::vector<VkDescriptorSetLayoutBinding> bindings;
            bool has_bl_res = false;
            bool has_bl_smp = false;
            for (const auto& b : t.bindings)
            {
                if (b.is_array)
                {
                    if (b.kind == ame::shader::ResourceKind::sampler)
                    {
                        has_bl_smp = true;
                    }
                    else
                    {
                        has_bl_res = true;
                    }
                    continue;
                }
                VkDescriptorSetLayoutBinding lb{};
                lb.binding = b.binding;
                lb.descriptorType = d3d::vkDescriptorType(b.kind);
                lb.descriptorCount = 1u;
                lb.stageFlags = t.layout_stages;
                bindings.push_back(lb);
            }
            VkDescriptorSetLayoutCreateInfo dl{};
            dl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
            dl.bindingCount = static_cast<uint32_t>(bindings.size());
            dl.pBindings = bindings.data();
            VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
            vkCreateDescriptorSetLayout(vk->device(), &dl, nullptr, &set_layout);
            std::vector<VkDescriptorSetLayout> set_layouts{set_layout};
            VkDescriptorSetLayout res_layout = VK_NULL_HANDLE;
            VkDescriptorSetLayout smp_layout = VK_NULL_HANDLE;
            if (has_bl_res || has_bl_smp)
            {
                using namespace ame::shader::bindless_layout;
                const uint32_t pool = kDefaultResourcePoolSlots;
                const uint32_t tb = vk->shaderFeatures().texel_buffers ? pool : 1u;
                const std::array<VkDescriptorSetLayoutBinding, 6> rb{{
                    {kBindingSampledImage, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, pool, t.layout_stages, nullptr},
                    {kBindingStorageImage, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, pool, t.layout_stages, nullptr},
                    {kBindingStorageBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, pool, t.layout_stages, nullptr},
                    {kBindingUniformTexelBuffer, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, tb, t.layout_stages, nullptr},
                    {kBindingStorageTexelBuffer, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, tb, t.layout_stages, nullptr},
                    {kBindingTypedTable, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, t.layout_stages, nullptr},
                }};
                dl.bindingCount = has_bl_res ? static_cast<uint32_t>(rb.size()) : 0u;
                dl.pBindings = has_bl_res ? rb.data() : nullptr;
                vkCreateDescriptorSetLayout(vk->device(), &dl, nullptr, &res_layout);
                const VkDescriptorSetLayoutBinding sb{kBindingSampler, VK_DESCRIPTOR_TYPE_SAMPLER,
                                                      kDefaultSamplerPoolSlots, t.layout_stages, nullptr};
                dl.bindingCount = has_bl_smp ? 1u : 0u;
                dl.pBindings = has_bl_smp ? &sb : nullptr;
                vkCreateDescriptorSetLayout(vk->device(), &dl, nullptr, &smp_layout);
                set_layouts.push_back(res_layout);
                set_layouts.push_back(smp_layout);
            }

            VkPushConstantRange pc{t.layout_stages, 0, t.push_bytes};
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{};
            sg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
            sg.requiredSubgroupSize = t.subgroup_size;
            VkShaderCreateInfoEXT si{};
            si.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
            if (vk->subgroupSizeStages() & t.stage) si.pNext = &sg;
            si.flags = t.flags;
            si.stage = t.stage;
            si.nextStage = t.next_stage;
            si.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
            si.codeSize = words.size() * sizeof(uint32_t);
            si.pCode = words.data();
            si.pName = "main";
            si.setLayoutCount = static_cast<uint32_t>(set_layouts.size());
            si.pSetLayouts = set_layouts.data();
            si.pushConstantRangeCount = 1;
            si.pPushConstantRanges = &pc;

            // The translation left freed heap behind; trim it so the peak and the kept growth start from live memory.
            malloc_trim(0);
            // Writing 5 to clear_refs resets VmHWM to the current RSS.
            if (FILE* f = std::fopen("/proc/self/clear_refs", "w"))
            {
                std::fputs("5", f);
                std::fclose(f);
            }
            const long rss0 = procStatusKib("VmRSS:");
            const int counter = openInstructionCounter();
            if (counter >= 0) ioctl(counter, PERF_EVENT_IOC_ENABLE, 0);
            const double t0 = processCpuMs();
            VkShaderEXT shader = VK_NULL_HANDLE;
            res.vk_result = vk->vkCreateShadersEXT(vk->device(), 1, &si, nullptr, &shader);
            res.cpu_ms = processCpuMs() - t0;
            if (counter >= 0)
            {
                ioctl(counter, PERF_EVENT_IOC_DISABLE, 0);
                if (read(counter, &res.instructions, sizeof(res.instructions)) != sizeof(res.instructions))
                {
                    res.instructions = 0;
                }
                close(counter);
            }
            res.peak_kib = procStatusKib("VmHWM:") - rss0;
            malloc_trim(0);
            res.kept_kib = procStatusKib("VmRSS:") - rss0;
            res.ran = true;
            if (shader != VK_NULL_HANDLE) vk->vkDestroyShaderEXT(vk->device(), shader, nullptr);
            if (opt.stats && t.stage == VK_SHADER_STAGE_COMPUTE_BIT && res.vk_result == VK_SUCCESS)
            {
                pipelineStatistics(*vk, si, set_layouts, pc, res);
            }
            if (smp_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(vk->device(), smp_layout, nullptr);
            if (res_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(vk->device(), res_layout, nullptr);
            vkDestroyDescriptorSetLayout(vk->device(), set_layout, nullptr);
            return res;
        }

        DriverResult driverCompile(const Options& opt, const DriverTarget& t, std::span<const uint32_t> words)
        {
            int fds[2];
            if (pipe(fds) != 0) return {};
            std::fflush(nullptr);
            const pid_t pid = fork();
            if (pid == 0)
            {
                close(fds[0]);
                const DriverResult r = driverCompileChild(opt, t, words);
                [[maybe_unused]] const ssize_t n = write(fds[1], &r, sizeof(r));
                _exit(0);
            }
            close(fds[1]);
            DriverResult res{};
            pollfd p{fds[0], POLLIN, 0};
            const int ready = poll(&p, 1, static_cast<int>(opt.driver_timeout_s * 1000u));
            if (ready > 0 && read(fds[0], &res, sizeof(res)) == static_cast<ssize_t>(sizeof(res)))
            {
                waitpid(pid, nullptr, 0);
            }
            else
            {
                kill(pid, SIGKILL);
                int status = 0;
                waitpid(pid, &status, 0);
                res = {};
                // A closed pipe without a result means the child died (e.g. the scope's memory limit).
                res.timed_out = (ready == 0);
                res.vk_result = (ready == 0) ? 0 : -2000;
            }
            close(fds[0]);
            return res;
        }

        std::string driverCols(const DriverResult& d)
        {
            char buf[128];
            if (d.ran)
            {
                std::snprintf(buf, sizeof(buf), "%d\t%.1f\t%.1f\t%ld\t%ld", d.vk_result, d.cpu_ms,
                              static_cast<double>(d.instructions) * 1e-9, d.peak_kib, d.kept_kib);
            }
            else
            {
                const std::string what = d.timed_out ? std::string("timeout") : std::to_string(d.vk_result);
                std::snprintf(buf, sizeof(buf), "%s\t-\t-\t-\t-", what.c_str());
            }
            return buf;
        }

        bool parse(int argc, char** argv, Options& opt)
        {
            for (int a = 2; a < argc; ++a)
            {
                const std::string_view arg = argv[a];
                const bool has_value = a + 1 < argc;
                if (arg == "--stage" && has_value)
                {
                    std::string_view list = argv[++a];
                    while (!list.empty())
                    {
                        const size_t c = list.find(',');
                        const auto st = parseStage(list.substr(0, c));
                        if (!st)
                        {
                            std::fprintf(stderr, "error: unknown stage in '%s'\n", argv[a]);
                            return false;
                        }
                        opt.stages.insert(*st);
                        list = (c == std::string_view::npos) ? std::string_view{} : list.substr(c + 1);
                    }
                }
                else if (arg == "--name" && has_value) opt.name_filter = argv[++a];
                else if (arg == "--names" && has_value)
                {
                    std::ifstream f(argv[++a]);
                    if (!f)
                    {
                        std::fprintf(stderr, "error: cannot read %s\n", argv[a]);
                        return false;
                    }
                    for (std::string line; std::getline(f, line);)
                    {
                        if (!line.empty()) opt.names.insert(line);
                    }
                }
                else if (arg == "--hashes" && has_value)
                {
                    std::string_view list = argv[++a];
                    while (!list.empty())
                    {
                        const size_t comma = list.find(',');
                        const std::string item(list.substr(0, comma));
                        char* end = nullptr;
                        const uint64_t h = std::strtoull(item.c_str(), &end, 16);
                        if (item.empty() || *end != '\0')
                        {
                            std::fprintf(stderr, "error: bad hash '%s'\n", item.c_str());
                            return false;
                        }
                        opt.hashes.insert(h);
                        list = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1);
                    }
                }
                else if (arg == "--passes" && has_value) opt.passes = argv[++a];
                else if ((arg == "--jobs" || arg == "-j") && has_value)
                {
                    opt.jobs = static_cast<unsigned>(std::atoi(argv[++a]));
                }
                else if (arg == "--driver") opt.driver = true;
                else if (arg == "--driver-after-only") opt.driver = opt.driver_after_only = true;
                else if (arg == "--driver-before-only") opt.driver = opt.driver_before_only = true;
                else if (arg == "--driver-timeout" && has_value)
                {
                    opt.driver_timeout_s = static_cast<unsigned>(std::atoi(argv[++a]));
                }
                else if (arg == "--device" && has_value) opt.device = argv[++a];
                else if (arg == "--target" && has_value)
                {
                    const std::string_view t = argv[++a];
                    if (t != "nvidia" && t != "radv")
                    {
                        std::fprintf(stderr, "error: --target takes nvidia or radv\n");
                        return false;
                    }
                    opt.target_radv = t == "radv";
                }
                else if (arg == "--subgroup32") opt.subgroup32 = true;
                else if (arg == "--no-texel-buffers") opt.no_texel_buffers = true;
                else if (arg == "--strict-waves") opt.strict_waves = true;
                else if (arg == "--no-dispatch-limits") opt.no_dispatch_limits = true;
                else if (arg == "--rt-cut") opt.rt_cut = true;
                else if (arg == "--rt-native") opt.rt_native = true;
                else if (arg == "--int-images") opt.int_images = true;
                else if (arg == "--stats") opt.driver = opt.driver_after_only = opt.stats = true;
                else if (arg == "--out" && has_value) opt.out = argv[++a];
                else if (arg == "--dump" && has_value) opt.dump_dir = argv[++a];
                else if (arg == "--after-from" && has_value) opt.after_from = argv[++a];
                else if (!arg.starts_with("-")) opt.inputs.emplace_back(arg);
                else
                {
                    std::fprintf(stderr, "error: unknown option '%s'\n", argv[a]);
                    return false;
                }
            }
            if (opt.stages.empty()) opt.stages.insert(shader::HwStage::cs);
            if (opt.inputs.empty())
            {
                if (const std::string& rpf = ame::config().debug.shaders_rpf; !rpf.empty())
                {
                    opt.inputs.emplace_back(rpf);
                }
            }
            if (opt.device.empty())
            {
                opt.device = ame::config().vk.device;
            }
            if (opt.inputs.empty())
            {
                std::fprintf(stderr, "error: no shader archive given (pass a path or set AME_SHADERS_RPF)\n");
                return false;
            }
            return true;
        }
    } // namespace

    void printBenchShadersUsage(const char* argv0)
    {
        std::fprintf(stderr,
                     "usage: %s bench-shaders [archive...] [options]\n"
                     "\n"
                     "Compiles programs unoptimized, runs the SPIR-V optimizer on them and validates the result;\n"
                     "with --driver also compiles both modules with vkCreateShadersEXT (one forked\n"
                     "process per compile, sequential). Prints one TSV row per program.\n"
                     "\n"
                     "  --stage LIST          cs,vs,ps,ms,es,gs (default cs)\n"
                     "  --name SUBSTR         only programs whose label contains SUBSTR\n"
                     "  --names FILE          only programs whose label is a line of FILE\n"
                     "  --hashes H,H,...      only programs with these code hashes (hex, as in 'slow shader compile')\n"
                     "  --passes SPEC         optimizer passes as for AME_SPIRV_OPT (default: the built-in list)\n"
                     "  --jobs N, -j N        optimizer worker threads (default: hardware concurrency)\n"
                     "  --driver              also measure driver compile CPU time and peak RSS\n"
                     "  --driver-after-only   as --driver, without compiling the unoptimized module\n"
                     "  --driver-before-only  as --driver, without compiling the optimized module\n"
                     "  --driver-timeout S    per driver compile (default 600)\n"
                     "  --stats               as --driver-after-only, plus the driver's statistics of compute programs\n"
                     "                        compiled as pipelines (VK_KHR_pipeline_executable_properties; NVIDIA:\n"
                     "                        registers, local memory), in a last column (NVIDIA 620 reports\n"
                     "                        Local_Memory_Size plus 2^36: 68719476736 is no spill)\n"
                     "  --device NAME         Vulkan device index or name substring (default $AME_VK_DEVICE)\n"
                     "  --target nvidia|radv  translate with the features the runtime uses on that GPU (default: the\n"
                     "                        --device GPU, else nvidia)\n"
                     "  --subgroup32          translate wave64 for 32-wide subgroups (dual-bank), as on NVIDIA\n"
                     "  --no-texel-buffers    runtime-format typed buffers as storage buffers, converted in the shader (NVIDIA)\n"
                     "  --rt-cut              TIR programs: each ray tracing traversal loop becomes a native ray query with\n"
                     "                        placeholder results (measures what a lift leaves to compile; wrong output)\n"
                     "  --rt-native           TIR programs: lift ray tracing traversals to native ray queries\n"
                     "  --strict-waves        run compute per thread only where lanes provably cannot observe the wave\n"
                     "  --int-images          translate with every image binding that can take an integer variant declared\n"
                     "                        u32 (the runtime's variant when all of them are bound to UINT formats)\n"
                     "  --no-dispatch-limits  compute without the runtime's DispatchX thread-limit EXEC mask\n"
                     "  --out FILE            write the TSV there instead of stdout\n"
                     "  --dump DIR            write <label>.before.spv / .after.spv / .isa.txt into DIR\n"
                     "  --after-from DIR      use DIR/<label>.after.spv, where present, as the optimized module\n",
                     argv0);
    }

    int cmdBenchShaders(int argc, char** argv)
    {
        Options opt{};
        if (!parse(argc, argv, opt))
        {
            printBenchShadersUsage(argv[0]);
            return 1;
        }
        // compile_* must return the unoptimized module; the optimizer runs here, timed, with --passes.
        ConfigOverride settings;
        settings->shader.spirv_opt = "0";
        std::string err;
        const auto opt_opts = shader::parseSpirvOptimizeOptions(opt.passes, &err);
        if (!opt_opts)
        {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }

        std::vector<ProgramResult> results;
        for (const auto& path : opt.inputs)
        {
            auto buf = readWholeFile(path, &err);
            if (!buf)
            {
                std::fprintf(stderr, "error: %s\n", err.c_str());
                return 1;
            }
            for (auto& s : collectDxbcContainers(*buf))
            {
                auto container = shader::DxbcContainer::parse(s.dxbc, &err);
                auto programs = container ? shader::extractXboxPrograms(*container, &err) : std::nullopt;
                if (!programs) continue;
                for (size_t p = 0; p < programs->size(); ++p)
                {
                    auto& prog = (*programs)[p];
                    if (opt.stages.count(prog.stage) == 0) continue;
                    // Labels as in validate-shaders, plus the offset (names repeat across shader packs).
                    std::string label = s.name.empty() ? path.filename().string() : s.name;
                    if (programs->size() > 1)
                    {
                        label += "#" + std::to_string(p) + ":" + shader::hwStageName(prog.stage);
                    }
                    char off[32];
                    std::snprintf(off, sizeof(off), "@0x%zX", s.file_offset);
                    label += off;
                    if (!opt.name_filter.empty() && label.find(opt.name_filter) == std::string::npos) continue;
                    if (!opt.names.empty() && opt.names.count(label) == 0) continue;
                    if (!opt.hashes.empty() && opt.hashes.count(shader::programCodeHash(prog.code)) == 0) continue;
                    ProgramResult r{};
                    r.label = std::move(label);
                    r.program = std::move(prog);
                    results.push_back(std::move(r));
                }
            }
        }
        std::fprintf(stderr, "%zu programs\n", results.size());

        FILE* out = stdout;
        if (opt.out) out = std::fopen(opt.out->string().c_str(), "w");
        if (!out)
        {
            std::fprintf(stderr, "error: cannot write %s\n", opt.out->string().c_str());
            return 1;
        }
        std::fprintf(out,
                     "label\tstage\twave\tblocks\twords_before\twords_after\ttranslate_ms\topt_ms\tstatus\topt_ginst\tprivate_words"
                     "\tclass_bindings\tbindless_unsampled\tcode_hash\tu32_declared\ti32_declared%s%s\n",
                     opt.driver ? "\tdrv_before\tdrv_before_ms\tdrv_before_ginst\tdrv_before_kib\tdrv_before_kept_kib"
                                  "\tdrv_after\tdrv_after_ms\tdrv_after_ginst\tdrv_after_kib\tdrv_after_kept_kib"
                                : "",
                     opt.stats ? "\tdrv_stats" : "");
        const auto report = [&](ProgramResult& r) {
            const char* status = !r.compiled ? "compile_failed"
                                 : !r.opt_ok ? "opt_failed"
                                 : !r.valid  ? "invalid"
                                             : "ok";
            std::string drv;
            if (opt.driver)
            {
                drv = "\t" + driverCols(r.drv_before) + "\t" + driverCols(r.drv_after);
            }
            if (opt.stats)
            {
                drv += "\t" + std::string(r.drv_after.stats[0] != '\0' ? r.drv_after.stats : "-");
            }
            std::fprintf(out, "%s\t%s\t%u\t%u\t%zu\t%zu\t%.2f\t%.2f\t%s\t%.2f\t%u\t%u\t%u\t%016llx\t%llx\t%llx%s\n",
                         r.label.c_str(),
                         shader::hwStageName(r.program.stage), r.program.wave32 ? 32u : 64u, r.dispatch_blocks,
                         r.words_before, r.words_after, r.translate_ms, r.opt_ms, status,
                         static_cast<double>(r.opt_instructions) * 1e-9, r.private_words, r.class_bindings,
                         r.bindless_unsampled, static_cast<unsigned long long>(shader::programCodeHash(r.program.code)),
                         static_cast<unsigned long long>(r.u32_declared),
                         static_cast<unsigned long long>(r.i32_declared), drv.c_str());
            if (r.compiled && status != std::string_view("ok"))
            {
                std::fprintf(stderr, "%s: %s: %s\n", r.label.c_str(), status, r.error.c_str());
            }
            std::fflush(out);
        };

        if (opt.driver)
        {
            // Sequential: one compile at a time, so CPU time and peak RSS are not disturbed by other work.
            for (size_t i = 0; i < results.size(); ++i)
            {
                auto& r = results[i];
                compileAndOptimize(opt, r, *opt_opts);
                dumpModules(opt, r);
                if (r.compiled)
                {
                    if (!opt.driver_after_only) r.drv_before = driverCompile(opt, r.target, r.before);
                    if (r.valid && !opt.driver_before_only) r.drv_after = driverCompile(opt, r.target, r.after);
                }
                std::fprintf(stderr, "[%zu/%zu] %s\n", i + 1, results.size(), r.label.c_str());
                r.before = {};
                r.after = {};
                report(r);
            }
        }
        else
        {
            const unsigned jobs = opt.jobs ? opt.jobs : std::max(1u, std::thread::hardware_concurrency());
            std::atomic<size_t> next{0};
            std::vector<std::thread> workers;
            for (unsigned t = 0; t < jobs; ++t)
            {
                workers.emplace_back([&]() {
                    for (size_t i; (i = next.fetch_add(1)) < results.size();)
                    {
                        compileAndOptimize(opt, results[i], *opt_opts);
                        dumpModules(opt, results[i]);
                        results[i].before = {};
                        results[i].after = {};
                    }
                });
            }
            for (auto& w : workers) w.join();
            for (auto& r : results) report(r);
        }
        if (out != stdout) std::fclose(out);
        return 0;
    }
} // namespace ame::dev
