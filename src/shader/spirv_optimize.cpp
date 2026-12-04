#include "shader/spirv_optimize.hpp"

#include "common/config.hpp"
#include "common/log.hpp"

#include <spirv-tools/optimizer.hpp>
#include <spirv/unified1/spirv.hpp>

#include <array>
#include <cstdlib>
#include <mutex>

namespace ame::shader
{
    namespace
    {
        // Passes measured on the shaders.rpf compute corpus: local load/store forwarding, CSE, integer and bool
        // simplification, dead code removal (~40% fewer words). Cross-block register passes add a phi per register
        // on the dispatch loop merge and grow modules 1.5x. CSE stays block-local; the dominator-tree variant
        // costs too much memory for 0.1% fewer words.
        constexpr std::array<std::string_view, 4> kDefaultPasses = {
            "--eliminate-local-single-block",
            "--local-redundancy-elimination",
            "--simplify-instructions",
            "--eliminate-dead-code-aggressive",
        };

        constexpr uint32_t kHeaderWords = 5;
        constexpr uint32_t kCapabilityWord = (2u << 16) | spv::OpCapability;

        bool hasCapability(std::span<const uint32_t> words, spv::Capability cap)
        {
            for (size_t i = kHeaderWords; i + 1 < words.size() && words[i] == kCapabilityWord; i += 2)
            {
                if (words[i + 1] == static_cast<uint32_t>(cap)) return true;
            }
            return false;
        }

        void removeCapability(std::vector<uint32_t>& words, spv::Capability cap)
        {
            for (size_t i = kHeaderWords; i + 1 < words.size() && words[i] == kCapabilityWord; i += 2)
            {
                if (words[i + 1] == static_cast<uint32_t>(cap))
                {
                    words.erase(words.begin() + static_cast<std::ptrdiff_t>(i),
                                words.begin() + static_cast<std::ptrdiff_t>(i + 2));
                    return;
                }
            }
        }
    } // namespace

    std::span<const std::string_view> defaultSpirvPasses() noexcept
    {
        return kDefaultPasses;
    }

    std::optional<SpirvOptimizeOptions> parseSpirvOptimizeOptions(std::string_view spec, std::string* error)
    {
        SpirvOptimizeOptions out{};
        if (spec.empty() || spec == "1") return out;
        if (spec == "0")
        {
            out.enabled = false;
            return out;
        }
        spvtools::Optimizer probe(SPV_ENV_VULKAN_1_3);
        size_t pos = 0;
        while (pos < spec.size())
        {
            const size_t end = spec.find_first_of(", ", pos);
            std::string_view tok = spec.substr(pos, end == std::string_view::npos ? std::string_view::npos : end - pos);
            pos = (end == std::string_view::npos) ? spec.size() : end + 1;
            if (tok.empty()) continue;
            std::string flag = tok.starts_with('-') ? std::string(tok) : "--" + std::string(tok);
            if (!probe.FlagHasValidForm(flag) || !probe.RegisterPassFromFlag(flag))
            {
                if (error) *error = "unknown spirv-opt pass '" + flag + "'";
                return std::nullopt;
            }
            out.passes.push_back(std::move(flag));
        }
        return out;
    }

    SpirvOptimizeOptions driverSpirvOptimizeOptions()
    {
        // Off unless asked for: RADV's compile cost barely depends on the words the passes remove (~4% fewer driver
        // instructions), while the passes themselves cost about 40% of a large module's driver compile. Parsed again
        // only when the setting changes (a ConfigOverride in the offline tools and tests).
        static std::mutex mutex;
        static std::string parsed_text;
        static std::optional<SpirvOptimizeOptions> parsed;
        const std::string& text = ame::config().shader.spirv_opt;
        std::lock_guard lock(mutex);
        if (!parsed || text != parsed_text)
        {
            std::string err;
            parsed = parseSpirvOptimizeOptions(text, &err);
            if (!parsed)
            {
                AME_LOG_WARN("shader", "AME_SPIRV_OPT: %s; SPIR-V optimization disabled", err.c_str());
                parsed = SpirvOptimizeOptions{};
                parsed->enabled = false;
            }
            parsed_text = text;
        }
        return *parsed;
    }

    std::optional<std::vector<uint32_t>> optimizeSpirv(std::span<const uint32_t> words,
                                                        const SpirvOptimizeOptions& options, std::string* error)
    {
        std::vector<uint32_t> in(words.begin(), words.end());
        if (!options.enabled) return in;
        if (in.size() < kHeaderWords)
        {
            if (error) *error = "not a SPIR-V module";
            return std::nullopt;
        }

        // The folder treats float math as relaxed: x * 0 -> 0, x + 0 -> x and host-evaluated constants change
        // NaN, signed-zero and denormal results. It skips all float folding in modules declaring a float-controls
        // capability, so one is declared for the duration of the passes.
        const bool add_guard = !hasCapability(in, spv::CapabilitySignedZeroInfNanPreserve);
        if (add_guard)
        {
            in.insert(in.begin() + kHeaderWords,
                      {kCapabilityWord, static_cast<uint32_t>(spv::CapabilitySignedZeroInfNanPreserve)});
        }

        // Any environment works for running passes; 1.3 accepts the SPIR-V 1.6 the graphics modules may use.
        spvtools::Optimizer opt(SPV_ENV_VULKAN_1_3);
        std::string log;
        opt.SetMessageConsumer([&](spv_message_level_t level, const char*, const spv_position_t&, const char* msg) {
            if (level <= SPV_MSG_ERROR)
            {
                log += msg;
                log += '\n';
            }
        });
        // Translated modules keep every interface variable and binding the resource plan describes.
        constexpr bool kPreserveInterface = true;
        if (options.passes.empty())
        {
            for (const std::string_view p : kDefaultPasses)
            {
                opt.RegisterPassFromFlag(std::string(p), kPreserveInterface);
            }
        }
        else
        {
            for (const std::string& p : options.passes)
            {
                if (!opt.RegisterPassFromFlag(p, kPreserveInterface))
                {
                    if (error) *error = "unknown spirv-opt pass '" + p + "'";
                    return std::nullopt;
                }
            }
        }

        spvtools::OptimizerOptions oo;
        oo.set_run_validator(false);
        oo.set_preserve_bindings(true);
        std::vector<uint32_t> out;
        if (!opt.Run(in.data(), in.size(), &out, oo))
        {
            if (error) *error = log.empty() ? std::string("spirv-opt failed") : log;
            return std::nullopt;
        }
        if (add_guard) removeCapability(out, spv::CapabilitySignedZeroInfNanPreserve);
        return out;
    }

    void optimizeForDriver(std::vector<uint32_t>& words)
    {
        const auto& opts = driverSpirvOptimizeOptions();
        if (!opts.enabled) return;
        std::string err;
        if (auto out = optimizeSpirv(words, opts, &err))
        {
            words = std::move(*out);
            return;
        }
        AME_LOG_WARN("shader", "SPIR-V optimization failed, keeping the unoptimized module: %s", err.c_str());
    }
} // namespace ame::shader
