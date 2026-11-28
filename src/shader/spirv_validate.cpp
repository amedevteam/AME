#include "shader/spirv_validate.hpp"

#include <spirv-tools/libspirv.hpp>

namespace ame::shader
{
    namespace
    {
        std::optional<spv_target_env> parseEnv(std::string_view name)
        {
            spv_target_env env{};
            if (!spvParseTargetEnv(std::string(name).c_str(), &env))
            {
                return std::nullopt;
            }
            return env;
        }

        void collect(std::string& log, spv_message_level_t level, const char* message)
        {
            const char* tag = (level <= SPV_MSG_ERROR) ? "error" : (level == SPV_MSG_WARNING ? "warning" : "info");
            log += tag;
            log += ": ";
            log += message;
            log += '\n';
        }
    } // namespace

    std::optional<std::string> validateSpirv(std::span<const uint32_t> words, std::string_view target_env)
    {
        const auto env = parseEnv(target_env);
        if (!env)
        {
            return "error: unknown target environment '" + std::string(target_env) + "'\n";
        }
        spvtools::SpirvTools tools(*env);
        std::string log;
        tools.SetMessageConsumer([&](spv_message_level_t level, const char*, const spv_position_t&, const char* msg) {
            collect(log, level, msg);
        });
        spvtools::ValidatorOptions options;
        if (tools.Validate(words.data(), words.size(), options))
        {
            return std::nullopt;
        }
        if (log.empty()) log = "error: validation failed\n";
        return log;
    }

    std::optional<std::vector<uint32_t>> assembleSpirv(std::string_view text, std::string_view target_env,
                                                        std::string* error)
    {
        const auto env = parseEnv(target_env);
        if (!env)
        {
            if (error) *error = "unknown target environment";
            return std::nullopt;
        }
        spvtools::SpirvTools tools(*env);
        std::string log;
        tools.SetMessageConsumer([&](spv_message_level_t level, const char*, const spv_position_t&, const char* msg) {
            collect(log, level, msg);
        });
        std::vector<uint32_t> words;
        if (!tools.Assemble(text.data(), text.size(), &words))
        {
            if (error) *error = log;
            return std::nullopt;
        }
        return words;
    }

    std::string disassembleSpirv(std::span<const uint32_t> words)
    {
        spvtools::SpirvTools tools(SPV_ENV_UNIVERSAL_1_6);
        std::string text;
        if (!tools.Disassemble(words.data(), words.size(), &text,
                               SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES | SPV_BINARY_TO_TEXT_OPTION_INDENT))
        {
            return {};
        }
        return text;
    }
} // namespace ame::shader
