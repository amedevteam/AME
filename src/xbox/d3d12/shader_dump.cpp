#include "xbox/d3d12/shader_dump.hpp"

#include "common/log.hpp"

#include <cctype>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>

namespace ame::xbox::d3d12
{
    namespace
    {
        enum class DumpMode : uint8_t
        {
            none,
            all,
            failing,
            listed,
        };

        struct DumpConfig
        {
            DumpMode mode{DumpMode::none};
            std::set<uint64_t> hashes{};
            std::filesystem::path dir{"scratch/shader_dump"};
        };

        DumpConfig parseConfig()
        {
            DumpConfig c{};
            const char* what = std::getenv("AME_SHADER_DUMP");
            if (what == nullptr || *what == '\0')
            {
                return c;
            }
            if (const char* dir = std::getenv("AME_SHADER_DUMP_PATH"); dir != nullptr && *dir != '\0')
            {
                c.dir = dir;
            }
            const std::string v = what;
            if (v == "all")
            {
                c.mode = DumpMode::all;
            }
            else if (v == "failing")
            {
                c.mode = DumpMode::failing;
            }
            else
            {
                size_t pos = 0;
                while (pos <= v.size())
                {
                    const size_t end = std::min(v.find(',', pos), v.size());
                    std::string item = v.substr(pos, end - pos);
                    if (item.size() > 2 && item[0] == '0' && (item[1] == 'x' || item[1] == 'X'))
                    {
                        item = item.substr(2);
                    }
                    char* stop = nullptr;
                    const unsigned long long h = std::strtoull(item.c_str(), &stop, 16);
                    if (!item.empty() && stop != nullptr && *stop == '\0')
                    {
                        c.hashes.insert(h);
                    }
                    else if (!item.empty())
                    {
                        AME_LOG_WARN("d3d12_xs", "AME_SHADER_DUMP: ignoring '%s' (want all, failing or hex code hashes)",
                                     item.c_str());
                    }
                    pos = end + 1;
                }
                c.mode = c.hashes.empty() ? DumpMode::none : DumpMode::listed;
            }
            if (c.mode != DumpMode::none)
            {
                AME_LOG_INFO("d3d12_xs", "AME_SHADER_DUMP: dumping %s programs to %s", v.c_str(), c.dir.string().c_str());
            }
            return c;
        }

        const DumpConfig& config()
        {
            static const DumpConfig c = parseConfig();
            return c;
        }

        bool writeFile(const std::filesystem::path& path, const void* data, size_t size)
        {
            std::ofstream f(path, std::ios::binary | std::ios::trunc);
            f.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
            return static_cast<bool>(f);
        }

        void writeSidecar(const std::filesystem::path& path, const shader::NativeProgram& program, uint64_t hash,
                           std::string_view error, const std::string& dxbc_name)
        {
            std::string stage = shader::hwStageName(program.stage);
            for (char& ch : stage)
            {
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            }
            char hex[17];
            std::snprintf(hex, sizeof(hex), "%016" PRIx64, hash);
            std::string text;
            text += "stage: " + std::string(shader::hwStageName(program.stage)) + "\n";
            text += "code_hash: " + std::string(hex) + "\n";
            text += "wave: " + std::to_string(program.wave32 ? 32 : 64) + "\n";
            text += "status: " + std::string(error.empty() ? "ok" : "failed") + "\n";
            if (!error.empty())
            {
                text += "error: " + std::string(error) + "\n";
            }
            text += "replay: ame-dev validate-shaders " + dxbc_name + " --stage " + stage + "\n";
            writeFile(path, text.data(), text.size());
        }
    } // namespace

    bool shaderDumpEnabled()
    {
        return config().mode != DumpMode::none;
    }

    void shaderDumpRecord(const shader::NativeProgram& program, std::span<const uint8_t> bytecode,
                            std::span<const uint32_t> spirv, std::string_view error)
    {
        const DumpConfig& c = config();
        if (c.mode == DumpMode::none)
        {
            return;
        }
        const bool failed = !error.empty();
        const uint64_t hash = shader::programCodeHash(program.code);
        if ((c.mode == DumpMode::failing && !failed) || (c.mode == DumpMode::listed && !c.hashes.count(hash)))
        {
            return;
        }

        // PSO creation runs on many threads; each hash is written once, plus a sidecar update for a later failure.
        static std::mutex mutex;
        static std::unordered_map<uint64_t, bool> written; // hash -> recorded as failed
        std::lock_guard lock(mutex);
        const auto it = written.find(hash);
        if (it != written.end() && (it->second || !failed))
        {
            return;
        }
        const bool first = it == written.end();
        written[hash] = failed;

        char name[64];
        std::snprintf(name, sizeof(name), "%s_%016" PRIx64, shader::hwStageName(program.stage), hash);
        std::error_code ec;
        std::filesystem::create_directories(c.dir, ec);
        const std::filesystem::path base = c.dir / name;
        const std::string dxbc_name = std::string(name) + ".dxbc";
        if (first)
        {
            if (!bytecode.empty() && !writeFile(c.dir / dxbc_name, bytecode.data(), bytecode.size()))
            {
                AME_LOG_WARN("d3d12_xs", "AME_SHADER_DUMP: cannot write %s", (c.dir / dxbc_name).string().c_str());
                return;
            }
            if (!spirv.empty())
            {
                writeFile(base.string() + ".spv", spirv.data(), spirv.size_bytes());
            }
        }
        writeSidecar(base.string() + ".txt", program, hash, error, dxbc_name);
    }
} // namespace ame::xbox::d3d12
