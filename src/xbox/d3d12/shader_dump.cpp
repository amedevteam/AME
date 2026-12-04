#include "xbox/d3d12/shader_dump.hpp"

#include "common/config.hpp"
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
        // AME_SHADER_DUMP=all|failing|<hash>[,...]: which translated programs are dumped.
        bool selected(const HashList& what, uint64_t hash, bool failed)
        {
            return what.has("all") || (failed && what.has("failing")) || what.contains(hash);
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
        return !ame::config().debug.shader_dump.empty();
    }

    void shaderDumpRecord(const shader::NativeProgram& program, std::span<const uint8_t> bytecode,
                            std::span<const uint32_t> spirv, std::string_view error)
    {
        const HashList& what = ame::config().debug.shader_dump;
        if (what.empty())
        {
            return;
        }
        const bool failed = !error.empty();
        const uint64_t hash = shader::programCodeHash(program.code);
        if (!selected(what, hash, failed))
        {
            return;
        }
        const std::filesystem::path dir = ame::config().debug.shader_dump_path;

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
        std::filesystem::create_directories(dir, ec);
        const std::filesystem::path base = dir / name;
        const std::string dxbc_name = std::string(name) + ".dxbc";
        if (first)
        {
            if (!bytecode.empty() && !writeFile(dir / dxbc_name, bytecode.data(), bytecode.size()))
            {
                AME_LOG_WARN("d3d12_xs", "AME_SHADER_DUMP: cannot write %s", (dir / dxbc_name).string().c_str());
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
