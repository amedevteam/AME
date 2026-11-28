#include "shader/compiler.hpp"
#include "shader/dxbc.hpp"
#include "shader/xbox_container.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace
{
    void printUsage(const char* argv0)
    {
        std::fprintf(stderr,
                     "Usage: %s <command> [args...]\n"
                     "\n"
                     "Commands:\n"
                     "  shader <input.dxbc> <output.spv>   Translate Xbox Series DXBC compute shader to SPIR-V\n",
                     argv0);
    }

    int cmdConvertShader(const std::filesystem::path& in_path, const std::filesystem::path& out_path)
    {
        std::ifstream f(in_path, std::ios::binary | std::ios::ate);
        if (!f)
        {
            std::fprintf(stderr, "error: failed to open %s\n", in_path.string().c_str());
            return 1;
        }
        const auto sz = f.tellg();
        if (sz <= 0)
        {
            std::fprintf(stderr, "error: empty file %s\n", in_path.string().c_str());
            return 1;
        }
        std::vector<uint8_t> bytes(static_cast<size_t>(sz));
        f.seekg(0);
        f.read(reinterpret_cast<char*>(bytes.data()), sz);

        std::string err;
        auto container = ame::shader::DxbcContainer::parse(bytes, &err);
        if (!container)
        {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }

        auto progs = ame::shader::extractXboxPrograms(*container, &err);
        if (!progs || progs->empty())
        {
            std::fprintf(stderr, "error: no Xbox native programs found (%s)\n", err.c_str());
            return 1;
        }

        auto compiled = ame::shader::compileXboxProgram((*progs)[0], &err);
        if (!compiled)
        {
            std::fprintf(stderr, "error: compile failed: %s\n", err.c_str());
            return 1;
        }

        std::ofstream out(out_path, std::ios::binary);
        if (!out)
        {
            std::fprintf(stderr, "error: failed to open %s for writing\n", out_path.string().c_str());
            return 1;
        }
        out.write(reinterpret_cast<const char*>(compiled->words.data()),
                  static_cast<std::streamsize>(compiled->words.size() * sizeof(uint32_t)));
        std::printf("Wrote %zu SPIR-V words to %s\n", compiled->words.size(), out_path.string().c_str());
        return 0;
    }
} // namespace

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        printUsage(argc > 0 ? argv[0] : "ame-convert");
        return 1;
    }
    const std::string_view cmd = argv[1];
    if (cmd == "-h" || cmd == "--help")
    {
        printUsage(argv[0]);
        return 0;
    }
    if (cmd == "shader" && argc == 4)
    {
        return cmdConvertShader(argv[2], argv[3]);
    }
    printUsage(argv[0]);
    return 1;
}
