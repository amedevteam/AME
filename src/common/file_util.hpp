#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

namespace ame
{
    // The whole file, or nothing when it cannot be opened or read.
    inline std::optional<std::vector<uint8_t>> readFile(const std::filesystem::path& path)
    {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f)
        {
            return std::nullopt;
        }
        const std::streamoff size = f.tellg();
        if (size < 0)
        {
            return std::nullopt;
        }
        std::vector<uint8_t> data(static_cast<size_t>(size));
        f.seekg(0);
        if (!f.read(reinterpret_cast<char*>(data.data()), size))
        {
            return std::nullopt;
        }
        return data;
    }

    // A temporary-file suffix distinct per thread and process, for writeFileAtomic by concurrent writers.
    inline std::string uniqueTempSuffix()
    {
        static const uint64_t process = std::random_device{}();
        return ".tmp" + std::to_string(process) + "-" +
               std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id()));
    }

    // Writes `path` + `temp_suffix` and renames it over `path`, so readers never see a partial file. Concurrent
    // writers of one path need distinct suffixes.
    inline bool writeFileAtomic(const std::filesystem::path& path, std::span<const uint8_t> data,
                                  std::string_view temp_suffix)
    {
        std::filesystem::path tmp = path;
        tmp += std::string(temp_suffix);
        std::error_code ec;
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
            if (!f)
            {
                f.close();
                std::filesystem::remove(tmp, ec);
                return false;
            }
        }
        std::filesystem::rename(tmp, path, ec);
        if (ec)
        {
            std::filesystem::remove(tmp, ec);
            return false;
        }
        return true;
    }
} // namespace ame
