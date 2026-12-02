#include "apps/dev/shader_archive.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <zlib.h>

namespace ame::dev
{
    namespace
    {
        bool rawDeflateInflate(std::span<const uint8_t> src, size_t expected_size, std::vector<uint8_t>& out)
        {
            if (expected_size == 0 || expected_size > (64ULL << 20))
            {
                return false;
            }
            out.resize(expected_size);
            z_stream zs{};
            if (inflateInit2(&zs, -15) != Z_OK)
            {
                return false;
            }
            zs.next_in = const_cast<Bytef*>(src.data());
            zs.avail_in = static_cast<uInt>(src.size());
            zs.next_out = out.data();
            zs.avail_out = static_cast<uInt>(out.size());
            const int rc = inflate(&zs, Z_FINISH);
            const size_t produced = zs.total_out;
            inflateEnd(&zs);
            return (rc == Z_STREAM_END) && (produced == expected_size);
        }

        bool isNameChar(uint8_t c) noexcept
        {
            return c >= 0x20u && c < 0x7Fu;
        }

        // Record layout before the marker: <u8 len incl. NUL> <name> '\0' <u8 tag> <u32 size> <marker>.
        std::string recoverRecordName(std::span<const uint8_t> buf, size_t marker_pos)
        {
            if (marker_pos < 8 || buf[marker_pos - 6] != 0u)
            {
                return {};
            }
            const size_t name_end = marker_pos - 6;
            size_t run_start = name_end;
            while (run_start > 1 && name_end - run_start < 255 && isNameChar(buf[run_start - 1]))
            {
                --run_start;
            }
            // The length byte may itself be printable, so it is either just before or at the start of the run.
            for (size_t s = run_start; s <= run_start + 1 && s < name_end; ++s)
            {
                if (s >= 1 && buf[s - 1] == name_end - s + 1)
                {
                    return std::string(reinterpret_cast<const char*>(buf.data() + s), name_end - s);
                }
            }
            return {};
        }
        // Inflates the 0x000DDCE7 record whose marker is at `i`; `record_size` is its packed size.
        bool inflateRecord(std::span<const uint8_t> buf, size_t i, std::vector<uint8_t>& raw, uint32_t& record_size)
        {
            if (i < 6 || i + 12 > buf.size())
            {
                return false;
            }
            uint32_t n0 = 0, unpacked = 0;
            std::memcpy(&n0, buf.data() + i - 4, 4);
            std::memcpy(&record_size, buf.data() + i + 4, 4);
            std::memcpy(&unpacked, buf.data() + i + 8, 4);
            return n0 == record_size && record_size >= 12 && i + record_size <= buf.size() &&
                   unpacked <= (64ULL << 20) && rawDeflateInflate(buf.subspan(i + 12, record_size - 12), unpacked, raw) &&
                   raw.size() >= 0x20 && std::memcmp(raw.data(), "DXBC", 4) == 0;
        }
    } // namespace

    std::optional<ArchiveShader> findNamedDxbc(std::span<const uint8_t> buf, std::string_view name)
    {
        const uint8_t marker[4] = {0xE7, 0xDC, 0x0D, 0x00};
        auto it = buf.begin();
        while (true)
        {
            it = std::search(it, buf.end(), name.begin(), name.end(),
                             [](uint8_t a, char b) { return a == static_cast<uint8_t>(b); });
            if (it == buf.end())
            {
                return std::nullopt;
            }
            // <name> '\0' <u8 tag> <u32 size> <marker>, see recoverRecordName.
            const size_t marker_pos = static_cast<size_t>(it - buf.begin()) + name.size() + 6;
            if (marker_pos + 12 <= buf.size() && std::memcmp(buf.data() + marker_pos, marker, 4) == 0 &&
                recoverRecordName(buf, marker_pos) == name)
            {
                std::vector<uint8_t> raw;
                uint32_t size = 0;
                if (inflateRecord(buf, marker_pos, raw, size))
                {
                    return ArchiveShader{marker_pos, std::string(name), std::move(raw)};
                }
            }
            ++it;
        }
    }

    std::optional<std::vector<uint8_t>> readWholeFile(const std::filesystem::path& path, std::string* error)
    {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f)
        {
            if (error) *error = "failed to open " + path.string();
            return std::nullopt;
        }
        const auto sz = f.tellg();
        if (sz < 0)
        {
            if (error) *error = "failed to size " + path.string();
            return std::nullopt;
        }
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        f.seekg(0);
        if (sz > 0 && !f.read(reinterpret_cast<char*>(buf.data()), sz))
        {
            if (error) *error = "failed to read " + path.string();
            return std::nullopt;
        }
        return buf;
    }

    std::vector<ArchiveShader> collectDxbcContainers(std::span<const uint8_t> buf)
    {
        std::vector<ArchiveShader> out;

        const uint8_t marker[4] = {0xE7, 0xDC, 0x0D, 0x00};
        for (size_t i = 6; i + 12 <= buf.size();)
        {
            const auto* hit = static_cast<const uint8_t*>(std::memchr(buf.data() + i, marker[0], buf.size() - i - 11));
            if (!hit) break;
            i = static_cast<size_t>(hit - buf.data());
            if (std::memcmp(hit, marker, 4) == 0 && i >= 6)
            {
                uint32_t n1 = 0;
                std::vector<uint8_t> raw;
                if (inflateRecord(buf, i, raw, n1))
                {
                    out.push_back({i, recoverRecordName(buf, i), std::move(raw)});
                    i += n1;
                    continue;
                }
            }
            ++i;
        }

        if (!out.empty())
        {
            return out;
        }

        for (size_t i = 0; i + 0x20 <= buf.size();)
        {
            const auto* hit = static_cast<const uint8_t*>(std::memchr(buf.data() + i, 'D', buf.size() - i - 0x1F));
            if (!hit) break;
            i = static_cast<size_t>(hit - buf.data());
            if (std::memcmp(hit, "DXBC", 4) == 0)
            {
                uint16_t vmaj = 0, vmin = 0;
                uint32_t total = 0, pcnt = 0;
                std::memcpy(&vmaj, hit + 0x14, 2);
                std::memcpy(&vmin, hit + 0x16, 2);
                std::memcpy(&total, hit + 0x18, 4);
                std::memcpy(&pcnt, hit + 0x1C, 4);
                if (vmaj == 1 && vmin == 0 && total >= 0x20 && total <= buf.size() - i && pcnt > 0 && pcnt <= 64)
                {
                    out.push_back({i, {}, std::vector<uint8_t>(hit, hit + total)});
                    i += total;
                    continue;
                }
            }
            ++i;
        }
        return out;
    }

    std::string hexOffset(size_t off)
    {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "0x%zX", off);
        return buf;
    }

    std::string jsonEscape(std::string_view s)
    {
        std::string out;
        out.reserve(s.size() + 2);
        for (const char c : s)
        {
            switch (c)
            {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20u)
                {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                }
                else
                {
                    out += c;
                }
            }
        }
        return out;
    }
} // namespace ame::dev
