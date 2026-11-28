#include "shader/dxbc.hpp"
#include "common/byte_reader.hpp"

#include <cstring>

namespace ame::shader
{
    std::optional<std::vector<SignatureElement>> parseSignature(std::span<const uint8_t> part, std::string* error)
    {
        constexpr size_t kElementBytes = 32;
        ByteReader r(part);
        const uint32_t count = r.readAt<uint32_t>(0).value_or(0);
        const uint32_t first = r.readAt<uint32_t>(4).value_or(0);
        if (part.size() < 8 || count > 128 || !r.inBounds(first, static_cast<size_t>(count) * kElementBytes))
        {
            if (error) *error = "malformed signature part";
            return std::nullopt;
        }
        std::vector<SignatureElement> out;
        out.reserve(count);
        for (uint32_t i = 0; i < count; ++i)
        {
            const size_t e = first + static_cast<size_t>(i) * kElementBytes;
            SignatureElement el{};
            el.stream = r.readAt<uint32_t>(e + 0).value_or(0);
            const uint32_t name_off = r.readAt<uint32_t>(e + 4).value_or(0);
            el.semantic_index = r.readAt<uint32_t>(e + 8).value_or(0);
            el.system_value = r.readAt<uint32_t>(e + 12).value_or(0);
            el.component_type = r.readAt<uint32_t>(e + 16).value_or(0);
            el.register_index = r.readAt<uint32_t>(e + 20).value_or(0);
            el.mask = r.readAt<uint8_t>(e + 24).value_or(0);
            el.rw_mask = r.readAt<uint8_t>(e + 25).value_or(0);
            el.min_precision = r.readAt<uint32_t>(e + 28).value_or(0);
            const auto name = r.readCstr(name_off, 256);
            if (!name)
            {
                if (error) *error = "signature semantic name out of bounds";
                return std::nullopt;
            }
            el.semantic_name = std::string(*name);
            out.push_back(std::move(el));
        }
        return out;
    }

    const DxbcPart* DxbcContainer::findPart(Fourcc id) const noexcept
    {
        for (const auto& p : parts)
        {
            if (p.id == id)
            {
                return &p;
            }
        }
        return nullptr;
    }

    std::optional<DxbcContainer> DxbcContainer::parse(std::span<const uint8_t> bytes, std::string* error)
    {
        auto fail = [&](std::string msg) -> std::optional<DxbcContainer> {
            if (error)
            {
                *error = std::move(msg);
            }
            return std::nullopt;
        };

        if (bytes.size() < 0x20 || std::memcmp(bytes.data(), "DXBC", 4) != 0)
        {
            return fail("not a DXBC container");
        }

        ByteReader r(bytes);
        DxbcContainer out{};
        std::memcpy(out.digest.data(), bytes.data() + 4, 16);
        out.version_major = r.readAt<uint16_t>(0x14).value_or(0);
        out.version_minor = r.readAt<uint16_t>(0x16).value_or(0);

        const uint32_t total_size = r.readAt<uint32_t>(0x18).value_or(0);
        if (total_size < 0x20 || total_size > bytes.size())
        {
            return fail("DXBC total size out of bounds");
        }

        const uint32_t part_count = r.readAt<uint32_t>(0x1C).value_or(0);
        if (part_count > 256 || 0x20 + static_cast<size_t>(part_count) * 4 > total_size)
        {
            return fail("DXBC part count invalid");
        }

        ByteReader bounded(bytes.subspan(0, total_size));
        out.parts.reserve(part_count);
        for (uint32_t i = 0; i < part_count; ++i)
        {
            const uint32_t off = bounded.readAt<uint32_t>(0x20 + i * 4).value_or(0);
            auto hdr = bounded.slice(off, 8);
            if (!hdr)
            {
                return fail("DXBC part header out of bounds");
            }
            Fourcc id{};
            std::memcpy(id.chars.data(), hdr->data(), 4);
            uint32_t psize = 0;
            std::memcpy(&psize, hdr->data() + 4, 4);
            auto body = bounded.slice(off + 8, psize);
            if (!body)
            {
                return fail("DXBC part body out of bounds");
            }
            out.parts.push_back(DxbcPart{id, off, *body});
        }

        return out;
    }
} // namespace ame::shader
