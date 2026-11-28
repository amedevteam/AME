#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ame::shader
{
    struct Fourcc
    {
        std::array<char, 4> chars{};

        constexpr bool operator==(const Fourcc&) const noexcept = default;

        std::string str() const
        {
            return std::string(chars.data(), 4);
        }
    };

    inline constexpr Fourcc makeFourcc(const char (&s)[5]) noexcept
    {
        return Fourcc{{s[0], s[1], s[2], s[3]}};
    }

    inline constexpr Fourcc kFourccDxil = makeFourcc("DXIL");
    inline constexpr Fourcc kFourccAccc = makeFourcc("ACCC");
    inline constexpr Fourcc kFourccIsg1 = makeFourcc("ISG1");
    inline constexpr Fourcc kFourccOsg1 = makeFourcc("OSG1");
    inline constexpr Fourcc kFourccPsg1 = makeFourcc("PSG1");
    inline constexpr Fourcc kFourccRts0 = makeFourcc("RTS0");
    inline constexpr Fourcc kFourccPsv0 = makeFourcc("PSV0");
    inline constexpr Fourcc kFourccHash = makeFourcc("HASH");
    inline constexpr Fourcc kFourccStat = makeFourcc("STAT");

    // One element of an ISG1 / OSG1 / PSG1 signature part.
    struct SignatureElement
    {
        std::string semantic_name{};
        uint32_t semantic_index{0};
        uint32_t stream{0};
        uint32_t system_value{0};   // D3D_NAME (0 = arbitrary, 1 = SV_Position, 2 = SV_ClipDistance, ...)
        uint32_t component_type{0}; // D3D_REGISTER_COMPONENT_TYPE (1 = uint32, 2 = sint32, 3 = float32)
        uint32_t register_index{0};
        uint8_t mask{0};
        uint8_t rw_mask{0};
        uint32_t min_precision{0};
    };

    // Parses an ISG1/OSG1/PSG1 part; nullopt when the part is malformed.
    std::optional<std::vector<SignatureElement>> parseSignature(std::span<const uint8_t> part,
                                                                  std::string* error = nullptr);

    struct DxbcPart
    {
        Fourcc id{};
        uint32_t offset{};
        std::span<const uint8_t> data{};
    };

    struct DxbcContainer
    {
        std::array<uint8_t, 16> digest{};
        uint16_t version_major{};
        uint16_t version_minor{};
        std::vector<DxbcPart> parts{};

        const DxbcPart* findPart(Fourcc id) const noexcept;

        static std::optional<DxbcContainer> parse(std::span<const uint8_t> bytes, std::string* error = nullptr);
    };
} // namespace ame::shader
