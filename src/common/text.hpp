#pragma once

#include <algorithm>
#include <cctype>
#include <string_view>

namespace ame
{
    // Case-insensitive (ASCII) substring test; an empty needle matches.
    inline bool containsIcase(std::string_view hay, std::string_view needle)
    {
        const auto it = std::search(hay.begin(), hay.end(), needle.begin(), needle.end(), [](char a, char b) {
            return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
        });
        return it != hay.end();
    }
} // namespace ame
