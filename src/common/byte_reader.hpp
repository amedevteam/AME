#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>

namespace ame
{
    class ByteReader
    {
      public:
        explicit ByteReader(std::span<const uint8_t> data) noexcept
            : data_(data)
        {
        }

        size_t size() const noexcept
        {
            return data_.size();
        }

        const uint8_t* data() const noexcept
        {
            return data_.data();
        }

        bool inBounds(size_t offset, size_t len) const noexcept
        {
            return offset <= data_.size() && len <= data_.size() - offset;
        }

        template <typename T>
        std::optional<T> readAt(size_t offset) const noexcept
        {
            if (!inBounds(offset, sizeof(T)))
            {
                return std::nullopt;
            }
            T value{};
            std::memcpy(&value, data_.data() + offset, sizeof(T));
            return value;
        }

        std::optional<std::span<const uint8_t>> slice(size_t offset, size_t len) const noexcept
        {
            if (!inBounds(offset, len))
            {
                return std::nullopt;
            }
            return data_.subspan(offset, len);
        }

        std::optional<std::string_view> readCstr(size_t offset, size_t max_len = 4096) const noexcept
        {
            if (offset >= data_.size())
            {
                return std::nullopt;
            }
            const size_t limit = std::min(data_.size() - offset, max_len);
            const auto* start = reinterpret_cast<const char*>(data_.data() + offset);
            const auto* nul = static_cast<const char*>(std::memchr(start, '\0', limit));
            if (!nul)
            {
                return std::nullopt;
            }
            return std::string_view(start, static_cast<size_t>(nul - start));
        }

      private:
        std::span<const uint8_t> data_;
    };
} // namespace ame
