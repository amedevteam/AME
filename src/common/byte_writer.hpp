#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>
#include <type_traits>

namespace ame
{
    // Bounds-checked counterpart of ByteReader for producing binary layouts from typed structs.
    class ByteWriter
    {
      public:
        explicit ByteWriter(std::span<uint8_t> data) noexcept
            : data_(data)
        {
        }

        bool inBounds(size_t offset, size_t len) const noexcept
        {
            return offset <= data_.size() && len <= data_.size() - offset;
        }

        template <typename T>
        bool writeAt(size_t offset, const T& value) noexcept
        {
            static_assert(std::is_trivially_copyable_v<T>);
            if (!inBounds(offset, sizeof(T)))
            {
                return false;
            }
            std::memcpy(data_.data() + offset, &value, sizeof(T));
            return true;
        }

        bool writeBytes(size_t offset, std::span<const uint8_t> bytes) noexcept
        {
            if (!inBounds(offset, bytes.size()))
            {
                return false;
            }
            std::memcpy(data_.data() + offset, bytes.data(), bytes.size());
            return true;
        }

        // Writes `s` followed by a NUL terminator.
        bool writeCstr(size_t offset, std::string_view s) noexcept
        {
            if (!inBounds(offset, s.size() + 1))
            {
                return false;
            }
            std::memcpy(data_.data() + offset, s.data(), s.size());
            data_[offset + s.size()] = 0;
            return true;
        }

      private:
        std::span<uint8_t> data_;
    };

    // Copies a typed struct out to guest memory the caller sized as `capacity` bytes.
    template <typename T>
    bool copyStructOut(void* dst, size_t capacity, const T& value) noexcept
    {
        static_assert(std::is_trivially_copyable_v<T>);
        if (!dst || capacity < sizeof(T))
        {
            return false;
        }
        std::memcpy(dst, &value, sizeof(T));
        return true;
    }
} // namespace ame
