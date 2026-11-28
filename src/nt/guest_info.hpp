#pragma once

#include "nt/nt_types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <type_traits>
#include <vector>

namespace ame::nt
{
    // The single path for returning NT information structures to a guest buffer.
    //
    // `size` bytes are reported through `required` (when non-null). A buffer smaller than `min_size`
    // (the structure's fixed part) receives nothing and fails with `too_small`; the caller picks the
    // status its syscall uses (STATUS_INFO_LENGTH_MISMATCH, STATUS_BUFFER_TOO_SMALL). A buffer that holds
    // the fixed part but not the variable tail gets a truncated copy and STATUS_BUFFER_OVERFLOW.
    template <typename Len>
    Ntstatus writeGuestInfo(void* dst, uint64_t capacity, const void* src, size_t size, size_t min_size,
                              Ntstatus too_small, Len* required) noexcept
    {
        static_assert(std::is_integral_v<Len>);
        if (required)
        {
            *required = static_cast<Len>(size);
        }
        if (!dst || capacity < min_size)
        {
            return too_small;
        }
        const size_t copy = static_cast<size_t>(std::min<uint64_t>(capacity, size));
        std::memcpy(dst, src, copy);
        return copy < size ? kStatusBufferOverflow : kStatusSuccess;
    }

    // Fixed-size structure: either it fits entirely or the call fails with `too_small`.
    template <typename T, typename Len>
    Ntstatus writeGuestStruct(void* dst, uint64_t capacity, const T& value, Ntstatus too_small,
                                Len* required) noexcept
    {
        static_assert(std::is_trivially_copyable_v<T>);
        return writeGuestInfo(dst, capacity, &value, sizeof(T), sizeof(T), too_small, required);
    }

    // Builds a variable-length information structure: a fixed header `T` (of which `fixed_size` bytes are
    // emitted, i.e. offsetof the trailing ANYSIZE_ARRAY member) followed by appended payload. Offsets
    // returned by append() are relative to the start of the structure, ready for *Offset fields.
    template <typename T>
    class GuestInfoBuilder
    {
      public:
        static_assert(std::is_trivially_copyable_v<T>);

        explicit GuestInfoBuilder(size_t fixed_size = sizeof(T)) noexcept
            : fixed_size_(fixed_size)
        {
        }

        T fixed{};

        uint32_t append(const void* data, size_t size, size_t alignment = 1)
        {
            align(alignment);
            const auto offset = static_cast<uint32_t>(fixed_size_ + tail_.size());
            const auto* bytes = static_cast<const uint8_t*>(data);
            tail_.insert(tail_.end(), bytes, bytes + size);
            return offset;
        }

        uint32_t append(std::u16string_view text) { return append(text.data(), text.size() * sizeof(char16_t)); }

        void align(size_t alignment)
        {
            while ((fixed_size_ + tail_.size()) % alignment != 0)
            {
                tail_.push_back(0);
            }
        }

        size_t size() const noexcept { return fixed_size_ + tail_.size(); }

        template <typename Len>
        Ntstatus write(void* dst, uint64_t capacity, Ntstatus too_small, Len* required) const
        {
            std::vector<uint8_t> bytes(size());
            std::memcpy(bytes.data(), &fixed, fixed_size_);
            if (!tail_.empty())
            {
                std::memcpy(bytes.data() + fixed_size_, tail_.data(), tail_.size());
            }
            return writeGuestInfo(dst, capacity, bytes.data(), bytes.size(), fixed_size_, too_small, required);
        }

      private:
        size_t fixed_size_;
        std::vector<uint8_t> tail_{};
    };
} // namespace ame::nt
