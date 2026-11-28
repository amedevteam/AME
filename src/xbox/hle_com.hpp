#pragma once

// HRESULTs, GUIDs and the minimal COM object model the Xbox HLE modules hand to guest code.

#include "common/log.hpp"
#include "common/types.hpp"
#include "platform/native_exec.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>

namespace ame::xbox
{
    using Hresult = int32_t;

    constexpr Hresult kHrOk = 0x00000000;
    constexpr Hresult kHrFalse = 0x00000001;
    constexpr Hresult kHrNotImpl = static_cast<Hresult>(0x80004001);
    constexpr Hresult kHrNoInterface = static_cast<Hresult>(0x80004002);
    constexpr Hresult kHrPointer = static_cast<Hresult>(0x80004003);
    constexpr Hresult kHrAbort = static_cast<Hresult>(0x80004004);
    constexpr Hresult kHrFail = static_cast<Hresult>(0x80004005);
    constexpr Hresult kHrPending = static_cast<Hresult>(0x8000000A);
    constexpr Hresult kHrInvalidArg = static_cast<Hresult>(0x80070057);
    constexpr Hresult kHrOutOfMemory = static_cast<Hresult>(0x8007000E);
    constexpr Hresult kHrHandle = static_cast<Hresult>(0x80070006);
    constexpr Hresult kHrNotSupported = static_cast<Hresult>(0x80070032);        // HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED)
    constexpr Hresult kHrNotSufficientBuffer = static_cast<Hresult>(0x8007007A); // ERROR_INSUFFICIENT_BUFFER
    constexpr Hresult kHrFileNotFound = static_cast<Hresult>(0x80070002);
    constexpr Hresult kHrNotValidState = static_cast<Hresult>(0x8007139F);
    constexpr Hresult kHrClassNotRegistered = static_cast<Hresult>(0x80040154); // REGDB_E_CLASSNOTREG
    constexpr Hresult kHrNoTaskQueue = static_cast<Hresult>(0x800701AB); // HRESULT_FROM_WIN32(ERROR_NO_TASK_QUEUE)

    constexpr bool hrFailed(Hresult hr) noexcept
    {
        return hr < 0;
    }

    // Windows GUID with the exact in-memory layout titles pass by pointer.
    struct Guid
    {
        uint32_t data1{};
        uint16_t data2{};
        uint16_t data3{};
        uint8_t data4[8]{};

        friend bool operator==(const Guid& a, const Guid& b) noexcept
        {
            return std::memcmp(&a, &b, sizeof(Guid)) == 0;
        }
    };
    static_assert(sizeof(Guid) == 16);

    std::string formatGuid(const Guid& g);

    // Debug log (-v) of an HLE call, printed only when the outcome for (api, key) differs from the last one logged,
    // so per-frame polling shows up once per change instead of every frame.
    bool hleTraceChanged(const char* api, uint64_t key, uint64_t outcome) noexcept;
#define AME_HLE_TRACE(api, key, outcome, ...)                                                                          \
    do                                                                                                                 \
    {                                                                                                                  \
        if (::ame::log::minLevel() <= ::ame::log::Level::debug &&                                                     \
            ::ame::xbox::hleTraceChanged(api, static_cast<uint64_t>(key), static_cast<uint64_t>(outcome)))           \
        {                                                                                                              \
            AME_LOG_DEBUG("hle", __VA_ARGS__);                                                                         \
        }                                                                                                              \
    } while (0)

    template <typename Fn>
    uint64_t fnAddr(Fn* fn) noexcept
    {
        return reinterpret_cast<uint64_t>(fn);
    }

    // Guest code calls HLE functions on threads whose syscall-user-dispatch selector is BLOCK, so any host
    // syscall inside them (mmap, futex, stderr) would be trapped as a stray guest syscall. Every address handed
    // to guest code (export thunks, method tables, callbacks) goes through this wrapper, which switches the
    // thread to host mode for the duration of the call.
    template <auto Fn>
    struct hle_entry;

    template <typename R, typename... A, R(AME_WINABI* Fn)(A...)>
    struct hle_entry<Fn>
    {
        static R AME_WINABI call(A... args)
        {
            platform::SudAllowScope host{};
            return Fn(args...);
        }
    };

    template <auto Fn>
    uint64_t entryAddr() noexcept
    {
        return fnAddr(&hle_entry<Fn>::call);
    }

    template <auto Fn>
    auto entryFn() noexcept
    {
        return &hle_entry<Fn>::call;
    }

    // Calls back into guest code (title callbacks, providers, hooks) with syscall interception re-armed.
    template <typename Fn, typename... A>
    auto callGuest(Fn fn, A... args)
    {
        platform::GuestExecScope guest{};
        return fn(args...);
    }

    // A COM-style object as guest code calls it: the first word points at the method table.
    struct HleObject
    {
        const uint64_t* vtable{};
        const char* area{};
    };

    // IUnknown for process-lifetime singletons: reference counting is a no-op and every interface is the object.
    Hresult AME_WINABI hleQueryInterfaceSelf(HleObject* self, const Guid* iid, void** out);
    uint32_t AME_WINABI hleStaticAddRef(HleObject* self);
    uint32_t AME_WINABI hleStaticRelease(HleObject* self);

    // A method slot nobody has needed yet. Wrong for slots that return bool or a value, which is why
    // implemented tables fill every slot whose signature they know.
    template <size_t Slot>
    Hresult AME_WINABI hleMissingSlot(HleObject* self)
    {
        AME_LOG_WARN("xbox", "HLE method not implemented: %s slot 0x%zX", self && self->area ? self->area : "?",
                     Slot * 8);
        return kHrNotImpl;
    }

    // Method table with IUnknown in slots 0..2 and logging stubs everywhere else.
    template <size_t N>
    std::array<uint64_t, N> makeVtable()
    {
        std::array<uint64_t, N> table{};
        [&]<size_t... I>(std::index_sequence<I...>) {
            ((table[I] = entryAddr<&hleMissingSlot<I>>()), ...);
        }(std::make_index_sequence<N>{});
        table[0] = entryAddr<&hleQueryInterfaceSelf>();
        if constexpr (N > 2)
        {
            table[1] = entryAddr<&hleStaticAddRef>();
            table[2] = entryAddr<&hleStaticRelease>();
        }
        return table;
    }

    // The runtime's string-getter convention: copy `text` + NUL into a `size`-byte buffer and report bytes used.
    Hresult copyStringOut(std::string_view text, size_t size, char* buffer, size_t* used) noexcept;
} // namespace ame::xbox
