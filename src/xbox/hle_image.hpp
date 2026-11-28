#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ame::xbox
{
    struct HleImageExport
    {
        std::string name{};    // empty for ordinal-only exports
        uint16_t ordinal{};    // 0 = assign the next free ordinal
        uint64_t target{};     // host ms_abi function the thunk jumps to
        const char* unimplemented_name{nullptr}; // non-null: thunk passes this string to `target` in RCX
        std::string forwarder{}; // non-empty ("kernelbase.RegOpenKeyExW"): export forwarder, no thunk or target
    };

    // Builds a PE32+ DLL whose export table points at small thunks that jump into host functions. ntdll maps it
    // through NtCreateSection(SEC_IMAGE) like any system DLL, so its own loader can snap imports to HLE exports.
    // The thunks embed absolute host addresses, which stay valid wherever the image lands, so it needs no relocs.
    std::vector<uint8_t> buildHleImage(std::string_view dll_name, std::vector<HleImageExport> exports,
                                         uint64_t preferred_base);
} // namespace ame::xbox
