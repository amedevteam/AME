#pragma once

#include "common/pe_image.hpp"

#include <cstddef>
#include <cstdint>

namespace ame::nt
{
    class MemorySpace;

    struct DirectPatchResult
    {
        size_t matched{0}; // Nt*/Zw* exports whose stub body matches the syscall pattern
        size_t patched{0}; // unique stub addresses rewritten to the DPC trampoline
    };

    // Rewrites every Windows x86_64 ntdll `Nt*`/`Zw*` syscall stub in `img` (mapped at `base_va`)
    // to jump straight into `trampoline` instead of executing a `syscall` instruction. Only stubs
    // matching the canonical `4C 8B D1 B8 <ssn> F6 04 25 08 03 FE 7F 01` prefix are touched.
    DirectPatchResult patchModuleSyscallStubs(MemorySpace& mem, uint64_t base_va, const pe::Image& img,
                                                   uint64_t trampoline);
} // namespace ame::nt
