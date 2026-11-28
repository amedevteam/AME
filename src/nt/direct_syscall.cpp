#include "nt/direct_syscall.hpp"
#include "common/log.hpp"
#include "common/types.hpp"
#include "nt/memory_space.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

namespace ame::nt
{
    namespace
    {
        // Canonical Windows x86_64 ntdll syscall stub (Build 26100):
        //   4C 8B D1              mov  r10, rcx
        //   B8 <ssn32>            mov  eax, SSN
        //   F6 04 25 08 03 FE 7F 01   test byte ptr [0x7FFE0308], 1   ; KUSER_SHARED_DATA.SystemCall
        //   75 03                 jne  +3
        //   0F 05 C3              syscall; ret
        //   CD 2E C3              int 2Eh; ret
        // We keep `mov r10, rcx; mov eax, SSN` and replace the test/branch/syscall with an absolute
        // indirect jump to the host DPC trampoline (rax already carries the SSN).
        constexpr uint8_t kStubPrefix[4] = {0x4C, 0x8B, 0xD1, 0xB8};
        constexpr uint8_t kKusdTest[8] = {0xF6, 0x04, 0x25, 0x08, 0x03, 0xFE, 0x7F, 0x01};
        constexpr uint32_t kPatchOffset = 8;   // start of the KUSER_SHARED_DATA test
        constexpr size_t kPatchSize = 14;      // FF 25 00000000 + 8-byte absolute target

        struct StubSite
        {
            uint64_t va{};
            uint32_t ssn{};
        };
    } // namespace

    DirectPatchResult patchModuleSyscallStubs(MemorySpace& mem, uint64_t base_va, const pe::Image& img,
                                                   uint64_t trampoline)
    {
        DirectPatchResult result{};
        if (base_va == 0 || trampoline == 0)
        {
            return result;
        }

        std::vector<StubSite> sites;
        for (const auto& exp : img.exports)
        {
            if (exp.rva == 0)
            {
                continue;
            }
            const bool is_nt = exp.name.starts_with("Nt");
            const bool is_zw = exp.name.starts_with("Zw");
            if (!is_nt && !is_zw)
            {
                continue;
            }
            auto off = img.rvaToFileOffset(exp.rva);
            if (!off || *off + kPatchOffset + sizeof(kKusdTest) > img.raw_bytes.size())
            {
                continue;
            }
            const uint8_t* p = img.raw_bytes.data() + *off;
            if (std::memcmp(p, kStubPrefix, sizeof(kStubPrefix)) != 0)
            {
                continue;
            }
            if (std::memcmp(p + kPatchOffset, kKusdTest, sizeof(kKusdTest)) != 0)
            {
                continue;
            }
            uint32_t ssn = 0;
            std::memcpy(&ssn, p + 4, sizeof(ssn));
            result.matched++;
            sites.push_back(StubSite{base_va + exp.rva, ssn});
        }

        if (sites.empty())
        {
            return result;
        }

        std::sort(sites.begin(), sites.end(), [](const StubSite& a, const StubSite& b) { return a.va < b.va; });
        sites.erase(std::unique(sites.begin(), sites.end(),
                                [](const StubSite& a, const StubSite& b) { return a.va == b.va; }),
                    sites.end());

        uint64_t min_va = sites.front().va;
        uint64_t max_va = sites.back().va + kPatchSize;
        uint64_t region_base = alignDown(min_va, kPageSize);
        uint64_t region_size = alignUp(max_va, kPageSize) - region_base;

        uint32_t old_protect = 0;
        const Ntstatus st = mem.protect(region_base, region_size, kPageExecuteReadWrite, old_protect);
        if (st != kStatusSuccess)
        {
            AME_LOG_ERROR("nt", "DPC: failed to make ntdll .text writable (status=0x%X, base=0x%llX size=0x%llX)",
                          static_cast<unsigned>(st), static_cast<unsigned long long>(region_base),
                          static_cast<unsigned long long>(region_size));
            return result;
        }

        uint8_t patch[kPatchSize];
        patch[0] = 0xFF; // jmp qword ptr [rip+0]
        patch[1] = 0x25;
        patch[2] = 0x00;
        patch[3] = 0x00;
        patch[4] = 0x00;
        patch[5] = 0x00;
        std::memcpy(patch + 6, &trampoline, sizeof(trampoline));

        for (const auto& site : sites)
        {
            std::memcpy(reinterpret_cast<void*>(site.va + kPatchOffset), patch, sizeof(patch));
        }

        uint32_t restored = 0;
        mem.protect(region_base, region_size, old_protect, restored);

        result.patched = sites.size();
        AME_LOG_INFO("nt", "patched %zu/%zu ntdll syscall stubs", result.patched, result.matched);
        return result;
    }
} // namespace ame::nt
