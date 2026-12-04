// Native guest execution: GS TEB/PEB, patched syscall stubs, Win64 ABI trampolines, KUSER_SHARED_DATA, file
// and section syscalls, cross-thread events, host VM views and memory accounting.

#include "check.hpp"
#include "common/mem_stats.hpp"
#include "common/pe_image.hpp"
#include "common/types.hpp"
#include "nt/kusd.hpp"
#include "nt/memory_space.hpp"
#include "nt/nt_types.hpp"
#include "nt/runtime.hpp"
#include "nt/syscall_dispatcher.hpp"
#include "platform/host_vm.hpp"
#include "platform/native_exec.hpp"
#include "xbox/hle_registry.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#endif

namespace
{
    struct CodeBuf
    {
        std::vector<uint8_t> bytes{};

        size_t size() const noexcept { return bytes.size(); }

        void align16()
        {
            while ((bytes.size() & 0xFu) != 0)
            {
                bytes.push_back(0x90);
            }
        }

        void emit(std::initializer_list<uint8_t> list) { bytes.insert(bytes.end(), list.begin(), list.end()); }

        void emit32(uint32_t v)
        {
            uint8_t tmp[4];
            std::memcpy(tmp, &v, sizeof(tmp));
            bytes.insert(bytes.end(), tmp, tmp + 4);
        }

        // Emits Windows x86_64 ntdll syscall stub:
        //   4C 8B D1           mov r10, rcx
        //   B8 <ssn:u32>       mov eax, ssn
        //   0F 05              syscall
        //   C3                 ret
        size_t emitNtdllSyscallStub(uint32_t ssn)
        {
            align16();
            const size_t offset = bytes.size();
            emit({0x4C, 0x8B, 0xD1, 0xB8});
            emit32(ssn);
            emit({0x0F, 0x05, 0xC3});
            return offset;
        }

        // Emits:
        //   mov rax, qword ptr gs:[0x30]
        //   mov rdx, qword ptr gs:[0x60]
        //   mov qword ptr [rcx], rax
        //   mov qword ptr [rcx + 8], rdx
        //   ret
        size_t emitReadTebPeb()
        {
            align16();
            const size_t offset = bytes.size();
            emit({0x65, 0x48, 0x8B, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00});
            emit({0x65, 0x48, 0x8B, 0x14, 0x25, 0x60, 0x00, 0x00, 0x00});
            emit({0x48, 0x89, 0x01});
            emit({0x48, 0x89, 0x51, 0x08});
            emit({0xC3});
            return offset;
        }

        // Emits a Windows x64 ABI 6-argument trampoline with 16-byte stack alignment + 32-byte shadow space:
        //   struct Win64Call6Args { uint64_t target, a0, a1, a2, a3, a4, a5; };
        //   uint64_t AME_WINABI call6(const Win64Call6Args* args);
        size_t emitWin64Call6Trampoline()
        {
            align16();
            const size_t offset = bytes.size();
            // Entry rsp % 16 == 8; sub rsp, 0x38 => rsp % 16 == 0, [rsp+0..0x1F]=shadow, [rsp+0x20]=a4, [rsp+0x28]=a5.
            emit({0x48, 0x83, 0xEC, 0x38});       // sub rsp, 0x38
            emit({0x48, 0x8B, 0x01});             // mov rax, [rcx]
            emit({0x49, 0x89, 0xCB});             // mov r11, rcx
            emit({0x49, 0x8B, 0x4B, 0x08});       // mov rcx, [r11 + 0x08]
            emit({0x49, 0x8B, 0x53, 0x10});       // mov rdx, [r11 + 0x10]
            emit({0x4D, 0x8B, 0x43, 0x18});       // mov r8,  [r11 + 0x18]
            emit({0x4D, 0x8B, 0x4B, 0x20});       // mov r9,  [r11 + 0x20]
            emit({0x4D, 0x8B, 0x53, 0x28});       // mov r10, [r11 + 0x28]
            emit({0x4C, 0x89, 0x54, 0x24, 0x20}); // mov [rsp + 0x20], r10
            emit({0x4D, 0x8B, 0x53, 0x30});       // mov r10, [r11 + 0x30]
            emit({0x4C, 0x89, 0x54, 0x24, 0x28}); // mov [rsp + 0x28], r10
            emit({0xFF, 0xD0});                   // call rax
            emit({0x48, 0x83, 0xC4, 0x38});       // add rsp, 0x38
            emit({0xC3});                         // ret
            return offset;
        }

        // Emits a Windows x64 ABI 12-argument trampoline (for NtCreateFile/NtReadFile/NtMapViewOfSection etc.):
        //   struct Win64Call12Args { uint64_t target; uint64_t a[12]; };
        size_t emitWin64Call12Trampoline()
        {
            align16();
            const size_t offset = bytes.size();
            // Entry rsp % 16 == 8; sub rsp, 0x68 => rsp % 16 == 0, [rsp+0..0x1F]=shadow, [rsp+0x20..0x58]=a[4..11].
            emit({0x48, 0x83, 0xEC, 0x68}); // sub rsp, 0x68
            emit({0x48, 0x8B, 0x01});       // mov rax, [rcx]
            emit({0x49, 0x89, 0xCB});       // mov r11, rcx
            emit({0x49, 0x8B, 0x4B, 0x08}); // mov rcx, [r11 + 0x08]
            emit({0x49, 0x8B, 0x53, 0x10}); // mov rdx, [r11 + 0x10]
            emit({0x4D, 0x8B, 0x43, 0x18}); // mov r8,  [r11 + 0x18]
            emit({0x4D, 0x8B, 0x4B, 0x20}); // mov r9,  [r11 + 0x20]
            for (uint8_t i = 4; i < 12; ++i)
            {
                const uint8_t src_off = static_cast<uint8_t>((i + 1) * 8);
                const uint8_t dst_off = static_cast<uint8_t>(0x20 + (i - 4) * 8);
                emit({0x4D, 0x8B, 0x53, src_off});       // mov r10, [r11 + src_off]
                emit({0x4C, 0x89, 0x54, 0x24, dst_off}); // mov [rsp + dst_off], r10
            }
            emit({0xFF, 0xD0});             // call rax
            emit({0x48, 0x83, 0xC4, 0x68}); // add rsp, 0x68
            emit({0xC3});                   // ret
            return offset;
        }

        // Emits guest memory write/read helper:
        //   uint64_t AME_WINABI write_and_read_u64(uint64_t* dst /*rcx*/, uint64_t value /*rdx*/)
        size_t emitWriteAndReadU64()
        {
            align16();
            const size_t offset = bytes.size();
            emit({0x48, 0x89, 0x11}); // mov [rcx], rdx
            emit({0x48, 0x8B, 0x01}); // mov rax, [rcx]
            emit({0xC3});             // ret
            return offset;
        }

        // Emits guest x86_64 reader for KUSER_SHARED_DATA fields:
        //   void AME_WINABI read_kusd(uint64_t kusd_base /*rcx*/, uint64_t* out /*rdx*/):
        //     out[0] = *(u32*)(rcx + 0x26C)  NtMajorVersion
        //     out[1] = *(u32*)(rcx + 0x260)  NtBuildNumber
        //     out[2] = *(u64*)(rcx + 0x300)  QpcFrequency
        //     out[3] = *(u64*)(rcx + 0x014)  SystemTime (LowPart + High1Time)
        //     out[4] = *(u64*)(rcx + 0x008)  InterruptTime (LowPart + High1Time)
        size_t emitReadKusdFields()
        {
            align16();
            const size_t offset = bytes.size();
            emit({0x8B, 0x81, 0x6C, 0x02, 0x00, 0x00});       // mov eax, [rcx + 0x26C]
            emit({0x48, 0x89, 0x02});                         // mov [rdx + 0x00], rax
            emit({0x8B, 0x81, 0x60, 0x02, 0x00, 0x00});       // mov eax, [rcx + 0x260]
            emit({0x48, 0x89, 0x42, 0x08});                   // mov [rdx + 0x08], rax
            emit({0x48, 0x8B, 0x81, 0x00, 0x03, 0x00, 0x00}); // mov rax, [rcx + 0x300]
            emit({0x48, 0x89, 0x42, 0x10});                   // mov [rdx + 0x10], rax
            emit({0x48, 0x8B, 0x41, 0x14});                   // mov rax, [rcx + 0x014]
            emit({0x48, 0x89, 0x42, 0x18});                   // mov [rdx + 0x18], rax
            emit({0x48, 0x8B, 0x41, 0x08});                   // mov rax, [rcx + 0x008]
            emit({0x48, 0x89, 0x42, 0x20});                   // mov [rdx + 0x20], rax
            emit({0xC3});                                     // ret
            return offset;
        }
    };

    struct Win64Call6Args
    {
        uint64_t target{};
        uint64_t a0{};
        uint64_t a1{};
        uint64_t a2{};
        uint64_t a3{};
        uint64_t a4{};
        uint64_t a5{};
    };

    struct Win64Call12Args
    {
        uint64_t target{};
        uint64_t a[12]{};
    };

    struct SyntheticStubExport
    {
        std::string_view name{};
        uint32_t ssn{};
    };

    template <typename T>
    void writeLe(std::vector<uint8_t>& buf, size_t offset, T value)
    {
        std::memcpy(buf.data() + offset, &value, sizeof(T));
    }

    // Builds a valid minimal PE32+ image in memory with DOS header, PE32+ optional header,
    // a single .text section containing ntdll-style syscall stubs, and an export table.
    std::vector<uint8_t> buildSyntheticPe32plus(std::span<const SyntheticStubExport> exports)
    {
        constexpr uint32_t kPeOffset = 0x80;
        constexpr uint32_t kCoffOffset = kPeOffset + 4;
        constexpr uint32_t kOptOffset = kCoffOffset + 20;
        constexpr uint16_t kOptSize = 240; // PE32+ optional header with 16 data directories
        constexpr uint32_t kSectionTableOffset = kOptOffset + kOptSize;
        constexpr uint32_t kHeadersSize = 0x200;
        constexpr uint32_t kTextRva = 0x1000;
        constexpr uint32_t kTextRawOffset = kHeadersSize;
        constexpr uint32_t kTextSize = 0x2000;
        constexpr uint32_t kExportDirOffsetInText = 0x800;
        constexpr uint32_t kExportDirRva = kTextRva + kExportDirOffsetInText;

        std::vector<uint8_t> img(kTextRawOffset + kTextSize, 0);

        // DOS header
        writeLe<uint16_t>(img, 0x00, 0x5A4D); // "MZ"
        writeLe<uint32_t>(img, 0x3C, kPeOffset);

        // PE signature
        writeLe<uint32_t>(img, kPeOffset, 0x00004550); // "PE\0\0"

        // COFF header
        writeLe<uint16_t>(img, kCoffOffset + 0, 0x8664); // IMAGE_FILE_MACHINE_AMD64
        writeLe<uint16_t>(img, kCoffOffset + 2, 1);      // NumberOfSections = 1 (.text)
        writeLe<uint16_t>(img, kCoffOffset + 16, kOptSize);
        writeLe<uint16_t>(img, kCoffOffset + 18, 0x2022); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE | DLL

        // Optional header (PE32+)
        writeLe<uint16_t>(img, kOptOffset + 0, 0x020B); // PE32+ magic
        writeLe<uint32_t>(img, kOptOffset + 16, kTextRva);
        writeLe<uint64_t>(img, kOptOffset + 24, 0x0000000180000000ULL);
        writeLe<uint32_t>(img, kOptOffset + 32, 0x1000); // SectionAlignment
        writeLe<uint32_t>(img, kOptOffset + 36, 0x200);  // FileAlignment
        writeLe<uint32_t>(img, kOptOffset + 56, kTextRva + kTextSize);
        writeLe<uint32_t>(img, kOptOffset + 60, kHeadersSize);
        writeLe<uint16_t>(img, kOptOffset + 68, 3);      // Subsystem: Windows CUI
        writeLe<uint16_t>(img, kOptOffset + 70, 0x0160); // DllCharacteristics
        writeLe<uint64_t>(img, kOptOffset + 72, 0x100000);
        writeLe<uint64_t>(img, kOptOffset + 80, 0x1000);
        writeLe<uint64_t>(img, kOptOffset + 88, 0x100000);
        writeLe<uint64_t>(img, kOptOffset + 96, 0x1000);
        writeLe<uint32_t>(img, kOptOffset + 108, 16); // NumberOfRvaAndSizes

        // Section header: .text
        static constexpr char kTextName[8] = {'.', 't', 'e', 'x', 't', '\0', '\0', '\0'};
        std::memcpy(img.data() + kSectionTableOffset, kTextName, 8);
        writeLe<uint32_t>(img, kSectionTableOffset + 8, kTextSize);       // VirtualSize
        writeLe<uint32_t>(img, kSectionTableOffset + 12, kTextRva);       // VirtualAddress
        writeLe<uint32_t>(img, kSectionTableOffset + 16, kTextSize);      // SizeOfRawData
        writeLe<uint32_t>(img, kSectionTableOffset + 20, kTextRawOffset); // PointerToRawData
        writeLe<uint32_t>(img, kSectionTableOffset + 36, 0x60000020);     // CODE | EXECUTE | READ

        // Emit syscall stubs at start of .text (RVA 0x1000 + i * 16)
        const uint32_t count = static_cast<uint32_t>(exports.size());
        for (uint32_t i = 0; i < count; ++i)
        {
            const size_t stub_file_off = kTextRawOffset + static_cast<size_t>(i) * 16;
            img[stub_file_off + 0] = 0x4C; // mov r10, rcx
            img[stub_file_off + 1] = 0x8B;
            img[stub_file_off + 2] = 0xD1;
            img[stub_file_off + 3] = 0xB8; // mov eax, <ssn>
            writeLe<uint32_t>(img, stub_file_off + 4, exports[i].ssn);
            img[stub_file_off + 8] = 0x0F; // syscall
            img[stub_file_off + 9] = 0x05;
            img[stub_file_off + 10] = 0xC3; // ret
        }

        // Export directory at .text + 0x800 (RVA 0x1800)
        const size_t exp_file_off = kTextRawOffset + kExportDirOffsetInText;
        const uint32_t funcs_rva = kExportDirRva + 0x40;
        const uint32_t names_rva = funcs_rva + count * 4;
        const uint32_t ords_rva = names_rva + count * 4;
        uint32_t str_cursor_rva = ords_rva + count * 2;

        auto write_cstr_at_rva = [&](std::string_view s) -> uint32_t {
            const uint32_t rva = str_cursor_rva;
            const size_t file_off = kTextRawOffset + (rva - kTextRva);
            std::memcpy(img.data() + file_off, s.data(), s.size());
            img[file_off + s.size()] = '\0';
            str_cursor_rva += static_cast<uint32_t>(s.size() + 1);
            return rva;
        };

        const uint32_t dll_name_rva = write_cstr_at_rva("ntdll.dll");

        writeLe<uint32_t>(img, exp_file_off + 12, dll_name_rva); // Name
        writeLe<uint32_t>(img, exp_file_off + 16, 1);            // Base (ordinal base)
        writeLe<uint32_t>(img, exp_file_off + 20, count);        // NumberOfFunctions
        writeLe<uint32_t>(img, exp_file_off + 24, count);        // NumberOfNames
        writeLe<uint32_t>(img, exp_file_off + 28, funcs_rva);    // AddressOfFunctions
        writeLe<uint32_t>(img, exp_file_off + 32, names_rva);    // AddressOfNames
        writeLe<uint32_t>(img, exp_file_off + 36, ords_rva);     // AddressOfNameOrdinals

        for (uint32_t i = 0; i < count; ++i)
        {
            const uint32_t stub_rva = kTextRva + i * 16;
            const uint32_t name_rva = write_cstr_at_rva(exports[i].name);
            writeLe<uint32_t>(img, kTextRawOffset + (funcs_rva - kTextRva) + static_cast<size_t>(i) * 4, stub_rva);
            writeLe<uint32_t>(img, kTextRawOffset + (names_rva - kTextRva) + static_cast<size_t>(i) * 4, name_rva);
            writeLe<uint16_t>(img, kTextRawOffset + (ords_rva - kTextRva) + static_cast<size_t>(i) * 2,
                               static_cast<uint16_t>(i));
        }

        const uint32_t export_dir_size = str_cursor_rva - kExportDirRva;
        writeLe<uint32_t>(img, kOptOffset + 112, kExportDirRva);
        writeLe<uint32_t>(img, kOptOffset + 116, export_dir_size);

        return img;
    }

    // Custom 6-argument syscall handler state
    std::array<uint64_t, 6> g_echo_syscall_args{};
    uint32_t g_echo_syscall_calls = 0;

    ame::nt::Ntstatus sysCustomEcho6(ame::nt::WindowsRuntime&, ame::platform::SyscallFrame& f)
    {
        for (size_t i = 0; i < 6; ++i)
        {
            g_echo_syscall_args[i] = f.arg(i);
        }
        ++g_echo_syscall_calls;
        return ame::nt::kStatusSuccess;
    }

    // Custom 6-argument AME_WINABI function state
    std::array<uint64_t, 6> g_winabi_args{};

    uint64_t AME_WINABI testWinabi6args(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5)
    {
        g_winabi_args = {a0, a1, a2, a3, a4, a5};
        return (a0 ^ a1) + (a2 ^ a3) + (a4 ^ a5);
    }

    std::u16string asciiToU16(std::string_view s)
    {
        std::u16string out;
        out.reserve(s.size());
        for (char c : s)
        {
            out.push_back(static_cast<char16_t>(static_cast<unsigned char>(c)));
        }
        return out;
    }

    // Test 1
    bool testTebPebGsSegment(ame::nt::WindowsRuntime& rt, uint64_t guest_read_teb_peb_va)
    {
        uint64_t out_ptrs[2] = {0, 0};
        const uint64_t ret = rt.executeEntry(guest_read_teb_peb_va, reinterpret_cast<uint64_t>(out_ptrs));

        const uint64_t expected_teb = reinterpret_cast<uint64_t>(&rt.mainTeb());
        const uint64_t expected_peb = reinterpret_cast<uint64_t>(&rt.peb());

        REQUIRE(ret == expected_teb);
        REQUIRE(out_ptrs[0] == expected_teb);
        REQUIRE(out_ptrs[1] == expected_peb);
#if defined(__linux__)
        REQUIRE(ame::platform::readGuestGsBase() == &rt.mainTeb());
#endif
        std::printf("[PASS] test_teb_peb_gs_segment (TEB=0x%016" PRIX64 ", PEB=0x%016" PRIX64 ")\n", out_ptrs[0],
                    out_ptrs[1]);
        return true;
    }

    // Test 2
    bool testNativeWindowsSyscalls(ame::nt::WindowsRuntime& rt, uint64_t trampoline_va, uint64_t write_read_va,
                                      uint64_t stub_qpc_va, uint64_t stub_alloc_va, uint64_t stub_protect_va,
                                      uint64_t stub_query_va, uint64_t stub_free_va, uint64_t stub_echo6_va)
    {
#if !defined(__linux__)
        std::printf("[SKIP] test_native_windows_syscalls (Linux PR_SET_SYSCALL_USER_DISPATCH only)\n");
        return true;
#else
        static constexpr SyntheticStubExport kNtdllExports[] = {
            {"NtAllocateVirtualMemory", 0x18},
            {"NtFreeVirtualMemory", 0x1E},
            {"NtQueryVirtualMemory", 0x23},
            {"NtQueryPerformanceCounter", 0x31},
            {"NtProtectVirtualMemory", 0x50},
        };
        auto synth_ntdll_bytes = buildSyntheticPe32plus(kNtdllExports);
        std::string pe_err;
        auto synth_ntdll = ame::pe::Image::parse(synth_ntdll_bytes, &pe_err);
        REQUIRE(synth_ntdll.has_value());
        REQUIRE(rt.syscalls().registerFromNtdll(*synth_ntdll) == 5);

        // Bind custom 6-argument echo syscall at SSN 0x777.
        rt.syscalls().bindSsn(0x777, "NtEcho6Args", &sysCustomEcho6);

        // 1) NtQueryPerformanceCounter (direct stub invocation)
        int64_t counter = 0;
        int64_t freq = 0;
        const auto qpc_status = static_cast<ame::nt::Ntstatus>(rt.executeEntry(
            stub_qpc_va, reinterpret_cast<uint64_t>(&counter), reinterpret_cast<uint64_t>(&freq)));
        REQUIRE(qpc_status == ame::nt::kStatusSuccess);
        REQUIRE(counter > 0);
        REQUIRE(freq == 10'000'000);

        // 2) Virtual memory syscall lifecycle: Allocate -> Write pattern -> Query -> Protect -> Free
        uint64_t vm_base = 0;
        uint64_t vm_size = 0x2000;
        Win64Call6Args alloc_call{
            stub_alloc_va,
            ~0ULL, // NtCurrentProcess()
            reinterpret_cast<uint64_t>(&vm_base),
            0,
            reinterpret_cast<uint64_t>(&vm_size),
            ame::nt::kMemReserve | ame::nt::kMemCommit,
            ame::nt::kPageReadWrite,
        };
        const auto alloc_st = static_cast<ame::nt::Ntstatus>(
            rt.executeEntry(trampoline_va, reinterpret_cast<uint64_t>(&alloc_call)));
        REQUIRE(alloc_st == ame::nt::kStatusSuccess);
        REQUIRE(vm_base != 0);
        REQUIRE(vm_size >= 0x2000);

        // Write pattern to guest-allocated memory from guest x86_64 code
        constexpr uint64_t kPattern = 0xDEADBEEFCAFEBABEULL;
        const uint64_t readback = rt.executeEntry(write_read_va, vm_base, kPattern);
        REQUIRE(readback == kPattern);
        REQUIRE(*reinterpret_cast<const uint64_t*>(vm_base) == kPattern);

        // NtQueryVirtualMemory
        ame::nt::MemoryBasicInformation mbi{};
        uint64_t ret_len = 0;
        Win64Call6Args query_call{
            stub_query_va,
            ~0ULL,
            vm_base,
            0, // MemoryBasicInformation
            reinterpret_cast<uint64_t>(&mbi),
            sizeof(mbi),
            reinterpret_cast<uint64_t>(&ret_len),
        };
        const auto query_st = static_cast<ame::nt::Ntstatus>(
            rt.executeEntry(trampoline_va, reinterpret_cast<uint64_t>(&query_call)));
        REQUIRE(query_st == ame::nt::kStatusSuccess);
        REQUIRE(ret_len == sizeof(mbi));
        REQUIRE(mbi.allocation_base == vm_base);
        REQUIRE(mbi.state == ame::nt::kMemCommit);
        REQUIRE(mbi.protect == ame::nt::kPageReadWrite);

        // NtProtectVirtualMemory -> PAGE_READONLY
        uint64_t prot_base = vm_base;
        uint64_t prot_size = 0x1000;
        uint32_t old_prot = 0;
        Win64Call6Args prot_call{
            stub_protect_va,
            ~0ULL,
            reinterpret_cast<uint64_t>(&prot_base),
            reinterpret_cast<uint64_t>(&prot_size),
            ame::nt::kPageReadOnly,
            reinterpret_cast<uint64_t>(&old_prot),
            0,
        };
        const auto prot_st = static_cast<ame::nt::Ntstatus>(
            rt.executeEntry(trampoline_va, reinterpret_cast<uint64_t>(&prot_call)));
        REQUIRE(prot_st == ame::nt::kStatusSuccess);
        REQUIRE(old_prot == ame::nt::kPageReadWrite);
        REQUIRE(*reinterpret_cast<const uint64_t*>(vm_base) == kPattern);

        // Verify query now reports PAGE_READONLY
        mbi = {};
        const auto query2_st = static_cast<ame::nt::Ntstatus>(
            rt.executeEntry(trampoline_va, reinterpret_cast<uint64_t>(&query_call)));
        REQUIRE(query2_st == ame::nt::kStatusSuccess);
        REQUIRE(mbi.protect == ame::nt::kPageReadOnly);

        // NtFreeVirtualMemory(MEM_RELEASE)
        uint64_t free_base = vm_base;
        uint64_t free_size = 0;
        Win64Call6Args free_call{
            stub_free_va,
            ~0ULL,
            reinterpret_cast<uint64_t>(&free_base),
            reinterpret_cast<uint64_t>(&free_size),
            ame::nt::kMemRelease,
            0,
            0,
        };
        const auto free_st = static_cast<ame::nt::Ntstatus>(
            rt.executeEntry(trampoline_va, reinterpret_cast<uint64_t>(&free_call)));
        REQUIRE(free_st == ame::nt::kStatusSuccess);

        // 3) Custom 6-argument syscall verifying R10, RDX, R8, R9, [rsp+0x28], [rsp+0x30]
        g_echo_syscall_args = {};
        g_echo_syscall_calls = 0;
        constexpr std::array<uint64_t, 6> kExpectedArgs = {
            0x1111222233334444ULL, 0x5555666677778888ULL, 0x9999AAAABBBBCCCCULL,
            0xDDDDEEEEFFFF0001ULL, 0x13579BDF2468ACE0ULL, 0xFEDCBA9876543210ULL,
        };
        Win64Call6Args echo_call{
            stub_echo6_va,    kExpectedArgs[0], kExpectedArgs[1], kExpectedArgs[2],
            kExpectedArgs[3], kExpectedArgs[4], kExpectedArgs[5],
        };
        const auto echo_st = static_cast<ame::nt::Ntstatus>(
            rt.executeEntry(trampoline_va, reinterpret_cast<uint64_t>(&echo_call)));
        REQUIRE(echo_st == ame::nt::kStatusSuccess);
        REQUIRE(g_echo_syscall_calls == 1);
        for (size_t i = 0; i < 6; ++i)
        {
            REQUIRE(g_echo_syscall_args[i] == kExpectedArgs[i]);
        }

        // 4) Regular host Linux syscalls outside GuestExecScope continue working seamlessly
        struct timespec ts{};
        REQUIRE(::clock_gettime(CLOCK_MONOTONIC, &ts) == 0);
        void* host_map = ::mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(host_map != MAP_FAILED);
        std::memset(host_map, 0x5A, 4096);
        REQUIRE(::munmap(host_map, 4096) == 0);
        REQUIRE(std::fprintf(stdout,
                           "[PASS] test_native_windows_syscalls (QPC=%" PRId64 ", freq=%" PRId64
                           ", host syscalls OK)\n",
                           counter, freq) > 0);
        return true;
#endif
    }

    // Test 3
    bool testWinabiHleRoundtrip(ame::nt::WindowsRuntime& rt, uint64_t trampoline_va)
    {
        // 1) Custom 6-argument AME_WINABI C++ function invoked from guest x86_64 code
        g_winabi_args = {};
        constexpr std::array<uint64_t, 6> kArgs = {
            0x0123456789ABCDEFULL, 0xF0E1D2C3B4A59687ULL, 0xAAAABBBBCCCCDDDDULL,
            0x1122334455667788ULL, 0xCAFEBABE00001234ULL, 0x00005678DEADBEEFULL,
        };
        Win64Call6Args call6{
            reinterpret_cast<uint64_t>(&testWinabi6args),
            kArgs[0],
            kArgs[1],
            kArgs[2],
            kArgs[3],
            kArgs[4],
            kArgs[5],
        };
        const uint64_t ret = rt.executeEntry(trampoline_va, reinterpret_cast<uint64_t>(&call6));
        const uint64_t expected_ret = (kArgs[0] ^ kArgs[1]) + (kArgs[2] ^ kArgs[3]) + (kArgs[4] ^ kArgs[5]);
        REQUIRE(ret == expected_ret);
        for (size_t i = 0; i < 6; ++i)
        {
            REQUIRE(g_winabi_args[i] == kArgs[i]);
        }

        // 2) Built-in Xbox HLE exports from HleRegistry (XSystemGetDeviceType, XMemAlloc, XMemFree)
        ame::xbox::HleRegistry registry{};
        ame::pe::ImportSymbol sym_dev{};
        sym_dev.name = "XSystemGetDeviceType";
        const uint64_t xsys_dev_va = registry.resolve("xgameruntime.dll", sym_dev);
        REQUIRE(xsys_dev_va != 0);

        ame::pe::ImportSymbol sym_alloc{};
        sym_alloc.name = "XMemAlloc";
        const uint64_t xmem_alloc_va = registry.resolve("xmem.dll", sym_alloc);
        REQUIRE(xmem_alloc_va != 0);

        ame::pe::ImportSymbol sym_free{};
        sym_free.name = "XMemFree";
        const uint64_t xmem_free_va = registry.resolve("xmem.dll", sym_free);
        REQUIRE(xmem_free_va != 0);

        Win64Call6Args dev_call{xsys_dev_va, 0, 0, 0, 0, 0, 0};
        const uint64_t dev_type = rt.executeEntry(trampoline_va, reinterpret_cast<uint64_t>(&dev_call));
        REQUIRE(dev_type == 6); // XSystemDeviceType::XboxScarlettLockhart (default Series S profile)

        // Pre-warm host allocator tcache chunk so std::calloc/free inside GuestExecScope stays in userspace.
        void* warm = std::calloc(1, 256);
        REQUIRE(warm != nullptr);
        std::free(warm);

        Win64Call6Args xalloc_call{xmem_alloc_va, 256, 0, 0, 0, 0, 0};
        const uint64_t mem_ptr = rt.executeEntry(trampoline_va, reinterpret_cast<uint64_t>(&xalloc_call));
        REQUIRE(mem_ptr != 0);

        auto* bytes = reinterpret_cast<uint8_t*>(mem_ptr);
        for (size_t i = 0; i < 256; ++i)
        {
            REQUIRE(bytes[i] == 0);
        }
        bytes[0] = 0xAB;
        bytes[255] = 0xCD;

        Win64Call6Args xfree_call{xmem_free_va, mem_ptr, 0, 0, 0, 0, 0};
        (void)rt.executeEntry(trampoline_va, reinterpret_cast<uint64_t>(&xfree_call));

        std::printf("[PASS] test_winabi_hle_roundtrip (6-arg ABI, XSystemGetDeviceType=%" PRIu64
                    ", XMemAlloc/XMemFree OK)\n",
                    dev_type);
        return true;
    }

    // Test 4
    bool testSyntheticPe32plusParserAndNtdllSsn(ame::nt::WindowsRuntime& rt)
    {
        static constexpr SyntheticStubExport kTestExports[] = {
            {"NtTest", 0x42},
        };
        auto pe_bytes = buildSyntheticPe32plus(kTestExports);

        std::string err;
        auto img = ame::pe::Image::parse(pe_bytes, &err);
        REQUIRE(img.has_value());
        REQUIRE(img->machine == 0x8664);
        REQUIRE(img->sections.size() == 1);
        REQUIRE(img->sections[0].name == ".text");
        REQUIRE(img->exports.size() == 1);

        auto exp = img->findExport("NtTest");
        REQUIRE(exp.has_value());
        REQUIRE((*exp)->rva == 0x1000);

        auto stub_off = img->rvaToFileOffset((*exp)->rva);
        REQUIRE(stub_off.has_value());
        static constexpr uint8_t kExpectedStub[11] = {0x4C, 0x8B, 0xD1, 0xB8, 0x42, 0x00, 0x00, 0x00, 0x0F, 0x05, 0xC3};
        REQUIRE(*stub_off + sizeof(kExpectedStub) <= img->raw_bytes.size());
        REQUIRE(std::memcmp(img->raw_bytes.data() + *stub_off, kExpectedStub, sizeof(kExpectedStub)) == 0);

        ame::nt::SyscallDispatcher disp{};
        REQUIRE(disp.registerFromNtdll(*img) == 1);

        static constexpr SyntheticStubExport kCloseExport[] = {
            {"NtClose", 0x42},
        };
        auto close_pe_bytes = buildSyntheticPe32plus(kCloseExport);
        auto close_img = ame::pe::Image::parse(close_pe_bytes, &err);
        REQUIRE(close_img.has_value());

        ame::nt::SyscallDispatcher disp_close{};
        REQUIRE(disp_close.registerFromNtdll(*close_img) == 1);

        ame::platform::SyscallFrame frame{};
        frame.rax = 0x42;
        REQUIRE(disp_close.dispatch(rt, frame) == ame::nt::kStatusSuccess);

        frame.rax = 0x43;
        REQUIRE(disp_close.dispatch(rt, frame) == ame::nt::kStatusNotImplemented);

        std::printf("[PASS] test_synthetic_pe32plus_parser_and_ntdll_ssn (NtTest SSN=0x42 discovered)\n");
        return true;
    }

    // Test 5
    bool testKusdAt7ffe0000(ame::nt::WindowsRuntime& rt, uint64_t read_kusd_va)
    {
        const uint64_t kusd_addr = rt.sharedData().mappedAddress();
        REQUIRE(kusd_addr != 0);
        if (rt.sharedData().isAtCanonicalAddress())
        {
            REQUIRE(kusd_addr == ame::nt::Kusd::kCanonicalAddress);
        }

        uint64_t fields[5] = {};
        (void)rt.executeEntry(read_kusd_va, kusd_addr, reinterpret_cast<uint64_t>(fields));

        const uint64_t nt_major = fields[0];
        const uint64_t nt_build = fields[1];
        const uint64_t qpc_freq = fields[2];
        const uint64_t system_time = fields[3];
        const uint64_t interrupt_time = fields[4];

        REQUIRE(nt_major == 10);
        REQUIRE(nt_build == 26100);
        REQUIRE(qpc_freq == 10'000'000);
        REQUIRE(system_time != 0);
        REQUIRE(interrupt_time != 0);

        std::printf("[PASS] test_kusd_at_7ffe0000 (addr=0x%" PRIX64 ", major=%" PRIu64 ", build=%" PRIu64
                    ", qpc=%" PRIu64 ")\n",
                    kusd_addr, nt_major, nt_build, qpc_freq);
        return true;
    }

    // Test 6
    bool testNtFileSyscalls(ame::nt::WindowsRuntime& rt, uint64_t trampoline12_va, uint64_t stub_create_file_va,
                               uint64_t stub_open_file_va, uint64_t stub_read_file_va, uint64_t stub_write_file_va,
                               uint64_t stub_close_va)
    {
#if !defined(__linux__)
        std::printf("[SKIP] test_nt_file_syscalls (Linux PR_SET_SYSCALL_USER_DISPATCH only)\n");
        return true;
#else
        std::error_code ec;
        const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path(ec);
        REQUIRE(!ec);
        rt.filesystem().mountDrive('T', tmp_dir);

        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        const std::string fname = "ame_vfs_test_" + std::to_string(nonce) + ".bin";
        const std::filesystem::path host_cleanup_path = tmp_dir / fname;
        std::filesystem::remove(host_cleanup_path, ec);

        // 1) NtCreateFile with mixed-case path and \??\ prefix
        const std::u16string create_path_u16 = asciiToU16("\\??\\T:\\" + fname);
        ame::nt::UnicodeString us_create{};
        us_create.length = static_cast<uint16_t>(create_path_u16.size() * sizeof(char16_t));
        us_create.maximum_length = static_cast<uint16_t>((create_path_u16.size() + 1) * sizeof(char16_t));
        us_create.buffer = reinterpret_cast<uint64_t>(create_path_u16.data());

        ame::nt::ObjectAttributes oa_create{};
        oa_create.length = sizeof(oa_create);
        oa_create.object_name = reinterpret_cast<uint64_t>(&us_create);

        uint64_t file_handle = 0;
        ame::nt::IoStatusBlock iosb{};
        Win64Call12Args create_call{
            stub_create_file_va,
            {
                reinterpret_cast<uint64_t>(&file_handle),
                ame::nt::kGenericRead | ame::nt::kGenericWrite,
                reinterpret_cast<uint64_t>(&oa_create),
                reinterpret_cast<uint64_t>(&iosb),
                0,
                ame::nt::kFileAttributeNormal,
                0,
                ame::nt::kFileOverwriteIf,
                ame::nt::kFileNonDirectoryFile,
                0,
                0,
                0,
            },
        };
        const auto create_st = static_cast<ame::nt::Ntstatus>(
            rt.executeEntry(trampoline12_va, reinterpret_cast<uint64_t>(&create_call)));
        REQUIRE(create_st == ame::nt::kStatusSuccess);
        REQUIRE(file_handle != 0);
        REQUIRE((file_handle & 3ULL) == 0);
        REQUIRE(iosb.information == ame::nt::kFileCreated);

        // 2) NtWriteFile
        static constexpr std::string_view kPayload = "AME-NT-VFS-Roundtrip-Payload-2026!";
        iosb = {};
        Win64Call12Args write_call{
            stub_write_file_va,
            {
                file_handle,
                0,
                0,
                0,
                reinterpret_cast<uint64_t>(&iosb),
                reinterpret_cast<uint64_t>(kPayload.data()),
                static_cast<uint64_t>(kPayload.size()),
                0,
                0,
                0,
                0,
                0,
            },
        };
        const auto write_st = static_cast<ame::nt::Ntstatus>(
            rt.executeEntry(trampoline12_va, reinterpret_cast<uint64_t>(&write_call)));
        REQUIRE(write_st == ame::nt::kStatusSuccess);
        REQUIRE(iosb.information == kPayload.size());

        // 3) NtClose
        const auto close1_st = static_cast<ame::nt::Ntstatus>(rt.executeEntry(stub_close_va, file_handle));
        REQUIRE(close1_st == ame::nt::kStatusSuccess);

        // Verify double-close returns STATUS_INVALID_HANDLE
        const auto close_dup_st = static_cast<ame::nt::Ntstatus>(rt.executeEntry(stub_close_va, file_handle));
        REQUIRE(close_dup_st == ame::nt::kStatusInvalidHandle);

        // 4) NtOpenFile with uppercase filename to exercise case-insensitive Linux resolution
        std::string upper_fname = fname;
        for (char& ch : upper_fname)
        {
            if (ch >= 'a' && ch <= 'z')
            {
                ch = static_cast<char>(ch - 'a' + 'A');
            }
        }
        const std::u16string open_path_u16 = asciiToU16("\\??\\t:\\" + upper_fname);
        ame::nt::UnicodeString us_open{};
        us_open.length = static_cast<uint16_t>(open_path_u16.size() * sizeof(char16_t));
        us_open.maximum_length = static_cast<uint16_t>((open_path_u16.size() + 1) * sizeof(char16_t));
        us_open.buffer = reinterpret_cast<uint64_t>(open_path_u16.data());

        ame::nt::ObjectAttributes oa_open{};
        oa_open.length = sizeof(oa_open);
        oa_open.object_name = reinterpret_cast<uint64_t>(&us_open);

        uint64_t open_handle = 0;
        iosb = {};
        Win64Call12Args open_call{
            stub_open_file_va,
            {
                reinterpret_cast<uint64_t>(&open_handle),
                ame::nt::kGenericRead,
                reinterpret_cast<uint64_t>(&oa_open),
                reinterpret_cast<uint64_t>(&iosb),
                0,
                ame::nt::kFileNonDirectoryFile,
                0,
                0,
                0,
                0,
                0,
                0,
            },
        };
        const auto open_st = static_cast<ame::nt::Ntstatus>(
            rt.executeEntry(trampoline12_va, reinterpret_cast<uint64_t>(&open_call)));
        REQUIRE(open_st == ame::nt::kStatusSuccess);
        REQUIRE(open_handle != 0);

        // 5) NtReadFile
        std::array<char, 128> read_buf{};
        iosb = {};
        Win64Call12Args read_call{
            stub_read_file_va,
            {
                open_handle,
                0,
                0,
                0,
                reinterpret_cast<uint64_t>(&iosb),
                reinterpret_cast<uint64_t>(read_buf.data()),
                static_cast<uint64_t>(read_buf.size()),
                0,
                0,
                0,
                0,
                0,
            },
        };
        const auto read_st = static_cast<ame::nt::Ntstatus>(
            rt.executeEntry(trampoline12_va, reinterpret_cast<uint64_t>(&read_call)));
        REQUIRE(read_st == ame::nt::kStatusSuccess);
        REQUIRE(iosb.information == kPayload.size());
        REQUIRE(std::string_view(read_buf.data(), static_cast<size_t>(iosb.information)) == kPayload);

        // 6) NtClose
        const auto close2_st = static_cast<ame::nt::Ntstatus>(rt.executeEntry(stub_close_va, open_handle));
        REQUIRE(close2_st == ame::nt::kStatusSuccess);

        std::filesystem::remove(host_cleanup_path, ec);
        std::printf("[PASS] test_nt_file_syscalls (Create/Write/Close/Open-icase/Read/Close, %zu bytes OK)\n",
                    kPayload.size());
        return true;
#endif
    }

    // Test 7
    bool testNtEventCrossThread(ame::nt::WindowsRuntime& rt, uint64_t trampoline12_va,
                                    uint64_t stub_create_event_va, uint64_t stub_set_event_va,
                                    uint64_t stub_wait_single_va, uint64_t stub_close_va)
    {
#if !defined(__linux__)
        std::printf("[SKIP] test_nt_event_cross_thread (Linux PR_SET_SYSCALL_USER_DISPATCH only)\n");
        return true;
#else
        uint64_t event_handle = 0;
        Win64Call12Args create_ev_call{
            stub_create_event_va,
            {
                reinterpret_cast<uint64_t>(&event_handle),
                0x1F0003, // EVENT_ALL_ACCESS
                0,        // anonymous
                static_cast<uint64_t>(ame::nt::EventType::notification),
                0,        // initially nonsignaled
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            },
        };
        const auto create_st = static_cast<ame::nt::Ntstatus>(
            rt.executeEntry(trampoline12_va, reinterpret_cast<uint64_t>(&create_ev_call)));
        REQUIRE(create_st == ame::nt::kStatusSuccess);
        REQUIRE(event_handle != 0);

        std::atomic<ame::nt::Ntstatus> worker_status{ame::nt::kStatusNotImplemented};
        std::thread worker([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            ame::nt::Teb64 worker_teb{};
            worker_teb.self = reinterpret_cast<uint64_t>(&worker_teb);
            worker_teb.peb = reinterpret_cast<uint64_t>(&rt.peb());
            worker_teb.unique_process = rt.mainTeb().unique_process;
            worker_teb.unique_thread = 0x1008;
            if (ame::platform::attachGuestThread(&worker_teb))
            {
                int32_t prev_state = -1;
                const auto st = static_cast<ame::nt::Ntstatus>(
                    rt.executeEntry(stub_set_event_va, event_handle, reinterpret_cast<uint64_t>(&prev_state)));
                worker_status.store(st, std::memory_order_release);
                ame::platform::detachGuestThread();
            }
        });

        // Main guest thread blocks on trapped NtWaitForSingleObject with a 2s safety timeout
        int64_t timeout_100ns = -20'000'000LL; // 2 seconds relative
        const auto wait_st = static_cast<ame::nt::Ntstatus>(
            rt.executeEntry(stub_wait_single_va, event_handle, 0, reinterpret_cast<uint64_t>(&timeout_100ns)));

        worker.join();

        REQUIRE(worker_status.load(std::memory_order_acquire) == ame::nt::kStatusSuccess);
        REQUIRE(wait_st == ame::nt::kStatusSuccess);

        const auto close_st = static_cast<ame::nt::Ntstatus>(rt.executeEntry(stub_close_va, event_handle));
        REQUIRE(close_st == ame::nt::kStatusSuccess);

        std::printf("[PASS] test_nt_event_cross_thread (NtCreateEvent + worker NtSetEvent + NtWaitForSingleObject OK)\n");
        return true;
#endif
    }

    // Guest thread bodies for the NtTerminateThread test. They run as guest code: spin without syscalls.
    struct SpinFlags
    {
        std::atomic<bool> started{false};
        std::atomic<bool> release{false};
    };

    uint64_t AME_WINABI spinUntilReleased(uint64_t arg)
    {
        auto* flags = reinterpret_cast<SpinFlags*>(arg);
        flags->started.store(true, std::memory_order_release);
        while (!flags->release.load(std::memory_order_acquire))
        {
            __builtin_ia32_pause();
        }
        return 0;
    }

    uint64_t AME_WINABI returnAtOnce(uint64_t)
    {
        return 0;
    }

    // NtTerminateThread on a running thread marks it exited, but its host thread keeps running. Creating enough
    // threads to reap the finished ones must not wait for it.
    bool testTerminateRunningThread(ame::nt::WindowsRuntime& rt, uint64_t stub_terminate_va)
    {
#if !defined(__linux__)
        std::printf("[SKIP] test_terminate_running_thread (Linux PR_SET_SYSCALL_USER_DISPATCH only)\n");
        return true;
#else
        SpinFlags flags;
        auto spinner = rt.createGuestThread(reinterpret_cast<uint64_t>(&spinUntilReleased),
                                            reinterpret_cast<uint64_t>(&flags), false);
        REQUIRE(spinner != nullptr);
        while (!flags.started.load(std::memory_order_acquire))
        {
            std::this_thread::yield();
        }
        const uint64_t handle = rt.handles().insert(spinner);
        REQUIRE(handle != 0);
        const auto term_st = static_cast<ame::nt::Ntstatus>(rt.executeEntry(stub_terminate_va, handle, 0x1234));
        REQUIRE(term_st == ame::nt::kStatusSuccess);
        REQUIRE(spinner->hasExited());

        std::atomic<bool> created{false};
        std::atomic<uint32_t> failed{0};
        std::thread creator([&] {
            std::vector<std::shared_ptr<ame::nt::NtThread>> threads;
            for (int i = 0; i < 80; ++i)
            {
                auto th = rt.createGuestThread(reinterpret_cast<uint64_t>(&returnAtOnce), 0, false);
                if (!th)
                {
                    failed.fetch_add(1);
                    continue;
                }
                th->join();
                threads.push_back(std::move(th));
            }
            created.store(true, std::memory_order_release);
        });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!created.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const bool created_while_running = created.load(std::memory_order_acquire);
        flags.release.store(true, std::memory_order_release);
        creator.join();
        (void)rt.handles().close(handle);
        REQUIRE(created_while_running);
        REQUIRE(failed.load() == 0);

        std::printf("[PASS] test_terminate_running_thread (thread creation does not wait for a terminated thread "
                    "that still runs)\n");
        return true;
#endif
    }

    // Test 8
    bool testNtSectionMapView(ame::nt::WindowsRuntime& rt, uint64_t trampoline12_va, uint64_t write_read_va,
                                  uint64_t stub_create_section_va, uint64_t stub_map_view_va,
                                  uint64_t stub_unmap_view_va, uint64_t stub_close_va)
    {
#if !defined(__linux__)
        std::printf("[SKIP] test_nt_section_map_view (Linux PR_SET_SYSCALL_USER_DISPATCH only)\n");
        return true;
#else
        uint64_t section_handle = 0;
        int64_t max_size = 0x4000;
        Win64Call12Args create_sec_call{
            stub_create_section_va,
            {
                reinterpret_cast<uint64_t>(&section_handle),
                0xF001F, // SECTION_ALL_ACCESS
                0,       // anonymous
                reinterpret_cast<uint64_t>(&max_size),
                ame::nt::kPageReadWrite,
                ame::nt::kSecCommit,
                0, // pagefile-backed
                0,
                0,
                0,
                0,
                0,
            },
        };
        const auto sec_st = static_cast<ame::nt::Ntstatus>(
            rt.executeEntry(trampoline12_va, reinterpret_cast<uint64_t>(&create_sec_call)));
        REQUIRE(sec_st == ame::nt::kStatusSuccess);
        REQUIRE(section_handle != 0);

        uint64_t view_base = 0;
        uint64_t view_size = 0;
        Win64Call12Args map_call{
            stub_map_view_va,
            {
                section_handle,
                ame::nt::kCurrentProcessHandle,
                reinterpret_cast<uint64_t>(&view_base),
                0,
                0,
                0,
                reinterpret_cast<uint64_t>(&view_size),
                2, // ViewUnmap
                0,
                ame::nt::kPageReadWrite,
                0,
                0,
            },
        };
        const auto map_st = static_cast<ame::nt::Ntstatus>(
            rt.executeEntry(trampoline12_va, reinterpret_cast<uint64_t>(&map_call)));
        REQUIRE(map_st == ame::nt::kStatusSuccess);
        REQUIRE(view_base != 0);
        REQUIRE(view_size == 0x4000);

        // Write and read back through guest x86_64 code inside mapped section view
        constexpr uint64_t kSectionPattern = 0x11223344AABBCCDDULL;
        const uint64_t readback = rt.executeEntry(write_read_va, view_base + 0x1000, kSectionPattern);
        REQUIRE(readback == kSectionPattern);
        REQUIRE(*reinterpret_cast<const uint64_t*>(view_base + 0x1000) == kSectionPattern);

        // NtUnmapViewOfSection
        const auto unmap_st = static_cast<ame::nt::Ntstatus>(
            rt.executeEntry(stub_unmap_view_va, ame::nt::kCurrentProcessHandle, view_base));
        REQUIRE(unmap_st == ame::nt::kStatusSuccess);

        // NtClose
        const auto close_st = static_cast<ame::nt::Ntstatus>(rt.executeEntry(stub_close_va, section_handle));
        REQUIRE(close_st == ame::nt::kStatusSuccess);

        std::printf("[PASS] test_nt_section_map_view (NtCreateSection + NtMapViewOfSection + R/W + Unmap + Close OK)\n");
        return true;
#endif
    }

    // Host sections in 64 KiB units, the granularity Win32 views and placeholders need.
    constexpr size_t kViewUnit = 0x10000;

    uint64_t loadU64(const void* base, size_t offset)
    {
        uint64_t value = 0;
        std::memcpy(&value, static_cast<const uint8_t*>(base) + offset, sizeof(value));
        return value;
    }

    void storeU64(void* base, size_t offset, uint64_t value)
    {
        std::memcpy(static_cast<uint8_t*>(base) + offset, &value, sizeof(value));
    }

    bool testHostVmSectionViews()
    {
        using namespace ame::platform;
        constexpr VmProt kRw = VmProt::read | VmProt::write;
        const VmSectionHandle section = vmSectionCreate(4 * kViewUnit);
        REQUIRE(section != kInvalidVmSection);

        // Two views of one section alias the same pages.
        void* a = vmMapView(section, 0, 4 * kViewUnit, nullptr, VmPlacement::anywhere, kRw);
        void* b = vmMapView(section, 0, 4 * kViewUnit, nullptr, VmPlacement::anywhere, kRw);
        REQUIRE(a != nullptr && b != nullptr && a != b);
        REQUIRE(loadU64(a, 0x10) == 0);
        storeU64(a, 0x10, 0x1111222233334444ULL);
        REQUIRE(loadU64(b, 0x10) == 0x1111222233334444ULL);
        storeU64(b, kViewUnit + 0x20, 0x5555666677778888ULL);
        REQUIRE(loadU64(a, kViewUnit + 0x20) == 0x5555666677778888ULL);
        storeU64(a, 3 * kViewUnit, 0x3333333333333333ULL);

        // An exact view cannot land on occupied address space.
        REQUIRE(vmMapView(section, 0, kViewUnit, a, VmPlacement::exact, kRw) == nullptr);

        // Views replace parts of a placeholder; a keep-placeholder unmap leaves the range reusable.
        auto* ph = static_cast<uint8_t*>(vmReservePlaceholder(4 * kViewUnit, kViewUnit));
        REQUIRE(ph != nullptr);
        REQUIRE(vmMapView(section, kViewUnit, 2 * kViewUnit, ph + kViewUnit, VmPlacement::replace, kRw) ==
              ph + kViewUnit);
        REQUIRE(loadU64(ph + kViewUnit, 0x20) == 0x5555666677778888ULL);
        // Remapping one unit of an existing view only changes that unit.
        REQUIRE(vmMapView(section, 3 * kViewUnit, kViewUnit, ph + 2 * kViewUnit, VmPlacement::replace, kRw) ==
              ph + 2 * kViewUnit);
        REQUIRE(loadU64(ph + 2 * kViewUnit, 0) == 0x3333333333333333ULL);
        REQUIRE(loadU64(ph + kViewUnit, 0x20) == 0x5555666677778888ULL);
        REQUIRE(vmUnmapView(ph + kViewUnit, 2 * kViewUnit, true));
        REQUIRE(vmMapView(section, 0, kViewUnit, ph + 2 * kViewUnit, VmPlacement::replace, kRw) ==
              ph + 2 * kViewUnit);
        REQUIRE(loadU64(ph + 2 * kViewUnit, 0x10) == 0x1111222233334444ULL);
        storeU64(ph + 2 * kViewUnit, 0x18, 0x0123456789ABCDEFULL);
        REQUIRE(loadU64(a, 0x18) == 0x0123456789ABCDEFULL);
        REQUIRE(vmReleasePlaceholder(ph, 4 * kViewUnit));

        // Discarded pages read back as zero through every view.
        storeU64(a, 2 * kViewUnit + 0x40, 0xDEADBEEFDEADBEEFULL);
        vmSectionDiscard(section, 2 * kViewUnit, kViewUnit);
        REQUIRE(loadU64(a, 2 * kViewUnit + 0x40) == 0);
        REQUIRE(loadU64(b, 2 * kViewUnit + 0x40) == 0);
        REQUIRE(loadU64(a, 0x10) == 0x1111222233334444ULL);

        // Copy-on-write views keep their writes private but still see untouched shared pages.
        void* cow = vmMapView(section, 0, 2 * kViewUnit, nullptr, VmPlacement::anywhere, kRw, true);
        REQUIRE(cow != nullptr);
        REQUIRE(loadU64(cow, 0x10) == 0x1111222233334444ULL);
        storeU64(cow, 0x10, 0xC0C0C0C0C0C0C0C0ULL);
        REQUIRE(loadU64(cow, 0x10) == 0xC0C0C0C0C0C0C0C0ULL);
        REQUIRE(loadU64(a, 0x10) == 0x1111222233334444ULL);
        storeU64(a, kViewUnit + 0x28, 0x2828282828282828ULL);
        REQUIRE(loadU64(cow, kViewUnit + 0x28) == 0x2828282828282828ULL);
        REQUIRE(vmUnmapView(cow, 2 * kViewUnit));

#if defined(__linux__)
        REQUIRE(vmSectionResize(section, 8 * kViewUnit));
        void* grown = vmMapView(section, 4 * kViewUnit, 4 * kViewUnit, nullptr, VmPlacement::anywhere, kRw);
        REQUIRE(grown != nullptr);
        REQUIRE(loadU64(grown, 0) == 0);
        REQUIRE(vmUnmapView(grown, 4 * kViewUnit));
#endif

        REQUIRE(vmUnmapView(a, 4 * kViewUnit));
        vmSectionClose(section);
        // Views outlive the handle.
        REQUIRE(loadU64(b, 0x18) == 0x0123456789ABCDEFULL);
        REQUIRE(vmUnmapView(b, 4 * kViewUnit));

        // An exact view lands on free address space.
        const VmSectionHandle small = vmSectionCreate(kViewUnit);
        REQUIRE(small != kInvalidVmSection);
        void* hole = vmReserveAligned(kViewUnit, kViewUnit);
        REQUIRE(hole != nullptr);
        REQUIRE(vmRelease(hole, kViewUnit));
        void* placed = vmMapView(small, 0, kViewUnit, hole, VmPlacement::exact, kRw);
        REQUIRE(placed == hole);
        REQUIRE(vmUnmapView(placed, kViewUnit));
        vmSectionClose(small);

        std::printf("[PASS] test_host_vm_section_views (aliasing, placeholder replace/keep, discard, COW, exact)\n");
        return true;
    }

    // vmRead (diagnostics) works under the seccomp guard, which denies process_vm_readv, and fails on unmapped
    // memory instead of faulting.
    bool testHostVmRead()
    {
        using namespace ame::platform;
        const uint64_t want = 0x0123456789ABCDEFull;
        uint64_t got = 0;
        REQUIRE(vmRead(reinterpret_cast<uint64_t>(&want), &got, sizeof(got)) && got == want);
        void* hole = vmReserve(nullptr, 1 << 16);
        REQUIRE(hole != nullptr);
        REQUIRE(!vmRead(reinterpret_cast<uint64_t>(hole), &got, sizeof(got)));
        vmRelease(hole, 1 << 16);
        std::printf("[PASS] testHostVmRead\n");
        return true;
    }

    // Console graphics memory must sit below 1 TiB (xmem's graphics window): reservations stay inside the window,
    // honour the alignment, skip occupied space, and fail once the window is full.
    bool testHostVmReserveInWindow()
    {
        using namespace ame::platform;
        constexpr uint64_t kTwoMiB = 2ull << 20;
        constexpr uint64_t kLow = 96ull << 30;
        constexpr uint64_t kHigh = kLow + 8 * kTwoMiB;
        void* blocker = vmReserve(reinterpret_cast<void*>(kLow), kTwoMiB, true);
        REQUIRE(blocker != nullptr);
        void* regions[7]{};
        for (void*& r : regions)
        {
            r = vmReserveAlignedIn(kTwoMiB, kTwoMiB, kLow, kHigh);
            REQUIRE(r != nullptr);
            const uint64_t va = reinterpret_cast<uint64_t>(r);
            REQUIRE(va > kLow && va + kTwoMiB <= kHigh && va % kTwoMiB == 0);
        }
        REQUIRE(vmReserveAlignedIn(kTwoMiB, kTwoMiB, kLow, kHigh) == nullptr);
        // Released space is found again after the search wraps around.
        REQUIRE(vmRelease(regions[2], kTwoMiB));
        void* again = vmReservePlaceholderIn(kTwoMiB, kTwoMiB, kLow, kHigh);
        REQUIRE(again == regions[2]);
        regions[2] = again;
        for (void* r : regions)
        {
            REQUIRE(vmRelease(r, kTwoMiB));
        }
        REQUIRE(vmRelease(blocker, kTwoMiB));
        std::printf("[PASS] test_host_vm_reserve_in_window (bounds, alignment, occupied space, full window)\n");
        return true;
    }

    bool testHostVmSectionFileBacked()
    {
        using namespace ame::platform;
        std::error_code ec;
        const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path(ec);
        REQUIRE(!ec);
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        const std::filesystem::path path = tmp_dir / ("ame_host_section_" + std::to_string(nonce) + ".bin");

        std::vector<uint8_t> contents(2 * kViewUnit);
        for (size_t i = 0; i < contents.size(); ++i)
        {
            contents[i] = static_cast<uint8_t>(i * 7u);
        }
        {
            std::FILE* f = std::fopen(path.string().c_str(), "wb");
            REQUIRE(f != nullptr);
            const size_t written = std::fwrite(contents.data(), 1, contents.size(), f);
            std::fclose(f);
            REQUIRE(written == contents.size());
        }

        constexpr VmProt kRw = VmProt::read | VmProt::write;
        const VmSectionHandle file = vmSectionOpenFile(path, true);
        REQUIRE(file != kInvalidVmSection);
        auto* view = static_cast<uint8_t*>(vmMapView(file, 0, contents.size(), nullptr, VmPlacement::anywhere, kRw));
        REQUIRE(view != nullptr);
        REQUIRE(std::memcmp(view, contents.data(), contents.size()) == 0);
        storeU64(view, kViewUnit + 8, 0xF11EF11EF11EF11EULL);
        REQUIRE(vmUnmapView(view, contents.size()));
        vmSectionClose(file);

        // Read-only sections refuse shared writable views; copy-on-write views never reach the file.
        const VmSectionHandle ro = vmSectionOpenFile(path, false);
        REQUIRE(ro != kInvalidVmSection);
        REQUIRE(vmMapView(ro, 0, contents.size(), nullptr, VmPlacement::anywhere, kRw) == nullptr);
        auto* cow =
            static_cast<uint8_t*>(vmMapView(ro, 0, contents.size(), nullptr, VmPlacement::anywhere, kRw, true));
        REQUIRE(cow != nullptr);
        REQUIRE(loadU64(cow, kViewUnit + 8) == 0xF11EF11EF11EF11EULL);
        storeU64(cow, 0, 0xC0C0C0C0C0C0C0C0ULL);
        REQUIRE(vmUnmapView(cow, contents.size()));
        vmSectionClose(ro);

        std::vector<uint8_t> reread(contents.size());
        {
            std::FILE* f = std::fopen(path.string().c_str(), "rb");
            REQUIRE(f != nullptr);
            const size_t got = std::fread(reread.data(), 1, reread.size(), f);
            std::fclose(f);
            REQUIRE(got == reread.size());
        }
        std::filesystem::remove(path, ec);
        REQUIRE(loadU64(reread.data(), kViewUnit + 8) == 0xF11EF11EF11EF11EULL);
        REQUIRE(std::memcmp(reread.data(), contents.data(), 0x100) == 0);

        std::printf("[PASS] test_host_vm_section_file_backed (file view reads file, shared writes reach it)\n");
        return true;
    }

    // Guest commit accounting follows every MemorySpace path, bounds report once, and the host heap a worker
    // thread freed (how a driver compile leaves it) goes back to the OS on vmTrimHeap.
    bool testMemoryAccounting()
    {
        using ame::mem_stats::Category;
        constexpr uint64_t kMiB = 1ull << 20;
        auto& priv = ame::mem_stats::get(Category::guest_private);
        const int64_t before = priv.bytes.load();
        {
            ame::nt::MemorySpace mem;
            uint64_t base = 0;
            uint64_t size = 8 * kMiB;
            REQUIRE(mem.allocate(base, size, ame::nt::kMemReserve, ame::nt::kPageReadWrite) == ame::nt::kStatusSuccess);
            REQUIRE(priv.bytes.load() == before);
            uint64_t commit_base = base + kMiB;
            uint64_t commit_size = 2 * kMiB;
            REQUIRE(mem.allocate(commit_base, commit_size, ame::nt::kMemCommit, ame::nt::kPageReadWrite) ==
                  ame::nt::kStatusSuccess);
            REQUIRE(mem.allocate(commit_base, commit_size, ame::nt::kMemCommit, ame::nt::kPageReadWrite) ==
                  ame::nt::kStatusSuccess);
            REQUIRE(priv.bytes.load() == before + static_cast<int64_t>(2 * kMiB));
            uint64_t decommit_base = base + kMiB;
            uint64_t decommit_size = kMiB;
            REQUIRE(mem.free(decommit_base, decommit_size, ame::nt::kMemDecommit) == ame::nt::kStatusSuccess);
            REQUIRE(priv.bytes.load() == before + static_cast<int64_t>(kMiB));
            uint64_t release_base = base;
            uint64_t release_size = 0;
            REQUIRE(mem.free(release_base, release_size, ame::nt::kMemRelease) == ame::nt::kStatusSuccess);
            REQUIRE(priv.bytes.load() == before);
        }

        ame::mem_stats::setBound(Category::vk_arenas, 1);
        ame::mem_stats::add(Category::vk_arenas, 2);
        REQUIRE(ame::mem_stats::checkBounds() >= 1);
        ame::mem_stats::sub(Category::vk_arenas, 2);
        REQUIRE(ame::mem_stats::checkBounds() == 0);
        ame::mem_stats::setBound(Category::vk_arenas, 0);

        ame::platform::VmProcessUsage start{};
        REQUIRE(ame::platform::vmQueryProcessUsage(start));
        REQUIRE(start.private_resident > 0);
        const uint64_t limit = ame::platform::vmMemoryLimit();
        REQUIRE(limit > start.private_resident);
        // Every 64th block stays allocated, so the arena cannot shrink from its top and only a trim returns the
        // pages in between.
        std::vector<char*> kept;
        std::thread([&kept] {
            std::vector<char*> blocks;
            for (int i = 0; i < 64 * 1024; ++i)
            {
                char* b = new char[4096];
                std::memset(b, 1, 4096);
                blocks.push_back(b);
            }
            for (size_t i = 0; i < blocks.size(); ++i)
            {
                if (i % 64 == 0)
                {
                    kept.push_back(blocks[i]);
                }
                else
                {
                    delete[] blocks[i];
                }
            }
        }).join();
        ame::platform::VmProcessUsage freed{};
        REQUIRE(ame::platform::vmQueryProcessUsage(freed));
        ame::platform::vmTrimHeap();
        ame::platform::VmProcessUsage trimmed{};
        REQUIRE(ame::platform::vmQueryProcessUsage(trimmed));
        for (char* b : kept)
        {
            delete[] b;
        }
        REQUIRE(freed.private_resident >= start.private_resident + 192 * kMiB);
        REQUIRE(trimmed.private_resident + 128 * kMiB <= freed.private_resident);
        std::printf("[PASS] test_memory_accounting (private RSS %llu MiB after free, %llu MiB after trim, limit %llu MiB)\n",
                    static_cast<unsigned long long>(freed.private_resident / kMiB),
                    static_cast<unsigned long long>(trimmed.private_resident / kMiB),
                    static_cast<unsigned long long>(limit / kMiB));
        return true;
    }
} // namespace

int main()
{
    ame::nt::WindowsRuntime rt{};
    if (!rt.initialize())
    {
        std::fprintf(stderr, "[FAIL] windows_runtime::initialize() failed\n");
        return 1;
    }

    // Emit all guest code snippets into a single RWX page allocated via rt.memory().allocate().
    CodeBuf cb{};
    const size_t off_read_teb_peb = cb.emitReadTebPeb();
    const size_t off_trampoline = cb.emitWin64Call6Trampoline();
    const size_t off_trampoline12 = cb.emitWin64Call12Trampoline();
    const size_t off_write_read = cb.emitWriteAndReadU64();
    const size_t off_read_kusd = cb.emitReadKusdFields();

    // Syscall stubs for existing & new tests
    const size_t off_stub_qpc = cb.emitNtdllSyscallStub(0x31);
    const size_t off_stub_alloc = cb.emitNtdllSyscallStub(0x18);
    const size_t off_stub_protect = cb.emitNtdllSyscallStub(0x50);
    const size_t off_stub_query = cb.emitNtdllSyscallStub(0x23);
    const size_t off_stub_free = cb.emitNtdllSyscallStub(0x1E);
    const size_t off_stub_echo6 = cb.emitNtdllSyscallStub(0x777);

    const size_t off_stub_close = cb.emitNtdllSyscallStub(0x0F);
    const size_t off_stub_create_file = cb.emitNtdllSyscallStub(0x55);
    const size_t off_stub_open_file = cb.emitNtdllSyscallStub(0x33);
    const size_t off_stub_read_file = cb.emitNtdllSyscallStub(0x06);
    const size_t off_stub_write_file = cb.emitNtdllSyscallStub(0x08);
    const size_t off_stub_create_event = cb.emitNtdllSyscallStub(0x48);
    const size_t off_stub_set_event = cb.emitNtdllSyscallStub(0x0E);
    const size_t off_stub_wait_single = cb.emitNtdllSyscallStub(0x04);
    const size_t off_stub_create_section = cb.emitNtdllSyscallStub(0x4A);
    const size_t off_stub_map_view = cb.emitNtdllSyscallStub(0x28);
    const size_t off_stub_unmap_view = cb.emitNtdllSyscallStub(0x2A);
    const size_t off_stub_terminate_thread = cb.emitNtdllSyscallStub(0x53);

    uint64_t code_base = 0;
    uint64_t code_size = ame::kPageSize;
    const auto alloc_st = rt.memory().allocate(code_base, code_size, ame::nt::kMemReserve | ame::nt::kMemCommit,
                                               ame::nt::kPageExecuteReadWrite);
    if (alloc_st != ame::nt::kStatusSuccess || code_base == 0 || cb.size() > code_size)
    {
        std::fprintf(stderr, "[FAIL] failed to allocate executable guest code page\n");
        return 1;
    }
    std::memcpy(reinterpret_cast<void*>(code_base), cb.bytes.data(), cb.size());

    // Register synthetic ntdll SSNs for the new file/event/section tests
    static constexpr SyntheticStubExport kExtraNtdllExports[] = {
        {"NtWaitForSingleObject", 0x04},
        {"NtReadFile", 0x06},
        {"NtWriteFile", 0x08},
        {"NtSetEvent", 0x0E},
        {"NtClose", 0x0F},
        {"NtMapViewOfSection", 0x28},
        {"NtUnmapViewOfSection", 0x2A},
        {"NtOpenFile", 0x33},
        {"NtCreateEvent", 0x48},
        {"NtCreateSection", 0x4A},
        {"NtTerminateThread", 0x53},
        {"NtCreateFile", 0x55},
    };
    {
        auto extra_bytes = buildSyntheticPe32plus(kExtraNtdllExports);
        std::string err;
        auto extra_img = ame::pe::Image::parse(extra_bytes, &err);
        if (!extra_img || rt.syscalls().registerFromNtdll(*extra_img) != 12)
        {
            std::fprintf(stderr, "[FAIL] failed to register extended synthetic ntdll syscalls\n");
            return 1;
        }
    }

    (void)testTebPebGsSegment(rt, code_base + off_read_teb_peb);
    (void)testNativeWindowsSyscalls(rt, code_base + off_trampoline, code_base + off_write_read,
                                       code_base + off_stub_qpc, code_base + off_stub_alloc,
                                       code_base + off_stub_protect, code_base + off_stub_query,
                                       code_base + off_stub_free, code_base + off_stub_echo6);
    (void)testWinabiHleRoundtrip(rt, code_base + off_trampoline);
    (void)testSyntheticPe32plusParserAndNtdllSsn(rt);
    (void)testHostVmSectionViews();
    (void)testHostVmSectionFileBacked();
    (void)testHostVmReserveInWindow();
    (void)testHostVmRead();
    (void)testMemoryAccounting();

    (void)testKusdAt7ffe0000(rt, code_base + off_read_kusd);
    (void)testNtFileSyscalls(rt, code_base + off_trampoline12, code_base + off_stub_create_file,
                                code_base + off_stub_open_file, code_base + off_stub_read_file,
                                code_base + off_stub_write_file, code_base + off_stub_close);
    (void)testNtEventCrossThread(rt, code_base + off_trampoline12, code_base + off_stub_create_event,
                                     code_base + off_stub_set_event, code_base + off_stub_wait_single,
                                     code_base + off_stub_close);
    (void)testNtSectionMapView(rt, code_base + off_trampoline12, code_base + off_write_read,
                                   code_base + off_stub_create_section, code_base + off_stub_map_view,
                                   code_base + off_stub_unmap_view, code_base + off_stub_close);
    (void)testTerminateRunningThread(rt, code_base + off_stub_terminate_thread);

    uint64_t release_size = 0;
    (void)rt.memory().free(code_base, release_size, ame::nt::kMemRelease);
    rt.shutdown();

    if (g_failures != 0)
    {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }

    std::printf("ALL NATIVE EXEC TESTS PASSED\n");
    return 0;
}
