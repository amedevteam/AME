// PE execution fixture: dummy_win64.c runs through the runtime with VFS mounts, synthetic xmem exports,
// GameInput and XGameSave.

#include "common/pe_image.hpp"
#include "nt/runtime.hpp"
#include "nt/vfs.hpp"
#include "platform/host_input.hpp"
#include "xbox/hle_registry.hpp"

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <system_error>
#include <thread>

#ifndef AME_DUMMY_WIN64_EXE
#error "AME_DUMMY_WIN64_EXE path must be defined"
#endif
#ifndef AME_TEST_SCRATCH_DIR
#error "AME_TEST_SCRATCH_DIR path must be defined"
#endif

namespace
{
    // The synthesized xmem.dll must be reachable through the VFS like a real System32 DLL, with export thunks
    // that jump to the same host functions the host-side resolver binds.
    bool checkGuestImages(ame::xbox::HleRegistry& hle, const ame::pe::Image& importer)
    {
        ame::nt::Vfs fs;
        const ame::pe::Image* importers[] = {&importer};
        std::string err;
        if (hle.installGuestImages(fs, "C:\\Windows\\System32", importers, &err) == 0)
        {
            std::fprintf(stderr, "[FAIL] install_guest_images: %s\n", err.c_str());
            return false;
        }
        const auto resolved = fs.resolve("\\??\\C:\\Windows\\System32\\XMEM.DLL");
        if (!resolved || !resolved->exists)
        {
            std::fprintf(stderr, "[FAIL] synthesized xmem.dll not visible through the VFS\n");
            return false;
        }
        auto img = ame::pe::Image::loadFile(resolved->host_path, &err);
        if (!img || (img->characteristics & 0x2000) == 0)
        {
            std::fprintf(stderr, "[FAIL] synthesized xmem.dll does not parse as a DLL: %s\n", err.c_str());
            return false;
        }
        auto exp = img->findExport("XMemAllocatePhysicalPages");
        auto off = exp ? img->rvaToFileOffset((*exp)->rva) : std::nullopt;
        ame::pe::ImportSymbol sym{};
        sym.name = "XMemAllocatePhysicalPages";
        const uint64_t host_fn = hle.resolve("xmem.dll", sym);
        uint64_t thunk_target = 0;
        if (!off || *off + 16 > img->raw_bytes.size())
        {
            std::fprintf(stderr, "[FAIL] XMemAllocatePhysicalPages export missing from synthesized image\n");
            return false;
        }
        std::memcpy(&thunk_target, img->raw_bytes.data() + *off + 8, sizeof(thunk_target));
        if (img->raw_bytes[*off] != 0xFF || img->raw_bytes[*off + 1] != 0x25 || thunk_target != host_fn)
        {
            std::fprintf(stderr, "[FAIL] xmem.dll thunk does not jump to the HLE function\n");
            return false;
        }

        const auto gi = fs.resolve("C:\\Windows\\System32\\GameInput.dll");
        auto gi_img = gi ? ame::pe::Image::loadFile(gi->host_path) : std::nullopt;
        if (!gi_img || !gi_img->findExportOrdinal(1))
        {
            std::fprintf(stderr, "[FAIL] synthesized GameInput.dll lacks ordinal 1 (GameInputCreate)\n");
            return false;
        }
        return true;
    }
} // namespace

int main()
{
    const std::filesystem::path exe_path = AME_DUMMY_WIN64_EXE;
    if (!std::filesystem::exists(exe_path))
    {
        std::fprintf(stderr, "[FAIL] dummy exe missing: %s\n", exe_path.string().c_str());
        return 1;
    }

    // Scratch layout: title/ is mounted as G:\ (DStorage reads from it), saves/ backs XGameSave.
    const std::filesystem::path scratch = AME_TEST_SCRATCH_DIR;
    std::error_code ec;
    std::filesystem::remove_all(scratch, ec);
    std::filesystem::create_directories(scratch / "title", ec);
    {
        std::ofstream f(scratch / "title" / "dstorage_test.bin", std::ios::binary);
        for (int i = 0; i < 64; ++i)
        {
            f.put(static_cast<char>(i));
        }
    }

    ame::nt::WindowsRuntime rt;
    if (!rt.initialize())
    {
        std::fprintf(stderr, "[FAIL] windows_runtime::initialize failed\n");
        return 1;
    }
    rt.filesystem().mountDrive('G', scratch / "title");
    // Persistent local storage: a volume with one 7-byte file, so GetSpaceInfo has usage to report.
    std::filesystem::create_directories(scratch / "pls" / "cache", ec);
    {
        std::ofstream f(scratch / "pls" / "cache" / "seven.bin", std::ios::binary);
        f << "1234567";
    }
    rt.filesystem().mountDrive('S', scratch / "pls");

    // Bind synthetic SSN 0x31 -> NtQueryPerformanceCounter (matching dummy_win64.c's syscall stub)
    rt.syscalls().bindSsn(0x31, "NtQueryPerformanceCounter",
                           [](ame::nt::WindowsRuntime&, ame::platform::SyscallFrame& f) -> ame::nt::Ntstatus {
                               auto* counter = reinterpret_cast<int64_t*>(f.arg(0));
                               auto* freq = reinterpret_cast<int64_t*>(f.arg(1));
                               if (!counter) return ame::nt::kStatusInvalidParameter;
                               *counter = 123456789LL;
                               if (freq) *freq = 10'000'000LL;
                               return ame::nt::kStatusSuccess;
                           });

    ame::xbox::HleRegistry hle;
    std::string err;
    auto* mod = rt.loader().loadModule(
        exe_path,
        [&](std::string_view dll, const ame::pe::ImportSymbol& sym) -> uint64_t {
            return hle.resolve(dll, sym);
        },
        &err);

    if (!mod)
    {
        std::fprintf(stderr, "[FAIL] pe_loader::load_module failed: %s\n", err.c_str());
        return 1;
    }
    if (!mod->unresolved_imports.empty())
    {
        std::fprintf(stderr, "[FAIL] %zu unresolved imports (first: %s!%s)\n", mod->unresolved_imports.size(),
                     mod->unresolved_imports[0].dll.c_str(), mod->unresolved_imports[0].symbol.c_str());
        return 1;
    }
    if (!checkGuestImages(hle, mod->parsed))
    {
        return 1;
    }

    ame::xbox::HleEnvironment env{};
    env.filesystem = &rt.filesystem();
    env.memory = &rt.memory();
    env.save_root = scratch / "saves";
    env.title_id = 0x7952987A;
    env.store_id = "9NL3WWNZLZZN";
    env.pls_path = "S:\\";
    env.pls_size_bytes = 64ull << 20;
    env.title_image_base = mod->base_va;
    env.start_guest_thread = [&rt](ame::xbox::GuestThreadRoutine routine, void* arg) {
        return rt.createGuestThread(reinterpret_cast<uint64_t>(routine), reinterpret_cast<uint64_t>(arg), false) !=
               nullptr;
    };
    // GameInput: one gamepad with a neutral reading followed by A+X pressed; dummy_win64.c reads both back.
    ame::platform::InputHub input;
    // The window registers its keyboard before any pad; gamepad callbacks must skip it, not stop at it. It has no
    // reading, which the fixture checks.
    input.connect({.kind = ame::platform::InputDeviceKind::keyboard, .name = "Keyboard"});
    const uint32_t pad = input.connect(
        {.kind = ame::platform::InputDeviceKind::gamepad, .name = "Fixture Pad", .vendor_id = 0x045E,
         .product_id = 0x0B13, .has_rumble = true});
    input.push(pad, ame::platform::GamepadState{});
    ame::platform::GamepadState pressed{};
    pressed.buttons = ame::platform::gamepad_a | ame::platform::gamepad_x;
    pressed.left_x = 0.5f;
    pressed.right_trigger = 0.25f;
    input.push(pad, pressed);
    env.input = &input;
    ame::xbox::hleConfigure(std::move(env));

    if (mod->entry_point_va == 0)
    {
        std::fprintf(stderr, "[FAIL] dummy exe has null entry point\n");
        return 1;
    }

    // Stands in for the UI thread: on the guest's rumble request, hot-plug a second pad.
    std::optional<ame::platform::RumbleState> rumble;
    std::thread hotplug([&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!rumble && std::chrono::steady_clock::now() < deadline)
        {
            for (const auto& [device, state] : input.takeRumbleRequests())
            {
                if (device == pad)
                {
                    rumble = state;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const uint32_t second = input.connect({.kind = ame::platform::InputDeviceKind::gamepad, .name = "Pad 2"});
        input.push(second, ame::platform::GamepadState{});
    });

    const uint64_t teb_va = reinterpret_cast<uint64_t>(&rt.mainTeb());
    const uint64_t peb_va = reinterpret_cast<uint64_t>(&rt.peb());
    const uint64_t ret = rt.executeEntry(mod->entry_point_va, teb_va, peb_va, 0, 0);
    ame::xbox::hleShutdown();
    hotplug.join();

    if (ret != 0x600D0006ULL)
    {
        std::fprintf(stderr, "[FAIL] dummy_win64.exe returned 0x%016" PRIX64 " (expected 0x600D0006)\n", ret);
        return 1;
    }
    if (!rumble || rumble->low_frequency != 0.25f || rumble->high_frequency != 0.75f)
    {
        std::fprintf(stderr, "[FAIL] IGameInputDevice::SetRumbleState did not reach the input hub\n");
        return 1;
    }

    // The XGameSave update must have been written through to the host save directory.
    bool save_found = false;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(scratch / "saves", ec))
    {
        if (entry.path().filename() == "progress.dat" && entry.file_size() == 22)
        {
            save_found = true;
        }
    }
    if (!save_found)
    {
        std::fprintf(stderr, "[FAIL] XGameSave blob progress.dat not persisted under %s\n",
                     (scratch / "saves").string().c_str());
        return 1;
    }
    std::filesystem::remove_all(scratch, ec);

    std::printf("[PASS] dummy_win64.exe loaded at 0x%016" PRIX64
                " (relocs=%zu), executed natively (XMem, XAsync/XTaskQueue, XUser, XPackage, XGameSave, PLS, XStore, DStorage, GameInput, AcpHal, xapu, XDSP), "
                "returned 0x%" PRIX64 "\n",
                mod->base_va, mod->parsed.relocations.size(), ret);
    return 0;
}
