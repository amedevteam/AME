// System DLLs GameOS ships that the vendored sysroot lacks; forwarded or stubbed here.

#include "xbox/hle_com.hpp"
#include "xbox/hle_modules.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <random>

namespace ame::xbox
{
    namespace
    {
        using Ntstatus = int32_t;
        constexpr Ntstatus kStatusSuccess = 0;
        constexpr Ntstatus kStatusInvalidParameter = static_cast<Ntstatus>(0xC000000D);
        constexpr Ntstatus kStatusInvalidHandle = static_cast<Ntstatus>(0xC0000008);

        constexpr int32_t kErrorSuccess = 0;
        constexpr int32_t kErrorInvalidFunction = 1;
        constexpr int32_t kErrorInvalidParameter = 87;
        constexpr uint32_t kMaximumAllowed = 0x02000000u;

        using ThreadStartRoutine = uint32_t(AME_WINABI*)(void* parameter);
        using RtlExitUserThread = void(AME_WINABI*)(uint32_t exit_status);

        // ntdll's process init looks this up as soon as a kernel32.dll is loadable. LdrpInitializeProcess calls it
        // once with run_process_init=1 (kernel32's own process init; there is none here) and RtlUserThreadStart
        // calls it with 0 for every thread: run the start routine, then exit the thread with its result.
        Ntstatus AME_WINABI hle_base_thread_init_thunk(uint32_t run_process_init, ThreadStartRoutine start,
                                                       void* parameter)
        {
            if (run_process_init != 0)
            {
                return kStatusSuccess;
            }
            static const auto exit_thread = [] {
                const auto& resolve = environment().resolve_guest_export;
                return reinterpret_cast<RtlExitUserThread>(resolve ? resolve("ntdll.dll", "RtlExitUserThread")
                                                                      : 0);
            }();
            const uint32_t status = callGuest(start, parameter);
            if (exit_thread)
            {
                callGuest(exit_thread, status);
            }
            AME_LOG_ERROR("kernel32", "BaseThreadInitThunk: ntdll!RtlExitUserThread unavailable");
            std::abort();
        }

        // LdrpInitializeProcess calls this unconditionally once kernel32 is loaded. A non-zero length is a per-user
        // Terminal Server Windows directory to add to the DLL search path; consoles have none.
        uint32_t AME_WINABI hle_termsrv_get_windows_directory_w(char16_t* /*buffer*/, uint32_t /*size*/)
        {
            return 0;
        }

        using RegOpenKeyExW = int32_t(AME_WINABI*)(uint64_t key, const char16_t* sub_key, uint32_t options,
                                                       uint32_t sam, uint64_t* result);

        // RegOpenKeyW is the only advapi32 registry export kernelbase does not carry: RegOpenKeyExW with
        // MAXIMUM_ALLOWED, except that a missing or empty subkey hands back `key` itself.
        int32_t AME_WINABI hle_reg_open_key_w(uint64_t key, const char16_t* sub_key, uint64_t* result)
        {
            if (!result)
            {
                return kErrorInvalidParameter;
            }
            if (!sub_key || *sub_key == u'\0')
            {
                *result = key;
                return kErrorSuccess;
            }
            static const auto open_ex = [] {
                const auto& resolve = environment().resolve_guest_export;
                return reinterpret_cast<RegOpenKeyExW>(resolve ? resolve("kernelbase.dll", "RegOpenKeyExW") : 0);
            }();
            if (!open_ex)
            {
                AME_LOG_WARN("advapi32", "RegOpenKeyW: kernelbase!RegOpenKeyExW is not loaded");
                return kErrorInvalidFunction;
            }
            return callGuest(open_ex, key, sub_key, 0u, kMaximumAllowed, result);
        }

        void fillRandom(uint8_t* buffer, uint32_t size)
        {
            std::random_device rng;
            for (uint32_t i = 0; i < size; i += sizeof(uint32_t))
            {
                const uint32_t word = rng();
                std::memcpy(buffer + i, &word, std::min<uint32_t>(sizeof(word), size - i));
            }
        }

        // RtlGenRandom; ucrtbase's rand_s aborts the process when it cannot find it.
        uint8_t AME_WINABI hle_system_function036(uint8_t* buffer, uint32_t size)
        {
            if (!buffer && size != 0)
            {
                return 0;
            }
            fillRandom(buffer, size);
            return 1;
        }

        constexpr int32_t kRpcSOk = 0;
        constexpr int32_t kRpcSInvalidArg = 87;

        // Random (version 4) UUIDs; UuidCreateSequential's MAC-based form is not observable to titles.
        int32_t AME_WINABI hle_uuid_create(Guid* uuid)
        {
            if (!uuid)
            {
                return kRpcSInvalidArg;
            }
            fillRandom(reinterpret_cast<uint8_t*>(uuid), sizeof(*uuid));
            uuid->data3 = static_cast<uint16_t>((uuid->data3 & 0x0FFFu) | 0x4000u);
            uuid->data4[0] = static_cast<uint8_t>((uuid->data4[0] & 0x3Fu) | 0x80u);
            return kRpcSOk;
        }

        constexpr uint32_t kBcryptUseSystemPreferredRng = 0x00000002u;

        struct BcryptAlgorithm
        {
            uint32_t magic{kMagic};
            static constexpr uint32_t kMagic = 0x474C4142u; // 'BALG'
        };

        bool isAlgorithm(const BcryptAlgorithm* alg) noexcept
        {
            return alg && alg->magic == BcryptAlgorithm::kMagic;
        }

        Ntstatus AME_WINABI hle_bcrypt_open_algorithm_provider(BcryptAlgorithm** algorithm, const char16_t* alg_id,
                                                               const char16_t* /*implementation*/, uint32_t /*flags*/)
        {
            if (!algorithm || !alg_id)
            {
                return kStatusInvalidParameter;
            }
            // Only the RNG provider is ever used for anything here; other algorithms get a handle too so that
            // probing callers proceed, and fail at the operation they actually need.
            *algorithm = new BcryptAlgorithm{};
            return kStatusSuccess;
        }

        Ntstatus AME_WINABI hle_bcrypt_close_algorithm_provider(BcryptAlgorithm* algorithm, uint32_t /*flags*/)
        {
            if (!isAlgorithm(algorithm))
            {
                return kStatusInvalidHandle;
            }
            algorithm->magic = 0;
            delete algorithm;
            return kStatusSuccess;
        }

        Ntstatus AME_WINABI hle_bcrypt_gen_random(BcryptAlgorithm* algorithm, uint8_t* buffer, uint32_t size,
                                                  uint32_t flags)
        {
            if ((flags & kBcryptUseSystemPreferredRng) == 0 && !isAlgorithm(algorithm))
            {
                return kStatusInvalidHandle;
            }
            if (!buffer && size != 0)
            {
                return kStatusInvalidParameter;
            }
            fillRandom(buffer, size);
            return kStatusSuccess;
        }

        // MMCSS only boosts scheduling priority; the task handle is opaque and never dereferenced by callers.
        uint64_t AME_WINABI hle_av_set_mm_thread_characteristics_a(const char* task_name, uint32_t* task_index)
        {
            static std::atomic<uint32_t> next_index{1};
            if (!task_name || !task_index)
            {
                return 0;
            }
            if (*task_index == 0)
            {
                *task_index = next_index.fetch_add(1);
            }
            return 0x4D4D0000u | (*task_index & 0xFFFFu);
        }

        int32_t AME_WINABI hleAvRevertMmThreadCharacteristics(uint64_t task)
        {
            return task != 0 ? 1 : 0;
        }

        int32_t AME_WINABI hle_av_set_mm_thread_priority(uint64_t task, int32_t /*priority*/)
        {
            return task != 0 ? 1 : 0;
        }
    } // namespace

    void registerSystemDllExports(HleRegistry& reg)
    {
        reg.registerSystemDll("kernel32.dll", {"kernel32legacy.dll", "kernelbase.dll", "ntdll.dll"});
        reg.registerExport("kernel32.dll", "BaseThreadInitThunk", entryAddr<&hle_base_thread_init_thunk>());
        reg.registerExport("kernel32.dll", "TermsrvGetWindowsDirectoryW",
                            entryAddr<&hle_termsrv_get_windows_directory_w>());
        reg.registerSystemDll("advapi32.dll", {"kernelbase.dll", "ntdll.dll"});
        reg.registerExport("advapi32.dll", "RegOpenKeyW", entryAddr<&hle_reg_open_key_w>());
        reg.registerExport("advapi32.dll", "SystemFunction036", entryAddr<&hle_system_function036>());

        reg.registerExport("rpcrt4.dll", "UuidCreate", entryAddr<&hle_uuid_create>());
        reg.registerExport("rpcrt4.dll", "UuidCreateSequential", entryAddr<&hle_uuid_create>());

        reg.registerExport("bcrypt.dll", "BCryptOpenAlgorithmProvider",
                            entryAddr<&hle_bcrypt_open_algorithm_provider>());
        reg.registerExport("bcrypt.dll", "BCryptCloseAlgorithmProvider",
                            entryAddr<&hle_bcrypt_close_algorithm_provider>());
        reg.registerExport("bcrypt.dll", "BCryptGenRandom", entryAddr<&hle_bcrypt_gen_random>());

        reg.registerExport("avrt.dll", "AvSetMmThreadCharacteristicsA",
                            entryAddr<&hle_av_set_mm_thread_characteristics_a>());
        reg.registerExport("avrt.dll", "AvRevertMmThreadCharacteristics",
                            entryAddr<&hleAvRevertMmThreadCharacteristics>());
        reg.registerExport("avrt.dll", "AvSetMmThreadPriority", entryAddr<&hle_av_set_mm_thread_priority>());

        // Imported but not implemented yet: every symbol becomes a logging stub.
        for (const char* dll :
             {"crypt32.dll", "winhttp.dll", "rpcrt4.dll", "oleaut32.dll", "mfplat.dll", "mfreadwrite.dll",
              "mmdevapi.dll"})
        {
            reg.registerSystemDll(dll);
        }
    }
} // namespace ame::xbox
