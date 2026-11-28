#include "xbox/hle_com.hpp"
#include "xbox/hle_modules.hpp"

#include "nt/nt_structs.hpp"

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>

namespace ame::xbox
{
    namespace
    {
        constexpr Hresult kHrRpcChangedMode = static_cast<Hresult>(0x80010106);
        constexpr uint32_t kCoinitApartmentThreaded = 0x2;

        // CoInitializeEx state of the calling thread.
        struct ApartmentState
        {
            uint32_t init_count{};
            bool multithreaded{};
        };
        thread_local ApartmentState t_apartment{};

        Hresult AME_WINABI hle_co_initialize_ex(void* /*reserved*/, uint32_t coinit)
        {
            const bool mta = (coinit & kCoinitApartmentThreaded) == 0;
            if (t_apartment.init_count != 0)
            {
                if (t_apartment.multithreaded != mta)
                {
                    return kHrRpcChangedMode;
                }
                ++t_apartment.init_count;
                return kHrFalse;
            }
            t_apartment.init_count = 1;
            t_apartment.multithreaded = mta;
            return kHrOk;
        }

        void AME_WINABI hle_co_uninitialize()
        {
            if (t_apartment.init_count != 0)
            {
                --t_apartment.init_count;
            }
        }

        void* AME_WINABI hle_co_task_mem_alloc(size_t size)
        {
            return std::malloc(size == 0 ? 1 : size);
        }

        void* AME_WINABI hleCoTaskMemRealloc(void* block, size_t size)
        {
            return std::realloc(block, size == 0 ? 1 : size);
        }

        void AME_WINABI hle_co_task_mem_free(void* block)
        {
            std::free(block);
        }

        Hresult AME_WINABI hle_prop_variant_clear(nt::Propvariant64* pv)
        {
            if (!pv)
            {
                return kHrOk;
            }
            switch (pv->vt)
            {
            case nt::kVtLpstr:
            case nt::kVtLpwstr:
            case nt::kVtClsid:
                std::free(reinterpret_cast<void*>(pv->pointer));
                break;
            case nt::kVtBlob:
                std::free(reinterpret_cast<void*>(pv->blob.data));
                break;
            case nt::kVtUnknown:
            case nt::kVtDispatch:
                if (pv->pointer != 0)
                {
                    using ReleaseFn = uint32_t(AME_WINABI*)(void* self);
                    auto* self = reinterpret_cast<void*>(pv->pointer);
                    const auto* vtable = *static_cast<const uint64_t* const*>(self);
                    callGuest(reinterpret_cast<ReleaseFn>(vtable[2]), self);
                }
                break;
            default:
                if (pv->vt == nt::kVtBstr || (pv->vt & nt::kVtVector) != 0)
                {
                    AME_LOG_WARN("combase", "PropVariantClear: VARTYPE 0x%X contents leaked", pv->vt);
                }
                break;
            }
            *pv = nt::Propvariant64{};
            return kHrOk;
        }

        Hresult AME_WINABI hle_co_create_guid(Guid* out)
        {
            if (!out)
            {
                return kHrInvalidArg;
            }
            std::random_device rng;
            uint32_t words[4];
            for (auto& w : words)
            {
                w = rng();
            }
            std::memcpy(out, words, sizeof(*out));
            // RFC 4122 version 4, variant 1: what UuidCreate produces.
            out->data3 = static_cast<uint16_t>((out->data3 & 0x0FFFu) | 0x4000u);
            out->data4[0] = static_cast<uint8_t>((out->data4[0] & 0x3Fu) | 0x80u);
            return kHrOk;
        }

        int32_t AME_WINABI hle_string_from_guid2(const Guid* g, char16_t* out, int32_t capacity)
        {
            constexpr int32_t kChars = 39; // "{8-4-4-4-12}" plus NUL
            if (!g || !out || capacity < kChars)
            {
                return 0;
            }
            const std::string text = "{" + formatGuid(*g) + "}";
            for (size_t i = 0; i < text.size(); ++i)
            {
                out[i] = static_cast<char16_t>(std::toupper(static_cast<unsigned char>(text[i])));
            }
            out[text.size()] = u'\0';
            return kChars;
        }

        Hresult AME_WINABI hle_co_create_instance(const Guid* clsid, void* /*outer*/, uint32_t /*context*/,
                                                  const Guid* iid, void** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            *out = nullptr;
            if (!clsid || !iid)
            {
                return kHrInvalidArg;
            }
            if (const Hresult hr = mmdevapiCreateInstance(*clsid, *iid, out); hr != kHrClassNotRegistered)
            {
                return hr;
            }
            AME_LOG_WARN("combase", "CoCreateInstance: class {%s} (iid {%s}) is not registered",
                         formatGuid(*clsid).c_str(), formatGuid(*iid).c_str());
            return kHrClassNotRegistered;
        }
    } // namespace

    void registerCombaseExports(HleRegistry& reg)
    {
        constexpr std::string_view kDll = "combase.dll";
        reg.registerExport(kDll, "CoInitializeEx", entryAddr<&hle_co_initialize_ex>());
        reg.registerExport(kDll, "CoUninitialize", entryAddr<&hle_co_uninitialize>());
        reg.registerExport(kDll, "CoTaskMemAlloc", entryAddr<&hle_co_task_mem_alloc>());
        reg.registerExport(kDll, "CoTaskMemRealloc", entryAddr<&hleCoTaskMemRealloc>());
        reg.registerExport(kDll, "CoTaskMemFree", entryAddr<&hle_co_task_mem_free>());
        reg.registerExport(kDll, "PropVariantClear", entryAddr<&hle_prop_variant_clear>());
        reg.registerExport(kDll, "CoCreateGuid", entryAddr<&hle_co_create_guid>());
        reg.registerExport(kDll, "StringFromGUID2", entryAddr<&hle_string_from_guid2>());
        reg.registerExport(kDll, "CoCreateInstance", entryAddr<&hle_co_create_instance>());
    }
} // namespace ame::xbox
