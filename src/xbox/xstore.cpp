// XStore: an offline console that owns the full game and no add-ons. Calls that need the store service fail as
// they do without a network connection.

#include "xbox/xgameruntime_areas.hpp"
#include "xbox/hle_modules.hpp"
#include "xbox/xasync.hpp"

#include "common/byte_writer.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <string>

namespace ame::xbox
{
    namespace
    {
        using SelfT = HleObject*;

        constexpr Hresult kHrStoreNetworkError = static_cast<Hresult>(0x89245301); // E_GAMESTORE_NETWORK_ERROR
        // E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER (xstoreacquirelicenseforpackageasync.md)
        constexpr Hresult kHrNoPackageIdentifier = static_cast<Hresult>(0x89245208);

        constexpr size_t kStoreSkuIdSize = 18;       // STORE_SKU_ID_SIZE
        constexpr size_t kTrialUniqueIdMaxSize = 64; // TRIAL_UNIQUE_ID_MAX_SIZE
        constexpr size_t kInAppOfferTokenMaxSize = 64; // IN_APP_OFFER_TOKEN_MAX_SIZE
        constexpr size_t kPackageIdentifierMaxLength = 33; // XPACKAGE_IDENTIFIER_MAX_LENGTH
        // The SKU of a full game license: the console reports "<StoreId>/0010".
        constexpr std::string_view kFullGameSku = "/0010";

        // XStoreGameLicense (XStore.h)
        struct XstoreGameLicense
        {
            char sku_store_id[kStoreSkuIdSize];
            bool is_active;
            bool is_trial_owned_by_this_user;
            bool is_disc_license;
            bool is_trial;
            uint32_t trial_time_remaining_in_seconds;
            char trial_unique_id[kTrialUniqueIdMaxSize];
            int64_t expiration_date; // time_t
        };
        static_assert(sizeof(XstoreGameLicense) == 104);
        static_assert(offsetof(XstoreGameLicense, is_active) == 18);
        static_assert(offsetof(XstoreGameLicense, is_trial) == 21);
        static_assert(offsetof(XstoreGameLicense, trial_time_remaining_in_seconds) == 24);
        static_assert(offsetof(XstoreGameLicense, trial_unique_id) == 28);
        static_assert(offsetof(XstoreGameLicense, expiration_date) == 96);

        // XStoreAddonLicense (XStore.h); none are owned, so only its size matters.
        struct XstoreAddonLicense
        {
            char sku_store_id[kStoreSkuIdSize];
            char in_app_offer_token[kInAppOfferTokenMaxSize];
            bool is_active;
            int64_t expiration_date;
        };
        static_assert(sizeof(XstoreAddonLicense) == 96);

        // XStoreContextHandle, XStoreProductQueryHandle and XStoreLicenseHandle are opaque to the title.
        struct StoreObject
        {
            uint32_t magic;
        };
        StoreObject g_context{0x58435453};         // 'STCX'
        StoreObject g_empty_query{0x51505453};     // 'STPQ'
        StoreObject g_game_package_license{0x4C505453}; // 'STPL'
        StoreObject g_unowned_license{0x4C555453};  // 'STUL'

        std::atomic<uint64_t> g_next_token{1};

        const char kGameLicenseIdentity[] = "XStoreQueryGameLicenseAsync";
        const char kAddOnLicensesIdentity[] = "XStoreQueryAddOnLicensesAsync";
        const char kAssociatedProductsIdentity[] = "XStoreQueryAssociatedProductsAsync";
        const char kEntitledProductsIdentity[] = "XStoreQueryEntitledProductsAsync";
        const char kPackageLicenseIdentity[] = "XStoreAcquireLicenseForPackageAsync";
        const char kDurablesLicenseIdentity[] = "XStoreAcquireLicenseForDurablesAsync";

        bool isContext(const void* handle)
        {
            return handle == &g_context;
        }

        bool isLicense(const void* handle)
        {
            return handle == &g_game_package_license || handle == &g_unowned_license;
        }

        XstoreGameLicense gameLicense()
        {
            XstoreGameLicense license{};
            const std::string sku = environment().store_id + std::string(kFullGameSku);
            std::memcpy(license.sku_store_id, sku.data(), std::min(sku.size(), sizeof(license.sku_store_id) - 1));
            license.is_active = true;
            return license;
        }

        // Starts an async call that completes with `handle` as its payload, as the *Result APIs that return a
        // handle copy it out.
        Hresult beginHandleResult(XasyncBlock* block, const char* identity, void* handle)
        {
            return xasyncBeginHostWork(block, identity, identity, [handle](std::vector<uint8_t>& out) {
                out.resize(sizeof(handle));
                std::memcpy(out.data(), &handle, sizeof(handle));
                return kHrOk;
            });
        }

        Hresult handleResult(XasyncBlock* block, const char* identity, void** handle)
        {
            if (!handle)
            {
                return kHrInvalidArg;
            }
            *handle = nullptr;
            return xasyncGetResult(block, identity, sizeof(*handle), handle, nullptr);
        }

        // Calls that need the store service complete with its offline error; their Result APIs report it.
        Hresult beginOffline(XasyncBlock* block, const char* name)
        {
            return xasyncBeginHostWork(block, name, name, [](std::vector<uint8_t>&) {
                return kHrStoreNetworkError;
            });
        }

        Hresult AME_WINABI store_create_context(SelfT, const void* user, void** context)
        {
            if (!context)
            {
                return kHrInvalidArg;
            }
            if (user && !xuserIsValidHandle(user))
            {
                *context = nullptr;
                return kHrInvalidArg;
            }
            *context = &g_context;
            return kHrOk;
        }

        void AME_WINABI store_close_context(SelfT, void*) {}

        Hresult AME_WINABI store_query_associated_products_async(SelfT, void* context, uint32_t, uint32_t,
                                                                 XasyncBlock* block)
        {
            if (!isContext(context))
            {
                return kHrInvalidArg;
            }
            return beginHandleResult(block, kAssociatedProductsIdentity, &g_empty_query);
        }

        Hresult AME_WINABI store_query_associated_products_result(SelfT, XasyncBlock* block, void** query)
        {
            return handleResult(block, kAssociatedProductsIdentity, query);
        }

        Hresult AME_WINABI store_query_products_async(SelfT, void*, uint32_t, const char**, size_t, const char**,
                                                      size_t, XasyncBlock* block)
        {
            return beginOffline(block, "XStoreQueryProductsAsync");
        }

        Hresult AME_WINABI store_query_entitled_products_async(SelfT, void* context, uint32_t, uint32_t,
                                                               XasyncBlock* block)
        {
            if (!isContext(context))
            {
                return kHrInvalidArg;
            }
            return beginHandleResult(block, kEntitledProductsIdentity, &g_empty_query);
        }

        Hresult AME_WINABI store_query_entitled_products_result(SelfT, XasyncBlock* block, void** query)
        {
            return handleResult(block, kEntitledProductsIdentity, query);
        }

        Hresult AME_WINABI store_query_product_for_current_game_async(SelfT, void*, XasyncBlock* block)
        {
            return beginOffline(block, "XStoreQueryProductForCurrentGameAsync");
        }

        Hresult AME_WINABI store_query_product_for_package_async(SelfT, void*, uint32_t, const char*,
                                                                 XasyncBlock* block)
        {
            return beginOffline(block, "XStoreQueryProductForPackageAsync");
        }

        // Product queries are always empty: no callbacks, no further pages.
        Hresult AME_WINABI store_enumerate_products_query(SelfT, void* query, void*, void* callback)
        {
            return query == &g_empty_query && callback ? kHrOk : kHrInvalidArg;
        }

        bool AME_WINABI store_products_query_has_more_pages(SelfT, void*)
        {
            return false;
        }

        void AME_WINABI store_close_products_query(SelfT, void*) {}

        Hresult AME_WINABI store_acquire_license_for_package_async(SelfT, void* context, const char* package,
                                                                   XasyncBlock* block)
        {
            if (!isContext(context) || !package)
            {
                return kHrInvalidArg;
            }
            if (xpackageCurrentIdentifier() != package)
            {
                // No DLC package is installed.
                return xasyncBeginHostWork(block, kPackageLicenseIdentity, kPackageLicenseIdentity,
                                              [](std::vector<uint8_t>&) { return kHrNoPackageIdentifier; });
            }
            return beginHandleResult(block, kPackageLicenseIdentity, &g_game_package_license);
        }

        Hresult AME_WINABI store_acquire_license_for_package_result(SelfT, XasyncBlock* block, void** license)
        {
            return handleResult(block, kPackageLicenseIdentity, license);
        }

        bool AME_WINABI store_is_license_valid(SelfT, const void* license)
        {
            return license == &g_game_package_license;
        }

        void AME_WINABI store_close_license(SelfT, void*) {}

        Hresult AME_WINABI store_can_acquire_license_async(SelfT, void*, const char*, XasyncBlock* block)
        {
            return beginOffline(block, "XStoreCanAcquireLicenseAsync");
        }

        Hresult AME_WINABI store_query_game_license_async(SelfT, void* context, XasyncBlock* block)
        {
            if (!isContext(context))
            {
                return kHrInvalidArg;
            }
            return xasyncBeginHostWork(block, kGameLicenseIdentity, kGameLicenseIdentity,
                                          [](std::vector<uint8_t>& out) {
                                              const XstoreGameLicense license = gameLicense();
                                              out.resize(sizeof(license));
                                              std::memcpy(out.data(), &license, sizeof(license));
                                              return kHrOk;
                                          });
        }

        Hresult AME_WINABI store_query_game_license_result(SelfT, XasyncBlock* block, XstoreGameLicense* license)
        {
            if (!license)
            {
                return kHrInvalidArg;
            }
            return xasyncGetResult(block, kGameLicenseIdentity, sizeof(*license), license, nullptr);
        }

        // No add-on is owned: the call completes without a payload and the count is 0.
        Hresult AME_WINABI store_query_add_on_licenses_async(SelfT, void* context, XasyncBlock* block)
        {
            if (!isContext(context))
            {
                return kHrInvalidArg;
            }
            return xasyncBeginHostWork(block, kAddOnLicensesIdentity, kAddOnLicensesIdentity,
                                          [](std::vector<uint8_t>&) { return kHrOk; });
        }

        Hresult AME_WINABI store_query_add_on_licenses_result_count(SelfT, XasyncBlock* block, uint32_t* count)
        {
            if (!count)
            {
                return kHrInvalidArg;
            }
            *count = 0;
            return xasyncGetStatus(block, false);
        }

        Hresult AME_WINABI store_query_add_on_licenses_result(SelfT, XasyncBlock* block, uint32_t count,
                                                              XstoreAddonLicense*)
        {
            const Hresult hr = xasyncGetStatus(block, false);
            if (hr != kHrOk)
            {
                return hr;
            }
            return count == 0 ? kHrOk : kHrInvalidArg;
        }

        Hresult AME_WINABI store_consumable_balance_async(SelfT, void*, const char*, XasyncBlock* block)
        {
            return beginOffline(block, "XStoreQueryConsumableBalanceRemainingAsync");
        }

        // trackingId is a GUID passed by value, which the Windows x64 ABI passes by reference.
        Hresult AME_WINABI store_report_consumable_async(SelfT, void*, const char*, uint32_t, const Guid*,
                                                         XasyncBlock* block)
        {
            return beginOffline(block, "XStoreReportConsumableFulfillmentAsync");
        }

        Hresult AME_WINABI store_get_user_id_async(SelfT, void*, const char*, const char*, XasyncBlock* block)
        {
            return beginOffline(block, "XStoreGetUserCollectionsId/PurchaseIdAsync");
        }

        Hresult AME_WINABI store_query_license_token_async(SelfT, void*, const char**, size_t, const char*,
                                                           XasyncBlock* block)
        {
            return beginOffline(block, "XStoreQueryLicenseTokenAsync");
        }

        // The Result / ResultSize APIs of the offline calls: (async, out...) reports the call's error.
        Hresult AME_WINABI store_offline_result(SelfT, XasyncBlock* block, void*)
        {
            return xasyncGetStatus(block, false);
        }

        Hresult AME_WINABI store_offline_string_result(SelfT, XasyncBlock* block, size_t, char*)
        {
            return xasyncGetStatus(block, false);
        }

        Hresult AME_WINABI store_query_package_identifier(SelfT, const char* store_id, size_t size, char* buffer)
        {
            if (!store_id || !buffer || size < kPackageIdentifierMaxLength)
            {
                return kHrInvalidArg;
            }
            const auto& own = environment().store_id;
            if (own.empty() || own != store_id)
            {
                return kHrInvalidArg; // no installed package for this store id
            }
            return copyStringOut(xpackageCurrentIdentifier(), size, buffer, nullptr);
        }

        // The game license never changes and no package license is lost, so the callbacks never run.
        Hresult AME_WINABI store_register_license_event(SelfT, void* handle, void*, void*, void* callback,
                                                        uint64_t* token)
        {
            if (!token || !callback || !(isContext(handle) || isLicense(handle)))
            {
                return kHrInvalidArg;
            }
            *token = g_next_token.fetch_add(1);
            return kHrOk;
        }

        bool AME_WINABI store_unregister_license_event(SelfT, void*, uint64_t, bool)
        {
            return true;
        }

        // The title only asks for durables without a package (add-ons), none of which are owned: the license
        // comes back but is not valid.
        Hresult AME_WINABI store_acquire_license_for_durables_async(SelfT, void* context, const char* store_id,
                                                                    XasyncBlock* block)
        {
            if (!isContext(context) || !store_id)
            {
                return kHrInvalidArg;
            }
            return beginHandleResult(block, kDurablesLicenseIdentity, &g_unowned_license);
        }

        Hresult AME_WINABI store_acquire_license_for_durables_result(SelfT, XasyncBlock* block, void** license)
        {
            return handleResult(block, kDurablesLicenseIdentity, license);
        }
    } // namespace

    HleObject* xstoreRuntimeObject()
    {
        // Slot order is XStore.h declaration order, starting at 0x18; GTA 6's call sites agree up to 0x150 and
        // from 0x208 on. Its UI calls (0x188, 0x1A8, 0x258) do not line up with the header and stay unserved.
        static const auto table = [] {
            auto t = makeVtable<77>();
            t[0x18 / 8] = entryAddr<&store_create_context>();
            t[0x20 / 8] = entryAddr<&store_close_context>();
            t[0x28 / 8] = entryAddr<&store_query_associated_products_async>();
            t[0x30 / 8] = entryAddr<&store_query_associated_products_result>();
            t[0x38 / 8] = entryAddr<&store_query_products_async>();
            t[0x40 / 8] = entryAddr<&store_offline_result>();
            t[0x48 / 8] = entryAddr<&store_query_entitled_products_async>();
            t[0x50 / 8] = entryAddr<&store_query_entitled_products_result>();
            t[0x58 / 8] = entryAddr<&store_query_product_for_current_game_async>();
            t[0x60 / 8] = entryAddr<&store_offline_result>();
            t[0x68 / 8] = entryAddr<&store_query_product_for_package_async>();
            t[0x70 / 8] = entryAddr<&store_offline_result>();
            t[0x78 / 8] = entryAddr<&store_enumerate_products_query>();
            t[0x80 / 8] = entryAddr<&store_products_query_has_more_pages>();
            t[0x98 / 8] = entryAddr<&store_close_products_query>();
            t[0xA0 / 8] = entryAddr<&store_acquire_license_for_package_async>();
            t[0xA8 / 8] = entryAddr<&store_acquire_license_for_package_result>();
            t[0xB0 / 8] = entryAddr<&store_is_license_valid>();
            t[0xB8 / 8] = entryAddr<&store_close_license>();
            t[0xC0 / 8] = entryAddr<&store_can_acquire_license_async>(); // ...ForStoreIdAsync
            t[0xC8 / 8] = entryAddr<&store_offline_result>();
            t[0xD0 / 8] = entryAddr<&store_can_acquire_license_async>(); // ...ForPackageAsync
            t[0xD8 / 8] = entryAddr<&store_offline_result>();
            t[0xE0 / 8] = entryAddr<&store_query_game_license_async>();
            t[0xE8 / 8] = entryAddr<&store_query_game_license_result>();
            t[0xF0 / 8] = entryAddr<&store_query_add_on_licenses_async>();
            t[0xF8 / 8] = entryAddr<&store_query_add_on_licenses_result_count>();
            t[0x100 / 8] = entryAddr<&store_query_add_on_licenses_result>();
            t[0x108 / 8] = entryAddr<&store_consumable_balance_async>();
            t[0x110 / 8] = entryAddr<&store_offline_result>();
            t[0x118 / 8] = entryAddr<&store_report_consumable_async>();
            t[0x120 / 8] = entryAddr<&store_offline_result>();
            t[0x128 / 8] = entryAddr<&store_get_user_id_async>(); // XStoreGetUserCollectionsIdAsync
            t[0x130 / 8] = entryAddr<&store_offline_result>();
            t[0x138 / 8] = entryAddr<&store_offline_string_result>();
            t[0x140 / 8] = entryAddr<&store_get_user_id_async>(); // XStoreGetUserPurchaseIdAsync
            t[0x148 / 8] = entryAddr<&store_offline_result>();
            t[0x150 / 8] = entryAddr<&store_offline_string_result>();
            t[0x158 / 8] = entryAddr<&store_query_license_token_async>();
            t[0x160 / 8] = entryAddr<&store_offline_result>();
            t[0x168 / 8] = entryAddr<&store_offline_string_result>();
            t[0x208 / 8] = entryAddr<&store_query_package_identifier>();
            t[0x210 / 8] = entryAddr<&store_register_license_event>();   // XStoreRegisterGameLicenseChanged
            t[0x218 / 8] = entryAddr<&store_unregister_license_event>();
            t[0x220 / 8] = entryAddr<&store_register_license_event>();   // XStoreRegisterPackageLicenseLost
            t[0x228 / 8] = entryAddr<&store_unregister_license_event>();
            t[0x238 / 8] = entryAddr<&store_acquire_license_for_durables_async>();
            t[0x240 / 8] = entryAddr<&store_acquire_license_for_durables_result>();
            return t;
        }();
        static HleObject obj{table.data(), "store"};
        return &obj;
    }
} // namespace ame::xbox
