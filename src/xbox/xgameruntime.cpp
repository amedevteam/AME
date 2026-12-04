// xgameruntime.dll: the GDK runtime APIs titles reach through QueryApiImpl.

#include "xbox/xgameruntime_areas.hpp"
#include "xbox/hle_modules.hpp"
#include "xbox/xasync.hpp"

#include "common/byte_writer.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <vector>

namespace ame::xbox
{
    namespace
    {
        using SelfT = HleObject*;

        std::atomic<uint64_t>& nextToken()
        {
            static std::atomic<uint64_t> token{1};
            return token;
        }

        constexpr Guid kUserProvider{0x01acd177, 0x91f9, 0x4763, {0xa3, 0x8e, 0xcc, 0xbb, 0x55, 0xce, 0x32, 0xe0}};
        constexpr Guid kUserIid{0xeb9bf948, 0x18dc, 0x4d82, {0xbb, 0xcc, 0x40, 0xe0, 0xa8, 0x09, 0xc4, 0xc0}};
        constexpr Guid kUserGamertagIid{0xcef4fac0, 0x7676, 0x4a94, {0xa1, 0x19, 0x4c, 0x43, 0xf9, 0xeb, 0x5b, 0x74}};

        constexpr Hresult kHrUserNotFound = static_cast<Hresult>(0x89245104); // E_GAMEUSER_USER_NOT_FOUND
        // HRESULT_FROM_WIN32(ERROR_NOT_FOUND): XUserFindUserByLocalId's documented miss, and XGameGetXboxTitleId
        // without a configured title id.
        constexpr Hresult kHrNotFound = static_cast<Hresult>(0x80070490);
        constexpr uint64_t kLocalUserXuid = 0x0009000000000001ULL;
        constexpr uint64_t kLocalUserId = 1;
        constexpr std::string_view kGamertag = "Player";
        constexpr uint32_t kUserStateSignedIn = 0;  // XUserState::SignedIn
        constexpr uint32_t kUserAgeGroupAdult = 3;  // XUserAgeGroup::Adult
        constexpr uint32_t kDenyReasonNone = 0;     // XUserPrivilegeDenyReason::None

        // XUserAddOptions
        constexpr uint32_t kUserAddDefaultSilently = 0x01;
        constexpr uint32_t kUserAddAllowGuests = 0x02;
        constexpr uint32_t kUserAddDefaultAllowingUi = 0x04;

        // XUserGamertagComponent
        enum class GamertagComponent : uint32_t
        {
            classic,
            modern,
            modern_suffix,
            unique_modern,
        };

        struct UserObject
        {
            uint32_t magic{0x52534155}; // 'UASR'
        };

        void* localUser()
        {
            static UserObject user{};
            return &user;
        }

        // XUserLocalId (XUser.h)
        struct XuserLocalId
        {
            uint64_t value;
        };
        static_assert(sizeof(XuserLocalId) == 8);

        const char kUserAddIdentity[] = "XUserAddAsync";

        Hresult AME_WINABI user_duplicate(SelfT, void* user, void** out)
        {
            if (user != localUser() || !out)
            {
                return kHrInvalidArg;
            }
            *out = user;
            return kHrOk;
        }
        void AME_WINABI user_close(SelfT, void*) {}
        int32_t AME_WINABI user_compare(SelfT, void* a, void* b)
        {
            return a == b ? 0 : (a < b ? -1 : 1);
        }
        Hresult AME_WINABI user_get_max_users(SelfT, uint32_t* max_users)
        {
            if (!max_users)
            {
                return kHrInvalidArg;
            }
            *max_users = 4;
            return kHrOk;
        }
        // Every add resolves to the one local user, as the silent default-user path does; there is no picker UI.
        Hresult AME_WINABI user_add_async(SelfT, uint32_t options, XasyncBlock* block)
        {
            // xuseraddresult.md: AllowGuests cannot be combined with AddDefaultUserSilently.
            constexpr uint32_t known = kUserAddDefaultSilently | kUserAddAllowGuests | kUserAddDefaultAllowingUi;
            AME_LOG_DEBUG("xuser", "XUserAddAsync(options 0x%X)", options);
            if (!block || (options & ~known) != 0 ||
                ((options & kUserAddDefaultSilently) && (options & kUserAddAllowGuests)))
            {
                return kHrInvalidArg;
            }
            return xasyncBeginHostWork(block, kUserAddIdentity, kUserAddIdentity, [](std::vector<uint8_t>& out) {
                void* user = localUser();
                out.resize(sizeof(user));
                std::memcpy(out.data(), &user, sizeof(user));
                return kHrOk;
            });
        }
        Hresult AME_WINABI user_add_result(SelfT, XasyncBlock* block, void** user)
        {
            if (!user)
            {
                return kHrInvalidArg;
            }
            const Hresult hr = xasyncGetResult(block, kUserAddIdentity, sizeof(void*), user, nullptr);
            AME_HLE_TRACE("XUserAddResult", 0, static_cast<uint32_t>(hr), "XUserAddResult -> 0x%08X",
                          static_cast<uint32_t>(hr));
            return hr;
        }
        Hresult AME_WINABI user_get_local_id(SelfT, void* user, XuserLocalId* out)
        {
            if (user != localUser())
            {
                return kHrInvalidArg;
            }
            return copyStructOut(out, sizeof(*out), XuserLocalId{.value = kLocalUserId}) ? kHrOk : kHrInvalidArg;
        }
        Hresult AME_WINABI user_find_by_local_id(SelfT, XuserLocalId id, void** out)
        {
            if (!out)
            {
                return kHrInvalidArg;
            }
            AME_HLE_TRACE("XUserFindUserByLocalId", id.value, id.value == kLocalUserId,
                          "XUserFindUserByLocalId(%llu) -> %s", static_cast<unsigned long long>(id.value),
                          id.value == kLocalUserId ? "found" : "not found");
            if (id.value != kLocalUserId)
            {
                return kHrNotFound;
            }
            *out = localUser();
            return kHrOk;
        }
        Hresult AME_WINABI user_get_id(SelfT, void* user, uint64_t* xuid)
        {
            if (user != localUser() || !xuid)
            {
                return kHrInvalidArg;
            }
            *xuid = kLocalUserXuid;
            return kHrOk;
        }
        Hresult AME_WINABI user_find_by_id(SelfT, uint64_t xuid, void** out)
        {
            if (!out)
            {
                return kHrInvalidArg;
            }
            AME_HLE_TRACE("XUserFindUserById", xuid, xuid == kLocalUserXuid, "XUserFindUserById(0x%llX) -> %s",
                          static_cast<unsigned long long>(xuid), xuid == kLocalUserXuid ? "found" : "not found");
            if (xuid != kLocalUserXuid)
            {
                return kHrUserNotFound;
            }
            *out = localUser();
            return kHrOk;
        }
        Hresult AME_WINABI user_get_is_guest(SelfT, void* user, bool* is_guest)
        {
            if (user != localUser() || !is_guest)
            {
                return kHrInvalidArg;
            }
            *is_guest = false;
            return kHrOk;
        }
        Hresult AME_WINABI user_get_state(SelfT, void* user, uint32_t* state)
        {
            if (user != localUser() || !state)
            {
                return kHrInvalidArg;
            }
            *state = kUserStateSignedIn;
            AME_HLE_TRACE("XUserGetState", 0, 0, "XUserGetState -> SignedIn");
            return kHrOk;
        }
        Hresult AME_WINABI user_get_gamertag(SelfT, void* user, GamertagComponent component, size_t size,
                                             char* buffer, size_t* used)
        {
            if (user != localUser() || component > GamertagComponent::unique_modern)
            {
                return kHrInvalidArg;
            }
            // The local user has no modern suffix, so that component is the empty string.
            return copyStringOut(component == GamertagComponent::modern_suffix ? std::string_view{} : kGamertag, size,
                                   buffer, used);
        }
        Hresult AME_WINABI user_get_age_group(SelfT, void* user, uint32_t* group)
        {
            if (user != localUser() || !group)
            {
                return kHrInvalidArg;
            }
            *group = kUserAgeGroupAdult;
            return kHrOk;
        }
        Hresult AME_WINABI user_check_privilege(SelfT, void* user, uint32_t /*options*/, uint32_t privilege,
                                                bool* has_privilege, uint32_t* deny_reason)
        {
            if (user != localUser() || !has_privilege)
            {
                return kHrInvalidArg;
            }
            *has_privilege = true;
            AME_HLE_TRACE("XUserCheckPrivilege", privilege, 1, "XUserCheckPrivilege(%u) -> granted", privilege);
            if (deny_reason)
            {
                *deny_reason = kDenyReasonNone;
            }
            return kHrOk;
        }
        const char kResolvePrivilegeIdentity[] = "XUserResolvePrivilegeWithUiAsync";
        const char kTokenAndSignatureIdentity[] = "XUserGetTokenAndSignatureAsync";
        // AM_E_XSTS_SERVICE_UNAVAILABLE (xusergettokenandsignatureresult.md): there is no token service offline.
        constexpr Hresult kHrTokenServiceUnavailable = static_cast<Hresult>(0x87DD0033);

        // The local user already holds every privilege, so there is nothing for the UI to resolve.
        Hresult AME_WINABI user_resolve_privilege_async(SelfT, void* user, uint32_t /*options*/,
                                                        uint32_t /*privilege*/, XasyncBlock* block)
        {
            if (user != localUser() || !block)
            {
                return kHrInvalidArg;
            }
            return xasyncBeginHostWork(block, kResolvePrivilegeIdentity, kResolvePrivilegeIdentity,
                                          [](std::vector<uint8_t>&) { return kHrOk; });
        }
        Hresult AME_WINABI user_resolve_privilege_result(SelfT, XasyncBlock* block)
        {
            return xasyncGetStatus(block, false);
        }
        Hresult AME_WINABI user_token_and_signature_async(SelfT, void* user, uint32_t /*options*/,
                                                          const char* method, const char* url, size_t header_count,
                                                          const void* headers, size_t body_size, const void* body,
                                                          XasyncBlock* block)
        {
            if (user != localUser() || !method || !url || !block || (header_count && !headers) ||
                (body_size && !body))
            {
                return kHrInvalidArg;
            }
            return xasyncBeginHostWork(block, kTokenAndSignatureIdentity, kTokenAndSignatureIdentity,
                                          [](std::vector<uint8_t>&) { return kHrTokenServiceUnavailable; });
        }
        Hresult AME_WINABI user_token_and_signature_result_size(SelfT, XasyncBlock* block, size_t* size)
        {
            return xasyncGetResultSize(block, size);
        }
        Hresult AME_WINABI user_token_and_signature_result(SelfT, XasyncBlock* block, size_t size, void* buffer,
                                                           void** data, size_t* used)
        {
            if (!data)
            {
                return kHrInvalidArg;
            }
            *data = nullptr;
            // The call always fails, so this only reports its HRESULT.
            return xasyncGetResult(block, kTokenAndSignatureIdentity, size, buffer, used);
        }

        // Change events never fire offline; registration only hands out a token.
        Hresult AME_WINABI user_register_change(SelfT, void* /*queue*/, void* /*context*/, void* callback,
                                                uint64_t* token)
        {
            if (!callback || !token)
            {
                return kHrInvalidArg;
            }
            *token = nextToken().fetch_add(1);
            AME_LOG_DEBUG("xuser", "XUserRegisterForChangeEvent -> token %llu", static_cast<unsigned long long>(*token));
            return kHrOk;
        }
        bool AME_WINABI user_unregister_change(SelfT, uint64_t /*token*/, bool /*wait*/)
        {
            return true;
        }

        HleObject* userObjectMain()
        {
            static const auto table = [] {
                auto t = makeVtable<35>();
                t[0x18 / 8] = entryAddr<&user_duplicate>();
                t[0x20 / 8] = entryAddr<&user_close>();
                t[0x28 / 8] = entryAddr<&user_compare>();
                t[0x30 / 8] = entryAddr<&user_get_max_users>();
                t[0x38 / 8] = entryAddr<&user_add_async>();
                t[0x40 / 8] = entryAddr<&user_add_result>();
                t[0x48 / 8] = entryAddr<&user_get_local_id>();
                t[0x50 / 8] = entryAddr<&user_find_by_local_id>();
                t[0x58 / 8] = entryAddr<&user_get_id>();
                t[0x60 / 8] = entryAddr<&user_find_by_id>();
                t[0x68 / 8] = entryAddr<&user_get_is_guest>();
                t[0x70 / 8] = entryAddr<&user_get_state>();
                t[0x78 / 8] = entryAddr<&user_get_gamertag>();
                t[0x98 / 8] = entryAddr<&user_get_age_group>();
                t[0xA0 / 8] = entryAddr<&user_check_privilege>();
                t[0xA8 / 8] = entryAddr<&user_resolve_privilege_async>();
                t[0xB0 / 8] = entryAddr<&user_resolve_privilege_result>();
                t[0xB8 / 8] = entryAddr<&user_token_and_signature_async>();
                t[0xC0 / 8] = entryAddr<&user_token_and_signature_result_size>();
                t[0xC8 / 8] = entryAddr<&user_token_and_signature_result>();
                t[0x108 / 8] = entryAddr<&user_register_change>();
                t[0x110 / 8] = entryAddr<&user_unregister_change>();
                return t;
            }();
            static HleObject obj{table.data(), "user"};
            return &obj;
        }

        HleObject* userObjectGamertag()
        {
            static const auto table = [] {
                auto t = makeVtable<4>();
                t[0x18 / 8] = entryAddr<&user_get_gamertag>();
                return t;
            }();
            static HleObject obj{table.data(), "user gamertag"};
            return &obj;
        }

        constexpr Guid kSystemProvider{0xe349bd1a, 0xfc20, 0x4e40, {0xb9, 0x9c, 0x41, 0x78, 0xcc, 0x6b, 0x40, 0x9f}};
        constexpr Guid kSystemIid{0x6fd71f09, 0x7513, 0x49f0, {0x89, 0xbc, 0xbf, 0xaf, 0x5d, 0xf6, 0xf8, 0x52}};
        constexpr Guid kSystemIid2026{0x1861cf2e, 0xe18b, 0x4834, {0xa9, 0xf5, 0xb4, 0xa4, 0xe6, 0xef, 0xb4, 0xcf}};
        constexpr Guid kSystemAnalytics{0xb884675d, 0xb738, 0x4a9c, {0x81, 0x5d, 0x9a, 0x9a, 0x1e, 0x0c, 0x6c, 0x9b}};

        // XVersion / XSystemAnalyticsInfo (XGameRuntimeTypes.h, XSystem.h). XVersion is a union with a uint64_t.
        struct alignas(8) Xversion
        {
            uint16_t major;
            uint16_t minor;
            uint16_t build;
            uint16_t revision;
        };
        static_assert(sizeof(Xversion) == 8 && alignof(Xversion) == 8);

        struct XsystemAnalyticsInfo
        {
            Xversion os_version;
            Xversion hosting_os_version;
            char family[64];
            char form[64];
        };
        static_assert(sizeof(XsystemAnalyticsInfo) == 144);
        static_assert(offsetof(XsystemAnalyticsInfo, form) == 80);

        constexpr size_t kConsoleIdBytes = 39;           // XSystemConsoleIdBytes
        constexpr size_t kSandboxIdMaxBytes = 16;        // XSystemXboxLiveSandboxIdMaxBytes
        constexpr size_t kAppSpecificDeviceIdBytes = 45; // XSystemAppSpecificDeviceIdBytes
        // xsystemgetconsoleid.md: retail consoles always report this id.
        constexpr std::string_view kConsoleId = "00000000.00000000.00000000.00000000.00";
        constexpr std::string_view kSandboxId = "RETAIL";
        // Base64 of 32 bytes.
        constexpr std::string_view kDeviceId = "YW1lLXJ1bnRpbWUtZGV2aWNlLWlkLTAwMDAwMDAwMDE=";
        static_assert(kConsoleId.size() + 1 == kConsoleIdBytes);
        static_assert(kSandboxId.size() < kSandboxIdMaxBytes);
        static_assert(kDeviceId.size() + 1 == kAppSpecificDeviceIdBytes);

        // These getters reject any buffer smaller than the documented constant, not only one too small for the
        // current value.
        Hresult copyFixedStringOut(std::string_view text, size_t min_size, size_t size, char* buffer, size_t* used)
        {
            if (size < min_size)
            {
                if (used)
                {
                    *used = text.size() + 1;
                }
                return kHrNotSufficientBuffer;
            }
            return copyStringOut(text, size, buffer, used);
        }

        Hresult AME_WINABI system_console_id(SelfT, size_t size, char* buffer, size_t* used)
        {
            return copyFixedStringOut(kConsoleId, kConsoleIdBytes, size, buffer, used);
        }
        Hresult AME_WINABI system_sandbox_id(SelfT, size_t size, char* buffer, size_t* used)
        {
            return copyFixedStringOut(kSandboxId, kSandboxIdMaxBytes, size, buffer, used);
        }
        Hresult AME_WINABI system_device_id(SelfT, size_t size, char* buffer, size_t* used)
        {
            return copyFixedStringOut(kDeviceId, kAppSpecificDeviceIdBytes, size, buffer, used);
        }
        // A struct this large is returned through a hidden pointer, which for a method follows `this`.
        XsystemAnalyticsInfo* AME_WINABI system_analytics_info(SelfT, XsystemAnalyticsInfo* out)
        {
            XsystemAnalyticsInfo info{
                .os_version = {10, 0, 26100, 0},
                .hosting_os_version = {10, 0, 26100, 0},
                .family = {},
                .form = {},
            };
            std::memcpy(info.family, "Xbox", 4);
            const std::string_view form =
                environment().console == ConsoleModel::series_x ? "Xbox Series X" : "Xbox Series S";
            std::memcpy(info.form, form.data(), form.size());
            (void)copyStructOut(out, sizeof(*out), info);
            return out;
        }

        HleObject* systemObject()
        {
            static const auto table = [] {
                auto t = makeVtable<6>();
                t[0x18 / 8] = entryAddr<&system_console_id>();
                t[0x20 / 8] = entryAddr<&system_sandbox_id>();
                t[0x28 / 8] = entryAddr<&system_device_id>();
                return t;
            }();
            static HleObject obj{table.data(), "system"};
            return &obj;
        }

        HleObject* systemAnalyticsObject()
        {
            static const auto table = [] {
                auto t = makeVtable<4>();
                t[0x18 / 8] = entryAddr<&system_analytics_info>();
                return t;
            }();
            static HleObject obj{table.data(), "system analytics"};
            return &obj;
        }

        constexpr Guid kTitleProvider{0x973a344e, 0x24bf, 0x4d0f, {0x84, 0x57, 0x56, 0xc5, 0x34, 0x89, 0x2b, 0x29}};
        constexpr Guid kTitleIid{0x2549f142, 0x6419, 0x4a06, {0x97, 0xb5, 0x93, 0x1a, 0xab, 0x7c, 0x2f, 0x34}};
        constexpr Guid kFeatures{0x8836fe87, 0xedb9, 0x4fe3, {0x8d, 0xad, 0x05, 0xf0, 0xd2, 0xcd, 0x5b, 0x40}};
        constexpr Guid kEvents{0xbbfbdcc7, 0xbfe7, 0x409b, {0xa5, 0xca, 0xed, 0xf0, 0x54, 0x96, 0x0b, 0x4d}};

        Hresult AME_WINABI title_get_id(SelfT, uint32_t* title_id)
        {
            if (!title_id)
            {
                return kHrInvalidArg;
            }
            *title_id = environment().title_id;
            // xgamegetxboxtitleid.md: no TitleId configured in MicrosoftGame.config.
            return *title_id != 0 ? kHrOk : kHrNotFound;
        }
        // xlaunchnewgame.md: "The current process is always terminated", even when the relaunch fails. There is no
        // relaunch here, so only the termination happens.
        void AME_WINABI title_launch_new_game(SelfT, const char* exe_path, const char* args, void* /*default_user*/)
        {
            AME_LOG_ERROR("xgameruntime", "XLaunchNewGame(%s, %s): relaunching is not supported, terminating",
                          exe_path ? exe_path : "(null)", args ? args : "");
            log::flush();
            std::fflush(nullptr);
            std::_Exit(0);
        }
        bool AME_WINABI features_is_available(SelfT, uint32_t /*feature*/)
        {
            return true;
        }
        // XGameEventWrite: events are validated and dropped, there is no telemetry service offline.
        Hresult AME_WINABI events_write(SelfT, void* user, const char* service_config_id, const char* play_session_id,
                                        const char* event_name, const char* /*dimensions_json*/,
                                        const char* /*measurements_json*/)
        {
            if (user != localUser() || !service_config_id || !play_session_id || !event_name)
            {
                return kHrInvalidArg;
            }
            return kHrOk;
        }

        HleObject* titleObject()
        {
            static const auto table = [] {
                auto t = makeVtable<5>();
                t[0x18 / 8] = entryAddr<&title_get_id>();
                t[0x20 / 8] = entryAddr<&title_launch_new_game>();
                return t;
            }();
            static HleObject obj{table.data(), "title"};
            return &obj;
        }

        HleObject* featuresObject()
        {
            static const auto table = [] {
                auto t = makeVtable<4>();
                t[0x18 / 8] = entryAddr<&features_is_available>();
                return t;
            }();
            static HleObject obj{table.data(), "features"};
            return &obj;
        }

        HleObject* eventsObject()
        {
            static const auto table = [] {
                auto t = makeVtable<4>();
                t[0x18 / 8] = entryAddr<&events_write>();
                return t;
            }();
            static HleObject obj{table.data(), "events"};
            return &obj;
        }

        constexpr Guid kPackageProvider{0xaf406016, 0xe850, 0x4aa8, {0xa8, 0x8d, 0x2f, 0x3d, 0xcb, 0x9d, 0xac, 0x7e}};
        constexpr Guid kPackageIid2026{0x0b9d556e, 0xab70, 0x43f4, {0xba, 0xa0, 0x99, 0x99, 0xac, 0x4c, 0xb0, 0x40}};

        constexpr size_t kPackageIdentifierMaxLength = 33; // XPACKAGE_IDENTIFIER_MAX_LENGTH
        constexpr uint32_t kChunkAvailabilityReady = 0;    // XPackageChunkAvailability::Ready
        const char kInstallChunksIdentity[] = "XPackageInstallChunksAsync";

        // XPackageInstallationProgress (XPackage.h)
        struct XpackageInstallationProgress
        {
            uint64_t total_bytes;
            uint64_t installed_bytes;
            uint64_t launch_bytes;
            bool launchable;
            bool completed;
        };
        static_assert(sizeof(XpackageInstallationProgress) == 32);
        static_assert(offsetof(XpackageInstallationProgress, launchable) == 24);

        struct InstallationMonitor
        {
            uint32_t magic{0x4E4D5049}; // 'IPMN'
        };

        void* theMonitor()
        {
            static InstallationMonitor monitor{};
            return &monitor;
        }

        std::string packageIdentifier()
        {
            const auto& env = environment();
            if (!env.package_identifier.empty())
            {
                return env.package_identifier.substr(0, kPackageIdentifierMaxLength - 1);
            }
            char buf[16];
            std::snprintf(buf, sizeof(buf), "%08X", env.title_id);
            return buf;
        }

        Hresult AME_WINABI package_current_identifier(SelfT, size_t size, char* buffer)
        {
            return copyStringOut(packageIdentifier(), size, buffer, nullptr);
        }
        bool AME_WINABI package_is_packaged(SelfT)
        {
            return true;
        }
        Hresult AME_WINABI package_create_monitor(SelfT, const char*, uint32_t, const void*, uint32_t, void*,
                                                  void** monitor)
        {
            if (!monitor)
            {
                return kHrInvalidArg;
            }
            *monitor = theMonitor();
            return kHrOk;
        }
        void AME_WINABI package_close_monitor(SelfT, void*) {}
        void AME_WINABI package_get_progress(SelfT, void*, XpackageInstallationProgress* out)
        {
            // Sizes are not known without walking the install; report a complete, launchable package.
            const XpackageInstallationProgress progress{
                .total_bytes = 1,
                .installed_bytes = 1,
                .launch_bytes = 1,
                .launchable = true,
                .completed = true,
            };
            (void)copyStructOut(out, sizeof(*out), progress);
        }
        bool AME_WINABI package_update_monitor(SelfT, void*)
        {
            return false;
        }
        Hresult AME_WINABI package_register_progress(SelfT, void*, void*, void*, uint64_t* token)
        {
            if (!token)
            {
                return kHrInvalidArg;
            }
            *token = nextToken().fetch_add(1);
            return kHrOk;
        }
        bool AME_WINABI package_unregister_progress(SelfT, void*, uint64_t, bool)
        {
            return true;
        }
        Hresult AME_WINABI package_user_locale(SelfT, size_t size, char* buffer)
        {
            return copyStringOut("en-US", size, buffer, nullptr);
        }
        Hresult AME_WINABI package_find_chunk_availability(SelfT, const char*, uint32_t, const void*,
                                                           uint32_t* availability)
        {
            if (!availability)
            {
                return kHrInvalidArg;
            }
            *availability = kChunkAvailabilityReady;
            return kHrOk;
        }
        Hresult AME_WINABI package_ok(SelfT)
        {
            return kHrOk;
        }
        Hresult AME_WINABI package_install_chunks(SelfT, const char*, uint32_t, const void*, uint32_t, bool, void*,
                                                  void** monitor)
        {
            if (!monitor)
            {
                return kHrInvalidArg;
            }
            *monitor = theMonitor();
            return kHrOk;
        }
        Hresult AME_WINABI package_install_chunks_async(SelfT, const char*, uint32_t, const void*, uint32_t, bool,
                                                        XasyncBlock* block)
        {
            return xasyncBeginHostWork(block, kInstallChunksIdentity, kInstallChunksIdentity,
                                          [](std::vector<uint8_t>& out) {
                                              void* monitor = theMonitor();
                                              out.resize(sizeof(monitor));
                                              std::memcpy(out.data(), &monitor, sizeof(monitor));
                                              return kHrOk;
                                          });
        }
        Hresult AME_WINABI package_install_chunks_result(SelfT, XasyncBlock* block, void** monitor)
        {
            if (!monitor)
            {
                return kHrInvalidArg;
            }
            return xasyncGetResult(block, kInstallChunksIdentity, sizeof(void*), monitor, nullptr);
        }
        Hresult AME_WINABI package_estimate_download(SelfT, const char*, uint32_t, const void*, uint64_t* size,
                                                     bool* should_confirm)
        {
            if (!size)
            {
                return kHrInvalidArg;
            }
            *size = 0;
            if (should_confirm)
            {
                *should_confirm = false;
            }
            return kHrOk;
        }
        Hresult AME_WINABI package_mount_path_size(SelfT, void*, size_t* size)
        {
            if (!size)
            {
                return kHrInvalidArg;
            }
            *size = environment().package_root.size() + 1;
            return kHrOk;
        }
        Hresult AME_WINABI package_mount_path(SelfT, void*, size_t size, char* buffer)
        {
            return copyStringOut(environment().package_root, size, buffer, nullptr);
        }
        void AME_WINABI package_close_mount(SelfT, void*) {}

        // Only the title's own package is installed (EnumeratePackages reports no content), so that is the one
        // package a mount can succeed for.
        const char kMountWithUiIdentity[] = "XPackageMountWithUiAsync";
        constexpr Hresult kHrPackageNotFound = static_cast<Hresult>(0x80070490); // HRESULT_FROM_WIN32(ERROR_NOT_FOUND)

        struct MountObject
        {
            uint32_t magic{0x544E4D50}; // 'PMNT'
        };

        void* theMount()
        {
            static MountObject mount{};
            return &mount;
        }

        Hresult AME_WINABI package_mount_with_ui_async(SelfT, const char* identifier, XasyncBlock* block)
        {
            if (!identifier || !block)
            {
                return kHrInvalidArg;
            }
            const bool ours = packageIdentifier() == identifier;
            return xasyncBeginHostWork(block, kMountWithUiIdentity, kMountWithUiIdentity,
                                          [ours](std::vector<uint8_t>& out) {
                                              if (!ours)
                                              {
                                                  return kHrPackageNotFound;
                                              }
                                              void* mount = theMount();
                                              out.resize(sizeof(mount));
                                              std::memcpy(out.data(), &mount, sizeof(mount));
                                              return kHrOk;
                                          });
        }
        Hresult AME_WINABI package_mount_with_ui_result(SelfT, XasyncBlock* block, void** mount)
        {
            if (!mount)
            {
                return kHrInvalidArg;
            }
            *mount = nullptr;
            return xasyncGetResult(block, kMountWithUiIdentity, sizeof(void*), mount, nullptr);
        }
        bool AME_WINABI package_uninstall_package(SelfT, const char*)
        {
            return false;
        }
        // No other packages (DLC) are installed, so enumeration never calls back.
        Hresult AME_WINABI package_enumerate(SelfT, uint32_t, uint32_t, void*, void*)
        {
            return kHrOk;
        }

        HleObject* packageObject()
        {
            static const auto table = [] {
                auto t = makeVtable<40>();
                t[0x18 / 8] = entryAddr<&package_current_identifier>();
                t[0x20 / 8] = entryAddr<&package_is_packaged>();
                t[0x28 / 8] = entryAddr<&package_create_monitor>();
                t[0x30 / 8] = entryAddr<&package_close_monitor>();
                t[0x38 / 8] = entryAddr<&package_get_progress>();
                t[0x40 / 8] = entryAddr<&package_update_monitor>();
                t[0x48 / 8] = entryAddr<&package_register_progress>();
                t[0x50 / 8] = entryAddr<&package_unregister_progress>();
                t[0x58 / 8] = entryAddr<&package_user_locale>();
                t[0x60 / 8] = entryAddr<&package_find_chunk_availability>();
                t[0x68 / 8] = entryAddr<&package_ok>(); // enumerate chunk availability: nothing to report
                t[0x70 / 8] = entryAddr<&package_ok>(); // change chunk install order
                t[0x78 / 8] = entryAddr<&package_install_chunks>();
                t[0x80 / 8] = entryAddr<&package_install_chunks_async>();
                t[0x88 / 8] = entryAddr<&package_install_chunks_result>();
                t[0x90 / 8] = entryAddr<&package_estimate_download>();
                t[0x98 / 8] = entryAddr<&package_ok>(); // uninstall chunks: the install stays complete
                t[0xC0 / 8] = entryAddr<&package_mount_path_size>();
                t[0xC8 / 8] = entryAddr<&package_mount_path>();
                t[0xD0 / 8] = entryAddr<&package_close_mount>();
                t[0x110 / 8] = entryAddr<&package_uninstall_package>();
                t[0x128 / 8] = entryAddr<&package_mount_with_ui_async>();
                t[0x130 / 8] = entryAddr<&package_mount_with_ui_result>();
                t[0x138 / 8] = entryAddr<&package_enumerate>();
                return t;
            }();
            static HleObject obj{table.data(), "package"};
            return &obj;
        }

        constexpr Guid kTaskQueueProvider{0x073b7dcb, 0x1fcf, 0x4030, {0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28}};

        struct ApiArea
        {
            Guid provider;
            Guid iid;
            HleObject* (*object)();
        };

        const std::vector<ApiArea>& apiAreas()
        {
            static const std::vector<ApiArea> areas = {
                {kTaskQueueProvider, kTaskQueueProvider, &xasyncRuntimeObject},
                {kUserProvider, kUserIid, &userObjectMain},
                // GTA 6 asks with the provider's own id; its thunks call the same slots.
                {kUserProvider, kUserProvider, &userObjectMain},
                {kUserProvider, kUserGamertagIid, &userObjectGamertag},
                {kSystemProvider, kSystemIid, &systemObject},
                {kSystemProvider, kSystemIid2026, &systemObject},
                {kSystemAnalytics, kSystemAnalytics, &systemAnalyticsObject},
                {kTitleProvider, kTitleIid, &titleObject},
                {kFeatures, kFeatures, &featuresObject},
                {kEvents, kEvents, &eventsObject},
                {kPackageProvider, kPackageIid2026, &packageObject},
                {kGameSaveProvider, kGameSaveProvider, &xgamesaveRuntimeObject},
                {kGameSaveProvider, kGameSaveIid2026, &xgamesaveRuntimeObject},
                {kPlsProvider, kPlsIid, &xplsRuntimeObject},
                {kStoreProvider, kStoreIid2026, &xstoreRuntimeObject},
                {kStoreProvider, kStoreDurablesIid, &xstoreRuntimeObject},
                {kDisplayHdrProvider, kDisplayHdrIid, &xdisplayHdrRuntimeObject},
                {kDisplayTimeoutProvider, kDisplayTimeoutProvider, &xdisplayTimeoutRuntimeObject},
            };
            return areas;
        }

        Hresult AME_WINABI hle_query_api_impl(const Guid* provider, const Guid* iid, void** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            *out = nullptr;
            if (!provider || !iid)
            {
                return kHrInvalidArg;
            }
            for (const auto& area : apiAreas())
            {
                if (area.provider == *provider && area.iid == *iid)
                {
                    *out = area.object();
                    AME_HLE_TRACE("QueryApiImpl", provider->data1 ^ (static_cast<uint64_t>(iid->data1) << 32), 0,
                                  "QueryApiImpl(%s) -> %s", formatGuid(*iid).c_str(), area.object()->area);
                    return kHrOk;
                }
            }
            static std::mutex logged_mutex;
            static std::vector<std::pair<Guid, Guid>> logged;
            std::lock_guard lock(logged_mutex);
            const auto key = std::make_pair(*provider, *iid);
            if (std::find(logged.begin(), logged.end(), key) == logged.end())
            {
                logged.push_back(key);
                AME_LOG_WARN("xgameruntime", "QueryApiImpl: area not implemented (provider=%s iid=%s)",
                             formatGuid(*provider).c_str(), formatGuid(*iid).c_str());
            }
            return kHrNotSupported;
        }

        Hresult AME_WINABI hle_initialize_api_impl(uint64_t version, uint64_t build)
        {
            AME_LOG_INFO("xgameruntime", "InitializeApiImpl(version=0x%llX, build=0x%llX)",
                         static_cast<unsigned long long>(version), static_cast<unsigned long long>(build));
            return kHrOk;
        }

        Hresult AME_WINABI hleInitializeApiImplEx(uint64_t version, uint64_t build, uint64_t flags)
        {
            AME_LOG_INFO("xgameruntime", "InitializeApiImplEx(version=0x%llX, build=0x%llX, flags=0x%llX)",
                         static_cast<unsigned long long>(version), static_cast<unsigned long long>(build),
                         static_cast<unsigned long long>(flags));
            return kHrOk;
        }

        // The title stub prefers this one when present; options is null unless the title initializes with options.
        Hresult AME_WINABI hle_initialize_api_impl_ex2(uint64_t version, uint64_t build, uint64_t flags,
                                                       const void* /*options*/)
        {
            return hleInitializeApiImplEx(version, build, flags);
        }

        void AME_WINABI hle_uninitialize_api_impl() {}

        void AME_WINABI hle_xerror_report(Hresult hr, const char* message)
        {
            AME_LOG_WARN("xgameruntime", "XErrorReport(0x%08X): %s", static_cast<uint32_t>(hr), message ? message : "");
        }

        uint32_t AME_WINABI hle_xsystem_get_device_type()
        {
            // XSystemDeviceType::XboxScarlettAnaconda / XboxScarlettLockhart (xsystemdevicetype.md)
            return environment().console == ConsoleModel::series_x ? 7u : 6u;
        }
    } // namespace

    bool xuserIsValidHandle(const void* user) noexcept
    {
        return user && user == localUser();
    }

    std::string xpackageCurrentIdentifier()
    {
        return packageIdentifier();
    }

    void registerXgameruntimeExports(HleRegistry& reg)
    {
        constexpr std::string_view dll = "xgameruntime.dll";
        reg.registerExport(dll, "InitializeApiImpl", entryAddr<&hle_initialize_api_impl>());
        reg.registerExport(dll, "InitializeApiImplEx", entryAddr<&hleInitializeApiImplEx>());
        reg.registerExport(dll, "InitializeApiImplEx2", entryAddr<&hle_initialize_api_impl_ex2>());
        reg.registerExport(dll, "UninitializeApiImpl", entryAddr<&hle_uninitialize_api_impl>());
        reg.registerExport(dll, "QueryApiImpl", entryAddr<&hle_query_api_impl>());
        reg.registerExport(dll, "XErrorReport", entryAddr<&hle_xerror_report>());
        // Not a runtime export on the console (title code reads ConsoleMode from the registry); kept so host-side
        // callers and fixtures can query the emulated console type directly.
        reg.registerExport(dll, "XSystemGetDeviceType", entryAddr<&hle_xsystem_get_device_type>());
    }
} // namespace ame::xbox
