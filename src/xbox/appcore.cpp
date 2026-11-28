// kernel.appcore.dll: PSM app-state registrations; the notifications never fire.

#include "xbox/hle_com.hpp"
#include "xbox/hle_modules.hpp"

#include <mutex>
#include <unordered_set>

namespace ame::xbox
{
    namespace
    {
        constexpr uint32_t kErrorSuccess = 0;
        constexpr uint32_t kErrorInvalidParameter = 87;

        // VOID CALLBACK routine(BOOLEAN quiesced_or_constrained, PVOID context)
        using AppStateRoutine = void(AME_WINABI*)(uint8_t state, void* context);

        // Opaque APPSTATE_REGISTRATION / APPCONSTRAIN_REGISTRATION handed back to the title.
        struct AppRegistration
        {
            AppStateRoutine routine{};
            void* context{};
            bool constrained{};
        };

        struct RegistrationTable
        {
            std::mutex mutex;
            std::unordered_set<AppRegistration*> live;
        };

        RegistrationTable& registrations()
        {
            static RegistrationTable table;
            return table;
        }

        uint32_t registerNotification(AppStateRoutine routine, void* context, AppRegistration** out,
                                       bool constrained)
        {
            if (!routine || !out)
            {
                return kErrorInvalidParameter;
            }
            auto* reg = new AppRegistration{routine, context, constrained};
            auto& table = registrations();
            std::lock_guard lock(table.mutex);
            table.live.insert(reg);
            *out = reg;
            return kErrorSuccess;
        }

        void unregisterNotification(AppRegistration* reg, bool constrained)
        {
            auto& table = registrations();
            std::lock_guard lock(table.mutex);
            auto it = table.live.find(reg);
            if (it == table.live.end() || (*it)->constrained != constrained)
            {
                AME_LOG_WARN("appcore", "Unregister of unknown app %s registration %p",
                             constrained ? "constrained" : "state", static_cast<void*>(reg));
                return;
            }
            table.live.erase(it);
            delete reg;
        }

        uint32_t AME_WINABI hle_register_app_state_change_notification(AppStateRoutine routine, void* context,
                                                                       AppRegistration** registration)
        {
            return registerNotification(routine, context, registration, false);
        }

        void AME_WINABI hle_unregister_app_state_change_notification(AppRegistration* registration)
        {
            unregisterNotification(registration, false);
        }

        uint32_t AME_WINABI hle_register_app_constrained_change_notification(AppStateRoutine routine, void* context,
                                                                             AppRegistration** registration)
        {
            return registerNotification(routine, context, registration, true);
        }

        void AME_WINABI hleUnregisterAppConstrainedChangeNotification(AppRegistration* registration)
        {
            unregisterNotification(registration, true);
        }
    } // namespace

    void registerAppcoreExports(HleRegistry& reg)
    {
        constexpr std::string_view kDll = "kernel.appcore.dll";
        reg.registerExport(kDll, "RegisterAppStateChangeNotification",
                            entryAddr<&hle_register_app_state_change_notification>());
        reg.registerExport(kDll, "UnregisterAppStateChangeNotification",
                            entryAddr<&hle_unregister_app_state_change_notification>());
        reg.registerExport(kDll, "RegisterAppConstrainedChangeNotification",
                            entryAddr<&hle_register_app_constrained_change_notification>());
        reg.registerExport(kDll, "UnregisterAppConstrainedChangeNotification",
                            entryAddr<&hleUnregisterAppConstrainedChangeNotification>());
    }
} // namespace ame::xbox
