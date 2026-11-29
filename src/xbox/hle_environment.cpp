#include "xbox/hle_modules.hpp"

#include <utility>

namespace ame::xbox
{
    namespace
    {
        HleEnvironment& envStorage()
        {
            static HleEnvironment env{};
            return env;
        }
    } // namespace

    const HleEnvironment& environment() noexcept
    {
        return envStorage();
    }

    ConsoleMemoryLimits memoryLimits(ConsoleModel model) noexcept
    {
        constexpr uint64_t kMiB = 1024ULL * 1024;
        switch (model)
        {
        case ConsoleModel::series_x:
            // 10 GiB GPU-optimal + 3.5 GiB standard bandwidth.
            return {.game_limit_bytes = 13824 * kMiB, .gpu_optimal_limit_bytes = 10240 * kMiB};
        case ConsoleModel::series_s:
            break;
        }
        // 8,032 MiB GPU-optimal + 540 MiB standard bandwidth.
        return {.game_limit_bytes = 8572 * kMiB, .gpu_optimal_limit_bytes = 8032 * kMiB};
    }

    void hleConfigure(HleEnvironment env)
    {
        envStorage() = std::move(env);
    }

    void hleShutdown() noexcept
    {
        gameinputShutdown();
        audioShutdown();
        mmdevapiShutdown();
        xasyncShutdown();
        fidelityfxShutdown();
        graphicsShutdown();
    }
} // namespace ame::xbox
