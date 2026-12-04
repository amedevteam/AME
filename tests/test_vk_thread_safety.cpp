// AME_VK_VALIDATION=threads: the Khronos layer runs only its thread-safety checks and reports through the backend's
// messenger. Two threads reset one command pool (externally synchronized) at once and must be reported; with a pool
// each, nothing may be. Runs on the default GPU and on AMD (AME_VK_DEVICE=AMD); skips (77) without a Vulkan device or
// without the layer.

#include "common/config.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace
{
    using namespace ame::xbox::d3d12;

    constexpr int kSkip = 77;
    constexpr int kResets = 200000;

    int fail(const char* what)
    {
        std::fprintf(stderr, "[FAIL] %s\n", what);
        return 1;
    }

    // Each thread resets its pool kResets times, both released together. Returns false when a pool cannot be made.
    bool resetConcurrently(VkDevice dev, uint32_t family, bool shared_pool)
    {
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = family;
        VkCommandPool pools[2]{};
        for (int i = 0; i < (shared_pool ? 1 : 2); ++i)
        {
            if (vkCreateCommandPool(dev, &pci, nullptr, &pools[i]) != VK_SUCCESS)
            {
                return false;
            }
        }
        if (shared_pool)
        {
            pools[1] = pools[0];
        }
        std::atomic<int> ready{0};
        auto run = [&](VkCommandPool pool) {
            ready.fetch_add(1);
            while (ready.load() < 2)
            {
            }
            for (int i = 0; i < kResets; ++i)
            {
                vkResetCommandPool(dev, pool, 0);
            }
        };
        std::thread a(run, pools[0]);
        std::thread b(run, pools[1]);
        a.join();
        b.join();
        vkDestroyCommandPool(dev, pools[0], nullptr);
        if (!shared_pool)
        {
            vkDestroyCommandPool(dev, pools[1], nullptr);
        }
        return true;
    }

    bool layerInstalled()
    {
        uint32_t n = 0;
        vkEnumerateInstanceLayerProperties(&n, nullptr);
        std::vector<VkLayerProperties> layers(n);
        vkEnumerateInstanceLayerProperties(&n, layers.data());
        for (const VkLayerProperties& l : layers)
        {
            if (std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0)
            {
                return true;
            }
        }
        return false;
    }
} // namespace

int main()
{
    if (!layerInstalled())
    {
        std::printf("[SKIP] VK_LAYER_KHRONOS_validation is not installed\n");
        return kSkip;
    }
    std::string err;
    VkConfig config{};
    config.preferred_device = ame::config().vk.device;
    config.validation = ame::VkValidation::threads;
    auto vk = VkBackend::create(config, &err);
    if (!vk)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", err.c_str());
        return kSkip;
    }
    VkDevice dev = vk->device();
    const uint32_t family = vk->universalQueue().family;

    const auto t0 = std::chrono::steady_clock::now();
    if (!resetConcurrently(dev, family, false))
    {
        return fail("vkCreateCommandPool");
    }
    const double separate_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const uint64_t separate = vk->validationMessages();
    std::printf("[INFO] %s: a pool per thread, %d resets each: %llu messages, %.1f ms\n", vk->deviceName().c_str(),
                kResets, static_cast<unsigned long long>(separate), separate_ms);
    if (separate != 0)
    {
        return fail("the validation layer reported pools that are not shared");
    }

    if (!resetConcurrently(dev, family, true))
    {
        return fail("vkCreateCommandPool");
    }
    const uint64_t shared = vk->validationMessages() - separate;
    std::printf("[INFO] one pool for both threads: %llu messages\n", static_cast<unsigned long long>(shared));
    if (shared == 0)
    {
        return fail("two threads reset one command pool at once and the validation layer reported nothing");
    }
    std::printf("[PASS] thread-safety validation reports a shared command pool\n");
    return 0;
}
