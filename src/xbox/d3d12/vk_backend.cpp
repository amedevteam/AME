#include "xbox/d3d12/vk_backend.hpp"

#include "common/config.hpp"
#include "common/file_util.hpp"
#include "common/hash.hpp"
#include "common/log.hpp"
#include "common/nvtx.hpp"
#include "common/mem_stats.hpp"
#include "common/text.hpp"
#include "common/types.hpp"
#include "nt/guest_clock.hpp"
#include "platform/host_display.hpp"
#include "platform/native_exec.hpp"
#include "platform/host_vm.hpp"
#include "platform/host_write_tracker.hpp"
#include "shader/resource_tracker.hpp"
#include "xbox/d3d12/aftermath.hpp"
#include "xbox/d3d12/bvh_builder.hpp"
#include "xbox/d3d12/compile_counts.hpp"
#include "xbox/d3d12/gpu_profile.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>

#include <execinfo.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace ame::xbox::d3d12
{
    namespace
    {
        void setError(std::string* error, std::string msg)
        {
            if (error)
            {
                *error = std::move(msg);
            }
        }

        constexpr VkDeviceSize kArenaSize = 1ull << 20;

        // Driver compile admission (createShader; the per-driver estimates are set in create()).
        // Smaller compiles are not gated. NVIDIA spends hundreds of MiB on modules far below 64K words, and a pool
        // of workers each running one ungated compile took the process past 40 GiB.
        constexpr uint64_t kCompileGateWords = 4096;
        // No compile is admitted if it would push resident private memory past the memory limit minus this
        // headroom. In-flight compiles keep growing, so peaks run 2-3 GB over the admission estimate.
        constexpr uint64_t kCompilePrivateHeadroom = 4ull << 30;
        constexpr uint64_t kCompilePrivateFloor = 4ull << 30;
        // Only dispatch-loop modules (the structurizer fallback) are gated. They keep every register in a
        // variable, so all are live in every block and liveness grows with blocks x module size. GTA 6 compute
        // programs stay under 3.5e9 except three ScreenProbes kernels (3.5e10-4.4e10), which exhaust 12 GiB or
        // run over 15 minutes.
        constexpr uint64_t kMaxCompileCost = 10'000'000'000ull;
        // Above this NVIDIA's compiler takes over ten minutes and tens of GiB on the title's largest compute
        // kernels (an 875K-word wave-emulated one ran alone for 11 minutes and took the process past 32 GiB on
        // 2026-11-30): ActivateRays, three RTShadowTrace32 variants and two ShadowRenderTiledCascades*CBPPPC are
        // refused, so their passes are skipped instead. AME_COMPILE_MAX_WORDS overrides it.
        constexpr uint64_t kNvidiaMaxCompileWords = 600'000;
        // Small SPIR-V modules (<16 KiB) compile faster on NVIDIA (and hit its own GLCache) than flat-dir disk I/O.
        constexpr uint64_t kNvidiaCacheMinWords = 4096;
        // RADV has no internal disk cache for VK_EXT_shader_object; cache every non-trivial shader (>= 4 KiB SPIR-V).
        constexpr uint64_t kRadvCacheMinWords = 1024;
        // The title creates five non-DIRECT queues; a D3D12 queue held by a memory wait (memory_wait.hpp) must not
        // block another one behind it on a shared VkQueue. NVIDIA's compute family has 8, RADV's 4.
        constexpr uint32_t kMaxComputeQueues = 8;

        // Driver binaries of large compiles, kept across runs. RADV has no cache for shader objects and the title
        // rebuilds every pipeline each boot. The directory name carries the driver's shader UUID and version.
        std::filesystem::path shaderCacheDirectory(const VkPhysicalDeviceShaderObjectPropertiesEXT& props,
                                                     bool robust_buffers)
        {
            std::filesystem::path base;
            const Config& cfg = ame::config();
            if (const std::optional<std::string>& path = cfg.shader.cache_path)
            {
                if (path->empty() || *path == "0")
                {
                    return {};
                }
                base = *path;
            }
            else if (!cfg.platform.xdg_cache_home.empty())
            {
                base = std::filesystem::path(cfg.platform.xdg_cache_home) / "ame" / "shader_objects";
            }
            else if (!cfg.platform.home.empty())
            {
                base = std::filesystem::path(cfg.platform.home) / ".cache" / "ame" / "shader_objects";
            }
            else if (!cfg.platform.local_app_data.empty())
            {
                base = std::filesystem::path(cfg.platform.local_app_data) / "ame" / "shader_objects";
            }
            else
            {
                return {};
            }
            std::string name;
            char hex[3];
            for (uint8_t b : props.shaderBinaryUUID)
            {
                std::snprintf(hex, sizeof(hex), "%02x", b);
                name += hex;
            }
            name += "-" + std::to_string(props.shaderBinaryVersion);
            if (robust_buffers)
            {
                name += "-rba"; // the bounds checks are part of the compiled code
            }
            std::error_code ec;
            const std::filesystem::path dir = base / name;
            std::filesystem::create_directories(dir, ec);
            if (ec)
            {
                AME_LOG_WARN("d3d12_xs", "shader binary cache disabled: cannot create %s (%s)", dir.string().c_str(),
                             ec.message().c_str());
                return {};
            }
            return dir;
        }

        struct ImportCounterAtomics
        {
            std::atomic<uint64_t> allocations{0};
            std::atomic<uint64_t> frees{0};
            std::atomic<uint64_t> binds{0};
            std::atomic<uint64_t> bind_calls{0};
            std::atomic<uint64_t> bind_ns{0};
            std::atomic<uint64_t> slabs{0};
            std::atomic<uint64_t> views_created{0};
            std::atomic<uint64_t> views_retired{0};
            std::atomic<uint64_t> remap_rebinds{0};
            std::atomic<uint64_t> page_list_hits{0};
        };
        ImportCounterAtomics g_import_counters{};

        uint64_t steadyNs() noexcept
        {
            return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                             std::chrono::steady_clock::now().time_since_epoch())
                                             .count());
        }

        void countAllocation() noexcept
        {
            g_import_counters.allocations.fetch_add(1, std::memory_order_relaxed);
        }

        void countFree() noexcept
        {
            g_import_counters.frees.fetch_add(1, std::memory_order_relaxed);
        }
    } // namespace

    std::unique_ptr<VkBackend> VkBackend::create(const VkConfig& config, std::string* error)
    {
        std::unique_ptr<VkBackend> be(new VkBackend());

        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "ame d3d12_xs";
        app.pEngineName = "ame";
        app.apiVersion = VK_API_VERSION_1_3;

        std::vector<const char*> inst_exts;
        for (const auto& e : config.instance_extensions)
        {
            inst_exts.push_back(e.c_str());
        }
        // Without it every surface reports sRGB formats only, so HDR output needs it.
        if (config.create_surface)
        {
            uint32_t n = 0;
            vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
            std::vector<VkExtensionProperties> available(n);
            vkEnumerateInstanceExtensionProperties(nullptr, &n, available.data());
            be->swapchain_colorspace_ = std::any_of(available.begin(), available.end(), [](const auto& e) {
                return std::strcmp(e.extensionName, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME) == 0;
            });
            if (be->swapchain_colorspace_)
            {
                inst_exts.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
            }
        }
        // AME_VK_ADDRESS_REPORT=1: VK_EXT_device_address_binding_report through a debug messenger, so a device fault
        // address can be traced to any Vulkan object (images and driver-internal memory too), not only to imports.
        if (ame::config().vk.address_report)
        {
            uint32_t n = 0;
            vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
            std::vector<VkExtensionProperties> available(n);
            vkEnumerateInstanceExtensionProperties(nullptr, &n, available.data());
            be->address_report_ = std::any_of(available.begin(), available.end(), [](const auto& e) {
                return std::strcmp(e.extensionName, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0;
            });
            if (be->address_report_)
            {
                inst_exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            }
        }
        const char* layer = "VK_LAYER_KHRONOS_validation";
        const bool validation = config.validation != VkValidation::off;
        const size_t app_ext_count = inst_exts.size();
        // AME_VK_VALIDATION=threads: the layer runs only its thread-safety object (unsynchronized use of externally
        // synchronized handles), without core, stateless, lifetime or shader checks, so a game run stays fast.
        // VK_KHRONOS_VALIDATION_* variables still override these settings.
        const VkBool32 off = VK_FALSE;
        const VkBool32 on = VK_TRUE;
        const std::array<VkLayerSettingEXT, 9> thread_settings = {{
            {layer, "validate_core", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &off},
            {layer, "stateless_param", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &off},
            {layer, "object_lifetime", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &off},
            {layer, "unique_handles", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &off},
            {layer, "check_shaders", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &off},
            {layer, "validate_sync", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &off},
            {layer, "gpuav_enable", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &off},
            {layer, "validate_best_practices", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &off},
            {layer, "thread_safety", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &on},
        }};
        VkLayerSettingsCreateInfoEXT layer_settings{};
        layer_settings.sType = VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT;
        layer_settings.settingCount = static_cast<uint32_t>(thread_settings.size());
        layer_settings.pSettings = thread_settings.data();
        const bool threads_only = config.validation == VkValidation::threads;
        if (threads_only)
        {
            inst_exts.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
            if (!be->address_report_)
            {
                inst_exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            }
        }
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pNext = threads_only ? &layer_settings : nullptr;
        ici.pApplicationInfo = &app;
        ici.enabledExtensionCount = static_cast<uint32_t>(inst_exts.size());
        ici.ppEnabledExtensionNames = inst_exts.data();
        ici.enabledLayerCount = validation ? 1u : 0u;
        ici.ppEnabledLayerNames = validation ? &layer : nullptr;
        VkResult inst_result = vkCreateInstance(&ici, nullptr, &be->instance_);
        if (inst_result == VK_ERROR_LAYER_NOT_PRESENT ||
            (threads_only && inst_result == VK_ERROR_EXTENSION_NOT_PRESENT))
        {
            AME_LOG_WARN("d3d12_xs", "%s is not installed%s; continuing without it", layer,
                         threads_only ? " (or lacks VK_EXT_layer_settings)" : "");
            inst_exts.resize(app_ext_count);
            ici.pNext = nullptr;
            ici.enabledExtensionCount = static_cast<uint32_t>(inst_exts.size());
            ici.ppEnabledExtensionNames = inst_exts.data();
            ici.enabledLayerCount = 0;
            ici.ppEnabledLayerNames = nullptr;
            inst_result = vkCreateInstance(&ici, nullptr, &be->instance_);
        }
        else if (validation && inst_result == VK_SUCCESS)
        {
            AME_LOG_INFO("d3d12_xs", "%s enabled (%s)", layer, threads_only ? "thread-safety checks only" : "default checks");
        }
        if (VkResult r = inst_result; r != VK_SUCCESS)
        {
            setError(error, "vkCreateInstance failed (" + std::to_string(r) + ")");
            return nullptr;
        }

        if (threads_only && ici.enabledLayerCount != 0)
        {
            auto create_messenger = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(be->instance_, "vkCreateDebugUtilsMessengerEXT"));
            VkDebugUtilsMessengerCreateInfoEXT mci{};
            mci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
            mci.messageSeverity =
                VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            mci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
            mci.pfnUserCallback = &VkBackend::validationCallback;
            mci.pUserData = be.get();
            if (!create_messenger ||
                create_messenger(be->instance_, &mci, nullptr, &be->validation_messenger_) != VK_SUCCESS)
            {
                AME_LOG_WARN("d3d12_xs", "no debug messenger for the validation layer; it reports on stdout");
            }
        }

        if (be->address_report_)
        {
            auto create_messenger = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(be->instance_, "vkCreateDebugUtilsMessengerEXT"));
            VkDebugUtilsMessengerCreateInfoEXT mci{};
            mci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
            mci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            mci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT;
            mci.pfnUserCallback = &VkBackend::addressBindingCallback;
            mci.pUserData = be.get();
            if (!create_messenger || create_messenger(be->instance_, &mci, nullptr, &be->messenger_) != VK_SUCCESS)
            {
                be->address_report_ = false;
            }
        }

        if (config.create_surface)
        {
            be->surface_ = config.create_surface(be->instance_);
            be->destroy_surface_ = config.destroy_surface;
            be->offscreen_surface_ = config.offscreen_surface;
            if (be->surface_ == VK_NULL_HANDLE)
            {
                AME_LOG_WARN("d3d12_xs", "no presentation surface; presents are counted but not shown");
            }
        }

        uint32_t count = 0;
        vkEnumeratePhysicalDevices(be->instance_, &count, nullptr);
        std::vector<VkPhysicalDevice> phys(count);
        vkEnumeratePhysicalDevices(be->instance_, &count, phys.data());

        // AME_VK_DEVICE is either an index into the list logged below or a name substring.
        std::optional<uint32_t> wanted_index;
        if (!config.preferred_device.empty() &&
            std::all_of(config.preferred_device.begin(), config.preferred_device.end(),
                        [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; }))
        {
            wanted_index = static_cast<uint32_t>(std::stoul(config.preferred_device));
        }
        // Presentation runs on the universal queue (the first graphics + compute family).
        auto universal_family_of = [](VkPhysicalDevice p) -> std::optional<uint32_t> {
            uint32_t n = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(p, &n, nullptr);
            std::vector<VkQueueFamilyProperties> fams(n);
            vkGetPhysicalDeviceQueueFamilyProperties(p, &n, fams.data());
            for (uint32_t i = 0; i < n; ++i)
            {
                if ((fams[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (fams[i].queueFlags & VK_QUEUE_COMPUTE_BIT))
                {
                    return i;
                }
            }
            return std::nullopt;
        };
        auto can_present = [&](VkPhysicalDevice p) {
            const auto family = universal_family_of(p);
            VkBool32 ok = VK_FALSE;
            return be->surface_ != VK_NULL_HANDLE && family &&
                   vkGetPhysicalDeviceSurfaceSupportKHR(p, *family, be->surface_, &ok) == VK_SUCCESS && ok == VK_TRUE;
        };

        const char* required_exts[] = {VK_EXT_SHADER_OBJECT_EXTENSION_NAME, VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME};
        const std::vector<platform::PciAddress> displays = platform::displayGpus();
        // (named by AME_VK_DEVICE, drives a display, can present to the window, discrete > integrated > other,
        // device-local bytes): the first difference decides.
        using DeviceRank = std::tuple<bool, bool, bool, int, VkDeviceSize>;
        std::optional<DeviceRank> best;
        bool matched_preference = false;
        for (uint32_t index = 0; index < count; ++index)
        {
            VkPhysicalDevice p = phys[index];
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(p, &props);
            uint32_t n = 0;
            vkEnumerateDeviceExtensionProperties(p, nullptr, &n, nullptr);
            std::vector<VkExtensionProperties> exts(n);
            vkEnumerateDeviceExtensionProperties(p, nullptr, &n, exts.data());
            const char* missing = props.apiVersion < VK_API_VERSION_1_3 ? "Vulkan 1.3" : nullptr;
            for (const char* req : required_exts)
            {
                if (!missing && std::none_of(exts.begin(), exts.end(), [&](const VkExtensionProperties& e) {
                        return std::strcmp(e.extensionName, req) == 0;
                    }))
                {
                    missing = req;
                }
            }
            // Guest memory is imported as host pointers, or as dma-bufs of its sections (capture layers such as
            // RenderDoc filter VK_EXT_external_memory_host).
            auto has = [&](const char* name) {
                return std::any_of(exts.begin(), exts.end(),
                                   [&](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; });
            };
            if (!missing && !has(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) &&
                !(has(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME) && has(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME)))
            {
                missing = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
            }
            const bool presents = can_present(p);
            bool drives_display = false;
            if (has(VK_EXT_PCI_BUS_INFO_EXTENSION_NAME))
            {
                VkPhysicalDevicePCIBusInfoPropertiesEXT pci{};
                pci.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
                VkPhysicalDeviceProperties2 props2{};
                props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                props2.pNext = &pci;
                vkGetPhysicalDeviceProperties2(p, &props2);
                const platform::PciAddress at{pci.pciDomain, pci.pciBus, pci.pciDevice, pci.pciFunction};
                drives_display = std::find(displays.begin(), displays.end(), at) != displays.end();
            }
            VkPhysicalDeviceMemoryProperties mem{};
            vkGetPhysicalDeviceMemoryProperties(p, &mem);
            VkDeviceSize local_bytes = 0;
            for (uint32_t h = 0; h < mem.memoryHeapCount; ++h)
            {
                if (mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                {
                    local_bytes += mem.memoryHeaps[h].size;
                }
            }
            const char* type = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU     ? "discrete"
                               : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? "integrated"
                                                                                            : "other";
            AME_LOG_INFO("d3d12_xs", "Vulkan device [%u] %s (%s, %llu MiB%s%s%s)", index, props.deviceName, type,
                         static_cast<unsigned long long>(local_bytes >> 20), drives_display ? ", display" : "",
                         missing ? ", unusable" : "",
                         be->surface_ == VK_NULL_HANDLE ? "" : (presents ? ", present" : ", no present"));
            if (missing)
            {
                continue;
            }
            const bool preferred = wanted_index ? *wanted_index == index
                                                : (!config.preferred_device.empty() &&
                                                   containsIcase(props.deviceName, config.preferred_device));
            // The GPU that scans out presents without a relay copy, and on hybrid laptops it is the discrete one
            // with its own VRAM; wave64 code runs on 32-wide subgroups there.
            matched_preference = matched_preference || preferred;
            const int type_rank = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU     ? 2
                                  : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 1
                                                                                               : 0;
            const DeviceRank rank{preferred, drives_display, presents, type_rank, local_bytes};
            if (!best || rank > *best)
            {
                best = rank;
                be->physical_ = p;
                be->device_name_ = props.deviceName;
                be->vendor_id_ = props.vendorID;
                be->submit_split_draws_ = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 16 : 0;
                be->min_ssbo_alignment_ = std::max<VkDeviceSize>({4, props.limits.minStorageBufferOffsetAlignment,
                                                                  ame::config().vk.min_ssbo_align});
                be->max_ssbo_range_ = std::max<VkDeviceSize>(props.limits.maxStorageBufferRange, 128u << 20);
                be->can_present_ = presents;
            }
        }
        if (be->physical_ == VK_NULL_HANDLE)
        {
            setError(error, "no Vulkan 1.3 device with VK_EXT_shader_object + VK_EXT_descriptor_buffer + "
                             "VK_EXT_external_memory_host (or dma-buf import)");
            return nullptr;
        }
        if (!config.preferred_device.empty() && !matched_preference)
        {
            AME_LOG_WARN("d3d12_xs", "AME_VK_DEVICE=%s matches no usable device", config.preferred_device.c_str());
        }
        AME_LOG_INFO("d3d12_xs", "Selected Vulkan device %s (%s)", be->device_name_.c_str(),
                     matched_preference ? "AME_VK_DEVICE"
                                        : "default: display GPU, then discrete, then most VRAM; "
                                          "AME_VK_DEVICE=<index|name> overrides");
        if (ame::config().vk.min_ssbo_align != 0u)
        {
            AME_LOG_INFO("d3d12_xs", "storage buffers bound at %llu-byte aligned offsets (AME_VK_MIN_SSBO_ALIGN)",
                         static_cast<unsigned long long>(be->min_ssbo_alignment_));
        }
        if (be->surface_ != VK_NULL_HANDLE && !be->can_present_)
        {
            AME_LOG_WARN("d3d12_xs", "%s cannot present to the window; presents are counted but not shown",
                         be->device_name_.c_str());
        }

        VkPhysicalDeviceDescriptorBufferPropertiesEXT db_props{};
        db_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT;
        VkPhysicalDeviceShaderObjectPropertiesEXT so_props{};
        so_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_PROPERTIES_EXT;
        so_props.pNext = &db_props;
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_props{};
        host_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
        host_props.pNext = &so_props;
        VkPhysicalDeviceVulkan12Properties p12{};
        p12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
        p12.pNext = &host_props;
        VkPhysicalDeviceVulkan13Properties p13{};
        p13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
        p13.pNext = &p12;
        VkPhysicalDeviceMeshShaderPropertiesEXT mesh_props{};
        mesh_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT;
        VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT dgc_props{};
        dgc_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_PROPERTIES_EXT;
        void* props_head = &p13;
        {
            // Extension structures are chained only where the extension exists.
            uint32_t count = 0;
            vkEnumerateDeviceExtensionProperties(be->physical_, nullptr, &count, nullptr);
            std::vector<VkExtensionProperties> list(count);
            vkEnumerateDeviceExtensionProperties(be->physical_, nullptr, &count, list.data());
            auto listed = [&](const char* name) {
                return std::any_of(list.begin(), list.end(), [&](const VkExtensionProperties& e) {
                    return std::strcmp(e.extensionName, name) == 0;
                });
            };
            if (listed(VK_EXT_MESH_SHADER_EXTENSION_NAME))
            {
                mesh_props.pNext = props_head;
                props_head = &mesh_props;
            }
            if (listed(VK_EXT_DEVICE_GENERATED_COMMANDS_EXTENSION_NAME))
            {
                dgc_props.pNext = props_head;
                props_head = &dgc_props;
            }
        }
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = props_head;
        vkGetPhysicalDeviceProperties2(be->physical_, &props2);
        be->max_mesh_groups_ = {mesh_props.maxMeshWorkGroupCount[0], mesh_props.maxMeshWorkGroupCount[1],
                                mesh_props.maxMeshWorkGroupCount[2]};
        be->max_mesh_group_total_ = mesh_props.maxMeshWorkGroupTotalCount;
        be->max_compute_groups_ = {props2.properties.limits.maxComputeWorkGroupCount[0],
                                   props2.properties.limits.maxComputeWorkGroupCount[1],
                                   props2.properties.limits.maxComputeWorkGroupCount[2]};
        dgc_props.pNext = nullptr;
        be->dgc_props_ = dgc_props;
        be->min_subgroup_ = p13.minSubgroupSize;
        be->radv_ = p12.driverID == VK_DRIVER_ID_MESA_RADV;
        be->integrated_gpu_ = props2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        const bool nvidia = p12.driverID == VK_DRIVER_ID_NVIDIA_PROPRIETARY;
        be->serialize_memory_ops_ = nvidia;
        be->guard_host_memory_ = nvidia;
        be->memory_log_ = ame::config().vk.memory_log;
        const uint64_t memory = platform::vmMemoryLimit();
        const uint32_t hw_threads = std::max(1u, std::thread::hardware_concurrency());
        const Config& cfg = ame::config();
        std::optional<MachineTier> tier_override;
        switch (cfg.compile.tier)
        {
        case CompileTier::automatic: break;
        case CompileTier::low: tier_override = MachineTier::low; break;
        case CompileTier::standard: tier_override = MachineTier::standard; break;
        case CompileTier::high: tier_override = MachineTier::high; break;
        case CompileTier::workstation: tier_override = MachineTier::workstation; break;
        }
        be->compile_policy_ = chooseCompilePolicy(nvidia, memory, hw_threads, tier_override);
        if (const uint64_t mib = cfg.compile.budget_mib; mib != 0)
        {
            be->compile_policy_.budget = mib << 20;
            be->compile_policy_.exclusive_bytes = be->compile_policy_.budget / 2;
        }
        be->compile_policy_.max_jobs = cfg.compile.max_jobs.value_or(be->compile_policy_.max_jobs);
        // AME_COMPILE_MAX_WORDS: refuse larger modules on any driver (0 = no limit).
        be->compile_policy_.max_words = cfg.compile.max_words.value_or(be->compile_policy_.max_words);
        AME_LOG_INFO("d3d12_xs",
                     "driver compiles: tier %s (%u threads, %.1f GiB), budget %.1f GiB, max jobs %u, private limit %.1f "
                     "GiB, max words %llu",
                     machineTierName(be->compile_policy_.tier), hw_threads, static_cast<double>(memory) / (1ull << 30),
                     static_cast<double>(be->compile_policy_.budget) / (1ull << 30), be->compile_policy_.max_jobs,
                     static_cast<double>(be->compile_policy_.private_limit) / (1ull << 30),
                     static_cast<unsigned long long>(be->compile_policy_.max_words));
        be->subgroup_size_stages_ = p13.requiredSubgroupSizeStages;
        be->max_subgroup_ = p13.maxSubgroupSize;
        be->host_pointer_alignment_ = std::max<VkDeviceSize>(4096, host_props.minImportedHostPointerAlignment);
        be->desc_sizes_.storage_buffer = db_props.storageBufferDescriptorSize;
        be->desc_sizes_.uniform_texel_buffer = db_props.uniformTexelBufferDescriptorSize;
        be->desc_sizes_.storage_texel_buffer = db_props.storageTexelBufferDescriptorSize;
        be->desc_sizes_.sampled_image = db_props.sampledImageDescriptorSize;
        be->desc_sizes_.storage_image = db_props.storageImageDescriptorSize;
        be->desc_sizes_.sampler = db_props.samplerDescriptorSize;
        be->desc_sizes_.offset_alignment = std::max<VkDeviceSize>(1, db_props.descriptorBufferOffsetAlignment);
        vkGetPhysicalDeviceMemoryProperties(be->physical_, &be->mem_props_);
        for (uint32_t f = 1; f < be->texel_formats_.size(); ++f)
        {
            VkFormatProperties fp{};
            vkGetPhysicalDeviceFormatProperties(be->physical_, static_cast<VkFormat>(f), &fp);
            be->texel_formats_[f] = ((fp.bufferFeatures & VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT) ? 1u : 0u) |
                                    ((fp.bufferFeatures & VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT) ? 2u : 0u);
        }
        {
            // Decided before the cache directory is named: the bounds checks are part of the compiled code.
            VkPhysicalDeviceFeatures core{};
            vkGetPhysicalDeviceFeatures(be->physical_, &core);
            be->robust_buffers_ = core.robustBufferAccess == VK_TRUE && ame::config().vk.robust_buffers;
        }
        be->shader_cache_dir_ = shaderCacheDirectory(so_props, be->robust_buffers_);

        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(be->physical_, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(be->physical_, nullptr, &n, exts.data());
        auto has_ext = [&](const char* name) {
            return std::any_of(exts.begin(), exts.end(),
                               [&](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; });
        };
        std::vector<const char*> dev_exts(std::begin(required_exts), std::end(required_exts));
        be->host_import_ = has_ext(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
        if (be->host_import_)
        {
            dev_exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
        }
        else
        {
            AME_LOG_WARN("d3d12_xs", "%s: no VK_EXT_external_memory_host; guest memory is imported as dma-bufs",
                         be->device_name_.c_str());
        }
        const bool has_robustness2 = has_ext(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);
        const bool has_derivatives = has_ext(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
        if (has_robustness2)
        {
            dev_exts.push_back(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);
        }
        if (has_derivatives)
        {
            dev_exts.push_back(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
        }
        // Exact gather4_l / gather4_b (shader::TargetFeatures::gather_bias_lod_amd); RADV has it, NVIDIA does not.
        be->gather_bias_lod_amd_ = has_ext(VK_AMD_TEXTURE_GATHER_BIAS_LOD_EXTENSION_NAME);
        // AME_SHADER_GATHER_LOD=0 uses the portable gather4_l / gather4_b fallback even where the extension exists
        // (to reproduce the NVIDIA translation on RADV).
        if (!ame::config().vk.gather_lod)
        {
            be->gather_bias_lod_amd_ = false;
        }
        // AME_SHADER_SUBGROUP32=1 translates wave64 as on a device without 64-wide subgroups (dual-banked).
        if (ame::config().vk.subgroup32)
        {
            be->force_subgroup32_ = true;
        }
        // Runtime-format typed buffers as texel buffers only where that is verified: the NVIDIA driver (610.57)
        // drops every texel buffer access of a VK_EXT_shader_object shader whose descriptors come from a descriptor
        // buffer (pipelines and classic descriptor sets work). AME_SHADER_TEXEL_BUFFERS=0|1 overrides.
        be->texel_buffers_ = ame::config().vk.texel_buffers.value_or(be->radv_);
        if (be->gather_bias_lod_amd_)
        {
            dev_exts.push_back(VK_AMD_TEXTURE_GATHER_BIAS_LOD_EXTENSION_NAME);
        }
        // Native fmin/fmax atomics (shader::TargetFeatures::atomic_float*_min_max); RADV has them, NVIDIA does not.
        const bool has_atomic_float2 = has_ext(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME) &&
                                       has_ext(VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME);
        if (has_atomic_float2)
        {
            dev_exts.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
            dev_exts.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME);
        }
        // 64-bit image atomics on R64ui views of 64-bit texel images (shader::TargetFeatures::image_int64_atomics).
        const bool has_image_atomic_int64 = has_ext(VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME);
        if (has_image_atomic_int64)
        {
            dev_exts.push_back(VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME);
        }
        // Lanes as invocations with real subgroup operations (shader::TargetFeatures::maximal_reconvergence): the
        // invocations active at a subgroup operation are then exactly the lanes EXEC would hold.
        const bool has_max_reconvergence = has_ext(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME) &&
                                           has_ext(VK_KHR_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_EXTENSION_NAME);
        if (has_max_reconvergence)
        {
            dev_exts.push_back(VK_KHR_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_EXTENSION_NAME);
            dev_exts.push_back(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME);
        }
        // Traversals lifted to native ray queries (shader::TargetFeatures::rt_native) over the acceleration
        // structures the HLE builder makes (bvh_builder.hpp), opt-in with AME_RT_NATIVE=1.
        const bool has_ray_query = bvh_builder::settings().native &&
                                   has_ext(VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
                                   has_ext(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
                                   has_ext(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        if (has_ray_query)
        {
            dev_exts.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
            dev_exts.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
            dev_exts.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
        }
        // Budget-aware residency and paging: device-local memory is prioritized and marked pageable when the driver
        // supports it, with host-memory overflow when VRAM approaches budget or fails to allocate.
        const bool has_budget = has_ext(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        if (has_budget)
        {
            dev_exts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        }
        const bool has_memory_priority = has_ext(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
        if (has_memory_priority)
        {
            dev_exts.push_back(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
        }
        const bool has_pageable = has_memory_priority && has_ext(VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME);
        if (has_pageable)
        {
            dev_exts.push_back(VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME);
        }
        be->dma_buf_import_ = has_ext(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) &&
                              has_ext(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
        if (be->dma_buf_import_)
        {
            dev_exts.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
            dev_exts.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
            const auto limits = platform::vmDmabufLimits();
            be->dma_buf_max_bytes_ = limits.max_bytes;
            be->dma_buf_max_parts_ = limits.max_parts;
        }
        be->drm_format_modifier_ = has_ext(VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME);
        if (be->drm_format_modifier_)
        {
            dev_exts.push_back(VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME);
        }
        // On a device loss, the fault addresses are mapped back to guest imports (reportDeviceFault).
        const bool has_fault = has_ext(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
        if (has_fault)
        {
            dev_exts.push_back(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
        }
        be->submit_split_draws_ = ame::config().vk.submit_split.value_or(be->submit_split_draws_);
        if (be->submit_split_draws_ != 0)
        {
            AME_LOG_INFO("d3d12_xs", "command lists are submitted in pieces of %u draws/dispatches (AME_SUBMIT_SPLIT)",
                         be->submit_split_draws_);
        }
        // VK_AMD_buffer_marker writes a 32-bit value once preceding commands reach a pipeline stage, without a
        // barrier: Write32BitValueTopOfPipeX / BottomOfShaderX map to it, and AME_GPU_MARKERS uses it for breadcrumbs.
        const bool has_buffer_marker = has_ext(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
        if (has_buffer_marker)
        {
            dev_exts.push_back(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
        }
        const bool has_markers = ame::config().debug.gpu_markers && has_buffer_marker;
        const bool has_binding_report = be->address_report_ && has_ext(VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME);
        if (has_binding_report)
        {
            dev_exts.push_back(VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME);
        }
        // Graphics: shader objects take every piece of state dynamically; these extensions cover the D3D12 state
        // that core 1.3 lacks (mesh shaders for NGG programs, barycentrics and stencil export for translated PS).
        const bool has_eds3 = has_ext(VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
        const bool has_mesh = has_ext(VK_EXT_MESH_SHADER_EXTENSION_NAME);
        const bool has_bary = has_ext(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
        const bool has_clip = has_ext(VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME);
        const bool has_vid = has_ext(VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME);
        const bool has_custom_border = has_ext(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME);
        const bool has_conditional = has_ext(VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME); // SetPredication
        for (const char* e : {VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME, VK_EXT_MESH_SHADER_EXTENSION_NAME,
                              VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME, VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME,
                              VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME, VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME,
                              VK_EXT_PRIMITIVE_TOPOLOGY_LIST_RESTART_EXTENSION_NAME,
                              VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME, VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME})
        {
            if (has_ext(e))
            {
                dev_exts.push_back(e);
            }
        }
        // ExecuteIndirect signatures that change state per command (root constants, vertex and index buffers) and
        // dispatches with a count buffer run as generated commands; VK_KHR_maintenance5 is a dependency.
        const bool has_dgc =
            has_ext(VK_EXT_DEVICE_GENERATED_COMMANDS_EXTENSION_NAME) && has_ext(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
        if (has_dgc)
        {
            dev_exts.push_back(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
            dev_exts.push_back(VK_EXT_DEVICE_GENERATED_COMMANDS_EXTENSION_NAME);
        }
        // Depth/stencil planes are filled on the queue that reads them, a compute queue too: copying a depth or
        // stencil aspect to a buffer there needs VK_KHR_maintenance10 (VUID-vkCmdCopyImageToBuffer-commandBuffer-10216)
        // and the format's *_COPY_ON_COMPUTE_QUEUE feature, which both test GPUs have for their depth formats.
        const bool has_maintenance10 = has_ext(VK_KHR_MAINTENANCE_10_EXTENSION_NAME);
        if (has_maintenance10)
        {
            dev_exts.push_back(VK_KHR_MAINTENANCE_10_EXTENSION_NAME);
        }
        if (be->can_present_)
        {
            be->can_present_ = has_ext(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
            if (be->can_present_)
            {
                dev_exts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
                be->hdr_metadata_ = has_ext(VK_EXT_HDR_METADATA_EXTENSION_NAME);
                if (be->hdr_metadata_)
                {
                    dev_exts.push_back(VK_EXT_HDR_METADATA_EXTENSION_NAME);
                }
            }
        }

        // Enable every core feature the device has (the translated SPIR-V uses a wide and shader-dependent mix:
        // int64/int16/int8/fp16, descriptor indexing, storage formats without format), minus robustness and
        // capture/replay, plus the extension features above.
        VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3{};
        eds3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT;
        VkPhysicalDeviceMeshShaderFeaturesEXT mesh{};
        mesh.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
        VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR bary{};
        bary.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR;
        VkPhysicalDeviceDepthClipEnableFeaturesEXT clip{};
        clip.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT;
        VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT vid{};
        vid.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT;
        VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT atomic_float2{};
        atomic_float2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT;
        VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT image_atomic_int64{};
        image_atomic_int64.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT;
        VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR max_reconvergence{};
        max_reconvergence.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
        VkPhysicalDeviceFaultFeaturesEXT fault{};
        fault.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT;
        VkPhysicalDeviceAddressBindingReportFeaturesEXT binding_report{};
        binding_report.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ADDRESS_BINDING_REPORT_FEATURES_EXT;
        VkPhysicalDeviceMemoryPriorityFeaturesEXT mem_priority{};
        mem_priority.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
        VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT pageable{};
        pageable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT;
        VkPhysicalDeviceCustomBorderColorFeaturesEXT custom_border{};
        custom_border.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT;
        VkPhysicalDeviceConditionalRenderingFeaturesEXT conditional{};
        conditional.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT;
        VkPhysicalDeviceAccelerationStructureFeaturesKHR accel{};
        accel.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        VkPhysicalDeviceRayQueryFeaturesKHR ray_query{};
        ray_query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
        VkPhysicalDeviceMaintenance5FeaturesKHR maintenance5{};
        maintenance5.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
        VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT dgc{};
        dgc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT;
        VkPhysicalDeviceMaintenance10FeaturesKHR maintenance10{};
        maintenance10.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_10_FEATURES_KHR;
        void* gfx_chain = nullptr;
        auto chain = [&](auto& s, bool present) {
            if (present)
            {
                s.pNext = gfx_chain;
                gfx_chain = &s;
            }
        };
        chain(eds3, has_eds3);
        chain(mesh, has_mesh);
        chain(bary, has_bary);
        chain(clip, has_clip);
        chain(vid, has_vid);
        chain(atomic_float2, has_atomic_float2);
        chain(image_atomic_int64, has_image_atomic_int64);
        chain(max_reconvergence, has_max_reconvergence);
        chain(fault, has_fault);
        chain(binding_report, has_binding_report);
        chain(mem_priority, has_memory_priority);
        chain(pageable, has_pageable);
        chain(custom_border, has_custom_border);
        chain(conditional, has_conditional);
        chain(accel, has_ray_query);
        chain(ray_query, has_ray_query);
        chain(maintenance5, has_dgc);
        chain(dgc, has_dgc);
        chain(maintenance10, has_maintenance10);
        const bool has_exec_props =
            config.pipeline_statistics && has_ext(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        if (has_exec_props)
        {
            dev_exts.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        }
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR exec_props{};
        exec_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
        chain(exec_props, has_exec_props);
        VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR deriv{};
        deriv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR;
        deriv.pNext = gfx_chain;
        VkPhysicalDeviceRobustness2FeaturesEXT robust2{};
        robust2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
        robust2.pNext = has_derivatives ? static_cast<void*>(&deriv) : gfx_chain;
        VkPhysicalDeviceDescriptorBufferFeaturesEXT dbf{};
        dbf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT;
        dbf.pNext = has_robustness2 ? static_cast<void*>(&robust2) : (has_derivatives ? static_cast<void*>(&deriv) : gfx_chain);
        VkPhysicalDeviceShaderObjectFeaturesEXT sof{};
        sof.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT;
        sof.pNext = &dbf;
        VkPhysicalDeviceVulkan13Features f13{};
        f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        f13.pNext = &sof;
        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        f12.pNext = &f13;
        VkPhysicalDeviceVulkan11Features f11{};
        f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        f11.pNext = &f12;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f11;
        vkGetPhysicalDeviceFeatures2(be->physical_, &f2);

        if (!f12.timelineSemaphore || !f12.bufferDeviceAddress || !f13.synchronization2 || !sof.shaderObject ||
            !dbf.descriptorBuffer)
        {
            setError(error, "device lacks timelineSemaphore/bufferDeviceAddress/synchronization2/shaderObject/"
                             "descriptorBuffer");
            return nullptr;
        }
        // On the hardware a buffer access outside its V# reads 0 and drops the store, and title shaders rely on
        // it (index and attribute fetches of threads past the last vertex). Translated buffer accesses are plain
        // storage buffer accesses, so without robust buffer access they leave the buffer and fault the GPU.
        // AME_VK_ROBUST_BUFFERS=0 turns it off for measurements.
        if (!be->robust_buffers_)
        {
            f2.features.robustBufferAccess = VK_FALSE;
        }
        be->image_addresses_ = be->address_report_ && f12.bufferDeviceAddressCaptureReplay;
        f12.bufferDeviceAddressCaptureReplay =
            (config.capture_replay || be->image_addresses_) && f12.bufferDeviceAddressCaptureReplay;
        f12.bufferDeviceAddressMultiDevice = VK_FALSE;
        f13.robustImageAccess = VK_FALSE;
        dbf.descriptorBufferCaptureReplay = config.capture_replay && dbf.descriptorBufferCaptureReplay;
        dbf.descriptorBufferImageLayoutIgnored = VK_FALSE;
        dbf.descriptorBufferPushDescriptors = VK_FALSE;
        robust2.robustBufferAccess2 = VK_FALSE;
        robust2.robustImageAccess2 = VK_FALSE;
        be->null_descriptor_ = has_robustness2 && robust2.nullDescriptor;
        mesh.primitiveFragmentShadingRateMeshShader = VK_FALSE; // needs VK_KHR_fragment_shading_rate
        be->mesh_shaders_ = has_mesh && mesh.meshShader;
        be->geometry_shaders_ = f2.features.geometryShader;
        be->occlusion_query_precise_ = f2.features.occlusionQueryPrecise;
        be->conditional_rendering_ = has_conditional && conditional.conditionalRendering;
        conditional.inheritedConditionalRendering = VK_FALSE;
        be->pipeline_statistics_query_ = f2.features.pipelineStatisticsQuery;
        be->storage_image_write_without_format_ = f2.features.shaderStorageImageWriteWithoutFormat != VK_FALSE;
        be->depth_clip_ = has_clip && clip.depthClipEnable;
        be->custom_border_color_ =
            has_custom_border && custom_border.customBorderColors && custom_border.customBorderColorWithoutFormat;
        fault.deviceFaultVendorBinary = VK_FALSE;
        be->device_fault_ = has_fault && fault.deviceFault;
        be->memory_budget_ = has_budget;
        be->memory_priority_ = has_memory_priority && mem_priority.memoryPriority;
        be->pageable_memory_ = has_pageable && pageable.pageableDeviceLocalMemory && be->memory_priority_;
        if (!be->memory_priority_)
        {
            pageable.pageableDeviceLocalMemory = VK_FALSE;
        }
        // Only RADV is known to lower them to the RDNA2 instructions, whose NaN and denormal behaviour the translated
        // programs expect; elsewhere the translator's compare-exchange loop is exact.
        be->atomic_float32_min_max_ = has_atomic_float2 && atomic_float2.shaderBufferFloat32AtomicMinMax && be->radv_;
        be->atomic_float64_min_max_ = has_atomic_float2 && atomic_float2.shaderBufferFloat64AtomicMinMax && be->radv_;
        // AME_SHADER_FLOAT_ATOMICS=0 uses the compare-exchange loops even on RADV (the NVIDIA translation).
        if (!ame::config().vk.float_atomics)
        {
            be->atomic_float32_min_max_ = false;
            be->atomic_float64_min_max_ = false;
        }
        image_atomic_int64.sparseImageInt64Atomics = VK_FALSE;
        be->image_int64_atomics_ =
            has_image_atomic_int64 && image_atomic_int64.shaderImageInt64Atomics && f12.shaderBufferInt64Atomics;
        if (!be->image_int64_atomics_)
        {
            AME_LOG_WARN("d3d12_xs", "no shaderImageInt64Atomics unavailable: programs with 64-bit image atomics will not "
                               "translate");
        }
        be->maximal_reconvergence_ = has_max_reconvergence && max_reconvergence.shaderMaximalReconvergence;
        dgc.dynamicGeneratedPipelineLayout = VK_FALSE;
        {
            VkShaderStageFlags needed = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
                                        VK_SHADER_STAGE_COMPUTE_BIT;
            if (be->geometry_shaders_)
            {
                needed |= VK_SHADER_STAGE_GEOMETRY_BIT;
            }
            if (be->mesh_shaders_)
            {
                needed |= VK_SHADER_STAGE_MESH_BIT_EXT;
            }
            be->generated_commands_ =
                has_dgc && maintenance5.maintenance5 && dgc.deviceGeneratedCommands &&
                (be->dgc_props_.supportedIndirectCommandsShaderStages & needed) == needed &&
                (be->dgc_props_.supportedIndirectCommandsInputModes & VK_INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT) &&
                be->dgc_props_.maxIndirectSequenceCount >= 65535u;
            AME_LOG_INFO("d3d12_xs", "%s: ExecuteIndirect generated commands %s", be->device_name_.c_str(),
                         be->generated_commands_ ? "on" : "unsupported (per-command state and count buffers of "
                                                           "dispatches are skipped)");
        }
        // Byte and short buffer stores as native 8- and 16-bit stores (shader::TargetFeatures::narrow_stores).
        be->narrow_stores_ =
            f11.storageBuffer16BitAccess && f12.storageBuffer8BitAccess && ame::config().vk.narrow_stores;
        accel.accelerationStructureCaptureReplay = VK_FALSE;
        accel.accelerationStructureHostCommands = VK_FALSE;
        be->ray_query_ = has_ray_query && accel.accelerationStructure && ray_query.rayQuery;
        if (has_ray_query)
        {
            AME_LOG_INFO("d3d12_xs", "%s: native ray queries %s (AME_RT_NATIVE)", be->device_name_.c_str(),
                         be->ray_query_ ? "on" : "unsupported");
        }
        be->timestamp_period_ns_ = props2.properties.limits.timestampPeriod;
        be->full_subgroups_ = f13.computeFullSubgroups;
        if (!f13.subgroupSizeControl)
        {
            be->min_subgroup_ = be->max_subgroup_ = 0;
        }

        // Queues: one universal queue plus up to kMaxComputeQueues from a compute-only family.
        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(be->physical_, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(qf_count);
        vkGetPhysicalDeviceQueueFamilyProperties(be->physical_, &qf_count, families.data());
        std::optional<uint32_t> universal;
        std::optional<uint32_t> compute;
        for (uint32_t i = 0; i < qf_count; ++i)
        {
            const auto flags = families[i].queueFlags;
            if (!universal && (flags & VK_QUEUE_GRAPHICS_BIT) && (flags & VK_QUEUE_COMPUTE_BIT))
            {
                universal = i;
            }
            if (!compute && !(flags & VK_QUEUE_GRAPHICS_BIT) && (flags & VK_QUEUE_COMPUTE_BIT))
            {
                compute = i;
            }
        }
        if (!universal && compute)
        {
            universal = compute;
            compute.reset();
        }
        if (!universal)
        {
            setError(error, "no compute queue family");
            return nullptr;
        }
        // A queue of its own for sparse binding: binds happen inside resolve() and remapped(), which can run
        // while a D3D12 queue's submit mutex is held, so they must not need any of those queues.
        std::optional<uint32_t> sparse;
        if (f2.features.sparseBinding && f2.features.sparseResidencyBuffer && f2.features.sparseResidencyAliased)
        {
            for (uint32_t i = 0; i < qf_count && !sparse; ++i)
            {
                if ((families[i].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT) && i != *universal && (!compute || i != *compute))
                {
                    sparse = i;
                }
            }
        }
        std::array<float, kMaxComputeQueues> prio{};
        prio.fill(1.0f);
        const uint32_t universal_count = std::min(families[*universal].queueCount, 2u);
        VkDeviceQueueCreateInfo qci[3]{};
        uint32_t qci_count = 1;
        qci[0].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci[0].queueFamilyIndex = *universal;
        qci[0].queueCount = universal_count;
        qci[0].pQueuePriorities = prio.data();
        uint32_t compute_count = 0;
        if (compute)
        {
            compute_count = std::min(families[*compute].queueCount, kMaxComputeQueues);
            qci[1].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            qci[1].queueFamilyIndex = *compute;
            qci[1].queueCount = compute_count;
            qci[1].pQueuePriorities = prio.data();
            qci_count = 2;
        }
        if (sparse)
        {
            qci[qci_count].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            qci[qci_count].queueFamilyIndex = *sparse;
            qci[qci_count].queueCount = 1;
            qci[qci_count].pQueuePriorities = prio.data();
            ++qci_count;
        }

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &f2;
        // AME_AFTERMATH: Nsight Aftermath crash dumps, configured per device through VK_NV_device_diagnostics_config.
        VkDeviceDiagnosticsConfigCreateInfoNV diagnostics{};
        if (has_ext(VK_NV_DEVICE_DIAGNOSTICS_CONFIG_EXTENSION_NAME) && aftermathEnable())
        {
            dev_exts.push_back(VK_NV_DEVICE_DIAGNOSTICS_CONFIG_EXTENSION_NAME);
            if (has_ext(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME))
            {
                dev_exts.push_back(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
            }
            diagnostics.sType = VK_STRUCTURE_TYPE_DEVICE_DIAGNOSTICS_CONFIG_CREATE_INFO_NV;
            diagnostics.pNext = dci.pNext;
            diagnostics.flags = aftermathDiagnosticsFlags();
            dci.pNext = &diagnostics;
        }
        dci.queueCreateInfoCount = qci_count;
        dci.pQueueCreateInfos = qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
        dci.ppEnabledExtensionNames = dev_exts.data();
        if (VkResult r = vkCreateDevice(be->physical_, &dci, nullptr, &be->device_); r != VK_SUCCESS)
        {
            setError(error, "vkCreateDevice failed (" + std::to_string(r) + ")");
            return nullptr;
        }

#define AME_VK_LOAD(name) be->name = reinterpret_cast<PFN_##name>(vkGetDeviceProcAddr(be->device_, #name))
        AME_VK_LOAD(vkCreateShadersEXT);
        AME_VK_LOAD(vkDestroyShaderEXT);
        AME_VK_LOAD(vkGetShaderBinaryDataEXT);
        AME_VK_LOAD(vkCmdBindShadersEXT);
        AME_VK_LOAD(vkGetDescriptorSetLayoutSizeEXT);
        AME_VK_LOAD(vkGetDescriptorSetLayoutBindingOffsetEXT);
        AME_VK_LOAD(vkGetDescriptorEXT);
        if (ame::config().vk.descriptor_audit && be->vkGetDescriptorEXT)
        {
            be->descriptor_audit_ = std::make_unique<DescriptorAudit>(be->device_, be->vkGetDescriptorEXT,
                                                                      be->desc_sizes_.sampled_image,
                                                                      be->desc_sizes_.storage_image);
            be->vkGetDescriptorEXT = DescriptorAudit::checkedGetDescriptor();
            be->descriptor_audit_->setRegionDescriber(
                [raw = be.get()](const uint8_t* base) { return raw->describeArena(base); });
            be->descriptor_audit_->setQueueProgress([raw = be.get()](uint32_t queue) {
                uint64_t done = 0;
                if (queue < raw->queues_.size())
                {
                    vkGetSemaphoreCounterValue(raw->device_, raw->queues_[queue]->progress, &done);
                }
                return done;
            });
        }
        AME_VK_LOAD(vkCmdBindDescriptorBuffersEXT);
        AME_VK_LOAD(vkCmdSetDescriptorBufferOffsetsEXT);
        AME_VK_LOAD(vkGetMemoryHostPointerPropertiesEXT);
        AME_VK_LOAD(vkCmdSetVertexInputEXT);
        AME_VK_LOAD(vkCmdSetPolygonModeEXT);
        AME_VK_LOAD(vkCmdSetRasterizationSamplesEXT);
        AME_VK_LOAD(vkCmdSetSampleMaskEXT);
        AME_VK_LOAD(vkCmdSetAlphaToCoverageEnableEXT);
        AME_VK_LOAD(vkCmdSetAlphaToOneEnableEXT);
        AME_VK_LOAD(vkCmdSetLogicOpEnableEXT);
        AME_VK_LOAD(vkCmdSetColorBlendEnableEXT);
        AME_VK_LOAD(vkCmdSetColorBlendEquationEXT);
        AME_VK_LOAD(vkCmdSetColorWriteMaskEXT);
        AME_VK_LOAD(vkCmdSetDepthClampEnableEXT);
        AME_VK_LOAD(vkCmdSetDepthClipEnableEXT);
        AME_VK_LOAD(vkCmdSetTessellationDomainOriginEXT);
        AME_VK_LOAD(vkCmdDrawMeshTasksEXT);
        AME_VK_LOAD(vkCmdDrawMeshTasksIndirectEXT);
        AME_VK_LOAD(vkCmdDrawMeshTasksIndirectCountEXT);
        if (be->generated_commands_)
        {
            AME_VK_LOAD(vkGetGeneratedCommandsMemoryRequirementsEXT);
            AME_VK_LOAD(vkCmdExecuteGeneratedCommandsEXT);
            AME_VK_LOAD(vkCreateIndirectCommandsLayoutEXT);
            AME_VK_LOAD(vkDestroyIndirectCommandsLayoutEXT);
        }
        if (be->conditional_rendering_)
        {
            AME_VK_LOAD(vkCmdBeginConditionalRenderingEXT);
            AME_VK_LOAD(vkCmdEndConditionalRenderingEXT);
        }
        if (be->dma_buf_import_)
        {
            AME_VK_LOAD(vkGetMemoryFdPropertiesKHR);
        }
        if (be->device_fault_)
        {
            AME_VK_LOAD(vkGetDeviceFaultInfoEXT);
        }
        if (has_buffer_marker)
        {
            AME_VK_LOAD(vkCmdWriteBufferMarkerAMD);
            AME_VK_LOAD(vkCmdWriteBufferMarker2AMD);
        }
        if (be->pageable_memory_)
        {
            AME_VK_LOAD(vkSetDeviceMemoryPriorityEXT);
        }
        if (be->ray_query_)
        {
            AME_VK_LOAD(vkCreateAccelerationStructureKHR);
            AME_VK_LOAD(vkDestroyAccelerationStructureKHR);
            AME_VK_LOAD(vkGetAccelerationStructureBuildSizesKHR);
            AME_VK_LOAD(vkGetAccelerationStructureDeviceAddressKHR);
            AME_VK_LOAD(vkCmdBuildAccelerationStructuresKHR);
            AME_VK_LOAD(vkCmdCopyAccelerationStructureKHR);
            VkPhysicalDeviceAccelerationStructurePropertiesKHR asp{};
            asp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
            VkPhysicalDeviceProperties2 p2{};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &asp;
            vkGetPhysicalDeviceProperties2(be->physical_, &p2);
            be->as_scratch_alignment_ = std::max<VkDeviceSize>(asp.minAccelerationStructureScratchOffsetAlignment, 1u);
        }
#undef AME_VK_LOAD

        auto add_queue = [&](uint32_t family, uint32_t index) {
            auto q = std::make_unique<VkQueueState>();
            q->family = family;
            q->has_graphics = (families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
            vkGetDeviceQueue(be->device_, family, index, &q->queue);
            q->progress = be->createTimeline(0);
            VkCommandPoolCreateInfo pci{};
            pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            pci.queueFamilyIndex = family;
            vkCreateCommandPool(be->device_, &pci, nullptr, &q->pool);
            q->index = static_cast<uint32_t>(be->queues_.size());
            be->queues_.push_back(std::move(q));
        };
        be->universal_family_ = *universal;
        be->universal_count_ = universal_count;
        for (uint32_t i = 0; i < universal_count; ++i)
        {
            add_queue(*universal, i);
        }
        for (uint32_t i = 0; i < compute_count; ++i)
        {
            add_queue(*compute, i);
        }
        be->queue_families_.push_back(*universal);
        if (compute_count != 0)
        {
            be->queue_families_.push_back(*compute);
        }
        if (sparse)
        {
            vkGetDeviceQueue(be->device_, *sparse, 0, &be->sparse_queue_);
            VkFenceCreateInfo fci{};
            fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            vkCreateFence(be->device_, &fci, nullptr, &be->sparse_fence_);
        }
        {
            // A power of two up to xmem's 256 MiB chunk, so a slab never straddles two chunks; on RADV no larger
            // than one udmabuf.
            const uint64_t mib = ame::config().vk.slab_mib;
            uint64_t bytes = std::bit_floor(mib << 20);
            if (be->radv_ && be->dma_buf_import_ && be->dma_buf_max_bytes_ >= kSparsePage && be->dma_buf_max_parts_ > 0)
            {
                bytes = std::min<uint64_t>(bytes, std::bit_floor(be->dma_buf_max_bytes_));
            }
            be->slab_bytes_ = std::max<uint64_t>(bytes, kSparsePage);
            const bool dma_buf_slabs =
                be->dma_buf_import_ && be->dma_buf_max_parts_ > 0 && be->slab_bytes_ <= be->dma_buf_max_bytes_;
            be->slab_handle_ = (be->radv_ && dma_buf_slabs) || !be->host_import_
                                   ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
                                   : VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        }

        if (has_markers && be->vkCmdWriteBufferMarkerAMD)
        {
            be->createMarkerBuffer();
        }
        if (const std::string& hook = ame::config().debug.hang_file; !hook.empty())
        {
            const uint32_t after = ame::config().debug.hang_file_ms;
            be->hang_watch_ = std::thread([b = be.get(), cmd = hook, after] { b->runHangWatch(cmd, after); });
        }
        AME_LOG_INFO("d3d12_xs", "Vulkan device: %s (vendor 0x%04X), %zu queues, subgroups %u..%u", be->device_name_.c_str(),
                     be->vendor_id_, be->queues_.size(), be->min_subgroup_, be->max_subgroup_);
        if (!be->shaderFeatures().subgroup64)
        {
            AME_LOG_INFO("d3d12_xs", "wave64: 32-wide subgroups (dual-bank / half waves)");
        }
        if (!be->shader_cache_dir_.empty())
        {
            AME_LOG_INFO("d3d12_xs", "shader cache: %s", be->shader_cache_dir_.string().c_str());
        }
        if (const uint64_t mib = ame::config().vk.vram_budget_mib; mib != 0)
        {
            be->setDeviceBudgetCap(mib << 20);
            AME_LOG_INFO("d3d12_xs", "device-local budget capped at %llu MiB (AME_VRAM_BUDGET_MIB)",
                         static_cast<unsigned long long>(mib));
        }
        AME_LOG_INFO("d3d12_xs", "device memory residency: budget=%s, priority=%s, pageable=%s",
                     be->memory_budget_ ? "on" : "off", be->memory_priority_ ? "on" : "off",
                     be->pageable_memory_ ? "on" : "off");
        if (has_budget)
        {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
            budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
            VkPhysicalDeviceMemoryProperties2 mp2{};
            mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
            mp2.pNext = &budget;
            vkGetPhysicalDeviceMemoryProperties2(be->physical_, &mp2);
            for (uint32_t h = 0; h < mp2.memoryProperties.memoryHeapCount; ++h)
            {
                const bool local = (mp2.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
                AME_LOG_INFO("d3d12_xs", "memory heap %u (%s): size %llu MiB, budget %llu MiB, used %llu MiB", h,
                             local ? "device-local" : "host",
                             static_cast<unsigned long long>(mp2.memoryProperties.memoryHeaps[h].size >> 20),
                             static_cast<unsigned long long>(budget.heapBudget[h] >> 20),
                             static_cast<unsigned long long>(budget.heapUsage[h] >> 20));
            }
        }
        return be;
    }

    namespace
    {
        // The urgency flag of the AsyncShader whose job runs on this thread, for the admission gate in compileShader.
        thread_local const std::atomic<bool>* t_compile_urgent = nullptr;
    } // namespace

    VkShaderEXT AsyncShader::get()
    {
        if (ready_.load(std::memory_order_acquire))
        {
            return shader_;
        }
        // A draw or dispatch blocks on the compile, so the frame cannot go on: guest time stops while it waits.
        const auto started = std::chrono::steady_clock::now();
        VkShaderEXT shader = VK_NULL_HANDLE;
        {
            const nt::GuestTimePause pause{compileHoldMode() != CompileHoldMode::off};
            shader = wait(true);
        }
        const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        if (waited >= 1.0 && compileHoldMode() != CompileHoldMode::off)
        {
            AME_LOG_INFO("d3d12_xs", "a draw or dispatch waited %.1f s for its shader compile with guest time paused",
                         waited);
        }
        return shader;
    }

    VkShaderEXT AsyncShader::wait(bool urgent)
    {
        if (ready_.load(std::memory_order_acquire))
        {
            return shader_;
        }
        if (urgent)
        {
            urgent_.store(true, std::memory_order_relaxed);
        }
        std::unique_lock lock(mutex_);
        if (state_ == State::queued)
        {
            state_ = State::running;
            auto job = std::move(job_);
            job_ = nullptr;
            lock.unlock();
            const std::atomic<bool>* outer = std::exchange(t_compile_urgent, &urgent_);
            const VkShaderEXT shader = job();
            t_compile_urgent = outer;
            lock.lock();
            shader_ = shader;
            state_ = State::done;
            ready_.store(true, std::memory_order_release);
            cv_.notify_all();
        }
        else
        {
            cv_.wait(lock, [&] { return state_ == State::done; });
        }
        return shader_;
    }

    VkShaderEXT AsyncShader::take(bool* dropped)
    {
        if (dropped != nullptr)
        {
            *dropped = false;
        }
        {
            std::lock_guard lock(mutex_);
            if (state_ == State::queued)
            {
                if (dropped != nullptr)
                {
                    *dropped = true;
                }
                state_ = State::done;
                job_ = nullptr;
                ready_.store(true, std::memory_order_release);
                cv_.notify_all();
                return VK_NULL_HANDLE;
            }
        }
        return wait(false);
    }

    std::shared_ptr<AsyncShader> VkBackend::compileAsync(std::function<VkShaderEXT()> job)
    {
        auto shader = std::make_shared<AsyncShader>();
        shader->job_ = std::move(job);
        static const uint32_t threads = [this] {
            const uint32_t hw = std::max(1u, std::thread::hardware_concurrency());
            const uint32_t all = std::max(2u, hw > 4u ? hw - 4u : 2u);
            // More workers than admitted driver compiles only park in admission, holding translated modules.
            const uint32_t admitted =
                compile_policy_.max_jobs == 0u ? all : std::clamp(compile_policy_.max_jobs, 2u, all);
            return ame::config().compile.threads.value_or(admitted);
        }();
        if (threads == 0u)
        {
            shader->wait(false);
            return shader;
        }
        {
            std::lock_guard lock(async_mutex_);
            if (async_workers_.empty())
            {
                for (uint32_t i = 0; i < threads; ++i)
                {
                    async_workers_.emplace_back([this] { asyncWorker(); });
                }
            }
            async_queue_.push_back(shader);
        }
        async_cv_.notify_one();
        return shader;
    }

    void VkBackend::prioritizeCompile(const std::shared_ptr<AsyncShader>& shader)
    {
        if (!shader || shader->ready_.load(std::memory_order_acquire) || shader->prioritized_.exchange(true))
        {
            return;
        }
        shader->urgent_.store(true, std::memory_order_relaxed);
        compile_cv_.notify_all(); // a compile of it already waiting for admission jumps the backlog
        {
            // The shader keeps its place further back as well; whichever entry a worker reaches second finds the
            // compile started or done.
            std::lock_guard lock(async_mutex_);
            if (async_workers_.empty())
            {
                return;
            }
            async_queue_.push_front(shader);
        }
        async_cv_.notify_one();
    }

    void VkBackend::asyncWorker()
    {
        for (;;)
        {
            std::shared_ptr<AsyncShader> shader;
            {
                std::unique_lock lock(async_mutex_);
                async_cv_.wait(lock, [&] { return async_stop_ || !async_queue_.empty(); });
                if (async_stop_)
                {
                    return;
                }
                shader = std::move(async_queue_.front());
                async_queue_.pop_front();
            }
            shader->wait(false);
        }
    }

    VkBackend::~VkBackend()
    {
        {
            std::lock_guard lock(async_mutex_);
            async_stop_ = true;
        }
        async_cv_.notify_all();
        for (auto& worker : async_workers_)
        {
            worker.join();
        }
        hang_watch_stop_.store(true);
        if (hang_watch_.joinable())
        {
            hang_watch_.join();
        }
        if (device_ != VK_NULL_HANDLE)
        {
            vkDeviceWaitIdle(device_);
            for (auto& q : queues_)
            {
                std::lock_guard lock(q->submit_mutex);
                collect(*q);
                for (auto& [value, fn] : q->retire)
                {
                    fn();
                }
                q->retire.clear();
                vkDestroyCommandPool(device_, q->pool, nullptr);
                vkDestroySemaphore(device_, q->progress, nullptr);
            }
            for (auto& [base, imp] : imports_)
            {
                destroyImport(imp);
            }
            destroyImport(table_);
            for (SpareTable& spare : spare_tables_)
            {
                destroyImport(spare.table);
            }
            spare_tables_.clear();
            reportAddressMissesLocked(true);
            miss_log_words_ = nullptr;
            destroyImport(miss_log_);
            for (auto& r : retired_)
            {
                for (auto& imp : r.imports)
                {
                    destroyImport(imp);
                }
            }
            for (auto& [host, slab] : slabs_)
            {
                if (slab.buffer != VK_NULL_HANDLE)
                {
                    vkDestroyBuffer(device_, slab.buffer, nullptr);
                }
                if (slab.memory != VK_NULL_HANDLE)
                {
                    freeMemory(slab.memory);
                    countFree();
                }
            }
            slabs_.clear();
            page_list_users_.clear();
            page_lists_.clear();
            if (filler_memory_ != VK_NULL_HANDLE)
            {
                freeMemory(filler_memory_);
            }
            {
                std::vector<DeferredDestroy> remaining;
                {
                    std::lock_guard lock(deferred_mutex_);
                    remaining = std::move(deferred_);
                }
                for (auto& d : remaining)
                {
                    if (d.destroy)
                    {
                        d.destroy();
                    }
                }
            }
            if (sparse_fence_ != VK_NULL_HANDLE)
            {
                vkDestroyFence(device_, sparse_fence_, nullptr);
            }
            if (marker_buffer_ != VK_NULL_HANDLE)
            {
                vkDestroyBuffer(device_, marker_buffer_, nullptr);
            }
            if (marker_memory_ != VK_NULL_HANDLE)
            {
                freeMemory(marker_memory_);
            }
            for (auto& a : arenas_)
            {
                vkDestroyBuffer(device_, a->buffer, nullptr);
                freeMemory(a->memory);
            }
            vkDestroyDevice(device_, nullptr);
        }
        if (instance_ != VK_NULL_HANDLE)
        {
            if (surface_ != VK_NULL_HANDLE && destroy_surface_)
            {
                destroy_surface_(instance_, surface_);
            }
            auto destroy_messenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
            for (VkDebugUtilsMessengerEXT m : {messenger_, validation_messenger_})
            {
                if (m != VK_NULL_HANDLE && destroy_messenger)
                {
                    destroy_messenger(instance_, m, nullptr);
                }
            }
            vkDestroyInstance(instance_, nullptr);
        }
    }

    void VkBackend::createMarkerBuffer()
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        snapshot_base_ = (std::max<VkDeviceSize>(queues_.size(), 1) * sizeof(uint32_t) + 15) / 16 * 16;
        bci.size = snapshot_base_ + VkDeviceSize{kIndirectSnapshots} * 16;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (vkCreateBuffer(device_, &bci, nullptr, &marker_buffer_) != VK_SUCCESS)
        {
            marker_buffer_ = VK_NULL_HANDLE;
            return;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, marker_buffer_, &req);
        VkMemoryAllocRequest alloc_req{};
        alloc_req.requirements = req;
        alloc_req.required_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        alloc_req.avoid_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        alloc_req.priority = memory_priority::kCritical;
        marker_memory_ = allocateMemory(alloc_req).memory;
        void* mapped = nullptr;
        if (marker_memory_ == VK_NULL_HANDLE || vkBindBufferMemory(device_, marker_buffer_, marker_memory_, 0) != VK_SUCCESS ||
            vkMapMemory(device_, marker_memory_, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
        {
            vkDestroyBuffer(device_, marker_buffer_, nullptr);
            marker_buffer_ = VK_NULL_HANDLE;
            if (marker_memory_ != VK_NULL_HANDLE)
            {
                freeMemory(marker_memory_);
                marker_memory_ = VK_NULL_HANDLE;
            }
            return;
        }
        std::memset(mapped, 0, static_cast<size_t>(bci.size));
        markers_ = static_cast<volatile uint32_t*>(mapped);
        AME_LOG_INFO("d3d12_xs", "GPU markers on (AME_GPU_MARKERS): a marker after every translated command");
    }

    void VkBackend::writeMarker(VkCommandBuffer cb, const VkQueueState& queue, uint32_t value) const
    {
        vkCmdWriteBufferMarkerAMD(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, marker_buffer_,
                                  VkDeviceSize{queue.index} * sizeof(uint32_t), value);
    }

    bool VkBackend::writeBufferMarker2(VkCommandBuffer cb, VkPipelineStageFlags2 stage, VkBuffer buffer,
                                       VkDeviceSize offset, uint32_t value) const
    {
        if (!vkCmdWriteBufferMarker2AMD)
        {
            return false;
        }
        vkCmdWriteBufferMarker2AMD(cb, stage, buffer, offset, value);
        return true;
    }

    uint32_t VkBackend::readMarker(const VkQueueState& queue) const noexcept
    {
        return markers_ ? markers_[queue.index] : 0;
    }

    uint32_t VkBackend::snapshotIndirect(VkCommandBuffer cb, VkBuffer src, VkDeviceSize offset)
    {
        if (!markers_)
        {
            return 0;
        }
        const uint32_t slot = next_snapshot_.fetch_add(1, std::memory_order_relaxed) % kIndirectSnapshots;
        volatile uint32_t* p = markers_ + (snapshot_base_ + VkDeviceSize{slot} * 16) / sizeof(uint32_t);
        for (size_t i = 0; i < 4; ++i)
        {
            p[i] = kIndirectSnapshotUnread; // coherent memory: visible to the copy, which is submitted later
        }
        const VkBufferCopy region{offset, snapshot_base_ + VkDeviceSize{slot} * 16, 16};
        vkCmdCopyBuffer(cb, src, marker_buffer_, 1, &region);
        return slot + 1;
    }

    std::optional<std::array<uint32_t, 4>> VkBackend::indirectSnapshot(uint32_t slot) const noexcept
    {
        if (!markers_ || slot == 0)
        {
            return std::nullopt;
        }
        std::array<uint32_t, 4> w{};
        const volatile uint32_t* p = markers_ + (snapshot_base_ + VkDeviceSize{slot - 1} * 16) / sizeof(uint32_t);
        for (size_t i = 0; i < w.size(); ++i)
        {
            w[i] = p[i];
        }
        if (std::all_of(w.begin(), w.end(), [](uint32_t v) { return v == kIndirectSnapshotUnread; }))
        {
            return std::nullopt;
        }
        return w;
    }

    bool VkBackend::supportsSubgroupSize(uint32_t size) const noexcept
    {
        return size >= min_subgroup_ && size <= max_subgroup_ && size != 0;
    }

    VkQueueState& VkBackend::acquireQueue(uint32_t command_list_type)
    {
        std::lock_guard lock(queue_mutex_);
        const char* type_name = command_list_type == 0 ? "DIRECT" : command_list_type == 3 ? "COPY" : "COMPUTE";
        auto assign = [&](VkQueueState& q) -> VkQueueState& {
            const uint32_t n = q.tenants.fetch_add(1, std::memory_order_relaxed) + 1;
            AME_LOG_INFO("d3d12_xs", "D3D12 %s queue -> VkQueue %u (family %u, %s)", type_name, q.index, q.family,
                         n > 1 ? "shared" : "dedicated");
            return q;
        };
        // Host queue mapping (Step 8 / Rule 5):
        //   - DIRECT (0): universal #0.
        //   - COPY (3): universal #1 when 2 universal queues exist (NVIDIA); otherwise shares the last compute
        //     VkQueue (RADV), never sharing with DIRECT (which parks on the title's CPU gate every frame).
        //   - COMPUTE (2): rotates across compute VkQueues (queues_[universal_count_ .. end)).
        if (command_list_type == 0)
        {
            if (universal_taken_)
            {
                AME_LOG_WARN("d3d12_xs", "another DIRECT queue shares the universal VkQueue");
            }
            universal_taken_ = true;
            return assign(*queues_[0]);
        }
        if (command_list_type == 3 && universal_count_ >= 2 && !copy_universal_taken_)
        {
            copy_universal_taken_ = true;
            return assign(*queues_[1]);
        }
        if (queues_.size() <= universal_count_)
        {
            return assign(*queues_.back());
        }
        const size_t compute_base = universal_count_;
        const size_t compute_queues = queues_.size() - compute_base;
        if (command_list_type == 3)
        {
            if (universal_count_ >= 2 && compute_queues > 4)
            {
                return assign(*queues_.back());
            }
            return assign(*queues_.back());
        }
        const size_t idx = compute_base + (next_queue_++ % compute_queues);
        return assign(*queues_[idx]);
    }

    std::optional<uint32_t> VkBackend::findMemoryType(uint32_t bits, VkMemoryPropertyFlags flags,
                                                      VkMemoryPropertyFlags avoid) const
    {
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i)
        {
            const VkMemoryPropertyFlags prop = mem_props_.memoryTypes[i].propertyFlags;
            if ((bits & (1u << i)) && (prop & flags) == flags && (prop & avoid) == 0)
            {
                return i;
            }
        }
        return std::nullopt;
    }

    void VkBackend::setDeviceBudgetCap(std::optional<VkDeviceSize> bytes) noexcept
    {
        device_budget_cap_.store(bytes ? static_cast<uint64_t>(*bytes) : ~uint64_t{0}, std::memory_order_release);
        std::lock_guard lock(budget_mutex_);
        budget_time_ns_ = 0;
        budget_delta_ = 0;
    }

    void VkBackend::noteFreeing(VkDeviceSize bytes) noexcept
    {
        std::lock_guard lock(budget_mutex_);
        budget_freeing_ += bytes;
    }

    void VkBackend::noteFreed(VkDeviceSize bytes) noexcept
    {
        std::lock_guard lock(budget_mutex_);
        budget_freeing_ -= std::min(budget_freeing_, bytes);
        // The driver's usage fell by them: the cached one is stale.
        budget_time_ns_ = 0;
        budget_delta_ = 0;
    }

    VkMemoryBudget VkBackend::queryMemoryBudget(bool refresh) const
    {
        constexpr uint64_t kBudgetCacheNs = 50'000'000ull; // 50 ms
        constexpr VkDeviceSize kBudgetDeltaRefresh = 16ull << 20;
        const uint64_t now = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
                .count());
        VkMemoryBudget out{};
        {
            std::lock_guard lock(budget_mutex_);
            const bool stale = refresh || budget_time_ns_ == 0 || now - budget_time_ns_ >= kBudgetCacheNs ||
                               budget_delta_ >= kBudgetDeltaRefresh || host_delta_ >= kBudgetDeltaRefresh;
            if (stale)
            {
                VkMemoryBudget fresh{};
                if (memory_budget_)
                {
                    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
                    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
                    VkPhysicalDeviceMemoryProperties2 mp2{};
                    mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
                    mp2.pNext = &budget;
                    vkGetPhysicalDeviceMemoryProperties2(physical_, &mp2);
                    for (uint32_t h = 0; h < mp2.memoryProperties.memoryHeapCount; ++h)
                    {
                        const bool local =
                            (mp2.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
                        if (local)
                        {
                            fresh.device_size += mp2.memoryProperties.memoryHeaps[h].size;
                            fresh.device_budget += budget.heapBudget[h];
                            fresh.device_usage += budget.heapUsage[h];
                        }
                        else
                        {
                            fresh.host_size += mp2.memoryProperties.memoryHeaps[h].size;
                            fresh.host_budget += budget.heapBudget[h];
                            fresh.host_usage += budget.heapUsage[h];
                        }
                    }
                }
                else
                {
                    for (uint32_t h = 0; h < mem_props_.memoryHeapCount; ++h)
                    {
                        const bool local = (mem_props_.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
                        if (local)
                        {
                            fresh.device_size += mem_props_.memoryHeaps[h].size;
                            fresh.device_budget += mem_props_.memoryHeaps[h].size;
                        }
                        else
                        {
                            fresh.host_size += mem_props_.memoryHeaps[h].size;
                            fresh.host_budget += mem_props_.memoryHeaps[h].size;
                        }
                    }
                }
                if (guard_host_memory_)
                {
                    fresh.host_headroom = platform::vmMemoryHeadroom();
                    if (memory_budget_)
                    {
                        fresh.host_headroom = std::min<VkDeviceSize>(
                            fresh.host_headroom,
                            fresh.host_budget > fresh.host_usage ? fresh.host_budget - fresh.host_usage : 0);
                    }
                }
                cached_budget_ = fresh;
                budget_time_ns_ = now;
                budget_delta_ = 0;
                host_delta_ = 0;
            }
            out = cached_budget_;
            out.device_usage += budget_delta_;
            out.host_headroom -= std::min(out.host_headroom, host_delta_);
            out.device_usage -= std::min(out.device_usage, budget_freeing_);
        }
        if (const uint64_t cap = device_budget_cap_.load(std::memory_order_acquire); cap != ~uint64_t{0})
        {
            out.device_budget = std::min<VkDeviceSize>(out.device_budget, cap);
        }
        return out;
    }

    void VkBackend::setMemoryPriority(VkDeviceMemory memory, float priority) const noexcept
    {
        if (!pageable_memory_ || !vkSetDeviceMemoryPriorityEXT || memory == VK_NULL_HANDLE)
        {
            return;
        }
        const float clamped = std::isfinite(priority) ? std::clamp(priority, 0.0f, 1.0f) : memory_priority::kSampled;
        if (memory_log_)
        {
            logMemoryOp("priority", nullptr, memory, clamped, nullptr);
            priority_memory_.store(reinterpret_cast<uint64_t>(memory), std::memory_order_relaxed);
            priority_calls_.fetch_add(1, std::memory_order_acq_rel);
        }
        if (!gpuProfileEnabled())
        {
            vkSetDeviceMemoryPriorityEXT(device_, memory, clamped);
        }
        else
        {
            const auto start = std::chrono::steady_clock::now();
            vkSetDeviceMemoryPriorityEXT(device_, memory, clamped);
            gpuProfileAddCpu(GpuProfileCpu::memory_priority, std::chrono::steady_clock::now() - start);
        }
        if (memory_log_)
        {
            priority_calls_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    uint64_t VkBackend::logMemoryOp(const char* op, const VkMemoryAllocateInfo* info, VkDeviceMemory memory,
                                    float priority, const char* what) const noexcept
    {
        const uint64_t seq = memory_log_seq_.fetch_add(1, std::memory_order_relaxed);
        char thread[17]{};
        ::prctl(PR_GET_NAME, thread, 0, 0, 0);
        char line[1024];
        size_t n = static_cast<size_t>(std::snprintf(
            line, sizeof(line), "memory op %llu: %s on thread %ld '%s'",
            static_cast<unsigned long long>(seq), op,
            static_cast<long>(::syscall(SYS_gettid)), thread));
        auto append = [&](const char* fmt, auto... args) {
            if (n < sizeof(line))
            {
                n += static_cast<size_t>(std::snprintf(line + n, sizeof(line) - n, fmt, args...));
            }
        };
        if (memory != VK_NULL_HANDLE)
        {
            append(", memory 0x%llX", static_cast<unsigned long long>(reinterpret_cast<uint64_t>(memory)));
        }
        if (!info)
        {
            if (std::isfinite(priority))
            {
                append(", priority %.3f", priority);
            }
            AME_LOG_INFO("d3d12_xs", "%s", line);
            return seq;
        }
        const uint32_t t = info->memoryTypeIndex;
        const bool known_type = t < mem_props_.memoryTypeCount;
        append(" (%s), %llu bytes, type %u (flags 0x%X, heap %u)", what ? what : "?",
               static_cast<unsigned long long>(info->allocationSize), t,
               known_type ? mem_props_.memoryTypes[t].propertyFlags : 0u,
               known_type ? mem_props_.memoryTypes[t].heapIndex : ~0u);
        for (auto* p = static_cast<const VkBaseInStructure*>(info->pNext); p != nullptr; p = p->pNext)
        {
            switch (p->sType)
            {
            case VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT:
                append(", priority %.3f", reinterpret_cast<const VkMemoryPriorityAllocateInfoEXT*>(p)->priority);
                break;
            case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO: {
                const auto* d = reinterpret_cast<const VkMemoryDedicatedAllocateInfo*>(p);
                append(", dedicated to image 0x%llX buffer 0x%llX",
                       static_cast<unsigned long long>(reinterpret_cast<uint64_t>(d->image)),
                       static_cast<unsigned long long>(reinterpret_cast<uint64_t>(d->buffer)));
                break;
            }
            case VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO:
                append(", allocate flags 0x%X", reinterpret_cast<const VkMemoryAllocateFlagsInfo*>(p)->flags);
                break;
            case VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO:
                append(", capture address 0x%llX",
                       static_cast<unsigned long long>(
                           reinterpret_cast<const VkMemoryOpaqueCaptureAddressAllocateInfo*>(p)->opaqueCaptureAddress));
                break;
            case VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT: {
                const auto* h = reinterpret_cast<const VkImportMemoryHostPointerInfoEXT*>(p);
                append(", host pointer %p (handle type 0x%X)", h->pHostPointer, h->handleType);
                break;
            }
            case VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO:
                append(", export handle types 0x%X",
                       reinterpret_cast<const VkExportMemoryAllocateInfo*>(p)->handleTypes);
                break;
            default:
                append(", sType %d", static_cast<int>(p->sType));
                break;
            }
        }
        const VkMemoryBudget b = queryMemoryBudget(false);
        append("; device-local used %llu / budget %llu MiB, host headroom %llu MiB; priority changes in flight %u "
               "(latest on 0x%llX)",
               static_cast<unsigned long long>(b.device_usage >> 20),
               static_cast<unsigned long long>(b.device_budget >> 20),
               static_cast<unsigned long long>(b.host_headroom >> 20),
               priority_calls_.load(std::memory_order_acquire),
               static_cast<unsigned long long>(priority_memory_.load(std::memory_order_relaxed)));
        AME_LOG_INFO("d3d12_xs", "%s", line);
        return seq;
    }

    VkResult VkBackend::allocateDeviceMemory(const VkMemoryAllocateInfo& info, VkDeviceMemory* out, const char* what)
    {
        std::unique_lock lock(memory_op_mutex_, std::defer_lock);
        if (serialize_memory_ops_)
        {
            lock.lock();
        }
        if (!memory_log_)
        {
            return vkAllocateMemory(device_, &info, nullptr, out);
        }
        const uint64_t seq = logMemoryOp("allocate", &info, VK_NULL_HANDLE, NAN, what);
        const VkResult r = vkAllocateMemory(device_, &info, nullptr, out);
        AME_LOG_INFO("d3d12_xs", "memory op %llu: result %d, memory 0x%llX", static_cast<unsigned long long>(seq),
                     static_cast<int>(r),
                     static_cast<unsigned long long>(r == VK_SUCCESS ? reinterpret_cast<uint64_t>(*out) : 0));
        return r;
    }

    void VkBackend::freeMemory(VkDeviceMemory memory) noexcept
    {
        if (memory == VK_NULL_HANDLE)
        {
            return;
        }
        std::unique_lock lock(memory_op_mutex_, std::defer_lock);
        if (serialize_memory_ops_)
        {
            lock.lock();
        }
        if (memory_log_)
        {
            logMemoryOp("free", nullptr, memory, NAN, nullptr);
        }
        vkFreeMemory(device_, memory, nullptr);
    }

    VkMemoryAllocation VkBackend::allocateMemory(const VkMemoryAllocRequest& req)
    {
        AME_NVTX_RANGE("allocate memory");
        VkMemoryAllocation out{};
        if (req.requirements.size == 0)
        {
            return out;
        }
        const uint32_t bits = req.requirements.memoryTypeBits;
        const VkDeviceSize size = req.requirements.size;
        const bool wants_device_local = (req.preferred_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 &&
                                        (req.required_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0;
        const float base_priority =
            std::isfinite(req.priority) ? std::clamp(req.priority, 0.0f, 1.0f) : memory_priority::kSampled;

        std::array<uint32_t, 4> candidates{};
        size_t candidate_count = 0;
        auto add_candidate = [&](std::optional<uint32_t> t) {
            if (!t)
            {
                return;
            }
            for (size_t i = 0; i < candidate_count; ++i)
            {
                if (candidates[i] == *t)
                {
                    return;
                }
            }
            if (candidate_count < candidates.size())
            {
                candidates[candidate_count++] = *t;
            }
        };

        const VkMemoryPropertyFlags host_preferred =
            req.required_flags | (req.preferred_flags & ~VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
        const VkMemoryPropertyFlags host_avoid = req.avoid_flags | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        const auto host_fallback = [&]() {
            if (auto t = findMemoryType(bits, host_preferred, host_avoid))
            {
                return t;
            }
            return findMemoryType(bits, req.required_flags, host_avoid);
        }();

        // Proactive budget-driven spill for non-target allocations (staging buffers, sampled textures) when a
        // non-DEVICE_LOCAL host memory type is usable and VRAM usage is at or near budget. Render/depth targets
        // and storage images still try DEVICE_LOCAL first (pageable when supported) and only fall back on OOM.
        bool overflow_first = false;
        if (wants_device_local && req.allow_host_overflow && host_fallback && base_priority < memory_priority::kStorage)
        {
            const uint64_t cap = device_budget_cap_.load(std::memory_order_acquire);
            if (cap == 0)
            {
                overflow_first = true;
            }
            else
            {
                const VkMemoryBudget b = queryMemoryBudget(size >= (4ull << 20));
                if (b.device_budget > 0)
                {
                    const VkDeviceSize headroom =
                        base_priority <= memory_priority::kStaging
                            ? std::min<VkDeviceSize>(256ull << 20, b.device_budget / 8)
                            : 0;
                    overflow_first = b.device_usage + size + headroom > b.device_budget;
                }
            }
        }

        if (overflow_first)
        {
            add_candidate(host_fallback);
            add_candidate(findMemoryType(bits, req.required_flags | req.preferred_flags, req.avoid_flags));
            add_candidate(findMemoryType(bits, req.required_flags, req.avoid_flags));
            add_candidate(findMemoryType(bits, req.required_flags, 0));
        }
        else
        {
            add_candidate(findMemoryType(bits, req.required_flags | req.preferred_flags, req.avoid_flags));
            add_candidate(findMemoryType(bits, req.required_flags | req.preferred_flags, 0));
            if (req.allow_host_overflow || !wants_device_local)
            {
                add_candidate(host_fallback);
                add_candidate(findMemoryType(bits, req.required_flags, req.avoid_flags));
                add_candidate(findMemoryType(bits, req.required_flags, 0));
            }
            else if (candidate_count == 0)
            {
                // Device has no DEVICE_LOCAL type for this resource at all (e.g. software renderer).
                add_candidate(findMemoryType(bits, req.required_flags, req.avoid_flags));
                add_candidate(findMemoryType(bits, req.required_flags, 0));
            }
        }

        if (guard_host_memory_)
        {
            // See guard_host_memory_: the driver faults where it should fail, so the caller gets the failure.
            constexpr VkDeviceSize kHostReserve = 512ull << 20;
            const VkDeviceSize headroom = queryMemoryBudget(false).host_headroom;
            if (headroom < size + kHostReserve)
            {
                const uint64_t count = host_refused_.fetch_add(1, std::memory_order_relaxed) + 1;
                if ((count & (count - 1)) == 0)
                {
                    AME_LOG_WARN("d3d12_xs",
                                 "device memory allocation refused for want of system memory: %llu so far (this one "
                                 "%.1f MiB of %s; %.1f MiB left to the process, %llu MiB kept in reserve)",
                                 static_cast<unsigned long long>(count), size / 1048576.0, req.what,
                                 headroom / 1048576.0, static_cast<unsigned long long>(kHostReserve >> 20));
                    // Who holds the memory, while it is short.
                    mem_stats::logSummary("memory at a refused allocation:");
                }
                return out;
            }
        }

        for (size_t i = 0; i < candidate_count; ++i)
        {
            const uint32_t type_index = candidates[i];
            const bool is_device_local =
                (mem_props_.memoryTypes[type_index].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
            const bool host_heap = (mem_props_.memoryHeaps[mem_props_.memoryTypes[type_index].heapIndex].flags &
                                    VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0;
            VkMemoryPriorityAllocateInfoEXT prio_info{};
            prio_info.sType = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT;
            prio_info.pNext = req.next;
            prio_info.priority =
                (wants_device_local && !is_device_local) ? std::min(base_priority, memory_priority::kStaging) : base_priority;

            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.pNext = memory_priority_ ? static_cast<const void*>(&prio_info) : req.next;
            mai.allocationSize = size;
            mai.memoryTypeIndex = type_index;

            VkDeviceMemory memory = VK_NULL_HANDLE;
            const VkResult r = allocateDeviceMemory(mai, &memory, req.what);
            if (r == VK_SUCCESS)
            {
                out.memory = memory;
                out.memory_type = type_index;
                out.device_local = is_device_local;
                out.overflowed = wants_device_local && !is_device_local;
                if (is_device_local || host_heap)
                {
                    std::lock_guard lock(budget_mutex_);
                    (host_heap ? host_delta_ : budget_delta_) += size;
                }
                if (out.overflowed)
                {
                    const uint64_t count = overflow_allocs_.fetch_add(1, std::memory_order_relaxed) + 1;
                    const uint64_t total_bytes = overflow_bytes_.fetch_add(size, std::memory_order_relaxed) + size;
                    if (count == 1 || (count & (count - 1)) == 0)
                    {
                        const VkMemoryBudget b = queryMemoryBudget(false);
                        AME_LOG_INFO("d3d12_xs",
                                     "VRAM overflow to host memory: %llu allocations (%.1f MiB total); device-local "
                                     "used %llu / budget %llu MiB",
                                     static_cast<unsigned long long>(count), total_bytes / 1048576.0,
                                     static_cast<unsigned long long>(b.device_usage >> 20),
                                     static_cast<unsigned long long>(b.device_budget >> 20));
                    }
                }
                return out;
            }
            if ((r == VK_ERROR_OUT_OF_DEVICE_MEMORY || r == VK_ERROR_OUT_OF_HOST_MEMORY) && is_device_local)
            {
                std::lock_guard lock(budget_mutex_);
                budget_time_ns_ = 0;
                budget_delta_ = 0;
                continue;
            }
            if (r == VK_ERROR_OUT_OF_DEVICE_MEMORY || r == VK_ERROR_OUT_OF_HOST_MEMORY)
            {
                continue;
            }
            break;
        }
        return out;
    }

    void VkBackend::destroyImport(VkImport& imp) noexcept
    {
        // A slab view borrows its slab's buffer, a page-list range its list's; sparse views own only their buffer.
        if (imp.kind != ImportKind::slab_view && !imp.page_list)
        {
            if (imp.buffer != VK_NULL_HANDLE)
            {
                vkDestroyBuffer(device_, imp.buffer, nullptr);
            }
            if (imp.memory != VK_NULL_HANDLE)
            {
                freeMemory(imp.memory);
                if (imp.kind != ImportKind::internal)
                {
                    countFree();
                }
            }
        }
        imp = {};
    }

    const VkBackend::VkImport* VkBackend::findCoveringImportLocked(uint64_t va, uint64_t size) const noexcept
    {
        if (size == 0 || va > UINT64_MAX - size || imports_.empty())
        {
            return nullptr;
        }
        const uint64_t end = va + size;
        auto it = imports_.upper_bound(va);
        if (it == imports_.begin())
        {
            return nullptr;
        }
        --it;
        if (end <= it->second.base + it->second.size)
        {
            return &it->second;
        }
        if (imports_disjoint_)
        {
            return nullptr;
        }
        const uint64_t min_base = va > max_import_size_ ? va - max_import_size_ : 0;
        while (it != imports_.begin() && it->first >= min_base)
        {
            --it;
            if (end <= it->second.base + it->second.size)
            {
                return &it->second;
            }
        }
        return nullptr;
    }

    std::optional<VkGpuRange> VkBackend::resolve(uint64_t va, uint64_t size)
    {
        if (va == 0)
        {
            return std::nullopt;
        }
        size = std::max<uint64_t>(size, 1);
        // No console buffer is larger than its memory (16 GiB on Series X). Garbage V#s (stride x num_records)
        // reach terabytes, and the sparse fallback below sizes per-page tables by the range: a 2.6 TB one cost two
        // 40M-entry tables per frame and collapsed the frame rate, and dozens of failing 32 GiB ones per dispatch
        // slowed the render thread to one frame in more than 30 s at the story load.
        constexpr uint64_t kMaxImportBytes = 16ull << 30;
        if (size > kMaxImportBytes || va > UINT64_MAX - size)
        {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true))
            {
                AME_LOG_WARN("d3d12_xs", "not importing guest range 0x%llX+0x%llX: larger than any console buffer",
                             static_cast<unsigned long long>(va), static_cast<unsigned long long>(size));
            }
            return std::nullopt;
        }
        std::unique_lock lock(import_mutex_);
        if (const VkImport* hit = findCoveringImportLocked(va, size))
        {
            if (!retired_.empty() && ++resolves_since_reap_ >= 256)
            {
                resolves_since_reap_ = 0;
                reapRetiredLocked();
            }
            return rangeOf(*hit, va);
        }
        // Reclaim any completed retired imports immediately before allocating new backing BOs so overlapping
        // replacements cannot pile up against GTT/TTM limits.
        if (!retired_.empty())
        {
            resolves_since_reap_ = 0;
            reapRetiredLocked();
        }

        // A range that failed recently is not retried on every use (dozens per frame otherwise); a page mapping
        // change over it clears the entry (forget).
        const uint64_t now = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                       std::chrono::steady_clock::now().time_since_epoch())
                                                       .count());
        if (lost_.load(std::memory_order_relaxed))
        {
            return std::nullopt;
        }
        // A failed witness [f_base, f_end) only implies failure for supersets covering it (req_base <= f_base &&
        // req_end >= f_end), never for smaller subranges that may stop before an unmapped page boundary.
        const uint64_t req_base = alignDown(va, host_pointer_alignment_);
        const uint64_t req_end = alignUp(va + size, host_pointer_alignment_);
        if (req_end <= req_base)
        {
            return std::nullopt;
        }
        for (auto f = failed_.lower_bound(req_base); f != failed_.end() && f->first < req_end;)
        {
            const uint64_t f_end = f->first + f->second.size;
            if (f_end <= req_end)
            {
                if (now - f->second.time_ns < kFailedRetryNs)
                {
                    return std::nullopt;
                }
                f = failed_.erase(f);
                continue;
            }
            ++f;
        }

        auto tryImportHost = [&](uint64_t try_base, uint64_t try_end, VkImport& out) -> bool {
            const uint64_t h_base = alignDown(try_base, host_pointer_alignment_);
            const uint64_t h_end = alignUp(try_end, host_pointer_alignment_);
            if (h_end > h_base && h_end - h_base <= kMaxImportBytes)
            {
                out = {};
                out.base = h_base;
                out.size = h_end - h_base;
                last_failure_ = ImportFailure::none;
                if (importHostRange(out))
                {
                    return true;
                }
            }
            return false;
        };
        VkImport imp{};
        bool imported = false;
        last_failure_ = ImportFailure::none;
        // Physical pages: views into the backing slabs, which stay imported; a remap rebinds the view's pages.
        if (page_source_)
        {
            imported = importPhysicalViewLocked(va, size, imp);
        }
        // Other memory: one host-pointer import per aligned window of the committed run around the range, so the
        // neighbouring ranges of an allocation share it.
        VkGuestRegion region{};
        if (!imported && region_source_ && region_source_(va, region) && !region.physical &&
            va + size <= region.base + region.size)
        {
            const uint64_t w_base = std::max(alignDown(va, kHostWindow), alignUp(region.base, host_pointer_alignment_));
            const uint64_t w_end =
                std::min(alignUp(va + size, kHostWindow), alignDown(region.base + region.size, host_pointer_alignment_));
            if (w_base <= req_base && req_end <= w_end && w_end - w_base > req_end - req_base)
            {
                imported = tryImportHost(w_base, w_end, imp);
            }
        }

        // Check for partially overlapping existing imports: coalescing them into a single union import prevents
        // sliding/overlapping windows over the same guest memory from multiplying amdgpu GTT/global_bo_list pressure.
        // Strictly bounded in union size and in-flight retired bytes so coalescing cannot cause retirement churn.
        constexpr uint64_t kMaxCoalesceBytes = 256ull << 20;
        constexpr uint64_t kMaxRetiredForCoalesce = 256ull << 20;
        uint64_t coal_base = req_base;
        uint64_t coal_end = req_end;
        uint64_t overlap_bytes = 0;
        uint64_t shared_bytes = 0;
        bool has_partial_overlap = false;
        for (int pass = 0; pass < 4; ++pass)
        {
            const uint64_t prev_base = coal_base;
            const uint64_t prev_end = coal_end;
            overlap_bytes = 0;
            shared_bytes = 0;
            auto oit = imports_.lower_bound(coal_base > max_import_size_ ? coal_base - max_import_size_ : 0);
            while (oit != imports_.end() && oit->first < coal_end)
            {
                if (oit->second.kind == ImportKind::sparse || oit->second.kind == ImportKind::slab_view)
                {
                    ++oit;
                    continue;
                }
                const uint64_t ob = oit->second.base;
                const uint64_t oe = ob + oit->second.size;
                if (coal_base < oe)
                {
                    overlap_bytes += oit->second.size;
                    if (req_base < oe && ob < req_end)
                    {
                        shared_bytes += std::min(req_end, oe) - std::max(req_base, ob);
                    }
                    if (ob < req_base || oe > req_end)
                    {
                        has_partial_overlap = true;
                    }
                    coal_base = std::min(coal_base, ob);
                    coal_end = std::max(coal_end, oe);
                }
                ++oit;
            }
            if (coal_base == prev_base && coal_end == prev_end)
            {
                break;
            }
            if (coal_end - coal_base > kMaxCoalesceBytes)
            {
                break;
            }
        }

        // UMA: the guest pages themselves become the GPU allocation.
        const uint64_t coal_size = coal_end - coal_base;
        const bool can_coalesce =
            !imported && has_partial_overlap && coal_size <= kMaxCoalesceBytes &&
            (!dma_buf_import_ || dma_buf_max_bytes_ == 0 || coal_size <= dma_buf_max_bytes_) &&
            retired_bytes_ + overlap_bytes <= kMaxRetiredForCoalesce &&
            (shared_bytes >= (1ull << 20) || shared_bytes * 4 >= overlap_bytes || overlap_bytes <= (16ull << 20));
        if (can_coalesce)
        {
            imported = tryImportHost(coal_base, coal_end, imp);
        }
        if (!imported && !tryImportHost(va, va + size, imp))
        {
            ++import_failures_;
            const uint64_t fail_size = req_end - req_base;
            auto [fit, finserted] = failed_.emplace(req_base, FailedImport{fail_size, now, last_failure_});
            if (!finserted && (fail_size < fit->second.size || now - fit->second.time_ns >= kFailedRetryNs))
            {
                fit->second = FailedImport{fail_size, now, last_failure_};
            }
            // Every distinct range once, then every 256th failure.
            static std::atomic<uint64_t> logged{0};
            if (logged.fetch_add(1) < 256 || (import_failures_ & 255) == 0)
            {
                AME_LOG_WARN("d3d12_xs", "import 0x%llX+0x%llX failed: %s (%llu)",
                             static_cast<unsigned long long>(va), static_cast<unsigned long long>(size),
                             failureName(last_failure_), static_cast<unsigned long long>(import_failures_));
            }
            return std::nullopt;
        }

        // If an existing import at the exact same base already covers this range, keep it.
        if (auto existing = imports_.find(imp.base); existing != imports_.end() && existing->second.size >= imp.size)
        {
            destroyImport(imp);
            return rangeOf(existing->second, va);
        }

        const VkGpuRange out = rangeOf(imp, va);
        const ImportKind imp_kind = imp.kind;
        const bool imp_uses_host = imp.uses_host_pointer;
        const uint64_t imp_base = imp.base;
        const uint64_t imp_size = imp.size;
        const uint64_t imp_end = imp.base + imp.size;

        // Retire every existing import strictly subsumed by [imp.base, imp_end) (including a smaller import at
        // imp.base and any overlapping imports merged into a coalesced import). Work submitted or being recorded
        // may still use them, so they retire behind queueMarks().
        // A host-pointer import never replaces views that follow page mappings, except a smaller one at its own
        // base: imports are keyed by base, and an import that does not make it into imports_ is never retired
        // behind the marks (a page list then lived only as long as the page-list cache kept it, while descriptors
        // still pointed at it).
        const bool keeps_views = imp.kind == ImportKind::host_pointer;
        RetiredImports retired_batch{};
        for (auto sub = imports_.lower_bound(imp.base); sub != imports_.end() && sub->first < imp_end;)
        {
            const bool view = sub->second.kind == ImportKind::sparse || sub->second.kind == ImportKind::slab_view;
            if (sub->second.base + sub->second.size <= imp_end && (!(keeps_views && view) || sub->first == imp.base))
            {
                sub = retireLocked(sub, retired_batch);
            }
            else
            {
                ++sub;
            }
        }
        if (!retired_batch.imports.empty())
        {
            retired_batch.queue_values = queueMarks();
            retired_.push_back(std::move(retired_batch));
        }

        max_import_size_ = std::max(max_import_size_, imp.size);
        auto [slot, inserted] = imports_.emplace(imp.base, std::move(imp));
        if (inserted)
        {
            g_import_counters.views_created.fetch_add(1, std::memory_order_relaxed);
            mem_stats::add(mem_stats::Category::vk_imports, static_cast<int64_t>(slot->second.size));
            live_import_bytes_ += slot->second.size;
            linkPagesLocked(slot->second);
            if (slot != imports_.begin())
            {
                const VkImport& prev = std::prev(slot)->second;
                if (prev.base + prev.size > slot->second.base)
                {
                    imports_disjoint_ = false;
                }
            }
            if (auto next = std::next(slot); next != imports_.end() && next->second.base < imp_end)
            {
                imports_disjoint_ = false;
            }
        }
        ++import_generation_;

        if (!logged_large_imports_ && live_import_bytes_ >= (10ull << 30))
        {
            logged_large_imports_ = true;
            std::vector<const VkImport*> top;
            top.reserve(imports_.size());
            for (const auto& [b, entry] : imports_)
            {
                top.push_back(&entry);
            }
            const size_t n_top = std::min<size_t>(5, top.size());
            std::partial_sort(top.begin(), top.begin() + static_cast<ptrdiff_t>(n_top), top.end(),
                              [](const VkImport* a, const VkImport* b) { return a->size > b->size; });
            AME_LOG_WARN("d3d12_xs",
                         "vk_imports reached %.1f MiB (%zu objects, retired %.1f MiB, disjoint=%s); top %zu:",
                         static_cast<double>(live_import_bytes_) / (1024.0 * 1024.0), imports_.size(),
                         static_cast<double>(retired_bytes_) / (1024.0 * 1024.0), imports_disjoint_ ? "yes" : "no",
                         n_top);
            for (size_t i = 0; i < n_top; ++i)
            {
                AME_LOG_WARN("d3d12_xs", "  [%zu] 0x%llX..0x%llX (%.1f MiB, kind=%u)", i,
                             static_cast<unsigned long long>(top[i]->base),
                             static_cast<unsigned long long>(top[i]->base + top[i]->size),
                             static_cast<double>(top[i]->size) / (1024.0 * 1024.0),
                             static_cast<unsigned>(top[i]->kind));
            }
        }

        static std::atomic<uint8_t> kinds_seen{0};
        if (const uint8_t bit = uint8_t(1u << static_cast<unsigned>(imp_kind)); !(kinds_seen.fetch_or(bit) & bit))
        {
            static constexpr const char* kNames[] = {"host pointer", "dma-buf", "sparse", "address table",
                                                     "slab view"};
            AME_LOG_INFO("d3d12_xs", "first %s import: guest 0x%llX+0x%llX", kNames[static_cast<size_t>(imp_kind)],
                         static_cast<unsigned long long>(va), static_cast<unsigned long long>(size));
        }

        logImportStatsLocked();
        HostImportHook hook;
        if (radv_ && imp_uses_host && host_import_hook_)
        {
            hook = host_import_hook_;
        }
        lock.unlock();
        if (hook)
        {
            hook(imp_base, imp_size);
        }
        return out;
    }

    std::vector<std::pair<uint64_t, uint64_t>> VkBackend::cover(uint64_t va, uint64_t size)
    {
        std::vector<std::pair<uint64_t, uint64_t>> failed;
        if (size == 0 || va > UINT64_MAX - size)
        {
            return failed;
        }
        auto ensure = [&](uint64_t base, uint64_t bytes) {
            if (!lookupImportedAddress(base, bytes) && !resolve(base, bytes))
            {
                failed.emplace_back(base, bytes);
            }
        };
        // Committed memory: resolve()'s windows of the committed run.
        auto coverHost = [&](uint64_t from, uint64_t to) {
            VkGuestRegion region{};
            for (uint64_t p = from; p < to;)
            {
                if (!region_source_ || !region_source_(p, region) || region.physical)
                {
                    p += kSparsePage; // unmapped (it reads 0, as on the console)
                    continue;
                }
                const uint64_t r_end = std::min(to, region.base + region.size);
                const uint64_t r_first = alignUp(region.base, host_pointer_alignment_);
                const uint64_t r_last = alignDown(region.base + region.size, host_pointer_alignment_);
                for (uint64_t w = alignDown(p, kHostWindow); w < r_end; w += kHostWindow)
                {
                    const uint64_t w_base = std::max(w, r_first);
                    const uint64_t w_end = std::min(w + kHostWindow, r_last);
                    if (w_end > w_base)
                    {
                        ensure(w_base, w_end - w_base);
                    }
                }
                p = std::max(alignUp(r_end, kSparsePage), p + kSparsePage);
            }
        };
        const uint64_t end = alignUp(va + size, kSparsePage);
        constexpr size_t kBatch = 4096;
        std::vector<VkHostPage> pages;
        for (uint64_t pos = alignDown(va, kSparsePage); pos < end;)
        {
            const size_t count = static_cast<size_t>(std::min<uint64_t>(kBatch, (end - pos) / kSparsePage));
            pages.assign(count, VkHostPage{});
            if (page_source_)
            {
                (void)page_source_(pos, count, pages.data());
            }
            // Physical pages are entries of their own, straight into the backing slabs (imported for good, so
            // nothing is ever retired): one per stretch contiguous in one slab. A remap only rewrites the entries
            // of the pages it changed.
            std::vector<std::pair<size_t, size_t>> runs; // page index ranges
            for (size_t i = 0; i < count;)
            {
                size_t j = i + 1;
                if (pages[i].host == 0)
                {
                    while (j < count && pages[j].host == 0)
                    {
                        ++j;
                    }
                    const uint64_t at = pos + i * kSparsePage;
                    coverHost(at, at + (j - i) * kSparsePage);
                    i = j;
                    continue;
                }
                while (j < count && pages[j].section == pages[i].section &&
                       pages[j].offset == pages[j - 1].offset + kSparsePage &&
                       pages[j].offset / slab_bytes_ == pages[i].offset / slab_bytes_)
                {
                    ++j;
                }
                runs.emplace_back(i, j);
                i = j;
            }
            {
                std::lock_guard lock(import_mutex_);
                const uint64_t batch_end = pos + count * kSparsePage;
                std::vector<std::pair<uint64_t, PhysicalRun>> fresh;
                fresh.reserve(runs.size());
                for (const auto& [i, j] : runs)
                {
                    const uint64_t at = pos + i * kSparsePage;
                    if (const VkSlab* slab = slabForLocked(pages[i]))
                    {
                        fresh.push_back({at, {(j - i) * kSparsePage, slab->address + (pages[i].offset - slab->offset)}});
                    }
                    else
                    {
                        failed.emplace_back(at, (j - i) * kSparsePage);
                    }
                }
                // Most passes find what is there already (a remap elsewhere in the batch): no new table then.
                auto it = physical_runs_.lower_bound(pos);
                bool same = it == physical_runs_.begin() || std::prev(it)->first + std::prev(it)->second.size <= pos;
                auto cmp = it;
                for (size_t k = 0; same && k < fresh.size(); ++k, ++cmp)
                {
                    same = cmp != physical_runs_.end() && cmp->first == fresh[k].first &&
                           cmp->second.size == fresh[k].second.size && cmp->second.address == fresh[k].second.address;
                }
                if (same && (cmp == physical_runs_.end() || cmp->first >= batch_end))
                {
                    pos += count * kSparsePage;
                    continue;
                }
                bool changed = false;
                // Drop what the batch held before, keeping the parts of entries reaching outside it.
                if (it != physical_runs_.begin())
                {
                    auto prev = std::prev(it);
                    if (prev->first + prev->second.size > pos)
                    {
                        const uint64_t prev_end = prev->first + prev->second.size;
                        if (prev_end > batch_end)
                        {
                            physical_runs_[batch_end] = {prev_end - batch_end,
                                                         prev->second.address + (batch_end - prev->first)};
                        }
                        prev->second.size = pos - prev->first;
                        changed = true;
                    }
                }
                while (it != physical_runs_.end() && it->first < batch_end)
                {
                    const uint64_t run_end = it->first + it->second.size;
                    if (run_end > batch_end)
                    {
                        physical_runs_[batch_end] = {run_end - batch_end, it->second.address + (batch_end - it->first)};
                    }
                    it = physical_runs_.erase(it);
                    changed = true;
                }
                for (const auto& [at, run] : fresh)
                {
                    physical_runs_[at] = run;
                    changed = true;
                }
                if (changed)
                {
                    ++import_generation_;
                }
            }
            pos += count * kSparsePage;
        }
        return failed;
    }

    VkGpuRange VkBackend::rangeOf(const VkImport& imp, uint64_t va) const noexcept
    {
        // RADV userptr BOs trip both uffd_wp and soft-dirty when pinned for GPU use. On other drivers (e.g. NVIDIA
        // VK_EXT_external_memory_host), uffd_wp stays clean, while host-pointer pinning leaves soft-dirty set.
        const bool gpu_writes =
            imp.uses_host_pointer &&
            (radv_ || platform::WriteTracker::instance().mode() == platform::WriteTracking::soft_dirty);
        return {imp.buffer, imp.buffer_offset + (va - imp.base), imp.address + (va - imp.base), gpu_writes};
    }

    const char* VkBackend::failureName(ImportFailure f) noexcept
    {
        switch (f)
        {
        case ImportFailure::none: return "no import path";
        case ImportFailure::not_physical_pages: return "not importable";
        case ImportFailure::buffer_create: return "vkCreateBuffer failed";
        case ImportFailure::dma_buf_export: return "udmabuf export failed";
        case ImportFailure::dma_buf_import: return "dma-buf import failed";
        case ImportFailure::sparse_unavailable: return "no sparse binding queue";
        case ImportFailure::sparse_create: return "sparse vkCreateBuffer failed";
        case ImportFailure::sparse_page_import: return "importing a physical page failed";
        case ImportFailure::sparse_bind: return "vkQueueBindSparse failed";
        case ImportFailure::no_page_import: return "physical pages importable neither as dma-buf nor by host pointer";
        }
        return "?";
    }

    VkBufferCreateInfo VkBackend::importBufferInfo(VkDeviceSize size) const
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                    VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
                    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                    VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        setSharing(bci.sharingMode, bci.queueFamilyIndexCount, bci.pQueueFamilyIndices);
        return bci;
    }

    void VkBackend::setSharing(VkSharingMode& mode, uint32_t& count, const uint32_t*& families) const noexcept
    {
        mode = queue_families_.size() < 2 ? VK_SHARING_MODE_EXCLUSIVE : VK_SHARING_MODE_CONCURRENT;
        count = mode == VK_SHARING_MODE_CONCURRENT ? static_cast<uint32_t>(queue_families_.size()) : 0u;
        families = count ? queue_families_.data() : nullptr;
    }

    VkDeviceMemory VkBackend::importHostMemory(void* host, VkDeviceSize size, uint32_t type_bits,
                                               VkImage /*dedicated_image*/)
    {
        // The drivers pin the pages for writing (amdgpu userptr only anonymous ones), and the kernel logs each
        // refusal: NVIDIA's "Cannot map memory with base addr ..." three times per vkAllocateMemory.
        if (!host_import_ || !platform::vmRangeWritable(reinterpret_cast<uint64_t>(host), size, radv_))
        {
            return VK_NULL_HANDLE;
        }
        VkMemoryHostPointerPropertiesEXT hpp{};
        hpp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
        if (vkGetMemoryHostPointerPropertiesEXT(device_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host,
                                                &hpp) != VK_SUCCESS)
        {
            return VK_NULL_HANDLE;
        }
        const auto type = findMemoryType(type_bits & hpp.memoryTypeBits, 0);
        if (!type)
        {
            return VK_NULL_HANDLE;
        }
        // Keep VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT even for dedicated VkImage imports: on AMD RADV, external
        // imported BOs cannot use AMDGPU_GEM_CREATE_VM_ALWAYS_VALID, and with VK_EXT_descriptor_buffer the driver
        // never sees per-draw VkImage handles; DEVICE_ADDRESS_BIT ensures RADV includes the BO in global_bo_list
        // so shaders sampling zero-copy images from descriptor buffers do not GPUVM-fault.
        VkMemoryAllocateFlagsInfo flags{};
        flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        // VUID-VkMemoryAllocateInfo-pNext-02806: host-pointer imports must not chain VkMemoryDedicatedAllocateInfo.
        VkImportMemoryHostPointerInfoEXT host_info{};
        host_info.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
        host_info.pNext = &flags;
        host_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        host_info.pHostPointer = host;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &host_info;
        mai.allocationSize = size;
        mai.memoryTypeIndex = *type;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        if (allocateDeviceMemory(mai, &memory, "a host import") != VK_SUCCESS)
        {
            return VK_NULL_HANDLE;
        }
        return memory;
    }

    VkDeviceAddress VkBackend::bufferAddress(VkBuffer buffer) const
    {
        VkBufferDeviceAddressInfo bda{};
        bda.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bda.buffer = buffer;
        return vkGetBufferDeviceAddress(device_, &bda);
    }

    bool VkBackend::importHostRange(VkImport& imp)
    {
        if (!host_import_)
        {
            return false;
        }
        VkExternalMemoryBufferCreateInfo ext_buf{};
        ext_buf.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        ext_buf.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkBufferCreateInfo bci = importBufferInfo(imp.size);
        bci.pNext = &ext_buf;
        if (vkCreateBuffer(device_, &bci, nullptr, &imp.buffer) != VK_SUCCESS)
        {
            imp.buffer = VK_NULL_HANDLE;
            return false;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, imp.buffer, &req);
        imp.memory = importHostMemory(reinterpret_cast<void*>(imp.base), imp.size, req.memoryTypeBits);
        if (imp.memory == VK_NULL_HANDLE)
        {
            destroyImport(imp);
            return false;
        }
        countAllocation();
        vkBindBufferMemory(device_, imp.buffer, imp.memory, 0);
        imp.address = bufferAddress(imp.buffer);
        imp.uses_host_pointer = true;
        if (page_source_)
        {
            const uint64_t p_base = alignDown(imp.base, kSparsePage);
            const uint64_t p_end = alignUp(imp.base + imp.size, kSparsePage);
            if (p_end > p_base)
            {
                const size_t count = static_cast<size_t>((p_end - p_base) / kSparsePage);
                std::vector<VkHostPage> pages(count);
                if (page_source_(p_base, count, pages.data()))
                {
                    imp.pages.resize(count);
                    for (size_t i = 0; i < count; ++i)
                    {
                        imp.pages[i] = pages[i].host;
                    }
                    std::sort(imp.pages.begin(), imp.pages.end());
                    imp.pages.erase(std::unique(imp.pages.begin(), imp.pages.end()), imp.pages.end());
                }
            }
        }
        return true;
    }

    VkDeviceMemory VkBackend::importDmaBuf(std::span<const VkHostPage> pages, uint32_t type_bits,
                                           VkImage dedicated_image)
    {
        if (!dma_buf_import_ || dma_buf_max_bytes_ == 0 || pages.empty())
        {
            return VK_NULL_HANDLE;
        }
        std::vector<platform::VmDmabufPart> parts;
        for (const VkHostPage& p : pages)
        {
            if (!parts.empty() && parts.back().section == p.section &&
                parts.back().offset + parts.back().size == p.offset)
            {
                parts.back().size += kSparsePage;
            }
            else
            {
                parts.push_back({p.section, p.offset, kSparsePage});
            }
        }
        const VkDeviceSize size = pages.size() * kSparsePage;
        if (size > dma_buf_max_bytes_ || parts.size() > dma_buf_max_parts_)
        {
            return VK_NULL_HANDLE;
        }
        const int fd = platform::vmSectionsExportDmabuf(parts);
        if (fd < 0)
        {
            last_failure_ = ImportFailure::dma_buf_export;
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true))
            {
                AME_LOG_WARN("d3d12_xs", "cannot export physical pages as dma-bufs (/dev/udmabuf, %zu parts, %llu "
                                         "bytes): %s",
                             parts.size(), static_cast<unsigned long long>(size), std::strerror(errno));
            }
            return VK_NULL_HANDLE;
        }
        VkMemoryFdPropertiesKHR props{};
        props.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
        const auto type = vkGetMemoryFdPropertiesKHR(device_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd,
                                                     &props) == VK_SUCCESS
                              ? findMemoryType(type_bits & props.memoryTypeBits, 0)
                              : std::nullopt;
        // A successful import owns the fd; otherwise it is closed here. Keep VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT
        // even for dedicated VkImage imports: on AMD RADV, external dma-buf BOs cannot use VM_ALWAYS_VALID, and
        // VK_EXT_descriptor_buffer sampling requires DEVICE_ADDRESS_BIT so RADV adds the BO to global_bo_list.
        VkMemoryAllocateFlagsInfo flags{};
        flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryDedicatedAllocateInfo dedicated{};
        dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        dedicated.pNext = &flags;
        dedicated.image = dedicated_image;
        VkImportMemoryFdInfoKHR import{};
        import.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
        import.pNext = dedicated_image != VK_NULL_HANDLE ? static_cast<void*>(&dedicated) : static_cast<void*>(&flags);
        import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        import.fd = fd;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &import;
        mai.allocationSize = size;
        mai.memoryTypeIndex = type.value_or(0);
        VkDeviceMemory memory = VK_NULL_HANDLE;
        if (!type || allocateDeviceMemory(mai, &memory, "a dma-buf import") != VK_SUCCESS)
        {
            platform::closeDmabuf(fd);
            last_failure_ = ImportFailure::dma_buf_import;
            return VK_NULL_HANDLE;
        }
        return memory;
    }

    bool VkBackend::chooseImageImportHandle(uint64_t va, VkDeviceSize size,
                                            VkExternalMemoryHandleTypeFlagBits& handle_type,
                                            VkDeviceSize& base_granule) const
    {
        if (!va || size == 0 || va > UINT64_MAX - size)
        {
            return false;
        }
        if (dma_buf_import_ && dma_buf_max_bytes_ > 0 && page_source_)
        {
            const uint64_t base = alignDown(va, kSparsePage);
            const uint64_t aligned = alignUp(va + size, kSparsePage) - base;
            if (aligned <= dma_buf_max_bytes_)
            {
                const size_t count = static_cast<size_t>(aligned / kSparsePage);
                std::vector<VkHostPage> pages(count);
                if (page_source_(base, count, pages.data()))
                {
                    handle_type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
                    base_granule = kSparsePage;
                    return true;
                }
            }
        }
        if (host_import_)
        {
            handle_type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            base_granule = host_pointer_alignment_;
            return true;
        }
        return false;
    }

    VkDeviceMemory VkBackend::importImageMemory(uint64_t base_va, VkDeviceSize alloc_size, uint32_t type_bits,
                                                VkImage dedicated_image, VkExternalMemoryHandleTypeFlagBits handle_type)
    {
        if (!base_va || alloc_size == 0 || lost_.load(std::memory_order_acquire))
        {
            return VK_NULL_HANDLE;
        }
        if (handle_type == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)
        {
            if (!dma_buf_import_ || !page_source_ || (base_va % kSparsePage) != 0 || (alloc_size % kSparsePage) != 0)
            {
                return VK_NULL_HANDLE;
            }
            const size_t count = static_cast<size_t>(alloc_size / kSparsePage);
            std::vector<VkHostPage> pages(count);
            if (!page_source_(base_va, count, pages.data()))
            {
                return VK_NULL_HANDLE;
            }
            return importDmaBuf(pages, type_bits, dedicated_image);
        }
        if (handle_type == VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT)
        {
            if (!host_import_ || (base_va % host_pointer_alignment_) != 0 ||
                (alloc_size % host_pointer_alignment_) != 0)
            {
                return VK_NULL_HANDLE;
            }
            return importHostMemory(reinterpret_cast<void*>(base_va), alloc_size, type_bits, dedicated_image);
        }
        return VK_NULL_HANDLE;
    }

    bool VkBackend::probeSparseLocked()
    {
        if (sparse_probe_ != 0)
        {
            return sparse_probe_ > 0;
        }
        sparse_probe_ = -1;
        if (sparse_queue_ == VK_NULL_HANDLE)
        {
            return false;
        }
        VkExternalMemoryBufferCreateInfo ext_buf{};
        ext_buf.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        ext_buf.handleTypes = slab_handle_;
        VkBufferCreateInfo bci = importBufferInfo(kSparsePage);
        bci.pNext = &ext_buf;
        bci.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
        VkBuffer probe = VK_NULL_HANDLE;
        if (vkCreateBuffer(device_, &bci, nullptr, &probe) != VK_SUCCESS)
        {
            return false;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, probe, &req);
        vkDestroyBuffer(device_, probe, nullptr);
        if (kSparsePage % req.alignment != 0)
        {
            AME_LOG_WARN("d3d12_xs", "sparse buffers need %llu-byte pages; remapped ranges stay GPU-invisible",
                         static_cast<unsigned long long>(req.alignment));
            return false;
        }
        // The filler page memory: any type sparse buffers take, preferably device-local.
        VkMemoryAllocRequest filler{};
        filler.requirements = req;
        filler.requirements.size = kFillerBytes;
        filler.preferred_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        filler.priority = memory_priority::kStaging;
        filler_memory_ = allocateMemory(filler).memory;
        if (filler_memory_ == VK_NULL_HANDLE)
        {
            return false;
        }
        slab_type_bits_ = req.memoryTypeBits;
        sparse_probe_ = 1;
        return true;
    }

    const VkBackend::VkSlab* VkBackend::slabForLocked(const VkHostPage& page)
    {
        if (page.host == 0)
        {
            return nullptr;
        }
        const uint64_t rel = page.offset % slab_bytes_;
        const uint64_t key = page.host - rel;
        auto [it, inserted] = slabs_.try_emplace(key);
        VkSlab& slab = it->second;
        if (!inserted)
        {
            if (slab.memory != VK_NULL_HANDLE)
            {
                return &slab;
            }
            if (steadyNs() - slab.failed_ns < kFailedRetryNs)
            {
                return nullptr;
            }
        }
        slab.host = key;
        slab.section = page.section;
        slab.offset = page.offset - rel;
        slab.failed_ns = steadyNs();
        // Sparse views bind into the same memory, so its type should suit them too.
        const bool sparse = probeSparseLocked();
        // From here the GPU holds the pages: xmem must stop hole-punching freed ones.
        if (backing_pin_hook_)
        {
            backing_pin_hook_(key, slab_bytes_);
        }
        // One handle type per buffer (VUID-VkBufferCreateInfo-pNext-00920): the device's slab type first, the other
        // one if that import fails.
        auto import = [&](VkExternalMemoryHandleTypeFlagBits handle, bool sparse_types, VkBuffer& buffer) {
            VkExternalMemoryBufferCreateInfo ext_buf{};
            ext_buf.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
            ext_buf.handleTypes = handle;
            VkBufferCreateInfo bci = importBufferInfo(slab_bytes_);
            bci.pNext = &ext_buf;
            if (vkCreateBuffer(device_, &bci, nullptr, &buffer) != VK_SUCCESS)
            {
                buffer = VK_NULL_HANDLE;
                last_failure_ = ImportFailure::buffer_create;
                return VkDeviceMemory{VK_NULL_HANDLE};
            }
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(device_, buffer, &req);
            const uint32_t bits = sparse_types ? req.memoryTypeBits & slab_type_bits_ : req.memoryTypeBits;
            VkDeviceMemory memory = VK_NULL_HANDLE;
            if (bits != 0 && handle == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)
            {
                if (dma_buf_import_ && page.section >= 0 && slab_bytes_ <= dma_buf_max_bytes_)
                {
                    std::vector<VkHostPage> pages(slab_bytes_ / kSparsePage);
                    for (size_t i = 0; i < pages.size(); ++i)
                    {
                        pages[i] = VkHostPage{key + i * kSparsePage, page.section, slab.offset + i * kSparsePage};
                    }
                    memory = importDmaBuf(pages, bits);
                }
            }
            else if (bits != 0)
            {
                memory = importHostMemory(reinterpret_cast<void*>(key), slab_bytes_, bits);
            }
            if (memory == VK_NULL_HANDLE)
            {
                vkDestroyBuffer(device_, buffer, nullptr);
                buffer = VK_NULL_HANDLE;
            }
            return memory;
        };
        const VkExternalMemoryHandleTypeFlagBits other =
            slab_handle_ == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
                ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT
                : VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkExternalMemoryHandleTypeFlagBits used = slab_handle_;
        VkDeviceMemory memory = import(slab_handle_, sparse, buffer);
        slab.sparse_ok = sparse && memory != VK_NULL_HANDLE;
        if (memory == VK_NULL_HANDLE && sparse)
        {
            // No imported type can back sparse buffers here (NVIDIA's take only device-local memory): import anyway
            // for contiguous ranges, and scattered pages go through page lists instead of sparse views.
            memory = import(slab_handle_, false, buffer);
        }
        if (memory == VK_NULL_HANDLE)
        {
            used = other;
            memory = import(other, false, buffer);
        }
        if (memory == VK_NULL_HANDLE)
        {
            if (last_failure_ == ImportFailure::none)
            {
                last_failure_ = ImportFailure::no_page_import;
            }
            static std::atomic<uint32_t> logged{0};
            if (logged.fetch_add(1) < 8)
            {
                AME_LOG_WARN("d3d12_xs", "cannot import physical backing 0x%llX+0x%llX: %s",
                             static_cast<unsigned long long>(key), static_cast<unsigned long long>(slab_bytes_),
                             failureName(last_failure_));
            }
            return nullptr;
        }
        if (sparse && !slab.sparse_ok)
        {
            // Existing sparse views keep working; this slab's pages read the filler in them.
            sparse_probe_ = -1;
            AME_LOG_INFO("d3d12_xs", "sparse buffers cannot bind imported memory (sparse types 0x%X, %s): scattered "
                                     "physical pages are imported per page list",
                         slab_type_bits_, used == slab_handle_ ? "type mismatch" : "other handle type");
        }
        countAllocation();
        g_import_counters.slabs.fetch_add(1, std::memory_order_relaxed);
        vkBindBufferMemory(device_, buffer, memory, 0);
        slab.memory = memory;
        slab.buffer = buffer;
        slab.address = bufferAddress(buffer);
        slab.uses_host_pointer = used == VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        slab.failed_ns = 0;
        slab_live_bytes_ += slab_bytes_;
        return &slab;
    }

    void VkBackend::appendBindsLocked(VkImport& imp, size_t first, size_t count, const VkHostPage* pages,
                                      std::vector<VkSparseMemoryBind>& out)
    {
        for (size_t i = 0; i < count; ++i)
        {
            const VkSlab* slab = slabForLocked(pages[i]);
            if (slab && !slab->sparse_ok)
            {
                slab = nullptr;
            }
            const VkDeviceSize res = (first + i) * kSparsePage;
            VkDeviceMemory memory = filler_memory_;
            VkDeviceSize offset = 0;
            if (slab)
            {
                memory = slab->memory;
                offset = pages[i].offset - slab->offset;
                imp.uses_host_pointer = imp.uses_host_pointer || slab->uses_host_pointer;
            }
            // An unmapped page (or one whose backing cannot be imported) reads the filler page, whose contents are
            // undefined; the next mapping change over it binds it properly.
            imp.bound[first + i] = slab ? pages[i].host : 0;
            if (!out.empty() && out.back().memory == memory && out.back().resourceOffset + out.back().size == res &&
                (slab ? out.back().memoryOffset + out.back().size == offset
                      : out.back().size + kSparsePage <= kFillerBytes))
            {
                out.back().size += kSparsePage;
                continue;
            }
            out.push_back(VkSparseMemoryBind{res, kSparsePage, memory, offset, 0});
        }
    }

    bool VkBackend::submitBindsLocked(const PendingBinds& work)
    {
        std::vector<VkSparseBufferMemoryBindInfo> infos;
        infos.reserve(work.size());
        uint64_t total = 0;
        for (const auto& [buffer, binds] : work)
        {
            if (!binds.empty())
            {
                infos.push_back(
                    VkSparseBufferMemoryBindInfo{buffer, static_cast<uint32_t>(binds.size()), binds.data()});
                total += binds.size();
            }
        }
        if (infos.empty())
        {
            return true;
        }
        VkBindSparseInfo bind{};
        bind.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
        bind.bufferBindCount = static_cast<uint32_t>(infos.size());
        bind.pBufferBinds = infos.data();
        const uint64_t t0 = steadyNs();
        // Waited for here: the submission that uses the binding comes right after this resolve or remap.
        vkResetFences(device_, 1, &sparse_fence_);
        const VkResult r = vkQueueBindSparse(sparse_queue_, 1, &bind, sparse_fence_);
        const bool ok =
            r == VK_SUCCESS && vkWaitForFences(device_, 1, &sparse_fence_, VK_TRUE, 1'000'000'000ull) == VK_SUCCESS;
        g_import_counters.bind_ns.fetch_add(steadyNs() - t0, std::memory_order_relaxed);
        g_import_counters.bind_calls.fetch_add(1, std::memory_order_relaxed);
        g_import_counters.binds.fetch_add(total, std::memory_order_relaxed);
        if (r == VK_ERROR_DEVICE_LOST)
        {
            noteDeviceLost(r, "vkQueueBindSparse", true);
        }
        if (!ok)
        {
            last_failure_ = ImportFailure::sparse_bind;
        }
        return ok;
    }

    bool VkBackend::createSparseViewLocked(VkImport& imp)
    {
        if (!probeSparseLocked())
        {
            last_failure_ = ImportFailure::sparse_unavailable;
            return false;
        }
        VkBufferCreateInfo bci = importBufferInfo(imp.size);
        // Fully bound (unmapped pages to the filler), so no residency. Aliased: the title maps one physical page
        // at several addresses, and a slab's own buffer covers it too.
        bci.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
        VkExternalMemoryBufferCreateInfo ext_buf{};
        ext_buf.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        ext_buf.handleTypes = slab_handle_;
        bci.pNext = &ext_buf;
        if (vkCreateBuffer(device_, &bci, nullptr, &imp.buffer) != VK_SUCCESS)
        {
            imp.buffer = VK_NULL_HANDLE;
            last_failure_ = ImportFailure::sparse_create;
            return false;
        }
        imp.kind = ImportKind::sparse;
        const size_t count = static_cast<size_t>(imp.size / kSparsePage);
        std::vector<VkHostPage> pages(count);
        (void)page_source_(imp.base, count, pages.data());
        imp.bound.assign(count, 0);
        PendingBinds work(1);
        work[0].first = imp.buffer;
        appendBindsLocked(imp, 0, count, pages.data(), work[0].second);
        // Importing the first slab can find that sparse buffers cannot bind it.
        if (sparse_probe_ < 0 || !submitBindsLocked(work))
        {
            destroyImport(imp);
            return false;
        }
        imp.address = bufferAddress(imp.buffer);
        return true;
    }

    bool VkBackend::importPhysicalViewLocked(uint64_t va, uint64_t size, VkImport& imp)
    {
        const uint64_t p_base = alignDown(va, kSparsePage);
        const uint64_t p_end = alignUp(va + size, kSparsePage);
        VkGuestRegion region{};
        if (sparse_queue_ != VK_NULL_HANDLE && sparse_probe_ >= 0 && region_source_ && region_source_(va, region) &&
            region.physical && va + size <= region.base + region.size)
        {
            // One view per window of the reservation, so every range in it shares the view and the view lives as
            // long as the reservation; its unmapped pages read the filler page until mapped.
            uint64_t w_base = region.base + alignDown(va - region.base, kViewWindow);
            uint64_t w_end = std::min(w_base + kViewWindow, region.base + region.size);
            if (va + size > w_end)
            {
                w_base = p_base;
                w_end = p_end;
            }
            imp = {};
            imp.base = w_base;
            imp.size = w_end - w_base;
            if (createSparseViewLocked(imp))
            {
                return true;
            }
        }
        // Otherwise every page must be mapped (most ranges outside reservations are not physical memory at all).
        const size_t count = static_cast<size_t>((p_end - p_base) / kSparsePage);
        VkHostPage head{};
        if (count == 0 || !page_source_(p_base, 1, &head))
        {
            last_failure_ = ImportFailure::not_physical_pages;
            return false;
        }
        std::vector<VkHostPage> pages(count);
        if (!page_source_(p_base, count, pages.data()))
        {
            last_failure_ = ImportFailure::not_physical_pages;
            return false;
        }
        bool contiguous = pages[0].offset / slab_bytes_ == pages[count - 1].offset / slab_bytes_;
        for (size_t i = 1; i < count && contiguous; ++i)
        {
            contiguous = pages[i].section == pages[0].section && pages[i].offset == pages[0].offset + i * kSparsePage;
        }
        if (contiguous)
        {
            if (const VkSlab* slab = slabForLocked(pages[0]))
            {
                imp = {};
                imp.base = p_base;
                imp.size = p_end - p_base;
                imp.kind = ImportKind::slab_view;
                imp.buffer = slab->buffer;
                imp.buffer_offset = pages[0].offset - slab->offset;
                imp.address = slab->address + imp.buffer_offset;
                imp.uses_host_pointer = slab->uses_host_pointer;
                return true;
            }
        }
        if (sparse_queue_ != VK_NULL_HANDLE && sparse_probe_ >= 0)
        {
            imp = {};
            imp.base = p_base;
            imp.size = p_end - p_base;
            if (createSparseViewLocked(imp))
            {
                return true;
            }
        }
        return importPageListLocked(p_base, pages, imp);
    }

    bool VkBackend::importPageListLocked(uint64_t base, std::span<const VkHostPage> pages, VkImport& imp)
    {
        std::vector<uint64_t> hosts(pages.size());
        for (size_t i = 0; i < pages.size(); ++i)
        {
            hosts[i] = pages[i].host;
        }
        const uint64_t hash = fnv1a(hosts.data(), hosts.size() * sizeof(uint64_t));
        std::shared_ptr<VkPageList> list;
        for (auto [it, end] = page_lists_.equal_range(hash); it != end; ++it)
        {
            if (it->second->pages == hosts)
            {
                list = it->second;
                break;
            }
        }
        const uint64_t size = pages.size() * kSparsePage;
        if (list)
        {
            g_import_counters.page_list_hits.fetch_add(1, std::memory_order_relaxed);
        }
        else
        {
            // Imported through the range's own guest mapping, which shows exactly these pages now.
            VkImport fresh{};
            fresh.base = base;
            fresh.size = size;
            if (!importHostRange(fresh))
            {
                return false;
            }
            VkDevice dev = device_;
            list = std::shared_ptr<VkPageList>(new VkPageList{}, [this, dev](VkPageList* l) {
                vkDestroyBuffer(dev, l->buffer, nullptr);
                freeMemory(l->memory);
                countFree();
                delete l;
            });
            list->buffer = fresh.buffer;
            list->memory = fresh.memory;
            list->address = fresh.address;
            list->size = size;
            list->hash = hash;
            list->pages = std::move(hosts);
            page_lists_.emplace(hash, list);
            page_list_bytes_ += size;
            for (uint64_t h : list->pages)
            {
                auto& users = page_list_users_[h];
                if (std::find(users.begin(), users.end(), list.get()) == users.end())
                {
                    users.push_back(list.get());
                }
            }
            trimPageListsLocked();
        }
        list->last_use = ++page_list_tick_;
        imp = {};
        imp.base = base;
        imp.size = size;
        imp.kind = ImportKind::host_pointer;
        imp.buffer = list->buffer;
        imp.address = list->address;
        imp.uses_host_pointer = true;
        imp.pages = list->pages;
        std::sort(imp.pages.begin(), imp.pages.end());
        imp.pages.erase(std::unique(imp.pages.begin(), imp.pages.end()), imp.pages.end());
        imp.page_list = std::move(list);
        return true;
    }

    void VkBackend::dropPageListLocked(const VkPageList* list)
    {
        for (uint64_t h : list->pages)
        {
            if (auto u = page_list_users_.find(h); u != page_list_users_.end())
            {
                std::erase(u->second, list);
                if (u->second.empty())
                {
                    page_list_users_.erase(u);
                }
            }
        }
        for (auto [it, end] = page_lists_.equal_range(list->hash); it != end; ++it)
        {
            if (it->second.get() == list)
            {
                page_list_bytes_ -= list->size;
                page_lists_.erase(it); // may free the list: nothing else holds it
                return;
            }
        }
    }

    void VkBackend::trimPageListsLocked()
    {
        if (page_lists_.size() <= kMaxPageLists && page_list_bytes_ <= kMaxPageListBytes)
        {
            return;
        }
        // Oldest first among the lists no range uses (only the cache holds them); used ones stay.
        std::vector<const VkPageList*> idle;
        for (const auto& [hash, list] : page_lists_)
        {
            if (list.use_count() == 1)
            {
                idle.push_back(list.get());
            }
        }
        std::sort(idle.begin(), idle.end(),
                  [](const VkPageList* a, const VkPageList* b) { return a->last_use < b->last_use; });
        for (const VkPageList* list : idle)
        {
            if (page_lists_.size() <= kMaxPageLists * 3 / 4 && page_list_bytes_ <= kMaxPageListBytes * 3 / 4)
            {
                break;
            }
            dropPageListLocked(list);
        }
    }

    void VkBackend::logImportStatsLocked(bool force)
    {
        constexpr uint64_t kIntervalNs = 30'000'000'000ull;
        const uint64_t now = steadyNs();
        if (stats_log_ns_ == 0)
        {
            stats_log_ns_ = now;
            stats_logged_ = importCounters();
            return;
        }
        if (!force && now - stats_log_ns_ < kIntervalNs)
        {
            return;
        }
        const VkImportCounters c = importCounters();
        const VkImportCounters& p = stats_logged_;
        const uint64_t calls = c.bind_calls - p.bind_calls;
        size_t sparse = 0;
        for (const auto& [base, imp] : imports_)
        {
            sparse += imp.kind == ImportKind::sparse ? 1u : 0u;
        }
        // Idle lists (only the cache holds them) are the ones trimPageListsLocked can drop.
        size_t idle_lists = 0;
        for (const auto& [hash, list] : page_lists_)
        {
            idle_lists += list.use_count() == 1 ? 1u : 0u;
        }
        AME_LOG_INFO("d3d12_xs",
                     "guest imports: %zu live (%zu sparse, %.1f MiB), %zu slabs (%.1f MiB), %zu page lists (%.1f "
                     "MiB, %zu idle), %zu retired batches (%.1f MiB) waiting for the GPU; last %.0f s: %llu allocations, %llu frees, %llu views created, %llu retired, %llu page "
                     "list hits, %llu rebound by remaps, %llu page binds in %llu calls (%.1f us each)",
                     imports_.size(), sparse, static_cast<double>(live_import_bytes_) / (1024.0 * 1024.0),
                     slabs_.size(), static_cast<double>(slab_live_bytes_) / (1024.0 * 1024.0), page_lists_.size(),
                     static_cast<double>(page_list_bytes_) / (1024.0 * 1024.0), idle_lists, retired_.size(),
                     static_cast<double>(retired_bytes_) / (1024.0 * 1024.0),
                     static_cast<double>(now - stats_log_ns_) / 1e9,
                     static_cast<unsigned long long>(c.allocations - p.allocations),
                     static_cast<unsigned long long>(c.frees - p.frees),
                     static_cast<unsigned long long>(c.views_created - p.views_created),
                     static_cast<unsigned long long>(c.views_retired - p.views_retired),
                     static_cast<unsigned long long>(c.page_list_hits - p.page_list_hits),
                     static_cast<unsigned long long>(c.remap_rebinds - p.remap_rebinds),
                     static_cast<unsigned long long>(c.binds - p.binds), static_cast<unsigned long long>(calls),
                     calls ? static_cast<double>(c.bind_ns - p.bind_ns) / 1e3 / static_cast<double>(calls) : 0.0);
        stats_log_ns_ = now;
        stats_logged_ = c;
    }

    VkImportCounters VkBackend::importCounters() noexcept
    {
        const auto& g = g_import_counters;
        VkImportCounters c{};
        c.allocations = g.allocations.load(std::memory_order_relaxed);
        c.frees = g.frees.load(std::memory_order_relaxed);
        c.binds = g.binds.load(std::memory_order_relaxed);
        c.bind_calls = g.bind_calls.load(std::memory_order_relaxed);
        c.bind_ns = g.bind_ns.load(std::memory_order_relaxed);
        c.slabs = g.slabs.load(std::memory_order_relaxed);
        c.views_created = g.views_created.load(std::memory_order_relaxed);
        c.views_retired = g.views_retired.load(std::memory_order_relaxed);
        c.remap_rebinds = g.remap_rebinds.load(std::memory_order_relaxed);
        c.page_list_hits = g.page_list_hits.load(std::memory_order_relaxed);
        return c;
    }

    std::map<uint64_t, VkBackend::VkImport>::iterator VkBackend::retireLocked(std::map<uint64_t, VkImport>::iterator it,
                                                                             RetiredImports& r)
    {
        mem_stats::sub(mem_stats::Category::vk_imports, static_cast<int64_t>(it->second.size));
        mem_stats::add(mem_stats::Category::vk_retired, static_cast<int64_t>(it->second.size));
        live_import_bytes_ = live_import_bytes_ >= it->second.size ? live_import_bytes_ - it->second.size : 0;
        retired_bytes_ += it->second.size;
        unlinkPagesLocked(it->second);
        g_import_counters.views_retired.fetch_add(1, std::memory_order_relaxed);
        // Committed memory only: physical pages are reported by their mapping changes.
        if (retire_hook_ && it->second.kind == ImportKind::host_pointer && !it->second.page_list &&
            it->second.pages.empty())
        {
            retire_hook_(it->second.base, it->second.size);
        }
        const uint64_t r_base = it->second.base;
        const uint64_t r_size = it->second.size;
        r.imports.push_back(std::move(it->second));
        ++import_generation_;
        const uint64_t new_gen = import_retire_generation_.fetch_add(1, std::memory_order_release) + 1;
        if (retired_ranges_.size() >= kRetiredRangeHistory)
        {
            retired_ranges_.pop_front();
        }
        retired_ranges_.push_back({new_gen, r_base, r_size});
        auto next = imports_.erase(it);
        if (imports_.empty())
        {
            imports_disjoint_ = true;
            max_import_size_ = 0;
        }
        return next;
    }

    void VkBackend::linkPagesLocked(const VkImport& imp)
    {
        for (uint64_t host : imp.pages)
        {
            page_users_[host].push_back(imp.base);
        }
    }

    void VkBackend::unlinkPagesLocked(const VkImport& imp)
    {
        for (uint64_t host : imp.pages)
        {
            if (auto it = page_users_.find(host); it != page_users_.end())
            {
                std::erase(it->second, imp.base);
                if (it->second.empty())
                {
                    page_users_.erase(it);
                }
            }
        }
    }

    void VkBackend::releaseHostPage(uint64_t host)
    {
        // The imports keep the old page pinned, so work already submitted still sees it; later resolves import the
        // range anew from whatever is mapped then.
        std::lock_guard lock(import_mutex_);
        if (auto lists = page_list_users_.find(host); lists != page_list_users_.end())
        {
            const std::vector<const VkPageList*> stale = lists->second;
            for (const VkPageList* list : stale)
            {
                dropPageListLocked(list);
            }
        }
        auto users = page_users_.find(host);
        if (users == page_users_.end())
        {
            return;
        }
        const std::vector<uint64_t> bases = users->second;
        RetiredImports r{};
        for (uint64_t base : bases)
        {
            if (auto it = imports_.find(base); it != imports_.end())
            {
                retireLocked(it, r);
            }
        }
        if (!r.imports.empty())
        {
            r.queue_values = queueMarks();
            retired_.push_back(std::move(r));
        }
    }

    void VkBackend::forget(uint64_t va, uint64_t size, Forget mode)
    {
        if (size == 0)
        {
            return;
        }
        const uint64_t end = va > UINT64_MAX - size ? UINT64_MAX : va + size;
        std::lock_guard lock(import_mutex_);
        reapRetiredLocked();
        std::erase_if(failed_, [&](const auto& f) { return f.first < end && va < f.first + f.second.size; });
        RetiredImports r{};
        // Imports are keyed by base and none is larger than max_import_size_, so only those from here can overlap.
        auto it = imports_.lower_bound(va > max_import_size_ ? va - max_import_size_ : 0);
        while (it != imports_.end() && it->first < end)
        {
            const VkImport& imp = it->second;
            const bool overlaps = va < imp.base + imp.size;
            const bool contained = imp.base >= va && imp.base + imp.size <= end;
            const bool follows_pages = imp.kind == ImportKind::sparse || imp.kind == ImportKind::slab_view;
            if (overlaps && (mode == Forget::all || (contained && !follows_pages)))
            {
                it = retireLocked(it, r);
            }
            else
            {
                ++it;
            }
        }
        if (r.imports.empty())
        {
            return;
        }
        // Work already submitted or being recorded may still use the buffers (an import keeps the pages it was
        // created over, so that work still sees the old mapping); they go once every queue is past it.
        r.queue_values = queueMarks();
        retired_.push_back(std::move(r));
    }

    void VkBackend::remapped(std::span<const std::pair<uint64_t, uint64_t>> ranges)
    {
        std::lock_guard lock(import_mutex_);
        reapRetiredLocked();
        RetiredImports r{};
        PendingBinds work;
        std::vector<uint64_t> rebound; // bases of the views in `work`
        for (const auto& [va, size] : ranges)
        {
            if (size == 0)
            {
                continue;
            }
            const uint64_t end = va > UINT64_MAX - size ? UINT64_MAX : va + size;
            std::erase_if(failed_, [&](const auto& f) { return f.first < end && va < f.first + f.second.size; });
            auto it = imports_.lower_bound(va > max_import_size_ ? va - max_import_size_ : 0);
            while (it != imports_.end() && it->first < end)
            {
                VkImport& imp = it->second;
                if (va >= imp.base + imp.size)
                {
                    ++it;
                    continue;
                }
                if (imp.kind != ImportKind::sparse || imp.bound.empty() || !page_source_)
                {
                    // Slab views and host-pointer imports show fixed pages: later resolves make new ones.
                    it = retireLocked(it, r);
                    continue;
                }
                // A sparse view follows the mapping: bind the pages that now show another physical page. Work
                // submitted before sees the new pages too, as on the console, where the GPU page tables change at
                // once and the title orders remaps after the GPU work that used the old pages.
                const uint64_t p0 = alignDown(std::max(va, imp.base), kSparsePage);
                const uint64_t p1 = alignUp(std::min(end, imp.base + imp.size), kSparsePage);
                const size_t first = static_cast<size_t>((p0 - imp.base) / kSparsePage);
                const size_t count = static_cast<size_t>((p1 - p0) / kSparsePage);
                std::vector<VkHostPage> pages(count);
                (void)page_source_(p0, count, pages.data());
                std::vector<VkSparseMemoryBind> binds;
                for (size_t i = 0; i < count; ++i)
                {
                    if (pages[i].host != imp.bound[first + i])
                    {
                        appendBindsLocked(imp, first + i, 1, &pages[i], binds);
                    }
                }
                if (!binds.empty())
                {
                    work.emplace_back(imp.buffer, std::move(binds));
                    rebound.push_back(imp.base);
                }
                ++it;
            }
        }
        if (!work.empty())
        {
            if (submitBindsLocked(work))
            {
                g_import_counters.remap_rebinds.fetch_add(work.size(), std::memory_order_relaxed);
            }
            else
            {
                // The views may now be bound partly to the new pages and partly to the old: drop them.
                for (uint64_t base : rebound)
                {
                    if (auto it = imports_.find(base); it != imports_.end() && it->second.kind == ImportKind::sparse)
                    {
                        retireLocked(it, r);
                    }
                }
            }
        }
        if (!r.imports.empty())
        {
            r.queue_values = queueMarks();
            retired_.push_back(std::move(r));
        }
        logImportStatsLocked();
    }

    uint64_t VkBackend::importGeneration()
    {
        std::lock_guard lock(import_mutex_);
        return import_generation_;
    }

    bool VkBackend::retiredImportRangesSince(uint64_t last_gen, uint64_t& cur_gen,
                                             std::vector<std::pair<uint64_t, uint64_t>>& out)
    {
        std::lock_guard lock(import_mutex_);
        cur_gen = import_retire_generation_.load(std::memory_order_acquire);
        if (cur_gen == last_gen)
        {
            return true;
        }
        if (retired_ranges_.empty() || retired_ranges_.front().gen > last_gen + 1)
        {
            return false;
        }
        for (const RetiredImportRange& rr : retired_ranges_)
        {
            if (rr.gen > last_gen)
            {
                out.emplace_back(rr.base, rr.size);
            }
        }
        return true;
    }

    std::optional<VkDeviceAddress> VkBackend::lookupImportedAddress(uint64_t va, uint64_t size)
    {
        if (!va || size == 0 || va > UINT64_MAX - size)
        {
            return std::nullopt;
        }
        std::lock_guard lock(import_mutex_);
        if (const VkImport* imp = findCoveringImportLocked(va, size))
        {
            return imp->address + (va - imp->base);
        }
        return std::nullopt;
    }

    uint64_t VkBackend::importedTailAt(uint64_t va)
    {
        if (!va)
        {
            return 0;
        }
        std::lock_guard lock(import_mutex_);
        auto it = imports_.upper_bound(va);
        if (it == imports_.begin())
        {
            return 0;
        }
        --it;
        uint64_t best = 0;
        if (va < it->second.base + it->second.size)
        {
            best = it->second.base + it->second.size - va;
        }
        if (imports_disjoint_)
        {
            return best;
        }
        const uint64_t min_base = va > max_import_size_ ? va - max_import_size_ : 0;
        while (it != imports_.begin() && it->first >= min_base)
        {
            --it;
            if (va < it->second.base + it->second.size)
            {
                best = std::max(best, it->second.base + it->second.size - va);
            }
        }
        return best;
    }

    bool VkBackend::usesHostPointerForRange(uint64_t va, uint64_t size)
    {
        if (!radv_ || !va || size == 0 || va > UINT64_MAX - size)
        {
            return false;
        }
        const uint64_t end = va + size;
        {
            std::lock_guard lock(import_mutex_);
            const uint64_t start_search = va > max_import_size_ ? va - max_import_size_ : 0;
            for (auto it = imports_.lower_bound(start_search); it != imports_.end() && it->first < end; ++it)
            {
                if (it->second.uses_host_pointer && va < it->second.base + it->second.size)
                {
                    return true;
                }
            }
        }
        if (!dma_buf_import_ || dma_buf_max_bytes_ == 0 || !page_source_)
        {
            return host_import_;
        }
        // Check whether the range's 64 KiB pages are backed by XMem physical pages (imported via udmabuf on RADV).
        // Ranges not backed by physical pages are imported via userptr (HOST_ALLOCATION_BIT_EXT).
        const uint64_t p0 = alignDown(va, kSparsePage);
        const uint64_t p_end = alignUp(end, kSparsePage);
        const size_t n_pages = static_cast<size_t>((p_end - p0) / kSparsePage);
        if (n_pages == 0)
        {
            return false;
        }
        if (n_pages <= 64u)
        {
            std::array<VkHostPage, 64> pages{};
            return !page_source_(p0, n_pages, pages.data());
        }
        VkHostPage first{};
        VkHostPage last{};
        return !page_source_(p0, 1, &first) || !page_source_(p_end - kSparsePage, 1, &last);
    }

    size_t VkBackend::liveImportCount()
    {
        std::lock_guard lock(import_mutex_);
        return imports_.size();
    }

    uint64_t VkBackend::liveImportBytes()
    {
        std::lock_guard lock(import_mutex_);
        return live_import_bytes_;
    }

    bool VkBackend::addressTableCovers(uint64_t va, uint64_t bytes)
    {
        std::lock_guard lock(import_mutex_);
        if (table_history_.empty())
        {
            return false;
        }
        const auto& e = table_history_.back();
        for (size_t i = 0; i + 2 < e.size(); i += 3)
        {
            if (va >= e[i] && va + bytes <= e[i + 1])
            {
                return true;
            }
        }
        return false;
    }

    // Aggregates the miss log by program (from its sampled records) and clears it.
    void VkBackend::reportAddressMissesLocked(bool force)
    {
        using namespace shader::address_table_layout;
        if (miss_log_words_ == nullptr)
        {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        if (!force && now - miss_log_reported_ < std::chrono::seconds(10))
        {
            return;
        }
        miss_log_reported_ = now;
        const uint32_t total = miss_log_words_[0];
        const uint32_t null_bases = miss_log_words_[1];
        const uint32_t unbucketed = miss_log_words_[2];
        if (total == 0 && null_bases == 0)
        {
            return;
        }
        std::vector<MissBucket> buckets;
        for (uint32_t i = 0; i < kMissPrograms; ++i)
        {
            volatile uint32_t* w = miss_log_words_ + 4u + kMissBucketWords * i;
            if (w[0] == 0)
            {
                continue;
            }
            MissBucket b{};
            b.program_lo = w[1];
            b.program_hi = w[2];
            b.misses = w[3];
            b.null_bases = w[4];
            b.sample_lo = w[5];
            b.sample_hi = w[6];
            buckets.push_back(b);
            // Racing increments in between are lost; the log is a diagnostic.
            for (uint32_t k = 0; k < kMissBucketWords; ++k)
            {
                w[k] = 0;
            }
        }
        std::sort(buckets.begin(), buckets.end(), [](const MissBucket& a, const MissBucket& b) {
            return a.misses != b.misses ? a.misses > b.misses : a.null_bases > b.null_bases;
        });
        std::string list;
        for (size_t i = 0; i < buckets.size() && i < 48; ++i)
        {
            const MissBucket& b = buckets[i];
            const uint64_t sample = uint64_t{b.sample_lo} | uint64_t{b.sample_hi} << 32;
            char part[128];
            std::snprintf(part, sizeof(part), " %016llx:%u+%u", static_cast<unsigned long long>(
                                                                    uint64_t{b.program_lo} | uint64_t{b.program_hi} << 32),
                          b.misses, b.null_bases);
            list += part;
            if (b.misses != 0)
            {
                std::snprintf(part, sizeof(part), "@0x%llX", static_cast<unsigned long long>(sample));
                list += part;
                if (describe_guest_)
                {
                    list += " (" + describe_guest_(sample) + ")";
                }
            }
        }
        // A null V# or pointer plus an offset reads 0 on RDNA too, so those are no coverage gap.
        AME_LOG_WARN("d3d12_xs",
                     "address table misses (AME_ADDRESS_MISSES), last 10 s: %u at real addresses and %u below 64 KiB "
                     "(null bases), %u of them unbucketed; %zu programs (code hash:real+null@sample guest address):%s",
                     total, null_bases, unbucketed, buckets.size(), list.empty() ? " none" : list.c_str());
        miss_log_words_[2] = 0;
        miss_log_words_[1] = 0;
        miss_log_words_[0] = 0;
    }

    std::optional<VkGpuRange> VkBackend::addressTable(VkDeviceSize* size)
    {
        using namespace shader::address_table_layout;
        std::lock_guard lock(import_mutex_);
        const bool count_misses = ame::config().shader.address_misses;
        if (count_misses && miss_log_.buffer == VK_NULL_HANDLE)
        {
            VkBufferCreateInfo bci = importBufferInfo(kMissLogBytes);
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            if (vkCreateBuffer(device_, &bci, nullptr, &miss_log_.buffer) == VK_SUCCESS)
            {
                VkMemoryRequirements req{};
                vkGetBufferMemoryRequirements(device_, miss_log_.buffer, &req);
                VkMemoryAllocateFlagsInfo flags{};
                flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
                flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
                VkMemoryAllocRequest alloc_req{};
                alloc_req.requirements = req;
                alloc_req.required_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                alloc_req.avoid_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                alloc_req.priority = memory_priority::kTable;
                alloc_req.next = &flags;
                miss_log_.memory = allocateMemory(alloc_req).memory;
                void* mapped = nullptr;
                if (miss_log_.memory == VK_NULL_HANDLE ||
                    vkBindBufferMemory(device_, miss_log_.buffer, miss_log_.memory, 0) != VK_SUCCESS ||
                    vkMapMemory(device_, miss_log_.memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
                {
                    destroyImport(miss_log_);
                    miss_log_ = {};
                }
                else
                {
                    std::memset(mapped, 0, kMissLogBytes);
                    miss_log_words_ = static_cast<volatile uint32_t*>(mapped);
                    miss_log_.address = bufferAddress(miss_log_.buffer);
                    miss_log_.size = kMissLogBytes;
                    miss_log_.kind = ImportKind::internal;
                    table_generation_ = ~uint64_t{0}; // the next table points at the log
                    AME_LOG_INFO("d3d12_xs", "AME_ADDRESS_MISSES: address tables log raw accesses outside them");
                }
            }
        }
        reportAddressMissesLocked(false);
        if (table_generation_ != import_generation_ || table_.buffer == VK_NULL_HANDLE)
        {
            // Disjoint entries sorted by base; where imports overlap, the earlier one keeps the shared pages (they
            // show the same memory either way). Tighten disjoint/max_import_size_ in the same linear sweep.
            // Covered physical runs (cover()) merge in by base the same way.
            std::vector<uint64_t> entries;
            entries.reserve(3 * (imports_.size() + physical_runs_.size()));
            uint64_t covered = 0;
            uint64_t import_end = 0;
            bool disjoint = true;
            uint64_t max_size = 0;
            auto add = [&](uint64_t base, uint64_t size, VkDeviceAddress address) {
                const uint64_t start = std::max(base, covered);
                const uint64_t end = base + size;
                if (start < end)
                {
                    entries.insert(entries.end(), {start, end, address - base});
                    covered = end;
                }
            };
            auto phys = physical_runs_.begin();
            for (const auto& [base, imp] : imports_)
            {
                for (; phys != physical_runs_.end() && phys->first < base; ++phys)
                {
                    add(phys->first, phys->second.size, phys->second.address);
                }
                if (base < import_end)
                {
                    disjoint = false;
                }
                max_size = std::max(max_size, imp.size);
                import_end = std::max(import_end, base + imp.size);
                add(base, imp.size, imp.address);
            }
            for (; phys != physical_runs_.end(); ++phys)
            {
                add(phys->first, phys->second.size, phys->second.address);
            }
            imports_disjoint_ = disjoint;
            max_import_size_ = max_size;
            // Only what the previous table lacked (both are sorted by base, and a rebuild changes few entries), and
            // bounded: covered physical runs change with every remap inside noted cells.
            const std::vector<uint64_t> none{};
            const std::vector<uint64_t>& previous = table_history_.empty() ? none : table_history_.back();
            for (size_t i = 0, p = 0; i + 2 < entries.size() && table_entries_ever_.size() < kTableEntriesEver; i += 3)
            {
                while (p + 2 < previous.size() && previous[p] < entries[i])
                {
                    p += 3;
                }
                if (p + 2 < previous.size() && previous[p] == entries[i] && previous[p + 1] == entries[i + 1] &&
                    previous[p + 2] == entries[i + 2])
                {
                    continue;
                }
                table_entries_ever_.try_emplace({entries[i], entries[i + 1], entries[i + 2]}, import_generation_);
            }
            table_history_.push_back(entries);
            if (table_history_.size() > 16u)
            {
                table_history_.pop_front();
            }
            const uint64_t count = entries.size() / 3;
            // Room for at least one entry: the lookup reads entry 0 even when the table is empty.
            const VkDeviceSize bytes = 4ull * (kHeaderWords + kEntryWords * std::max<uint64_t>(count, 1));
            // The smallest spare that fits and whose readers are done, else a new buffer with some headroom.
            size_t pick = spare_tables_.size();
            for (size_t i = 0; i < spare_tables_.size(); ++i)
            {
                const SpareTable& spare = spare_tables_[i];
                if (spare.table.size >= bytes && (pick == spare_tables_.size() || spare.table.size <
                                                      spare_tables_[pick].table.size) && marksPassed(spare.marks))
                {
                    pick = i;
                }
            }
            SpareTable next{};
            if (pick < spare_tables_.size())
            {
                next = std::move(spare_tables_[pick]);
                spare_tables_.erase(spare_tables_.begin() + static_cast<ptrdiff_t>(pick));
            }
            else
            {
                const VkDeviceSize capacity = alignUp(bytes + bytes / 4, VkDeviceSize{64} << 10);
                next.table.size = capacity;
                next.table.kind = ImportKind::internal;
                VkBufferCreateInfo bci = importBufferInfo(capacity);
                bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
                if (vkCreateBuffer(device_, &bci, nullptr, &next.table.buffer) != VK_SUCCESS)
                {
                    return std::nullopt;
                }
                VkMemoryRequirements req{};
                vkGetBufferMemoryRequirements(device_, next.table.buffer, &req);
                VkMemoryAllocateFlagsInfo flags{};
                flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
                flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
                VkMemoryAllocRequest alloc_req{};
                alloc_req.requirements = req;
                alloc_req.required_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                alloc_req.avoid_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                alloc_req.priority = memory_priority::kTable;
                alloc_req.next = &flags;
                alloc_req.what = "the guest address table";
                next.table.memory = allocateMemory(alloc_req).memory;
                void* mapped = nullptr;
                if (next.table.memory == VK_NULL_HANDLE ||
                    vkBindBufferMemory(device_, next.table.buffer, next.table.memory, 0) != VK_SUCCESS ||
                    vkMapMemory(device_, next.table.memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
                {
                    destroyImport(next.table);
                    return std::nullopt;
                }
                next.words = static_cast<uint32_t*>(mapped);
                next.table.address = bufferAddress(next.table.buffer);
            }
            uint32_t* words = next.words;
            std::memset(words, 0, bytes);
            words[0] = static_cast<uint32_t>(count);
            if (miss_log_.buffer != VK_NULL_HANDLE)
            {
                words[2] = static_cast<uint32_t>(miss_log_.address);
                words[3] = static_cast<uint32_t>(miss_log_.address >> 32);
            }
            for (size_t i = 0; i < entries.size(); ++i)
            {
                words[kHeaderWords + 2 * i] = static_cast<uint32_t>(entries[i]);
                words[kHeaderWords + 2 * i + 1] = static_cast<uint32_t>(entries[i] >> 32);
            }
            if (table_.buffer != VK_NULL_HANDLE)
            {
                // Work submitted or being recorded may still read the old table: it is reused (or, beyond the
                // spares kept, destroyed) once every queue is past these marks.
                SpareTable old{std::move(table_), table_words_, queueMarks()};
                if (spare_tables_.size() < kSpareTables)
                {
                    spare_tables_.push_back(std::move(old));
                }
                else
                {
                    RetiredImports r{};
                    mem_stats::add(mem_stats::Category::vk_retired, static_cast<int64_t>(old.table.size));
                    retired_bytes_ += old.table.size;
                    r.imports.push_back(std::move(old.table));
                    r.queue_values = std::move(old.marks);
                    retired_.push_back(std::move(r));
                }
            }
            table_ = next.table;
            table_words_ = next.words;
            table_size_ = bytes;
            table_generation_ = import_generation_;
        }
        if (size)
        {
            *size = table_size_;
        }
        return VkGpuRange{table_.buffer, 0, table_.address};
    }

    void VkBackend::reapRetiredLocked()
    {
        // AME_DEBUG_NO_RETIRE=1 keeps every retired import and address table until exit: a GPU fault that goes
        // away with it is an object destroyed while submitted work still used it.
        const bool keep = ame::config().vk.debug_no_retire;
        if (retired_.empty() || keep)
        {
            return;
        }
        std::vector<uint64_t> done(queues_.size(), 0);
        for (size_t i = 0; i < queues_.size(); ++i)
        {
            vkGetSemaphoreCounterValue(device_, queues_[i]->progress, &done[i]);
        }
        std::vector<uint64_t> vq_done;
        {
            std::lock_guard lock(queue_mutex_);
            vq_done.reserve(virtual_queues_.size());
            for (const auto& vq : virtual_queues_)
            {
                vq_done.push_back(vq->completedNow());
            }
        }
        const auto passed = [&](const RetiredImports& r) {
            for (size_t i = 0; i < queues_.size() && i < r.queue_values.size(); ++i)
            {
                if (done[i] < r.queue_values[i])
                {
                    return false;
                }
            }
            for (size_t j = 0; j < vq_done.size() && queues_.size() + j < r.queue_values.size(); ++j)
            {
                if (vq_done[j] < r.queue_values[queues_.size() + j])
                {
                    return false;
                }
            }
            return true;
        };
        // Batches are appended with the queue marks of their time, which only grow, so the completed ones are a
        // prefix. Walking the whole list on every resolve() that missed was most of the bindless heap sync in world
        // frames, where the batches retired in the last few hundred ms of submitted work are all still waiting.
        size_t completed = 0;
        for (; completed < retired_.size() && passed(retired_[completed]); ++completed)
        {
            for (auto& imp : retired_[completed].imports)
            {
                mem_stats::sub(mem_stats::Category::vk_retired, static_cast<int64_t>(imp.size));
                retired_bytes_ = retired_bytes_ >= imp.size ? retired_bytes_ - imp.size : 0;
                if (destroyed_.size() == kDestroyedHistory)
                {
                    destroyed_.pop_front();
                }
                // The buffer handle is kept only to name the import in a fault report; it is dead.
                destroyed_.push_back(
                    VkImport{.base = imp.base, .size = imp.size, .buffer = imp.buffer, .address = imp.address,
                           .kind = imp.kind});
                destroyImport(imp);
            }
        }
        retired_.erase(retired_.begin(), retired_.begin() + static_cast<ptrdiff_t>(completed));
    }

    void VkBackend::runHangWatch(std::string path, uint32_t milliseconds)
    {
        AME_LOG_INFO("d3d12_xs", "AME_HANG_FILE armed: %s gets a line after %u ms without queue progress", path.c_str(),
                     milliseconds);
        using Clock = std::chrono::steady_clock;
        std::vector<uint64_t> seen(queues_.size(), 0);
        std::vector<Clock::time_point> since(queues_.size(), Clock::now());
        std::vector<bool> fired(queues_.size(), false);
        uint32_t runs = 0;
        while (runs < 8 && !hang_watch_stop_.load(std::memory_order_relaxed) && !deviceLost())
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            for (size_t i = 0; i < queues_.size(); ++i)
            {
                VkQueueState& q = *queues_[i];
                uint64_t done = 0;
                if (vkGetSemaphoreCounterValue(device_, q.progress, &done) != VK_SUCCESS)
                {
                    return;
                }
                if (done != seen[i] || done >= q.last_submitted.load(std::memory_order_relaxed))
                {
                    seen[i] = done;
                    since[i] = Clock::now();
                    fired[i] = false;
                    continue;
                }
                // Once per stall: the queue has to make progress before the hook runs for it again.
                if (fired[i] || Clock::now() - since[i] < std::chrono::milliseconds(milliseconds))
                {
                    continue;
                }
                AME_LOG_WARN("d3d12_xs", "queue family %u slot %u: no progress past %llu for %u ms (AME_HANG_FILE)",
                             q.family, q.index, static_cast<unsigned long long>(done), milliseconds);
                fired[i] = true;
                ++runs;
                if (FILE* f = std::fopen(path.c_str(), "a"))
                {
                    std::fprintf(f, "queue family %u slot %u stalled at %llu\n", q.family, q.index,
                                 static_cast<unsigned long long>(done));
                    std::fclose(f);
                }
            }
        }
    }

    bool VkBackend::probeDeviceLost(VkQueueState& queue)
    {
        std::lock_guard lock(queue.submit_mutex);
        if (const VkResult r = vkQueueSubmit2(queue.queue, 0, nullptr, VK_NULL_HANDLE); r == VK_ERROR_DEVICE_LOST)
        {
            noteDeviceLost(r, "vkQueueSubmit2 (stall probe)");
        }
        return deviceLost();
    }

    bool VkBackend::waitValue(VkQueueState& queue, uint64_t value, uint64_t timeout_ns)
    {
        if (lost_.load(std::memory_order_acquire))
        {
            return false;
        }
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1;
        wi.pSemaphores = &queue.progress;
        wi.pValues = &value;
        const VkResult r = vkWaitSemaphores(device_, &wi, timeout_ns);
        if (r == VK_ERROR_DEVICE_LOST)
        {
            noteDeviceLost(r, "vkWaitSemaphores");
        }
        return r == VK_SUCCESS;
    }

    bool VkBackend::waitSemaphores(std::span<const std::pair<VkSemaphore, uint64_t>> waits, uint64_t timeout_ns)
    {
        if (waits.empty())
        {
            return true;
        }
        if (lost_.load(std::memory_order_acquire))
        {
            return false;
        }
        std::vector<VkSemaphore> sems;
        std::vector<uint64_t> values;
        sems.reserve(waits.size());
        values.reserve(waits.size());
        for (const auto& [sem, val] : waits)
        {
            if (sem != VK_NULL_HANDLE)
            {
                sems.push_back(sem);
                values.push_back(val);
            }
        }
        if (sems.empty())
        {
            return true;
        }
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = static_cast<uint32_t>(sems.size());
        wi.pSemaphores = sems.data();
        wi.pValues = values.data();
        const VkResult r = vkWaitSemaphores(device_, &wi, timeout_ns);
        if (r == VK_ERROR_DEVICE_LOST)
        {
            noteDeviceLost(r, "vkWaitSemaphores");
        }
        return r == VK_SUCCESS;
    }

    VkBool32 VKAPI_PTR VkBackend::validationCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                                      VkDebugUtilsMessageTypeFlagsEXT,
                                                      const VkDebugUtilsMessengerCallbackDataEXT* data, void* user)
    {
        auto* be = static_cast<VkBackend*>(user);
        const uint64_t n = be->validation_messages_.fetch_add(1, std::memory_order_relaxed) + 1;
        // A race repeats once it starts; the first messages carry the stacks.
        constexpr uint64_t kWithStack = 64;
        constexpr uint64_t kLogged = 1024;
        if (n > kLogged)
        {
            if ((n & (n - 1)) == 0)
            {
                AME_LOG_ERROR("d3d12_xs", "validation: %llu messages so far", static_cast<unsigned long long>(n));
            }
            return VK_FALSE;
        }
        char thread[17]{};
        ::prctl(PR_GET_NAME, thread, 0, 0, 0);
        AME_LOG_ERROR("d3d12_xs", "validation %s #%llu on thread %ld '%s': [%s] %s",
                      (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ? "error" : "warning",
                      static_cast<unsigned long long>(n), static_cast<long>(::syscall(SYS_gettid)), thread,
                      data->pMessageIdName ? data->pMessageIdName : "", data->pMessage ? data->pMessage : "");
        if (n <= kWithStack)
        {
            std::array<void*, 32> pcs{};
            const int count = ::backtrace(pcs.data(), static_cast<int>(pcs.size()));
            char where[256];
            // Frame 0 is this callback.
            for (int i = 1; i < count; ++i)
            {
                // A return address resolves inside its call instruction one byte back.
                platform::describeHostAddress(reinterpret_cast<uint64_t>(pcs[i]) - 1, where, sizeof(where));
                AME_LOG_ERROR("d3d12_xs", "  #%d %s", i - 1, where);
            }
        }
        return VK_FALSE;
    }

    VkBool32 VKAPI_PTR VkBackend::addressBindingCallback(VkDebugUtilsMessageSeverityFlagBitsEXT,
                                                          VkDebugUtilsMessageTypeFlagsEXT,
                                                          const VkDebugUtilsMessengerCallbackDataEXT* data, void* user)
    {
        auto* be = static_cast<VkBackend*>(user);
        const VkDeviceAddressBindingCallbackDataEXT* b = nullptr;
        for (auto* ext = static_cast<const VkBaseInStructure*>(data->pNext); ext; ext = ext->pNext)
        {
            if (ext->sType == VK_STRUCTURE_TYPE_DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT)
            {
                b = reinterpret_cast<const VkDeviceAddressBindingCallbackDataEXT*>(ext);
            }
        }
        if (!b)
        {
            return VK_FALSE;
        }
        be->noteBinding(b->baseAddress, b->size, data->objectCount > 0 ? data->pObjects[0].objectType : VK_OBJECT_TYPE_UNKNOWN,
                         data->objectCount > 0 ? data->pObjects[0].objectHandle : 0,
                         b->bindingType == VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT);
        return VK_FALSE;
    }

    const char* VkBackend::retireCauseName(ImageRetireCause cause) noexcept
    {
        switch (cause)
        {
        case ImageRetireCause::replaced: return "replaced at its VA";
        case ImageRetireCause::overwritten: return "guest memory overwritten";
        case ImageRetireCause::evicted: return "evicted over the budget";
        case ImageRetireCause::for_allocation: return "evicted for a new image";
        case ImageRetireCause::promoted: return "moved back device-local";
        case ImageRetireCause::compacted: return "moved out of a mostly free host block";
        case ImageRetireCause::forgotten: return "guest memory freed";
        case ImageRetireCause::remapped: return "zero-copy pages remapped";
        default: return "not retired";
        }
    }

    void VkBackend::noteBinding(uint64_t base, uint64_t size, VkObjectType type, uint64_t handle, bool bind,
                                const ImageBindingNote* image)
    {
        AddressBinding rec{};
        if (image)
        {
            rec.image = *image;
        }
        rec.time_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                std::chrono::steady_clock::now().time_since_epoch())
                                                .count());
        rec.base = base & ((1ull << 48) - 1);
        rec.size = size;
        rec.type = type;
        rec.handle = handle;
        std::lock_guard lock(binding_mutex_);
        if (bind)
        {
            bindings_[{rec.base, rec.handle}] = rec;
            return;
        }
        bindings_.erase({rec.base, rec.handle});
        if (unbound_.size() == kDestroyedHistory)
        {
            unbound_.pop_front();
        }
        unbound_.push_back(rec);
    }

    void VkBackend::noteDestroyedView(uint64_t image_id, VkDescriptorType type, std::span<const uint8_t> descriptor)
    {
        DestroyedView v{};
        if (image_id == 0 || descriptor.empty() || descriptor.size() > v.bytes.size())
        {
            return;
        }
        v.image_id = image_id;
        v.type = type;
        v.size = static_cast<uint8_t>(descriptor.size());
        std::copy(descriptor.begin(), descriptor.end(), v.bytes.begin());
        std::lock_guard lock(binding_mutex_);
        if (destroyed_views_.size() == kDestroyedViewHistory)
        {
            destroyed_views_.pop_front();
        }
        destroyed_views_.push_back(v);
    }

    std::vector<VkBackend::DestroyedView> VkBackend::destroyedViews(uint64_t image_id)
    {
        std::vector<DestroyedView> out;
        std::lock_guard lock(binding_mutex_);
        for (const DestroyedView& v : destroyed_views_)
        {
            if (v.image_id == image_id)
            {
                out.push_back(v);
            }
        }
        return out;
    }

    size_t VkBackend::auditArenas()
    {
        if (!descriptor_audit_)
        {
            return 0;
        }
        // The fault report runs with other locks held: never wait for a translation's arena.
        std::unique_lock lock(arena_mutex_, std::try_to_lock);
        if (!lock.owns_lock())
        {
            return 0;
        }
        DescriptorAudit& audit = *descriptor_audit_;
        size_t hits = 0;
        for (size_t i = 0; i < arenas_.size(); ++i)
        {
            const VkDescriptorArena& a = *arenas_[i];
            if (a.mapped == nullptr || std::find(free_arenas_.begin(), free_arenas_.end(), &a) != free_arenas_.end())
            {
                continue;
            }
            char name[64];
            std::snprintf(name, sizeof(name), "%s arena %zu (in use)", a.data ? "data" : "descriptor", i);
            // The whole arena: the image descriptors noted are its current user's (regionReset), and some users
            // (texture blits) write descriptors without moving `used`.
            hits += audit.scan(name, a.mapped, static_cast<size_t>(a.size), 8u);
        }
        return hits;
    }

    void VkBackend::noteArenasSubmitted(std::span<VkDescriptorArena* const> arenas, const VkQueueState& q,
                                        uint64_t value)
    {
        std::lock_guard lock(arena_mutex_);
        for (VkDescriptorArena* a : arenas)
        {
            a->queue = &q;
            a->submitted = value;
        }
    }

    std::string VkBackend::describeArena(const uint8_t* base)
    {
        // Called where the image cache destroys views: never wait for a translation's arena.
        std::unique_lock lock(arena_mutex_, std::try_to_lock);
        if (!lock.owns_lock())
        {
            return "(arenas busy)";
        }
        for (size_t i = 0; i < arenas_.size(); ++i)
        {
            const VkDescriptorArena& a = *arenas_[i];
            if (a.mapped != base)
            {
                continue;
            }
            const bool free = std::find(free_arenas_.begin(), free_arenas_.end(), &a) != free_arenas_.end();
            char text[160];
            if (a.queue == nullptr)
            {
                std::snprintf(text, sizeof(text), "(arena %zu, %s, not submitted)", i, free ? "free" : "in use");
            }
            else
            {
                std::snprintf(text, sizeof(text),
                              "(arena %zu, %s, read by queue family %u slot %u submission %llu, completed %llu)", i,
                              free ? "free" : "in use", a.queue->family, a.queue->index,
                              static_cast<unsigned long long>(a.submitted),
                              static_cast<unsigned long long>(a.queue->completed_seen.load(std::memory_order_relaxed)));
            }
            return text;
        }
        return {};
    }

    void VkBackend::reportDestroyedViewsInArenas(const std::vector<std::pair<uint64_t, uint64_t>>& images)
    {
        // The report runs on whichever thread saw the device lost; a translation may hold the arena lock.
        std::unique_lock lock(arena_mutex_, std::defer_lock);
        for (int i = 0; i < 50 && !lock.try_lock(); ++i)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!lock.owns_lock())
        {
            AME_LOG_ERROR("d3d12_xs", "      (descriptor arenas busy: not searched for destroyed views)");
            return;
        }
        for (const auto& [id, va] : images)
        {
            const std::vector<DestroyedView> views = destroyedViews(id);
            if (views.empty())
            {
                AME_LOG_ERROR("d3d12_xs", "      no destroyed view of image id %llu noted (live, or before the history)",
                              static_cast<unsigned long long>(id));
                continue;
            }
            size_t shown = 0;
            for (size_t i = 0; i < arenas_.size(); ++i)
            {
                const VkDescriptorArena& a = *arenas_[i];
                // Data arenas too: generated command streams and per-draw data can carry descriptors.
                if (a.preprocess || a.mapped == nullptr)
                {
                    continue;
                }
                const bool free = std::find(free_arenas_.begin(), free_arenas_.end(), &a) != free_arenas_.end();
                for (const DestroyedView& v : views)
                {
                    // Descriptors sit at multiples of 4 (binding offsets and set alignment are).
                    for (size_t off = 0; off + v.size <= a.size && shown < 16u; off += 4u)
                    {
                        if (std::memcmp(a.mapped + off, v.bytes.data(), v.size) != 0)
                        {
                            continue;
                        }
                        AME_LOG_ERROR("d3d12_xs",
                                      "      %s arena %zu +0x%zX holds a destroyed %s view of image id %llu "
                                      "(arena %s, %llu of %llu bytes used)",
                                      a.data ? "data" : "descriptor", i, off, v.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ? "storage" : "sampled",
                                      static_cast<unsigned long long>(id), free ? "free" : "in use",
                                      static_cast<unsigned long long>(a.used), static_cast<unsigned long long>(a.size));
                        ++shown;
                    }
                }
            }
            if (shown == 0)
            {
                AME_LOG_ERROR("d3d12_xs", "      no descriptor arena holds any of the %zu destroyed views of image id %llu",
                              views.size(), static_cast<unsigned long long>(id));
            }
            else if (views.front().size < 16u)
            {
                // rt8: every such hit sat at 4 or 8 mod 16, where buffer descriptors keep ranges and record counts.
                AME_LOG_ERROR("d3d12_xs",
                              "      (matched by bytes: a %u-byte texture header index the driver also gives to later "
                              "views, which buffer descriptors' ranges equal too; AME_DESCRIPTOR_AUDIT tells them apart)",
                              static_cast<unsigned>(views.front().size));
            }
        }
    }

    void VkBackend::reportBinding(uint64_t addr)
    {
        if (!address_report_)
        {
            AME_LOG_ERROR("d3d12_xs", "    (AME_VK_ADDRESS_REPORT=1 also checks every Vulkan object binding)");
            return;
        }
        // Guest images to look up in the descriptors once the lock is let go: {image id, guest VA}.
        std::vector<std::pair<uint64_t, uint64_t>> images;
        reportBindingRecords(addr, images);
        if (fault_image_source_)
        {
            for (const auto& [id, va] : images)
            {
                fault_image_source_(id, va);
            }
        }
        reportDestroyedViewsInArenas(images);
        if (descriptor_audit_)
        {
            // Whatever image the address names: every stale descriptor the arenas hold (the pool's are logged by
            // the fault image source).
            const size_t hits = auditArenas();
            AME_LOG_ERROR("d3d12_xs", "      descriptor audit: %zu stale descriptors in the arenas in use", hits);
        }
    }

    void VkBackend::reportBindingRecords(uint64_t addr, std::vector<std::pair<uint64_t, uint64_t>>& images)
    {
        auto noteImage = [&](const AddressBinding& b) {
            if (b.image.image_id == 0)
            {
                return;
            }
            const char* plane = b.image.plane == 0xFF ? "" : b.image.plane == 0 ? "the depth plane of " : "the stencil plane of ";
            AME_LOG_ERROR("d3d12_xs", "      %sguest image 0x%llX %ux%u format %d mips %u (id %llu), %s%s", plane,
                          static_cast<unsigned long long>(b.image.guest_va), b.image.width, b.image.height,
                          static_cast<int>(b.image.format), b.image.mips,
                          static_cast<unsigned long long>(b.image.image_id), retireCauseName(b.image.retired_by),
                          b.image.destroyed_at_once ? ", destroyed at once" : "");
            const std::pair<uint64_t, uint64_t> key{b.image.image_id, b.image.guest_va};
            if (std::find(images.begin(), images.end(), key) == images.end())
            {
                images.push_back(key);
            }
        };
        std::lock_guard lock(binding_mutex_);
        bool found = false;
        const uint64_t now = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                       std::chrono::steady_clock::now().time_since_epoch())
                                                       .count());
        auto log = [&](const AddressBinding& b, const char* state) {
            if (addr >= b.base && addr < b.base + b.size)
            {
                AME_LOG_ERROR("d3d12_xs", "    %s binding of Vulkan object type %d 0x%llX at 0x%llX+0x%llX, %.3f s ago",
                              state, static_cast<int>(b.type), static_cast<unsigned long long>(b.handle),
                              static_cast<unsigned long long>(b.base), static_cast<unsigned long long>(b.size),
                              static_cast<double>(now - b.time_ns) * 1e-9);
                noteImage(b);
                found = true;
            }
        };
        for (const auto& [key, b] : bindings_)
        {
            log(b, "live");
        }
        for (const auto& b : unbound_)
        {
            log(b, "unbound");
        }
        if (!found)
        {
            AME_LOG_ERROR("d3d12_xs", "    not inside any reported Vulkan address binding");
        }
        // An access running past the end of an object faults on the next page; name the closest one below, and the
        // guest range when it is an import's buffer.
        const AddressBinding* below = nullptr;
        auto consider = [&](const AddressBinding& b) {
            const uint64_t end = b.base + b.size;
            if (end <= addr && addr - end < (16ull << 20) && (!below || end > below->base + below->size ||
                                                              (end == below->base + below->size && b.time_ns > below->time_ns)))
            {
                below = &b;
            }
        };
        // The nearest live objects on either side at any distance place the address in the driver's VA layout.
        const AddressBinding* lower = nullptr;
        const AddressBinding* upper = nullptr;
        for (const auto& [key, b] : bindings_)
        {
            consider(b);
            if (b.base + b.size <= addr && (!lower || b.base + b.size > lower->base + lower->size))
            {
                lower = &b;
            }
            if (b.base > addr && (!upper || b.base < upper->base))
            {
                upper = &b;
            }
        }
        for (const auto& b : unbound_)
        {
            consider(b);
        }
        for (const auto* b : {lower, upper})
        {
            if (b)
            {
                AME_LOG_ERROR("d3d12_xs", "    nearest live binding %s: Vulkan object type %d 0x%llX at 0x%llX+0x%llX",
                              b == lower ? "below" : "above", static_cast<int>(b->type),
                              static_cast<unsigned long long>(b->handle), static_cast<unsigned long long>(b->base),
                              static_cast<unsigned long long>(b->size));
            }
        }
        if (!below)
        {
            return;
        }
        AME_LOG_ERROR("d3d12_xs", "    0x%llX past the end of Vulkan object type %d 0x%llX at 0x%llX+0x%llX (%s %.3f s ago)",
                      static_cast<unsigned long long>(addr - (below->base + below->size)), static_cast<int>(below->type),
                      static_cast<unsigned long long>(below->handle), static_cast<unsigned long long>(below->base),
                      static_cast<unsigned long long>(below->size),
                      bindings_.contains({below->base, below->handle}) ? "bound" : "unbound",
                      static_cast<double>(now - below->time_ns) * 1e-9);
        noteImage(*below);
        if (below->type != VK_OBJECT_TYPE_BUFFER)
        {
            return;
        }
        auto name = [&](const VkImport& imp, const char* state) {
            if (reinterpret_cast<uint64_t>(imp.buffer) == below->handle)
            {
                AME_LOG_ERROR("d3d12_xs", "      the buffer of %s import of guest 0x%llX+0x%llX (kind %d)", state,
                              static_cast<unsigned long long>(imp.base), static_cast<unsigned long long>(imp.size),
                              static_cast<int>(imp.kind));
            }
        };
        {
            std::lock_guard arenas(arena_mutex_);
            for (const auto& a : arenas_)
            {
                if (reinterpret_cast<uint64_t>(a->buffer) == below->handle)
                {
                    AME_LOG_ERROR("d3d12_xs", "      a %s arena (%llu of %llu bytes used)",
                                  a->preprocess ? "generated commands preprocess"
                                  : a->data     ? "shader data"
                                                : "descriptor", static_cast<unsigned long long>(a->used),
                                  static_cast<unsigned long long>(a->size));
                }
            }
        }
        name(table_, "the address table");
        for (const auto& [base, imp] : imports_)
        {
            name(imp, "a live");
        }
        for (const auto& r : retired_)
        {
            for (const auto& imp : r.imports)
            {
                name(imp, "a retired");
            }
        }
        for (const auto& imp : destroyed_)
        {
            name(imp, "a destroyed");
        }
    }

    void VkBackend::noteDeviceLost(VkResult result, const char* where, bool imports_locked)
    {
        if (lost_.exchange(true, std::memory_order_acq_rel))
        {
            return;
        }
        AME_LOG_ERROR("d3d12_xs", "Vulkan device lost (%s returned %d): the D3D12 device is removed "
                                  "(DXGI_ERROR_DEVICE_HUNG); fences now report UINT64_MAX",
                      where, result);
        aftermathWaitForDump();
        reportDeviceFault(imports_locked);
        if (lost_hook_)
        {
            lost_hook_();
        }
    }

    void VkBackend::reportDeviceFault(bool imports_locked)
    {
        if (!device_fault_ || !vkGetDeviceFaultInfoEXT)
        {
            AME_LOG_ERROR("d3d12_xs", "no VK_EXT_device_fault on %s: fault addresses unknown", device_name_.c_str());
            return;
        }
        VkDeviceFaultCountsEXT counts{};
        counts.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT;
        if (vkGetDeviceFaultInfoEXT(device_, &counts, nullptr) != VK_SUCCESS)
        {
            AME_LOG_ERROR("d3d12_xs", "vkGetDeviceFaultInfoEXT failed");
            return;
        }
        std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
        std::vector<VkDeviceFaultVendorInfoEXT> vendor(counts.vendorInfoCount);
        VkDeviceFaultInfoEXT info{};
        info.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT;
        info.pAddressInfos = addresses.data();
        info.pVendorInfos = vendor.data();
        counts.vendorBinarySize = 0;
        if (vkGetDeviceFaultInfoEXT(device_, &counts, &info) != VK_SUCCESS && counts.addressInfoCount == 0)
        {
            AME_LOG_ERROR("d3d12_xs", "vkGetDeviceFaultInfoEXT failed");
            return;
        }
        AME_LOG_ERROR("d3d12_xs", "device fault: %s (%u addresses, %u vendor records)", info.description,
                      counts.addressInfoCount, counts.vendorInfoCount);
        for (uint32_t i = 0; i < counts.vendorInfoCount; ++i)
        {
            AME_LOG_ERROR("d3d12_xs", "  vendor: %s (code 0x%llX, data 0x%llX)", vendor[i].description,
                          static_cast<unsigned long long>(vendor[i].vendorFaultCode),
                          static_cast<unsigned long long>(vendor[i].vendorFaultData));
        }
        // Drivers report 48-bit GPU addresses; buffer device addresses may carry the sign extension.
        constexpr uint64_t kVaMask = (1ull << 48) - 1;
        static constexpr const char* kKinds[] = {"host pointer", "dma-buf", "sparse", "address table", "slab view"};
        std::unique_lock lock(import_mutex_, std::defer_lock);
        if (!imports_locked)
        {
            lock.lock();
        }
        auto describe = [&](const VkImport& imp, uint64_t addr, const char* state) {
            const uint64_t start = imp.address & kVaMask;
            if (imp.address == 0 || addr < start || addr >= start + imp.size)
            {
                return false;
            }
            AME_LOG_ERROR("d3d12_xs", "    in %s %s import of guest 0x%llX+0x%llX (guest address 0x%llX)", state,
                          kKinds[static_cast<size_t>(imp.kind)], static_cast<unsigned long long>(imp.base),
                          static_cast<unsigned long long>(imp.size),
                          static_cast<unsigned long long>(imp.base + (addr - start)));
            return true;
        };
        for (uint32_t i = 0; i < counts.addressInfoCount; ++i)
        {
            const auto& a = addresses[i];
            const uint64_t addr = a.reportedAddress & kVaMask;
            AME_LOG_ERROR("d3d12_xs", "  address 0x%llX (type %d, precision 0x%llX)",
                          static_cast<unsigned long long>(a.reportedAddress), a.addressType,
                          static_cast<unsigned long long>(a.addressPrecision));
            bool found = describe(table_, addr, "live");
            for (const auto& [base, imp] : imports_)
            {
                found |= describe(imp, addr, "live");
            }
            for (const auto& r : retired_)
            {
                for (const auto& imp : r.imports)
                {
                    found |= describe(imp, addr, "retired");
                }
            }
            for (const auto& imp : destroyed_)
            {
                found |= describe(imp, addr, "destroyed");
            }
            // Slabs back slab views and the address table's physical runs; they are not imports.
            for (const auto& [host, slab] : slabs_)
            {
                const uint64_t start = slab.address & kVaMask;
                if (slab.address != 0 && addr >= start && addr - start < slab_bytes_)
                {
                    AME_LOG_ERROR("d3d12_xs", "    in the slab of host view 0x%llX at +0x%llX",
                                  static_cast<unsigned long long>(host), static_cast<unsigned long long>(addr - start));
                    found = true;
                }
            }
            if (!found)
            {
                AME_LOG_ERROR("d3d12_xs", "    not inside any live, retired or recently destroyed guest import");
                // Which address table entry, if any, turns a guest address into this one (a shader's raw load).
                bool mapped = false;
                for (size_t g = table_history_.size(); g-- > 0 && !mapped;)
                {
                    const auto& entries = table_history_[g];
                    for (size_t i = 0; i + 2 < entries.size(); i += 3)
                    {
                        const uint64_t guest = (addr - entries[i + 2]) & kVaMask;
                        if (guest < entries[i] || guest >= entries[i + 1] + 0x10000u)
                        {
                            continue;
                        }
                        const auto it = imports_.find(entries[i]);
                        AME_LOG_ERROR("d3d12_xs",
                                      "    address table %zu back maps guest 0x%llX in [0x%llX, 0x%llX) here (device base "
                                      "0x%llX); that import is %s",
                                      table_history_.size() - 1 - g, static_cast<unsigned long long>(guest),
                                      static_cast<unsigned long long>(entries[i]),
                                      static_cast<unsigned long long>(entries[i + 1]),
                                      static_cast<unsigned long long>((entries[i] + entries[i + 2]) & kVaMask),
                                      it == imports_.end() ? "gone"
                                      : (it->second.address & kVaMask) != ((entries[i] + entries[i + 2]) & kVaMask)
                                          ? "live at another device address"
                                          : kKinds[static_cast<size_t>(it->second.kind)]);
                        mapped = true;
                        break;
                    }
                }
                if (!mapped)
                {
                    AME_LOG_ERROR("d3d12_xs", "    no entry of the last %zu address tables maps a guest address here",
                                  table_history_.size());
                    size_t ever = 0;
                    for (const auto& [e, generation] : table_entries_ever_)
                    {
                        const uint64_t guest = (addr - e[2]) & kVaMask;
                        if (guest < e[0] || guest >= e[1] + 0x10000u || ever++ >= 4u)
                        {
                            continue;
                        }
                        AME_LOG_ERROR("d3d12_xs",
                                      "    an older table (generation %llu, now %llu) mapped guest 0x%llX in [0x%llX, "
                                      "0x%llX) here",
                                      static_cast<unsigned long long>(generation),
                                      static_cast<unsigned long long>(import_generation_),
                                      static_cast<unsigned long long>(guest), static_cast<unsigned long long>(e[0]),
                                      static_cast<unsigned long long>(e[1]));
                    }
                    if (ever == 0)
                    {
                        AME_LOG_ERROR("d3d12_xs", "    no address table entry since startup (%zu distinct) maps it",
                                      table_entries_ever_.size());
                    }
                    // Shaders that load through 32-bit pointers (high dword zero) fault at the guest low word plus
                    // some multiple of 4 GiB: show what the newest table makes of that low word.
                    const uint64_t low = addr & 0xFFFFFFFFull;
                    const auto& entries = table_history_.empty() ? std::vector<uint64_t>{} : table_history_.back();
                    for (size_t i = 0; i + 2 < entries.size(); i += 3)
                    {
                        if (entries[i + 1] + 0x10000u <= low || entries[i] > low + 0x10000u)
                        {
                            continue;
                        }
                        AME_LOG_ERROR("d3d12_xs",
                                      "    newest table entry %zu covers guest [0x%llX, 0x%llX) near the low word; it "
                                      "translates 0x%llX to 0x%llX",
                                      i / 3, static_cast<unsigned long long>(entries[i]),
                                      static_cast<unsigned long long>(entries[i + 1]),
                                      static_cast<unsigned long long>(low),
                                      static_cast<unsigned long long>((low + entries[i + 2]) & kVaMask));
                    }
                }
                reportBinding(addr);
                // An access running past the end of an import (an unbounded access, or a binding wider than its
                // import) faults on the page after it. Retired and destroyed imports count too: running past one the
                // GPU may still use tells an overrun from a use after free.
                const VkImport* below = nullptr;
                const char* below_state = "";
                const auto consider = [&](const VkImport& imp, const char* state) {
                    const uint64_t end = (imp.address & kVaMask) + imp.size;
                    if (imp.address != 0 && end <= addr && addr - end < (1ull << 20) &&
                        (!below || end > (below->address & kVaMask) + below->size))
                    {
                        below = &imp;
                        below_state = state;
                    }
                };
                for (const auto& [base, imp] : imports_)
                {
                    consider(imp, "live");
                }
                for (const auto& r : retired_)
                {
                    for (const auto& imp : r.imports)
                    {
                        consider(imp, "retired");
                    }
                }
                for (const auto& imp : destroyed_)
                {
                    consider(imp, "destroyed");
                }
                if (below)
                {
                    AME_LOG_ERROR("d3d12_xs", "    0x%llX past the end of the %s %s import of guest 0x%llX+0x%llX",
                                  static_cast<unsigned long long>(addr - ((below->address & kVaMask) + below->size)),
                                  below_state, kKinds[static_cast<size_t>(below->kind)],
                                  static_cast<unsigned long long>(below->base),
                                  static_cast<unsigned long long>(below->size));
                }
                // A buffer descriptor is an address followed by a range. One whose address is not a live object's and
                // that the faulting address falls behind is the descriptor the shader read through.
                size_t shown = 0;
                const auto scan = [&](const char* name, const uint8_t* mapped, size_t size) {
                    for (size_t off = 0; mapped != nullptr && off + 16u <= size && shown < 16u; off += 8u)
                    {
                        uint64_t words[2];
                        std::memcpy(words, mapped + off, sizeof(words));
                        const uint64_t base = words[0] & kVaMask;
                        if (base == 0 || base > addr || addr - base >= (1ull << 32) ||
                            (words[1] != 0 && addr - base >= words[1] + 0x10000u))
                        {
                            continue;
                        }
                        // Only descriptors of buffers nobody owns: a live import's descriptor is not the culprit.
                        bool owned = false;
                        for (const auto& [guest, imp] : imports_)
                        {
                            const uint64_t start = imp.address & kVaMask;
                            owned = owned || (imp.address != 0 && base >= start && base < start + imp.size);
                        }
                        if (owned)
                        {
                            continue;
                        }
                        AME_LOG_ERROR("d3d12_xs", "    %s +0x%zX holds address 0x%llX range 0x%llX (fault is 0x%llX in)", name,
                                      off, static_cast<unsigned long long>(words[0]),
                                      static_cast<unsigned long long>(words[1]),
                                      static_cast<unsigned long long>(addr - base));
                        ++shown;
                    }
                };
                for (size_t i = 0; i < arenas_.size(); ++i)
                {
                    if (!arenas_[i]->data && !arenas_[i]->preprocess)
                    {
                        const std::string name = "descriptor arena " + std::to_string(i);
                        scan(name.c_str(), arenas_[i]->mapped, static_cast<size_t>(arenas_[i]->size));
                    }
                }
                if (fault_scan_source_)
                {
                    fault_scan_source_(scan);
                }
                if (shown == 0)
                {
                    AME_LOG_ERROR("d3d12_xs", "    no descriptor in the arenas or bindless pools has a foreign address before it");
                }
            }
        }
    }

    bool VkBackend::waitSubmitted(VkQueueState& queue, uint64_t timeout_ns)
    {
        return waitValue(queue, queue.last_submitted.load(std::memory_order_acquire), timeout_ns);
    }

    VkResult VkBackend::createShader(const VkShaderCreateInfoEXT& info, uint32_t dispatch_blocks, VkShaderEXT* out)
    {
        const VkResult r = compileShader(info, dispatch_blocks, out);
        if (r == VK_SUCCESS)
        {
            std::lock_guard lock(shader_sizes_mutex_);
            shader_sizes_.emplace(*out, info.codeSize);
            mem_stats::add(mem_stats::Category::vk_shaders, static_cast<int64_t>(info.codeSize));
        }
        return r;
    }

    void VkBackend::destroyShader(VkShaderEXT shader)
    {
        if (shader == VK_NULL_HANDLE)
        {
            return;
        }
        {
            std::lock_guard lock(shader_sizes_mutex_);
            if (auto it = shader_sizes_.find(shader); it != shader_sizes_.end())
            {
                mem_stats::sub(mem_stats::Category::vk_shaders, static_cast<int64_t>(it->second));
                shader_sizes_.erase(it);
            }
        }
        vkDestroyShaderEXT(device_, shader, nullptr);
    }

    const char* machineTierName(MachineTier tier) noexcept
    {
        switch (tier)
        {
        case MachineTier::low: return "low";
        case MachineTier::standard: return "standard";
        case MachineTier::high: return "high";
        case MachineTier::workstation: return "workstation";
        }
        return "standard";
    }

    MachineTier classifyMachineTier(uint64_t memory_bytes, uint32_t hardware_threads) noexcept
    {
        constexpr uint64_t kGiB = 1ull << 30;
        if (memory_bytes >= 80 * kGiB && hardware_threads >= 16)
        {
            return MachineTier::workstation;
        }
        if (memory_bytes >= 48 * kGiB && hardware_threads >= 12)
        {
            return MachineTier::high;
        }
        if (memory_bytes >= 20 * kGiB && hardware_threads >= 6)
        {
            return MachineTier::standard;
        }
        return MachineTier::low;
    }

    CompilePolicy chooseCompilePolicy(bool nvidia, uint64_t memory_bytes, uint32_t hardware_threads,
                                      std::optional<MachineTier> tier_override) noexcept
    {
        constexpr uint64_t kMiB = 1ull << 20;
        constexpr uint64_t kGiB = 1ull << 30;
        const uint32_t threads = std::max(1u, hardware_threads);
        const MachineTier tier = tier_override.value_or(classifyMachineTier(memory_bytes, threads));

        CompilePolicy p{};
        p.tier = tier;
        // The title itself keeps most of what it has resident, so compiles only get to grow the process to three
        // quarters of the memory limit (and never past the limit minus the headroom).
        p.private_limit = std::max(kCompilePrivateFloor,
                                   std::min(memory_bytes / 4 * 3, memory_bytes > kCompilePrivateHeadroom
                                                                      ? memory_bytes - kCompilePrivateHeadroom
                                                                      : 0));
        if (nvidia)
        {
            // Measured on Ada (driver 610): per-thread compute modules of 150K-340K words peak at 0.9-1.1 KiB/word
            // above the device, and the simt RaytracingResolve kernels (300K-370K words, NVIDIA form) at about
            // 1.3 KiB/word (bench-shaders --driver). A heap profile of a cold title start held 14 GiB of compiler
            // heap across 7 compiles while the 850K-word wave-emulated kernels were still admitted (about
            // 5.5 KiB/word); the word cap now refuses those, and at that estimate only three 300K-word compiles
            // ran at once. 2.5 KiB/word keeps headroom over the measured peaks. The word cap
            // (kNvidiaMaxCompileWords) applies on every tier.
            p.bytes_per_word = 2560;
            p.estimate_cap = ~uint64_t{0};
            p.max_words = kNvidiaMaxCompileWords;
            p.cache_min_words = kNvidiaCacheMinWords;
            switch (tier)
            {
            case MachineTier::low: p.budget = 3 * kGiB; break;
            case MachineTier::standard: p.budget = 6 * kGiB; break;
            case MachineTier::high: p.budget = 12 * kGiB; break;
            case MachineTier::workstation: p.budget = 24 * kGiB; break;
            }
        }
        else
        {
            // RADV/other: ~0.5 KiB/word levelling off around 768 MiB for 1-3M-word modules.
            p.bytes_per_word = 512;
            p.estimate_cap = 768 * kMiB;
            p.max_words = 0;
            p.cache_min_words = kRadvCacheMinWords;
            switch (tier)
            {
            case MachineTier::low: p.budget = 1536 * kMiB; break;
            case MachineTier::standard: p.budget = 2 * kGiB; break;
            case MachineTier::high: p.budget = 4 * kGiB; break;
            case MachineTier::workstation: p.budget = 8 * kGiB; break;
            }
        }
        switch (tier)
        {
        case MachineTier::low: p.max_jobs = std::clamp(threads / 2, 1u, 4u); break;
        case MachineTier::standard: p.max_jobs = std::clamp(threads * 3 / 4, 2u, 8u); break;
        case MachineTier::high: p.max_jobs = std::clamp(threads * 3 / 4, 4u, 16u); break;
        case MachineTier::workstation: p.max_jobs = std::clamp(threads * 3 / 4, 8u, 24u); break;
        }
        // Any single compile whose estimated heap is at least half the budget drains other compiles and runs solo.
        p.exclusive_bytes = p.budget / 2;
        return p;
    }

    VkResult VkBackend::compileShader(const VkShaderCreateInfoEXT& info, uint32_t dispatch_blocks, VkShaderEXT* out)
    {
        const uint64_t words = info.codeSize / sizeof(uint32_t);
        std::filesystem::path cached;
        if (!shader_cache_dir_.empty() && words >= compile_policy_.cache_min_words)
        {
            cached = shader_cache_dir_ / shaderCacheName(info);
            if (loadCachedShader(info, cached, out))
            {
                noteShaderBinaryCacheResult(true);
                return VK_SUCCESS;
            }
            noteShaderBinaryCacheResult(false);
        }
        if (words * dispatch_blocks > kMaxCompileCost)
        {
            AME_LOG_WARN("d3d12_xs", "shader with %u dispatched blocks and %llu SPIR-V words is too costly for the "
                                     "driver; not compiled",
                         dispatch_blocks, static_cast<unsigned long long>(words));
            *out = VK_NULL_HANDLE;
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        if (compile_policy_.max_words != 0 && words > compile_policy_.max_words)
        {
            AME_LOG_WARN("d3d12_xs", "shader with %llu SPIR-V words is too large for the %s compiler; not compiled",
                         static_cast<unsigned long long>(words), device_name_.c_str());
            *out = VK_NULL_HANDLE;
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        if (words < kCompileGateWords)
        {
            const VkResult r = vkCreateShadersEXT(device_, 1, &info, nullptr, out);
            if (r == VK_SUCCESS && !cached.empty())
            {
                storeCachedShader(*out, cached);
            }
            return r;
        }
        const uint64_t estimate = std::min(words * compile_policy_.bytes_per_word, compile_policy_.estimate_cap);
        const bool want_exclusive =
            compile_policy_.exclusive_bytes != 0 && estimate >= compile_policy_.exclusive_bytes;
        const auto queued = std::chrono::steady_clock::now();
        {
            // One compile always runs, whatever its estimate. Heavy shaders (estimate >= exclusive_bytes) drain other
            // gated compiles and run solo so concurrent large compiles cannot spike memory past the budget.
            // Urgent compiles (a draw or a recorded command list needs the shader) go first: while one waits, no
            // backlog compile is admitted, so the in-flight ones drain and the urgent one gets the budget. Without
            // this, a draw could wait behind minutes of PSO-creation backlog holding the budget.
            bool urgent = false;
            const auto admitted = [&] {
                if (!urgent && compile_urgent_waiting_ != 0)
                {
                    return false;
                }
                if (compile_exclusive_active_)
                {
                    return false;
                }
                if (want_exclusive)
                {
                    return compile_jobs_in_flight_ == 0;
                }
                if (compile_jobs_in_flight_ == 0)
                {
                    return true;
                }
                if (compile_policy_.max_jobs != 0 && compile_jobs_in_flight_ >= compile_policy_.max_jobs)
                {
                    return false;
                }
                if (compile_bytes_in_flight_ + estimate > compile_policy_.budget)
                {
                    return false;
                }
                return platform::vmPrivateResident() + estimate <= compile_policy_.private_limit;
            };
            std::unique_lock lock(compile_mutex_);
            const auto refreshUrgent = [&] {
                if (!urgent && t_compile_urgent != nullptr && t_compile_urgent->load(std::memory_order_relaxed))
                {
                    urgent = true;
                    ++compile_urgent_waiting_;
                }
            };
            refreshUrgent();
            while (!admitted())
            {
                // The flag may be raised while waiting (a draw starts waiting for this compile); the timeout bounds
                // how late that is noticed when nobody notifies.
                compile_cv_.wait_for(lock, std::chrono::milliseconds(100));
                refreshUrgent();
            }
            if (urgent)
            {
                --compile_urgent_waiting_;
            }
            compile_bytes_in_flight_ += estimate;
            ++compile_jobs_in_flight_;
            if (want_exclusive)
            {
                compile_exclusive_active_ = true;
            }
        }
        mem_stats::add(mem_stats::Category::vk_compiles, static_cast<int64_t>(estimate));
        const auto start = std::chrono::steady_clock::now();
        const VkResult r = vkCreateShadersEXT(device_, 1, &info, nullptr, out);
        mem_stats::sub(mem_stats::Category::vk_compiles, static_cast<int64_t>(estimate));
        AME_LOG_DEBUG("d3d12_xs",
                      "driver compile of %llu SPIR-V words (%u blocks%s) took %.0f ms after %.0f ms in admission",
                      static_cast<unsigned long long>(words), dispatch_blocks, want_exclusive ? ", solo" : "",
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(),
                      std::chrono::duration<double, std::milli>(start - queued).count());
        if (r == VK_SUCCESS && !cached.empty())
        {
            storeCachedShader(*out, cached);
        }
        // The driver frees its compiler heap, but the allocator keeps it in this thread's arena.
        platform::vmTrimHeap();
        {
            std::lock_guard lock(compile_mutex_);
            compile_bytes_in_flight_ -= estimate;
            --compile_jobs_in_flight_;
            if (want_exclusive)
            {
                compile_exclusive_active_ = false;
            }
        }
        compile_cv_.notify_all();
        return r;
    }

    std::string VkBackend::shaderCacheName(const VkShaderCreateInfoEXT& info) const
    {
        // In d3d12_xs the rest of the create info follows from the SPIR-V (the set layouts come from the same
        // translation); the layout sizes and the subgroup size are cheap to include anyway.
        auto key = [&](uint64_t h) {
            h = fnv1a(&info.stage, sizeof(info.stage), h);
            h = fnv1a(&info.nextStage, sizeof(info.nextStage), h);
            h = fnv1a(&info.flags, sizeof(info.flags), h);
            h = fnv1a(info.pPushConstantRanges, info.pushConstantRangeCount * sizeof(VkPushConstantRange), h);
            for (uint32_t i = 0; i < info.setLayoutCount; ++i)
            {
                VkDeviceSize size = 0;
                vkGetDescriptorSetLayoutSizeEXT(device_, info.pSetLayouts[i], &size);
                h = fnv1a(&size, sizeof(size), h);
            }
            for (const auto* ext = static_cast<const VkBaseInStructure*>(info.pNext); ext; ext = ext->pNext)
            {
                if (ext->sType == VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO)
                {
                    const uint32_t size =
                        reinterpret_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(ext)
                            ->requiredSubgroupSize;
                    h = fnv1a(&size, sizeof(size), h);
                }
            }
            return fnv1a(info.pCode, info.codeSize, h);
        };
        // Two differently seeded 64-bit hashes name the file.
        char name[48];
        std::snprintf(name, sizeof(name), "%016llx%016llx.bin",
                      static_cast<unsigned long long>(key(kFnv1aSeed)),
                      static_cast<unsigned long long>(key(0x84222325CBF29CE4ull)));
        return name;
    }

    bool VkBackend::loadCachedShader(const VkShaderCreateInfoEXT& info, const std::filesystem::path& path,
                                        VkShaderEXT* out)
    {
        const auto binary = readFile(path);
        if (!binary)
        {
            return false;
        }
        VkShaderCreateInfoEXT bin = info;
        bin.codeType = VK_SHADER_CODE_TYPE_BINARY_EXT;
        bin.codeSize = binary->size();
        bin.pCode = binary->data();
        const VkResult r = vkCreateShadersEXT(device_, 1, &bin, nullptr, out);
        if (r != VK_SUCCESS)
        {
            // VK_INCOMPATIBLE_SHADER_BINARY_EXT or a damaged file: compile from SPIR-V and replace it.
            AME_LOG_DEBUG("d3d12_xs", "shader binary cache: %s not usable (%d)", path.filename().string().c_str(), r);
            *out = VK_NULL_HANDLE;
            return false;
        }
        AME_LOG_DEBUG("d3d12_xs", "shader binary cache: loaded %s (%zu bytes)", path.filename().string().c_str(),
                      binary->size());
        return true;
    }

    void VkBackend::storeCachedShader(VkShaderEXT shader, const std::filesystem::path& path)
    {
        size_t size = 0;
        if (vkGetShaderBinaryDataEXT(device_, shader, &size, nullptr) != VK_SUCCESS || size == 0)
        {
            return;
        }
        std::vector<uint8_t> binary(size);
        if (vkGetShaderBinaryDataEXT(device_, shader, &size, binary.data()) != VK_SUCCESS)
        {
            return;
        }
        // A private temporary renamed over the file, so concurrent compiles (and processes) never read a partial file.
        writeFileAtomic(path, std::span<const uint8_t>(binary.data(), size), uniqueTempSuffix());
    }

    VkDescriptorArena* VkBackend::acquireArena(VkDeviceSize min_size, bool data)
    {
        std::lock_guard lock(arena_mutex_);
        for (auto it = free_arenas_.begin(); it != free_arenas_.end(); ++it)
        {
            if ((*it)->data == data && !(*it)->preprocess && (*it)->size >= min_size)
            {
                VkDescriptorArena* a = *it;
                free_arenas_.erase(it);
                a->used = 0;
                a->queue = nullptr;
                a->submitted = 0;
                if (descriptor_audit_)
                {
                    descriptor_audit_->regionReset(a->mapped, static_cast<size_t>(a->size),
                                                   data ? "data arena" : "descriptor arena");
                }
                return a;
            }
        }
        auto a = std::make_unique<VkDescriptorArena>();
        a->size = std::max(kArenaSize, min_size);
        a->data = data;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = a->size;
        // Data arenas also hold generated command streams and their sequence counts (indirect reads), take
        // query results (vkCmdCopyQueryPoolResults) for query_sum.comp, and the predicates
        // SetPredication converts for conditional rendering.
        bci.usage = (data ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                (conditional_rendering_ ? VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT : 0u)
                          : VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                                VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT) |
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        if (vkCreateBuffer(device_, &bci, nullptr, &a->buffer) != VK_SUCCESS)
        {
            return nullptr;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, a->buffer, &req);
        VkMemoryAllocateFlagsInfo flags{};
        flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocRequest alloc_req{};
        alloc_req.requirements = req;
        alloc_req.required_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        alloc_req.avoid_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        alloc_req.priority = memory_priority::kCritical;
        alloc_req.next = &flags;
        alloc_req.what = data ? "a data arena" : "a descriptor arena";
        a->memory = allocateMemory(alloc_req).memory;
        if (a->memory == VK_NULL_HANDLE)
        {
            vkDestroyBuffer(device_, a->buffer, nullptr);
            return nullptr;
        }
        vkBindBufferMemory(device_, a->buffer, a->memory, 0);
        void* mapped = nullptr;
        vkMapMemory(device_, a->memory, 0, VK_WHOLE_SIZE, 0, &mapped);
        a->mapped = static_cast<uint8_t*>(mapped);
        VkBufferDeviceAddressInfo bda{};
        bda.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bda.buffer = a->buffer;
        a->address = vkGetBufferDeviceAddress(device_, &bda);
        mem_stats::add(mem_stats::Category::vk_arenas, static_cast<int64_t>(a->size));
        if (descriptor_audit_)
        {
            descriptor_audit_->regionReset(a->mapped, static_cast<size_t>(a->size),
                                           data ? "data arena" : "descriptor arena");
        }
        arenas_.push_back(std::move(a));
        return arenas_.back().get();
    }

    VkDescriptorArena* VkBackend::acquirePreprocessArena(VkDeviceSize min_size, uint32_t memory_type_bits)
    {
        std::lock_guard lock(arena_mutex_);
        for (auto it = free_arenas_.begin(); it != free_arenas_.end(); ++it)
        {
            if ((*it)->preprocess && (*it)->size >= min_size)
            {
                VkDescriptorArena* a = *it;
                free_arenas_.erase(it);
                a->used = 0;
                return a;
            }
        }
        auto a = std::make_unique<VkDescriptorArena>();
        a->size = std::max(kArenaSize, min_size);
        a->preprocess = true;
        VkBufferUsageFlags2CreateInfoKHR usage2{};
        usage2.sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR;
        usage2.usage = VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT_KHR;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.pNext = &usage2;
        bci.size = a->size;
        if (vkCreateBuffer(device_, &bci, nullptr, &a->buffer) != VK_SUCCESS)
        {
            return nullptr;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, a->buffer, &req);
        req.memoryTypeBits &= memory_type_bits;
        VkMemoryAllocateFlagsInfo flags{};
        flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocRequest alloc_req{};
        alloc_req.requirements = req;
        alloc_req.preferred_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        alloc_req.priority = memory_priority::kCritical;
        alloc_req.next = &flags;
        alloc_req.what = "a preprocess arena";
        a->memory = req.memoryTypeBits != 0u ? allocateMemory(alloc_req).memory : VK_NULL_HANDLE;
        if (a->memory == VK_NULL_HANDLE)
        {
            vkDestroyBuffer(device_, a->buffer, nullptr);
            return nullptr;
        }
        vkBindBufferMemory(device_, a->buffer, a->memory, 0);
        VkBufferDeviceAddressInfo bda{};
        bda.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bda.buffer = a->buffer;
        a->address = vkGetBufferDeviceAddress(device_, &bda);
        mem_stats::add(mem_stats::Category::vk_arenas, static_cast<int64_t>(a->size));
        arenas_.push_back(std::move(a));
        return arenas_.back().get();
    }

    void VkBackend::releaseArena(VkDescriptorArena* arena)
    {
        if (arena)
        {
            std::lock_guard lock(arena_mutex_);
            free_arenas_.push_back(arena);
        }
    }

    std::shared_ptr<VkVirtualQueueMark> VkBackend::registerVirtualQueue()
    {
        auto vq = std::make_shared<VkVirtualQueueMark>();
        std::lock_guard lock(queue_mutex_);
        virtual_queues_.push_back(vq);
        return vq;
    }

    std::vector<uint64_t> VkBackend::queueMarks() const
    {
        std::vector<uint64_t> marks;
        for (const auto& q : queues_)
        {
            // `recording` first: submit() bumps last_submitted before clearing it. Every open command buffer becomes
            // a later submission, and cut() opens the next one before it submits the current one, so both can hold
            // descriptors written before this mark (an address table retired between them was destroyed while the
            // second still read it).
            const uint32_t recording = q->recording.load();
            marks.push_back(q->last_submitted.load() + recording);
        }
        std::lock_guard lock(queue_mutex_);
        for (const auto& vq : virtual_queues_)
        {
            marks.push_back(vq->enqueuedNow());
        }
        return marks;
    }

    void VkBackend::submittedMarks(std::vector<uint64_t>& marks) const
    {
        marks.clear();
        // The caller's host writes (an indirection word) before the loads below: a submission that starts after them
        // sees the writes.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        for (const auto& q : queues_)
        {
            // `submitting` first: submit() clears it after it sets last_submitted. A submission under way may
            // already run what the host wrote before it.
            const uint64_t submitting = q->submitting.load();
            marks.push_back(std::max(submitting, q->last_submitted.load()));
        }
    }

    uint64_t VkBackend::workCounter() const
    {
        uint64_t sum = 0;
        for (const auto& q : queues_)
        {
            uint64_t done = 0;
            vkGetSemaphoreCounterValue(device_, q->progress, &done);
            sum += done + q->last_submitted.load(std::memory_order_relaxed);
        }
        return sum;
    }

    bool VkBackend::anyRecording() const noexcept
    {
        for (const auto& q : queues_)
        {
            if (q->recording.load(std::memory_order_relaxed) != 0)
            {
                return true;
            }
        }
        return false;
    }

    bool VkBackend::marksPassed(const std::vector<uint64_t>& marks) const
    {
        for (size_t i = 0; i < queues_.size() && i < marks.size(); ++i)
        {
            uint64_t done = 0;
            vkGetSemaphoreCounterValue(device_, queues_[i]->progress, &done);
            if (done < marks[i])
            {
                return false;
            }
        }
        if (marks.size() > queues_.size())
        {
            std::lock_guard lock(queue_mutex_);
            for (size_t j = 0; j < virtual_queues_.size() && queues_.size() + j < marks.size(); ++j)
            {
                if (virtual_queues_[j]->completedNow() < marks[queues_.size() + j])
                {
                    return false;
                }
            }
        }
        return true;
    }

    VkSemaphore VkBackend::createTimeline(uint64_t initial)
    {
        VkSemaphoreTypeCreateInfo tci{};
        tci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        tci.initialValue = initial;
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &tci;
        VkSemaphore sem = VK_NULL_HANDLE;
        vkCreateSemaphore(device_, &sci, nullptr, &sem);
        return sem;
    }

    VkCommandBuffer VkBackend::beginCommands(VkQueueState& queue)
    {
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = queue.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        if (vkAllocateCommandBuffers(device_, &ai, &cmd) != VK_SUCCESS)
        {
            return VK_NULL_HANDLE;
        }
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        ++queue.recording;
        if (descriptor_audit_)
        {
            // The handle may be one freed before.
            descriptor_audit_->commandsReset(cmd);
        }
        return cmd;
    }

    void VkBackend::freeCommands(VkQueueState& queue, VkCommandBuffer cmd)
    {
        vkFreeCommandBuffers(device_, queue.pool, 1, &cmd);
    }

    void VkBackend::discardCommands(VkQueueState& queue, VkCommandBuffer cmd)
    {
        if (cmd != VK_NULL_HANDLE)
        {
            if (descriptor_audit_)
            {
                descriptor_audit_->commandsReset(cmd);
            }
            vkFreeCommandBuffers(device_, queue.pool, 1, &cmd);
            --queue.recording;
        }
    }

    uint64_t VkBackend::submit(VkQueueState& queue, std::span<const VkCommandBuffer> cmds,
                                std::span<const std::pair<VkSemaphore, uint64_t>> waits,
                                std::span<const std::pair<VkSemaphore, uint64_t>> signals,
                                std::function<void()> on_retire)
    {
        collect(queue);
        std::vector<VkSemaphoreSubmitInfo> wait_infos;
        for (const auto& [sem, value] : waits)
        {
            VkSemaphoreSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
            si.semaphore = sem;
            si.value = value;
            si.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            wait_infos.push_back(si);
        }
        // Published only once submitted: other threads wait on last_submitted (PresentX, the memory waiter), and a
        // wait on a value whose signal is not submitted yet is invalid before a present.
        const uint64_t value = queue.last_submitted.load() + 1;
        std::vector<VkSemaphoreSubmitInfo> signal_infos;
        VkSemaphoreSubmitInfo own{};
        own.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        own.semaphore = queue.progress;
        own.value = value;
        own.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        signal_infos.push_back(own);
        for (const auto& [sem, v] : signals)
        {
            VkSemaphoreSubmitInfo si = own;
            si.semaphore = sem;
            si.value = v;
            signal_infos.push_back(si);
        }
        std::vector<VkCommandBufferSubmitInfo> cmd_infos;
        for (VkCommandBuffer c : cmds)
        {
            VkCommandBufferSubmitInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
            ci.commandBuffer = c;
            cmd_infos.push_back(ci);
        }
        VkSubmitInfo2 si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        si.waitSemaphoreInfoCount = static_cast<uint32_t>(wait_infos.size());
        si.pWaitSemaphoreInfos = wait_infos.data();
        si.commandBufferInfoCount = static_cast<uint32_t>(cmd_infos.size());
        si.pCommandBufferInfos = cmd_infos.data();
        si.signalSemaphoreInfoCount = static_cast<uint32_t>(signal_infos.size());
        si.pSignalSemaphoreInfos = signal_infos.data();
        const auto submitted = static_cast<uint32_t>(cmds.size());
        const bool profiled = gpuProfileEnabled();
        GpuProfileSubmit profile{.queue = queue.index, .waits = static_cast<uint32_t>(waits.size())};
        if (profiled)
        {
            for (const auto& [sem, v] : waits)
            {
                uint64_t reached = 0;
                if (v == 0)
                {
                    ++profile.binary_waits;
                }
                else if (vkGetSemaphoreCounterValue(device_, sem, &reached) == VK_SUCCESS && reached < v)
                {
                    ++profile.unreached_waits;
                }
            }
            uint64_t done = 0;
            vkGetSemaphoreCounterValue(device_, queue.progress, &done);
            profile.in_flight = value - 1 > done ? value - 1 - done : 0;
            gpuProfileSubmitBegin(profile);
        }
        const auto submit_start = std::chrono::steady_clock::now();
        VkResult r = VK_SUCCESS;
        queue.submitting.store(value);
        {
            AME_NVTX_RANGE("vkQueueSubmit2");
            r = vkQueueSubmit2(queue.queue, 1, &si, VK_NULL_HANDLE);
        }
        if (profiled)
        {
            gpuProfileAddSubmit(std::chrono::steady_clock::now() - submit_start, profile);
        }
        if (r != VK_SUCCESS)
        {
            // A failed submit never signals progress or attached semaphores; mark the device lost so waits do not
            // hang forever, drop `recording`, and release unsubmitted resources immediately (Q2).
            noteDeviceLost(r, "vkQueueSubmit2");
            queue.submitting.store(0);
            if (descriptor_audit_)
            {
                descriptor_audit_->commandsSubmitted(cmds, queue.index, 0);
            }
            const uint32_t prev = queue.recording.load();
            queue.recording.store(prev > submitted ? prev - submitted : 0);
            if (on_retire)
            {
                on_retire();
            }
            return 0;
        }
        // `recording` after last_submitted: queueMarks reads them in the other order. Subtract only the submitted
        // command buffers so an already-opened next buffer (cut()) never drops `recording` to 0.
        queue.last_submitted.store(value);
        queue.submitting.store(0);
        if (descriptor_audit_)
        {
            descriptor_audit_->commandsSubmitted(cmds, queue.index, value);
        }
        const uint32_t prev = queue.recording.load();
        queue.recording.store(prev > submitted ? prev - submitted : 0);
        if (on_retire)
        {
            queue.retire.emplace_back(value, std::move(on_retire));
        }
        return value;
    }

    void VkBackend::retireAfterQueues(std::function<void()> destroy)
    {
        if (!destroy)
        {
            return;
        }
        reapDeferred();
        std::vector<uint64_t> marks = queueMarks();
        if (marksPassed(marks))
        {
            destroy();
            return;
        }
        std::lock_guard lock(deferred_mutex_);
        deferred_.push_back({std::move(marks), std::move(destroy)});
    }

    void VkBackend::reapDeferred()
    {
        std::vector<std::function<void()>> ready;
        {
            std::lock_guard lock(deferred_mutex_);
            if (deferred_.empty())
            {
                return;
            }
            std::erase_if(deferred_, [&](DeferredDestroy& d) {
                if (!marksPassed(d.marks))
                {
                    return false;
                }
                if (d.destroy)
                {
                    ready.push_back(std::move(d.destroy));
                }
                return true;
            });
        }
        for (auto& fn : ready)
        {
            fn();
        }
    }

    std::vector<std::pair<VkSemaphore, uint64_t>> VkBackend::pendingQueueNextValues() const
    {
        std::vector<std::pair<VkSemaphore, uint64_t>> out;
        if (deviceLost())
        {
            return out;
        }
        for (const auto& q : queues_)
        {
            const uint64_t submitted = q->last_submitted.load(std::memory_order_acquire);
            if (submitted == 0)
            {
                continue;
            }
            uint64_t done = 0;
            if (vkGetSemaphoreCounterValue(device_, q->progress, &done) == VK_SUCCESS && done < submitted)
            {
                out.emplace_back(q->progress, done + 1);
            }
        }
        return out;
    }

    void VkBackend::reapCompletedQueues()
    {
        reapDeferred();
        for (auto& q : queues_)
        {
            std::unique_lock lock(q->submit_mutex, std::try_to_lock);
            if (lock.owns_lock() && !q->retire.empty())
            {
                collect(*q);
            }
        }
    }

    void VkBackend::collect(VkQueueState& queue)
    {
        reapDeferred();
        if (queue.retire.empty())
        {
            return;
        }
        uint64_t done = 0;
        if (vkGetSemaphoreCounterValue(device_, queue.progress, &done) == VK_SUCCESS)
        {
            queue.completed_seen.store(done, std::memory_order_relaxed);
        }
        auto it = queue.retire.begin();
        for (; it != queue.retire.end() && it->first <= done; ++it)
        {
            it->second();
        }
        queue.retire.erase(queue.retire.begin(), it);
    }

    void VkBackend::waitIdle()
    {
        vkDeviceWaitIdle(device_);
    }
} // namespace ame::xbox::d3d12
