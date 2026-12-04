#include "rdna2_oracle/vk_runner.hpp"

#include "common/text.hpp"
#include "shader/resource_tracker.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <sstream>
#include <utility>

namespace ame::rdna2_oracle
{
    namespace
    {
        constexpr uint32_t kPushConstantBytes = 8u * sizeof(uint32_t);

        void setError(std::string* error, const std::string& msg)
        {
            if (error != nullptr)
            {
                *error = msg;
            }
        }

        std::string formatVkError(const char* prefix, VkResult res)
        {
            std::ostringstream oss;
            oss << prefix << " (VkResult=" << static_cast<int32_t>(res) << ")";
            return oss.str();
        }

        std::optional<uint32_t> findComputeQueueFamily(VkPhysicalDevice phys)
        {
            uint32_t count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, nullptr);
            std::vector<VkQueueFamilyProperties> families(count);
            vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, families.data());

            // Prefer a dedicated compute queue if present, otherwise first compute-capable queue.
            std::optional<uint32_t> fallback;
            for (uint32_t i = 0; i < count; ++i)
            {
                if (families[i].queueCount == 0)
                {
                    continue;
                }
                const bool has_compute = (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
                const bool has_graphics = (families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
                if (has_compute && !has_graphics)
                {
                    return i;
                }
                if (has_compute && !fallback.has_value())
                {
                    fallback = i;
                }
            }
            return fallback;
        }

        std::optional<uint32_t> findMemoryType(VkPhysicalDevice phys,
                                                 uint32_t type_filter,
                                                 VkMemoryPropertyFlags required_flags)
        {
            VkPhysicalDeviceMemoryProperties mem_props{};
            vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
            for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i)
            {
                if ((type_filter & (1u << i)) != 0u &&
                    (mem_props.memoryTypes[i].propertyFlags & required_flags) == required_flags)
                {
                    return i;
                }
            }
            return std::nullopt;
        }

        struct HostBuffer
        {
            VkDevice device{VK_NULL_HANDLE};
            VkBuffer buffer{VK_NULL_HANDLE};
            VkDeviceMemory memory{VK_NULL_HANDLE};
            VkDeviceSize size{0};
            VkDeviceAddress address{0};

            ~HostBuffer()
            {
                reset();
            }

            void reset() noexcept
            {
                if (buffer != VK_NULL_HANDLE)
                {
                    vkDestroyBuffer(device, buffer, nullptr);
                    buffer = VK_NULL_HANDLE;
                }
                if (memory != VK_NULL_HANDLE)
                {
                    vkFreeMemory(device, memory, nullptr);
                    memory = VK_NULL_HANDLE;
                }
                size = 0;
                address = 0;
            }

            bool create(VkPhysicalDevice phys, VkDevice dev, VkDeviceSize min_bytes, std::string* error,
                        bool device_address = false)
            {
                reset();
                device = dev;
                size = std::max<VkDeviceSize>(min_bytes, 256u);

                VkBufferCreateInfo buf_info{};
                buf_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
                buf_info.size = size;
                buf_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                 (device_address ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u);
                buf_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

                VkResult res = vkCreateBuffer(device, &buf_info, nullptr, &buffer);
                if (res != VK_SUCCESS)
                {
                    setError(error, formatVkError("vkCreateBuffer failed", res));
                    reset();
                    return false;
                }

                VkMemoryRequirements mem_reqs{};
                vkGetBufferMemoryRequirements(device, buffer, &mem_reqs);

                const auto mem_type = findMemoryType(
                    phys, mem_reqs.memoryTypeBits,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                if (!mem_type.has_value())
                {
                    setError(error, "Failed to find HOST_VISIBLE|HOST_COHERENT Vulkan memory type");
                    reset();
                    return false;
                }

                VkMemoryAllocateFlagsInfo alloc_flags{};
                alloc_flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
                alloc_flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
                VkMemoryAllocateInfo alloc_info{};
                alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                alloc_info.pNext = device_address ? &alloc_flags : nullptr;
                alloc_info.allocationSize = mem_reqs.size;
                alloc_info.memoryTypeIndex = *mem_type;

                res = vkAllocateMemory(device, &alloc_info, nullptr, &memory);
                if (res != VK_SUCCESS)
                {
                    setError(error, formatVkError("vkAllocateMemory failed", res));
                    reset();
                    return false;
                }

                res = vkBindBufferMemory(device, buffer, memory, 0);
                if (res != VK_SUCCESS)
                {
                    setError(error, formatVkError("vkBindBufferMemory failed", res));
                    reset();
                    return false;
                }
                if (device_address)
                {
                    VkBufferDeviceAddressInfo bda{};
                    bda.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
                    bda.buffer = buffer;
                    address = vkGetBufferDeviceAddress(device, &bda);
                }

                return true;
            }

            bool writeZeroAndCopy(const void* data, size_t bytes, std::string* error)
            {
                void* mapped = nullptr;
                VkResult res = vkMapMemory(device, memory, 0, size, 0, &mapped);
                if (res != VK_SUCCESS)
                {
                    setError(error, formatVkError("vkMapMemory(write) failed", res));
                    return false;
                }
                std::memset(mapped, 0, static_cast<size_t>(size));
                if (data != nullptr && bytes > 0)
                {
                    std::memcpy(mapped, data, std::min<size_t>(bytes, static_cast<size_t>(size)));
                }
                vkUnmapMemory(device, memory);
                return true;
            }

            bool readInto(void* dst, size_t bytes, std::string* error)
            {
                void* mapped = nullptr;
                VkResult res = vkMapMemory(device, memory, 0, size, 0, &mapped);
                if (res != VK_SUCCESS)
                {
                    setError(error, formatVkError("vkMapMemory(read) failed", res));
                    return false;
                }
                if (dst != nullptr && bytes > 0)
                {
                    std::memcpy(dst, mapped, std::min<size_t>(bytes, static_cast<size_t>(size)));
                }
                vkUnmapMemory(device, memory);
                return true;
            }
        };
    } // namespace

    VkComputeRunner::~VkComputeRunner()
    {
        destroy();
    }

    VkComputeRunner::VkComputeRunner(VkComputeRunner&& other) noexcept
        : instance_(std::exchange(other.instance_, VK_NULL_HANDLE)),
          physical_device_(std::exchange(other.physical_device_, VK_NULL_HANDLE)),
          device_(std::exchange(other.device_, VK_NULL_HANDLE)),
          compute_queue_(std::exchange(other.compute_queue_, VK_NULL_HANDLE)),
          compute_queue_family_(std::exchange(other.compute_queue_family_, 0u)),
          command_pool_(std::exchange(other.command_pool_, VK_NULL_HANDLE)),
          desc_set_layout_(std::exchange(other.desc_set_layout_, VK_NULL_HANDLE)),
          pipeline_layout_(std::exchange(other.pipeline_layout_, VK_NULL_HANDLE)),
          pfn_create_shaders_ext_(std::exchange(other.pfn_create_shaders_ext_, nullptr)),
          pfn_cmd_bind_shaders_ext_(std::exchange(other.pfn_cmd_bind_shaders_ext_, nullptr)),
          pfn_destroy_shader_ext_(std::exchange(other.pfn_destroy_shader_ext_, nullptr)),
          info_(std::move(other.info_))
    {
    }

    VkComputeRunner& VkComputeRunner::operator=(VkComputeRunner&& other) noexcept
    {
        if (this != &other)
        {
            destroy();
            instance_ = std::exchange(other.instance_, VK_NULL_HANDLE);
            physical_device_ = std::exchange(other.physical_device_, VK_NULL_HANDLE);
            device_ = std::exchange(other.device_, VK_NULL_HANDLE);
            compute_queue_ = std::exchange(other.compute_queue_, VK_NULL_HANDLE);
            compute_queue_family_ = std::exchange(other.compute_queue_family_, 0u);
            command_pool_ = std::exchange(other.command_pool_, VK_NULL_HANDLE);
            desc_set_layout_ = std::exchange(other.desc_set_layout_, VK_NULL_HANDLE);
            pipeline_layout_ = std::exchange(other.pipeline_layout_, VK_NULL_HANDLE);
            pfn_create_shaders_ext_ = std::exchange(other.pfn_create_shaders_ext_, nullptr);
            pfn_cmd_bind_shaders_ext_ = std::exchange(other.pfn_cmd_bind_shaders_ext_, nullptr);
            pfn_destroy_shader_ext_ = std::exchange(other.pfn_destroy_shader_ext_, nullptr);
            info_ = std::move(other.info_);
        }
        return *this;
    }

    void VkComputeRunner::destroy() noexcept
    {
        pfn_create_shaders_ext_ = nullptr;
        pfn_cmd_bind_shaders_ext_ = nullptr;
        pfn_destroy_shader_ext_ = nullptr;
        if (device_ != VK_NULL_HANDLE)
        {
            vkDeviceWaitIdle(device_);
            if (pipeline_layout_ != VK_NULL_HANDLE)
            {
                vkDestroyPipelineLayout(device_, pipeline_layout_, nullptr);
                pipeline_layout_ = VK_NULL_HANDLE;
            }
            if (desc_set_layout_ != VK_NULL_HANDLE)
            {
                vkDestroyDescriptorSetLayout(device_, desc_set_layout_, nullptr);
                desc_set_layout_ = VK_NULL_HANDLE;
            }
            if (command_pool_ != VK_NULL_HANDLE)
            {
                vkDestroyCommandPool(device_, command_pool_, nullptr);
                command_pool_ = VK_NULL_HANDLE;
            }
            vkDestroyDevice(device_, nullptr);
            device_ = VK_NULL_HANDLE;
        }
        compute_queue_ = VK_NULL_HANDLE;
        physical_device_ = VK_NULL_HANDLE;
        if (instance_ != VK_NULL_HANDLE)
        {
            vkDestroyInstance(instance_, nullptr);
            instance_ = VK_NULL_HANDLE;
        }
    }

    std::optional<VkComputeRunner> VkComputeRunner::create(std::string_view preferred_device_substr,
                                                               std::string* error)
    {
        VkComputeRunner runner;

        uint32_t instance_api_version = VK_API_VERSION_1_2;
        uint32_t supported_version = 0;
        if (vkEnumerateInstanceVersion(&supported_version) == VK_SUCCESS && supported_version >= VK_API_VERSION_1_2)
        {
            instance_api_version = std::min<uint32_t>(supported_version, VK_API_VERSION_1_3);
        }

        VkApplicationInfo app_info{};
        app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app_info.pApplicationName = "ame_rdna2_oracle";
        app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
        app_info.pEngineName = "ame";
        app_info.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        app_info.apiVersion = instance_api_version;

        VkInstanceCreateInfo inst_info{};
        inst_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        inst_info.pApplicationInfo = &app_info;

        VkResult res = vkCreateInstance(&inst_info, nullptr, &runner.instance_);
        if (res != VK_SUCCESS)
        {
            setError(error, formatVkError("vkCreateInstance failed", res));
            return std::nullopt;
        }

        uint32_t phys_count = 0;
        res = vkEnumeratePhysicalDevices(runner.instance_, &phys_count, nullptr);
        if (res != VK_SUCCESS || phys_count == 0)
        {
            setError(error, "No Vulkan physical devices available");
            return std::nullopt;
        }
        std::vector<VkPhysicalDevice> phys_devices(phys_count);
        res = vkEnumeratePhysicalDevices(runner.instance_, &phys_count, phys_devices.data());
        if (res != VK_SUCCESS)
        {
            setError(error, formatVkError("vkEnumeratePhysicalDevices failed", res));
            return std::nullopt;
        }

        int best_score = std::numeric_limits<int>::min();
        VkPhysicalDevice chosen_phys = VK_NULL_HANDLE;
        uint32_t chosen_qfam = 0;
        VkPhysicalDeviceProperties chosen_props{};

        for (VkPhysicalDevice phys : phys_devices)
        {
            const auto qfam = findComputeQueueFamily(phys);
            if (!qfam.has_value())
            {
                continue;
            }
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(phys, &props);

            int score = 0;
            if (!preferred_device_substr.empty() && containsIcase(props.deviceName, preferred_device_substr))
            {
                score += 10000;
            }
            if (props.vendorID == 0x1002u) // AMD / RADV
            {
                score += 500;
            }
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
            {
                score += 200;
            }
            else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
            {
                score += 100;
            }
            else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU)
            {
                score += 10;
            }
            if (props.apiVersion >= VK_API_VERSION_1_2)
            {
                score += 50;
            }

            if (score > best_score)
            {
                best_score = score;
                chosen_phys = phys;
                chosen_qfam = *qfam;
                chosen_props = props;
            }
        }

        if (chosen_phys == VK_NULL_HANDLE)
        {
            setError(error, "No compute-capable Vulkan physical device found");
            return std::nullopt;
        }

        runner.physical_device_ = chosen_phys;
        runner.compute_queue_family_ = chosen_qfam;
        runner.info_.device_name = chosen_props.deviceName;
        runner.info_.vendor_id = chosen_props.vendorID;
        runner.info_.api_version = chosen_props.apiVersion;
        if (chosen_props.apiVersion >= VK_API_VERSION_1_3)
        {
            VkPhysicalDeviceSubgroupSizeControlProperties sg_props{};
            sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
            VkPhysicalDeviceProperties2 props2{};
            props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            props2.pNext = &sg_props;
            vkGetPhysicalDeviceProperties2(chosen_phys, &props2);
            runner.info_.min_subgroup_size = sg_props.minSubgroupSize;
            runner.info_.max_subgroup_size = sg_props.maxSubgroupSize;
        }

        // Enumerate supported device extensions.
        uint32_t ext_count = 0;
        vkEnumerateDeviceExtensionProperties(chosen_phys, nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> available_exts(ext_count);
        if (ext_count > 0)
        {
            vkEnumerateDeviceExtensionProperties(chosen_phys, nullptr, &ext_count, available_exts.data());
        }
        auto has_ext = [&](const char* name) {
            return std::any_of(available_exts.begin(), available_exts.end(),
                               [&](const VkExtensionProperties& prop) {
                                   return std::strcmp(prop.extensionName, name) == 0;
                               });
        };

        const bool has_shader_object_ext = has_ext(VK_EXT_SHADER_OBJECT_EXTENSION_NAME);
        const bool has_fp16_int8_ext = has_ext(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
        const bool has_subgroup_size_ext = has_ext(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        const bool has_dynamic_rendering_ext = has_ext(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
        const bool has_int_dot_ext = has_ext(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
        const bool int_dot_queryable = has_int_dot_ext || chosen_props.apiVersion >= VK_API_VERSION_1_3;
        const bool has_atomic_float2_ext =
            has_ext(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME) && has_ext(VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME);
        const bool core12 = chosen_props.apiVersion >= VK_API_VERSION_1_2;
        const bool has_max_reconvergence_ext = has_ext(VK_KHR_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_EXTENSION_NAME) &&
                                               has_ext(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME);

        // Query Vulkan 1.1+ features via VkPhysicalDeviceFeatures2 pNext chain.
        VkPhysicalDeviceFeatures2 queried_features2{};
        queried_features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;

        VkPhysicalDeviceShaderObjectFeaturesEXT queried_shader_obj{};
        queried_shader_obj.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT;

        VkPhysicalDeviceShaderFloat16Int8Features queried_fp16_int8{};
        queried_fp16_int8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;

        VkPhysicalDeviceSubgroupSizeControlFeatures queried_subgroup_ctrl{};
        queried_subgroup_ctrl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;

        VkPhysicalDeviceShaderIntegerDotProductFeatures queried_int_dot{};
        queried_int_dot.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;

        VkPhysicalDeviceBufferDeviceAddressFeatures queried_bda{};
        queried_bda.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;

        VkPhysicalDeviceShaderAtomicInt64Features queried_atomic64{};
        queried_atomic64.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES;

        VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT queried_atomic_float2{};
        queried_atomic_float2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT;

        VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR queried_max_reconvergence{};
        queried_max_reconvergence.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;

        void** query_tail = &queried_features2.pNext;
        if (core12)
        {
            *query_tail = &queried_bda;
            queried_bda.pNext = &queried_atomic64;
            query_tail = &queried_atomic64.pNext;
        }
        if (has_atomic_float2_ext)
        {
            *query_tail = &queried_atomic_float2;
            query_tail = &queried_atomic_float2.pNext;
        }
        if (int_dot_queryable)
        {
            *query_tail = &queried_int_dot;
            query_tail = &queried_int_dot.pNext;
        }
        if (has_shader_object_ext)
        {
            *query_tail = &queried_shader_obj;
            query_tail = &queried_shader_obj.pNext;
        }
        if (has_fp16_int8_ext || chosen_props.apiVersion >= VK_API_VERSION_1_2)
        {
            *query_tail = &queried_fp16_int8;
            query_tail = &queried_fp16_int8.pNext;
        }
        if (has_subgroup_size_ext || chosen_props.apiVersion >= VK_API_VERSION_1_3)
        {
            *query_tail = &queried_subgroup_ctrl;
            query_tail = &queried_subgroup_ctrl.pNext;
        }
        if (has_max_reconvergence_ext)
        {
            *query_tail = &queried_max_reconvergence;
            query_tail = &queried_max_reconvergence.pNext;
        }

        vkGetPhysicalDeviceFeatures2(chosen_phys, &queried_features2);

        // Build enabled device extension list and pNext feature chain.
        std::vector<const char*> enabled_extensions;

        VkPhysicalDeviceFeatures2 enable_features2{};
        enable_features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        enable_features2.features.shaderInt64 = queried_features2.features.shaderInt64;
        enable_features2.features.shaderInt16 = queried_features2.features.shaderInt16;
        enable_features2.features.shaderFloat64 = queried_features2.features.shaderFloat64;

        VkPhysicalDeviceShaderObjectFeaturesEXT enable_shader_obj{};
        enable_shader_obj.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT;

        VkPhysicalDeviceShaderFloat16Int8Features enable_fp16_int8{};
        enable_fp16_int8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;

        VkPhysicalDeviceSubgroupSizeControlFeatures enable_subgroup_ctrl{};
        enable_subgroup_ctrl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;

        VkPhysicalDeviceShaderIntegerDotProductFeatures enable_int_dot{};
        enable_int_dot.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;

        VkPhysicalDeviceBufferDeviceAddressFeatures enable_bda{};
        enable_bda.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;

        VkPhysicalDeviceShaderAtomicInt64Features enable_atomic64{};
        enable_atomic64.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES;

        VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT enable_atomic_float2{};
        enable_atomic_float2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT;

        VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR enable_max_reconvergence{};
        enable_max_reconvergence.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;

        void** enable_tail = &enable_features2.pNext;

        // Raw global addresses (PhysicalStorageBuffer64) and 64-bit / float min-max atomics.
        if (core12 && queried_bda.bufferDeviceAddress == VK_TRUE)
        {
            enable_bda.bufferDeviceAddress = VK_TRUE;
            *enable_tail = &enable_bda;
            enable_tail = &enable_bda.pNext;
            runner.info_.buffer_device_address = true;
        }
        if (core12 && queried_atomic64.shaderBufferInt64Atomics == VK_TRUE)
        {
            enable_atomic64.shaderBufferInt64Atomics = VK_TRUE;
            *enable_tail = &enable_atomic64;
            enable_tail = &enable_atomic64.pNext;
        }
        if (has_atomic_float2_ext && (queried_atomic_float2.shaderBufferFloat32AtomicMinMax == VK_TRUE ||
                                      queried_atomic_float2.shaderBufferFloat64AtomicMinMax == VK_TRUE))
        {
            // VK_EXT_shader_atomic_float2 requires VK_EXT_shader_atomic_float.
            enabled_extensions.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
            enabled_extensions.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME);
            enable_atomic_float2.shaderBufferFloat32AtomicMinMax = queried_atomic_float2.shaderBufferFloat32AtomicMinMax;
            enable_atomic_float2.shaderBufferFloat64AtomicMinMax = queried_atomic_float2.shaderBufferFloat64AtomicMinMax;
            *enable_tail = &enable_atomic_float2;
            enable_tail = &enable_atomic_float2.pNext;
            runner.info_.atomic_float32_min_max = enable_atomic_float2.shaderBufferFloat32AtomicMinMax == VK_TRUE;
            runner.info_.atomic_float64_min_max = enable_atomic_float2.shaderBufferFloat64AtomicMinMax == VK_TRUE;
        }

        // Translated v_dot4_* use OpSDot/OpUDot (CompileOptions::integer_dot_product).
        if (int_dot_queryable && queried_int_dot.shaderIntegerDotProduct == VK_TRUE)
        {
            if (chosen_props.apiVersion < VK_API_VERSION_1_3)
            {
                enabled_extensions.push_back(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
            }
            enable_int_dot.shaderIntegerDotProduct = VK_TRUE;
            *enable_tail = &enable_int_dot;
            enable_tail = &enable_int_dot.pNext;
        }

        bool shader_object_requested = false;
        if (has_shader_object_ext && queried_shader_obj.shaderObject == VK_TRUE)
        {
            // VK_EXT_shader_object depends on VK_KHR_dynamic_rendering on Vulkan < 1.3.
            const bool dyn_render_ok =
                (chosen_props.apiVersion >= VK_API_VERSION_1_3) || has_dynamic_rendering_ext;
            if (dyn_render_ok)
            {
                if (chosen_props.apiVersion < VK_API_VERSION_1_3 && has_dynamic_rendering_ext)
                {
                    enabled_extensions.push_back(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
                }
                enabled_extensions.push_back(VK_EXT_SHADER_OBJECT_EXTENSION_NAME);
                enable_shader_obj.shaderObject = VK_TRUE;
                *enable_tail = &enable_shader_obj;
                enable_tail = &enable_shader_obj.pNext;
                shader_object_requested = true;
            }
        }

        if (has_fp16_int8_ext || chosen_props.apiVersion >= VK_API_VERSION_1_2)
        {
            if (has_fp16_int8_ext)
            {
                enabled_extensions.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
            }
            if (queried_fp16_int8.shaderFloat16 == VK_TRUE || queried_fp16_int8.shaderInt8 == VK_TRUE)
            {
                enable_fp16_int8.shaderFloat16 = queried_fp16_int8.shaderFloat16;
                enable_fp16_int8.shaderInt8 = queried_fp16_int8.shaderInt8;
                *enable_tail = &enable_fp16_int8;
                enable_tail = &enable_fp16_int8.pNext;
                runner.info_.shader_float16_active = (enable_fp16_int8.shaderFloat16 == VK_TRUE);
                runner.info_.shader_int8_active = (enable_fp16_int8.shaderInt8 == VK_TRUE);
            }
        }

        if (has_subgroup_size_ext || chosen_props.apiVersion >= VK_API_VERSION_1_3)
        {
            if (has_subgroup_size_ext)
            {
                enabled_extensions.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
            }
            if (queried_subgroup_ctrl.subgroupSizeControl == VK_TRUE ||
                queried_subgroup_ctrl.computeFullSubgroups == VK_TRUE)
            {
                enable_subgroup_ctrl.subgroupSizeControl = queried_subgroup_ctrl.subgroupSizeControl;
                enable_subgroup_ctrl.computeFullSubgroups = queried_subgroup_ctrl.computeFullSubgroups;
                *enable_tail = &enable_subgroup_ctrl;
                enable_tail = &enable_subgroup_ctrl.pNext;
                runner.info_.subgroup_size_control_active = (enable_subgroup_ctrl.subgroupSizeControl == VK_TRUE);
                runner.info_.compute_full_subgroups = (enable_subgroup_ctrl.computeFullSubgroups == VK_TRUE);
            }
        }

        // Lanes as invocations with subgroup operations over the active ones (TargetFeatures::maximal_reconvergence).
        if (has_max_reconvergence_ext && queried_max_reconvergence.shaderMaximalReconvergence == VK_TRUE)
        {
            enabled_extensions.push_back(VK_KHR_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_EXTENSION_NAME);
            enabled_extensions.push_back(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME);
            enable_max_reconvergence.shaderMaximalReconvergence = VK_TRUE;
            *enable_tail = &enable_max_reconvergence;
            enable_tail = &enable_max_reconvergence.pNext;
            runner.info_.maximal_reconvergence = true;
        }

        const float queue_priority = 1.0f;
        VkDeviceQueueCreateInfo queue_info{};
        queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queue_info.queueFamilyIndex = chosen_qfam;
        queue_info.queueCount = 1u;
        queue_info.pQueuePriorities = &queue_priority;

        VkDeviceCreateInfo dev_info{};
        dev_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dev_info.pNext = &enable_features2;
        dev_info.queueCreateInfoCount = 1u;
        dev_info.pQueueCreateInfos = &queue_info;
        dev_info.enabledExtensionCount = static_cast<uint32_t>(enabled_extensions.size());
        dev_info.ppEnabledExtensionNames = enabled_extensions.empty() ? nullptr : enabled_extensions.data();
        dev_info.pEnabledFeatures = nullptr;

        res = vkCreateDevice(chosen_phys, &dev_info, nullptr, &runner.device_);
        if (res != VK_SUCCESS)
        {
            setError(error, formatVkError("vkCreateDevice failed", res));
            return std::nullopt;
        }

        if (shader_object_requested)
        {
            runner.pfn_create_shaders_ext_ =
                reinterpret_cast<PFN_vkCreateShadersEXT>(vkGetDeviceProcAddr(runner.device_, "vkCreateShadersEXT"));
            runner.pfn_cmd_bind_shaders_ext_ =
                reinterpret_cast<PFN_vkCmdBindShadersEXT>(vkGetDeviceProcAddr(runner.device_, "vkCmdBindShadersEXT"));
            runner.pfn_destroy_shader_ext_ =
                reinterpret_cast<PFN_vkDestroyShaderEXT>(vkGetDeviceProcAddr(runner.device_, "vkDestroyShaderEXT"));
            runner.info_.shader_object_active = (runner.pfn_create_shaders_ext_ != nullptr &&
                                                 runner.pfn_cmd_bind_shaders_ext_ != nullptr &&
                                                 runner.pfn_destroy_shader_ext_ != nullptr);
        }

        vkGetDeviceQueue(runner.device_, chosen_qfam, 0u, &runner.compute_queue_);

        VkCommandPoolCreateInfo pool_info{};
        pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pool_info.queueFamilyIndex = chosen_qfam;
        res = vkCreateCommandPool(runner.device_, &pool_info, nullptr, &runner.command_pool_);
        if (res != VK_SUCCESS)
        {
            setError(error, formatVkError("vkCreateCommandPool failed", res));
            return std::nullopt;
        }

        // Descriptor set layout: set 0 binding 0 = input SSBO, set 0 binding 1 = output SSBO.
        VkDescriptorSetLayoutBinding bindings[2]{};
        bindings[0].binding = 0u;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[0].descriptorCount = 1u;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[1].binding = 1u;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[1].descriptorCount = 1u;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo dsl_info{};
        dsl_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl_info.bindingCount = 2u;
        dsl_info.pBindings = bindings;

        res = vkCreateDescriptorSetLayout(runner.device_, &dsl_info, nullptr, &runner.desc_set_layout_);
        if (res != VK_SUCCESS)
        {
            setError(error, formatVkError("vkCreateDescriptorSetLayout failed", res));
            return std::nullopt;
        }

        VkPushConstantRange pc_range{};
        pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pc_range.offset = 0u;
        pc_range.size = kPushConstantBytes;

        VkPipelineLayoutCreateInfo pl_info{};
        pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl_info.setLayoutCount = 1u;
        pl_info.pSetLayouts = &runner.desc_set_layout_;
        pl_info.pushConstantRangeCount = 1u;
        pl_info.pPushConstantRanges = &pc_range;

        res = vkCreatePipelineLayout(runner.device_, &pl_info, nullptr, &runner.pipeline_layout_);
        if (res != VK_SUCCESS)
        {
            setError(error, formatVkError("vkCreatePipelineLayout failed", res));
            return std::nullopt;
        }

        return runner;
    }

    bool VkComputeRunner::dispatch(const VkComputeDispatch& spec,
                                     std::vector<uint32_t>& output_dwords,
                                     std::string* error)
    {
        if (device_ == VK_NULL_HANDLE)
        {
            setError(error, "vk_compute_runner is not initialized");
            return false;
        }
        if (spec.spirv_words.empty())
        {
            setError(error, "SPIR-V module is empty");
            return false;
        }
        if (spec.grid_size[0] == 0 || spec.grid_size[1] == 0 || spec.grid_size[2] == 0)
        {
            setError(error, "Vulkan dispatch grid dimensions must be non-zero");
            return false;
        }

        const VkDeviceSize in_bytes =
            std::max<VkDeviceSize>(spec.input_dwords.size() * sizeof(uint32_t), 256u);
        const VkDeviceSize out_bytes =
            std::max<VkDeviceSize>(spec.output_dword_count * sizeof(uint32_t), 256u);

        const bool use_table = spec.address_table_binding != UINT32_MAX;
        if (use_table && !info_.buffer_device_address)
        {
            setError(error, "the program needs bufferDeviceAddress for its raw global addresses");
            return false;
        }
        HostBuffer in_buf;
        HostBuffer out_buf;
        if (!in_buf.create(physical_device_, device_, in_bytes, error, use_table) ||
            !out_buf.create(physical_device_, device_, out_bytes, error, use_table))
        {
            return false;
        }
        // Guest address table (shader::address_table_layout): the two buffers, each at its own device address.
        HostBuffer table_buf;
        if (use_table)
        {
            std::array<std::array<uint64_t, 3>, 2> entries{{{in_buf.address, in_buf.address + in_buf.size, 0u},
                                                            {out_buf.address, out_buf.address + out_buf.size, 0u}}};
            std::sort(entries.begin(), entries.end());
            std::vector<uint32_t> words(shader::address_table_layout::kHeaderWords, 0u);
            words[0] = 2u;
            for (const auto& e : entries)
            {
                for (const uint64_t v : e)
                {
                    words.push_back(static_cast<uint32_t>(v));
                    words.push_back(static_cast<uint32_t>(v >> 32));
                }
            }
            if (!table_buf.create(physical_device_, device_, words.size() * sizeof(uint32_t), error) ||
                !table_buf.writeZeroAndCopy(words.data(), words.size() * sizeof(uint32_t), error))
            {
                return false;
            }
        }

        const bool use_typed_table = spec.typed_buffer_table_binding != UINT32_MAX;
        HostBuffer typed_table_buf;
        if (use_typed_table)
        {
            const VkDeviceSize bytes = std::max<VkDeviceSize>(spec.typed_buffer_table.size_bytes(), 16u);
            if (!typed_table_buf.create(physical_device_, device_, bytes, error) ||
                !typed_table_buf.writeZeroAndCopy(spec.typed_buffer_table.data(), spec.typed_buffer_table.size_bytes(),
                                                     error))
            {
                return false;
            }
        }

        if (!in_buf.writeZeroAndCopy(spec.input_dwords.data(), spec.input_dwords.size() * sizeof(uint32_t), error) ||
            !out_buf.writeZeroAndCopy(nullptr, 0u, error))
        {
            return false;
        }

        // Per-dispatch Vulkan object RAII cleanup.
        VkShaderEXT shader_obj = VK_NULL_HANDLE;
        VkShaderModule shader_module = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkDescriptorPool desc_pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd_buf = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkDescriptorSetLayout table_set_layout = VK_NULL_HANDLE;
        VkPipelineLayout table_pipeline_layout = VK_NULL_HANDLE;
        VkQueryPool query_pool = VK_NULL_HANDLE;

        struct CleanupGuard
        {
            VkDevice dev;
            VkCommandPool pool;
            PFN_vkDestroyShaderEXT destroy_shader_ext;
            VkShaderEXT& sh;
            VkShaderModule& sm;
            VkPipeline& pipe;
            VkDescriptorPool& dp;
            VkCommandBuffer& cb;
            VkFence& fn;
            VkDescriptorSetLayout& tsl;
            VkPipelineLayout& tpl;
            VkQueryPool& qp;

            ~CleanupGuard()
            {
                if (qp != VK_NULL_HANDLE)
                {
                    vkDestroyQueryPool(dev, qp, nullptr);
                }
                if (tpl != VK_NULL_HANDLE)
                {
                    vkDestroyPipelineLayout(dev, tpl, nullptr);
                }
                if (tsl != VK_NULL_HANDLE)
                {
                    vkDestroyDescriptorSetLayout(dev, tsl, nullptr);
                }
                if (fn != VK_NULL_HANDLE)
                {
                    vkDestroyFence(dev, fn, nullptr);
                }
                if (cb != VK_NULL_HANDLE)
                {
                    vkFreeCommandBuffers(dev, pool, 1u, &cb);
                }
                if (sh != VK_NULL_HANDLE && destroy_shader_ext != nullptr)
                {
                    destroy_shader_ext(dev, sh, nullptr);
                }
                if (pipe != VK_NULL_HANDLE)
                {
                    vkDestroyPipeline(dev, pipe, nullptr);
                }
                if (sm != VK_NULL_HANDLE)
                {
                    vkDestroyShaderModule(dev, sm, nullptr);
                }
                if (dp != VK_NULL_HANDLE)
                {
                    vkDestroyDescriptorPool(dev, dp, nullptr);
                }
            }
        } guard{device_, command_pool_, pfn_destroy_shader_ext_, shader_obj, shader_module, pipeline, desc_pool,
                cmd_buf, fence, table_set_layout, table_pipeline_layout, query_pool};

        const std::string entry_name(spec.entry_point);
        VkResult res = VK_SUCCESS;

        // Bindings 0 / 1 hold the input / output buffers unless the address table takes one of them.
        VkDescriptorSetLayout set_layout = desc_set_layout_;
        VkPipelineLayout pipe_layout = pipeline_layout_;
        std::vector<VkDescriptorSetLayoutBinding> layout_bindings;
        const uint32_t last_binding = std::max({1u, use_table ? spec.address_table_binding : 0u,
                                                use_typed_table ? spec.typed_buffer_table_binding : 0u});
        for (uint32_t b = 0; b <= last_binding; ++b)
        {
            if (b < 2u || (use_table && b == spec.address_table_binding) ||
                (use_typed_table && b == spec.typed_buffer_table_binding))
            {
                VkDescriptorSetLayoutBinding lb{};
                lb.binding = b;
                lb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                lb.descriptorCount = 1u;
                lb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                layout_bindings.push_back(lb);
            }
        }
        if (use_table || use_typed_table)
        {
            VkDescriptorSetLayoutCreateInfo dsl_info{};
            dsl_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dsl_info.bindingCount = static_cast<uint32_t>(layout_bindings.size());
            dsl_info.pBindings = layout_bindings.data();
            res = vkCreateDescriptorSetLayout(device_, &dsl_info, nullptr, &table_set_layout);
            if (res != VK_SUCCESS)
            {
                setError(error, formatVkError("vkCreateDescriptorSetLayout failed", res));
                return false;
            }
            VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0u, kPushConstantBytes};
            VkPipelineLayoutCreateInfo pl_info{};
            pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pl_info.setLayoutCount = 1u;
            pl_info.pSetLayouts = &table_set_layout;
            pl_info.pushConstantRangeCount = 1u;
            pl_info.pPushConstantRanges = &pc;
            res = vkCreatePipelineLayout(device_, &pl_info, nullptr, &table_pipeline_layout);
            if (res != VK_SUCCESS)
            {
                setError(error, formatVkError("vkCreatePipelineLayout failed", res));
                return false;
            }
            set_layout = table_set_layout;
            pipe_layout = table_pipeline_layout;
        }

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_subgroup{};
        req_subgroup.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        req_subgroup.requiredSubgroupSize = spec.required_subgroup_size;
        const bool pin_subgroup = spec.required_subgroup_size != 0u;
        if (pin_subgroup && (!info_.subgroup_size_control_active || spec.required_subgroup_size < info_.min_subgroup_size ||
                             spec.required_subgroup_size > info_.max_subgroup_size))
        {
            setError(error, "Vulkan device cannot run with subgroup size " + std::to_string(spec.required_subgroup_size));
            return false;
        }
        const bool full_subgroups = pin_subgroup && spec.full_subgroups && info_.compute_full_subgroups;

        if (info_.shader_object_active)
        {
            VkPushConstantRange pc_range{};
            pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            pc_range.offset = 0u;
            pc_range.size = kPushConstantBytes;

            VkShaderCreateInfoEXT sh_info{};
            sh_info.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
            sh_info.pNext = pin_subgroup ? &req_subgroup : nullptr;
            sh_info.flags = full_subgroups ? VK_SHADER_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT : 0u;
            sh_info.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            sh_info.nextStage = 0u;
            sh_info.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
            sh_info.codeSize = spec.spirv_words.size() * sizeof(uint32_t);
            sh_info.pCode = spec.spirv_words.data();
            sh_info.pName = entry_name.c_str();
            sh_info.setLayoutCount = 1u;
            sh_info.pSetLayouts = &set_layout;
            sh_info.pushConstantRangeCount = 1u;
            sh_info.pPushConstantRanges = &pc_range;
            sh_info.pSpecializationInfo = nullptr;

            res = pfn_create_shaders_ext_(device_, 1u, &sh_info, nullptr, &shader_obj);
            if (res != VK_SUCCESS)
            {
                setError(error, formatVkError("vkCreateShadersEXT failed", res));
                return false;
            }
        }
        else
        {
            VkShaderModuleCreateInfo sm_info{};
            sm_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            sm_info.codeSize = spec.spirv_words.size() * sizeof(uint32_t);
            sm_info.pCode = spec.spirv_words.data();

            res = vkCreateShaderModule(device_, &sm_info, nullptr, &shader_module);
            if (res != VK_SUCCESS)
            {
                setError(error, formatVkError("vkCreateShaderModule failed", res));
                return false;
            }

            VkComputePipelineCreateInfo pipe_info{};
            pipe_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            pipe_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            pipe_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pipe_info.stage.pNext = pin_subgroup ? &req_subgroup : nullptr;
            pipe_info.stage.flags = full_subgroups ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0u;
            pipe_info.stage.module = shader_module;
            pipe_info.stage.pName = entry_name.c_str();
            pipe_info.layout = pipe_layout;

            res = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1u, &pipe_info, nullptr, &pipeline);
            if (res != VK_SUCCESS)
            {
                setError(error, formatVkError("vkCreateComputePipelines failed", res));
                return false;
            }
        }

        VkDescriptorPoolSize pool_size{};
        pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_size.descriptorCount = static_cast<uint32_t>(layout_bindings.size());

        VkDescriptorPoolCreateInfo dp_info{};
        dp_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dp_info.maxSets = 1u;
        dp_info.poolSizeCount = 1u;
        dp_info.pPoolSizes = &pool_size;

        res = vkCreateDescriptorPool(device_, &dp_info, nullptr, &desc_pool);
        if (res != VK_SUCCESS)
        {
            setError(error, formatVkError("vkCreateDescriptorPool failed", res));
            return false;
        }

        VkDescriptorSetAllocateInfo ds_alloc{};
        ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ds_alloc.descriptorPool = desc_pool;
        ds_alloc.descriptorSetCount = 1u;
        ds_alloc.pSetLayouts = &set_layout;

        VkDescriptorSet desc_set = VK_NULL_HANDLE;
        res = vkAllocateDescriptorSets(device_, &ds_alloc, &desc_set);
        if (res != VK_SUCCESS)
        {
            setError(error, formatVkError("vkAllocateDescriptorSets failed", res));
            return false;
        }

        const VkDescriptorBufferInfo in_desc{in_buf.buffer, 0u, in_buf.size};
        const VkDescriptorBufferInfo out_desc{out_buf.buffer, 0u, out_buf.size};
        const VkDescriptorBufferInfo table_desc{table_buf.buffer, 0u, table_buf.size};
        const VkDescriptorBufferInfo typed_table_desc{typed_table_buf.buffer, 0u, typed_table_buf.size};
        std::vector<VkWriteDescriptorSet> writes;
        for (const auto& lb : layout_bindings)
        {
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = desc_set;
            w.dstBinding = lb.binding;
            w.descriptorCount = 1u;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo = (use_table && lb.binding == spec.address_table_binding)                    ? &table_desc
                            : (use_typed_table && lb.binding == spec.typed_buffer_table_binding) ? &typed_table_desc
                            : (lb.binding == 0u)                                                 ? &in_desc
                                                                                                 : &out_desc;
            writes.push_back(w);
        }
        vkUpdateDescriptorSets(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);

        VkCommandBufferAllocateInfo cb_alloc{};
        cb_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cb_alloc.commandPool = command_pool_;
        cb_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cb_alloc.commandBufferCount = 1u;

        res = vkAllocateCommandBuffers(device_, &cb_alloc, &cmd_buf);
        if (res != VK_SUCCESS)
        {
            setError(error, formatVkError("vkAllocateCommandBuffers failed", res));
            return false;
        }

        VkCommandBufferBeginInfo begin_info{};
        begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

        res = vkBeginCommandBuffer(cmd_buf, &begin_info);
        if (res != VK_SUCCESS)
        {
            setError(error, formatVkError("vkBeginCommandBuffer failed", res));
            return false;
        }

        if (info_.shader_object_active)
        {
            const VkShaderStageFlagBits compute_stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pfn_cmd_bind_shaders_ext_(cmd_buf, 1u, &compute_stage, &shader_obj);
        }
        else
        {
            vkCmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        }
        vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0u, 1u, &desc_set, 0u,
                                nullptr);
        if ((spec.params_offset_dwords + spec.params.size()) * sizeof(uint32_t) > kPushConstantBytes)
        {
            setError(error, "params do not fit the push-constant range");
            return false;
        }
        vkCmdPushConstants(cmd_buf, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                           static_cast<uint32_t>(spec.params_offset_dwords * sizeof(uint32_t)),
                           static_cast<uint32_t>(spec.params.size() * sizeof(uint32_t)), spec.params.data());
        if (use_table && spec.params_offset_dwords >= 4u)
        {
            // User data dwords 0..3: the buffers' 64-bit addresses, as the UMD passes their VAs in s[0:3].
            const std::array<uint64_t, 2> vas{in_buf.address, out_buf.address};
            vkCmdPushConstants(cmd_buf, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(vas), vas.data());
        }
        if (spec.gpu_ns != nullptr)
        {
            VkQueryPoolCreateInfo qi{};
            qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qi.queryCount = 2u;
            if (vkCreateQueryPool(device_, &qi, nullptr, &query_pool) != VK_SUCCESS)
            {
                setError(error, "vkCreateQueryPool failed");
                return false;
            }
            vkCmdResetQueryPool(cmd_buf, query_pool, 0u, 2u);
            vkCmdWriteTimestamp(cmd_buf, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool, 0u);
        }
        for (uint32_t r = 0; r < std::max(1u, spec.repeat); ++r)
        {
            vkCmdDispatch(cmd_buf, spec.grid_size[0], spec.grid_size[1], spec.grid_size[2]);
        }
        if (spec.gpu_ns != nullptr)
        {
            vkCmdWriteTimestamp(cmd_buf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool, 1u);
        }

        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0u, 1u,
                             &barrier, 0u, nullptr, 0u, nullptr);

        res = vkEndCommandBuffer(cmd_buf);
        if (res != VK_SUCCESS)
        {
            setError(error, formatVkError("vkEndCommandBuffer failed", res));
            return false;
        }

        VkFenceCreateInfo fence_info{};
        fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        res = vkCreateFence(device_, &fence_info, nullptr, &fence);
        if (res != VK_SUCCESS)
        {
            setError(error, formatVkError("vkCreateFence failed", res));
            return false;
        }

        VkSubmitInfo submit_info{};
        submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit_info.commandBufferCount = 1u;
        submit_info.pCommandBuffers = &cmd_buf;

        res = vkQueueSubmit(compute_queue_, 1u, &submit_info, fence);
        if (res != VK_SUCCESS)
        {
            setError(error, formatVkError("vkQueueSubmit failed", res));
            return false;
        }

        res = vkWaitForFences(device_, 1u, &fence, VK_TRUE, spec.timeout_ns);
        if (res != VK_SUCCESS)
        {
            setError(error, formatVkError("vkWaitForFences failed", res));
            return false;
        }

        if (spec.gpu_ns != nullptr)
        {
            std::array<uint64_t, 2> ts{};
            if (vkGetQueryPoolResults(device_, query_pool, 0u, 2u, sizeof(ts), ts.data(), sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS)
            {
                setError(error, "vkGetQueryPoolResults failed");
                return false;
            }
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(physical_device_, &props);
            *spec.gpu_ns = static_cast<uint64_t>(static_cast<double>(ts[1] - ts[0]) * props.limits.timestampPeriod);
        }

        output_dwords.resize(spec.output_dword_count);
        if (spec.output_dword_count > 0)
        {
            if (!out_buf.readInto(output_dwords.data(), spec.output_dword_count * sizeof(uint32_t), error))
            {
                return false;
            }
        }

        return true;
    }
} // namespace ame::rdna2_oracle
