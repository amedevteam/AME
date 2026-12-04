#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <vulkan/vulkan.h>

namespace ame::rdna2_oracle
{
    struct VkDeviceInfo
    {
        std::string device_name{};
        uint32_t vendor_id{0};
        uint32_t api_version{0};
        bool shader_object_active{false};
        bool shader_float16_active{false};
        bool shader_int8_active{false};
        bool subgroup_size_control_active{false};
        bool compute_full_subgroups{false};
        uint32_t min_subgroup_size{0};
        uint32_t max_subgroup_size{0};
        bool buffer_device_address{false};
        // shaderBufferFloat{32,64}AtomicMinMax (VK_EXT_shader_atomic_float2)
        bool atomic_float32_min_max{false};
        bool atomic_float64_min_max{false};
        bool maximal_reconvergence{false}; // VK_KHR_shader_maximal_reconvergence enabled
    };

    struct VkComputeDispatch
    {
        std::span<const uint32_t> spirv_words{};
        std::array<uint32_t, 3> grid_size{1, 1, 1};
        std::array<uint32_t, 4> params{0, 0, 0, 0};
        // Push-constant dword `params` start at: 0 for the oracle ABI, 4 for FSSM-mode shaders, whose user-data block is
        // indexed by user SGPR (the UMD puts the params in s4..s7).
        uint32_t params_offset_dwords{0};
        std::span<const uint32_t> input_dwords{};
        size_t output_dword_count{32};
        std::string_view entry_point{"main"};
        // Translated GFX10 code maps wave lane i to subgroup invocation i, so cross-lane ops need the subgroup
        // size pinned to the wave size (0 = driver default).
        uint32_t required_subgroup_size{0};
        // Require full subgroups with the pinned size (the module's LocalSize x must be a multiple of it).
        bool full_subgroups{true};
        // Timing: run the dispatch `repeat` times between two timestamps and store the GPU time in *gpu_ns.
        uint32_t repeat{1};
        uint64_t* gpu_ns{nullptr};
        uint64_t timeout_ns{5'000'000'000ULL};
        // Binding of the program's guest address table (CompiledSpirv::address_table_binding), UINT32_MAX for none.
        // The runner maps the input and output buffers' device addresses to themselves, and in FSSM mode
        // (params_offset_dwords 4) pushes them as user data dwords 0..3, where the UMD puts their VAs.
        uint32_t address_table_binding{UINT32_MAX};
        // Binding of the typed buffer table (CompiledSpirv::typed_buffer_table_binding), UINT32_MAX for none, and
        // its words.
        uint32_t typed_buffer_table_binding{UINT32_MAX};
        std::span<const uint32_t> typed_buffer_table{};
    };

    // Self-contained Vulkan 1.2+ compute runner (VK_EXT_shader_object, legacy VkPipeline fallback) for the
    // ame::shader compute ABI:
    //   set 0, binding 0 = STORAGE_BUFFER (input uint[])
    //   set 0, binding 1 = STORAGE_BUFFER (output uint[])
    //   set 0, binding VkComputeDispatch::address_table_binding = STORAGE_BUFFER (guest address table), if any
    //   set 0, binding VkComputeDispatch::typed_buffer_table_binding = STORAGE_BUFFER (typed buffer table), if any
    //   32-byte COMPUTE push constant range, uint params[4] at VkComputeDispatch::params_offset_dwords
    class VkComputeRunner
    {
      public:
        VkComputeRunner() = default;
        ~VkComputeRunner();

        VkComputeRunner(const VkComputeRunner&) = delete;
        VkComputeRunner& operator=(const VkComputeRunner&) = delete;

        VkComputeRunner(VkComputeRunner&& other) noexcept;
        VkComputeRunner& operator=(VkComputeRunner&& other) noexcept;

        static std::optional<VkComputeRunner> create(std::string_view preferred_device_substr = "",
                                                       std::string* error = nullptr);

        const VkDeviceInfo& info() const noexcept
        {
            return info_;
        }

        const std::string& deviceName() const noexcept
        {
            return info_.device_name;
        }

        uint32_t vendorId() const noexcept
        {
            return info_.vendor_id;
        }

        bool shaderObjectActive() const noexcept
        {
            return info_.shader_object_active;
        }

        bool dispatch(const VkComputeDispatch& spec,
                      std::vector<uint32_t>& output_dwords,
                      std::string* error = nullptr);

      private:
        void destroy() noexcept;

        VkInstance instance_{VK_NULL_HANDLE};
        VkPhysicalDevice physical_device_{VK_NULL_HANDLE};
        VkDevice device_{VK_NULL_HANDLE};
        VkQueue compute_queue_{VK_NULL_HANDLE};
        uint32_t compute_queue_family_{0};
        VkCommandPool command_pool_{VK_NULL_HANDLE};
        VkDescriptorSetLayout desc_set_layout_{VK_NULL_HANDLE};
        VkPipelineLayout pipeline_layout_{VK_NULL_HANDLE};

        PFN_vkCreateShadersEXT pfn_create_shaders_ext_{nullptr};
        PFN_vkCmdBindShadersEXT pfn_cmd_bind_shaders_ext_{nullptr};
        PFN_vkDestroyShaderEXT pfn_destroy_shader_ext_{nullptr};

        VkDeviceInfo info_{};
    };
} // namespace ame::rdna2_oracle
