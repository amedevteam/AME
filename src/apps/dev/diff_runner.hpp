#pragma once

#include "shader/compiler.hpp"
#include "shader/resource_tracker.hpp"
#include "shader/xbox_container.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <vulkan/vulkan.h>

namespace ame::dev
{
    // One writable resource of a synthetic environment as read back after a dispatch or draw.
    struct DiffOutput
    {
        // "b<binding>" in set 0, "heap.<kind>[<pool slot>]" for the bindless pool, "rt<index>" / "depth" /
        // "stencil" for a draw's attachments
        std::string label{};
        bool f32{false}; // every dword is known to be an f32 (float storage image / texel buffer / render target)
        std::vector<uint8_t> bytes{};
        size_t written_dwords{0}; // dwords that no longer hold their initial value
        uint32_t texel_bytes{0};  // attachments: bytes per pixel, rows of DiffEnvLayout::extent.width pixels
    };

    // What a draw's attachments are cleared to: a discarded or unwritten pixel keeps it.
    constexpr uint32_t kDiffClearWord = 0xDEADBEEFu;
    constexpr float kDiffClearDepth = 0.125f;
    constexpr uint32_t kDiffClearStencil = 0x5Au;

    // How an environment lays out its resources for the program kind it serves; the defaults are a compute
    // program's.
    struct DiffEnvLayout
    {
        VkShaderStageFlags stages{VK_SHADER_STAGE_COMPUTE_BIT};
        uint32_t push_dwords{shader::kComputePushDwords};
        // The user-data block (random dwords, bindless heap addresses) inside the push constants.
        uint32_t user_data_offset_dwords{0};
        uint32_t user_data_dwords{shader::kComputeUserDataDwords};
        // Compute: the DispatchX thread limits (push-constant dwords 16-18); the default lets every lane run.
        std::array<uint32_t, 3> thread_limits{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        // Mip levels of sampled images, each half the size of the one before, as far as the extent allows.
        uint32_t mip_levels{1};
        // Draws only: the colour attachment per location (VK_FORMAT_UNDEFINED: none) and the depth / stencil one.
        std::array<VkFormat, 8> color_formats{};
        VkFormat depth_format{VK_FORMAT_UNDEFINED};
        VkExtent2D extent{0, 0};
        // Draws only: the contents of vertex buffer binding 0 (empty: none) and the transform feedback buffer
        // (output "xfb", initially kDiffClearWord) of xfb_vertices records of xfb_stride bytes.
        std::vector<uint32_t> vertex_data{};
        uint32_t xfb_stride{0};
        uint32_t xfb_vertices{0};
    };

    struct DiffGraphicsPipelineDesc
    {
        std::span<const uint32_t> vertex{};
        std::span<const uint32_t> fragment{}; // none: the rasterizer is discarded
        // Pinned where the device allows it for the stage (0: not pinned).
        uint32_t vertex_subgroup_size{0};
        uint32_t fragment_subgroup_size{0};
        // Attributes in vertex buffer binding 0.
        std::vector<VkVertexInputAttributeDescription> attributes{};
        uint32_t vertex_stride{0};
        std::array<VkColorComponentFlags, 8> write_masks{};
        VkPrimitiveTopology topology{VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    };

    enum class DiffRunStatus : uint8_t
    {
        ok,
        failed,
        timeout,
        device_lost,
        refused, // an earlier dispatch timed out or lost the device
    };

    // Self-contained Vulkan compute runner for translated title programs: binds one synthetic resource per
    // ResourcePlan binding in the layout the runtime's compute PSOs use (set 0 = the plan's bindings, sets 1 / 2 =
    // the bindless resource / sampler pools, 20 push-constant dwords) through classic descriptor sets.
    class DiffRunner
    {
      public:
        class Env
        {
          public:
            struct State;
            ~Env();

          private:
            friend class DiffRunner;
            std::unique_ptr<State> s_;
        };

        class Pipeline
        {
          public:
            ~Pipeline();

          private:
            friend class DiffRunner;
            DiffRunner* runner_{nullptr};
            VkShaderModule module_{VK_NULL_HANDLE};
            VkShaderModule vertex_module_{VK_NULL_HANDLE};
            VkPipeline pipeline_{VK_NULL_HANDLE};
        };

        ~DiffRunner();
        DiffRunner(const DiffRunner&) = delete;
        DiffRunner& operator=(const DiffRunner&) = delete;

        // `device`: a physical device index or a case-insensitive substring of its name; no match is an error.
        static std::unique_ptr<DiffRunner> create(std::string_view device, std::string* error);

        const std::string& deviceName() const noexcept { return device_name_; }
        // False once a dispatch timed out or the device was lost: later runs are refused.
        bool usable() const noexcept { return !dead_.load(); }
        // What the translator may emit for this device; the per-thread switches are left at their defaults.
        shader::TargetFeatures targetFeatures() const noexcept { return features_; }

        // Resources, descriptor sets and push constants for `plan`, with contents derived from `seed`. Safe to call
        // from several threads, as are createPipeline and createGraphicsPipeline.
        std::unique_ptr<Env> createEnv(const shader::ResourcePlan& plan, uint64_t seed, std::string* error)
        {
            return createEnv(plan, seed, DiffEnvLayout{}, error);
        }
        std::unique_ptr<Env> createEnv(const shader::ResourcePlan& plan, uint64_t seed, const DiffEnvLayout& layout,
                                       std::string* error);
        std::unique_ptr<Pipeline> createPipeline(const Env& env, const shader::CompiledSpirv& spirv, std::string* error);
        // A pipeline drawing into `env`'s attachments with dynamic rendering, no blending and every test passing.
        std::unique_ptr<Pipeline> createGraphicsPipeline(const Env& env, const DiffGraphicsPipelineDesc& desc,
                                                         std::string* error);

        // Resets every resource of `env` to its initial contents, dispatches `groups` workgroups and reads the
        // writable resources back. Dispatches are serialized across threads, draws with them.
        DiffRunStatus run(Env& env, const Pipeline& pipeline, const std::array<uint32_t, 3>& groups,
                          uint64_t timeout_ns, std::vector<DiffOutput>& outputs, std::string* error);
        // As run, for a graphics pipeline: clears the attachments, draws `instances` instances of `vertices`
        // vertices (capturing them with transform feedback where the environment has a buffer for it) and reads back
        // the attachments and the transform feedback buffer (first) and the writable resources.
        DiffRunStatus draw(Env& env, const Pipeline& pipeline, uint32_t vertices, uint32_t instances, uint64_t timeout_ns,
                           std::vector<DiffOutput>& outputs, std::string* error);
        // VK_EXT_transform_feedback, which vertex shader runs capture their outputs with.
        bool transformFeedback() const noexcept { return cmd_bind_xfb_ != nullptr; }

      private:
        DiffRunner() = default;
        DiffRunStatus submit(Env& env, uint64_t timeout_ns, std::vector<DiffOutput>& outputs, std::string* error);

        VkInstance instance_{VK_NULL_HANDLE};
        VkPhysicalDevice physical_device_{VK_NULL_HANDLE};
        VkDevice device_{VK_NULL_HANDLE};
        VkQueue queue_{VK_NULL_HANDLE};
        uint32_t queue_family_{0};
        std::mutex dispatch_mutex_{};
        std::string device_name_{};
        shader::TargetFeatures features_{};
        bool null_descriptor_{false};
        bool full_subgroups_{false};
        bool linear_float_filter_{false};
        uint32_t min_subgroup_size_{0};
        uint32_t max_subgroup_size_{0};
        VkShaderStageFlags subgroup_size_stages_{0};
        PFN_vkCmdBindTransformFeedbackBuffersEXT cmd_bind_xfb_{nullptr};
        PFN_vkCmdBeginTransformFeedbackEXT cmd_begin_xfb_{nullptr};
        PFN_vkCmdEndTransformFeedbackEXT cmd_end_xfb_{nullptr};
        // A dispatch timed out or the device was lost: nothing more may be submitted or waited for.
        std::atomic<bool> dead_{false};
    };

    // Shared by the diff commands: one distinct program of an archive.
    struct DiffJob
    {
        std::string name{};
        shader::NativeProgram program{};
        uint64_t code_hash{0};
        size_t duplicates{0}; // later archive records with the same code
    };

    // The archive's programs of `stage` in file order, one per distinct code, filtered by name substring and / or a
    // file of names (one per line); `programs` counts them before deduplication. Prints and returns nothing on error.
    std::optional<std::vector<DiffJob>> loadDiffJobs(const std::filesystem::path& input, std::string_view name_filter,
                                                     const std::optional<std::filesystem::path>& names_file,
                                                     shader::HwStage stage, size_t& programs);

    struct DiffDifference
    {
        std::string output{};
        size_t offset{0}; // bytes into that resource
        uint32_t a{0};
        uint32_t b{0};
        size_t words{0}; // differing dwords over all resources
        size_t outputs{0};
        // Every differing resource holds the same dwords in another order: what threads appending through a
        // shared counter in another order would leave. A hint, not a proof.
        bool reordered{true};
    };

    // The first difference between two runs' outputs and how many dwords differ in all. NaNs of an f32 output
    // compare equal whatever their payload.
    std::optional<DiffDifference> compareDiffOutputs(const std::vector<DiffOutput>& a, const std::vector<DiffOutput>& b);

    // Whether a SPIR-V opcode belongs before the module's type and global declarations (capabilities through
    // annotations).
    bool isSpirvPreamble(uint32_t op) noexcept;

    // Adds NoContraction to every OpFAdd / OpFSub / OpFMul / OpVectorTimesScalar result not decorated yet, so the
    // driver cannot fuse them differently in the two forms of a program.
    void addNoContraction(std::vector<uint32_t>& spirv);

    // <dir>/<code hash>/<output>.{reference,candidate}.bin for every output of a program that differed.
    void dumpDiffOutputs(const std::filesystem::path& dir, const DiffJob& job, const std::vector<DiffOutput>& a,
                         const std::vector<DiffOutput>& b);
} // namespace ame::dev
