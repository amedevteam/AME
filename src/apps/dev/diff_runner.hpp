#pragma once

#include "shader/compiler.hpp"
#include "shader/resource_tracker.hpp"
#include "shader/xbox_container.hpp"

#include <array>
#include <atomic>
#include <charconv>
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
        // Attachments and storage images: bytes per pixel, in rows of `width` pixels (0: DiffEnvLayout::extent.width).
        uint32_t texel_bytes{0};
        uint32_t width{0};
    };

    // What a draw's attachments are cleared to: a discarded or unwritten pixel keeps it.
    constexpr uint32_t kDiffClearWord = 0xDEADBEEFu;
    constexpr float kDiffClearDepth = 0.125f;
    constexpr uint32_t kDiffClearStencil = 0x5Au;

    // Guest memory a compute environment maps through the address table, from `va` (4-byte aligned) for
    // words.size() dwords. Every run starts from `words`; a region with a label is compared as output
    // "guest.<label>".
    struct DiffGuestRegion
    {
        uint64_t va{0};
        std::vector<uint32_t> words{};
        std::string label{};
    };

    // `words` written into the initial contents of the resource at `binding` in set 0 from byte `offset`, and
    // again every `stride` bytes after it when stride is not 0 (an image: every texel, texels of 16 bytes or 4
    // for atomic images, in rows of the image's width).
    struct DiffPatch
    {
        uint32_t binding{0};
        uint32_t offset{0};
        uint32_t stride{0};
        std::vector<uint32_t> words{};
        // Words that follow the repetition number k: (k / div) % mod (mod 0: no modulo), as an integer shifted left
        // by `shift` and ORed into the word or, with `as_float`, the float (k / div % mod) * scale.
        struct Index
        {
            uint32_t word{0};
            uint32_t div{1};
            uint32_t mod{0};
            uint32_t shift{0};
            bool as_float{false};
            float scale{1.0f};
        };
        std::vector<Index> index{};
    };

    // A decimal or 0x hex number, the whole of `s`.
    template <typename T>
    bool parseDiffNumber(std::string_view s, T& out)
    {
        int base = 10;
        if (s.starts_with("0x"))
        {
            s.remove_prefix(2);
            base = 16;
        }
        const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), out, base);
        return ec == std::errc{} && end == s.data() + s.size() && !s.empty();
    }

    // Comma-separated values, at least one.
    template <typename T, typename Parse>
    bool parseDiffList(std::string_view s, std::vector<T>& out, Parse&& parse)
    {
        out.clear();
        while (!s.empty())
        {
            const size_t comma = s.find(',');
            T v{};
            if (!parse(s.substr(0, comma), v)) return false;
            out.push_back(v);
            if (comma == std::string_view::npos) break;
            s = s.substr(comma + 1);
        }
        return !out.empty();
    }

    // "N" (N x 1 x 1) or "XxYxZ".
    bool parseDiffGroups(std::string_view s, std::array<uint32_t, 3>& groups);

    // "BINDING:OFFSET[@STRIDE]=W[,W...]": a word is an integer (decimal or 0x hex), a float (with a '.') or
    // "#[/DIV][%MOD][*SCALE]" from the repetition number (DiffPatch::Index); integer terms may be shifted
    // ("<<SHIFT") and joined with constants by '|', for packed 16-bit halves: "#%32|#/32<<16".
    bool parseDiffPatch(std::string_view s, DiffPatch& p);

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
        // Compute only: guest memory behind the address table (none: every raw guest address reads 0 and drops its
        // stores), and user-data dwords set after the random fill, as (dword, value).
        std::vector<DiffGuestRegion> guest{};
        std::vector<std::pair<uint32_t, uint32_t>> user_data{};
        // Initial contents of set-0 buffers and images written over the random fill.
        std::vector<DiffPatch> patches{};
        // The plan's is_as_table binding (address_table_layout): guest ranges [va, va + bytes), each an XDXR header
        // the program traces, mapped to an acceleration structure's device address (DiffRunner::Accel::tlas()).
        using AsRange = shader::address_table_layout::Range;
        std::vector<AsRange> as_table{};
        // Typed buffers (texel buffer views, or the typed buffer table entries of buffers lowered to storage) in a
        // format other than the 32-bit single-channel one of their sampled type.
        struct TypedFormat
        {
            uint32_t binding{0};
            VkFormat format{VK_FORMAT_UNDEFINED};
            uint32_t gfx10{0}; // BUF_FMT of the V#
            uint32_t bytes{4}; // per element
        };
        std::vector<TypedFormat> typed_formats{};
        // Bytes of each set-0 buffer the environment fills (0: 64 KiB), and whether those buffers and the guest
        // regions are in device-local memory (else in host memory, as imported guest memory is on a discrete GPU).
        VkDeviceSize buffer_bytes{0};
        bool device_local{false};
        // Compute: unused 4 KiB ranges added around the guest regions in the address table, half below and half
        // above them, so its lookups search a table of the title's size (thousands of ranges) for timing.
        uint32_t address_table_padding{0};
    };

    // A typed buffer format by short name (r32f, rg16f, r16f, r8u, ...) for DiffEnvLayout::typed_formats.
    bool parseDiffFormat(std::string_view name, DiffEnvLayout::TypedFormat& f);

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

    // A two-level scene for DiffRunner::buildAccel. One mesh is one BLAS whose geometries are the triangle ranges
    // [first_tri[g], first_tri[g + 1]) of `indices`.
    struct DiffAccelMesh
    {
        std::vector<std::array<float, 3>> vertices{};
        std::vector<uint32_t> indices{};
        std::vector<uint32_t> first_tri{};
        std::vector<bool> opaque{}; // per geometry
    };

    struct DiffAccelInstance
    {
        std::array<float, 12> transform{}; // object to world, rows
        uint32_t custom_index{0};
        uint8_t mask{0xFF};
        uint32_t flags{0}; // VkGeometryInstanceFlagsKHR
        uint32_t mesh{0};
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
        // writable resources back. Dispatches are serialized across threads, draws with them. `serial` runs one
        // workgroup after another in x, y, z order with a memory barrier between them, for programs whose
        // workgroups write the same locations (the last one in that order wins).
        DiffRunStatus run(Env& env, const Pipeline& pipeline, const std::array<uint32_t, 3>& groups,
                          uint64_t timeout_ns, std::vector<DiffOutput>& outputs, std::string* error, bool serial = false);
        // Dispatches `groups` workgroups `repeats` times in one submission, each after the previous one finished,
        // and returns each dispatch's GPU time in ms. The resources keep what the previous dispatch left.
        DiffRunStatus time(Env& env, const Pipeline& pipeline, const std::array<uint32_t, 3>& groups, uint32_t repeats,
                           uint64_t timeout_ns, std::vector<double>& ms, std::string* error);
        // As run, for a graphics pipeline: clears the attachments, draws `instances` instances of `vertices`
        // vertices (capturing them with transform feedback where the environment has a buffer for it) and reads back
        // the attachments and the transform feedback buffer (first) and the writable resources.
        DiffRunStatus draw(Env& env, const Pipeline& pipeline, uint32_t vertices, uint32_t instances, uint64_t timeout_ns,
                           std::vector<DiffOutput>& outputs, std::string* error);
        // VK_EXT_transform_feedback, which vertex shader runs capture their outputs with.
        bool transformFeedback() const noexcept { return cmd_bind_xfb_ != nullptr; }

        // Acceleration structures built on the device, alive as long as the object.
        class Accel
        {
          public:
            struct State;
            ~Accel();
            // The TLAS, for OpConvertUToAccelerationStructureKHR.
            VkDeviceAddress tlas() const noexcept;

          private:
            friend class DiffRunner;
            std::unique_ptr<State> s_;
        };
        // VK_KHR_acceleration_structure and VK_KHR_ray_query, which lifted traversals need.
        bool rayQuery() const noexcept { return as_.create != nullptr; }
        // Builds one BLAS per mesh (PREFER_FAST_TRACE) and a TLAS of `instances` in that order.
        std::unique_ptr<Accel> buildAccel(std::span<const DiffAccelMesh> meshes,
                                          std::span<const DiffAccelInstance> instances, std::string* error);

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
        float timestamp_period_ns_{0.0f};
        uint32_t timestamp_bits_{0};
        uint32_t min_subgroup_size_{0};
        uint32_t max_subgroup_size_{0};
        VkShaderStageFlags subgroup_size_stages_{0};
        PFN_vkCmdBindTransformFeedbackBuffersEXT cmd_bind_xfb_{nullptr};
        PFN_vkCmdBeginTransformFeedbackEXT cmd_begin_xfb_{nullptr};
        PFN_vkCmdEndTransformFeedbackEXT cmd_end_xfb_{nullptr};
        struct AsFunctions
        {
            PFN_vkCreateAccelerationStructureKHR create{nullptr};
            PFN_vkDestroyAccelerationStructureKHR destroy{nullptr};
            PFN_vkGetAccelerationStructureBuildSizesKHR build_sizes{nullptr};
            PFN_vkCmdBuildAccelerationStructuresKHR cmd_build{nullptr};
            PFN_vkGetAccelerationStructureDeviceAddressKHR address{nullptr};
            VkDeviceSize scratch_alignment{256};
        } as_{};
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
