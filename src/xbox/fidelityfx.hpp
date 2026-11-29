#pragma once

// Opt-in HLE implementation of amd_fidelityfx_loader_xbox.dll (FidelityFX API v2).
// Controlled by AME_UPSCALER=native|noop|passthrough (default: native, where no exports are registered
// and the title loads amd_fidelityfx_loader_xbox.dll from disk unchanged).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>

namespace ame::xbox::fidelityfx
{
    enum class UpscalerMode : uint8_t
    {
        native = 0,
        noop = 1,
        passthrough = 2,
    };

    std::optional<UpscalerMode> parseUpscalerMode(std::string_view value) noexcept;
    UpscalerMode upscalerModeFromEnv() noexcept;
    const char* upscalerModeName(UpscalerMode mode) noexcept;

    // FidelityFX API v2 return codes (ffxReturnCode_t).
    using ReturnCode = uint32_t;
    inline constexpr ReturnCode kReturnOk = 0u;
    inline constexpr ReturnCode kReturnError = 1u;
    inline constexpr ReturnCode kReturnErrorUnknownDescType = 2u;
    inline constexpr ReturnCode kReturnErrorRuntimeError = 3u;
    inline constexpr ReturnCode kReturnNoProvider = 4u;
    inline constexpr ReturnCode kReturnErrorMemory = 5u;
    inline constexpr ReturnCode kReturnErrorParameter = 6u;
    inline constexpr ReturnCode kReturnProviderNoSupportNewDescType = 7u;

    // Effect / backend masks and IDs.
    inline constexpr uint64_t kEffectMask = 0x00FF0000ULL;
    inline constexpr uint64_t kBackendMask = 0xFF000000ULL;
    inline constexpr uint64_t kEffectIdGeneral = 0x00000000ULL;
    inline constexpr uint64_t kEffectIdUpscale = 0x00010000ULL;

    inline constexpr uint64_t kBackendIdDx12 = 0x00000000ULL;
    // Xbox GDK builds of amd_fidelityfx_upscaler_xbox.dll use 0x01000000 for the Xbox backend; newer
    // cross-platform headers reserve 0x02000000 for Xbox. Accept all three backend sub-IDs.
    inline constexpr uint64_t kBackendIdXboxLegacy = 0x01000000ULL;
    inline constexpr uint64_t kBackendIdXbox = 0x02000000ULL;

    // General descriptor type IDs.
    inline constexpr uint64_t kDescTypeConfigureGlobalDebug1 = 0x00000001ULL;
    inline constexpr uint64_t kDescTypeBackendDx12 = kBackendIdDx12 | 0x02ULL;
    inline constexpr uint64_t kDescTypeBackendDx12AllocCallbacks = kBackendIdDx12 | 0x03ULL;
    inline constexpr uint64_t kDescTypeBackendXboxLegacy = kBackendIdXboxLegacy | 0x02ULL;
    inline constexpr uint64_t kDescTypeBackendXboxLegacyAllocCallbacks = kBackendIdXboxLegacy | 0x03ULL;
    inline constexpr uint64_t kDescTypeBackendXbox = kBackendIdXbox | 0x02ULL;
    inline constexpr uint64_t kDescTypeBackendXboxAllocCallbacks = kBackendIdXbox | 0x03ULL;
    inline constexpr uint64_t kDescTypeQueryGetVersions = 0x00000004ULL;
    inline constexpr uint64_t kDescTypeOverrideVersion = 0x00000005ULL;
    inline constexpr uint64_t kDescTypeQueryGetProviderVersion = 0x00000006ULL;
    inline constexpr uint64_t kDescTypeConfigureGlobalDebug = 0x00000007ULL;

    // Upscale effect descriptor type IDs.
    inline constexpr uint64_t kDescTypeCreateUpscale = kEffectIdUpscale | 0x00ULL;
    inline constexpr uint64_t kDescTypeDispatchUpscale = kEffectIdUpscale | 0x01ULL;
    inline constexpr uint64_t kDescTypeQueryUpscaleRatioFromQualityMode = kEffectIdUpscale | 0x02ULL;
    inline constexpr uint64_t kDescTypeQueryUpscaleRenderResolutionFromQualityMode = kEffectIdUpscale | 0x03ULL;
    inline constexpr uint64_t kDescTypeQueryUpscaleJitterPhaseCount = kEffectIdUpscale | 0x04ULL;
    inline constexpr uint64_t kDescTypeQueryUpscaleJitterOffset = kEffectIdUpscale | 0x05ULL;
    inline constexpr uint64_t kDescTypeDispatchUpscaleGenerateReactiveMask = kEffectIdUpscale | 0x06ULL;
    inline constexpr uint64_t kDescTypeConfigureUpscaleKeyValue = kEffectIdUpscale | 0x07ULL;
    inline constexpr uint64_t kDescTypeQueryUpscaleGpuMemoryUsage = kEffectIdUpscale | 0x08ULL;
    inline constexpr uint64_t kDescTypeQueryUpscaleGpuMemoryUsageV2 = kEffectIdUpscale | 0x09ULL;
    inline constexpr uint64_t kDescTypeQueryUpscaleResourceRequirements = kEffectIdUpscale | 0x0AULL;
    inline constexpr uint64_t kDescTypeCreateUpscaleVersion = kEffectIdUpscale | 0x0BULL;

    // Quality modes (FfxApiUpscaleQualityMode).
    inline constexpr uint32_t kQualityModeNativeAa = 0u;
    inline constexpr uint32_t kQualityModeQuality = 1u;
    inline constexpr uint32_t kQualityModeBalanced = 2u;
    inline constexpr uint32_t kQualityModePerformance = 3u;
    inline constexpr uint32_t kQualityModeUltraPerformance = 4u;

    // Resource requirement bitflags (FfxApiQueryResourceIdentifiers).
    inline constexpr uint64_t kQueryResourceInputColor = 1ULL << 0;
    inline constexpr uint64_t kQueryResourceInputDepth = 1ULL << 1;
    inline constexpr uint64_t kQueryResourceInputMotionVectors = 1ULL << 2;
    inline constexpr uint64_t kQueryResourceInputExposure = 1ULL << 3;
    inline constexpr uint64_t kQueryResourceInputReactiveMask = 1ULL << 4;
    inline constexpr uint64_t kQueryResourceInputTransparencyComposition = 1ULL << 5;

    // FidelityFX API v2 C ABI structures (x86-64 natural alignment).
    struct ApiHeader
    {
        uint64_t type;
        ApiHeader* next;
    };
    static_assert(sizeof(ApiHeader) == 16);

    struct Dimensions2D
    {
        uint32_t width;
        uint32_t height;
    };
    static_assert(sizeof(Dimensions2D) == 8);

    struct FloatCoords2D
    {
        float x;
        float y;
    };
    static_assert(sizeof(FloatCoords2D) == 8);

    struct ResourceDescription
    {
        uint32_t type;
        uint32_t format;
        uint32_t width;
        uint32_t height;
        uint32_t depth;
        uint32_t mip_count;
        uint32_t flags;
        uint32_t usage;
    };
    static_assert(sizeof(ResourceDescription) == 32);

    struct Resource
    {
        void* resource;
        ResourceDescription description;
        uint32_t state;
        uint32_t pad;
    };
    static_assert(sizeof(Resource) == 48);

    struct EffectMemoryUsage
    {
        uint64_t total_usage_in_bytes;
        uint64_t aliasable_usage_in_bytes;
    };
    static_assert(sizeof(EffectMemoryUsage) == 16);

    struct AllocationCallbacks
    {
        void* user_data;
        void* alloc;
        void* dealloc;
    };
    static_assert(sizeof(AllocationCallbacks) == 24);

    struct CreateBackendDesc
    {
        ApiHeader header;
        void* device;
    };
    static_assert(sizeof(CreateBackendDesc) == 24);
    static_assert(offsetof(CreateBackendDesc, device) == 0x10);

    struct CreateContextDescUpscale
    {
        ApiHeader header;
        uint32_t flags;
        Dimensions2D max_render_size;
        Dimensions2D max_upscale_size;
        uint32_t pad;
        void* fp_message;
    };
    static_assert(sizeof(CreateContextDescUpscale) == 48);
    static_assert(offsetof(CreateContextDescUpscale, max_render_size) == 0x14);
    static_assert(offsetof(CreateContextDescUpscale, max_upscale_size) == 0x1C);
    static_assert(offsetof(CreateContextDescUpscale, fp_message) == 0x28);

    struct CreateContextDescUpscaleVersion
    {
        ApiHeader header;
        uint32_t version;
        uint32_t pad;
    };
    static_assert(sizeof(CreateContextDescUpscaleVersion) == 24);

    struct OverrideVersionDesc
    {
        ApiHeader header;
        uint64_t version_id;
    };
    static_assert(sizeof(OverrideVersionDesc) == 24);

    struct ConfigureDescGlobalDebug
    {
        ApiHeader header;
        uint64_t effect_id;
        void* fp_message;
        uint32_t debug_level;
        uint32_t pad;
    };
    static_assert(sizeof(ConfigureDescGlobalDebug) == 40);

    struct ConfigureDescGlobalDebug1
    {
        ApiHeader header;
        void* fp_message;
        uint32_t debug_level;
        uint32_t pad;
    };
    static_assert(sizeof(ConfigureDescGlobalDebug1) == 32);

    struct ConfigureDescUpscaleKeyValue
    {
        ApiHeader header;
        uint64_t key;
        uint64_t u64;
        void* ptr;
    };
    static_assert(sizeof(ConfigureDescUpscaleKeyValue) == 40);

    struct QueryDescGetVersions
    {
        ApiHeader header;
        uint64_t create_desc_type;
        void* device;
        uint64_t* output_count;
        uint64_t* version_ids;
        const char** version_names;
    };
    static_assert(sizeof(QueryDescGetVersions) == 56);
    static_assert(offsetof(QueryDescGetVersions, device) == 0x18);
    static_assert(offsetof(QueryDescGetVersions, output_count) == 0x20);
    static_assert(offsetof(QueryDescGetVersions, version_ids) == 0x28);
    static_assert(offsetof(QueryDescGetVersions, version_names) == 0x30);

    struct QueryGetProviderVersion
    {
        ApiHeader header;
        uint64_t version_id;
        const char* version_name;
    };
    static_assert(sizeof(QueryGetProviderVersion) == 32);

    struct QueryDescUpscaleGetUpscaleRatioFromQualityMode
    {
        ApiHeader header;
        uint32_t quality_mode;
        uint32_t pad;
        float* out_upscale_ratio;
    };
    static_assert(sizeof(QueryDescUpscaleGetUpscaleRatioFromQualityMode) == 32);

    struct QueryDescUpscaleGetRenderResolutionFromQualityMode
    {
        ApiHeader header;
        uint32_t display_width;
        uint32_t display_height;
        uint32_t quality_mode;
        uint32_t pad;
        uint32_t* out_render_width;
        uint32_t* out_render_height;
    };
    static_assert(sizeof(QueryDescUpscaleGetRenderResolutionFromQualityMode) == 48);

    struct QueryDescUpscaleGetJitterPhaseCount
    {
        ApiHeader header;
        uint32_t render_width;
        uint32_t display_width;
        int32_t* out_phase_count;
    };
    static_assert(sizeof(QueryDescUpscaleGetJitterPhaseCount) == 32);

    struct QueryDescUpscaleGetJitterOffset
    {
        ApiHeader header;
        int32_t index;
        int32_t phase_count;
        float* out_x;
        float* out_y;
    };
    static_assert(sizeof(QueryDescUpscaleGetJitterOffset) == 40);

    struct QueryDescUpscaleGetGpuMemoryUsage
    {
        ApiHeader header;
        EffectMemoryUsage* gpu_memory_usage_upscaler;
    };
    static_assert(sizeof(QueryDescUpscaleGetGpuMemoryUsage) == 24);

    struct QueryDescUpscaleGetGpuMemoryUsageV2
    {
        ApiHeader header;
        void* device;
        Dimensions2D max_render_size;
        Dimensions2D max_upscale_size;
        uint32_t flags;
        uint32_t pad;
        EffectMemoryUsage* gpu_memory_usage_upscaler;
    };
    static_assert(sizeof(QueryDescUpscaleGetGpuMemoryUsageV2) == 56);
    static_assert(offsetof(QueryDescUpscaleGetGpuMemoryUsageV2, device) == 0x10);
    static_assert(offsetof(QueryDescUpscaleGetGpuMemoryUsageV2, gpu_memory_usage_upscaler) == 0x30);

    struct QueryDescUpscaleGetResourceRequirements
    {
        ApiHeader header;
        uint64_t required_resources;
        uint64_t optional_resources;
    };
    static_assert(sizeof(QueryDescUpscaleGetResourceRequirements) == 32);

    struct DispatchDescUpscale
    {
        ApiHeader header;
        void* command_list;
        Resource color;
        Resource depth;
        Resource motion_vectors;
        Resource exposure;
        Resource reactive;
        Resource transparency_and_composition;
        Resource output;
        FloatCoords2D jitter_offset;
        FloatCoords2D motion_vector_scale;
        Dimensions2D render_size;
        Dimensions2D upscale_size;
        bool enable_sharpening;
        uint8_t pad0[3];
        float sharpness;
        float frame_time_delta;
        float pre_exposure;
        bool reset;
        uint8_t pad1[3];
        float camera_near;
        float camera_far;
        float camera_fov_angle_vertical;
        float view_space_to_meters_factor;
        uint32_t flags;
    };
    static_assert(sizeof(DispatchDescUpscale) == 0x1B0);
    static_assert(offsetof(DispatchDescUpscale, command_list) == 0x10);
    static_assert(offsetof(DispatchDescUpscale, color) == 0x18);
    static_assert(offsetof(DispatchDescUpscale, output) == 0x138);
    static_assert(offsetof(DispatchDescUpscale, jitter_offset) == 0x168);
    static_assert(offsetof(DispatchDescUpscale, render_size) == 0x178);
    static_assert(offsetof(DispatchDescUpscale, upscale_size) == 0x180);
    static_assert(offsetof(DispatchDescUpscale, pre_exposure) == 0x194);
    static_assert(offsetof(DispatchDescUpscale, camera_fov_angle_vertical) == 0x1A4);
    static_assert(offsetof(DispatchDescUpscale, flags) == 0x1AC);

    struct DispatchDescUpscaleGenerateReactiveMask
    {
        ApiHeader header;
        void* command_list;
        Resource color_opaque_only;
        Resource color_pre_upscale;
        Resource out_reactive;
        Dimensions2D render_size;
        float scale;
        float cutoff_threshold;
        float binary_value;
        uint32_t flags;
    };
    static_assert(sizeof(DispatchDescUpscaleGenerateReactiveMask) == 0xC0);

    // Pure upscale math helpers (used by ffxQuery and exposed for unit tests).
    float upscaleRatioFromQualityMode(uint32_t quality_mode) noexcept;
    bool renderResolutionFromQualityMode(uint32_t display_width, uint32_t display_height, uint32_t quality_mode,
                                         uint32_t& out_width, uint32_t& out_height) noexcept;
    int32_t jitterPhaseCount(uint32_t render_width, uint32_t display_width) noexcept;
    float haltonSequence(int32_t index, int32_t base) noexcept;
    bool jitterOffset(int32_t index, int32_t phase_count, float& out_x, float& out_y) noexcept;

    // Pluggable upscaler backend abstraction for noop, passthrough, and future native upscalers.
    struct UpscalerCreateInfo
    {
        void* device{nullptr};
        uint32_t flags{0};
        Dimensions2D max_render_size{};
        Dimensions2D max_upscale_size{};
        uint32_t api_version{0};
        uint64_t override_version_id{0};
    };

    struct UpscalerDispatchInfo
    {
        void* command_list{nullptr};
        Resource color{};
        Resource depth{};
        Resource motion_vectors{};
        Resource exposure{};
        Resource reactive{};
        Resource transparency_and_composition{};
        Resource output{};
        FloatCoords2D jitter_offset{};
        FloatCoords2D motion_vector_scale{};
        Dimensions2D render_size{};
        Dimensions2D upscale_size{};
        bool enable_sharpening{false};
        float sharpness{0.0f};
        float frame_time_delta{0.0f};
        float pre_exposure{1.0f};
        bool reset{false};
        float camera_near{0.0f};
        float camera_far{0.0f};
        float camera_fov_angle_vertical{0.0f};
        float view_space_to_meters_factor{1.0f};
        uint32_t flags{0};
    };

    struct UpscalerResourceRequirements
    {
        uint64_t required{kQueryResourceInputColor};
        uint64_t optional{kQueryResourceInputDepth | kQueryResourceInputMotionVectors | kQueryResourceInputExposure |
                          kQueryResourceInputReactiveMask | kQueryResourceInputTransparencyComposition};
    };

    class UpscalerBackend
    {
      public:
        virtual ~UpscalerBackend() = default;

        virtual const char* name() const noexcept = 0;
        virtual uint64_t versionId() const noexcept = 0;
        virtual const char* versionName() const noexcept = 0;

        virtual ReturnCode initialize(const UpscalerCreateInfo& info) = 0;
        virtual ReturnCode configureKeyValue(uint64_t key, uint64_t u64_val, void* ptr_val) = 0;
        virtual EffectMemoryUsage queryGpuMemoryUsage(const UpscalerCreateInfo& info) const noexcept = 0;
        virtual UpscalerResourceRequirements resourceRequirements() const noexcept = 0;
        virtual ReturnCode dispatchUpscale(const UpscalerDispatchInfo& info) = 0;
        virtual ReturnCode dispatchGenerateReactiveMask(const DispatchDescUpscaleGenerateReactiveMask& desc) = 0;
    };

    std::unique_ptr<UpscalerBackend> createUpscalerBackend(UpscalerMode mode);
} // namespace ame::xbox::fidelityfx
