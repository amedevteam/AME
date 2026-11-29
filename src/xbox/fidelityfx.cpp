// Opt-in HLE implementation of amd_fidelityfx_loader_xbox.dll (FidelityFX API v2).

#include "xbox/fidelityfx.hpp"

#include "common/log.hpp"
#include "xbox/d3d12/texture_blit.hpp"
#include "xbox/hle_modules.hpp"

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace ame::xbox::fidelityfx
{
    namespace
    {
        struct KeyValueEntry
        {
            uint64_t u64{0};
            void* ptr{nullptr};
        };

        // Maps concrete FfxApiSurfaceFormat values to DXGI_FORMAT values for view-format disambiguation
        // on TYPELESS resources; returns 0 for UNKNOWN / *_TYPELESS so the resource's own format is used.
        uint32_t dxgiFormatFromFfxSurfaceFormat(uint32_t ffx_format) noexcept
        {
            switch (ffx_format)
            {
            case 2u: return 3u;   // R32G32B32A32_UINT
            case 3u: return 2u;   // R32G32B32A32_FLOAT
            case 4u: return 10u;  // R16G16B16A16_FLOAT
            case 5u: return 6u;   // R32G32B32_FLOAT
            case 6u: return 16u;  // R32G32_FLOAT
            case 7u: return 62u;  // R8_UINT
            case 8u: return 42u;  // R32_UINT
            case 10u: return 28u; // R8G8B8A8_UNORM
            case 11u: return 31u; // R8G8B8A8_SNORM
            case 12u: return 29u; // R8G8B8A8_UNORM_SRGB
            case 14u: return 87u; // B8G8R8A8_UNORM
            case 15u: return 91u; // B8G8R8A8_UNORM_SRGB
            case 16u: return 26u; // R11G11B10_FLOAT
            case 17u: return 24u; // R10G10B10A2_UNORM
            case 18u: return 34u; // R16G16_FLOAT
            case 19u: return 36u; // R16G16_UINT
            case 20u: return 38u; // R16G16_SINT
            case 21u: return 54u; // R16_FLOAT
            case 22u: return 57u; // R16_UINT
            case 23u: return 56u; // R16_UNORM
            case 24u: return 58u; // R16_SNORM
            case 25u: return 61u; // R8_UNORM
            case 26u: return 49u; // R8G8_UNORM
            case 27u: return 50u; // R8G8_UINT
            case 28u: return 41u; // R32_FLOAT
            case 29u: return 67u; // R9G9B9E5_SHAREDEXP
            case 38u: return 17u; // R32G32_UINT
            case 39u: return 63u; // R8_SNORM
            default: return 0u;
            }
        }

        bool isBackendDescType(uint64_t type) noexcept
        {
            return type == kDescTypeBackendDx12 || type == kDescTypeBackendXboxLegacy || type == kDescTypeBackendXbox;
        }

        bool isBackendAllocCallbacksType(uint64_t type) noexcept
        {
            return type == kDescTypeBackendDx12AllocCallbacks || type == kDescTypeBackendXboxLegacyAllocCallbacks ||
                   type == kDescTypeBackendXboxAllocCallbacks;
        }

        class NoopUpscalerBackend final : public UpscalerBackend
        {
          public:
            const char* name() const noexcept override { return "noop"; }
            uint64_t versionId() const noexcept override { return 0x414D450004010101ULL; }
            const char* versionName() const noexcept override { return "4.1.1 (ame noop)"; }

            ReturnCode initialize(const UpscalerCreateInfo& info) override
            {
                create_info_ = info;
                return kReturnOk;
            }

            ReturnCode configureKeyValue(uint64_t key, uint64_t u64_val, void* ptr_val) override
            {
                key_values_[key] = KeyValueEntry{u64_val, ptr_val};
                return kReturnOk;
            }

            EffectMemoryUsage queryGpuMemoryUsage(const UpscalerCreateInfo& /*info*/) const noexcept override
            {
                return EffectMemoryUsage{0u, 0u};
            }

            UpscalerResourceRequirements resourceRequirements() const noexcept override { return {}; }

            ReturnCode dispatchUpscale(const UpscalerDispatchInfo& info) override
            {
                if (!logged_first_dispatch_.exchange(true))
                {
                    AME_LOG_INFO("fidelityfx",
                                 "HLE upscaler (noop) first dispatch: render=%ux%u upscale=%ux%u color_fmt=%u out_fmt=%u",
                                 info.render_size.width, info.render_size.height, info.upscale_size.width,
                                 info.upscale_size.height, info.color.description.format,
                                 info.output.description.format);
                }
                return kReturnOk;
            }

            ReturnCode dispatchGenerateReactiveMask(const DispatchDescUpscaleGenerateReactiveMask& /*desc*/) override
            {
                return kReturnOk;
            }

          private:
            UpscalerCreateInfo create_info_{};
            std::unordered_map<uint64_t, KeyValueEntry> key_values_{};
            std::atomic<bool> logged_first_dispatch_{false};
        };

        class PassthroughUpscalerBackend final : public UpscalerBackend
        {
          public:
            const char* name() const noexcept override { return "passthrough"; }
            uint64_t versionId() const noexcept override { return 0x414D450004010102ULL; }
            const char* versionName() const noexcept override { return "4.1.1 (ame passthrough)"; }

            ReturnCode initialize(const UpscalerCreateInfo& info) override
            {
                create_info_ = info;
                return kReturnOk;
            }

            ReturnCode configureKeyValue(uint64_t key, uint64_t u64_val, void* ptr_val) override
            {
                key_values_[key] = KeyValueEntry{u64_val, ptr_val};
                return kReturnOk;
            }

            EffectMemoryUsage queryGpuMemoryUsage(const UpscalerCreateInfo& /*info*/) const noexcept override
            {
                return EffectMemoryUsage{0u, 0u};
            }

            UpscalerResourceRequirements resourceRequirements() const noexcept override { return {}; }

            ReturnCode dispatchUpscale(const UpscalerDispatchInfo& info) override
            {
                if (!logged_first_dispatch_.exchange(true))
                {
                    AME_LOG_INFO("fidelityfx",
                                 "HLE upscaler (passthrough) first dispatch: render=%ux%u -> upscale=%ux%u "
                                 "color_fmt=%u out_fmt=%u",
                                 info.render_size.width, info.render_size.height, info.upscale_size.width,
                                 info.upscale_size.height, info.color.description.format,
                                 info.output.description.format);
                }

                d3d12::TextureBlitRequest req{};
                req.command_list = info.command_list;
                req.src_resource = info.color.resource;
                req.dst_resource = info.output.resource;
                req.src_width = info.render_size.width;
                req.src_height = info.render_size.height;
                req.dst_width = info.upscale_size.width;
                req.dst_height = info.upscale_size.height;
                req.src_dxgi_format = dxgiFormatFromFfxSurfaceFormat(info.color.description.format);
                req.dst_dxgi_format = dxgiFormatFromFfxSurfaceFormat(info.output.description.format);
                if (!d3d12::recordTextureBlit(req))
                {
                    return kReturnErrorRuntimeError;
                }
                return kReturnOk;
            }

            ReturnCode dispatchGenerateReactiveMask(const DispatchDescUpscaleGenerateReactiveMask& /*desc*/) override
            {
                return kReturnOk;
            }

          private:
            UpscalerCreateInfo create_info_{};
            std::unordered_map<uint64_t, KeyValueEntry> key_values_{};
            std::atomic<bool> logged_first_dispatch_{false};
        };

        struct UpscalerContext
        {
            std::mutex mutex{};
            UpscalerCreateInfo create_info{};
            std::unique_ptr<UpscalerBackend> backend{};
            void* debug_callback{nullptr};
            uint32_t debug_level{0};
        };

        struct GlobalState
        {
            std::mutex mutex{};
            UpscalerMode active_mode{UpscalerMode::native};
            std::unordered_map<void*, std::shared_ptr<UpscalerContext>> contexts{};
            void* global_debug_callback{nullptr};
            uint32_t global_debug_level{0};
        };

        GlobalState& globalState()
        {
            static GlobalState state;
            return state;
        }

        UpscalerMode activeMode() noexcept
        {
            GlobalState& st = globalState();
            std::lock_guard lock(st.mutex);
            return st.active_mode;
        }

        std::shared_ptr<UpscalerContext> findContext(void* const* context_ptr)
        {
            if (!context_ptr || !*context_ptr)
            {
                return nullptr;
            }
            GlobalState& st = globalState();
            std::lock_guard lock(st.mutex);
            auto it = st.contexts.find(*context_ptr);
            return it != st.contexts.end() ? it->second : nullptr;
        }

        // Exported FidelityFX API v2 C entry points (Windows x64 ABI).
        ReturnCode AME_WINABI ffxCreateContextImpl(void** context, ApiHeader* desc,
                                                   const AllocationCallbacks* /*mem_cb*/)
        {
            if (!context || !desc)
            {
                return kReturnErrorParameter;
            }
            *context = nullptr;

            const CreateContextDescUpscale* upscale_desc = nullptr;
            bool backend_found = false;
            UpscalerCreateInfo create_info{};

            for (const ApiHeader* it = desc; it != nullptr; it = it->next)
            {
                if (it->type == kDescTypeCreateUpscale)
                {
                    if (upscale_desc)
                    {
                        return kReturnError;
                    }
                    upscale_desc = reinterpret_cast<const CreateContextDescUpscale*>(it);
                    create_info.flags = upscale_desc->flags;
                    create_info.max_render_size = upscale_desc->max_render_size;
                    create_info.max_upscale_size = upscale_desc->max_upscale_size;
                }
                else if (isBackendDescType(it->type))
                {
                    if (backend_found)
                    {
                        return kReturnError;
                    }
                    backend_found = true;
                    const auto* backend_desc = reinterpret_cast<const CreateBackendDesc*>(it);
                    if (!backend_desc->device)
                    {
                        return kReturnErrorParameter;
                    }
                    create_info.device = backend_desc->device;
                }
                else if (isBackendAllocCallbacksType(it->type))
                {
                    // Accepted and ignored; HLE stub does not allocate guest GPU scratch buffers.
                }
                else if (it->type == kDescTypeOverrideVersion)
                {
                    const auto* override_desc = reinterpret_cast<const OverrideVersionDesc*>(it);
                    create_info.override_version_id = override_desc->version_id;
                }
                else if (it->type == kDescTypeCreateUpscaleVersion)
                {
                    const auto* ver_desc = reinterpret_cast<const CreateContextDescUpscaleVersion*>(it);
                    create_info.api_version = ver_desc->version;
                }
                else
                {
                    AME_LOG_DEBUG("fidelityfx", "ffxCreateContext: ignoring optional descriptor type 0x%llX",
                                  static_cast<unsigned long long>(it->type));
                }
            }

            if (!upscale_desc)
            {
                return kReturnErrorUnknownDescType;
            }

            const UpscalerMode mode = activeMode();
            auto backend = createUpscalerBackend(mode);
            if (!backend)
            {
                return kReturnNoProvider;
            }

            const ReturnCode init_rc = backend->initialize(create_info);
            if (init_rc != kReturnOk)
            {
                return init_rc;
            }

            auto ctx = std::make_shared<UpscalerContext>();
            ctx->create_info = create_info;
            ctx->backend = std::move(backend);
            ctx->debug_callback = upscale_desc->fp_message;

            void* handle = ctx.get();
            {
                GlobalState& st = globalState();
                std::lock_guard lock(st.mutex);
                st.contexts.emplace(handle, ctx);
            }
            *context = handle;

            AME_LOG_INFO("fidelityfx",
                         "ffxCreateContext: mode=%s max_render=%ux%u max_upscale=%ux%u flags=0x%X device=%p",
                         ctx->backend->name(), create_info.max_render_size.width, create_info.max_render_size.height,
                         create_info.max_upscale_size.width, create_info.max_upscale_size.height, create_info.flags,
                         create_info.device);
            return kReturnOk;
        }

        ReturnCode AME_WINABI ffxDestroyContextImpl(void** context, const AllocationCallbacks* /*mem_cb*/)
        {
            if (!context || !*context)
            {
                return kReturnErrorParameter;
            }
            std::shared_ptr<UpscalerContext> removed;
            {
                GlobalState& st = globalState();
                std::lock_guard lock(st.mutex);
                auto it = st.contexts.find(*context);
                if (it == st.contexts.end())
                {
                    return kReturnErrorParameter;
                }
                removed = std::move(it->second);
                st.contexts.erase(it);
            }
            *context = nullptr;
            return kReturnOk;
        }

        ReturnCode AME_WINABI ffxConfigureImpl(void** context, const ApiHeader* desc)
        {
            if (!desc)
            {
                return kReturnErrorParameter;
            }

            switch (desc->type)
            {
            case kDescTypeConfigureGlobalDebug: {
                const auto* cfg = reinterpret_cast<const ConfigureDescGlobalDebug*>(desc);
                if (context)
                {
                    auto ctx = findContext(context);
                    if (!ctx)
                    {
                        return kReturnErrorParameter;
                    }
                    std::lock_guard lock(ctx->mutex);
                    ctx->debug_callback = cfg->fp_message;
                    ctx->debug_level = cfg->debug_level;
                }
                else
                {
                    GlobalState& st = globalState();
                    std::lock_guard lock(st.mutex);
                    st.global_debug_callback = cfg->fp_message;
                    st.global_debug_level = cfg->debug_level;
                }
                return kReturnOk;
            }
            case kDescTypeConfigureGlobalDebug1: {
                const auto* cfg = reinterpret_cast<const ConfigureDescGlobalDebug1*>(desc);
                if (context)
                {
                    auto ctx = findContext(context);
                    if (!ctx)
                    {
                        return kReturnErrorParameter;
                    }
                    std::lock_guard lock(ctx->mutex);
                    ctx->debug_callback = cfg->fp_message;
                    ctx->debug_level = cfg->debug_level;
                }
                else
                {
                    GlobalState& st = globalState();
                    std::lock_guard lock(st.mutex);
                    st.global_debug_callback = cfg->fp_message;
                    st.global_debug_level = cfg->debug_level;
                }
                return kReturnOk;
            }
            case kDescTypeConfigureUpscaleKeyValue: {
                auto ctx = findContext(context);
                if (!ctx)
                {
                    return kReturnErrorParameter;
                }
                const auto* kv = reinterpret_cast<const ConfigureDescUpscaleKeyValue*>(desc);
                std::lock_guard lock(ctx->mutex);
                return ctx->backend->configureKeyValue(kv->key, kv->u64, kv->ptr);
            }
            default: return kReturnErrorUnknownDescType;
            }
        }

        ReturnCode AME_WINABI ffxQueryImpl(void** context, ApiHeader* desc)
        {
            if (!desc)
            {
                return kReturnErrorParameter;
            }

            std::shared_ptr<UpscalerContext> ctx;
            if (context)
            {
                ctx = findContext(context);
                if (!ctx)
                {
                    return kReturnErrorParameter;
                }
            }

            switch (desc->type)
            {
            case kDescTypeQueryGetVersions: {
                auto* q = reinterpret_cast<QueryDescGetVersions*>(desc);
                if (!q->output_count)
                {
                    return kReturnErrorParameter;
                }
                if ((q->create_desc_type & kEffectMask) != kEffectIdUpscale)
                {
                    *q->output_count = 0u;
                    return kReturnOk;
                }
                auto temp_backend = ctx ? nullptr : createUpscalerBackend(activeMode());
                const UpscalerBackend* backend = ctx ? ctx->backend.get() : temp_backend.get();
                if (!backend)
                {
                    *q->output_count = 0u;
                    return kReturnNoProvider;
                }
                const uint64_t capacity = *q->output_count;
                if (capacity == 0u || (!q->version_ids && !q->version_names))
                {
                    *q->output_count = 1u;
                    return kReturnOk;
                }
                if (q->version_ids)
                {
                    q->version_ids[0] = backend->versionId();
                }
                if (q->version_names)
                {
                    q->version_names[0] = backend->versionName();
                }
                *q->output_count = 1u;
                return kReturnOk;
            }
            case kDescTypeQueryGetProviderVersion: {
                if (!ctx)
                {
                    return kReturnErrorParameter;
                }
                auto* q = reinterpret_cast<QueryGetProviderVersion*>(desc);
                q->version_id = ctx->backend->versionId();
                q->version_name = ctx->backend->versionName();
                return kReturnOk;
            }
            case kDescTypeQueryUpscaleRatioFromQualityMode: {
                auto* q = reinterpret_cast<QueryDescUpscaleGetUpscaleRatioFromQualityMode*>(desc);
                if (q->out_upscale_ratio)
                {
                    *q->out_upscale_ratio = upscaleRatioFromQualityMode(q->quality_mode);
                }
                return kReturnOk;
            }
            case kDescTypeQueryUpscaleRenderResolutionFromQualityMode: {
                auto* q = reinterpret_cast<QueryDescUpscaleGetRenderResolutionFromQualityMode*>(desc);
                uint32_t rw = 0u;
                uint32_t rh = 0u;
                if (!renderResolutionFromQualityMode(q->display_width, q->display_height, q->quality_mode, rw, rh))
                {
                    if (q->out_render_width)
                    {
                        *q->out_render_width = 0u;
                    }
                    if (q->out_render_height)
                    {
                        *q->out_render_height = 0u;
                    }
                    return kReturnErrorParameter;
                }
                if (q->out_render_width)
                {
                    *q->out_render_width = rw;
                }
                if (q->out_render_height)
                {
                    *q->out_render_height = rh;
                }
                return kReturnOk;
            }
            case kDescTypeQueryUpscaleJitterPhaseCount: {
                auto* q = reinterpret_cast<QueryDescUpscaleGetJitterPhaseCount*>(desc);
                if (q->render_width == 0u)
                {
                    if (q->out_phase_count)
                    {
                        *q->out_phase_count = 0;
                    }
                    return kReturnErrorParameter;
                }
                if (q->out_phase_count)
                {
                    *q->out_phase_count = jitterPhaseCount(q->render_width, q->display_width);
                }
                return kReturnOk;
            }
            case kDescTypeQueryUpscaleJitterOffset: {
                auto* q = reinterpret_cast<QueryDescUpscaleGetJitterOffset*>(desc);
                float jx = 0.0f;
                float jy = 0.0f;
                if (!jitterOffset(q->index, q->phase_count, jx, jy))
                {
                    if (q->out_x)
                    {
                        *q->out_x = 0.0f;
                    }
                    if (q->out_y)
                    {
                        *q->out_y = 0.0f;
                    }
                    return kReturnErrorParameter;
                }
                if (q->out_x)
                {
                    *q->out_x = jx;
                }
                if (q->out_y)
                {
                    *q->out_y = jy;
                }
                return kReturnOk;
            }
            case kDescTypeQueryUpscaleGpuMemoryUsage: {
                if (!ctx)
                {
                    return kReturnErrorParameter;
                }
                auto* q = reinterpret_cast<QueryDescUpscaleGetGpuMemoryUsage*>(desc);
                if (!q->gpu_memory_usage_upscaler)
                {
                    return kReturnErrorParameter;
                }
                *q->gpu_memory_usage_upscaler = ctx->backend->queryGpuMemoryUsage(ctx->create_info);
                return kReturnOk;
            }
            case kDescTypeQueryUpscaleGpuMemoryUsageV2: {
                auto* q = reinterpret_cast<QueryDescUpscaleGetGpuMemoryUsageV2*>(desc);
                if (!q->gpu_memory_usage_upscaler)
                {
                    return kReturnErrorParameter;
                }
                auto temp_backend = ctx ? nullptr : createUpscalerBackend(activeMode());
                const UpscalerBackend* backend = ctx ? ctx->backend.get() : temp_backend.get();
                if (!backend)
                {
                    *q->gpu_memory_usage_upscaler = EffectMemoryUsage{0u, 0u};
                    return kReturnNoProvider;
                }
                UpscalerCreateInfo info{};
                info.device = q->device;
                info.max_render_size = q->max_render_size;
                info.max_upscale_size = q->max_upscale_size;
                info.flags = q->flags;
                *q->gpu_memory_usage_upscaler = backend->queryGpuMemoryUsage(info);
                return kReturnOk;
            }
            case kDescTypeQueryUpscaleResourceRequirements: {
                auto* q = reinterpret_cast<QueryDescUpscaleGetResourceRequirements*>(desc);
                auto temp_backend = ctx ? nullptr : createUpscalerBackend(activeMode());
                const UpscalerBackend* backend = ctx ? ctx->backend.get() : temp_backend.get();
                if (!backend)
                {
                    return kReturnNoProvider;
                }
                const UpscalerResourceRequirements reqs = backend->resourceRequirements();
                q->required_resources = reqs.required;
                q->optional_resources = reqs.optional;
                return kReturnOk;
            }
            default: return kReturnErrorUnknownDescType;
            }
        }

        ReturnCode AME_WINABI ffxDispatchImpl(void** context, const ApiHeader* desc)
        {
            if (!desc)
            {
                return kReturnErrorParameter;
            }
            auto ctx = findContext(context);
            if (!ctx)
            {
                return kReturnErrorParameter;
            }

            switch (desc->type)
            {
            case kDescTypeDispatchUpscale: {
                const auto* d = reinterpret_cast<const DispatchDescUpscale*>(desc);
                if (!d->command_list || !d->color.resource || !d->output.resource)
                {
                    return kReturnErrorParameter;
                }
                if ((d->upscale_size.width == 0u) != (d->upscale_size.height == 0u))
                {
                    return kReturnErrorParameter;
                }

                UpscalerDispatchInfo info{};
                info.command_list = d->command_list;
                info.color = d->color;
                info.depth = d->depth;
                info.motion_vectors = d->motion_vectors;
                info.exposure = d->exposure;
                info.reactive = d->reactive;
                info.transparency_and_composition = d->transparency_and_composition;
                info.output = d->output;
                info.jitter_offset = d->jitter_offset;
                info.motion_vector_scale = d->motion_vector_scale;
                info.render_size = d->render_size;
                if (info.render_size.width == 0u)
                {
                    info.render_size.width =
                        d->color.description.width ? d->color.description.width : ctx->create_info.max_render_size.width;
                }
                if (info.render_size.height == 0u)
                {
                    info.render_size.height = d->color.description.height ? d->color.description.height
                                                                          : ctx->create_info.max_render_size.height;
                }
                if (d->upscale_size.width != 0u && d->upscale_size.height != 0u)
                {
                    info.upscale_size = d->upscale_size;
                }
                else if (ctx->create_info.max_upscale_size.width != 0u && ctx->create_info.max_upscale_size.height != 0u)
                {
                    info.upscale_size = ctx->create_info.max_upscale_size;
                }
                else
                {
                    info.upscale_size = Dimensions2D{d->output.description.width, d->output.description.height};
                }
                info.enable_sharpening = d->enable_sharpening;
                info.sharpness = d->sharpness;
                info.frame_time_delta = d->frame_time_delta;
                info.pre_exposure = d->pre_exposure;
                info.reset = d->reset;
                info.camera_near = d->camera_near;
                info.camera_far = d->camera_far;
                info.camera_fov_angle_vertical = d->camera_fov_angle_vertical;
                info.view_space_to_meters_factor = d->view_space_to_meters_factor;
                info.flags = d->flags;

                std::lock_guard lock(ctx->mutex);
                return ctx->backend->dispatchUpscale(info);
            }
            case kDescTypeDispatchUpscaleGenerateReactiveMask: {
                const auto* d = reinterpret_cast<const DispatchDescUpscaleGenerateReactiveMask*>(desc);
                if (!d->command_list)
                {
                    return kReturnErrorParameter;
                }
                std::lock_guard lock(ctx->mutex);
                return ctx->backend->dispatchGenerateReactiveMask(*d);
            }
            default: return kReturnErrorUnknownDescType;
            }
        }
    } // namespace

    std::optional<UpscalerMode> parseUpscalerMode(std::string_view value) noexcept
    {
        while (!value.empty() && std::isspace(static_cast<unsigned char>(value.front())))
        {
            value.remove_prefix(1);
        }
        while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back())))
        {
            value.remove_suffix(1);
        }
        if (value.empty())
        {
            return UpscalerMode::native;
        }
        std::string lower;
        lower.reserve(value.size());
        for (char c : value)
        {
            lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
        if (lower == "native")
        {
            return UpscalerMode::native;
        }
        if (lower == "noop")
        {
            return UpscalerMode::noop;
        }
        if (lower == "passthrough")
        {
            return UpscalerMode::passthrough;
        }
        return std::nullopt;
    }

    UpscalerMode upscalerModeFromEnv() noexcept
    {
        const char* raw = std::getenv("AME_UPSCALER");
        if (!raw || !*raw)
        {
            return UpscalerMode::native;
        }
        if (const auto parsed = parseUpscalerMode(raw))
        {
            return *parsed;
        }
        AME_LOG_WARN("fidelityfx", "Unknown AME_UPSCALER='%s' (expected native|noop|passthrough); using native", raw);
        return UpscalerMode::native;
    }

    const char* upscalerModeName(UpscalerMode mode) noexcept
    {
        switch (mode)
        {
        case UpscalerMode::native: return "native";
        case UpscalerMode::noop: return "noop";
        case UpscalerMode::passthrough: return "passthrough";
        }
        return "native";
    }

    float upscaleRatioFromQualityMode(uint32_t quality_mode) noexcept
    {
        switch (quality_mode)
        {
        case kQualityModeNativeAa: return 1.0f;
        case kQualityModeQuality: return 1.5f;
        case kQualityModeBalanced: return 1.7f;
        case kQualityModePerformance: return 2.0f;
        case kQualityModeUltraPerformance: return 3.0f;
        default: return 0.0f;
        }
    }

    bool renderResolutionFromQualityMode(uint32_t display_width, uint32_t display_height, uint32_t quality_mode,
                                         uint32_t& out_width, uint32_t& out_height) noexcept
    {
        const float ratio = upscaleRatioFromQualityMode(quality_mode);
        if (ratio <= 0.0f)
        {
            out_width = 0u;
            out_height = 0u;
            return false;
        }
        out_width = static_cast<uint32_t>(static_cast<float>(display_width) / ratio);
        out_height = static_cast<uint32_t>(static_cast<float>(display_height) / ratio);
        return true;
    }

    int32_t jitterPhaseCount(uint32_t render_width, uint32_t display_width) noexcept
    {
        if (render_width == 0u)
        {
            return 0;
        }
        const float scale = static_cast<float>(display_width) / static_cast<float>(render_width);
        return static_cast<int32_t>(8.0f * scale * scale);
    }

    float haltonSequence(int32_t index, int32_t base) noexcept
    {
        if (base <= 1 || index <= 0)
        {
            return 0.0f;
        }
        float factor = 1.0f;
        float result = 0.0f;
        for (int32_t i = index; i > 0; i /= base)
        {
            factor /= static_cast<float>(base);
            result += factor * static_cast<float>(i % base);
        }
        return result;
    }

    bool jitterOffset(int32_t index, int32_t phase_count, float& out_x, float& out_y) noexcept
    {
        if (phase_count <= 0)
        {
            out_x = 0.0f;
            out_y = 0.0f;
            return false;
        }
        int32_t wrapped = index % phase_count;
        if (wrapped < 0)
        {
            wrapped += phase_count;
        }
        const int32_t sample_index = wrapped + 1;
        out_x = haltonSequence(sample_index, 2) - 0.5f;
        out_y = haltonSequence(sample_index, 3) - 0.5f;
        return true;
    }

    std::unique_ptr<UpscalerBackend> createUpscalerBackend(UpscalerMode mode)
    {
        switch (mode)
        {
        case UpscalerMode::noop: return std::make_unique<NoopUpscalerBackend>();
        case UpscalerMode::passthrough: return std::make_unique<PassthroughUpscalerBackend>();
        case UpscalerMode::native: break;
        }
        return nullptr;
    }
} // namespace ame::xbox::fidelityfx

namespace ame::xbox
{
    void registerFidelityfxExports(HleRegistry& reg)
    {
        const fidelityfx::UpscalerMode mode = fidelityfx::upscalerModeFromEnv();
        {
            fidelityfx::GlobalState& st = fidelityfx::globalState();
            std::lock_guard lock(st.mutex);
            st.active_mode = mode;
        }
        if (mode == fidelityfx::UpscalerMode::native)
        {
            return;
        }

        constexpr std::string_view kDll = "amd_fidelityfx_loader_xbox.dll";
        reg.registerExport(kDll, "ffxConfigure", entryAddr<&fidelityfx::ffxConfigureImpl>(), 1);
        reg.registerExport(kDll, "ffxCreateContext", entryAddr<&fidelityfx::ffxCreateContextImpl>(), 2);
        reg.registerExport(kDll, "ffxDestroyContext", entryAddr<&fidelityfx::ffxDestroyContextImpl>(), 3);
        reg.registerExport(kDll, "ffxDispatch", entryAddr<&fidelityfx::ffxDispatchImpl>(), 4);
        reg.registerExport(kDll, "ffxQuery", entryAddr<&fidelityfx::ffxQueryImpl>(), 5);

        AME_LOG_INFO("fidelityfx", "Registered HLE %s (AME_UPSCALER=%s)", "amd_fidelityfx_loader_xbox.dll",
                     fidelityfx::upscalerModeName(mode));
    }

    void fidelityfxShutdown() noexcept
    {
        fidelityfx::GlobalState& st = fidelityfx::globalState();
        std::lock_guard lock(st.mutex);
        st.contexts.clear();
        st.global_debug_callback = nullptr;
        st.global_debug_level = 0u;
    }
} // namespace ame::xbox
