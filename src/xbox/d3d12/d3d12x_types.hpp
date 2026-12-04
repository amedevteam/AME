#pragma once

// d3d12_xs.h structures and guest-visible object layouts.

#include <cstddef>
#include <cstdint>

namespace ame::xbox::d3d12
{
    using GpuVa = uint64_t; // D3D12_GPU_VIRTUAL_ADDRESS; equal to the guest CPU VA on the console's UMA

    enum : uint32_t
    {
        kCommandListTypeDirect = 0,
        kCommandListTypeBundle = 1,
        kCommandListTypeCompute = 2,
        kCommandListTypeCopy = 3,
        kCommandListTypeXboxDma = 16,
    };

    enum : uint32_t
    {
        kDescriptorHeapTypeCbvSrvUav = 0,
        kDescriptorHeapTypeSampler = 1,
        kDescriptorHeapTypeRtv = 2,
        kDescriptorHeapTypeDsv = 3,
        kDescriptorHeapTypeXboxSamplerUnbounded = 4,
    };
    constexpr uint32_t kDescriptorHeapFlagShaderVisible = 0x1;

    // D3D12XBOX_DESCRIPTOR_*_SIZE_IN_OWORDS * 16.
    constexpr uint32_t kSrvUavCbvDescriptorBytes = 2 * 16;
    constexpr uint32_t kSamplerDescriptorBytes = 1 * 16;
    constexpr uint32_t kRtvDescriptorBytes = 7 * 16;
    constexpr uint32_t kDsvDescriptorBytes = 8 * 16;

    enum : uint32_t
    {
        kRootParameterTypeDescriptorTable = 0,
        kRootParameterType32BitConstants = 1,
        kRootParameterTypeCbv = 2,
        kRootParameterTypeSrv = 3,
        kRootParameterTypeUav = 4,
    };

    enum : uint32_t
    {
        kDescriptorRangeTypeSrv = 0,
        kDescriptorRangeTypeUav = 1,
        kDescriptorRangeTypeCbv = 2,
        kDescriptorRangeTypeSampler = 3,
    };

    enum : uint32_t
    {
        kRootSignatureVersion1_0 = 0x1,
        kRootSignatureVersion1_1 = 0x2,
    };

    enum : uint32_t
    {
        kResourceDimensionUnknown = 0,
        kResourceDimensionBuffer = 1,
        kResourceDimensionTexture1D = 2,
        kResourceDimensionTexture2D = 3,
        kResourceDimensionTexture3D = 4,
    };

    enum : uint32_t // D3D12_RESOURCE_FLAGS
    {
        kResourceFlagAllowRenderTarget = 0x1,
        kResourceFlagAllowDepthStencil = 0x2,
        kResourceFlagAllowUnorderedAccess = 0x4,
        kResourceFlagDenyShaderResource = 0x8,
    };

    enum : uint32_t
    {
        kResourceBarrierTypeTransition = 0,
        kResourceBarrierTypeAliasing = 1,
        kResourceBarrierTypeUav = 2,
    };

    enum : uint32_t
    {
        kSrvDimensionBuffer = 1,
        kUavDimensionBuffer = 1,
        kBufferViewFlagRaw = 0x1, // D3D12_BUFFER_SRV_FLAG_RAW == D3D12_BUFFER_UAV_FLAG_RAW
    };

    struct CpuDescriptorHandle
    {
        uint64_t ptr; // SIZE_T
    };
    static_assert(sizeof(CpuDescriptorHandle) == 8);

    struct GpuDescriptorHandle
    {
        uint64_t ptr;
    };
    static_assert(sizeof(GpuDescriptorHandle) == 8);

    struct CommandQueueDesc // D3D12_COMMAND_QUEUE_DESC
    {
        uint32_t type;
        int32_t priority;
        uint32_t flags;
        uint32_t node_mask;
    };
    static_assert(sizeof(CommandQueueDesc) == 16);

    struct XboxCommandQueueDesc // D3D12XBOX_COMMAND_QUEUE_DESC
    {
        uint32_t type;
        uint32_t flags;
        uint32_t engine_or_pipe_index;
        uint32_t queue_index;
    };
    static_assert(sizeof(XboxCommandQueueDesc) == 16);

    struct QueryHeapDesc // D3D12_QUERY_HEAP_DESC
    {
        uint32_t type;
        uint32_t count;
        uint32_t node_mask;
    };
    static_assert(sizeof(QueryHeapDesc) == 12);

    struct DescriptorHeapDesc // D3D12_DESCRIPTOR_HEAP_DESC
    {
        uint32_t type;
        uint32_t num_descriptors;
        uint32_t flags;
        uint32_t node_mask;
    };
    static_assert(sizeof(DescriptorHeapDesc) == 16);

    struct ShaderBytecode // D3D12_SHADER_BYTECODE
    {
        uint64_t bytecode; // const void*
        uint64_t length;   // SIZE_T
    };
    static_assert(sizeof(ShaderBytecode) == 16);

    struct CachedPipelineState // D3D12_CACHED_PIPELINE_STATE
    {
        uint64_t blob;
        uint64_t size;
    };
    static_assert(sizeof(CachedPipelineState) == 16);

    struct ComputePipelineStateDesc // D3D12_COMPUTE_PIPELINE_STATE_DESC
    {
        uint64_t root_signature; // ID3D12RootSignature*
        ShaderBytecode cs;
        uint32_t node_mask;
        uint32_t pad0;
        CachedPipelineState cached_pso;
        uint32_t flags;
        uint32_t pad1;
    };
    static_assert(sizeof(ComputePipelineStateDesc) == 56);
    static_assert(offsetof(ComputePipelineStateDesc, cs) == 8);
    static_assert(offsetof(ComputePipelineStateDesc, node_mask) == 24);
    static_assert(offsetof(ComputePipelineStateDesc, cached_pso) == 32);
    static_assert(offsetof(ComputePipelineStateDesc, flags) == 48);

    struct SampleDesc // DXGI_SAMPLE_DESC
    {
        uint32_t count;
        uint32_t quality;
    };

    struct ResourceDesc // D3D12_RESOURCE_DESC
    {
        uint32_t dimension;
        uint32_t pad0;
        uint64_t alignment;
        uint64_t width;
        uint32_t height;
        uint16_t depth_or_array_size;
        uint16_t mip_levels;
        uint32_t format; // DXGI_FORMAT
        SampleDesc sample;
        uint32_t layout;
        uint32_t flags;
    };
    static_assert(sizeof(ResourceDesc) == 56);
    static_assert(offsetof(ResourceDesc, alignment) == 8);
    static_assert(offsetof(ResourceDesc, width) == 16);
    static_assert(offsetof(ResourceDesc, height) == 24);
    static_assert(offsetof(ResourceDesc, depth_or_array_size) == 28);
    static_assert(offsetof(ResourceDesc, mip_levels) == 30);
    static_assert(offsetof(ResourceDesc, format) == 32);
    static_assert(offsetof(ResourceDesc, sample) == 36);
    static_assert(offsetof(ResourceDesc, layout) == 44);
    static_assert(offsetof(ResourceDesc, flags) == 48);

    struct MipRegion // D3D12_MIP_REGION
    {
        uint32_t width;
        uint32_t height;
        uint32_t depth;
    };

    struct ResourceDesc1 // D3D12_RESOURCE_DESC1: D3D12_RESOURCE_DESC's fields + SamplerFeedbackMipRegion
    {
        uint32_t dimension;
        uint32_t pad0;
        uint64_t alignment;
        uint64_t width;
        uint32_t height;
        uint16_t depth_or_array_size;
        uint16_t mip_levels;
        uint32_t format;
        SampleDesc sample;
        uint32_t layout;
        uint32_t flags;
        MipRegion sampler_feedback_mip_region;

        ResourceDesc base() const noexcept
        {
            return {dimension, 0, alignment, width, height, depth_or_array_size, mip_levels, format, sample, layout, flags};
        }
    };
    static_assert(sizeof(ResourceDesc1) == 64);
    static_assert(offsetof(ResourceDesc1, flags) == 48);
    static_assert(offsetof(ResourceDesc1, sampler_feedback_mip_region) == 52);

    struct XboxCommandListDesc // D3D12XBOX_COMMAND_LIST_DESC
    {
        uint32_t type;
        uint32_t flags;
        uint32_t node_mask;
        uint32_t resource_barrier_batch_size;
    };
    static_assert(sizeof(XboxCommandListDesc) == 16);

    struct GpuHardwareConfiguration // D3D12XBOX_GPU_HARDWARE_CONFIGURATION
    {
        uint64_t gpu_frequency;
        uint32_t hardware_version; // D3D12XBOX_HARDWARE_VERSION
        uint32_t pad0;
    };
    static_assert(sizeof(GpuHardwareConfiguration) == 16);

    enum : uint32_t
    {
        kHardwareVersionScarlettLockhart = 4, // Xbox Series S
        kHardwareVersionScarlettAnaconda = 5, // Xbox Series X
    };

    struct HeapProperties // D3D12_HEAP_PROPERTIES
    {
        uint32_t type;
        uint32_t cpu_page_property;
        uint32_t memory_pool_preference;
        uint32_t creation_node_mask;
        uint32_t visible_node_mask;
    };
    static_assert(sizeof(HeapProperties) == 20);

    struct HeapDesc // D3D12_HEAP_DESC
    {
        uint64_t size_in_bytes;
        HeapProperties properties;
        uint32_t pad0;
        uint64_t alignment;
        uint32_t flags;
        uint32_t pad1;
    };
    static_assert(sizeof(HeapDesc) == 48);
    static_assert(offsetof(HeapDesc, properties) == 8);
    static_assert(offsetof(HeapDesc, alignment) == 32);
    static_assert(offsetof(HeapDesc, flags) == 40);

    struct ResourceAllocationInfo // D3D12_RESOURCE_ALLOCATION_INFO
    {
        uint64_t size_in_bytes;
        uint64_t alignment;
    };
    static_assert(sizeof(ResourceAllocationInfo) == 16);

    struct Range // D3D12_RANGE
    {
        uint64_t begin;
        uint64_t end;
    };
    static_assert(sizeof(Range) == 16);

    struct ResourceTransitionBarrier // D3D12_RESOURCE_TRANSITION_BARRIER
    {
        uint64_t resource;
        uint32_t subresource;
        uint32_t state_before;
        uint32_t state_after;
        uint32_t pad0;
    };
    static_assert(sizeof(ResourceTransitionBarrier) == 24);

    struct ResourceAliasingBarrier // D3D12_RESOURCE_ALIASING_BARRIER
    {
        uint64_t resource_before;
        uint64_t resource_after;
    };

    struct ResourceUavBarrier // D3D12_RESOURCE_UAV_BARRIER
    {
        uint64_t resource;
    };

    struct ResourceBarrier // D3D12_RESOURCE_BARRIER
    {
        uint32_t type;
        uint32_t flags;
        union
        {
            ResourceTransitionBarrier transition;
            ResourceAliasingBarrier aliasing;
            ResourceUavBarrier uav;
        };
    };
    static_assert(sizeof(ResourceBarrier) == 32);
    static_assert(offsetof(ResourceBarrier, transition) == 8);

    struct BufferSrv // D3D12_BUFFER_SRV
    {
        uint64_t first_element;
        uint32_t num_elements;
        uint32_t structure_byte_stride;
        uint32_t flags;
        uint32_t pad0;
    };
    static_assert(sizeof(BufferSrv) == 24);

    struct ShaderResourceViewDesc // D3D12_SHADER_RESOURCE_VIEW_DESC (union is 24 bytes: BUFFER/RT AS largest)
    {
        uint32_t format;
        uint32_t view_dimension;
        uint32_t shader_4_component_mapping;
        uint32_t pad0;
        union
        {
            BufferSrv buffer;
            uint32_t raw[6];
        };
    };
    static_assert(sizeof(ShaderResourceViewDesc) == 40);
    static_assert(offsetof(ShaderResourceViewDesc, buffer) == 16);

    struct XboxShaderResourceViewDesc // D3D12XBOX_SHADER_RESOURCE_VIEW_DESC
    {
        uint32_t format;
        uint32_t view_dimension;
        uint32_t shader_4_component_mapping;
        uint32_t pad0;
        union
        {
            BufferSrv buffer;
            uint32_t raw[6];
        };
        GpuVa resource_location;
        uint32_t image_format; // D3D12XBOX_IMAGE_FORMAT
        uint32_t memory_type;
        float texture_warn_level_of_detail;
        int32_t texture_perf_modulation;
    };
    static_assert(sizeof(XboxShaderResourceViewDesc) == 64);
    static_assert(offsetof(XboxShaderResourceViewDesc, buffer) == 16);
    static_assert(offsetof(XboxShaderResourceViewDesc, resource_location) == 40);
    static_assert(offsetof(XboxShaderResourceViewDesc, image_format) == 48);

    struct BufferUav // D3D12_BUFFER_UAV
    {
        uint64_t first_element;
        uint32_t num_elements;
        uint32_t structure_byte_stride;
        uint64_t counter_offset_in_bytes;
        uint32_t flags;
        uint32_t pad0;
    };
    static_assert(sizeof(BufferUav) == 32);

    struct UnorderedAccessViewDesc // D3D12_UNORDERED_ACCESS_VIEW_DESC
    {
        uint32_t format;
        uint32_t view_dimension;
        union
        {
            BufferUav buffer;
            uint32_t raw[8];
        };
    };
    static_assert(sizeof(UnorderedAccessViewDesc) == 40);
    static_assert(offsetof(UnorderedAccessViewDesc, buffer) == 8);

    struct XboxUnorderedAccessViewDesc // D3D12XBOX_UNORDERED_ACCESS_VIEW_DESC
    {
        uint32_t format;
        uint32_t view_dimension;
        union
        {
            BufferUav buffer;
            uint32_t raw[8];
        };
        GpuVa resource_location;
        GpuVa counter_resource_location;
        uint32_t memory_type;
        uint32_t pad0;
    };
    static_assert(sizeof(XboxUnorderedAccessViewDesc) == 64);
    static_assert(offsetof(XboxUnorderedAccessViewDesc, resource_location) == 40);
    static_assert(offsetof(XboxUnorderedAccessViewDesc, memory_type) == 56);

    struct ResourceAllocationInfo1 // D3D12_RESOURCE_ALLOCATION_INFO1
    {
        uint64_t offset;
        uint64_t alignment;
        uint64_t size_in_bytes;
    };
    static_assert(sizeof(ResourceAllocationInfo1) == 24);

    struct ConstantBufferViewDesc // D3D12_CONSTANT_BUFFER_VIEW_DESC
    {
        GpuVa buffer_location;
        uint32_t size_in_bytes;
        uint32_t pad0;
    };
    static_assert(sizeof(ConstantBufferViewDesc) == 16);

    struct DescriptorRange // D3D12_DESCRIPTOR_RANGE
    {
        uint32_t range_type;
        uint32_t num_descriptors;
        uint32_t base_shader_register;
        uint32_t register_space;
        uint32_t offset_in_descriptors_from_table_start;
    };
    static_assert(sizeof(DescriptorRange) == 20);

    struct DescriptorRange1 // D3D12_DESCRIPTOR_RANGE1
    {
        uint32_t range_type;
        uint32_t num_descriptors;
        uint32_t base_shader_register;
        uint32_t register_space;
        uint32_t flags;
        uint32_t offset_in_descriptors_from_table_start;
    };
    static_assert(sizeof(DescriptorRange1) == 24);

    struct RootDescriptorTable // D3D12_ROOT_DESCRIPTOR_TABLE / D3D12_ROOT_DESCRIPTOR_TABLE1
    {
        uint32_t num_descriptor_ranges;
        uint32_t pad0;
        uint64_t descriptor_ranges; // const D3D12_DESCRIPTOR_RANGE(1)*
    };
    static_assert(sizeof(RootDescriptorTable) == 16);

    struct RootConstants // D3D12_ROOT_CONSTANTS
    {
        uint32_t shader_register;
        uint32_t register_space;
        uint32_t num_32bit_values;
    };
    static_assert(sizeof(RootConstants) == 12);

    struct RootDescriptor1 // D3D12_ROOT_DESCRIPTOR1 (D3D12_ROOT_DESCRIPTOR is its first 8 bytes)
    {
        uint32_t shader_register;
        uint32_t register_space;
        uint32_t flags;
    };
    static_assert(sizeof(RootDescriptor1) == 12);

    struct RootParameter // D3D12_ROOT_PARAMETER and D3D12_ROOT_PARAMETER1 share this layout
    {
        uint32_t parameter_type;
        uint32_t pad0;
        union
        {
            RootDescriptorTable descriptor_table;
            RootConstants constants;
            RootDescriptor1 descriptor;
        };
        uint32_t shader_visibility;
        uint32_t pad1;
    };
    static_assert(sizeof(RootParameter) == 32);
    static_assert(offsetof(RootParameter, descriptor_table) == 8);
    static_assert(offsetof(RootParameter, shader_visibility) == 24);

    struct StaticSamplerDesc // D3D12_STATIC_SAMPLER_DESC
    {
        uint32_t filter;
        uint32_t address_u;
        uint32_t address_v;
        uint32_t address_w;
        float mip_lod_bias;
        uint32_t max_anisotropy;
        uint32_t comparison_func;
        uint32_t border_color;
        float min_lod;
        float max_lod;
        uint32_t shader_register;
        uint32_t register_space;
        uint32_t shader_visibility;
    };
    static_assert(sizeof(StaticSamplerDesc) == 52);

    struct RootSignatureDesc // D3D12_ROOT_SIGNATURE_DESC and D3D12_ROOT_SIGNATURE_DESC1
    {
        uint32_t num_parameters;
        uint32_t pad0;
        uint64_t parameters; // const D3D12_ROOT_PARAMETER(1)*
        uint32_t num_static_samplers;
        uint32_t pad1;
        uint64_t static_samplers; // const D3D12_STATIC_SAMPLER_DESC*
        uint32_t flags;
        uint32_t pad2;
    };
    static_assert(sizeof(RootSignatureDesc) == 40);
    static_assert(offsetof(RootSignatureDesc, parameters) == 8);
    static_assert(offsetof(RootSignatureDesc, num_static_samplers) == 16);
    static_assert(offsetof(RootSignatureDesc, static_samplers) == 24);
    static_assert(offsetof(RootSignatureDesc, flags) == 32);

    struct VersionedRootSignatureDesc // D3D12_VERSIONED_ROOT_SIGNATURE_DESC
    {
        uint32_t version;
        uint32_t pad0;
        RootSignatureDesc desc;
    };
    static_assert(sizeof(VersionedRootSignatureDesc) == 48);
    static_assert(offsetof(VersionedRootSignatureDesc, desc) == 8);

    struct XboxCreateDeviceParameters // D3D12XBOX_CREATE_DEVICE_PARAMETERS
    {
        uint32_t version;
        uint32_t process_debug_flags;
        uint32_t graphics_command_queue_ring_size_bytes;
        uint32_t pad0;
        GpuVa offchip_tessellation_buffer;
        uint32_t graphics_scratch_memory_size_bytes;
        uint32_t compute_scratch_memory_size_bytes;
        uint32_t disable_geometry_shader_allocations;
        uint32_t disable_tessellation_shader_allocations;
        uint32_t disable_dxr;
        uint32_t disable_automatic_dpbb_break_batch_events;
        GpuVa dxr_stack_buffer;
        uint32_t dxr_stack_buffer_override_size_bytes;
        uint32_t create_device_flags;
        uint32_t auto_hdr_paper_white_level_nits;
        uint32_t disable_automatic_command_segment_chaining;
        uint32_t amplification_shader_indirect_args_buffer_size;
        uint32_t amplification_shader_payload_buffer_size;
    };
    static_assert(sizeof(XboxCreateDeviceParameters) == 80);
    static_assert(offsetof(XboxCreateDeviceParameters, offchip_tessellation_buffer) == 16);
    static_assert(offsetof(XboxCreateDeviceParameters, dxr_stack_buffer) == 48);
    static_assert(offsetof(XboxCreateDeviceParameters, amplification_shader_payload_buffer_size) == 76);

    struct XboxVirtualMemoryConfiguration // D3D12XBOX_VIRTUAL_MEMORY_CONFIGURATION
    {
        uint32_t flags;
        uint32_t page_table_memory_4mb_page_count;
        uint32_t frame_buffer_preserve_memory_size_bytes;
        uint32_t pad0;
        GpuVa minimum_valid_graphics_address;
        GpuVa maximum_valid_graphics_address;
    };
    static_assert(sizeof(XboxVirtualMemoryConfiguration) == 32);
    static_assert(offsetof(XboxVirtualMemoryConfiguration, minimum_valid_graphics_address) == 16);

    enum : uint32_t // D3D12XBOX_PAGE_MAPPING_RANGE_TYPE
    {
        kPageMappingRangeIncrementingPageIndices = 0,
        kPageMappingRangeConstantPageIndex = 1,
        kPageMappingRangeNullPages = 2,
        kPageMappingRangeSkipRange = 3,
    };
    constexpr uint32_t kPageMappingFlagNoHazard = 0x1;  // D3D12XBOX_PAGE_MAPPING_FLAG_NO_HAZARD
    constexpr uint32_t kPageMappingFlag2MbPages = 0x2;  // D3D12XBOX_PAGE_MAPPING_FLAG_2MB_PAGES
    constexpr uint32_t kRegisterPagePoolFlag2MbPages = 0x1; // D3D12XBOX_REGISTER_PAGE_POOL_FLAG_2MB_PAGES

    struct PageMappingRange // D3D12XBOX_PAGE_MAPPING_RANGE
    {
        uint32_t range_type;
        uint32_t start_page_index_in_pool;
        uint32_t page_count;
    };
    static_assert(sizeof(PageMappingRange) == 12);
    static_assert(offsetof(PageMappingRange, page_count) == 8);

    struct PageMappingBatch // D3D12XBOX_PAGE_MAPPING_BATCH
    {
        GpuVa destination_address;
        uint32_t range_count;
        uint32_t pad0;
        const PageMappingRange* ranges;
    };
    static_assert(sizeof(PageMappingBatch) == 24);
    static_assert(offsetof(PageMappingBatch, range_count) == 8);
    static_assert(offsetof(PageMappingBatch, ranges) == 16);

    using FramePipelineToken = uint64_t; // D3D12XBOX_FRAME_PIPELINE_TOKEN (0 = D3D12XBOX_FRAME_PIPELINE_TOKEN_NULL)

    enum : uint32_t // D3D12XBOX_FRAME_EVENT_TYPE
    {
        kFrameEventOrigin = 0,
        kFrameEventDisplayVblank = 1,
        kFrameEventDisplayFlip = 2,
    };
    enum : uint32_t // D3D12XBOX_FRAME_STATISTICS_TYPE
    {
        kFrameStatisticsFrameInterval = 0x1,
        kFrameStatisticsFrameEvent = 0x2,
        kFrameStatisticsPowerScaling = 0x4,
        kFrameStatisticsRender = 0x100,
        kFrameStatisticsPresent = 0x1000,
        kFrameStatisticsDisplay = 0x10000,
        kFrameStatisticsInput = 0x100000,
    };

    struct InputStatistics // D3D12XBOX_INPUT_STATISTICS
    {
        uint64_t context;
        uint64_t origin_time;
        uint64_t available_time;
        uint64_t query_time;
    };
    static_assert(sizeof(InputStatistics) == 32);

    struct FrameIntervalStatistics // D3D12XBOX_FRAME_INTERVAL_STATISTICS
    {
        uint32_t length_in_microseconds;
        uint32_t period_in_intervals;
        uint32_t flags; // D3D12XBOX_FRAME_INTERVAL_FLAGS
    };
    static_assert(sizeof(FrameIntervalStatistics) == 12);

    struct FrameEventStatistics // D3D12XBOX_FRAME_EVENT_STATISTICS
    {
        uint32_t event_type; // D3D12XBOX_FRAME_EVENT_TYPE
        uint32_t pad0;
        uint64_t wait_call_time;
        uint64_t signal_time;
        uint64_t wait_return_time;
        uint32_t interval_offset_in_microseconds;
        uint32_t signal_flags;     // D3D12XBOX_SCHEDULE_FRAME_EVENT_FLAGS
        uint32_t statistics_flags; // D3D12XBOX_FRAME_EVENT_STATISTICS_FLAGS
        uint32_t pad1;
    };
    static_assert(sizeof(FrameEventStatistics) == 48);
    static_assert(offsetof(FrameEventStatistics, wait_call_time) == 8);
    static_assert(offsetof(FrameEventStatistics, interval_offset_in_microseconds) == 32);
    static_assert(offsetof(FrameEventStatistics, statistics_flags) == 40);

    struct PresentStatistics // D3D12XBOX_PRESENT_STATISTICS
    {
        uint8_t plane_index;
        uint8_t plane_count;
        uint8_t view_count;
        uint8_t pad0[5];
        uint64_t present_call_time;
        uint64_t present_queue_time;
        uint64_t present_return_time;
        uint64_t gpu_process_time;
        uint8_t queued_frame_count;
        uint8_t pad1;
        uint16_t plane_swap_mask;
        uint32_t flags; // D3D12XBOX_FRAME_PRESENT_STATISTICS_FLAGS
    };
    static_assert(sizeof(PresentStatistics) == 48);
    static_assert(offsetof(PresentStatistics, present_call_time) == 8);
    static_assert(offsetof(PresentStatistics, gpu_process_time) == 32);
    static_assert(offsetof(PresentStatistics, queued_frame_count) == 40);
    static_assert(offsetof(PresentStatistics, plane_swap_mask) == 42);
    static_assert(offsetof(PresentStatistics, flags) == 44);

    struct RenderStatistics // D3D12XBOX_RENDER_STATISTICS
    {
        uint8_t plane_index;
        uint8_t pad0[7];
        uint64_t gpu_write_complete_time;
        uint64_t gpu_busy_duration;
    };
    static_assert(sizeof(RenderStatistics) == 24);

    struct DisplayStatistics // D3D12XBOX_DISPLAY_STATISTICS
    {
        uint8_t plane_index;
        uint8_t pad0[7];
        uint64_t vsync_time;
        uint64_t flip_time;
        float percent_scanned;
        uint32_t pad1;
    };
    static_assert(sizeof(DisplayStatistics) == 32);
    static_assert(offsetof(DisplayStatistics, flip_time) == 16);

    struct PowerScalingStatistics // D3D12XBOX_POWERSCALING_STATISTICS
    {
        uint8_t plane_index;
        uint8_t pad0[7];
        uint64_t gpu_busy_duration_scaled;
        double scale_factor;
    };
    static_assert(sizeof(PowerScalingStatistics) == 24);

    struct FrameStatistics // D3D12XBOX_FRAME_STATISTICS
    {
        uint32_t type; // one D3D12XBOX_FRAME_STATISTICS_TYPE bit
        uint32_t pad0;
        union
        {
            FrameIntervalStatistics interval;
            FrameEventStatistics event;
            InputStatistics input;
            RenderStatistics render;
            PresentStatistics present;
            DisplayStatistics display;
            PowerScalingStatistics power_scaling;
        };
    };
    static_assert(sizeof(FrameStatistics) == 56);
    static_assert(offsetof(FrameStatistics, present) == 8);

    constexpr uint32_t kWaitFrameEventFlagWaitAll = 0x1;            // D3D12XBOX_WAIT_FRAME_EVENT_FLAG_WAIT_ALL
    constexpr uint32_t kWaitFrameEventFlagProcessTokenOnTimeout = 0x2; // ..._PROCESS_TOKEN_ON_TIMEOUT
    constexpr uint32_t kWaitFrameEventInfinite = 0xFFFFFFFFu;        // D3D12XBOX_WAIT_FRAME_EVENT_INFINITE
    constexpr uint32_t kSignaledObjectIndexNone = 0xFFFFFFFFu;       // D3D12XBOX_SIGNALED_OBJECT_INDEX_NONE
    constexpr uint32_t kSignaledObjectIndexPrimary = 0xFFFFFFFEu;    // D3D12XBOX_SIGNALED_OBJECT_INDEX_PRIMARY
    constexpr uint32_t kPresentPlanesMax = 2;                        // D3D12XBOX_PRESENT_PLANES_MAX

    struct WaitFrameObjectList // D3D12XBOX_WAIT_FRAME_OBJECT_LIST
    {
        uint32_t count;
        uint32_t pad0;
        const uint64_t* objects; // HANDLE*
        uint32_t* signaled_object_index;
    };
    static_assert(sizeof(WaitFrameObjectList) == 24);
    static_assert(offsetof(WaitFrameObjectList, signaled_object_index) == 16);

    struct Rect // D3D12_RECT
    {
        int32_t left;
        int32_t top;
        int32_t right;
        int32_t bottom;
    };
    static_assert(sizeof(Rect) == 16);

    struct ViewRect // D3D12XBOX_VIEW_RECT
    {
        float left;
        float top;
        float right;
        float bottom;
    };
    static_assert(sizeof(ViewRect) == 16);

    struct PresentPlaneParameters // D3D12XBOX_PRESENT_PLANE_PARAMETERS
    {
        FramePipelineToken token;
        uint32_t resource_count;
        uint32_t pad0;
        void* const* resources; // ID3D12Resource**
        const Rect* src_view_rects;
        const ViewRect* dest_placement_base;
        uint32_t color_space; // DXGI_COLOR_SPACE_TYPE
        uint32_t scale_filter; // D3D12XBOX_PRESENT_PLANE_SCALE_FILTER
        uint32_t extended_desc_count;
        uint32_t pad1;
        const void* extended_descs; // D3D12XBOX_PRESENT_PLANE_DESC*
        uint32_t flags;
        uint32_t pad2;
    };
    static_assert(sizeof(PresentPlaneParameters) == 72);
    static_assert(offsetof(PresentPlaneParameters, resources) == 16);
    static_assert(offsetof(PresentPlaneParameters, dest_placement_base) == 32);
    static_assert(offsetof(PresentPlaneParameters, color_space) == 40);
    static_assert(offsetof(PresentPlaneParameters, extended_descs) == 56);
    static_assert(offsetof(PresentPlaneParameters, flags) == 64);

    struct PresentParameters // D3D12XBOX_PRESENT_PARAMETERS
    {
        float immediate_threshold_percent;
        uint32_t view_count;
        uint32_t extended_desc_count;
        uint32_t pad0;
        const void* extended_descs; // D3D12XBOX_PRESENT_DESC*
        uint32_t flags; // D3D12XBOX_PRESENT_FLAGS
        uint32_t pad1;
    };
    static_assert(sizeof(PresentParameters) == 32);
    static_assert(offsetof(PresentParameters, extended_descs) == 16);
    static_assert(offsetof(PresentParameters, flags) == 24);

    struct Viewport // D3D12_VIEWPORT
    {
        float top_left_x;
        float top_left_y;
        float width;
        float height;
        float min_depth;
        float max_depth;
    };
    static_assert(sizeof(Viewport) == 24);

    struct IndexBufferView // D3D12_INDEX_BUFFER_VIEW
    {
        GpuVa buffer_location;
        uint32_t size_in_bytes;
        uint32_t format; // DXGI_FORMAT_R16_UINT / R32_UINT
    };
    static_assert(sizeof(IndexBufferView) == 16);

    struct VertexBufferView // D3D12_VERTEX_BUFFER_VIEW
    {
        GpuVa buffer_location;
        uint32_t size_in_bytes;
        uint32_t stride_in_bytes;
    };
    static_assert(sizeof(VertexBufferView) == 16);

    enum : uint32_t // D3D12_CLEAR_FLAGS
    {
        kClearFlagDepth = 0x1,
        kClearFlagStencil = 0x2,
    };

    struct DrawArguments // D3D12_DRAW_ARGUMENTS
    {
        uint32_t vertex_count_per_instance;
        uint32_t instance_count;
        uint32_t start_vertex_location;
        uint32_t start_instance_location;
    };
    static_assert(sizeof(DrawArguments) == 16);

    struct DrawIndexedArguments // D3D12_DRAW_INDEXED_ARGUMENTS
    {
        uint32_t index_count_per_instance;
        uint32_t instance_count;
        uint32_t start_index_location;
        int32_t base_vertex_location;
        uint32_t start_instance_location;
    };
    static_assert(sizeof(DrawIndexedArguments) == 20);

    struct DispatchArguments // D3D12_DISPATCH_ARGUMENTS / D3D12_DISPATCH_MESH_ARGUMENTS
    {
        uint32_t thread_group_count_x;
        uint32_t thread_group_count_y;
        uint32_t thread_group_count_z;
    };
    static_assert(sizeof(DispatchArguments) == 12);

    struct SubresourceFootprint // D3D12_SUBRESOURCE_FOOTPRINT
    {
        uint32_t format;
        uint32_t width;
        uint32_t height;
        uint32_t depth;
        uint32_t row_pitch;
    };
    static_assert(sizeof(SubresourceFootprint) == 20);

    struct PlacedSubresourceFootprint // D3D12_PLACED_SUBRESOURCE_FOOTPRINT
    {
        uint64_t offset;
        SubresourceFootprint footprint;
        uint32_t pad0;
    };
    static_assert(sizeof(PlacedSubresourceFootprint) == 32);

    enum : uint32_t // D3D12_TEXTURE_COPY_TYPE
    {
        kTextureCopySubresourceIndex = 0,
        kTextureCopyPlacedFootprint = 1,
    };

    struct TextureCopyLocation // D3D12_TEXTURE_COPY_LOCATION
    {
        uint64_t resource; // ID3D12Resource*
        uint32_t type;
        uint32_t pad0;
        union
        {
            PlacedSubresourceFootprint placed_footprint;
            uint32_t subresource_index;
        };
    };
    static_assert(sizeof(TextureCopyLocation) == 48);
    static_assert(offsetof(TextureCopyLocation, placed_footprint) == 16);

    struct Box // D3D12_BOX
    {
        uint32_t left;
        uint32_t top;
        uint32_t front;
        uint32_t right;
        uint32_t bottom;
        uint32_t back;
    };
    static_assert(sizeof(Box) == 24);

    enum : uint32_t // D3D12_BARRIER_TYPE
    {
        kBarrierTypeGlobal = 0,
        kBarrierTypeTexture = 1,
        kBarrierTypeBuffer = 2,
    };

    struct BarrierGroup // D3D12_BARRIER_GROUP
    {
        uint32_t type;
        uint32_t num_barriers;
        const void* barriers; // D3D12_GLOBAL_BARRIER* / D3D12_TEXTURE_BARRIER* / D3D12_BUFFER_BARRIER*
    };
    static_assert(sizeof(BarrierGroup) == 16);
    static_assert(offsetof(BarrierGroup, barriers) == 8);

    struct InputElementDesc // D3D12_INPUT_ELEMENT_DESC
    {
        const char* semantic_name;
        uint32_t semantic_index;
        uint32_t format; // DXGI_FORMAT
        uint32_t input_slot;
        uint32_t aligned_byte_offset;
        uint32_t input_slot_class; // D3D12_INPUT_CLASSIFICATION: 0 per vertex, 1 per instance
        uint32_t instance_data_step_rate;
    };
    static_assert(sizeof(InputElementDesc) == 32);
    static_assert(offsetof(InputElementDesc, aligned_byte_offset) == 20);

    constexpr uint32_t kAppendAlignedElement = 0xFFFFFFFFu; // D3D12_APPEND_ALIGNED_ELEMENT

    struct InputLayoutDesc // D3D12_INPUT_LAYOUT_DESC
    {
        const InputElementDesc* elements;
        uint32_t num_elements;
        uint32_t pad0;
    };
    static_assert(sizeof(InputLayoutDesc) == 16);

    struct StreamOutputDesc // D3D12_STREAM_OUTPUT_DESC
    {
        const void* so_declaration;
        uint32_t num_entries;
        uint32_t pad0;
        const uint32_t* buffer_strides;
        uint32_t num_strides;
        uint32_t rasterized_stream;
    };
    static_assert(sizeof(StreamOutputDesc) == 32);

    struct RenderTargetBlendDesc // D3D12_RENDER_TARGET_BLEND_DESC
    {
        uint32_t blend_enable;
        uint32_t logic_op_enable;
        uint32_t src_blend; // D3D12_BLEND
        uint32_t dest_blend;
        uint32_t blend_op; // D3D12_BLEND_OP
        uint32_t src_blend_alpha;
        uint32_t dest_blend_alpha;
        uint32_t blend_op_alpha;
        uint32_t logic_op; // D3D12_LOGIC_OP
        uint8_t render_target_write_mask;
    };
    static_assert(sizeof(RenderTargetBlendDesc) == 40);
    static_assert(offsetof(RenderTargetBlendDesc, render_target_write_mask) == 36);

    constexpr uint32_t kMaxRenderTargets = 8; // D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT

    struct BlendDesc // D3D12_BLEND_DESC
    {
        uint32_t alpha_to_coverage_enable;
        uint32_t independent_blend_enable;
        RenderTargetBlendDesc render_target[kMaxRenderTargets];
    };
    static_assert(sizeof(BlendDesc) == 328);

    struct RasterizerDesc // D3D12_RASTERIZER_DESC
    {
        uint32_t fill_mode; // D3D12_FILL_MODE: 2 wireframe, 3 solid
        uint32_t cull_mode; // D3D12_CULL_MODE: 1 none, 2 front, 3 back
        uint32_t front_counter_clockwise;
        int32_t depth_bias;
        float depth_bias_clamp;
        float slope_scaled_depth_bias;
        uint32_t depth_clip_enable;
        uint32_t multisample_enable;
        uint32_t antialiased_line_enable;
        uint32_t forced_sample_count;
        uint32_t conservative_raster;
    };
    static_assert(sizeof(RasterizerDesc) == 44);

    struct DepthStencilopDesc // D3D12_DEPTH_STENCILOP_DESC
    {
        uint32_t stencil_fail_op; // D3D12_STENCIL_OP (1-based; 9..16 are Xbox extensions)
        uint32_t stencil_depth_fail_op;
        uint32_t stencil_pass_op;
        uint32_t stencil_func; // D3D12_COMPARISON_FUNC (1 never .. 8 always)
    };
    static_assert(sizeof(DepthStencilopDesc) == 16);

    struct DepthStencilDesc1 // D3D12_DEPTH_STENCIL_DESC1 (D3D12_DEPTH_STENCIL_DESC is its first 52 bytes)
    {
        uint32_t depth_enable;
        uint32_t depth_write_mask; // D3D12_DEPTH_WRITE_MASK
        uint32_t depth_func;
        uint32_t stencil_enable;
        uint8_t stencil_read_mask;
        uint8_t stencil_write_mask;
        uint16_t pad0;
        DepthStencilopDesc front_face;
        DepthStencilopDesc back_face;
        uint32_t depth_bounds_test_enable;
    };
    static_assert(sizeof(DepthStencilDesc1) == 56);
    static_assert(offsetof(DepthStencilDesc1, stencil_read_mask) == 16);
    static_assert(offsetof(DepthStencilDesc1, front_face) == 20);
    static_assert(offsetof(DepthStencilDesc1, back_face) == 36);
    static_assert(offsetof(DepthStencilDesc1, depth_bounds_test_enable) == 52);
    constexpr size_t kDepthStencilDescBytes = 52; // sizeof(D3D12_DEPTH_STENCIL_DESC)

    struct XboxDepthStencilOptionsDesc // D3D12XBOX_DEPTH_STENCIL_OPTIONS_DESC
    {
        uint32_t back_face_disable;
        uint32_t depth_bounds_disable;
        uint32_t color_writes_on_depth_fail_enable;
        uint32_t color_writes_on_depth_pass_disable;
        uint8_t stencil_read_mask_back;
        uint8_t stencil_write_mask_back;
        uint8_t stencil_test_ref_value_front;
        uint8_t stencil_test_ref_value_back;
        uint8_t stencil_op_ref_value_front;
        uint8_t stencil_op_ref_value_back;
        uint16_t pad0;
    };
    static_assert(sizeof(XboxDepthStencilOptionsDesc) == 24);
    static_assert(offsetof(XboxDepthStencilOptionsDesc, stencil_read_mask_back) == 16);

    struct RtFormatArray // D3D12_RT_FORMAT_ARRAY
    {
        uint32_t formats[kMaxRenderTargets];
        uint32_t num_render_targets;
    };
    static_assert(sizeof(RtFormatArray) == 36);

    struct GraphicsPipelineStateDesc // D3D12_GRAPHICS_PIPELINE_STATE_DESC
    {
        uint64_t root_signature; // ID3D12RootSignature*
        ShaderBytecode vs;
        ShaderBytecode ps;
        ShaderBytecode ds;
        ShaderBytecode hs;
        ShaderBytecode gs;
        StreamOutputDesc stream_output;
        BlendDesc blend_state;
        uint32_t sample_mask;
        RasterizerDesc rasterizer_state;
        uint8_t depth_stencil_state[kDepthStencilDescBytes]; // D3D12_DEPTH_STENCIL_DESC
        InputLayoutDesc input_layout;
        uint32_t ib_strip_cut_value;
        uint32_t primitive_topology_type;
        uint32_t num_render_targets;
        uint32_t rtv_formats[kMaxRenderTargets];
        uint32_t dsv_format;
        SampleDesc sample;
        uint32_t node_mask;
        uint32_t pad0;
        CachedPipelineState cached_pso;
        uint32_t flags;
        uint32_t pad1;
    };
    static_assert(sizeof(GraphicsPipelineStateDesc) == 656);
    static_assert(offsetof(GraphicsPipelineStateDesc, stream_output) == 88);
    static_assert(offsetof(GraphicsPipelineStateDesc, blend_state) == 120);
    static_assert(offsetof(GraphicsPipelineStateDesc, sample_mask) == 448);
    static_assert(offsetof(GraphicsPipelineStateDesc, rasterizer_state) == 452);
    static_assert(offsetof(GraphicsPipelineStateDesc, depth_stencil_state) == 496);
    static_assert(offsetof(GraphicsPipelineStateDesc, input_layout) == 552);
    static_assert(offsetof(GraphicsPipelineStateDesc, rtv_formats) == 580);
    static_assert(offsetof(GraphicsPipelineStateDesc, cached_pso) == 632);
    static_assert(offsetof(GraphicsPipelineStateDesc, flags) == 648);

    struct PipelineStateStreamDesc // D3D12_PIPELINE_STATE_STREAM_DESC
    {
        uint64_t size_in_bytes;
        const void* stream;
    };
    static_assert(sizeof(PipelineStateStreamDesc) == 16);

    enum : uint32_t // D3D12_PIPELINE_STATE_SUBOBJECT_TYPE (Xbox numbering: AS/MS follow VIEW_INSTANCING directly)
    {
        kSubobjectRootSignature = 0,
        kSubobjectVs = 1,
        kSubobjectPs = 2,
        kSubobjectDs = 3,
        kSubobjectHs = 4,
        kSubobjectGs = 5,
        kSubobjectCs = 6,
        kSubobjectStreamOutput = 7,
        kSubobjectBlend = 8,
        kSubobjectSampleMask = 9,
        kSubobjectRasterizer = 10,
        kSubobjectDepthStencil = 11,
        kSubobjectInputLayout = 12,
        kSubobjectIbStripCutValue = 13,
        kSubobjectPrimitiveTopology = 14,
        kSubobjectRenderTargetFormats = 15,
        kSubobjectDepthStencilFormat = 16,
        kSubobjectSampleDesc = 17,
        kSubobjectNodeMask = 18,
        kSubobjectCachedPso = 19,
        kSubobjectFlags = 20,
        kSubobjectDepthStencil1 = 21,
        kSubobjectViewInstancing = 22,
        kSubobjectAs = 23,
        kSubobjectMs = 24,
        kSubobjectXboxPixelShaderOptions = 25,
        kSubobjectXboxDepthStencilOptions = 26,
        kSubobjectXboxGraphicsShaderLimits = 27,
        kSubobjectXboxTessellationParameters = 28,
        kSubobjectXboxComputeShaderLimits = 29,
    };

    // Payload sizes of the subobjects above (CD3DX12_PIPELINE_STATE_STREAM_SUBOBJECT: the type, then the payload at
    // its natural alignment, the whole entry aligned to 8).
    constexpr size_t kViewInstancingDescBytes = 24;      // D3D12_VIEW_INSTANCING_DESC
    constexpr size_t kXboxPixelShaderOptionsBytes = 32;  // D3D12XBOX_PIXEL_SHADER_OPTIONS_DESC
    constexpr size_t kXboxGraphicsShaderLimitsBytes = 60; // D3D12XBOX_GRAPHICS_SHADER_LIMITS_DESC
    constexpr size_t kXboxTessellationParametersBytes = 12;
    constexpr size_t kXboxComputeShaderLimitsBytes = 24;

    enum : uint32_t // D3D12_PRIMITIVE_TOPOLOGY_TYPE
    {
        kTopologyTypeUndefined = 0,
        kTopologyTypePoint = 1,
        kTopologyTypeLine = 2,
        kTopologyTypeTriangle = 3,
        kTopologyTypePatch = 4,
        kTopologyTypeRect = 19, // D3D12XBOX_PRIMITIVE_TOPOLOGY_TYPE_RECT
    };

    enum : uint32_t // D3D_PRIMITIVE_TOPOLOGY Xbox extensions
    {
        kTopologyTriangleFan = 6, // Xbox extension
        kTopologyRectList = 17,   // Xbox extension: three corners of a screen-aligned rectangle per primitive
    };

    struct SamplerDesc // D3D12_SAMPLER_DESC (and D3D12_STATIC_SAMPLER_DESC's first fields, in the same order)
    {
        uint32_t filter; // D3D12_FILTER
        uint32_t address_u;
        uint32_t address_v;
        uint32_t address_w;
        float mip_lod_bias;
        uint32_t max_anisotropy;
        uint32_t comparison_func;
        float border_color[4];
        float min_lod;
        float max_lod;
    };
    static_assert(sizeof(SamplerDesc) == 52);

    struct XboxSamplerDesc // D3D12XBOX_SAMPLER_DESC
    {
        uint32_t flags;
        uint32_t filter_mag; // D3D12XBOX_TEXTURE_XY_FILTER (SQ_TEX_XY_FILTER values)
        uint32_t filter_min;
        uint32_t filter_mip; // D3D12XBOX_TEXTURE_MIP_FILTER (SQ_TEX_MIP_FILTER values)
        uint32_t filter_z;
        uint32_t filter_mode; // D3D12XBOX_TEXTURE_FILTER_MODE (blend / min / max)
        uint32_t address_u;
        uint32_t address_v;
        uint32_t address_w;
        float min_lod;
        float max_lod;
        float mip_lod_bias;
        float mip_lod_bias_secondary;
        uint32_t max_anisotropy;
        float anisotropy_bias;
        uint32_t anisotropy_threshold;
        uint32_t comparison_func;
        float border_color[4];
        uint32_t performance_mip;
        uint32_t performance_z;
        uint32_t min_mip_slope_u;
        uint32_t min_mip_offset_u;
        uint32_t min_mip_slope_v_or_w;
        uint32_t min_mip_offset_v_or_w;
    };
    static_assert(sizeof(XboxSamplerDesc) == 108);
    static_assert(offsetof(XboxSamplerDesc, comparison_func) == 64);
    static_assert(offsetof(XboxSamplerDesc, border_color) == 68);

    enum : uint32_t // D3D12_SRV_DIMENSION
    {
        kSrvDimensionTexture1D = 2,
        kSrvDimensionTexture1DArray = 3,
        kSrvDimensionTexture2D = 4,
        kSrvDimensionTexture2DArray = 5,
        kSrvDimensionTexture2DMs = 6,
        kSrvDimensionTexture2DMsArray = 7,
        kSrvDimensionTexture3D = 8,
        kSrvDimensionTextureCube = 9,
        kSrvDimensionTextureCubeArray = 10,
        kSrvDimensionRaytracingAccelerationStructure = 11,
    };

    enum : uint32_t // D3D12_UAV_DIMENSION
    {
        kUavDimensionTexture1D = 2,
        kUavDimensionTexture1DArray = 3,
        kUavDimensionTexture2D = 4,
        kUavDimensionTexture2DArray = 5,
        kUavDimensionTexture3D = 8,
    };

    enum : uint32_t // D3D12_RTV_DIMENSION
    {
        kRtvDimensionBuffer = 1,
        kRtvDimensionTexture1D = 2,
        kRtvDimensionTexture1DArray = 3,
        kRtvDimensionTexture2D = 4,
        kRtvDimensionTexture2DArray = 5,
        kRtvDimensionTexture2DMs = 6,
        kRtvDimensionTexture2DMsArray = 7,
        kRtvDimensionTexture3D = 8,
    };

    enum : uint32_t // D3D12_DSV_DIMENSION
    {
        kDsvDimensionTexture1D = 1,
        kDsvDimensionTexture1DArray = 2,
        kDsvDimensionTexture2D = 3,
        kDsvDimensionTexture2DArray = 4,
        kDsvDimensionTexture2DMs = 5,
        kDsvDimensionTexture2DMsArray = 6,
    };

    struct RenderTargetViewDesc // D3D12_RENDER_TARGET_VIEW_DESC
    {
        uint32_t format;
        uint32_t view_dimension;
        uint32_t words[4]; // union: Texture2D {MipSlice, PlaneSlice}, Texture2DArray {MipSlice, FirstArraySlice, ArraySize, PlaneSlice}, ...
    };
    static_assert(sizeof(RenderTargetViewDesc) == 24);

    struct DepthStencilViewDesc // D3D12_DEPTH_STENCIL_VIEW_DESC
    {
        uint32_t format;
        uint32_t view_dimension;
        uint32_t flags; // D3D12_DSV_FLAGS
        uint32_t words[3]; // union: Texture2D {MipSlice}, Texture2DArray {MipSlice, FirstArraySlice, ArraySize}, ...
    };
    static_assert(sizeof(DepthStencilViewDesc) == 24);

    enum : uint32_t // D3D12_QUERY_HEAP_TYPE
    {
        kQueryHeapTypeOcclusion = 0,
        kQueryHeapTypeTimestamp = 1,
        kQueryHeapTypePipelineStatistics = 2,
        kQueryHeapTypeSoStatistics = 3,
        kQueryHeapTypeCopyQueueTimestamp = 5,
        kQueryHeapTypeXboxDmaTimestamp = 7,
        kQueryHeapTypeXboxOcclusionNoSync = 9,
        kQueryHeapTypeXboxTimestampNoSync = 10,
        kQueryHeapTypeXboxDmaTimestampNoSync = 11,
    };

    enum : uint32_t // D3D12_QUERY_TYPE
    {
        kQueryTypeOcclusion = 0,
        kQueryTypeBinaryOcclusion = 1,
        kQueryTypeTimestamp = 2,
        kQueryTypePipelineStatistics = 3,
    };

    constexpr uint32_t kCommandListResetFlagMinimalState = 0x1; // D3D12XBOX_COMMAND_LIST_RESET_FLAG_MINIMAL_STATE

    enum : uint32_t // D3D12_INDIRECT_ARGUMENT_TYPE
    {
        kIndirectArgumentDraw = 0,
        kIndirectArgumentDrawIndexed = 1,
        kIndirectArgumentDispatch = 2,
        kIndirectArgumentVertexBufferView = 3,
        kIndirectArgumentIndexBufferView = 4,
        kIndirectArgumentConstant = 5,
        kIndirectArgumentConstantBufferView = 6,
        kIndirectArgumentShaderResourceView = 7,
        kIndirectArgumentUnorderedAccessView = 8,
        kIndirectArgumentDispatchRays = 9,
        kIndirectArgumentDispatchMesh = 10,
        kIndirectArgumentXboxPadding = 100,
        kIndirectArgumentXboxPrimitiveTopology = 101,
        kIndirectArgumentXboxDescriptorTable = 102,
        kIndirectArgumentXboxPipelineState = 103,
        kIndirectArgumentXboxDispatchX = 104,
        kIndirectArgumentXboxDispatchSingle = 105, // = D3D12XBOX_INDIRECT_ARGUMENT_TYPE_DISPATCH_L2
        kIndirectArgumentXboxDpbbBreakBatch = 106,
        kIndirectArgumentXboxDispatchMeshX = 107,
        kIndirectArgumentXboxFlushPipelineX = 108,
        kIndirectArgumentXboxComputeShaderLaunchParametersX = 109,
    };

    struct DispatchXArguments // D3D12XBOX_DISPATCHX_ARGUMENTS
    {
        uint32_t thread_group_count_x;
        uint32_t thread_group_count_y;
        uint32_t thread_group_count_z;
        uint32_t flags; // D3D12XBOX_DISPATCH_FLAGS
    };
    static_assert(sizeof(DispatchXArguments) == 16);

    struct DispatchMeshXArguments // D3D12XBOX_DISPATCH_MESH_X_ARGUMENTS
    {
        uint32_t thread_group_count_x;
        uint32_t reserved0;
        uint32_t payload_addr_39_36; // Reserved1_And_PayloadAddr_39_36
        uint32_t payload_addr_35_4;
    };
    static_assert(sizeof(DispatchMeshXArguments) == 16);

    struct IndirectArgumentDesc // D3D12_INDIRECT_ARGUMENT_DESC
    {
        uint32_t type;
        uint32_t words[3]; // union: VertexBuffer {Slot}, Constant {RootParameterIndex, DestOffset, Num32BitValues}, ...
    };
    static_assert(sizeof(IndirectArgumentDesc) == 16);

    struct CommandSignatureDesc // D3D12_COMMAND_SIGNATURE_DESC
    {
        uint32_t byte_stride;
        uint32_t num_argument_descs;
        const IndirectArgumentDesc* argument_descs;
        uint32_t node_mask;
        uint32_t pad0;
    };
    static_assert(sizeof(CommandSignatureDesc) == 24);
    static_assert(offsetof(CommandSignatureDesc, argument_descs) == 8);

    // IGraphicsUnknown: m_pFunction, then a 32-bit bitfield word (PrivateDataPresent, DisableCollectiveRefCount,
    // Internal) and m_RefCount.
    struct UnknownFields
    {
        uint64_t function_table; // GraphicsUnknown_Function_Table* (and derived tables)
        uint32_t bits;
        uint32_t ref_count;
    };
    static_assert(sizeof(UnknownFields) == 16);

    // Interfaces without data members of their own (resources, heaps, fences, ...).
    struct PlainFields
    {
        UnknownFields unknown;
    };
    static_assert(sizeof(PlainFields) == 16);

    struct DeviceFields // ID3D12Device data members
    {
        UnknownFields unknown;
        GpuVa null_constant_buffer_address; // read by the inline CreateConstantBufferView(nullptr)
        union
        {
            uint8_t out_of_line_flags; // OutOfLineFlags_Common forces the out-of-line descriptor paths
            uint32_t reserved[16];
        };
    };
    static_assert(sizeof(DeviceFields) == 88);
    static_assert(offsetof(DeviceFields, null_constant_buffer_address) == 16);
    static_assert(offsetof(DeviceFields, out_of_line_flags) == 24);
    constexpr uint8_t kOutOfLineFlagsCommon = 0x1;

    // D3D12XboxPutBuffer. Inline command-list APIs write PM4 at m_pCurrent while it is below the matching
    // limit; null limits send every call through the function table instead.
    struct PutBuffer
    {
        uint64_t current;
        uint64_t limit;
        uint64_t limit_draw;
        uint64_t limit_api;
        uint64_t unbiased_limit_api;
        uint32_t reserved2[64];
    };
    static_assert(sizeof(PutBuffer) == 296);

    constexpr uint32_t kRootParameterMaxIndex = 127; // D3D12XBOX_ROOT_PARAMETER_MAX_INDEX

    struct CommandListCpuState // ID3D12GraphicsCommandList::CpuState
    {
        uint8_t shmem_dirty;
        uint8_t pso_wave32;
        uint8_t last_draw_indexed;
        uint8_t predication_used;
    };

    struct CommandListFields // ID3D12CommandList + ID3D12GraphicsCommandList data members
    {
        UnknownFields unknown;
        uint32_t type; // m_Type
        uint32_t pad0;
        PutBuffer putter;
        CommandListCpuState cpu_state;
        uint32_t graphics_root_packet_header[kRootParameterMaxIndex + 1];
        uint32_t compute_root_packet_header[kRootParameterMaxIndex + 1];
        uint32_t graphics_pso_shadow[8];
    };
    static_assert(offsetof(CommandListFields, type) == 16);
    static_assert(offsetof(CommandListFields, putter) == 24);
    static_assert(offsetof(CommandListFields, cpu_state) == 320);
    static_assert(offsetof(CommandListFields, graphics_root_packet_header) == 324);
    static_assert(offsetof(CommandListFields, compute_root_packet_header) == 836);
    static_assert(offsetof(CommandListFields, graphics_pso_shadow) == 1348);
    static_assert(sizeof(CommandListFields) == 1384);

    struct CommandQueueFields // ID3D12CommandQueue data members
    {
        UnknownFields unknown;
        uint32_t type;
        uint32_t pad0;
    };
    static_assert(sizeof(CommandQueueFields) == 24);

    constexpr uint32_t kComputePsoWave32Flag = 0x100000; // D3D12XBOX_COMPUTE_PSO_WAVE32_FLAG in m_Packet.Dword[4]

    struct PipelineStateFields // ID3D12PipelineState data members
    {
        UnknownFields unknown;
        uint32_t packet[8]; // m_Packet (D3D12XBOX_DESCRIPTOR_PIPELINE_STATE padded to 8 dwords)
    };
    static_assert(sizeof(PipelineStateFields) == 48);
    static_assert(offsetof(PipelineStateFields, packet) == 16);

    // DXR structures as XboxBvhBuilder.dll takes them (d3d12_xs.h, "Raytracing" section).
    enum : uint32_t // D3D12_RAYTRACING_GEOMETRY_TYPE
    {
        kRaytracingGeometryTypeTriangles = 0,
        kRaytracingGeometryTypeProceduralPrimitiveAabbs = 1,
    };

    enum : uint32_t // D3D12_RAYTRACING_GEOMETRY_FLAGS
    {
        kRaytracingGeometryFlagOpaque = 0x1,
        kRaytracingGeometryFlagNoDuplicateAnyhitInvocation = 0x2,
    };

    enum : uint32_t // D3D12_RAYTRACING_INSTANCE_FLAGS
    {
        kRaytracingInstanceFlagTriangleCullDisable = 0x1,
        kRaytracingInstanceFlagTriangleFrontCounterclockwise = 0x2,
        kRaytracingInstanceFlagForceOpaque = 0x4,
        kRaytracingInstanceFlagForceNonOpaque = 0x8,
        kRaytracingInstanceFlagXboxTapuMask = 0xC0, // D3D12XBOX_RAYTRACING_INSTANCE_FLAG_TAPU4 / TAPU16
    };

    enum : uint32_t // D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS
    {
        kRaytracingBuildFlagAllowUpdate = 0x01,
        kRaytracingBuildFlagAllowCompaction = 0x02,
        kRaytracingBuildFlagPreferFastTrace = 0x04,
        kRaytracingBuildFlagPreferFastBuild = 0x08,
        kRaytracingBuildFlagMinimizeMemory = 0x10,
        kRaytracingBuildFlagPerformUpdate = 0x20,
        kRaytracingBuildFlagXboxDehydrate = 0x40000000,
    };

    enum : uint32_t // D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE
    {
        kRaytracingCopyModeClone = 0x0,
        kRaytracingCopyModeCompact = 0x1,
        kRaytracingCopyModeVisualizationDecodeForTools = 0x2,
        kRaytracingCopyModeSerialize = 0x3,
        kRaytracingCopyModeDeserialize = 0x4,
    };

    enum : uint32_t // D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE
    {
        kRaytracingTypeTopLevel = 0x0,
        kRaytracingTypeBottomLevel = 0x1,
    };

    enum : uint32_t // D3D12_ELEMENTS_LAYOUT
    {
        kElementsLayoutArray = 0x0,
        kElementsLayoutArrayOfPointers = 0x1,
    };

    enum : uint32_t // D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE
    {
        kRaytracingPostbuildCompactedSize = 0x0,
        kRaytracingPostbuildToolsVisualization = 0x1,
        kRaytracingPostbuildSerialization = 0x2,
        kRaytracingPostbuildCurrentSize = 0x3,
        kRaytracingPostbuildXboxOfflineStatistics = 0x10,
    };

    constexpr uint64_t kRaytracingAccelerationStructureByteAlignment = 256;

    struct GpuVaAndStride // D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE
    {
        GpuVa start_address;
        uint64_t stride_in_bytes;
    };
    static_assert(sizeof(GpuVaAndStride) == 16);

    struct RaytracingGeometryTrianglesDesc // D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC
    {
        GpuVa transform3x4;
        uint32_t index_format;  // DXGI_FORMAT
        uint32_t vertex_format; // DXGI_FORMAT
        uint32_t index_count;
        uint32_t vertex_count;
        GpuVa index_buffer;
        GpuVaAndStride vertex_buffer;
    };
    static_assert(sizeof(RaytracingGeometryTrianglesDesc) == 48);
    static_assert(offsetof(RaytracingGeometryTrianglesDesc, index_buffer) == 24);
    static_assert(offsetof(RaytracingGeometryTrianglesDesc, vertex_buffer) == 32);

    struct RaytracingGeometryAabbsDesc // D3D12_RAYTRACING_GEOMETRY_AABBS_DESC
    {
        uint64_t aabb_count;
        GpuVaAndStride aabbs;
    };
    static_assert(sizeof(RaytracingGeometryAabbsDesc) == 24);

    struct RaytracingGeometryDesc // D3D12_RAYTRACING_GEOMETRY_DESC
    {
        uint32_t type;  // D3D12_RAYTRACING_GEOMETRY_TYPE
        uint32_t flags; // D3D12_RAYTRACING_GEOMETRY_FLAGS
        union
        {
            RaytracingGeometryTrianglesDesc triangles;
            RaytracingGeometryAabbsDesc aabbs;
        };
    };
    static_assert(sizeof(RaytracingGeometryDesc) == 56);
    static_assert(offsetof(RaytracingGeometryDesc, triangles) == 8);

    struct RaytracingInstanceDesc // D3D12_RAYTRACING_INSTANCE_DESC
    {
        float transform[3][4];
        uint32_t instance_id_and_mask;                // InstanceID : 24, InstanceMask : 8
        uint32_t contribution_to_hit_group_and_flags; // InstanceContributionToHitGroupIndex : 24, Flags : 8
        GpuVa acceleration_structure;
    };
    static_assert(sizeof(RaytracingInstanceDesc) == 64);
    static_assert(offsetof(RaytracingInstanceDesc, instance_id_and_mask) == 48);
    static_assert(offsetof(RaytracingInstanceDesc, acceleration_structure) == 56);

    struct BuildRaytracingAccelerationStructureInputs // D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS
    {
        uint32_t type;  // D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE
        uint32_t flags; // D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS
        uint32_t num_descs;
        uint32_t descs_layout; // D3D12_ELEMENTS_LAYOUT
        // InstanceDescs (a GPU VA) for a TLAS; pGeometryDescs or ppGeometryDescs (CPU pointers) for a BLAS.
        uint64_t descs;
    };
    static_assert(sizeof(BuildRaytracingAccelerationStructureInputs) == 24);
    static_assert(offsetof(BuildRaytracingAccelerationStructureInputs, descs) == 16);

    struct BuildRaytracingAccelerationStructureDesc // D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC
    {
        GpuVa dest_acceleration_structure_data;
        BuildRaytracingAccelerationStructureInputs inputs;
        GpuVa source_acceleration_structure_data;
        GpuVa scratch_acceleration_structure_data;
    };
    static_assert(sizeof(BuildRaytracingAccelerationStructureDesc) == 48);
    static_assert(offsetof(BuildRaytracingAccelerationStructureDesc, source_acceleration_structure_data) == 32);

    struct RaytracingPostbuildInfoDesc // D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC
    {
        GpuVa dest_buffer;
        uint32_t info_type; // D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE
        uint32_t pad;
    };
    static_assert(sizeof(RaytracingPostbuildInfoDesc) == 16);

    struct RaytracingPrebuildInfo // D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO
    {
        uint64_t result_data_max_size_in_bytes;
        uint64_t scratch_data_size_in_bytes;
        uint64_t update_scratch_data_size_in_bytes;
    };
    static_assert(sizeof(RaytracingPrebuildInfo) == 24);

    struct RaytracingPostbuildSerializationDesc // ..._POSTBUILD_INFO_SERIALIZATION_DESC
    {
        uint64_t serialized_size_in_bytes;
        uint64_t num_bottom_level_acceleration_structure_pointers;
    };
    static_assert(sizeof(RaytracingPostbuildSerializationDesc) == 16);

    struct XdxrStreamDesc // D3D12XBOX_XDXR_STREAM_DESC
    {
        uint64_t size_in_bytes;
        uint64_t xdxr_stream_desc; // const void*
    };
    static_assert(sizeof(XdxrStreamDesc) == 16);

    struct BuildRaytracingAccelerationStructureBatchedDesc2 // D3D12XBOX_..._BATCHED_DESC2
    {
        BuildRaytracingAccelerationStructureDesc desc;
        uint32_t num_postbuild_info_descs;
        uint32_t pad;
        uint64_t postbuild_info_descs; // const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC*
        XdxrStreamDesc extra_options;
    };
    static_assert(sizeof(BuildRaytracingAccelerationStructureBatchedDesc2) == 80);
    static_assert(offsetof(BuildRaytracingAccelerationStructureBatchedDesc2, num_postbuild_info_descs) == 48);
    static_assert(offsetof(BuildRaytracingAccelerationStructureBatchedDesc2, postbuild_info_descs) == 56);

    // CBV descriptors as the inline CreateConstantBufferView writes them (RDNA2 V#, 16-byte stride).
    constexpr uint64_t kCbvNativeFormat = 0x0002403C00000000ull; // D3D12XBOX_DESCRIPTOR_CONSTANT_BUFFER_VIEW_NATIVE_FORMAT
    constexpr uint64_t kCbvNativeStride = 0x0010000000000000ull; // D3D12XBOX_DESCRIPTOR_CONSTANT_BUFFER_VIEW_NATIVE_STRIDE
} // namespace ame::xbox::d3d12
