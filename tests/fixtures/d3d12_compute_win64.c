// Win64 title-side driver of the d3d12_xs compute path: device, queue, allocator, list, descriptor heap, root
// signature (serialized and deserialized), a compute PSO from a real GTA 6 shader, buffers, Dispatch,
// CopyBufferRegion and a fence. Method slots come from the host (generated d3d12x_slots.hpp) so this file
// cannot drift from the header's function-table layout.
//
// The shader is GpuParticleSort:CS_GpuSorting_Flip (wave64, 64 threads): table entry 0 is a structured SRV
// whose first dword is an element count N, entry 1 an 8-byte structured SRV, entry 2 an 8-byte structured UAV;
// thread i < N copies element i from the SRV to the UAV.
//
// A second dispatch runs meshlet_culling:CS_InitVisibleCount (wave64, 64 threads), which takes everything but its
// UAV from root constants b507 {count, first, stride}: thread i < count stores uint4(0) to element first + i * stride
// of a typed R32G32B32A32_UINT UAV (table entry u13).

#include <stddef.h>
#include <stdint.h>

typedef int32_t HRESULT;

typedef struct
{
    uint32_t data1;
    uint16_t data2;
    uint16_t data3;
    uint8_t data4[8];
} GUID;

// Filled by tests/test_d3d12_compute.cpp.
typedef struct
{
    const void* shader;
    uint64_t shader_size;
    GUID iid_device;
    GUID iid_queue;
    GUID iid_allocator;
    GUID iid_list;
    GUID iid_heap;
    GUID iid_root_signature;
    GUID iid_pso;
    GUID iid_resource;
    GUID iid_fence;
    GUID iid_deserializer;
    uint32_t element_count;
    uint32_t unknown_release;
    uint32_t dev_create_queue, dev_create_allocator, dev_create_list_x, dev_create_heap, dev_increment;
    uint32_t dev_create_root_signature, dev_create_pso, dev_create_committed, dev_create_srv, dev_create_uav;
    uint32_t dev_create_fence, dev_hw_config;
    uint32_t heap_cpu_start, heap_gpu_start;
    uint32_t res_map, res_gpu_va;
    uint32_t list_close, list_dispatch, list_copy_buffer, list_barrier, list_set_pso, list_set_heaps;
    uint32_t list_set_root_sig, list_set_root_table;
    uint32_t queue_execute, queue_signal;
    uint32_t fence_completed, fence_set_event;
    uint32_t blob_pointer, blob_size;
    uint32_t deserializer_get;
    const void* constants_shader;
    uint64_t constants_shader_size;
    uint32_t list_set_root_constants, list_reset, allocator_reset;
    uint32_t hardware_version; // out
} fixture_context;

__declspec(dllimport) HRESULT D3D12XboxCreateDevice(void* adapter, const void* params, const GUID* riid, void** out);
__declspec(dllimport) HRESULT D3D12ConfigureVirtualMemoryX(void* config);
__declspec(dllimport) HRESULT D3D12SerializeVersionedRootSignature(const void* desc, void** blob, void** error);
__declspec(dllimport) HRESULT D3D12CreateRootSignatureDeserializer(const void* data, size_t size, const GUID* riid,
                                                                   void** out);

void* memset(void* dst, int c, size_t n)
{
    volatile uint8_t* d = (volatile uint8_t*)dst;
    for (size_t i = 0; i < n; ++i)
    {
        d[i] = (uint8_t)c;
    }
    return dst;
}

void* memcpy(void* dst, const void* src, size_t n)
{
    volatile uint8_t* d = (volatile uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)src;
    for (size_t i = 0; i < n; ++i)
    {
        d[i] = s[i];
    }
    return dst;
}

int _fltused = 0;

#define FN(obj, slot) ((*(void***)(obj))[(slot)])

typedef struct
{
    uint64_t ptr;
} handle;

typedef struct
{
    uint32_t version, debug_flags, ring_size, pad0;
    uint64_t tess_buffer;
    uint32_t gfx_scratch, compute_scratch, no_gs, no_tess, no_dxr, no_dpbb;
    uint64_t dxr_stack;
    uint32_t dxr_stack_size, flags, paper_white, no_chaining, as_args, as_payload;
} create_params;

typedef struct
{
    uint32_t flags, page_table_pages, preserve_bytes, pad0;
    uint64_t min_va, max_va;
} vm_config;

typedef struct
{
    uint32_t type, flags, node_mask, batch;
} list_desc_x;

typedef struct
{
    uint32_t type;
    int32_t priority;
    uint32_t flags, node_mask;
} queue_desc;

typedef struct
{
    uint32_t type, num, flags, node_mask;
} heap_desc;

typedef struct
{
    uint32_t range_type, num, base_register, space, flags, offset;
} range1;

// D3D12_ROOT_PARAMETER1; for 32-bit constants the union holds {register, space, count} instead.
typedef struct
{
    uint32_t type, pad0;
    uint32_t num_ranges, pad1;
    const range1* ranges;
    uint32_t visibility, pad2;
} root_param1;

typedef struct
{
    uint32_t type, pad0;
    uint32_t shader_register, space, count, pad1;
    uint32_t visibility, pad2;
} root_constants_param1;

typedef struct
{
    uint32_t version, pad0;
    uint32_t num_params, pad1;
    const root_param1* params;
    uint32_t num_samplers, pad2;
    const void* samplers;
    uint32_t flags, pad3;
} versioned_rs_desc;

typedef struct
{
    uint32_t num_params, pad0;
    const void* params;
    uint32_t num_samplers, pad1;
    const void* samplers;
    uint32_t flags, pad2;
} rs_desc;

typedef struct
{
    void* root_signature;
    const void* bytecode;
    uint64_t length;
    uint32_t node_mask, pad0;
    const void* cached;
    uint64_t cached_size;
    uint32_t flags, pad1;
} compute_pso_desc;

typedef struct
{
    uint32_t type, cpu_page, pool, creation_mask, visible_mask;
} heap_props;

typedef struct
{
    uint32_t dimension, pad0;
    uint64_t alignment, width;
    uint32_t height;
    uint16_t depth, mips;
    uint32_t format, sample_count, sample_quality, layout, flags;
} resource_desc;

typedef struct
{
    uint32_t format, dimension, mapping, pad0;
    uint64_t first;
    uint32_t num, stride, flags, pad1;
} srv_desc;

typedef struct
{
    uint32_t format, dimension;
    uint64_t first;
    uint32_t num, stride;
    uint64_t counter_offset;
    uint32_t flags, pad0;
} uav_desc;

typedef struct
{
    uint32_t type, flags;
    void* resource;
    uint64_t pad[2];
} barrier;

typedef struct
{
    uint64_t frequency;
    uint32_t version, pad0;
} hw_config;

typedef HRESULT (*create3_fn)(void*, const void*, const GUID*, void**);
typedef HRESULT (*create_alloc_fn)(void*, uint32_t, const GUID*, void**);
typedef HRESULT (*create_list_x_fn)(void*, const list_desc_x*, void*, void*, const GUID*, void**);
typedef uint32_t (*increment_fn)(void*, uint32_t);
typedef HRESULT (*create_rs_fn)(void*, uint32_t, const void*, size_t, const GUID*, void**);
typedef HRESULT (*create_committed_fn)(void*, const heap_props*, uint32_t, const resource_desc*, uint32_t, const void*,
                                       const GUID*, void**);
typedef void (*create_srv_fn)(void*, void*, const srv_desc*, handle);
typedef void (*create_uav_fn)(void*, void*, void*, const uav_desc*, handle);
typedef HRESULT (*create_fence_fn)(void*, uint64_t, uint32_t, const GUID*, void**);
typedef void (*hw_config_fn)(void*, hw_config*);
typedef handle (*heap_start_fn)(void*);
typedef HRESULT (*map_fn)(void*, uint32_t, const void*, void**);
typedef uint64_t (*gpu_va_fn)(void*);
typedef HRESULT (*void_hr_fn)(void*);
typedef void (*dispatch_fn)(void*, uint32_t, uint32_t, uint32_t);
typedef void (*copy_fn)(void*, void*, uint64_t, void*, uint64_t, uint64_t);
typedef void (*barrier_fn)(void*, uint32_t, const barrier*);
typedef void (*set_obj_fn)(void*, void*);
typedef HRESULT (*reset_fn)(void*, void*, void*);
typedef void (*set_heaps_fn)(void*, uint32_t, void* const*);
typedef void (*set_table_fn)(void*, uint32_t, handle);
typedef void (*execute_fn)(void*, uint32_t, void* const*);
typedef HRESULT (*signal_fn)(void*, void*, uint64_t);
typedef uint64_t (*completed_fn)(void*);
typedef HRESULT (*set_event_fn)(void*, uint64_t, uint64_t);
typedef void* (*blob_ptr_fn)(void*);
typedef size_t (*blob_size_fn)(void*);
typedef const rs_desc* (*deserialize_fn)(void*);
typedef uint32_t (*release_fn)(void*);
typedef void (*set_constants_fn)(void*, uint32_t, uint32_t, const uint32_t*, uint32_t);

static void* make_buffer(const fixture_context* ctx, void* dev, uint32_t heap_type, uint64_t bytes)
{
    heap_props hp = {heap_type, 0, 0, 1, 1};
    resource_desc rd = {1, 0, 0, bytes, 1, 1, 1, 0, 1, 0, 1, 0};
    void* res = 0;
    if (((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &hp, 0, &rd, 0, 0, &ctx->iid_resource, &res) < 0)
    {
        return 0;
    }
    return res;
}

uint64_t main_entry(const fixture_context* ctx, uint64_t unused1, uint64_t unused2, uint64_t unused3)
{
    (void)unused1;
    (void)unused2;
    (void)unused3;
    const uint32_t n = ctx->element_count;
    const uint32_t capacity = n + 64; // the tail must stay untouched

    vm_config vm = {0, 0, 0, 0, 0, 0};
    if (D3D12ConfigureVirtualMemoryX(&vm) < 0 || vm.max_va <= vm.min_va)
    {
        return 0xBAD0D001u;
    }
    create_params params;
    memset(&params, 0, sizeof(params));
    params.version = 1;
    void* dev = 0;
    if (D3D12XboxCreateDevice(0, &params, &ctx->iid_device, &dev) < 0 || !dev)
    {
        return 0x5C1F0000u; // no usable Vulkan device: the host skips
    }
    hw_config hw = {0, 0, 0};
    ((hw_config_fn)FN(dev, ctx->dev_hw_config))(dev, &hw);
    ((fixture_context*)ctx)->hardware_version = hw.version;

    queue_desc qd = {2, 0, 0, 0}; // COMPUTE
    void* queue = 0;
    void* alloc = 0;
    void* list = 0;
    if (((create3_fn)FN(dev, ctx->dev_create_queue))(dev, &qd, &ctx->iid_queue, &queue) < 0 ||
        ((create_alloc_fn)FN(dev, ctx->dev_create_allocator))(dev, 2, &ctx->iid_allocator, &alloc) < 0)
    {
        return 0xBAD0D002u;
    }
    list_desc_x ld = {2, 0, 0, 0};
    if (((create_list_x_fn)FN(dev, ctx->dev_create_list_x))(dev, &ld, alloc, 0, &ctx->iid_list, &list) < 0)
    {
        return 0xBAD0D003u;
    }
    // Null put-buffer limits at +0x28/+0x30 force every inline API out of line.
    if (((uint64_t*)list)[5] != 0 || ((uint64_t*)list)[6] != 0)
    {
        return 0xBAD0D004u;
    }

    heap_desc hd = {0, 4, 1, 0}; // CBV_SRV_UAV, shader visible
    void* heap = 0;
    if (((create3_fn)FN(dev, ctx->dev_create_heap))(dev, &hd, &ctx->iid_heap, &heap) < 0)
    {
        return 0xBAD0D005u;
    }
    const uint32_t inc = ((increment_fn)FN(dev, ctx->dev_increment))(dev, 0);
    const handle cpu = ((heap_start_fn)FN(heap, ctx->heap_cpu_start))(heap);
    const handle gpu = ((heap_start_fn)FN(heap, ctx->heap_gpu_start))(heap);
    if (inc != 32 || !cpu.ptr || !gpu.ptr)
    {
        return 0xBAD0D006u;
    }

    // Root signature 1.1: one table { t72, t71, u6 } (registers from the shader's FSSM metadata).
    const range1 ranges[3] = {{0, 1, 72, 0, 0, 0}, {0, 1, 71, 0, 0, 1}, {1, 1, 6, 0, 0, 2}};
    const root_param1 rp = {0, 0, 3, 0, ranges, 0, 0};
    const versioned_rs_desc rsd = {2, 0, 1, 0, &rp, 0, 0, 0, 0, 0};
    void* blob = 0;
    void* error = 0;
    if (D3D12SerializeVersionedRootSignature(&rsd, &blob, &error) < 0 || !blob)
    {
        return 0xBAD0D007u;
    }
    const void* blob_data = ((blob_ptr_fn)FN(blob, ctx->blob_pointer))(blob);
    const size_t blob_bytes = ((blob_size_fn)FN(blob, ctx->blob_size))(blob);
    void* deser = 0;
    if (D3D12CreateRootSignatureDeserializer(blob_data, blob_bytes, &ctx->iid_deserializer, &deser) < 0)
    {
        return 0xBAD0D008u;
    }
    const rs_desc* back = ((deserialize_fn)FN(deser, ctx->deserializer_get))(deser);
    if (!back || back->num_params != 1 || ((const root_param1*)back->params)[0].num_ranges != 3)
    {
        return 0xBAD0D009u;
    }
    ((release_fn)FN(deser, ctx->unknown_release))(deser);
    void* rs = 0;
    if (((create_rs_fn)FN(dev, ctx->dev_create_root_signature))(dev, 0, blob_data, blob_bytes, &ctx->iid_root_signature,
                                                                 &rs) < 0)
    {
        return 0xBAD0D00Au;
    }
    ((release_fn)FN(blob, ctx->unknown_release))(blob);

    compute_pso_desc pd;
    memset(&pd, 0, sizeof(pd));
    pd.root_signature = rs;
    pd.bytecode = ctx->shader;
    pd.length = ctx->shader_size;
    void* pso = 0;
    if (((create3_fn)FN(dev, ctx->dev_create_pso))(dev, &pd, &ctx->iid_pso, &pso) < 0)
    {
        return 0xBAD0D00Bu;
    }

    void* count_buf = make_buffer(ctx, dev, 2, 256);              // UPLOAD
    void* src_buf = make_buffer(ctx, dev, 2, capacity * 8ull);    // UPLOAD
    void* dst_buf = make_buffer(ctx, dev, 1, capacity * 8ull);    // DEFAULT
    void* readback = make_buffer(ctx, dev, 3, capacity * 8ull);   // READBACK
    if (!count_buf || !src_buf || !dst_buf || !readback)
    {
        return 0xBAD0D00Cu;
    }
    uint32_t* count_ptr = 0;
    uint32_t* src_ptr = 0;
    uint32_t* dst_ptr = 0;
    uint32_t* rb_ptr = 0;
    ((map_fn)FN(count_buf, ctx->res_map))(count_buf, 0, 0, (void**)&count_ptr);
    ((map_fn)FN(src_buf, ctx->res_map))(src_buf, 0, 0, (void**)&src_ptr);
    ((map_fn)FN(dst_buf, ctx->res_map))(dst_buf, 0, 0, (void**)&dst_ptr);
    ((map_fn)FN(readback, ctx->res_map))(readback, 0, 0, (void**)&rb_ptr);
    if (!count_ptr || !src_ptr || !dst_ptr || !rb_ptr ||
        ((gpu_va_fn)FN(src_buf, ctx->res_gpu_va))(src_buf) != (uint64_t)src_ptr)
    {
        return 0xBAD0D00Du;
    }
    count_ptr[0] = n;
    for (uint32_t i = 0; i < capacity * 2; ++i)
    {
        src_ptr[i] = 0x9E3779B9u * (i + 1) ^ (i << 7);
        dst_ptr[i] = 0xDEADBEEFu;
        rb_ptr[i] = 0;
    }

    srv_desc count_view = {0, 1, 0x1688, 0, 0, 1, 4, 0, 0};
    srv_desc src_view = {0, 1, 0x1688, 0, 0, capacity, 8, 0, 0};
    uav_desc dst_view = {0, 1, 0, capacity, 8, 0, 0, 0};
    ((create_srv_fn)FN(dev, ctx->dev_create_srv))(dev, count_buf, &count_view, cpu);
    ((create_srv_fn)FN(dev, ctx->dev_create_srv))(dev, src_buf, &src_view, (handle){cpu.ptr + inc});
    ((create_uav_fn)FN(dev, ctx->dev_create_uav))(dev, dst_buf, 0, &dst_view, (handle){cpu.ptr + 2 * inc});

    ((set_obj_fn)FN(list, ctx->list_set_root_sig))(list, rs);
    ((set_heaps_fn)FN(list, ctx->list_set_heaps))(list, 1, &heap);
    ((set_table_fn)FN(list, ctx->list_set_root_table))(list, 0, gpu);
    ((set_obj_fn)FN(list, ctx->list_set_pso))(list, pso);
    ((dispatch_fn)FN(list, ctx->list_dispatch))(list, (n + 63) / 64, 1, 1);
    const barrier uav_barrier = {2, 0, dst_buf, {0, 0}};
    ((barrier_fn)FN(list, ctx->list_barrier))(list, 1, &uav_barrier);
    ((copy_fn)FN(list, ctx->list_copy_buffer))(list, readback, 0, dst_buf, 0, capacity * 8ull);
    if (((void_hr_fn)FN(list, ctx->list_close))(list) < 0)
    {
        return 0xBAD0D00Eu;
    }

    void* fence = 0;
    if (((create_fence_fn)FN(dev, ctx->dev_create_fence))(dev, 0, 0, &ctx->iid_fence, &fence) < 0)
    {
        return 0xBAD0D00Fu;
    }
    ((execute_fn)FN(queue, ctx->queue_execute))(queue, 1, &list);
    if (((signal_fn)FN(queue, ctx->queue_signal))(queue, fence, 1) < 0 ||
        ((set_event_fn)FN(fence, ctx->fence_set_event))(fence, 1, 0) < 0 ||
        ((completed_fn)FN(fence, ctx->fence_completed))(fence) != 1)
    {
        return 0xBAD0D010u;
    }

    for (uint32_t i = 0; i < capacity * 2; ++i)
    {
        const uint32_t expect = i < n * 2 ? src_ptr[i] : 0xDEADBEEFu;
        if (dst_ptr[i] != expect)
        {
            return 0xBAD10000u | (i & 0xFFFFu);
        }
        if (rb_ptr[i] != expect)
        {
            return 0xBAD20000u | (i & 0xFFFFu);
        }
    }

    // Root constants dispatch: table { u13 }, constants b507 x3.
    const range1 uav_range = {1, 1, 13, 0, 0, 0};
    struct
    {
        root_param1 table;
        root_constants_param1 constants;
    } cparams = {{0, 0, 1, 0, &uav_range, 0, 0}, {1, 0, 507, 0, 3, 0, 0, 0}};
    const versioned_rs_desc crsd = {2, 0, 2, 0, (const root_param1*)&cparams, 0, 0, 0, 0, 0};
    void* crs = 0;
    if (D3D12SerializeVersionedRootSignature(&crsd, &blob, &error) < 0 || !blob ||
        ((create_rs_fn)FN(dev, ctx->dev_create_root_signature))(dev, 0, ((blob_ptr_fn)FN(blob, ctx->blob_pointer))(blob),
                                                                 ((blob_size_fn)FN(blob, ctx->blob_size))(blob),
                                                                 &ctx->iid_root_signature, &crs) < 0)
    {
        return 0xBAD0D011u;
    }
    ((release_fn)FN(blob, ctx->unknown_release))(blob);
    pd.root_signature = crs;
    pd.bytecode = ctx->constants_shader;
    pd.length = ctx->constants_shader_size;
    void* cpso = 0;
    if (((create3_fn)FN(dev, ctx->dev_create_pso))(dev, &pd, &ctx->iid_pso, &cpso) < 0)
    {
        return 0xBAD0D012u;
    }
    const uint32_t elements = 128;
    void* typed_buf = make_buffer(ctx, dev, 2, elements * 16ull); // UPLOAD: the CPU checks it in place
    uint32_t* typed_ptr = 0;
    if (!typed_buf || (((map_fn)FN(typed_buf, ctx->res_map))(typed_buf, 0, 0, (void**)&typed_ptr), !typed_ptr))
    {
        return 0xBAD0D013u;
    }
    for (uint32_t i = 0; i < elements * 4; ++i)
    {
        typed_ptr[i] = 0xDEADBEEFu;
    }
    uav_desc typed_view = {3 /* R32G32B32A32_UINT */, 1, 0, elements, 0, 0, 0, 0};
    ((create_uav_fn)FN(dev, ctx->dev_create_uav))(dev, typed_buf, 0, &typed_view, (handle){cpu.ptr + 3 * inc});
    const uint32_t constants[3] = {37, 5, 3}; // count, first, stride
    if (((void_hr_fn)FN(alloc, ctx->allocator_reset))(alloc) < 0 ||
        ((reset_fn)FN(list, ctx->list_reset))(list, alloc, 0) < 0)
    {
        return 0xBAD0D014u;
    }
    ((set_obj_fn)FN(list, ctx->list_set_root_sig))(list, crs);
    ((set_heaps_fn)FN(list, ctx->list_set_heaps))(list, 1, &heap);
    ((set_table_fn)FN(list, ctx->list_set_root_table))(list, 0, (handle){gpu.ptr + 3 * inc});
    ((set_constants_fn)FN(list, ctx->list_set_root_constants))(list, 1, 3, constants, 0);
    ((set_obj_fn)FN(list, ctx->list_set_pso))(list, cpso);
    ((dispatch_fn)FN(list, ctx->list_dispatch))(list, 1, 1, 1);
    if (((void_hr_fn)FN(list, ctx->list_close))(list) < 0)
    {
        return 0xBAD0D015u;
    }
    ((execute_fn)FN(queue, ctx->queue_execute))(queue, 1, &list);
    if (((signal_fn)FN(queue, ctx->queue_signal))(queue, fence, 2) < 0 ||
        ((set_event_fn)FN(fence, ctx->fence_set_event))(fence, 2, 0) < 0 ||
        ((completed_fn)FN(fence, ctx->fence_completed))(fence) != 2)
    {
        return 0xBAD0D016u;
    }
    for (uint32_t e = 0; e < elements; ++e)
    {
        const int written = e >= constants[1] && (e - constants[1]) % constants[2] == 0 &&
                            (e - constants[1]) / constants[2] < constants[0];
        for (uint32_t c = 0; c < 4; ++c)
        {
            if (typed_ptr[e * 4 + c] != (written ? 0u : 0xDEADBEEFu))
            {
                return 0xBAD30000u | (e & 0xFFFFu);
            }
        }
    }

    void* objects[] = {typed_buf, cpso, crs, fence, readback, dst_buf, src_buf, count_buf, pso, rs, heap, list, alloc,
                       queue, dev};
    for (size_t i = 0; i < sizeof(objects) / sizeof(objects[0]); ++i)
    {
        ((release_fn)FN(objects[i], ctx->unknown_release))(objects[i]);
    }
    return 0x600D0D12u;
}
