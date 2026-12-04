// Win64 title-side driver of the d3d12_xs whole-heap bindless test (tests/test_d3d12_bindless.cpp).
// Exercises bindless indexing well past slot 256 (slots 300, 1025, 3333, 5000, 7777, 8000) in an 8,192-slot
// CBV_SRV_UAV heap and 512-slot SAMPLER heap, including OOB null reads, live overwrites, CopyDescriptorsSimple
// from a CPU staging heap, direct guest writes to heap memory without D3D12 API calls, and the UAV and SRV of a
// depth/stencil resource.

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

typedef struct
{
    const void* buf_shader;
    uint64_t buf_shader_size;
    const void* img_store_shader;
    uint64_t img_store_shader_size;
    const void* img_sample_shader;
    uint64_t img_sample_shader_size;
    GUID iid_device, iid_queue, iid_allocator, iid_list, iid_heap, iid_root_signature, iid_pso, iid_resource,
        iid_fence;
    uint32_t unknown_release;
    uint32_t dev_create_queue, dev_create_allocator, dev_create_list_x, dev_create_heap, dev_increment;
    uint32_t dev_create_root_signature, dev_create_pso, dev_create_committed, dev_create_srv, dev_create_uav;
    uint32_t dev_create_sampler, dev_copy_simple, dev_create_fence, dev_create_dsv;
    uint32_t heap_cpu_start, heap_gpu_start;
    uint32_t res_map;
    uint32_t list_close, list_reset, list_dispatch, list_barrier, list_set_pso, list_set_heaps;
    uint32_t list_set_root_sig, list_set_root_constants, list_clear_dsv;
    uint32_t allocator_reset;
    uint32_t queue_execute, queue_signal;
    uint32_t fence_set_event;
    uint32_t blob_pointer, blob_size;
    uint32_t failed_check;
    uint32_t observed[4];
} fixture_context;

__declspec(dllimport) HRESULT D3D12XboxCreateDevice(void* adapter, const void* params, const GUID* riid, void** out);
__declspec(dllimport) HRESULT D3D12SerializeVersionedRootSignature(const void* desc, void** blob, void** error);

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
    uint32_t type;
    int32_t priority;
    uint32_t flags, node_mask;
} queue_desc;

typedef struct
{
    uint32_t type, flags, node_mask, batch;
} list_desc_x;

typedef struct
{
    uint32_t type, num, flags, node_mask;
} heap_desc;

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
    const root_constants_param1* params;
    uint32_t num_samplers, pad2;
    const void* samplers;
    uint32_t flags, pad3;
} versioned_rs_desc;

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
} srv_buf_desc;

typedef struct
{
    uint32_t format, dimension, mapping;
    uint32_t most_detailed_mip, mip_levels;
    float min_lod_clamp;
    uint32_t pad0;
} srv_tex2d_desc;

typedef struct
{
    uint32_t format, dimension;
    uint64_t first;
    uint32_t num, stride;
    uint64_t counter_offset;
    uint32_t flags, pad0;
} uav_buf_desc;

typedef struct
{
    uint32_t format, dimension;
    uint32_t mip_slice, plane_slice;
    uint32_t pad[6];
} uav_tex2d_desc;

typedef struct
{
    uint32_t filter;
    uint32_t address_u, address_v, address_w;
    float mip_lod_bias;
    uint32_t max_anisotropy;
    uint32_t comparison_func;
    float border_color[4];
    float min_lod, max_lod;
} sampler_desc;

typedef struct
{
    uint32_t type, flags;
    void* resource;
    uint64_t pad[2];
} barrier;

typedef HRESULT (*create3_fn)(void*, const void*, const GUID*, void**);
typedef HRESULT (*create_alloc_fn)(void*, uint32_t, const GUID*, void**);
typedef HRESULT (*create_list_x_fn)(void*, const list_desc_x*, void*, void*, const GUID*, void**);
typedef uint32_t (*increment_fn)(void*, uint32_t);
typedef HRESULT (*create_rs_fn)(void*, uint32_t, const void*, size_t, const GUID*, void**);
typedef HRESULT (*create_committed_fn)(void*, const heap_props*, uint32_t, const resource_desc*, uint32_t, const void*,
                                       const GUID*, void**);
typedef void (*create_srv_fn)(void*, void*, const void*, handle);
typedef void (*create_uav_fn)(void*, void*, void*, const void*, handle);
typedef void (*create_sampler_fn)(void*, const sampler_desc*, handle);
typedef void (*create_dsv_fn)(void*, void*, const void*, handle);
typedef void (*clear_dsv_fn)(void*, handle, uint32_t, float, uint8_t, uint32_t, const void*);
typedef void (*copy_simple_fn)(void*, uint32_t, handle, handle, uint32_t);
typedef HRESULT (*create_fence_fn)(void*, uint64_t, uint32_t, const GUID*, void**);
typedef handle (*heap_start_fn)(void*);
typedef HRESULT (*map_fn)(void*, uint32_t, const void*, void**);
typedef HRESULT (*void_hr_fn)(void*);
typedef HRESULT (*reset_fn)(void*, void*, void*);
typedef void (*dispatch_fn)(void*, uint32_t, uint32_t, uint32_t);
typedef void (*barrier_fn)(void*, uint32_t, const barrier*);
typedef void (*set_obj_fn)(void*, void*);
typedef void (*set_heaps_fn)(void*, uint32_t, void* const*);
typedef void (*set_consts_fn)(void*, uint32_t, uint32_t, const void*, uint32_t);
typedef void (*execute_fn)(void*, uint32_t, void* const*);
typedef HRESULT (*signal_fn)(void*, void*, uint64_t);
typedef HRESULT (*set_event_fn)(void*, uint64_t, uint64_t);
typedef void* (*blob_ptr_fn)(void*);
typedef size_t (*blob_size_fn)(void*);
typedef uint32_t (*release_fn)(void*);

static uint32_t float_bits(float f)
{
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    return u;
}

static float bits_float(uint32_t u)
{
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

static int near_f(float a, float b, float eps)
{
    float d = a - b;
    if (d < 0.0f) d = -d;
    return d <= eps;
}

static HRESULT submit_and_wait(fixture_context* ctx, void* queue, void* list, void* fence, uint64_t* fv)
{
    HRESULT hr = ((void_hr_fn)FN(list, ctx->list_close))(list);
    if (hr != 0) return hr;
    void* lists[1] = {list};
    ((execute_fn)FN(queue, ctx->queue_execute))(queue, 1, lists);
    ++(*fv);
    hr = ((signal_fn)FN(queue, ctx->queue_signal))(queue, fence, *fv);
    if (hr != 0) return hr;
    return ((set_event_fn)FN(fence, ctx->fence_set_event))(fence, *fv, 0);
}

static HRESULT reset_list(fixture_context* ctx, void* alloc, void* list)
{
    HRESULT hr = ((void_hr_fn)FN(alloc, ctx->allocator_reset))(alloc);
    if (hr != 0) return hr;
    return ((reset_fn)FN(list, ctx->list_reset))(list, alloc, NULL);
}

uint64_t main_entry(fixture_context* ctx)
{
    create_params cp;
    memset(&cp, 0, sizeof(cp));
    cp.version = 1;
    void* dev = NULL;
    HRESULT hr = D3D12XboxCreateDevice(NULL, &cp, &ctx->iid_device, &dev);
    if (hr != 0 || !dev)
    {
        return 0x5C1F0000u;
    }

    queue_desc qd = {0, 0, 0, 0};
    void* queue = NULL;
    if (((create3_fn)FN(dev, ctx->dev_create_queue))(dev, &qd, &ctx->iid_queue, &queue) != 0) return 0xBAD00001u;

    void* alloc = NULL;
    if (((create_alloc_fn)FN(dev, ctx->dev_create_allocator))(dev, 0, &ctx->iid_allocator, &alloc) != 0)
        return 0xBAD00002u;

    list_desc_x ld = {0, 0, 0, 0};
    void* list = NULL;
    if (((create_list_x_fn)FN(dev, ctx->dev_create_list_x))(dev, &ld, alloc, NULL, &ctx->iid_list, &list) != 0)
        return 0xBAD00003u;

    void* fence = NULL;
    if (((create_fence_fn)FN(dev, ctx->dev_create_fence))(dev, 0, 0, &ctx->iid_fence, &fence) != 0) return 0xBAD00004u;

    // Shader-visible CBV_SRV_UAV heap (8,192 slots) + SAMPLER heap (512 slots) + CPU-only staging heap (16 slots).
    heap_desc res_hd = {0, 8192, 1, 0};
    heap_desc smp_hd = {1, 512, 1, 0};
    heap_desc stg_hd = {0, 16, 0, 0};
    void* res_heap = NULL;
    void* smp_heap = NULL;
    void* stg_heap = NULL;
    if (((create3_fn)FN(dev, ctx->dev_create_heap))(dev, &res_hd, &ctx->iid_heap, &res_heap) != 0) return 0xBAD00005u;
    if (((create3_fn)FN(dev, ctx->dev_create_heap))(dev, &smp_hd, &ctx->iid_heap, &smp_heap) != 0) return 0xBAD00006u;
    if (((create3_fn)FN(dev, ctx->dev_create_heap))(dev, &stg_hd, &ctx->iid_heap, &stg_heap) != 0) return 0xBAD00007u;

    const uint32_t res_inc = ((increment_fn)FN(dev, ctx->dev_increment))(dev, 0);
    const uint32_t smp_inc = ((increment_fn)FN(dev, ctx->dev_increment))(dev, 1);
    const handle res_cpu = ((heap_start_fn)FN(res_heap, ctx->heap_cpu_start))(res_heap);
    const handle smp_cpu = ((heap_start_fn)FN(smp_heap, ctx->heap_cpu_start))(smp_heap);
    const handle stg_cpu = ((heap_start_fn)FN(stg_heap, ctx->heap_cpu_start))(stg_heap);

    // Root signature with 4 32-bit constants (param 0).
    root_constants_param1 rp0 = {1, 0, 0, 0, 4, 0, 0, 0};
    versioned_rs_desc rs_desc = {2, 0, 1, 0, &rp0, 0, 0, NULL, 0, 0};
    void* rs_blob = NULL;
    if (D3D12SerializeVersionedRootSignature(&rs_desc, &rs_blob, NULL) != 0) return 0xBAD00008u;
    void* rs = NULL;
    if (((create_rs_fn)FN(dev, ctx->dev_create_root_signature))(
            dev, 0, ((blob_ptr_fn)FN(rs_blob, ctx->blob_pointer))(rs_blob),
            ((blob_size_fn)FN(rs_blob, ctx->blob_size))(rs_blob), &ctx->iid_root_signature, &rs) != 0)
        return 0xBAD00009u;

    compute_pso_desc pso_d;
    memset(&pso_d, 0, sizeof(pso_d));
    pso_d.root_signature = rs;
    void* pso_buf = NULL;
    pso_d.bytecode = ctx->buf_shader;
    pso_d.length = ctx->buf_shader_size;
    if (((create3_fn)FN(dev, ctx->dev_create_pso))(dev, &pso_d, &ctx->iid_pso, &pso_buf) != 0) return 0xBAD0000Au;

    void* pso_img_store = NULL;
    pso_d.bytecode = ctx->img_store_shader;
    pso_d.length = ctx->img_store_shader_size;
    if (((create3_fn)FN(dev, ctx->dev_create_pso))(dev, &pso_d, &ctx->iid_pso, &pso_img_store) != 0)
        return 0xBAD0000Bu;

    void* pso_img_sample = NULL;
    pso_d.bytecode = ctx->img_sample_shader;
    pso_d.length = ctx->img_sample_shader_size;
    if (((create3_fn)FN(dev, ctx->dev_create_pso))(dev, &pso_d, &ctx->iid_pso, &pso_img_sample) != 0)
        return 0xBAD0000Cu;

    // Create test buffers: bufA, bufB, bufTyped (R32_FLOAT), bufOut.
    heap_props hp = {2, 0, 0, 1, 1}; // UPLOAD / UMA
    resource_desc bdesc;
    memset(&bdesc, 0, sizeof(bdesc));
    bdesc.dimension = 1; // BUFFER
    bdesc.width = 256;
    bdesc.height = 1;
    bdesc.depth = 1;
    bdesc.mips = 1;
    bdesc.sample_count = 1;
    bdesc.layout = 1; // ROW_MAJOR
    bdesc.flags = 4;  // ALLOW_UNORDERED_ACCESS

    void* buf_a = NULL;
    void* buf_b = NULL;
    void* buf_typed = NULL;
    void* buf_out = NULL;
    if (((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &hp, 0, &bdesc, 0, NULL, &ctx->iid_resource,
                                                                 &buf_a) != 0)
        return 0xBAD00010u;
    if (((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &hp, 0, &bdesc, 0, NULL, &ctx->iid_resource,
                                                                 &buf_b) != 0)
        return 0xBAD00011u;
    if (((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &hp, 0, &bdesc, 0, NULL, &ctx->iid_resource,
                                                                 &buf_typed) != 0)
        return 0xBAD00012u;
    if (((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &hp, 0, &bdesc, 0, NULL, &ctx->iid_resource,
                                                                 &buf_out) != 0)
        return 0xBAD00013u;

    uint32_t* p_a = NULL;
    uint32_t* p_b = NULL;
    uint32_t* p_typed = NULL;
    uint32_t* p_out = NULL;
    ((map_fn)FN(buf_a, ctx->res_map))(buf_a, 0, NULL, (void**)&p_a);
    ((map_fn)FN(buf_b, ctx->res_map))(buf_b, 0, NULL, (void**)&p_b);
    ((map_fn)FN(buf_typed, ctx->res_map))(buf_typed, 0, NULL, (void**)&p_typed);
    ((map_fn)FN(buf_out, ctx->res_map))(buf_out, 0, NULL, (void**)&p_out);

    p_a[0] = 0x11223344u;
    p_b[0] = 0xCAFEBABEu;
    p_typed[0] = float_bits(3.5f); // 0x40600000
    memset(p_out, 0, 256);

    // Populate descriptors well past slot 256:
    //   slot 300  = buf_a SRV (structured, stride 4)
    //   slot 1025 = buf_typed SRV (typed R32_FLOAT = DXGI 41)
    //   slot 8000 = buf_out UAV (raw/structured)
    srv_buf_desc srv_ssbo = {0, 1, 0x1688, 0, 0, 64, 4, 0, 0};
    srv_buf_desc srv_typed = {41, 1, 0x1688, 0, 0, 64, 0, 0, 0};
    uav_buf_desc uav_ssbo = {0, 1, 0, 64, 4, 0, 0, 0};

    ((create_srv_fn)FN(dev, ctx->dev_create_srv))(dev, buf_a, &srv_ssbo, (handle){res_cpu.ptr + 300ull * res_inc});
    ((create_srv_fn)FN(dev, ctx->dev_create_srv))(dev, buf_typed, &srv_typed,
                                                  (handle){res_cpu.ptr + 1025ull * res_inc});
    ((create_uav_fn)FN(dev, ctx->dev_create_uav))(dev, buf_out, NULL, &uav_ssbo,
                                                  (handle){res_cpu.ptr + 8000ull * res_inc});

    // Create 2x1 R8G8B8A8_UNORM texture (ALLOW_UNORDERED_ACCESS) in staging heap and CopyDescriptorsSimple to slots
    // 5000 (UAV) and 3333 (SRV).
    resource_desc tdesc;
    memset(&tdesc, 0, sizeof(tdesc));
    tdesc.dimension = 3; // TEXTURE2D
    tdesc.width = 2;
    tdesc.height = 1;
    tdesc.depth = 1;
    tdesc.mips = 1;
    tdesc.format = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
    tdesc.sample_count = 1;
    tdesc.layout = 0;
    tdesc.flags = 4; // ALLOW_UNORDERED_ACCESS
    void* tex = NULL;
    if (((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &hp, 0, &tdesc, 0, NULL, &ctx->iid_resource,
                                                                 &tex) != 0)
        return 0xBAD00014u;

    uav_tex2d_desc uav_tex;
    memset(&uav_tex, 0, sizeof(uav_tex));
    uav_tex.format = 28;
    uav_tex.dimension = 4; // D3D12_UAV_DIMENSION_TEXTURE2D
    srv_tex2d_desc srv_tex = {28, 4, 0x1688, 0, 1, 0.0f, 0};
    ((create_uav_fn)FN(dev, ctx->dev_create_uav))(dev, tex, NULL, &uav_tex, (handle){stg_cpu.ptr + 0ull * res_inc});
    ((create_srv_fn)FN(dev, ctx->dev_create_srv))(dev, tex, &srv_tex, (handle){stg_cpu.ptr + 1ull * res_inc});
    ((copy_simple_fn)FN(dev, ctx->dev_copy_simple))(dev, 1, (handle){res_cpu.ptr + 5000ull * res_inc},
                                                    (handle){stg_cpu.ptr + 0ull * res_inc}, 0);
    ((copy_simple_fn)FN(dev, ctx->dev_copy_simple))(dev, 1, (handle){res_cpu.ptr + 3333ull * res_inc},
                                                    (handle){stg_cpu.ptr + 1ull * res_inc}, 0);

    // Samplers past slot 256: slot 300 = POINT/CLAMP, slot 400 = LINEAR/CLAMP.
    sampler_desc smp_pt = {0x00, 3, 3, 3, 0.0f, 1, 1, {0, 0, 0, 0}, 0.0f, 0.0f};
    sampler_desc smp_lin = {0x15, 3, 3, 3, 0.0f, 1, 1, {0, 0, 0, 0}, 0.0f, 0.0f};
    ((create_sampler_fn)FN(dev, ctx->dev_create_sampler))(dev, &smp_pt, (handle){smp_cpu.ptr + 300ull * smp_inc});
    ((create_sampler_fn)FN(dev, ctx->dev_create_sampler))(dev, &smp_lin, (handle){smp_cpu.ptr + 400ull * smp_inc});

    void* heaps[2] = {res_heap, smp_heap};
    uint64_t fv = 0;

    // Check 1: SSBO slot 300 + typed buffer slot 1025 -> UAV slot 8000.
    {
        uint32_t c[4] = {300, 1025, 8000, 0};
        ((set_heaps_fn)FN(list, ctx->list_set_heaps))(list, 2, heaps);
        ((set_obj_fn)FN(list, ctx->list_set_root_sig))(list, rs);
        ((set_obj_fn)FN(list, ctx->list_set_pso))(list, pso_buf);
        ((set_consts_fn)FN(list, ctx->list_set_root_constants))(list, 0, 4, c, 0);
        ((dispatch_fn)FN(list, ctx->list_dispatch))(list, 1, 1, 1);
        if (submit_and_wait(ctx, queue, list, fence, &fv) != 0) return 0xBAD00020u;
        if (p_out[0] != 0x11223344u || p_out[1] != float_bits(3.5f))
        {
            ctx->failed_check = 1;
            ctx->observed[0] = p_out[0];
            ctx->observed[1] = p_out[1];
            return 0xBAD00101u;
        }
    }

    // Check 2: OOB slots 9000, 9001 (>= 8192) must read 0.
    {
        p_out[0] = 0xDEADBEEFu;
        p_out[1] = 0xDEADBEEFu;
        uint32_t c[4] = {9000, 9001, 8000, 0};
        if (reset_list(ctx, alloc, list) != 0) return 0xBAD00021u;
        ((set_heaps_fn)FN(list, ctx->list_set_heaps))(list, 2, heaps);
        ((set_obj_fn)FN(list, ctx->list_set_root_sig))(list, rs);
        ((set_obj_fn)FN(list, ctx->list_set_pso))(list, pso_buf);
        ((set_consts_fn)FN(list, ctx->list_set_root_constants))(list, 0, 4, c, 0);
        ((dispatch_fn)FN(list, ctx->list_dispatch))(list, 1, 1, 1);
        if (submit_and_wait(ctx, queue, list, fence, &fv) != 0) return 0xBAD00022u;
        if (p_out[0] != 0u || p_out[1] != 0u)
        {
            ctx->failed_check = 2;
            ctx->observed[0] = p_out[0];
            ctx->observed[1] = p_out[1];
            return 0xBAD00102u;
        }
    }

    // Check 3: Live overwrite of slot 300 -> buf_b (0xCAFEBABE).
    {
        ((create_srv_fn)FN(dev, ctx->dev_create_srv))(dev, buf_b, &srv_ssbo, (handle){res_cpu.ptr + 300ull * res_inc});
        uint32_t c[4] = {300, 1025, 8000, 0};
        if (reset_list(ctx, alloc, list) != 0) return 0xBAD00023u;
        ((set_heaps_fn)FN(list, ctx->list_set_heaps))(list, 2, heaps);
        ((set_obj_fn)FN(list, ctx->list_set_root_sig))(list, rs);
        ((set_obj_fn)FN(list, ctx->list_set_pso))(list, pso_buf);
        ((set_consts_fn)FN(list, ctx->list_set_root_constants))(list, 0, 4, c, 0);
        ((dispatch_fn)FN(list, ctx->list_dispatch))(list, 1, 1, 1);
        if (submit_and_wait(ctx, queue, list, fence, &fv) != 0) return 0xBAD00024u;
        if (p_out[0] != 0xCAFEBABEu)
        {
            ctx->failed_check = 3;
            ctx->observed[0] = p_out[0];
            return 0xBAD00103u;
        }
    }

    // Check 4: Direct guest memory write (NO D3D12 API call) into slot 7777.
    {
        memcpy((void*)(res_cpu.ptr + 7777ull * res_inc), (const void*)(res_cpu.ptr + 300ull * res_inc), res_inc);
        // Restore slot 300 to buf_a to be sure slot 7777 is read independently.
        ((create_srv_fn)FN(dev, ctx->dev_create_srv))(dev, buf_a, &srv_ssbo, (handle){res_cpu.ptr + 300ull * res_inc});
        uint32_t c[4] = {7777, 1025, 8000, 0};
        if (reset_list(ctx, alloc, list) != 0) return 0xBAD00025u;
        ((set_heaps_fn)FN(list, ctx->list_set_heaps))(list, 2, heaps);
        ((set_obj_fn)FN(list, ctx->list_set_root_sig))(list, rs);
        ((set_obj_fn)FN(list, ctx->list_set_pso))(list, pso_buf);
        ((set_consts_fn)FN(list, ctx->list_set_root_constants))(list, 0, 4, c, 0);
        ((dispatch_fn)FN(list, ctx->list_dispatch))(list, 1, 1, 1);
        if (submit_and_wait(ctx, queue, list, fence, &fv) != 0) return 0xBAD00026u;
        if (p_out[0] != 0xCAFEBABEu)
        {
            ctx->failed_check = 4;
            ctx->observed[0] = p_out[0];
            return 0xBAD00104u;
        }
    }

    // Check 5: Bindless RWTexture2D store at slot 5000 -> barrier -> sample slot 3333 with point sampler (slot 300).
    {
        uint32_t c_store[4] = {5000, float_bits(0.25f), float_bits(1.0f), 0};
        uint32_t c_sample_pt[4] = {3333, 300, 8000, float_bits(0.45f)};
        barrier uav_bar = {2, 0, tex, {0, 0}};
        if (reset_list(ctx, alloc, list) != 0) return 0xBAD00027u;
        ((set_heaps_fn)FN(list, ctx->list_set_heaps))(list, 2, heaps);
        ((set_obj_fn)FN(list, ctx->list_set_root_sig))(list, rs);
        ((set_obj_fn)FN(list, ctx->list_set_pso))(list, pso_img_store);
        ((set_consts_fn)FN(list, ctx->list_set_root_constants))(list, 0, 4, c_store, 0);
        ((dispatch_fn)FN(list, ctx->list_dispatch))(list, 1, 1, 1);
        ((barrier_fn)FN(list, ctx->list_barrier))(list, 1, &uav_bar);
        ((set_obj_fn)FN(list, ctx->list_set_pso))(list, pso_img_sample);
        ((set_consts_fn)FN(list, ctx->list_set_root_constants))(list, 0, 4, c_sample_pt, 0);
        ((dispatch_fn)FN(list, ctx->list_dispatch))(list, 1, 1, 1);
        if (submit_and_wait(ctx, queue, list, fence, &fv) != 0) return 0xBAD00028u;
        const float r = bits_float(p_out[0]);
        const float g = bits_float(p_out[1]);
        const float b = bits_float(p_out[2]);
        const float a = bits_float(p_out[3]);
        if (!near_f(r, 0.25f, 0.03f) || !near_f(g, 0.50f, 0.03f) || !near_f(b, 0.25f, 0.03f) ||
            !near_f(a, 1.00f, 0.03f))
        {
            ctx->failed_check = 5;
            ctx->observed[0] = p_out[0];
            ctx->observed[1] = p_out[1];
            ctx->observed[2] = p_out[2];
            ctx->observed[3] = p_out[3];
            return 0xBAD00105u;
        }
    }

    // Check 6: Sample slot 3333 with linear sampler (slot 400) at u = 0.45 -> 0.6*texel0 + 0.4*texel1 = (0.55, 0.30, 0.45, 1.0).
    {
        uint32_t c_sample_lin[4] = {3333, 400, 8000, float_bits(0.45f)};
        if (reset_list(ctx, alloc, list) != 0) return 0xBAD00029u;
        ((set_heaps_fn)FN(list, ctx->list_set_heaps))(list, 2, heaps);
        ((set_obj_fn)FN(list, ctx->list_set_root_sig))(list, rs);
        ((set_obj_fn)FN(list, ctx->list_set_pso))(list, pso_img_sample);
        ((set_consts_fn)FN(list, ctx->list_set_root_constants))(list, 0, 4, c_sample_lin, 0);
        ((dispatch_fn)FN(list, ctx->list_dispatch))(list, 1, 1, 1);
        if (submit_and_wait(ctx, queue, list, fence, &fv) != 0) return 0xBAD0002Au;
        const float r = bits_float(p_out[0]);
        const float g = bits_float(p_out[1]);
        const float b = bits_float(p_out[2]);
        const float a = bits_float(p_out[3]);
        if (!near_f(r, 0.55f, 0.04f) || !near_f(g, 0.30f, 0.04f) || !near_f(b, 0.45f, 0.04f) ||
            !near_f(a, 1.00f, 0.04f))
        {
            ctx->failed_check = 6;
            ctx->observed[0] = p_out[0];
            ctx->observed[1] = p_out[1];
            ctx->observed[2] = p_out[2];
            ctx->observed[3] = p_out[3];
            return 0xBAD00106u;
        }
    }

    // Check 7: OOB sampled image (slot 9000) returns (0, 0, 0, 0).
    {
        uint32_t c_oob[4] = {9000, 300, 8000, float_bits(0.5f)};
        if (reset_list(ctx, alloc, list) != 0) return 0xBAD0002Bu;
        ((set_heaps_fn)FN(list, ctx->list_set_heaps))(list, 2, heaps);
        ((set_obj_fn)FN(list, ctx->list_set_root_sig))(list, rs);
        ((set_obj_fn)FN(list, ctx->list_set_pso))(list, pso_img_sample);
        ((set_consts_fn)FN(list, ctx->list_set_root_constants))(list, 0, 4, c_oob, 0);
        ((dispatch_fn)FN(list, ctx->list_dispatch))(list, 1, 1, 1);
        if (submit_and_wait(ctx, queue, list, fence, &fv) != 0) return 0xBAD0002Cu;
        if (p_out[0] != 0u || p_out[1] != 0u || p_out[2] != 0u || p_out[3] != 0u)
        {
            ctx->failed_check = 7;
            ctx->observed[0] = p_out[0];
            ctx->observed[1] = p_out[1];
            ctx->observed[2] = p_out[2];
            ctx->observed[3] = p_out[3];
            return 0xBAD00107u;
        }
    }

    // Check 8: Poison unused resource/sampler heap slots with non-descriptor data (floats, unmapped VAs, bogus
    // 1x1 mips=15 / MSAA-16 T#s, out-of-range sampler anisotropy/LOD bias). Scanning must reject them cleanly
    // without importing bogus ranges, creating invalid Vulkan images, or failing VVL; poisoned slots read 0.
    {
        uint32_t* s100 = (uint32_t*)(res_cpu.ptr + 100ull * res_inc);
        s100[0] = 0x3F800000u; s100[1] = 0x00000000u; s100[2] = 0x3F800000u; s100[3] = 0x00000000u;
        uint32_t* s101 = (uint32_t*)(res_cpu.ptr + 101ull * res_inc);
        s101[0] = 0x3F79F9FDu; s101[1] = 0x0000F9FDu; s101[2] = 0x3F79F9FDu; s101[3] = 0x0002403Cu;
        uint32_t* s102 = (uint32_t*)(res_cpu.ptr + 102ull * res_inc);
        for (int k = 0; k < 8; ++k) s102[k] = 0xBF800000u;
        // Bogus T# with 1x1, max_mip=14 (mips=15), invalid swizzle mode 15, unmapped VA.
        uint32_t* s103 = (uint32_t*)(res_cpu.ptr + 103ull * res_inc);
        s103[0] = 0x8C9A9400u; s103[1] = (130u << 20) | 0x3Eu; s103[2] = 0x80000000u;
        s103[3] = (9u << 28) | (15u << 20) | (14u << 16) | 0x0FACu;
        s103[4] = 0u; s103[5] = (14u << 4);
        // Bogus MSAA T# with last_level=15 (samples overflow) and max_mip=10.
        uint32_t* s104 = (uint32_t*)(res_cpu.ptr + 104ull * res_inc);
        s104[0] = 0x929F5200u; s104[1] = (56u << 20) | 0x99u; s104[2] = 0x80000000u;
        s104[3] = (14u << 28) | (15u << 16) | 0x0FACu;
        s104[4] = 0u; s104[5] = (10u << 4);
        // Bogus sampler with aniso=7 (128x), minLod > maxLod, extreme LOD bias.
        uint32_t* smp100 = (uint32_t*)(smp_cpu.ptr + 100ull * smp_inc);
        smp100[0] = (7u << 9);
        smp100[1] = (0xFFFu) | (0x010u << 12);
        smp100[2] = 0x1FFFu | (3u << 20) | (3u << 22) | (2u << 26);
        smp100[3] = 0xC0000000u;

        p_out[0] = 0xDEADBEEFu;
        p_out[1] = 0xDEADBEEFu;
        uint32_t c_bad_buf[4] = {100, 101, 8000, 0};
        if (reset_list(ctx, alloc, list) != 0) return 0xBAD0002Du;
        ((set_heaps_fn)FN(list, ctx->list_set_heaps))(list, 2, heaps);
        ((set_obj_fn)FN(list, ctx->list_set_root_sig))(list, rs);
        ((set_obj_fn)FN(list, ctx->list_set_pso))(list, pso_buf);
        ((set_consts_fn)FN(list, ctx->list_set_root_constants))(list, 0, 4, c_bad_buf, 0);
        ((dispatch_fn)FN(list, ctx->list_dispatch))(list, 1, 1, 1);
        if (submit_and_wait(ctx, queue, list, fence, &fv) != 0) return 0xBAD0002Eu;
        if (p_out[0] != 0u || p_out[1] != 0u)
        {
            ctx->failed_check = 8;
            ctx->observed[0] = p_out[0];
            ctx->observed[1] = p_out[1];
            return 0xBAD00108u;
        }

        uint32_t c_bad_img[4] = {103, 100, 8000, float_bits(0.5f)};
        if (reset_list(ctx, alloc, list) != 0) return 0xBAD0002Fu;
        ((set_heaps_fn)FN(list, ctx->list_set_heaps))(list, 2, heaps);
        ((set_obj_fn)FN(list, ctx->list_set_root_sig))(list, rs);
        ((set_obj_fn)FN(list, ctx->list_set_pso))(list, pso_img_sample);
        ((set_consts_fn)FN(list, ctx->list_set_root_constants))(list, 0, 4, c_bad_img, 0);
        ((dispatch_fn)FN(list, ctx->list_dispatch))(list, 1, 1, 1);
        if (submit_and_wait(ctx, queue, list, fence, &fv) != 0) return 0xBAD00030u;
        if (p_out[0] != 0u || p_out[1] != 0u || p_out[2] != 0u || p_out[3] != 0u)
        {
            ctx->failed_check = 9;
            ctx->observed[0] = p_out[0];
            ctx->observed[1] = p_out[1];
            ctx->observed[2] = p_out[2];
            ctx->observed[3] = p_out[3];
            return 0xBAD00109u;
        }
    }

    // Check 10: a depth/stencil resource with UAV access (D16_UNORM_S8_UINT, as the material classification's):
    // heap UAV stores to its depth (R16_UNORM) are read by its heap SRV (R16_UNORM_X8_TYPELESS), survive a stencil
    // clear, which copies them into the depth/stencil image first, and a depth clear replaces them.
    {
        resource_desc ddesc = tdesc;
        ddesc.format = 118; // DXGI_FORMAT_D16_UNORM_S8_UINT
        ddesc.flags = 6;    // ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS
        void* ds = NULL;
        if (((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &hp, 0, &ddesc, 0x10, NULL,
                                                                     &ctx->iid_resource, &ds) != 0)
            return 0xBAD00031u;
        heap_desc dsv_hd = {3, 1, 0, 0};
        void* dsv_heap = NULL;
        if (((create3_fn)FN(dev, ctx->dev_create_heap))(dev, &dsv_hd, &ctx->iid_heap, &dsv_heap) != 0)
            return 0xBAD00032u;
        const handle dsv = ((heap_start_fn)FN(dsv_heap, ctx->heap_cpu_start))(dsv_heap);
        ((create_dsv_fn)FN(dev, ctx->dev_create_dsv))(dev, ds, NULL, dsv);

        uav_tex2d_desc uav_ds;
        memset(&uav_ds, 0, sizeof(uav_ds));
        uav_ds.format = 56; // DXGI_FORMAT_R16_UNORM
        uav_ds.dimension = 4;
        srv_tex2d_desc srv_ds = {119, 4, 0x1688, 0, 1, 0.0f, 0}; // DXGI_FORMAT_R16_UNORM_X8_TYPELESS
        ((create_uav_fn)FN(dev, ctx->dev_create_uav))(dev, ds, NULL, &uav_ds, (handle){stg_cpu.ptr + 2ull * res_inc});
        ((create_srv_fn)FN(dev, ctx->dev_create_srv))(dev, ds, &srv_ds, (handle){stg_cpu.ptr + 3ull * res_inc});
        ((copy_simple_fn)FN(dev, ctx->dev_copy_simple))(dev, 1, (handle){res_cpu.ptr + 5001ull * res_inc},
                                                        (handle){stg_cpu.ptr + 2ull * res_inc}, 0);
        ((copy_simple_fn)FN(dev, ctx->dev_copy_simple))(dev, 1, (handle){res_cpu.ptr + 3334ull * res_inc},
                                                        (handle){stg_cpu.ptr + 3ull * res_inc}, 0);

        // Transition barriers: {resource, subresource (all), before, after} after the type and flags.
        barrier to_uav = {0, 0, ds, {0, 0}};
        barrier to_srv = {0, 0, ds, {0, 0}};
        barrier to_dsv = {0, 0, ds, {0, 0}};
        const uint32_t dsv_to_uav[3] = {0xFFFFFFFFu, 0x10, 0x08};
        const uint32_t uav_to_srv[3] = {0xFFFFFFFFu, 0x08, 0x40};
        const uint32_t srv_to_dsv[3] = {0xFFFFFFFFu, 0x40, 0x10};
        memcpy(to_uav.pad, dsv_to_uav, sizeof(dsv_to_uav));
        memcpy(to_srv.pad, uav_to_srv, sizeof(uav_to_srv));
        memcpy(to_dsv.pad, srv_to_dsv, sizeof(srv_to_dsv));
        barrier dsv_to_srv = to_srv;
        const uint32_t depth_to_srv[3] = {0xFFFFFFFFu, 0x10, 0x40};
        memcpy(dsv_to_srv.pad, depth_to_srv, sizeof(depth_to_srv));

        // The material classification's store: index 5 times 0x37800080 (1/65535 as a float).
        const float stored = 5.0f * bits_float(0x37800080u);
        uint32_t c_store[4] = {5001, float_bits(0.25f), float_bits(stored), 0};
        uint32_t c_texel0[4] = {3334, 300, 8000, float_bits(0.25f)};
        uint32_t c_texel1[4] = {3334, 300, 8000, float_bits(0.75f)};
        float seen[4];
        for (int step = 0; step < 4; ++step)
        {
            if (reset_list(ctx, alloc, list) != 0) return 0xBAD00033u;
            ((set_heaps_fn)FN(list, ctx->list_set_heaps))(list, 2, heaps);
            ((set_obj_fn)FN(list, ctx->list_set_root_sig))(list, rs);
            if (step == 0)
            {
                ((barrier_fn)FN(list, ctx->list_barrier))(list, 1, &to_uav);
                ((set_obj_fn)FN(list, ctx->list_set_pso))(list, pso_img_store);
                ((set_consts_fn)FN(list, ctx->list_set_root_constants))(list, 0, 4, c_store, 0);
                ((dispatch_fn)FN(list, ctx->list_dispatch))(list, 1, 1, 1);
                ((barrier_fn)FN(list, ctx->list_barrier))(list, 1, &to_srv);
            }
            else if (step == 2 || step == 3)
            {
                ((barrier_fn)FN(list, ctx->list_barrier))(list, 1, &to_dsv);
                if (step == 2)
                    ((clear_dsv_fn)FN(list, ctx->list_clear_dsv))(list, dsv, 2 /*STENCIL*/, 1.0f, 3, 0, NULL);
                else
                    ((clear_dsv_fn)FN(list, ctx->list_clear_dsv))(list, dsv, 1 /*DEPTH*/, 0.5f, 0, 0, NULL);
                ((barrier_fn)FN(list, ctx->list_barrier))(list, 1, &dsv_to_srv);
            }
            ((set_obj_fn)FN(list, ctx->list_set_pso))(list, pso_img_sample);
            ((set_consts_fn)FN(list, ctx->list_set_root_constants))(list, 0, 4, step == 1 ? c_texel0 : c_texel1, 0);
            ((dispatch_fn)FN(list, ctx->list_dispatch))(list, 1, 1, 1);
            if (submit_and_wait(ctx, queue, list, fence, &fv) != 0) return 0xBAD00034u;
            seen[step] = bits_float(p_out[0]);
        }
        // Texel 1 holds unorm 5 (the D16 bits the console stores) through each step but the depth clear.
        if (!near_f(seen[0] * 65535.0f, 5.0f, 0.01f) || !near_f(seen[1], 0.25f, 0.0001f) ||
            !near_f(seen[2] * 65535.0f, 5.0f, 0.01f) || !near_f(seen[3], 0.5f, 0.0001f))
        {
            ctx->failed_check = 10;
            ctx->observed[0] = float_bits(seen[0]);
            ctx->observed[1] = float_bits(seen[1]);
            ctx->observed[2] = float_bits(seen[2]);
            ctx->observed[3] = float_bits(seen[3]);
            return 0xBAD0010Au;
        }
        ((release_fn)FN(dsv_heap, ctx->unknown_release))(dsv_heap);
        ((release_fn)FN(ds, ctx->unknown_release))(ds);
    }

    ((release_fn)FN(tex, ctx->unknown_release))(tex);
    ((release_fn)FN(buf_out, ctx->unknown_release))(buf_out);
    ((release_fn)FN(buf_typed, ctx->unknown_release))(buf_typed);
    ((release_fn)FN(buf_b, ctx->unknown_release))(buf_b);
    ((release_fn)FN(buf_a, ctx->unknown_release))(buf_a);
    ((release_fn)FN(pso_img_sample, ctx->unknown_release))(pso_img_sample);
    ((release_fn)FN(pso_img_store, ctx->unknown_release))(pso_img_store);
    ((release_fn)FN(pso_buf, ctx->unknown_release))(pso_buf);
    ((release_fn)FN(rs, ctx->unknown_release))(rs);
    ((release_fn)FN(rs_blob, ctx->unknown_release))(rs_blob);
    ((release_fn)FN(stg_heap, ctx->unknown_release))(stg_heap);
    ((release_fn)FN(smp_heap, ctx->unknown_release))(smp_heap);
    ((release_fn)FN(res_heap, ctx->unknown_release))(res_heap);
    ((release_fn)FN(fence, ctx->unknown_release))(fence);
    ((release_fn)FN(list, ctx->unknown_release))(list);
    ((release_fn)FN(alloc, ctx->unknown_release))(alloc);
    ((release_fn)FN(queue, ctx->unknown_release))(queue);
    ((release_fn)FN(dev, ctx->unknown_release))(dev);
    return 0x600D0D12u;
}
