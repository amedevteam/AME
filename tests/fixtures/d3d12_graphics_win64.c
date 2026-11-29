// Win64 title-side driver of the d3d12_xs graphics path: a render target and RTV, a graphics PSO built from a
// pipeline state stream laid out like GTA 6's (real VS + PS from shaders.rpf), ClearRenderTargetView, viewport,
// scissor, DrawInstanced(3) and CopyTextureRegion into a readback buffer. Method slots come from the host
// (generated d3d12x_slots.hpp).
//
// The VS is a fullscreen triangle generated from SV_VertexID and the PS writes 0 to its only (red) channel, so with
// the scissor on the left half the left half's red becomes 0 and the right half keeps the clear colour.
//
// A second draw scissored to the bottom-right quadrant uses VS_ImGui_BANK_ONLY with the same PS. That VS reads all
// three kinds of root data: its vertices from a root SRV (t0, a self-describing buffer: header dwords 0, 1 and 3
// give offset << 7 | stride / 4 << 5 of position, UV and RGBA8 colour), a vertex base from a root constant (b500,
// added to SV_VertexID) and its transform from a CBV in a descriptor table (b5, rows at 0x00, 0x10 and 0x30). Only
// vertices 3..5 form a triangle covering the target, so the quadrant's red becomes 0 only if all three arrive.
//
// A third draw uses the same VS with a RECT topology PSO and D3D_PRIMITIVE_TOPOLOGY_RECTLIST, scissored to the top
// quarter of the right half. Vertices 6..8 are three corners of the top-right quadrant with the right angle at the
// second vertex (as GTA 6 orders them); the triangle alone misses the top-right corner, the rectangle covers it.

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

// Filled by tests/test_d3d12_graphics.cpp.
typedef struct
{
    const void* vs;
    uint64_t vs_size;
    const void* ps;
    uint64_t ps_size;
    GUID iid_device, iid_queue, iid_allocator, iid_list, iid_heap, iid_root_signature, iid_pso, iid_resource, iid_fence;
    uint32_t unknown_release;
    uint32_t dev_create_queue, dev_create_allocator, dev_create_list_x, dev_create_heap, dev_increment;
    uint32_t dev_create_root_signature, dev_create_pipeline_state, dev_create_committed, dev_create_rtv;
    uint32_t dev_create_fence;
    uint32_t heap_cpu_start;
    uint32_t res_map;
    uint32_t list_close, list_clear_rtv, list_set_rts, list_viewports, list_scissors, list_topology, list_set_pso;
    uint32_t list_set_root_sig, list_draw, list_barrier, list_copy_texture;
    uint32_t queue_execute, queue_signal;
    uint32_t fence_completed, fence_set_event;
    uint32_t blob_pointer, blob_size;
    uint32_t width, height;
    // Second draw: VS_ImGui_BANK_ONLY, which reads root data (see the header comment).
    const void* root_vs;
    uint64_t root_vs_size;
    const void* a8_ps;
    uint64_t a8_ps_size;
    uint32_t dev_create_cbv, heap_gpu_start, res_gpu_va;
    uint32_t list_set_heaps, list_set_root_table, list_set_root_srv, list_set_root_constant;
    uint32_t list_blend_factor;
    // out
    uint32_t left_pixel, right_pixel, root_pixel;
    uint32_t left_mismatches, right_mismatches, root_mismatches;
    uint32_t rect_pixel, rect_mismatches;
    uint32_t a8_tl, a8_tr, a8_br, a8_bl;
    uint32_t a8_mismatches;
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

int _fltused = 0;

#define FN(obj, slot) ((*(void***)(obj))[(slot)])

typedef struct
{
    uint64_t ptr;
} handle;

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

// D3D12_ROOT_PARAMETER1: the union holds a table {count, ranges}, constants {register, space, count} or a root
// descriptor {register, space, flags}.
typedef struct
{
    uint32_t type, pad0;
    union
    {
        struct
        {
            uint32_t num_ranges, pad1;
            const range1* ranges;
        } table;
        struct
        {
            uint32_t shader_register, space, value;
        } words;
    } u;
    uint32_t visibility, pad2;
} root_param1;

typedef struct
{
    uint64_t location;
    uint32_t size, pad0;
} cbv_desc;

typedef struct
{
    uint32_t version, pad0;
    uint32_t num_params, pad1;
    const void* params;
    uint32_t num_samplers, pad2;
    const void* samplers;
    uint32_t flags, pad3;
} versioned_rs_desc;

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
    float x, y, w, h, min_depth, max_depth;
} viewport;

typedef struct
{
    int32_t left, top, right, bottom;
} rect;

typedef struct
{
    uint32_t type, flags;
    void* resource;
    uint64_t pad[2];
} barrier;

typedef struct
{
    void* resource;
    uint32_t type, pad0;
    uint64_t offset;
    uint32_t format, width, height, depth, row_pitch, pad1;
} copy_location;

// GTA 6's pipeline state stream (Xbox subobject numbering): every entry starts on 8 bytes, the payload follows the
// 4-byte type at its natural alignment.
typedef struct
{
    uint32_t root_type, pad0;
    void* root_signature;
    uint32_t vs_type, pad1;
    const void* vs;
    uint64_t vs_size;
    uint32_t ps_type, pad2;
    const void* ps;
    uint64_t ps_size;
    uint32_t raster_type;
    uint32_t raster[11]; // D3D12_RASTERIZER_DESC
    uint32_t ds_type;
    uint32_t ds[14]; // D3D12_DEPTH_STENCIL_DESC1
    uint32_t pad3;
    uint32_t rt_type;
    uint32_t rt[9]; // D3D12_RT_FORMAT_ARRAY
    uint32_t topology_type, topology;
    uint32_t sample_type, sample_count, sample_quality, pad4;
} pso_stream;

typedef struct
{
    uint32_t root_type, pad0;
    void* root_signature;
    uint32_t vs_type, pad1;
    const void* vs;
    uint64_t vs_size;
    uint32_t ps_type, pad2;
    const void* ps;
    uint64_t ps_size;
    uint32_t blend_type;
    uint32_t blend[82]; // D3D12_BLEND_DESC
    uint32_t pad_blend;
    uint32_t raster_type;
    uint32_t raster[11]; // D3D12_RASTERIZER_DESC
    uint32_t ds_type;
    uint32_t ds[14]; // D3D12_DEPTH_STENCIL_DESC1
    uint32_t pad3;
    uint32_t rt_type;
    uint32_t rt[9]; // D3D12_RT_FORMAT_ARRAY
    uint32_t topology_type, topology;
    uint32_t sample_type, sample_count, sample_quality, pad4;
} pso_stream_blend;

typedef struct
{
    uint64_t size;
    const void* stream;
} stream_desc;

typedef HRESULT (*create3_fn)(void*, const void*, const GUID*, void**);
typedef HRESULT (*create_alloc_fn)(void*, uint32_t, const GUID*, void**);
typedef HRESULT (*create_list_x_fn)(void*, const list_desc_x*, void*, void*, const GUID*, void**);
typedef uint32_t (*increment_fn)(void*, uint32_t);
typedef HRESULT (*create_rs_fn)(void*, uint32_t, const void*, size_t, const GUID*, void**);
typedef HRESULT (*create_committed_fn)(void*, const heap_props*, uint32_t, const resource_desc*, uint32_t, const void*,
                                       const GUID*, void**);
typedef void (*create_rtv_fn)(void*, void*, const void*, handle);
typedef HRESULT (*create_fence_fn)(void*, uint64_t, uint32_t, const GUID*, void**);
typedef handle (*heap_start_fn)(void*);
typedef HRESULT (*map_fn)(void*, uint32_t, const void*, void**);
typedef HRESULT (*void_hr_fn)(void*);
typedef void (*clear_rtv_fn)(void*, handle, const float*, uint32_t, const rect*);
typedef void (*set_rts_fn)(void*, uint32_t, const handle*, uint32_t, const handle*);
typedef void (*viewports_fn)(void*, uint32_t, const viewport*);
typedef void (*scissors_fn)(void*, uint32_t, const rect*);
typedef void (*topology_fn)(void*, uint32_t);
typedef void (*set_obj_fn)(void*, void*);
typedef void (*draw_fn)(void*, uint32_t, uint32_t, uint32_t, uint32_t);
typedef void (*barrier_fn)(void*, uint32_t, const barrier*);
typedef void (*copy_texture_fn)(void*, const copy_location*, uint32_t, uint32_t, uint32_t, const copy_location*,
                                const void*);
typedef void (*execute_fn)(void*, uint32_t, void* const*);
typedef HRESULT (*signal_fn)(void*, void*, uint64_t);
typedef uint64_t (*completed_fn)(void*);
typedef HRESULT (*set_event_fn)(void*, uint64_t, uint64_t);
typedef void* (*blob_ptr_fn)(void*);
typedef size_t (*blob_size_fn)(void*);
typedef uint32_t (*release_fn)(void*);
typedef void (*create_cbv_fn)(void*, const cbv_desc*, handle);
typedef uint64_t (*gpu_va_fn)(void*);
typedef void (*set_heaps_fn)(void*, uint32_t, void* const*);
typedef void (*set_table_fn)(void*, uint32_t, handle);
typedef void (*set_va_fn)(void*, uint32_t, uint64_t);
typedef void (*set_constant_fn)(void*, uint32_t, uint32_t, uint32_t);
typedef void (*blend_factor_fn)(void*, const float*);

static void* make_upload(fixture_context* ctx, void* dev, uint64_t bytes, uint32_t** mapped)
{
    heap_props hp = {2, 0, 0, 1, 1}; // UPLOAD
    resource_desc rd = {1, 0, 0, bytes, 1, 1, 1, 0, 1, 0, 1, 0};
    void* res = 0;
    if (((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &hp, 0, &rd, 0, 0, &ctx->iid_resource, &res) < 0)
    {
        return 0;
    }
    ((map_fn)FN(res, ctx->res_map))(res, 0, 0, (void**)mapped);
    return *mapped ? res : 0;
}

uint64_t main_entry(fixture_context* ctx, uint64_t unused1, uint64_t unused2, uint64_t unused3)
{
    (void)unused1;
    (void)unused2;
    (void)unused3;
    const uint32_t w = ctx->width;
    const uint32_t h = ctx->height;
    const uint32_t row_pitch = w * 4;

    uint32_t params[20];
    memset(params, 0, sizeof(params));
    params[0] = 1;
    void* dev = 0;
    if (D3D12XboxCreateDevice(0, params, &ctx->iid_device, &dev) < 0 || !dev)
    {
        return 0x5C1F0000u; // no usable Vulkan device: the host skips
    }

    queue_desc qd = {0, 0, 0, 0}; // DIRECT
    void* queue = 0;
    void* alloc = 0;
    void* list = 0;
    if (((create3_fn)FN(dev, ctx->dev_create_queue))(dev, &qd, &ctx->iid_queue, &queue) < 0 ||
        ((create_alloc_fn)FN(dev, ctx->dev_create_allocator))(dev, 0, &ctx->iid_allocator, &alloc) < 0)
    {
        return 0xBAD0E001u;
    }
    list_desc_x ld = {0, 0, 0, 0};
    if (((create_list_x_fn)FN(dev, ctx->dev_create_list_x))(dev, &ld, alloc, 0, &ctx->iid_list, &list) < 0)
    {
        return 0xBAD0E002u;
    }

    heap_desc hd = {2, 2, 0, 0}; // RTV, not shader visible
    void* rtv_heap = 0;
    if (((create3_fn)FN(dev, ctx->dev_create_heap))(dev, &hd, &ctx->iid_heap, &rtv_heap) < 0)
    {
        return 0xBAD0E003u;
    }
    const uint32_t rtv_inc = ((increment_fn)FN(dev, ctx->dev_increment))(dev, 2);
    const handle rtv = ((heap_start_fn)FN(rtv_heap, ctx->heap_cpu_start))(rtv_heap);
    const handle a8_rtv = {rtv.ptr + rtv_inc};

    const versioned_rs_desc rsd = {2, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    void* blob = 0;
    void* error = 0;
    void* rs = 0;
    if (D3D12SerializeVersionedRootSignature(&rsd, &blob, &error) < 0 || !blob ||
        ((create_rs_fn)FN(dev, ctx->dev_create_root_signature))(
            dev, 0, ((blob_ptr_fn)FN(blob, ctx->blob_pointer))(blob), ((blob_size_fn)FN(blob, ctx->blob_size))(blob),
            &ctx->iid_root_signature, &rs) < 0)
    {
        return 0xBAD0E004u;
    }
    ((release_fn)FN(blob, ctx->unknown_release))(blob);

    pso_stream ps;
    memset(&ps, 0, sizeof(ps));
    ps.root_type = 0;
    ps.root_signature = rs;
    ps.vs_type = 1;
    ps.vs = ctx->vs;
    ps.vs_size = ctx->vs_size;
    ps.ps_type = 2;
    ps.ps = ctx->ps;
    ps.ps_size = ctx->ps_size;
    ps.raster_type = 10;
    ps.raster[0] = 3; // solid
    ps.raster[1] = 1; // cull none
    ps.raster[6] = 1; // depth clip
    ps.ds_type = 21;  // depth/stencil disabled
    ps.ds[1] = 0;
    ps.ds[2] = 8;
    ps.rt_type = 15;
    ps.rt[0] = 28; // R8G8B8A8_UNORM
    ps.rt[8] = 1;
    ps.topology_type = 14;
    ps.topology = 3; // triangle
    ps.sample_type = 17;
    ps.sample_count = 1;
    const stream_desc sd = {sizeof(ps), &ps};
    void* pso = 0;
    if (((create3_fn)FN(dev, ctx->dev_create_pipeline_state))(dev, &sd, &ctx->iid_pso, &pso) < 0 || !pso)
    {
        return 0xBAD0E005u;
    }

    heap_props default_heap = {1, 0, 0, 1, 1};
    heap_props readback_heap = {3, 0, 0, 1, 1};
    resource_desc td = {3, 0, 0, w, h, 1, 1, 28, 1, 0, 0, 1}; // 2D, RGBA8, ALLOW_RENDER_TARGET
    resource_desc bd = {1, 0, 0, (uint64_t)row_pitch * h, 1, 1, 1, 0, 1, 0, 1, 0};
    void* target = 0;
    void* readback = 0;
    if (((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &default_heap, 0, &td, 4, 0, &ctx->iid_resource,
                                                                  &target) < 0 ||
        ((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &readback_heap, 0, &bd, 0, 0, &ctx->iid_resource,
                                                                  &readback) < 0)
    {
        return 0xBAD0E006u;
    }
    uint32_t* pixels = 0;
    ((map_fn)FN(readback, ctx->res_map))(readback, 0, 0, (void**)&pixels);
    if (!pixels)
    {
        return 0xBAD0E007u;
    }
    for (uint32_t i = 0; i < w * h; ++i)
    {
        pixels[i] = 0x12345678u;
    }
    ((create_rtv_fn)FN(dev, ctx->dev_create_rtv))(dev, target, 0, rtv);

    const float red[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    const viewport vp = {0.0f, 0.0f, (float)w, (float)h, 0.0f, 1.0f};
    const rect left_half = {0, 0, (int32_t)(w / 2), (int32_t)h};
    ((clear_rtv_fn)FN(list, ctx->list_clear_rtv))(list, rtv, red, 0, 0);
    ((set_rts_fn)FN(list, ctx->list_set_rts))(list, 1, &rtv, 0, 0);
    ((viewports_fn)FN(list, ctx->list_viewports))(list, 1, &vp);
    ((scissors_fn)FN(list, ctx->list_scissors))(list, 1, &left_half);
    ((topology_fn)FN(list, ctx->list_topology))(list, 4); // TRIANGLELIST
    ((set_obj_fn)FN(list, ctx->list_set_root_sig))(list, rs);
    ((set_obj_fn)FN(list, ctx->list_set_pso))(list, pso);
    ((draw_fn)FN(list, ctx->list_draw))(list, 3, 1, 0, 0);

    // Root data draw (header comment): table { CBV b5 at descriptor 1 }, root SRV t0, one root constant b500.
    const range1 cbv_range = {2, 1, 5, 0, 0, 1};
    root_param1 rparams[3];
    memset(rparams, 0, sizeof(rparams));
    rparams[0].type = 0;
    rparams[0].u.table.num_ranges = 1;
    rparams[0].u.table.ranges = &cbv_range;
    rparams[1].type = 3; // SRV
    rparams[2].type = 1; // 32-bit constants
    rparams[2].u.words.shader_register = 500;
    rparams[2].u.words.value = 1;
    const versioned_rs_desc root_rsd = {2, 0, 3, 0, rparams, 0, 0, 0, 0, 0};
    void* root_rs = 0;
    if (D3D12SerializeVersionedRootSignature(&root_rsd, &blob, &error) < 0 || !blob ||
        ((create_rs_fn)FN(dev, ctx->dev_create_root_signature))(
            dev, 0, ((blob_ptr_fn)FN(blob, ctx->blob_pointer))(blob), ((blob_size_fn)FN(blob, ctx->blob_size))(blob),
            &ctx->iid_root_signature, &root_rs) < 0)
    {
        return 0xBAD0E010u;
    }
    ((release_fn)FN(blob, ctx->unknown_release))(blob);
    ps.root_signature = root_rs;
    ps.vs = ctx->root_vs;
    ps.vs_size = ctx->root_vs_size;
    void* root_pso = 0;
    if (((create3_fn)FN(dev, ctx->dev_create_pipeline_state))(dev, &sd, &ctx->iid_pso, &root_pso) < 0 || !root_pso)
    {
        return 0xBAD0E011u;
    }
    const heap_desc view_hd = {0, 2, 1, 0}; // CBV_SRV_UAV, shader visible
    void* view_heap = 0;
    if (((create3_fn)FN(dev, ctx->dev_create_heap))(dev, &view_hd, &ctx->iid_heap, &view_heap) < 0)
    {
        return 0xBAD0E012u;
    }
    uint32_t* vb = 0;
    uint32_t* cb = 0;
    void* vb_res = make_upload(ctx, dev, 256, &vb);
    void* cb_res = make_upload(ctx, dev, 256, &cb);
    if (!vb_res || !cb_res)
    {
        return 0xBAD0E013u;
    }
    // 16-byte header, then 20-byte vertices {float2 position, float2 uv, RGBA8 colour}.
    vb[0] = (16u << 7) | (5u << 5);
    vb[1] = (24u << 7) | (5u << 5);
    vb[2] = 0;
    vb[3] = (32u << 7) | (5u << 5);
    const float corners[9][2] = {{0.0f, 0.0f},  {0.0f, 0.0f}, {0.0f, 0.0f}, {-1.0f, -1.0f}, {3.0f, -1.0f},
                                 {-1.0f, 3.0f}, {0.0f, 1.0f}, {0.0f, 0.0f}, {1.0f, 0.0f}};
    for (uint32_t v = 0; v < 9; ++v)
    {
        float* f = (float*)(vb + 4 + v * 5);
        f[0] = corners[v][0];
        f[1] = corners[v][1];
        f[2] = 0.0f;
        f[3] = 0.0f;
        vb[4 + v * 5 + 4] = 0xFFFFFFFFu;
    }
    // pos = (x * row0 + y * row1 + row3): identity in x / y, z = 0, w = 1.
    float* m = (float*)cb;
    for (uint32_t i = 0; i < 16; ++i)
    {
        m[i] = 0.0f;
    }
    m[0] = 1.0f;
    m[5] = 1.0f;
    m[15] = 1.0f;
    const uint32_t inc = ((increment_fn)FN(dev, ctx->dev_increment))(dev, 0);
    const handle view_cpu = ((heap_start_fn)FN(view_heap, ctx->heap_cpu_start))(view_heap);
    const handle view_gpu = ((heap_start_fn)FN(view_heap, ctx->heap_gpu_start))(view_heap);
    const cbv_desc cd = {((gpu_va_fn)FN(cb_res, ctx->res_gpu_va))(cb_res), 256, 0};
    ((create_cbv_fn)FN(dev, ctx->dev_create_cbv))(dev, &cd, (handle){view_cpu.ptr + inc});
    const rect bottom_right = {(int32_t)(w / 2), (int32_t)(h / 2), (int32_t)w, (int32_t)h};
    ((scissors_fn)FN(list, ctx->list_scissors))(list, 1, &bottom_right);
    ((set_heaps_fn)FN(list, ctx->list_set_heaps))(list, 1, &view_heap);
    ((set_obj_fn)FN(list, ctx->list_set_root_sig))(list, root_rs);
    ((set_obj_fn)FN(list, ctx->list_set_pso))(list, root_pso);
    ((set_table_fn)FN(list, ctx->list_set_root_table))(list, 0, view_gpu);
    ((set_va_fn)FN(list, ctx->list_set_root_srv))(list, 1, ((gpu_va_fn)FN(vb_res, ctx->res_gpu_va))(vb_res));
    ((set_constant_fn)FN(list, ctx->list_set_root_constant))(list, 2, 3, 0);
    ((draw_fn)FN(list, ctx->list_draw))(list, 3, 1, 0, 0);

    // RECTLIST draw (header comment).
    ps.topology = 19; // D3D12XBOX_PRIMITIVE_TOPOLOGY_TYPE_RECT
    void* rect_pso = 0;
    if (((create3_fn)FN(dev, ctx->dev_create_pipeline_state))(dev, &sd, &ctx->iid_pso, &rect_pso) < 0 || !rect_pso)
    {
        return 0xBAD0E014u;
    }
    const rect top_right = {(int32_t)(w / 2), 0, (int32_t)w, (int32_t)(h / 4)};
    ((scissors_fn)FN(list, ctx->list_scissors))(list, 1, &top_right);
    ((set_obj_fn)FN(list, ctx->list_set_pso))(list, rect_pso);
    ((set_constant_fn)FN(list, ctx->list_set_root_constant))(list, 2, 6, 0);
    ((topology_fn)FN(list, ctx->list_topology))(list, 17); // D3D_PRIMITIVE_TOPOLOGY_RECTLIST
    ((draw_fn)FN(list, ctx->list_draw))(list, 3, 1, 0, 0);

    const barrier to_copy = {0, 0, target, {0, 0}};
    ((barrier_fn)FN(list, ctx->list_barrier))(list, 1, &to_copy);
    const copy_location src = {target, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const copy_location dst = {readback, 1, 0, 0, 28, w, h, 1, row_pitch, 0};
    ((copy_texture_fn)FN(list, ctx->list_copy_texture))(list, &dst, 0, 0, 0, &src, 0);

    // A8_UNORM target: full clear (color[3] = 1.0 -> 255), rect clear right half (color[3] = 0.5 -> 128),
    // blend bottom half with D3D12_BLEND_BLEND_FACTOR (blend_factor[3] = 0.75 -> BL 191, BR 96), then blend
    // bottom-left with D3D12_BLEND_DEST_ALPHA (dst * dst -> 143).
    const uint32_t a8_row_pitch = 256;
    resource_desc a8_td = {3, 0, 0, w, h, 1, 1, 65, 1, 0, 0, 1}; // 2D, A8_UNORM, ALLOW_RENDER_TARGET
    resource_desc a8_bd = {1, 0, 0, (uint64_t)a8_row_pitch * h, 1, 1, 1, 0, 1, 0, 1, 0};
    void* a8_target = 0;
    void* a8_readback = 0;
    if (((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &default_heap, 0, &a8_td, 4, 0,
                                                                  &ctx->iid_resource, &a8_target) < 0 ||
        ((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &readback_heap, 0, &a8_bd, 0, 0,
                                                                  &ctx->iid_resource, &a8_readback) < 0)
    {
        return 0xBAD0E015u;
    }
    uint8_t* a8_pixels = 0;
    ((map_fn)FN(a8_readback, ctx->res_map))(a8_readback, 0, 0, (void**)&a8_pixels);
    if (!a8_pixels)
    {
        return 0xBAD0E016u;
    }
    memset(a8_pixels, 0x5Au, (size_t)a8_row_pitch * h);
    ((create_rtv_fn)FN(dev, ctx->dev_create_rtv))(dev, a8_target, 0, a8_rtv);

    pso_stream_blend a8_ps;
    memset(&a8_ps, 0, sizeof(a8_ps));
    a8_ps.root_type = 0;
    a8_ps.root_signature = rs;
    a8_ps.vs_type = 1;
    a8_ps.vs = ctx->vs;
    a8_ps.vs_size = ctx->vs_size;
    a8_ps.ps_type = 2;
    a8_ps.ps = ctx->a8_ps;
    a8_ps.ps_size = ctx->a8_ps_size;
    a8_ps.blend_type = 8; // D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND
    a8_ps.blend[2] = 1;   // BlendEnable
    a8_ps.blend[4] = 1;   // SrcBlend = ZERO
    a8_ps.blend[5] = 2;   // DestBlend = ONE
    a8_ps.blend[6] = 1;   // BlendOp = ADD
    a8_ps.blend[7] = 1;   // SrcBlendAlpha = ZERO
    a8_ps.blend[8] = 14;  // DestBlendAlpha = BLEND_FACTOR
    a8_ps.blend[9] = 1;   // BlendOpAlpha = ADD
    a8_ps.blend[11] = 0xFu; // RenderTargetWriteMask
    a8_ps.raster_type = 10;
    a8_ps.raster[0] = 3;
    a8_ps.raster[1] = 1;
    a8_ps.raster[6] = 1;
    a8_ps.ds_type = 21;
    a8_ps.ds[1] = 0;
    a8_ps.ds[2] = 8;
    a8_ps.rt_type = 15;
    a8_ps.rt[0] = 65; // DXGI_FORMAT_A8_UNORM
    a8_ps.rt[8] = 1;
    a8_ps.topology_type = 14;
    a8_ps.topology = 3;
    a8_ps.sample_type = 17;
    a8_ps.sample_count = 1;
    const stream_desc a8_sd = {sizeof(a8_ps), &a8_ps};
    void* a8_factor_pso = 0;
    if (((create3_fn)FN(dev, ctx->dev_create_pipeline_state))(dev, &a8_sd, &ctx->iid_pso, &a8_factor_pso) < 0 ||
        !a8_factor_pso)
    {
        return 0xBAD0E017u;
    }
    a8_ps.blend[8] = 7; // DestBlendAlpha = DEST_ALPHA
    void* a8_dst_pso = 0;
    if (((create3_fn)FN(dev, ctx->dev_create_pipeline_state))(dev, &a8_sd, &ctx->iid_pso, &a8_dst_pso) < 0 ||
        !a8_dst_pso)
    {
        return 0xBAD0E018u;
    }

    const float a8_one[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    const float a8_half[4] = {0.0f, 0.0f, 0.0f, 0.5f};
    const float a8_bf[4] = {0.0f, 0.0f, 0.0f, 0.75f};
    const rect right_half = {(int32_t)(w / 2), 0, (int32_t)w, (int32_t)h};
    const rect bottom_half = {0, (int32_t)(h / 2), (int32_t)w, (int32_t)h};
    const rect bottom_left = {0, (int32_t)(h / 2), (int32_t)(w / 2), (int32_t)h};
    ((clear_rtv_fn)FN(list, ctx->list_clear_rtv))(list, a8_rtv, a8_one, 0, 0);
    ((clear_rtv_fn)FN(list, ctx->list_clear_rtv))(list, a8_rtv, a8_half, 1, &right_half);
    ((set_rts_fn)FN(list, ctx->list_set_rts))(list, 1, &a8_rtv, 0, 0);
    ((viewports_fn)FN(list, ctx->list_viewports))(list, 1, &vp);
    ((topology_fn)FN(list, ctx->list_topology))(list, 4); // TRIANGLELIST
    ((set_obj_fn)FN(list, ctx->list_set_root_sig))(list, rs);
    ((blend_factor_fn)FN(list, ctx->list_blend_factor))(list, a8_bf);
    ((scissors_fn)FN(list, ctx->list_scissors))(list, 1, &bottom_half);
    ((set_obj_fn)FN(list, ctx->list_set_pso))(list, a8_factor_pso);
    ((draw_fn)FN(list, ctx->list_draw))(list, 3, 1, 0, 0);
    ((scissors_fn)FN(list, ctx->list_scissors))(list, 1, &bottom_left);
    ((set_obj_fn)FN(list, ctx->list_set_pso))(list, a8_dst_pso);
    ((draw_fn)FN(list, ctx->list_draw))(list, 3, 1, 0, 0);

    const barrier a8_to_copy = {0, 0, a8_target, {0, 0}};
    ((barrier_fn)FN(list, ctx->list_barrier))(list, 1, &a8_to_copy);
    const copy_location a8_src = {a8_target, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const copy_location a8_dst = {a8_readback, 1, 0, 0, 65, w, h, 1, a8_row_pitch, 0};
    ((copy_texture_fn)FN(list, ctx->list_copy_texture))(list, &a8_dst, 0, 0, 0, &a8_src, 0);

    if (((void_hr_fn)FN(list, ctx->list_close))(list) < 0)
    {
        return 0xBAD0E008u;
    }

    void* fence = 0;
    if (((create_fence_fn)FN(dev, ctx->dev_create_fence))(dev, 0, 0, &ctx->iid_fence, &fence) < 0)
    {
        return 0xBAD0E009u;
    }
    ((execute_fn)FN(queue, ctx->queue_execute))(queue, 1, &list);
    if (((signal_fn)FN(queue, ctx->queue_signal))(queue, fence, 1) < 0 ||
        ((set_event_fn)FN(fence, ctx->fence_set_event))(fence, 1, 0) < 0 ||
        ((completed_fn)FN(fence, ctx->fence_completed))(fence) != 1)
    {
        return 0xBAD0E00Au;
    }

    ctx->left_pixel = pixels[0];
    ctx->right_pixel = pixels[(h / 2 - 1) * w + w - 1];
    ctx->rect_pixel = pixels[w - 1];
    ctx->root_pixel = pixels[(h - 1) * w + w - 1];
    for (uint32_t y = 0; y < h; ++y)
    {
        for (uint32_t x = 0; x < w; ++x)
        {
            const uint32_t p = pixels[y * w + x];
            // The PS exports only its first channel (red); the others are undefined in D3D as well.
            if (x < w / 2 && (p & 0xFFu) != (ctx->left_pixel & 0xFFu))
            {
                ++ctx->left_mismatches;
            }
            if (x >= w / 2 && y >= h / 4 && y < h / 2 && p != ctx->right_pixel)
            {
                ++ctx->right_mismatches;
            }
            if (x >= w / 2 && y < h / 4 && (p & 0xFFu) != (ctx->rect_pixel & 0xFFu))
            {
                ++ctx->rect_mismatches;
            }
            if (x >= w / 2 && y >= h / 2 && (p & 0xFFu) != (ctx->root_pixel & 0xFFu))
            {
                ++ctx->root_mismatches;
            }
        }
    }

    ctx->a8_tl = a8_pixels[0];
    ctx->a8_tr = a8_pixels[w - 1];
    ctx->a8_bl = a8_pixels[(h - 1) * a8_row_pitch];
    ctx->a8_br = a8_pixels[(h - 1) * a8_row_pitch + w - 1];
    for (uint32_t y = 0; y < h; ++y)
    {
        for (uint32_t x = 0; x < w; ++x)
        {
            const uint32_t v = a8_pixels[y * a8_row_pitch + x];
            const uint32_t want = (y < h / 2) ? (x < w / 2 ? ctx->a8_tl : ctx->a8_tr)
                                              : (x < w / 2 ? ctx->a8_bl : ctx->a8_br);
            if (v != want)
            {
                ++ctx->a8_mismatches;
            }
        }
    }

    void* objects[] = {a8_dst_pso, a8_factor_pso, a8_readback, a8_target, rect_pso, fence, readback, target, cb_res,
                       vb_res,     view_heap,     root_pso,    root_rs,   pso,      rs,    rtv_heap, list,   alloc,
                       queue,      dev};
    for (size_t i = 0; i < sizeof(objects) / sizeof(objects[0]); ++i)
    {
        ((release_fn)FN(objects[i], ctx->unknown_release))(objects[i]);
    }
    return 0x600D0D12u;
}
