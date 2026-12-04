// Win64 title-side driver of d3d12_xs queries: occlusion queries nested the way GTA 6 nests them (per-object
// queries inside a per-context one), a binary occlusion query inside an occlusion query, a pipeline statistics
// query around all of them, a query open across a memory wait the CPU releases after ExecuteCommandLists, and a
// slot that is resolved without ever being begun. Then SetPredication on 64-bit predicates, with each draw in an
// occlusion query, so a skipped draw counts 0. The draws are a fullscreen triangle (real VS + PS from
// shaders.rpf) scissored to squares, so each one passes a known number of samples. Slots come from the host.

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

// Filled by tests/test_d3d12_query.cpp.
typedef struct
{
    const void* vs;
    uint64_t vs_size;
    const void* ps;
    uint64_t ps_size;
    GUID iid_device, iid_queue, iid_allocator, iid_list, iid_heap, iid_root_signature, iid_pso, iid_resource, iid_fence;
    GUID iid_query_heap;
    uint32_t unknown_release;
    uint32_t dev_create_queue, dev_create_allocator, dev_create_list_x, dev_create_heap, dev_create_root_signature;
    uint32_t dev_create_pipeline_state, dev_create_committed, dev_create_rtv, dev_create_fence, dev_create_query_heap;
    uint32_t heap_cpu_start;
    uint32_t res_map, res_gpu_va;
    uint32_t list_close, list_clear_rtv, list_set_rts, list_viewports, list_scissors, list_topology, list_set_pso;
    uint32_t list_set_root_sig, list_draw, list_begin_query, list_end_query, list_resolve_query, list_wait32;
    uint32_t list_set_predication;
    uint32_t queue_execute, queue_signal;
    uint32_t fence_completed, fence_set_event;
    uint32_t blob_pointer, blob_size;
    // out: the resolved results (see main_entry)
    uint64_t occlusion[6];
    uint64_t second_nested;
    uint64_t overlapping[2];
    uint64_t statistics[11];
    uint64_t predicated[4];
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
#define SIZE 64u
#define QUERY_OCCLUSION 0u
#define QUERY_BINARY 1u
#define QUERY_STATISTICS 3u
#define CMP_EQUAL 3u // D3D12_COMPARISON_FUNC_EQUAL
#define PRED_EQUAL_ZERO 0u
#define PRED_NOT_EQUAL_ZERO 1u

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
    uint32_t type, count, node_mask;
} query_heap_desc;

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

// The pipeline state stream of d3d12_graphics_win64.c.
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
    uint32_t raster[11];
    uint32_t ds_type;
    uint32_t ds[14];
    uint32_t pad3;
    uint32_t rt_type;
    uint32_t rt[9];
    uint32_t topology_type, topology;
    uint32_t sample_type, sample_count, sample_quality, pad4;
} pso_stream;

typedef struct
{
    uint64_t size;
    const void* stream;
} stream_desc;

typedef HRESULT (*create3_fn)(void*, const void*, const GUID*, void**);
typedef HRESULT (*create_alloc_fn)(void*, uint32_t, const GUID*, void**);
typedef HRESULT (*create_list_x_fn)(void*, const list_desc_x*, void*, void*, const GUID*, void**);
typedef HRESULT (*create_rs_fn)(void*, uint32_t, const void*, size_t, const GUID*, void**);
typedef HRESULT (*create_committed_fn)(void*, const heap_props*, uint32_t, const resource_desc*, uint32_t, const void*,
                                       const GUID*, void**);
typedef void (*create_rtv_fn)(void*, void*, const void*, handle);
typedef HRESULT (*create_fence_fn)(void*, uint64_t, uint32_t, const GUID*, void**);
typedef handle (*heap_start_fn)(void*);
typedef HRESULT (*map_fn)(void*, uint32_t, const void*, void**);
typedef uint64_t (*gpu_va_fn)(void*);
typedef HRESULT (*void_hr_fn)(void*);
typedef void (*clear_rtv_fn)(void*, handle, const float*, uint32_t, const rect*);
typedef void (*set_rts_fn)(void*, uint32_t, const handle*, uint32_t, const handle*);
typedef void (*viewports_fn)(void*, uint32_t, const viewport*);
typedef void (*scissors_fn)(void*, uint32_t, const rect*);
typedef void (*topology_fn)(void*, uint32_t);
typedef void (*set_obj_fn)(void*, void*);
typedef void (*draw_fn)(void*, uint32_t, uint32_t, uint32_t, uint32_t);
typedef void (*query_fn)(void*, void*, uint32_t, uint32_t);
typedef void (*resolve_fn)(void*, void*, uint32_t, uint32_t, uint32_t, void*, uint64_t);
typedef void (*wait32_fn)(void*, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t);
typedef void (*predication_fn)(void*, void*, uint64_t, uint32_t);
typedef void (*execute_fn)(void*, uint32_t, void* const*);
typedef HRESULT (*signal_fn)(void*, void*, uint64_t);
typedef uint64_t (*completed_fn)(void*);
typedef HRESULT (*set_event_fn)(void*, uint64_t, uint64_t);
typedef void* (*blob_ptr_fn)(void*);
typedef size_t (*blob_size_fn)(void*);
typedef uint32_t (*release_fn)(void*);

static void* make_buffer(fixture_context* ctx, void* dev, uint32_t heap_type, uint64_t bytes, void** mapped)
{
    heap_props hp = {heap_type, 0, 0, 1, 1};
    resource_desc rd = {1, 0, 0, bytes, 1, 1, 1, 0, 1, 0, 1, 0};
    void* res = 0;
    if (((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &hp, 0, &rd, 0, 0,
                                                                  &ctx->iid_resource, &res) < 0)
    {
        return 0;
    }
    ((map_fn)FN(res, ctx->res_map))(res, 0, 0, mapped);
    return *mapped ? res : 0;
}

// Draws the fullscreen triangle scissored to the top-left `side` x `side` square: side * side samples.
static void draw_square(fixture_context* ctx, void* list, int32_t side)
{
    const rect r = {0, 0, side, side};
    ((scissors_fn)FN(list, ctx->list_scissors))(list, 1, &r);
    ((draw_fn)FN(list, ctx->list_draw))(list, 3, 1, 0, 0);
}

uint64_t main_entry(fixture_context* ctx, uint64_t unused1, uint64_t unused2, uint64_t unused3)
{
    (void)unused1;
    (void)unused2;
    (void)unused3;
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

    heap_desc hd = {2, 1, 0, 0}; // RTV
    void* rtv_heap = 0;
    if (((create3_fn)FN(dev, ctx->dev_create_heap))(dev, &hd, &ctx->iid_heap, &rtv_heap) < 0)
    {
        return 0xBAD0E003u;
    }
    const handle rtv = ((heap_start_fn)FN(rtv_heap, ctx->heap_cpu_start))(rtv_heap);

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
    resource_desc td = {3, 0, 0, SIZE, SIZE, 1, 1, 28, 1, 0, 0, 1}; // 2D, RGBA8, ALLOW_RENDER_TARGET
    void* target = 0;
    if (((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &default_heap, 0, &td, 4, 0, &ctx->iid_resource,
                                                                  &target) < 0)
    {
        return 0xBAD0E006u;
    }
    ((create_rtv_fn)FN(dev, ctx->dev_create_rtv))(dev, target, 0, rtv);

    const query_heap_desc occ_desc = {0, 13, 0};  // OCCLUSION
    const query_heap_desc stats_desc = {2, 1, 0}; // PIPELINE_STATISTICS
    void* occ = 0;
    void* stats = 0;
    if (((create3_fn)FN(dev, ctx->dev_create_query_heap))(dev, &occ_desc, &ctx->iid_query_heap, &occ) < 0 ||
        ((create3_fn)FN(dev, ctx->dev_create_query_heap))(dev, &stats_desc, &ctx->iid_query_heap, &stats) < 0)
    {
        return 0xBAD0E007u;
    }

    uint64_t* results = 0;
    uint32_t* gate = 0;
    uint64_t* predicates = 0;
    void* readback = make_buffer(ctx, dev, 3, 256, (void**)&results);
    void* gate_res = make_buffer(ctx, dev, 2, 256, (void**)&gate);
    void* predicate_res = make_buffer(ctx, dev, 2, 256, (void**)&predicates);
    if (!readback || !gate_res || !predicate_res)
    {
        return 0xBAD0E008u;
    }
    memset(results, 0xAB, 256);
    gate[0] = 0;
    predicates[0] = 0;
    predicates[1] = (uint64_t)1 << 32; // non-zero in the high dword only
    const uint64_t gate_va = ((gpu_va_fn)FN(gate_res, ctx->res_gpu_va))(gate_res);

    const float black[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    const viewport vp = {0.0f, 0.0f, (float)SIZE, (float)SIZE, 0.0f, 1.0f};
    query_fn begin = (query_fn)FN(list, ctx->list_begin_query);
    query_fn end = (query_fn)FN(list, ctx->list_end_query);
    ((clear_rtv_fn)FN(list, ctx->list_clear_rtv))(list, rtv, black, 0, 0);
    ((set_rts_fn)FN(list, ctx->list_set_rts))(list, 1, &rtv, 0, 0);
    ((viewports_fn)FN(list, ctx->list_viewports))(list, 1, &vp);
    ((topology_fn)FN(list, ctx->list_topology))(list, 4); // TRIANGLELIST
    ((set_obj_fn)FN(list, ctx->list_set_root_sig))(list, rs);
    ((set_obj_fn)FN(list, ctx->list_set_pso))(list, pso);

    begin(list, stats, QUERY_STATISTICS, 0);
    // Slot 0 around everything, slots 1 and 10 nested in it one after the other: 1024 + 256 + 64 + 16, 256 and 16.
    begin(list, occ, QUERY_OCCLUSION, 0);
    draw_square(ctx, list, 32);
    begin(list, occ, QUERY_OCCLUSION, 1);
    draw_square(ctx, list, 16);
    end(list, occ, QUERY_OCCLUSION, 1);
    draw_square(ctx, list, 8);
    begin(list, occ, QUERY_OCCLUSION, 10);
    draw_square(ctx, list, 4);
    end(list, occ, QUERY_OCCLUSION, 10);
    end(list, occ, QUERY_OCCLUSION, 0);
    // Slots 11 and 12 overlap without nesting (11 ends first): 64 + 16 and 16 + 4.
    begin(list, occ, QUERY_OCCLUSION, 11);
    draw_square(ctx, list, 8);
    begin(list, occ, QUERY_OCCLUSION, 12);
    draw_square(ctx, list, 4);
    end(list, occ, QUERY_OCCLUSION, 11);
    draw_square(ctx, list, 2);
    end(list, occ, QUERY_OCCLUSION, 12);
    // Slot 2 binary inside slot 3: 1 and 16.
    begin(list, occ, QUERY_OCCLUSION, 3);
    begin(list, occ, QUERY_BINARY, 2);
    draw_square(ctx, list, 4);
    end(list, occ, QUERY_BINARY, 2);
    end(list, occ, QUERY_OCCLUSION, 3);
    // Slot 5 open across a memory wait the CPU releases below: 256 + 64.
    begin(list, occ, QUERY_OCCLUSION, 5);
    draw_square(ctx, list, 16);
    ((wait32_fn)FN(list, ctx->list_wait32))(list, gate_va, CMP_EQUAL, 1, 0xFFFFFFFFu, 0);
    draw_square(ctx, list, 8);
    end(list, occ, QUERY_OCCLUSION, 5);
    end(list, stats, QUERY_STATISTICS, 0);
    // Predicated 8x8 draws in slots 6-9: skipped (0 is EQUAL_ZERO), drawn (1 << 32 is not), skipped (1 << 32 is
    // NOT_EQUAL_ZERO), drawn (predication off).
    predication_fn predicate = (predication_fn)FN(list, ctx->list_set_predication);
    predicate(list, predicate_res, 0, PRED_EQUAL_ZERO);
    begin(list, occ, QUERY_OCCLUSION, 6);
    draw_square(ctx, list, 8);
    end(list, occ, QUERY_OCCLUSION, 6);
    predicate(list, predicate_res, 8, PRED_EQUAL_ZERO);
    begin(list, occ, QUERY_OCCLUSION, 7);
    draw_square(ctx, list, 8);
    end(list, occ, QUERY_OCCLUSION, 7);
    predicate(list, predicate_res, 8, PRED_NOT_EQUAL_ZERO);
    begin(list, occ, QUERY_OCCLUSION, 8);
    draw_square(ctx, list, 8);
    end(list, occ, QUERY_OCCLUSION, 8);
    predicate(list, 0, 0, PRED_EQUAL_ZERO);
    begin(list, occ, QUERY_OCCLUSION, 9);
    draw_square(ctx, list, 8);
    end(list, occ, QUERY_OCCLUSION, 9);
    // Slot 4 was never begun.
    resolve_fn resolve = (resolve_fn)FN(list, ctx->list_resolve_query);
    resolve(list, occ, QUERY_OCCLUSION, 0, 2, readback, 0);
    resolve(list, occ, QUERY_BINARY, 2, 1, readback, 16);
    resolve(list, occ, QUERY_OCCLUSION, 3, 3, readback, 24);
    resolve(list, stats, QUERY_STATISTICS, 0, 1, readback, 64);
    resolve(list, occ, QUERY_OCCLUSION, 6, 4, readback, 160);
    resolve(list, occ, QUERY_OCCLUSION, 10, 3, readback, 192);
    if (((void_hr_fn)FN(list, ctx->list_close))(list) < 0)
    {
        return 0xBAD0E009u;
    }

    void* fence = 0;
    if (((create_fence_fn)FN(dev, ctx->dev_create_fence))(dev, 0, 0, &ctx->iid_fence, &fence) < 0)
    {
        return 0xBAD0E00Au;
    }
    ((execute_fn)FN(queue, ctx->queue_execute))(queue, 1, &list);
    *(volatile uint32_t*)gate = 1;
    if (((signal_fn)FN(queue, ctx->queue_signal))(queue, fence, 1) < 0 ||
        ((set_event_fn)FN(fence, ctx->fence_set_event))(fence, 1, 0) < 0 ||
        ((completed_fn)FN(fence, ctx->fence_completed))(fence) != 1)
    {
        return 0xBAD0E00Bu;
    }
    for (uint32_t i = 0; i < 6; ++i)
    {
        ctx->occlusion[i] = results[i];
    }
    for (uint32_t i = 0; i < 11; ++i)
    {
        ctx->statistics[i] = results[8 + i];
    }
    for (uint32_t i = 0; i < 4; ++i)
    {
        ctx->predicated[i] = results[20 + i];
    }
    ctx->second_nested = results[24];
    ctx->overlapping[0] = results[25];
    ctx->overlapping[1] = results[26];

    void* objects[] = {fence, predicate_res, gate_res, readback, stats,  occ,  target,
                       pso,   rs,            rtv_heap, list,     alloc, queue, dev};
    for (size_t i = 0; i < sizeof(objects) / sizeof(objects[0]); ++i)
    {
        ((release_fn)FN(objects[i], ctx->unknown_release))(objects[i]);
    }
    return 0x600D0D12u;
}
