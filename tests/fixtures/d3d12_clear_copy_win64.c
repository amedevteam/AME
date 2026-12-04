// Win64 title-side driver of the d3d12_xs UAV clear and CopyResource test (tests/test_d3d12_clear_copy.cpp).
// Swizzled default-heap textures the way GTA 6 resets its per-frame atomic buffers: ClearUnorderedAccessViewUint of
// R32_UINT to 0xFFFFFFFF (whole and rect), R16_UINT, ClearUnorderedAccessViewFloat of R32_FLOAT, and CopyResource
// of a cleared texture over one the GPU wrote before. ClearRenderTargetView and ClearUnorderedAccessViewFloat of
// integer formats with float colours out of range, fractional and NaN, which the console saturates per channel and
// truncates (NaN as 0). Every result is read back with CopyTextureRegion into a placed footprint. Slots come from the
// host.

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

// Filled by tests/test_d3d12_clear_copy.cpp.
typedef struct
{
    GUID iid_device, iid_queue, iid_allocator, iid_list, iid_heap, iid_resource, iid_fence;
    uint32_t unknown_release;
    uint32_t dev_create_queue, dev_create_allocator, dev_create_list_x, dev_create_heap, dev_increment;
    uint32_t dev_create_committed, dev_create_uav, dev_create_rtv, dev_create_fence;
    uint32_t heap_cpu_start, heap_gpu_start;
    uint32_t res_map;
    uint32_t list_close, list_reset, list_barrier, list_set_heaps, list_clear_uav_uint, list_clear_uav_float;
    uint32_t list_copy_texture, list_copy_resource, list_clear_rtv;
    uint32_t allocator_reset;
    uint32_t queue_execute, queue_signal;
    uint32_t fence_set_event;
    uint32_t failed_check;     // out: which check failed
    uint32_t observed[3];      // out: x, y and the texel read back at the first mismatch
} fixture_context;

__declspec(dllimport) HRESULT D3D12XboxCreateDevice(void* adapter, const void* params, const GUID* riid, void** out);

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

#define FMT_R32_FLOAT 41u
#define FMT_R32_UINT 42u
#define FMT_R16_UINT 57u
#define FMT_R8G8B8A8_UINT 30u
#define FMT_R8G8B8A8_SINT 32u
#define FMT_R32_SINT 43u
#define FMT_R16_SINT 59u
#define FMT_R8_UINT 62u
#define FMT_R8_SINT 64u

typedef struct
{
    uint64_t ptr;
} handle;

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
    uint32_t format, dimension;
    uint32_t mip_slice, plane_slice;
    uint32_t pad[6];
} uav_tex2d_desc;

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

typedef struct
{
    int32_t left, top, right, bottom;
} rect;

typedef HRESULT (*create3_fn)(void*, const void*, const GUID*, void**);
typedef HRESULT (*create_alloc_fn)(void*, uint32_t, const GUID*, void**);
typedef HRESULT (*create_list_x_fn)(void*, const list_desc_x*, void*, void*, const GUID*, void**);
typedef uint32_t (*increment_fn)(void*, uint32_t);
typedef HRESULT (*create_committed_fn)(void*, const heap_props*, uint32_t, const resource_desc*, uint32_t, const void*,
                                       const GUID*, void**);
typedef void (*create_uav_fn)(void*, void*, void*, const void*, handle);
typedef void (*create_rtv_fn)(void*, void*, const void*, handle);
typedef HRESULT (*create_fence_fn)(void*, uint64_t, uint32_t, const GUID*, void**);
typedef handle (*heap_start_fn)(void*);
typedef HRESULT (*map_fn)(void*, uint32_t, const void*, void**);
typedef HRESULT (*void_hr_fn)(void*);
typedef HRESULT (*reset_fn)(void*, void*, void*);
typedef void (*barrier_fn)(void*, uint32_t, const barrier*);
typedef void (*set_heaps_fn)(void*, uint32_t, void* const*);
typedef void (*clear_uav_uint_fn)(void*, handle, handle, void*, const uint32_t*, uint32_t, const rect*);
typedef void (*clear_uav_float_fn)(void*, handle, handle, void*, const float*, uint32_t, const rect*);
typedef void (*clear_rtv_fn)(void*, handle, const float*, uint32_t, const rect*);
typedef void (*copy_texture_fn)(void*, const copy_location*, uint32_t, uint32_t, uint32_t, const copy_location*,
                                const void*);
typedef void (*copy_resource_fn)(void*, void*, void*);
typedef void (*execute_fn)(void*, uint32_t, void* const*);
typedef HRESULT (*signal_fn)(void*, void*, uint64_t);
typedef HRESULT (*set_event_fn)(void*, uint64_t, uint64_t);
typedef uint32_t (*release_fn)(void*);

#define CHECK(id, cond)                                                                                                \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            ctx->failed_check = (id);                                                                                  \
            return 0xBAD0E000u | (id);                                                                                 \
        }                                                                                                              \
    } while (0)

typedef struct
{
    fixture_context* ctx;
    void *dev, *queue, *alloc, *list, *fence, *heap;
    handle cpu, gpu;
    uint32_t inc;
    uint64_t fence_value;
    void* readback;
    const volatile uint8_t* rb;
} env;

#define RB_PITCH 2560u

static int submit(env* e)
{
    fixture_context* ctx = e->ctx;
    if (((void_hr_fn)FN(e->list, ctx->list_close))(e->list) < 0)
    {
        return 0;
    }
    ((execute_fn)FN(e->queue, ctx->queue_execute))(e->queue, 1, &e->list);
    ++e->fence_value;
    if (((signal_fn)FN(e->queue, ctx->queue_signal))(e->queue, e->fence, e->fence_value) < 0 ||
        ((set_event_fn)FN(e->fence, ctx->fence_set_event))(e->fence, e->fence_value, 0) < 0 ||
        ((void_hr_fn)FN(e->alloc, ctx->allocator_reset))(e->alloc) < 0 ||
        ((reset_fn)FN(e->list, ctx->list_reset))(e->list, e->alloc, 0) < 0)
    {
        return 0;
    }
    void* heaps[1] = {e->heap};
    ((set_heaps_fn)FN(e->list, ctx->list_set_heaps))(e->list, 1, heaps);
    return 1;
}

static void uav_barrier(env* e)
{
    const barrier b = {2, 0, 0, {0, 0}}; // UAV barrier on all resources
    ((barrier_fn)FN(e->list, e->ctx->list_barrier))(e->list, 1, &b);
}

static void* texture(env* e, uint32_t format, uint32_t w, uint32_t h, uint32_t slot)
{
    heap_props default_heap = {1, 0, 0, 1, 1};
    resource_desc td = {3, 0, 0, w, h, 1, 1, format, 1, 0, 0, 4}; // 2D, swizzled, ALLOW_UNORDERED_ACCESS
    void* tex = 0;
    if (((create_committed_fn)FN(e->dev, e->ctx->dev_create_committed))(e->dev, &default_heap, 0, &td, 8, 0,
                                                                         &e->ctx->iid_resource, &tex) < 0)
    {
        return 0;
    }
    uav_tex2d_desc ud;
    memset(&ud, 0, sizeof(ud));
    ud.format = format;
    ud.dimension = 4; // D3D12_UAV_DIMENSION_TEXTURE2D
    ((create_uav_fn)FN(e->dev, e->ctx->dev_create_uav))(e->dev, tex, 0, &ud,
                                                        (handle){e->cpu.ptr + (uint64_t)slot * e->inc});
    return tex;
}

static void clear_uint(env* e, void* tex, uint32_t slot, uint32_t value, uint32_t rects, const rect* r)
{
    const uint32_t v[4] = {value, value, value, value};
    ((clear_uav_uint_fn)FN(e->list, e->ctx->list_clear_uav_uint))(
        e->list, (handle){e->gpu.ptr + (uint64_t)slot * e->inc}, (handle){e->cpu.ptr + (uint64_t)slot * e->inc}, tex,
        v, rects, r);
}

static void read_back(env* e, void* tex, uint32_t format, uint32_t w, uint32_t h)
{
    const copy_location src = {tex, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const copy_location dst = {e->readback, 1, 0, 0, format, w, h, 1, RB_PITCH, 0};
    ((copy_texture_fn)FN(e->list, e->ctx->list_copy_texture))(e->list, &dst, 0, 0, 0, &src, 0);
}

static uint32_t texel(const env* e, uint32_t bytes, uint32_t x, uint32_t y)
{
    const volatile uint8_t* p = e->rb + (uint64_t)y * RB_PITCH + (uint64_t)x * bytes;
    return bytes == 1   ? (uint32_t)p[0]
           : bytes == 2 ? (uint32_t)(p[0] | (p[1] << 8))
                        : (uint32_t)(p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24));
}

// Every texel equals `want`, or `inside` within `r` when r is given; records the first mismatch.
static int expect(env* e, uint32_t bytes, uint32_t w, uint32_t h, uint32_t want, const rect* r, uint32_t inside)
{
    for (uint32_t y = 0; y < h; ++y)
    {
        for (uint32_t x = 0; x < w; ++x)
        {
            const int in = r && (int32_t)x >= r->left && (int32_t)x < r->right && (int32_t)y >= r->top &&
                           (int32_t)y < r->bottom;
            const uint32_t got = texel(e, bytes, x, y);
            if (got != (in ? inside : want))
            {
                e->ctx->observed[0] = x;
                e->ctx->observed[1] = y;
                e->ctx->observed[2] = got;
                return 0;
            }
        }
    }
    return 1;
}

#define NAN_F __builtin_nanf("")

// A float clear of an integer target: the whole target, then `rect_color` inside kClearRect.
typedef struct
{
    uint32_t format, bytes;
    float whole_color[4];
    uint32_t whole_want;
    float rect_color[4];
    uint32_t rect_want;
} int_clear_case;

static const rect kClearRect = {5, 3, 21, 12};

static const int_clear_case kRtvCases[] = {
    {FMT_R32_UINT, 4, {4294967295.0f, 0, 0, 0}, 0xFFFFFFFFu, {NAN_F, 0, 0, 0}, 0u},
    {FMT_R32_UINT, 4, {1e20f, 0, 0, 0}, 0xFFFFFFFFu, {-1.0f, 0, 0, 0}, 0u},
    {FMT_R32_UINT, 4, {4294967040.0f, 0, 0, 0}, 0xFFFFFF00u, {3000000000.7f, 0, 0, 0}, 3000000000u},
    {FMT_R16_UINT, 2, {65535.0f, 0, 0, 0}, 0xFFFFu, {1234.9f, 0, 0, 0}, 1234u},
    {FMT_R16_UINT, 2, {1e20f, 0, 0, 0}, 0xFFFFu, {0.5f, 0, 0, 0}, 0u},
    {FMT_R8_UINT, 1, {300.0f, 0, 0, 0}, 0xFFu, {-1.0f, 0, 0, 0}, 0u},
    {FMT_R8_UINT, 1, {254.99f, 0, 0, 0}, 254u, {NAN_F, 0, 0, 0}, 0u},
    {FMT_R32_SINT, 4, {-1.0f, 0, 0, 0}, 0xFFFFFFFFu, {1e20f, 0, 0, 0}, 0x7FFFFFFFu},
    {FMT_R32_SINT, 4, {-1e20f, 0, 0, 0}, 0x80000000u, {-2.7f, 0, 0, 0}, 0xFFFFFFFEu},
    {FMT_R16_SINT, 2, {-40000.0f, 0, 0, 0}, 0x8000u, {2.9f, 0, 0, 0}, 2u},
    {FMT_R16_SINT, 2, {40000.0f, 0, 0, 0}, 0x7FFFu, {NAN_F, 0, 0, 0}, 0u},
    {FMT_R8_SINT, 1, {NAN_F, 0, 0, 0}, 0u, {-1.5f, 0, 0, 0}, 0xFFu},
    {FMT_R8_SINT, 1, {-129.0f, 0, 0, 0}, 0x80u, {127.5f, 0, 0, 0}, 0x7Fu},
    {FMT_R8G8B8A8_UINT, 4, {4294967295.0f, -1.0f, 0.5f, 300.0f}, 0xFF0000FFu, {7.9f, NAN_F, 1e20f, 2.0f}, 0x02FF0007u},
    {FMT_R8G8B8A8_SINT, 4, {-1000.0f, 1000.0f, -1.5f, NAN_F}, 0x00FF7F80u, {1.0f, -2.0f, 3.0f, -4.0f}, 0xFC03FE01u},
};

// ClearUnorderedAccessViewFloat converts the same way for integer views.
static const int_clear_case kUavFloatCases[] = {
    {FMT_R32_UINT, 4, {4294967295.0f, 4294967295.0f, 4294967295.0f, 4294967295.0f}, 0xFFFFFFFFu,
     {-1.0f, -1.0f, -1.0f, -1.0f}, 0u},
    {FMT_R16_UINT, 2, {1e20f, 1e20f, 1e20f, 1e20f}, 0xFFFFu, {12.5f, 12.5f, 12.5f, 12.5f}, 12u},
};

static void* render_target(env* e, uint32_t format, uint32_t w, uint32_t h, handle rtv)
{
    heap_props default_heap = {1, 0, 0, 1, 1};
    resource_desc td = {3, 0, 0, w, h, 1, 1, format, 1, 0, 0, 1}; // 2D, swizzled, ALLOW_RENDER_TARGET
    void* tex = 0;
    if (((create_committed_fn)FN(e->dev, e->ctx->dev_create_committed))(e->dev, &default_heap, 0, &td, 4, 0,
                                                                         &e->ctx->iid_resource, &tex) < 0)
    {
        return 0;
    }
    ((create_rtv_fn)FN(e->dev, e->ctx->dev_create_rtv))(e->dev, tex, 0, rtv);
    return tex;
}

uint64_t main_entry(fixture_context* ctx, uint64_t unused1, uint64_t unused2, uint64_t unused3)
{
    (void)unused1;
    (void)unused2;
    (void)unused3;
    uint32_t params[20];
    memset(params, 0, sizeof(params));
    params[0] = 1;
    env e;
    memset(&e, 0, sizeof(e));
    e.ctx = ctx;
    if (D3D12XboxCreateDevice(0, params, &ctx->iid_device, &e.dev) < 0 || !e.dev)
    {
        return 0x5C1F0000u; // no usable Vulkan device: the host skips
    }
    void* dev = e.dev;
    queue_desc qd = {0, 0, 0, 0};
    list_desc_x ld = {0, 0, 0, 0};
    heap_desc visible = {0, 16, 1, 0};
    heap_desc staging = {0, 16, 0, 0};
    void* staging_heap = 0;
    CHECK(1, ((create3_fn)FN(dev, ctx->dev_create_queue))(dev, &qd, &ctx->iid_queue, &e.queue) >= 0 &&
                 ((create_alloc_fn)FN(dev, ctx->dev_create_allocator))(dev, 0, &ctx->iid_allocator, &e.alloc) >= 0 &&
                 ((create_list_x_fn)FN(dev, ctx->dev_create_list_x))(dev, &ld, e.alloc, 0, &ctx->iid_list, &e.list) >= 0 &&
                 ((create_fence_fn)FN(dev, ctx->dev_create_fence))(dev, 0, 0, &ctx->iid_fence, &e.fence) >= 0 &&
                 ((create3_fn)FN(dev, ctx->dev_create_heap))(dev, &visible, &ctx->iid_heap, &e.heap) >= 0 &&
                 ((create3_fn)FN(dev, ctx->dev_create_heap))(dev, &staging, &ctx->iid_heap, &staging_heap) >= 0);
    // ClearUnorderedAccessView* takes the shader-visible handle and a CPU handle of a non-shader-visible heap.
    e.gpu = ((heap_start_fn)FN(e.heap, ctx->heap_gpu_start))(e.heap);
    e.cpu = ((heap_start_fn)FN(staging_heap, ctx->heap_cpu_start))(staging_heap);
    e.inc = ((increment_fn)FN(dev, ctx->dev_increment))(dev, 0);
    void* heaps[1] = {e.heap};
    ((set_heaps_fn)FN(e.list, ctx->list_set_heaps))(e.list, 1, heaps);

    heap_props readback_heap = {3, 0, 0, 1, 1};
    resource_desc bd = {1, 0, 0, (uint64_t)RB_PITCH * 720u, 1, 1, 1, 0, 1, 0, 1, 0};
    CHECK(2, ((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &readback_heap, 0, &bd, 0, 0,
                                                                        &ctx->iid_resource, &e.readback) >= 0 &&
                 ((map_fn)FN(e.readback, ctx->res_map))(e.readback, 0, 0, (void**)&e.rb) >= 0 && e.rb);

    const uint32_t w = 640, h = 360;
    void* depth_min = texture(&e, FMT_R32_UINT, w, h, 0);
    void* empty = texture(&e, FMT_R32_UINT, w, h, 1);
    CHECK(3, depth_min && empty);

    // A whole-image uint clear reaches every texel (the GPU writes the image: its contents now live on the GPU).
    clear_uint(&e, depth_min, 0, 0x12345678u, 0, 0);
    clear_uint(&e, empty, 1, 0xFFFFFFFFu, 0, 0);
    uav_barrier(&e);
    read_back(&e, depth_min, FMT_R32_UINT, w, h);
    CHECK(4, submit(&e));
    CHECK(5, expect(&e, 4, w, h, 0x12345678u, 0, 0));

    // CopyResource of the cleared texture over the GPU-written one: the copy must see and replace GPU contents.
    ((copy_resource_fn)FN(e.list, ctx->list_copy_resource))(e.list, depth_min, empty);
    read_back(&e, depth_min, FMT_R32_UINT, w, h);
    CHECK(6, submit(&e));
    CHECK(7, expect(&e, 4, w, h, 0xFFFFFFFFu, 0, 0));

    // Rect clear over a whole clear.
    const rect r = {16, 8, 48, 24};
    clear_uint(&e, depth_min, 0, 0u, 0, 0);
    uav_barrier(&e);
    clear_uint(&e, depth_min, 0, 0xFFFFFFFFu, 1, &r);
    uav_barrier(&e);
    read_back(&e, depth_min, FMT_R32_UINT, w, h);
    CHECK(8, submit(&e));
    CHECK(9, expect(&e, 4, w, h, 0u, &r, 0xFFFFFFFFu));

    // R16_UINT: a 0xFFFFFFFF clear keeps the low 16 bits (D3D12 copies the lowest bits of each value).
    const uint32_t w16 = 1280, h16 = 720;
    void* tiles = texture(&e, FMT_R16_UINT, w16, h16, 2);
    CHECK(10, tiles != 0);
    clear_uint(&e, tiles, 2, 0xFFFFFFFFu, 0, 0);
    uav_barrier(&e);
    read_back(&e, tiles, FMT_R16_UINT, w16, h16);
    CHECK(11, submit(&e));
    CHECK(12, expect(&e, 2, w16, h16, 0xFFFFu, 0, 0));

    // R32_FLOAT: a float clear stores the float.
    void* coc = texture(&e, FMT_R32_FLOAT, w, h, 3);
    CHECK(13, coc != 0);
    const float quarter[4] = {0.25f, 0.25f, 0.25f, 0.25f};
    ((clear_uav_float_fn)FN(e.list, ctx->list_clear_uav_float))(e.list, (handle){e.gpu.ptr + 3ull * e.inc},
                                                                (handle){e.cpu.ptr + 3ull * e.inc}, coc, quarter, 0, 0);
    uav_barrier(&e);
    read_back(&e, coc, FMT_R32_FLOAT, w, h);
    CHECK(14, submit(&e));
    CHECK(15, expect(&e, 4, w, h, 0x3E800000u, 0, 0));

    // Float clears of integer render targets and UAVs (checks 100 + 4 * case).
    heap_desc rtv_hd = {2, 1, 0, 0}; // RTV, not shader visible
    void* rtv_heap = 0;
    CHECK(16, ((create3_fn)FN(dev, ctx->dev_create_heap))(dev, &rtv_hd, &ctx->iid_heap, &rtv_heap) >= 0);
    const handle rtv = ((heap_start_fn)FN(rtv_heap, ctx->heap_cpu_start))(rtv_heap);
    const uint32_t cw = 32, ch = 16;
    uint32_t check = 100;
    for (size_t i = 0; i < sizeof(kRtvCases) / sizeof(kRtvCases[0]); ++i, check += 4)
    {
        const int_clear_case* k = &kRtvCases[i];
        void* rt = render_target(&e, k->format, cw, ch, rtv);
        CHECK(check, rt != 0);
        ((clear_rtv_fn)FN(e.list, ctx->list_clear_rtv))(e.list, rtv, k->whole_color, 0, 0);
        ((clear_rtv_fn)FN(e.list, ctx->list_clear_rtv))(e.list, rtv, k->rect_color, 1, &kClearRect);
        read_back(&e, rt, k->format, cw, ch);
        CHECK(check + 1, submit(&e));
        CHECK(check + 2, expect(&e, k->bytes, cw, ch, k->whole_want, &kClearRect, k->rect_want));
        ((release_fn)FN(rt, ctx->unknown_release))(rt);
    }
    check = 200;
    for (size_t i = 0; i < sizeof(kUavFloatCases) / sizeof(kUavFloatCases[0]); ++i, check += 4)
    {
        const int_clear_case* k = &kUavFloatCases[i];
        void* tex = texture(&e, k->format, cw, ch, 4);
        CHECK(check, tex != 0);
        const handle gpu = {e.gpu.ptr + 4ull * e.inc};
        const handle cpu = {e.cpu.ptr + 4ull * e.inc};
        ((clear_uav_float_fn)FN(e.list, ctx->list_clear_uav_float))(e.list, gpu, cpu, tex, k->whole_color, 0, 0);
        uav_barrier(&e);
        ((clear_uav_float_fn)FN(e.list, ctx->list_clear_uav_float))(e.list, gpu, cpu, tex, k->rect_color, 1,
                                                                    &kClearRect);
        uav_barrier(&e);
        read_back(&e, tex, k->format, cw, ch);
        CHECK(check + 1, submit(&e));
        CHECK(check + 2, expect(&e, k->bytes, cw, ch, k->whole_want, &kClearRect, k->rect_want));
        ((release_fn)FN(tex, ctx->unknown_release))(tex);
    }

    void* objects[] = {rtv_heap, coc, tiles, empty, depth_min, e.readback, staging_heap, e.heap, e.fence, e.list, e.alloc,
                       e.queue, dev};
    for (size_t i = 0; i < sizeof(objects) / sizeof(objects[0]); ++i)
    {
        ((release_fn)FN(objects[i], ctx->unknown_release))(objects[i]);
    }
    return 0x600D0D12u;
}
