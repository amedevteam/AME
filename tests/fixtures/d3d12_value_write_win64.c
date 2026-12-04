// Win64 title-side driver of the Write*BitValue*X variants other than BottomOfPipeX and of the queue's Signal2X /
// WaitX. Each write releases a compute queue that waits on it from another queue (submitted first, so the write is
// what lets it run), and the written words are checked:
//   1. Write32BitValueTopOfPipeX releases a Wait32BitValueX EQUAL.
//   2. Write64BitValueTopOfPipeX releases a Wait64BitValueX GREATER_EQUAL; with GPU_TIMESTAMP it writes a timestamp.
//   3. Write32BitValueBottomOfShaderX (compute stage on a COMPUTE list, pixel stage on a DIRECT list).
//   4. Write32BitValueBottomOfPipe2X with cache sync flags lands after the producer's copy: the consumer reads the
//      copied data. Write64BitValueBottomOfPipe2X with GPU_TIMESTAMP writes a timestamp.
//   5. WaitX holds a queue until another queue's Signal2X.
//   6. A TopOfPipe reset in the same producer submission as the word a consumer waited on first: the consumer's
//      second, EQUAL wait must not pass on the stale value memory holds until that submission runs, but wait for the
//      producer's later write.
// Slots come from the host.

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

// Filled by tests/test_d3d12_value_write.cpp.
typedef struct
{
    GUID iid_device, iid_queue, iid_allocator, iid_list, iid_resource, iid_fence;
    uint32_t unknown_release;
    uint32_t dev_create_queue, dev_create_allocator, dev_create_list_x, dev_create_committed, dev_create_fence;
    uint32_t res_map, res_gpu_va;
    uint32_t list_close, list_copy_buffer, list_wait32, list_wait64;
    uint32_t list_write32_top, list_write64_top, list_write32_bos, list_write32_bop2, list_write64_bop2;
    uint32_t queue_execute, queue_signal, queue_wait, queue_signal2x, queue_waitx;
    uint32_t fence_set_event, fence_get_completed;
    uint32_t failed_check; // out: which check failed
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
#define BYTES 4096u
#define WORDS (BYTES / 4u)
#define BIG_BYTES (32u << 20)
#define BIG_COPIES 64u
#define LIST_DIRECT 0u
#define LIST_COMPUTE 2u
#define CMP_EQUAL 3u         // D3D12_COMPARISON_FUNC_EQUAL
#define CMP_GREATER_EQUAL 7u // D3D12_COMPARISON_FUNC_GREATER_EQUAL
#define TOP_FLAG_GPU_TIMESTAMP 0x4u
#define BOP_FLAG_GPU_TIMESTAMP 0x1u
#define SYNC_FLAG_GL2_WRITEBACK 0x8000u
#define SYNC_FLAG_GL2_INVALIDATE 0x4000u
#define SYNC_CONTROL_GCR_SEQUENCE_REVERSE 0x20000u
#define SHADER_STAGE_PIXEL 4u
#define SHADER_STAGE_COMPUTE 5u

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

// D3D12XBOX_SYNC_PARAMS
typedef struct
{
    uint32_t sync_flags, control_flags;
    uint64_t base_address;
    uint64_t size_in_bytes;
} sync_params;

typedef HRESULT (*create3_fn)(void*, const void*, const GUID*, void**);
typedef HRESULT (*create_alloc_fn)(void*, uint32_t, const GUID*, void**);
typedef HRESULT (*create_list_x_fn)(void*, const list_desc_x*, void*, void*, const GUID*, void**);
typedef HRESULT (*create_committed_fn)(void*, const heap_props*, uint32_t, const resource_desc*, uint32_t, const void*,
                                       const GUID*, void**);
typedef HRESULT (*create_fence_fn)(void*, uint64_t, uint32_t, const GUID*, void**);
typedef HRESULT (*map_fn)(void*, uint32_t, const void*, void**);
typedef uint64_t (*gpu_va_fn)(void*);
typedef HRESULT (*void_hr_fn)(void*);
typedef void (*copy_fn)(void*, void*, uint64_t, void*, uint64_t, uint64_t);
typedef void (*write32_top_fn)(void*, uint64_t, uint32_t, uint32_t);
typedef void (*write64_top_fn)(void*, uint64_t, uint64_t, uint32_t);
typedef void (*write32_bos_fn)(void*, uint64_t, uint32_t, uint32_t);
typedef void (*write32_bop2_fn)(void*, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t);
typedef void (*write64_bop2_fn)(void*, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t);
typedef void (*wait32_fn)(void*, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t);
typedef void (*wait64_fn)(void*, uint64_t, uint32_t, uint64_t, uint32_t);
typedef void (*execute_fn)(void*, uint32_t, void* const*);
typedef HRESULT (*signal_fn)(void*, void*, uint64_t);
typedef HRESULT (*signal2x_fn)(void*, void*, uint64_t, const sync_params*, const sync_params*);
typedef HRESULT (*waitx_fn)(void*, void*, uint64_t, const sync_params*);
typedef HRESULT (*set_event_fn)(void*, uint64_t, uint64_t);
typedef uint64_t (*completed_fn)(void*);
typedef uint32_t (*release_fn)(void*);

#define CHECK(id, cond)                                                                                                \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            ((fixture_context*)ctx)->failed_check = (id);                                                              \
            return 0xBAD0E000u | (id);                                                                                 \
        }                                                                                                              \
    } while (0)

typedef struct
{
    void* res;
    volatile uint32_t* cpu;
    uint64_t va;
} buffer;

static int make_buffer(const fixture_context* ctx, void* dev, uint32_t heap, buffer* out)
{
    heap_props hp = {heap, 0, 0, 1, 1};
    resource_desc rd = {1, 0, 0, BYTES, 1, 1, 1, 0, 1, 0, 1, 0};
    out->res = 0;
    out->cpu = 0;
    if (((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &hp, 0, &rd, 0, 0, &ctx->iid_resource,
                                                                   &out->res) < 0 ||
        ((map_fn)FN(out->res, ctx->res_map))(out->res, 0, 0, (void**)&out->cpu) < 0 || !out->cpu)
    {
        return 0;
    }
    out->va = ((gpu_va_fn)FN(out->res, ctx->res_gpu_va))(out->res);
    return out->va != 0;
}

static void fill(volatile uint32_t* p, uint32_t base)
{
    for (uint32_t i = 0; i < WORDS; ++i)
    {
        p[i] = base + i;
    }
}

static int all(const volatile uint32_t* p, uint32_t base)
{
    for (uint32_t i = 0; i < WORDS; ++i)
    {
        if (p[i] != base + i)
        {
            return 0;
        }
    }
    return 1;
}

static void* new_list(const fixture_context* ctx, void* dev, uint32_t type, void* alloc)
{
    list_desc_x ld = {type, 0, 0, 0};
    void* list = 0;
    if (((create_list_x_fn)FN(dev, ctx->dev_create_list_x))(dev, &ld, alloc, 0, &ctx->iid_list, &list) < 0)
    {
        return 0;
    }
    return list;
}

static int submit(const fixture_context* ctx, void* queue, void* list, void* fence, uint64_t value)
{
    ((void_hr_fn)FN(list, ctx->list_close))(list);
    ((execute_fn)FN(queue, ctx->queue_execute))(queue, 1, &list);
    return ((signal_fn)FN(queue, ctx->queue_signal))(queue, fence, value) >= 0;
}

static int wait_fence(const fixture_context* ctx, void* fence, uint64_t value)
{
    return ((set_event_fn)FN(fence, ctx->fence_set_event))(fence, value, 0) >= 0;
}

static uint64_t completed(const fixture_context* ctx, void* fence)
{
    return ((completed_fn)FN(fence, ctx->fence_get_completed))(fence);
}

// Long enough for an unheld consumer to finish its copy (tens of milliseconds).
static void delay(void)
{
    for (volatile uint32_t i = 0; i < 200000000u; ++i)
    {
    }
}

uint64_t main_entry(const fixture_context* ctx, uint64_t unused1, uint64_t unused2, uint64_t unused3)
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
    queue_desc direct_desc = {LIST_DIRECT, 0, 0, 0};
    queue_desc compute_desc = {LIST_COMPUTE, 0, 0, 0};
    void* producer = 0;
    void* consumer = 0;
    void* side = 0;
    void* producer_alloc = 0;
    void* consumer_alloc = 0;
    void* side_alloc = 0;
    void* producer_fence = 0;
    void* consumer_fence = 0;
    void* side_fence = 0;
    void* x_fence = 0;
    CHECK(1, ((create3_fn)FN(dev, ctx->dev_create_queue))(dev, &direct_desc, &ctx->iid_queue, &producer) >= 0 &&
                 ((create3_fn)FN(dev, ctx->dev_create_queue))(dev, &compute_desc, &ctx->iid_queue, &consumer) >= 0 &&
                 ((create3_fn)FN(dev, ctx->dev_create_queue))(dev, &compute_desc, &ctx->iid_queue, &side) >= 0 &&
                 ((create_alloc_fn)FN(dev, ctx->dev_create_allocator))(dev, LIST_DIRECT, &ctx->iid_allocator,
                                                                       &producer_alloc) >= 0 &&
                 ((create_alloc_fn)FN(dev, ctx->dev_create_allocator))(dev, LIST_COMPUTE, &ctx->iid_allocator,
                                                                       &consumer_alloc) >= 0 &&
                 ((create_alloc_fn)FN(dev, ctx->dev_create_allocator))(dev, LIST_COMPUTE, &ctx->iid_allocator,
                                                                       &side_alloc) >= 0 &&
                 ((create_fence_fn)FN(dev, ctx->dev_create_fence))(dev, 0, 0, &ctx->iid_fence, &producer_fence) >= 0 &&
                 ((create_fence_fn)FN(dev, ctx->dev_create_fence))(dev, 0, 0, &ctx->iid_fence, &consumer_fence) >= 0 &&
                 ((create_fence_fn)FN(dev, ctx->dev_create_fence))(dev, 0, 0, &ctx->iid_fence, &side_fence) >= 0 &&
                 ((create_fence_fn)FN(dev, ctx->dev_create_fence))(dev, 0, 0, &ctx->iid_fence, &x_fence) >= 0);

    buffer src, mid, flag, out;
    CHECK(2, make_buffer(ctx, dev, 2, &src) && make_buffer(ctx, dev, 2, &mid) && make_buffer(ctx, dev, 2, &flag) &&
                 make_buffer(ctx, dev, 3, &out));
    fill(src.cpu, 0x50000000u);
    fill(mid.cpu, 0xDEAD0000u);
    memset((void*)flag.cpu, 0, BYTES);
    memset((void*)out.cpu, 0, BYTES);

    // 1. Write32BitValueTopOfPipeX: the consumer waits for flag[0] == 0x77, then copies src -> out.
    void* c1 = new_list(ctx, dev, LIST_COMPUTE, consumer_alloc);
    CHECK(3, c1 != 0);
    ((wait32_fn)FN(c1, ctx->list_wait32))(c1, flag.va, CMP_EQUAL, 0x77u, 0xFFFFFFFFu, 0);
    ((copy_fn)FN(c1, ctx->list_copy_buffer))(c1, out.res, 0, src.res, 0, BYTES);
    CHECK(4, submit(ctx, consumer, c1, consumer_fence, 1));
    delay();
    CHECK(5, out.cpu[0] == 0 && completed(ctx, consumer_fence) == 0);
    void* p1 = new_list(ctx, dev, LIST_DIRECT, producer_alloc);
    CHECK(6, p1 != 0);
    ((write32_top_fn)FN(p1, ctx->list_write32_top))(p1, flag.va, 0x77u, 0);
    CHECK(7, submit(ctx, producer, p1, producer_fence, 1));
    CHECK(8, wait_fence(ctx, consumer_fence, 1) && wait_fence(ctx, producer_fence, 1));
    CHECK(9, all(out.cpu, 0x50000000u) && flag.cpu[0] == 0x77u);

    // 2. Write64BitValueTopOfPipeX: a 64-bit GREATER_EQUAL wait on flag[2..3]; then a GPU timestamp at flag[4..5].
    memset((void*)out.cpu, 0, BYTES);
    void* c2 = new_list(ctx, dev, LIST_COMPUTE, consumer_alloc);
    CHECK(10, c2 != 0);
    ((wait64_fn)FN(c2, ctx->list_wait64))(c2, flag.va + 8, CMP_GREATER_EQUAL, 0x1122334455667788ull, 0);
    ((copy_fn)FN(c2, ctx->list_copy_buffer))(c2, out.res, 0, src.res, 0, BYTES);
    CHECK(11, submit(ctx, consumer, c2, consumer_fence, 2));
    delay();
    CHECK(12, out.cpu[0] == 0 && completed(ctx, consumer_fence) == 1);
    void* p2 = new_list(ctx, dev, LIST_DIRECT, producer_alloc);
    CHECK(13, p2 != 0);
    ((write64_top_fn)FN(p2, ctx->list_write64_top))(p2, flag.va + 8, 0x1122334455667788ull, 0);
    ((write64_top_fn)FN(p2, ctx->list_write64_top))(p2, flag.va + 16, 0, TOP_FLAG_GPU_TIMESTAMP);
    CHECK(14, submit(ctx, producer, p2, producer_fence, 2));
    CHECK(15, wait_fence(ctx, consumer_fence, 2) && wait_fence(ctx, producer_fence, 2));
    CHECK(16, all(out.cpu, 0x50000000u) && *(volatile uint64_t*)(flag.cpu + 2) == 0x1122334455667788ull &&
                  *(volatile uint64_t*)(flag.cpu + 4) != 0);

    // 3. Write32BitValueBottomOfShaderX: compute stage from a COMPUTE queue (side), pixel stage from the DIRECT
    // queue; the consumer waits for both.
    memset((void*)out.cpu, 0, BYTES);
    void* c3 = new_list(ctx, dev, LIST_COMPUTE, consumer_alloc);
    CHECK(17, c3 != 0);
    ((wait32_fn)FN(c3, ctx->list_wait32))(c3, flag.va + 24, CMP_EQUAL, 0xC5u, 0xFFFFFFFFu, 0);
    ((wait32_fn)FN(c3, ctx->list_wait32))(c3, flag.va + 28, CMP_EQUAL, 0x95u, 0xFFFFFFFFu, 0);
    ((copy_fn)FN(c3, ctx->list_copy_buffer))(c3, out.res, 0, src.res, 0, BYTES);
    CHECK(18, submit(ctx, consumer, c3, consumer_fence, 3));
    delay();
    CHECK(19, out.cpu[0] == 0 && completed(ctx, consumer_fence) == 2);
    void* s3 = new_list(ctx, dev, LIST_COMPUTE, side_alloc);
    void* p3 = new_list(ctx, dev, LIST_DIRECT, producer_alloc);
    CHECK(20, s3 != 0 && p3 != 0);
    ((write32_bos_fn)FN(s3, ctx->list_write32_bos))(s3, flag.va + 24, 0xC5u, SHADER_STAGE_COMPUTE);
    ((write32_bos_fn)FN(p3, ctx->list_write32_bos))(p3, flag.va + 28, 0x95u, SHADER_STAGE_PIXEL);
    CHECK(21, submit(ctx, side, s3, side_fence, 1));
    delay();
    CHECK(22, out.cpu[0] == 0 && completed(ctx, consumer_fence) == 2 && flag.cpu[6] == 0xC5u);
    CHECK(23, submit(ctx, producer, p3, producer_fence, 3));
    CHECK(24, wait_fence(ctx, consumer_fence, 3));
    CHECK(25, all(out.cpu, 0x50000000u) && flag.cpu[7] == 0x95u);

    // 4. Write32BitValueBottomOfPipe2X after a copy: the consumer reads what the copy produced. Then a
    // Write64BitValueBottomOfPipe2X GPU timestamp.
    memset((void*)out.cpu, 0, BYTES);
    fill(mid.cpu, 0xDEAD0000u);
    void* c4 = new_list(ctx, dev, LIST_COMPUTE, consumer_alloc);
    CHECK(26, c4 != 0);
    ((wait32_fn)FN(c4, ctx->list_wait32))(c4, flag.va + 32, CMP_EQUAL, 0xB2u, 0xFFFFFFFFu, 0);
    ((copy_fn)FN(c4, ctx->list_copy_buffer))(c4, out.res, 0, mid.res, 0, BYTES);
    CHECK(27, submit(ctx, consumer, c4, consumer_fence, 4));
    delay();
    CHECK(28, out.cpu[0] == 0 && completed(ctx, consumer_fence) == 3);
    void* p4 = new_list(ctx, dev, LIST_DIRECT, producer_alloc);
    CHECK(29, p4 != 0);
    ((copy_fn)FN(p4, ctx->list_copy_buffer))(p4, mid.res, 0, src.res, 0, BYTES);
    ((write32_bop2_fn)FN(p4, ctx->list_write32_bop2))(p4, flag.va + 32, 0xB2u,
                                                      SYNC_FLAG_GL2_WRITEBACK | SYNC_FLAG_GL2_INVALIDATE,
                                                      SYNC_CONTROL_GCR_SEQUENCE_REVERSE, 0);
    ((write64_bop2_fn)FN(p4, ctx->list_write64_bop2))(p4, flag.va + 40, 0, 0, 0, BOP_FLAG_GPU_TIMESTAMP);
    CHECK(30, submit(ctx, producer, p4, producer_fence, 4));
    CHECK(31, wait_fence(ctx, consumer_fence, 4) && wait_fence(ctx, producer_fence, 4));
    CHECK(32, all(out.cpu, 0x50000000u) && flag.cpu[8] == 0xB2u && *(volatile uint64_t*)(flag.cpu + 10) != 0);

    // 5. WaitX before the matching Signal2X on another queue.
    memset((void*)out.cpu, 0, BYTES);
    fill(mid.cpu, 0xDEAD0000u);
    sync_params top = {SYNC_FLAG_GL2_INVALIDATE, 0, 0, 0};
    sync_params bop = {SYNC_FLAG_GL2_WRITEBACK, 0, 0, 0};
    void* c5 = new_list(ctx, dev, LIST_COMPUTE, consumer_alloc);
    void* p5 = new_list(ctx, dev, LIST_DIRECT, producer_alloc);
    CHECK(33, c5 != 0 && p5 != 0);
    ((copy_fn)FN(c5, ctx->list_copy_buffer))(c5, out.res, 0, mid.res, 0, BYTES);
    ((void_hr_fn)FN(c5, ctx->list_close))(c5);
    CHECK(34, ((waitx_fn)FN(consumer, ctx->queue_waitx))(consumer, x_fence, 9, &top) >= 0);
    ((execute_fn)FN(consumer, ctx->queue_execute))(consumer, 1, &c5);
    CHECK(35, ((signal_fn)FN(consumer, ctx->queue_signal))(consumer, consumer_fence, 5) >= 0);
    delay();
    CHECK(36, out.cpu[0] == 0 && completed(ctx, consumer_fence) == 4);
    ((copy_fn)FN(p5, ctx->list_copy_buffer))(p5, mid.res, 0, src.res, 0, BYTES);
    ((void_hr_fn)FN(p5, ctx->list_close))(p5);
    ((execute_fn)FN(producer, ctx->queue_execute))(producer, 1, &p5);
    CHECK(37, ((signal2x_fn)FN(producer, ctx->queue_signal2x))(producer, x_fence, 9, &bop, 0) >= 0);
    CHECK(38, wait_fence(ctx, consumer_fence, 5));
    CHECK(39, all(out.cpu, 0x50000000u) && completed(ctx, x_fence) == 9);

    // 6. Stale memory under a producer point already waited on. flag[12] still holds 1 from an earlier round. The
    // producer queue first waits for the side queue's long copy chain, then resets flag[12] top-of-pipe to 0 and
    // publishes flag[13] = 5; a later submission writes flag[12] = 1 after copying src -> mid. The consumer waits
    // flag[13] >= 5, then flag[12] == 1, then copies mid -> out. The first wait chains onto the producer's first
    // submission, which cannot run before the copy chain ends; the second must not pass on the stale 1 that memory
    // still holds meanwhile, but wait for the producer's second submission.
    memset((void*)out.cpu, 0, BYTES);
    fill(mid.cpu, 0xDEAD0000u);
    flag.cpu[12] = 1;
    flag.cpu[13] = 0;
    void* big_a = 0;
    void* big_b = 0;
    {
        heap_props hp = {1, 0, 0, 1, 1}; // DEFAULT
        resource_desc rd = {1, 0, 0, BIG_BYTES, 1, 1, 1, 0, 1, 0, 1, 0};
        CHECK(40, ((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &hp, 0, &rd, 0, 0,
                                                                            &ctx->iid_resource, &big_a) >= 0 &&
                      ((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &hp, 0, &rd, 0, 0,
                                                                                &ctx->iid_resource, &big_b) >= 0);
    }
    void* s6 = new_list(ctx, dev, LIST_COMPUTE, side_alloc);
    void* p6a = new_list(ctx, dev, LIST_DIRECT, producer_alloc);
    void* p6b = new_list(ctx, dev, LIST_DIRECT, producer_alloc);
    void* c6 = new_list(ctx, dev, LIST_COMPUTE, consumer_alloc);
    CHECK(41, s6 != 0 && p6a != 0 && p6b != 0 && c6 != 0);
    for (uint32_t i = 0; i < BIG_COPIES; ++i)
    {
        if (i & 1u)
        {
            ((copy_fn)FN(s6, ctx->list_copy_buffer))(s6, big_a, 0, big_b, 0, BIG_BYTES);
        }
        else
        {
            ((copy_fn)FN(s6, ctx->list_copy_buffer))(s6, big_b, 0, big_a, 0, BIG_BYTES);
        }
    }
    ((write32_top_fn)FN(p6a, ctx->list_write32_top))(p6a, flag.va + 48, 0, 0);
    ((write32_bop2_fn)FN(p6a, ctx->list_write32_bop2))(p6a, flag.va + 52, 5, 0, 0, 0);
    ((wait32_fn)FN(c6, ctx->list_wait32))(c6, flag.va + 52, CMP_GREATER_EQUAL, 5, 0xFFFFFFFFu, 0);
    ((wait32_fn)FN(c6, ctx->list_wait32))(c6, flag.va + 48, CMP_EQUAL, 1, 0xFFFFFFFFu, 0);
    ((copy_fn)FN(c6, ctx->list_copy_buffer))(c6, out.res, 0, mid.res, 0, BYTES);
    CHECK(42, submit(ctx, side, s6, side_fence, 2));
    CHECK(43, ((signal_fn)FN(producer, ctx->queue_wait))(producer, side_fence, 2) >= 0);
    CHECK(44, submit(ctx, producer, p6a, producer_fence, 5) && submit(ctx, consumer, c6, consumer_fence, 6));
    delay();
    CHECK(45, out.cpu[0] == 0 && completed(ctx, consumer_fence) == 5);
    ((copy_fn)FN(p6b, ctx->list_copy_buffer))(p6b, mid.res, 0, src.res, 0, BYTES);
    ((write32_bop2_fn)FN(p6b, ctx->list_write32_bop2))(p6b, flag.va + 48, 1, 0, 0, 0);
    CHECK(46, submit(ctx, producer, p6b, producer_fence, 6));
    CHECK(47, wait_fence(ctx, consumer_fence, 6));
    CHECK(48, all(out.cpu, 0x50000000u));

    void* objects[] = {c1,         c2,         c3,        c4,       c5,          c6,           s3,
                       p1,         p2,         p3,        p4,       p5,          p6a,          p6b,
                       s6,         big_a,      big_b,
                       src.res,    mid.res,    flag.res,  out.res,  x_fence,     side_fence,   producer_fence,
                       consumer_fence, side_alloc, producer_alloc, consumer_alloc, side, producer, consumer, dev};
    for (size_t i = 0; i < sizeof(objects) / sizeof(objects[0]); ++i)
    {
        ((release_fn)FN(objects[i], ctx->unknown_release))(objects[i]);
    }
    return 0x600D0D12u;
}
