// Win64 title-side driver of Wait32BitValueX / Wait64BitValueX, used the way GTA 6 uses them: a compute queue's
// list waits for a word that a DIRECT queue's list writes bottom-of-pipe after producing data, and reads that data.
// The consumer is submitted first and the producer only after a delay, so without the wait the consumer would copy
// the stale data at once. Cases: a 64-bit >= wait at the start of a list, a masked 32-bit == wait in the middle of
// a list (work before it runs before the producer), a wait nobody satisfies, which is released after the host's
// timeout (AME_GPU_WAIT_TIMEOUT_MS) instead of hanging, and a waited write in the middle of the producer's list, after
// which the producer cuts. Slots come from the host.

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

// Filled by tests/test_d3d12_memory_wait.cpp.
typedef struct
{
    GUID iid_device, iid_queue, iid_allocator, iid_list, iid_resource, iid_fence;
    uint32_t unknown_release;
    uint32_t dev_create_queue, dev_create_allocator, dev_create_list_x, dev_create_committed, dev_create_fence;
    uint32_t res_map, res_gpu_va;
    uint32_t list_close, list_reset, list_copy_buffer, list_write32_bop, list_write64_bop, list_wait32, list_wait64;
    uint32_t queue_execute, queue_signal, queue_wait;
    uint32_t fence_set_event, fence_get_completed, fence_signal;
    uint64_t (*cuts_after_writes)(void); // host: memoryWaitCutsAfterWrites()
    uint32_t failed_check;               // out: which check failed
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
#define LIST_DIRECT 0u
#define LIST_COMPUTE 2u
#define CMP_EQUAL 3u         // D3D12_COMPARISON_FUNC_EQUAL
#define CMP_GREATER_EQUAL 7u // D3D12_COMPARISON_FUNC_GREATER_EQUAL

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

typedef HRESULT (*create3_fn)(void*, const void*, const GUID*, void**);
typedef HRESULT (*create_alloc_fn)(void*, uint32_t, const GUID*, void**);
typedef HRESULT (*create_list_x_fn)(void*, const list_desc_x*, void*, void*, const GUID*, void**);
typedef HRESULT (*create_committed_fn)(void*, const heap_props*, uint32_t, const resource_desc*, uint32_t, const void*,
                                       const GUID*, void**);
typedef HRESULT (*create_fence_fn)(void*, uint64_t, uint32_t, const GUID*, void**);
typedef HRESULT (*map_fn)(void*, uint32_t, const void*, void**);
typedef uint64_t (*gpu_va_fn)(void*);
typedef HRESULT (*void_hr_fn)(void*);
typedef HRESULT (*reset_fn)(void*, void*, void*);
typedef HRESULT (*fence_signal_fn)(void*, uint64_t);
typedef void (*copy_fn)(void*, void*, uint64_t, void*, uint64_t, uint64_t);
typedef void (*write32_fn)(void*, uint64_t, uint32_t, uint32_t, uint32_t);
typedef void (*write64_fn)(void*, uint64_t, uint64_t, uint32_t, uint32_t);
typedef void (*wait32_fn)(void*, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t);
typedef void (*wait64_fn)(void*, uint64_t, uint32_t, uint64_t, uint32_t);
typedef void (*execute_fn)(void*, uint32_t, void* const*);
typedef HRESULT (*signal_fn)(void*, void*, uint64_t);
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
    void* producer_alloc = 0;
    void* consumer_alloc = 0;
    void* producer_fence = 0;
    void* consumer_fence = 0;
    CHECK(1, ((create3_fn)FN(dev, ctx->dev_create_queue))(dev, &direct_desc, &ctx->iid_queue, &producer) >= 0 &&
                 ((create3_fn)FN(dev, ctx->dev_create_queue))(dev, &compute_desc, &ctx->iid_queue, &consumer) >= 0 &&
                 ((create_alloc_fn)FN(dev, ctx->dev_create_allocator))(dev, LIST_DIRECT, &ctx->iid_allocator,
                                                                       &producer_alloc) >= 0 &&
                 ((create_alloc_fn)FN(dev, ctx->dev_create_allocator))(dev, LIST_COMPUTE, &ctx->iid_allocator,
                                                                       &consumer_alloc) >= 0 &&
                 ((create_fence_fn)FN(dev, ctx->dev_create_fence))(dev, 0, 0, &ctx->iid_fence, &producer_fence) >= 0 &&
                 ((create_fence_fn)FN(dev, ctx->dev_create_fence))(dev, 0, 0, &ctx->iid_fence, &consumer_fence) >= 0);

    // src: what the producer publishes; mid: where it publishes it (stale contents first); flag: the words waited on.
    buffer src, mid, flag, early, out;
    CHECK(2, make_buffer(ctx, dev, 2, &src) && make_buffer(ctx, dev, 2, &mid) && make_buffer(ctx, dev, 2, &flag) &&
                 make_buffer(ctx, dev, 3, &early) && make_buffer(ctx, dev, 3, &out));
    fill(src.cpu, 0x50000000u);
    fill(mid.cpu, 0xDEAD0000u);
    memset((void*)flag.cpu, 0, BYTES);
    memset((void*)out.cpu, 0, BYTES);
    memset((void*)early.cpu, 0, BYTES);

    // 1. Wait64BitValueX(flag[0..1] >= 5) at the start of a compute list, then copy mid -> out.
    void* c1 = new_list(ctx, dev, LIST_COMPUTE, consumer_alloc);
    CHECK(3, c1 != 0);
    ((wait64_fn)FN(c1, ctx->list_wait64))(c1, flag.va, CMP_GREATER_EQUAL, 5, 0);
    ((copy_fn)FN(c1, ctx->list_copy_buffer))(c1, out.res, 0, mid.res, 0, BYTES);
    CHECK(4, submit(ctx, consumer, c1, consumer_fence, 1));
    delay();
    CHECK(5, out.cpu[0] == 0 && ((completed_fn)FN(consumer_fence, ctx->fence_get_completed))(consumer_fence) == 0);
    // The producer copies src -> mid, then writes 7 (>= 5) bottom-of-pipe.
    void* p1 = new_list(ctx, dev, LIST_DIRECT, producer_alloc);
    CHECK(6, p1 != 0);
    ((copy_fn)FN(p1, ctx->list_copy_buffer))(p1, mid.res, 0, src.res, 0, BYTES);
    ((write64_fn)FN(p1, ctx->list_write64_bop))(p1, flag.va, 7, 0, 0);
    CHECK(7, submit(ctx, producer, p1, producer_fence, 1));
    CHECK(8, ((set_event_fn)FN(consumer_fence, ctx->fence_set_event))(consumer_fence, 1, 0) >= 0);
    CHECK(9, all(out.cpu, 0x50000000u));

    // 2. A masked Wait32BitValueX in the middle of a list: the copy before it runs before the producer, the one
    // after it once (flag[4] & 0xFF00) == 0x200.
    fill(mid.cpu, 0xDEAD0000u);
    memset((void*)out.cpu, 0, BYTES);
    void* c2 = new_list(ctx, dev, LIST_COMPUTE, consumer_alloc);
    CHECK(10, c2 != 0);
    ((copy_fn)FN(c2, ctx->list_copy_buffer))(c2, early.res, 0, src.res, 0, BYTES);
    ((wait32_fn)FN(c2, ctx->list_wait32))(c2, flag.va + 16, CMP_EQUAL, 0x200, 0xFF00, 0);
    ((copy_fn)FN(c2, ctx->list_copy_buffer))(c2, out.res, 0, mid.res, 0, BYTES);
    CHECK(11, submit(ctx, consumer, c2, consumer_fence, 2));
    delay();
    CHECK(12, all(early.cpu, 0x50000000u) && out.cpu[0] == 0);
    void* p2 = new_list(ctx, dev, LIST_DIRECT, producer_alloc);
    CHECK(13, p2 != 0);
    ((copy_fn)FN(p2, ctx->list_copy_buffer))(p2, mid.res, 0, src.res, 0, BYTES);
    ((write32_fn)FN(p2, ctx->list_write32_bop))(p2, flag.va + 16, 0xAB02CDu, 0, 0);
    CHECK(14, submit(ctx, producer, p2, producer_fence, 2));
    CHECK(15, ((set_event_fn)FN(consumer_fence, ctx->fence_set_event))(consumer_fence, 2, 0) >= 0);
    CHECK(16, all(out.cpu, 0x50000000u));

    // 3. A wait nothing satisfies: released after the timeout with the GPU idle, so the list still completes.
    memset((void*)out.cpu, 0, BYTES);
    void* c3 = new_list(ctx, dev, LIST_COMPUTE, consumer_alloc);
    CHECK(17, c3 != 0);
    ((wait64_fn)FN(c3, ctx->list_wait64))(c3, flag.va + 32, CMP_EQUAL, 0x1234, 0);
    ((copy_fn)FN(c3, ctx->list_copy_buffer))(c3, out.res, 0, src.res, 0, BYTES);
    CHECK(18, submit(ctx, consumer, c3, consumer_fence, 3));
    CHECK(19, ((set_event_fn)FN(consumer_fence, ctx->fence_set_event))(consumer_fence, 3, 0) >= 0);
    CHECK(20, all(out.cpu, 0x50000000u));

    // 4. Co-tenant Compute queues (5 total -> shares VkQueue on RADV's 4-queue compute family):
    //    (a) CPU-gate park + Fence::Release while parked (W1 + W5): consumer parks on flag+48 >= 99 (CPU-written);
    //        co-tenant queue #5 runs a copy + fence signal AND a temporary fence is Released while consumer is still
    //        parked (completed < 4), then CPU writes 99 and consumer completes.
    //    (b) Wait-before-Signal across co-tenants (R1): consumer calls Queue::Wait(cotenant_fence, 77) BEFORE
    //        co-tenant queue #5 calls Queue::Signal(cotenant_fence, 77); must complete without deadlock.
    //    (c) R6 per-piece CPU-fallback BOP completion: unimported stack word written before a mid-list wait is
    //        visible before the wait resolves.
    void* extra_q[4] = {0, 0, 0, 0};
    for (int qi = 0; qi < 4; ++qi)
    {
        CHECK(21, ((create3_fn)FN(dev, ctx->dev_create_queue))(dev, &compute_desc, &ctx->iid_queue, &extra_q[qi]) >= 0);
    }
    void* cotenant = extra_q[3]; // 5th compute queue (co-tenant with `consumer` on RADV)
    void* cotenant_alloc = 0;
    void* cotenant_fence = 0;
    void* temp_fence = 0;
    CHECK(22, ((create_alloc_fn)FN(dev, ctx->dev_create_allocator))(dev, LIST_COMPUTE, &ctx->iid_allocator,
                                                                    &cotenant_alloc) >= 0 &&
                  ((create_fence_fn)FN(dev, ctx->dev_create_fence))(dev, 0, 0, &ctx->iid_fence, &cotenant_fence) >= 0 &&
                  ((create_fence_fn)FN(dev, ctx->dev_create_fence))(dev, 0, 0, &ctx->iid_fence, &temp_fence) >= 0);

    memset((void*)out.cpu, 0, BYTES);
    memset((void*)early.cpu, 0, BYTES);
    void* c4 = new_list(ctx, dev, LIST_COMPUTE, consumer_alloc);
    void* co1 = new_list(ctx, dev, LIST_COMPUTE, cotenant_alloc);
    CHECK(23, c4 != 0 && co1 != 0);
    ((wait64_fn)FN(c4, ctx->list_wait64))(c4, flag.va + 48, CMP_GREATER_EQUAL, 99, 0);
    ((copy_fn)FN(c4, ctx->list_copy_buffer))(c4, out.res, 0, src.res, 0, BYTES);
    CHECK(24, submit(ctx, consumer, c4, consumer_fence, 4));
    // Release temp_fence while `consumer` is parked (W5: must not deadlock on vkDeviceWaitIdle).
    ((release_fn)FN(temp_fence, ctx->unknown_release))(temp_fence);
    // Co-tenant queue runs freely while `consumer` is still parked (W1).
    ((copy_fn)FN(co1, ctx->list_copy_buffer))(co1, early.res, 0, src.res, 0, BYTES);
    CHECK(25, submit(ctx, cotenant, co1, cotenant_fence, 1));
    CHECK(26, ((set_event_fn)FN(cotenant_fence, ctx->fence_set_event))(cotenant_fence, 1, 0) >= 0);
    CHECK(27, all(early.cpu, 0x50000000u) && ((completed_fn)FN(consumer_fence, ctx->fence_get_completed))(consumer_fence) < 4);
    // Open the CPU gate (plain CPU store, just like GTA 6's sub_14044B6B0).
    *(volatile uint64_t*)(flag.cpu + 12) = 99ull;
    CHECK(28, ((set_event_fn)FN(consumer_fence, ctx->fence_set_event))(consumer_fence, 4, 0) >= 0);
    CHECK(29, all(out.cpu, 0x50000000u));

    // (b) Wait-before-Signal on shared VkQueue (R1): consumer waits for cotenant_fence >= 77 BEFORE cotenant signals 77.
    fill(mid.cpu, 0xDEAD0000u);
    memset((void*)out.cpu, 0, BYTES);
    void* c5 = new_list(ctx, dev, LIST_COMPUTE, consumer_alloc);
    void* co2 = new_list(ctx, dev, LIST_COMPUTE, cotenant_alloc);
    CHECK(30, c5 != 0 && co2 != 0);
    ((copy_fn)FN(c5, ctx->list_copy_buffer))(c5, out.res, 0, mid.res, 0, BYTES);
    ((void_hr_fn)FN(c5, ctx->list_close))(c5);
    CHECK(32, ((signal_fn)FN(consumer, ctx->queue_wait))(consumer, cotenant_fence, 77) >= 0);
    ((execute_fn)FN(consumer, ctx->queue_execute))(consumer, 1, &c5);
    CHECK(33, ((signal_fn)FN(consumer, ctx->queue_signal))(consumer, consumer_fence, 5) >= 0);
    delay();
    CHECK(34, out.cpu[0] == 0 && ((completed_fn)FN(consumer_fence, ctx->fence_get_completed))(consumer_fence) < 5);
    ((copy_fn)FN(co2, ctx->list_copy_buffer))(co2, mid.res, 0, src.res, 0, BYTES);
    CHECK(35, submit(ctx, cotenant, co2, cotenant_fence, 77));
    CHECK(36, ((set_event_fn)FN(consumer_fence, ctx->fence_set_event))(consumer_fence, 5, 0) >= 0);
    CHECK(37, all(out.cpu, 0x50000000u));

    // (c) R6 per-piece CPU-fallback BOP completion: stack words (unimported on RADV dma-buf) ping-pong mid-list
    // without needing the timeout.
    __attribute__((aligned(16))) volatile uint64_t stack_sync[2] = {0, 0};
    void* r6a = new_list(ctx, dev, LIST_DIRECT, producer_alloc);
    void* r6b = new_list(ctx, dev, LIST_COMPUTE, consumer_alloc);
    CHECK(38, r6a != 0 && r6b != 0);
    ((write64_fn)FN(r6a, ctx->list_write64_bop))(r6a, (uint64_t)&stack_sync[0], 11, 0, 0);
    ((wait64_fn)FN(r6a, ctx->list_wait64))(r6a, (uint64_t)&stack_sync[1], CMP_GREATER_EQUAL, 22, 0);
    ((wait64_fn)FN(r6b, ctx->list_wait64))(r6b, (uint64_t)&stack_sync[0], CMP_GREATER_EQUAL, 11, 0);
    ((write64_fn)FN(r6b, ctx->list_write64_bop))(r6b, (uint64_t)&stack_sync[1], 22, 0, 0);
    CHECK(39, submit(ctx, consumer, r6b, consumer_fence, 6) && submit(ctx, producer, r6a, producer_fence, 3));
    CHECK(40, ((set_event_fn)FN(producer_fence, ctx->fence_set_event))(producer_fence, 3, 0) >= 0 &&
                  ((set_event_fn)FN(consumer_fence, ctx->fence_set_event))(consumer_fence, 6, 0) >= 0);
    CHECK(41, stack_sync[0] == 11ull && stack_sync[1] == 22ull);

    // (d) Immutable closed-list stream across Reset() while parked on CPU gate (Step 4 / R7): Reset() and overwrite
    // the list immediately after ExecuteCommandLists while still parked; the parked submission must still run its
    // original recorded copy.
    memset((void*)out.cpu, 0, BYTES);
    fill(mid.cpu, 0xDEAD0000u);
    void* c6 = new_list(ctx, dev, LIST_COMPUTE, consumer_alloc);
    CHECK(42, c6 != 0);
    ((wait64_fn)FN(c6, ctx->list_wait64))(c6, flag.va + 64, CMP_GREATER_EQUAL, 123, 0);
    ((copy_fn)FN(c6, ctx->list_copy_buffer))(c6, out.res, 0, src.res, 0, BYTES);
    CHECK(43, submit(ctx, consumer, c6, consumer_fence, 7));
    // Immediately reset `c6` while `consumer` is still parked on flag+64 >= 123, and record a conflicting copy.
    CHECK(44, ((reset_fn)FN(c6, ctx->list_reset))(c6, consumer_alloc, 0) >= 0);
    ((copy_fn)FN(c6, ctx->list_copy_buffer))(c6, out.res, 0, mid.res, 0, BYTES);
    ((void_hr_fn)FN(c6, ctx->list_close))(c6);
    *(volatile uint64_t*)(flag.cpu + 16) = 123ull;
    CHECK(45, ((set_event_fn)FN(consumer_fence, ctx->fence_set_event))(consumer_fence, 7, 0) >= 0);
    CHECK(46, all(out.cpu, 0x50000000u));

    // (e) Fences as plain guest words — backwards reset (Step 6 / R4 / P10): cotenant_fence is currently 77; reset to
    // 0 via Fence::Signal(0), then Queue::Wait(5) MUST block until Queue::Signal(7) lands.
    CHECK(47, ((completed_fn)FN(cotenant_fence, ctx->fence_get_completed))(cotenant_fence) == 77ull);
    CHECK(48, ((fence_signal_fn)FN(cotenant_fence, ctx->fence_signal))(cotenant_fence, 0) >= 0 &&
                  ((completed_fn)FN(cotenant_fence, ctx->fence_get_completed))(cotenant_fence) == 0ull);
    memset((void*)out.cpu, 0, BYTES);
    fill(mid.cpu, 0xDEAD0000u);
    void* c7 = new_list(ctx, dev, LIST_COMPUTE, consumer_alloc);
    void* p3 = new_list(ctx, dev, LIST_DIRECT, producer_alloc);
    CHECK(49, c7 != 0 && p3 != 0);
    ((copy_fn)FN(c7, ctx->list_copy_buffer))(c7, out.res, 0, mid.res, 0, BYTES);
    ((void_hr_fn)FN(c7, ctx->list_close))(c7);
    CHECK(50, ((signal_fn)FN(consumer, ctx->queue_wait))(consumer, cotenant_fence, 5) >= 0);
    ((execute_fn)FN(consumer, ctx->queue_execute))(consumer, 1, &c7);
    CHECK(51, ((signal_fn)FN(consumer, ctx->queue_signal))(consumer, consumer_fence, 8) >= 0);
    delay();
    CHECK(52, out.cpu[0] == 0 && ((completed_fn)FN(consumer_fence, ctx->fence_get_completed))(consumer_fence) < 8);
    ((copy_fn)FN(p3, ctx->list_copy_buffer))(p3, mid.res, 0, src.res, 0, BYTES);
    CHECK(53, submit(ctx, producer, p3, cotenant_fence, 7));
    CHECK(54, ((set_event_fn)FN(consumer_fence, ctx->fence_set_event))(consumer_fence, 8, 0) >= 0);
    CHECK(55, all(out.cpu, 0x50000000u) &&
                  ((completed_fn)FN(cotenant_fence, ctx->fence_get_completed))(cotenant_fence) == 7ull);

    // (f) A write another queue already waits on, with more work after it in the producer's list: the producer cuts
    // right after the write (memory_wait.hpp cutsAfterWrite), so the waiter chains onto a submitted point instead of
    // parking until the whole list is translated. The consumer reads what the producer wrote before the flag, and the
    // copy after the flag still runs.
    fill(mid.cpu, 0xDEAD0000u);
    memset((void*)out.cpu, 0, BYTES);
    memset((void*)early.cpu, 0, BYTES);
    void* c8 = new_list(ctx, dev, LIST_COMPUTE, consumer_alloc);
    void* p4 = new_list(ctx, dev, LIST_DIRECT, producer_alloc);
    CHECK(56, c8 != 0 && p4 != 0);
    ((wait64_fn)FN(c8, ctx->list_wait64))(c8, flag.va + 96, CMP_GREATER_EQUAL, 3, 0);
    ((copy_fn)FN(c8, ctx->list_copy_buffer))(c8, out.res, 0, mid.res, 0, BYTES);
    CHECK(57, submit(ctx, consumer, c8, consumer_fence, 9));
    delay();
    CHECK(58, out.cpu[0] == 0 && ((completed_fn)FN(consumer_fence, ctx->fence_get_completed))(consumer_fence) < 9);
    const uint64_t cuts_before = ctx->cuts_after_writes();
    ((copy_fn)FN(p4, ctx->list_copy_buffer))(p4, mid.res, 0, src.res, 0, BYTES);
    ((write64_fn)FN(p4, ctx->list_write64_bop))(p4, flag.va + 96, 3, 0, 0);
    ((copy_fn)FN(p4, ctx->list_copy_buffer))(p4, early.res, 0, src.res, 0, BYTES);
    CHECK(59, submit(ctx, producer, p4, producer_fence, 4));
    CHECK(60, ((set_event_fn)FN(consumer_fence, ctx->fence_set_event))(consumer_fence, 9, 0) >= 0 &&
                  ((set_event_fn)FN(producer_fence, ctx->fence_set_event))(producer_fence, 4, 0) >= 0);
    CHECK(61, all(out.cpu, 0x50000000u) && all(early.cpu, 0x50000000u));
    CHECK(62, ctx->cuts_after_writes() > cuts_before);

    void* objects[] = {c1, c2, c3, c4, c5, c6, c7, c8, r6a, r6b, co1, co2, p1, p2, p3, p4, src.res, mid.res,
                       flag.res, early.res, out.res, cotenant_fence, cotenant_alloc, extra_q[0], extra_q[1],
                       extra_q[2], extra_q[3], producer_fence, consumer_fence, producer_alloc, consumer_alloc,
                       producer, consumer, dev};
    for (size_t i = 0; i < sizeof(objects) / sizeof(objects[0]); ++i)
    {
        ((release_fn)FN(objects[i], ctx->unknown_release))(objects[i]);
    }
    return 0x600D0D12u;
}
