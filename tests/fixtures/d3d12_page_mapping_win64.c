// Win64 title-side driver of the d3d12_xs GPU page-mapping path, set up the way GTA 6 does it: a page pool of
// physical pages mapped with XMemMapPhysicalPages and registered with RegisterPagePoolX, and a GPU-only
// MEM_64K_PAGES reservation (PAGE_NOACCESS) whose pages are pointed at pool pages with ClearPageMappingsX,
// CopyPageMappingsBatchX and CopyPageMappingsX. The result is checked from the CPU (UMA: GPU VA == CPU VA) and
// from the GPU (CopyBufferRegion out of a placed resource over the destination). Then an XMemMapPhysicalPages remap
// of memory the GPU has used, and a range larger than one dma-buf (64 MiB) whose physical pages are in reverse
// order, and repeated remaps of one page between GPU copies. First, an XMem allocation hook that re-enters the
// device while the device allocates its fence page. Slots come from the host.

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

// Filled by tests/test_d3d12_page_mapping.cpp.
typedef struct
{
    GUID iid_device, iid_queue, iid_allocator, iid_list, iid_resource, iid_fence;
    uint32_t unknown_release;
    uint32_t dev_create_queue, dev_create_allocator, dev_create_list_x, dev_create_committed, dev_create_placed_x;
    uint32_t dev_create_fence, dev_register_pool, dev_unregister_pool;
    uint32_t res_map;
    uint32_t list_close, list_copy_buffer;
    uint32_t queue_execute, queue_signal, queue_copy_mappings, queue_clear_mappings, queue_copy_mappings_batch;
    uint32_t fence_set_event;
    uint32_t failed_check; // out: which check failed
} fixture_context;

__declspec(dllimport) HRESULT D3D12XboxCreateDevice(void* adapter, const void* params, const GUID* riid, void** out);
__declspec(dllimport) void* XMemVirtualAlloc(void* base, uint64_t size, uint32_t type, uint64_t flags, uint32_t protect);
__declspec(dllimport) int32_t XMemAllocatePhysicalPages(uint64_t flags, uint64_t* count, uint64_t* pages);
__declspec(dllimport) void* XMemMapPhysicalPages(void* va, uint64_t count, const uint64_t* pages);
__declspec(dllimport) void* XMemAllocDefault(size_t size, uint64_t attributes);
__declspec(dllimport) void XMemFreeDefault(void* ptr, uint64_t attributes);
__declspec(dllimport) void XMemSetAllocationHooks(void* (*alloc)(size_t, uint64_t), void (*free)(void*, uint64_t));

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
#define PAGE 0x10000ull
#define POOL_PAGES 4u
#define DEST_PAGES 8u
#define BIG_PAGES 1040u // 65 MiB, past udmabuf's default size and part limits
#define REMAPS 32u      // tests/test_d3d12_page_mapping.cpp checks the backend rebound instead of importing anew
#define MEM_RESERVE 0x2000u
#define MEM_64K_PAGES 0x20400000u
#define PAGE_NOACCESS 0x01u
#define PAGE_READWRITE 0x04u
#define XMEM_GRAPHICS 0x3ull
#define E_INVALIDARG ((HRESULT)0x80070057)

enum
{
    RANGE_INCREMENTING = 0,
    RANGE_CONSTANT = 1,
    RANGE_NULL = 2,
    RANGE_SKIP = 3,
};

typedef struct
{
    uint32_t range_type, start_page_index_in_pool, page_count;
} mapping_range;

typedef struct
{
    uint64_t destination;
    uint32_t range_count, pad0;
    const mapping_range* ranges;
} mapping_batch;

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
typedef HRESULT (*create_placed_x_fn)(void*, uint64_t, const resource_desc*, uint32_t, const void*, const GUID*,
                                      void**);
typedef HRESULT (*create_fence_fn)(void*, uint64_t, uint32_t, const GUID*, void**);
typedef HRESULT (*register_pool_fn)(void*, uint64_t, uint32_t, uint64_t*);
typedef HRESULT (*unregister_pool_fn)(void*, uint64_t);
typedef HRESULT (*map_fn)(void*, uint32_t, const void*, void**);
typedef HRESULT (*void_hr_fn)(void*);
typedef void (*copy_fn)(void*, void*, uint64_t, void*, uint64_t, uint64_t);
typedef void (*execute_fn)(void*, uint32_t, void* const*);
typedef HRESULT (*signal_fn)(void*, void*, uint64_t);
typedef HRESULT (*set_event_fn)(void*, uint64_t, uint64_t);
typedef HRESULT (*copy_mappings_fn)(void*, uint64_t, uint32_t, const mapping_range*, uint64_t, uint32_t, uint32_t);
typedef HRESULT (*clear_mappings_fn)(void*, uint64_t, uint32_t, uint32_t);
typedef HRESULT (*copy_batch_fn)(void*, uint32_t, const mapping_batch*, uint64_t, uint32_t, uint32_t);
typedef uint32_t (*release_fn)(void*);

static uint32_t pattern(uint32_t pool_page, uint32_t word)
{
    return 0xA5000000u | (pool_page << 16) | (word & 0xFFFFu);
}

// Expected first and last words of each destination page: pool page index, or ~0u for a null (zero) page.
static uint32_t check_pages(const volatile uint32_t* base, const uint32_t* expect, uint32_t pages)
{
    const uint32_t words = (uint32_t)(PAGE / 4);
    for (uint32_t p = 0; p < pages; ++p)
    {
        const volatile uint32_t* page = base + (uint64_t)p * words;
        const uint32_t first = expect[p] == ~0u ? 0u : pattern(expect[p], 0);
        const uint32_t last = expect[p] == ~0u ? 0u : pattern(expect[p], words - 1);
        if (page[0] != first || page[words - 1] != last)
        {
            return p + 1;
        }
    }
    return 0;
}

#define CHECK(id, cond)                                                                                                \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            ((fixture_context*)ctx)->failed_check = (id);                                                              \
            return 0xBAD0E000u | (id);                                                                                 \
        }                                                                                                              \
    } while (0)

// Copies the first `bytes` of `src_res` into `readback` on the GPU and waits for it.
static int gpu_copy(const fixture_context* ctx, void* dev, void* queue, void* alloc, void* src_res, void* readback,
                    void* fence, uint64_t value, uint64_t bytes)
{
    list_desc_x ld = {0, 0, 0, 0};
    void* list = 0;
    if (((create_list_x_fn)FN(dev, ctx->dev_create_list_x))(dev, &ld, alloc, 0, &ctx->iid_list, &list) < 0)
    {
        return 0;
    }
    ((copy_fn)FN(list, ctx->list_copy_buffer))(list, readback, 0, src_res, 0, bytes);
    ((void_hr_fn)FN(list, ctx->list_close))(list);
    ((execute_fn)FN(queue, ctx->queue_execute))(queue, 1, &list);
    const int ok = ((signal_fn)FN(queue, ctx->queue_signal))(queue, fence, value) >= 0 &&
                   ((set_event_fn)FN(fence, ctx->fence_set_event))(fence, value, 0) >= 0;
    ((release_fn)FN(list, ctx->unknown_release))(list);
    return ok;
}

// An XMem allocation hook that calls back into the device the first time it runs, the way a title allocator can
// take its own lock that another thread holds while calling D3D. The device must not hold its lock while it runs
// title hooks, or this nested CreateFence deadlocks.
static const fixture_context* g_hook_ctx;
static void* g_hook_dev;
static void* g_hook_fence;
static int g_hook_ran;

static void* reentrant_alloc(size_t size, uint64_t attributes)
{
    if (g_hook_dev && !g_hook_ran)
    {
        g_hook_ran = 1;
        ((create_fence_fn)FN(g_hook_dev, g_hook_ctx->dev_create_fence))(g_hook_dev, 0, 0, &g_hook_ctx->iid_fence,
                                                                        &g_hook_fence);
    }
    return XMemAllocDefault(size, attributes);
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

    // The device's first fence allocates its fence page through XMemAlloc.
    void* hooked_fence = 0;
    g_hook_ctx = ctx;
    g_hook_dev = dev;
    XMemSetAllocationHooks(reentrant_alloc, XMemFreeDefault);
    const HRESULT hooked_hr =
        ((create_fence_fn)FN(dev, ctx->dev_create_fence))(dev, 0, 0, &ctx->iid_fence, &hooked_fence);
    XMemSetAllocationHooks(0, 0);
    CHECK(33, hooked_hr >= 0 && hooked_fence && g_hook_ran && g_hook_fence);
    ((release_fn)FN(hooked_fence, ctx->unknown_release))(hooked_fence);
    ((release_fn)FN(g_hook_fence, ctx->unknown_release))(g_hook_fence);

    // Source page pool: physical pages at a 64 KiB-page reservation, one pattern per page.
    uint64_t phys[POOL_PAGES];
    uint64_t count = POOL_PAGES;
    CHECK(1, XMemAllocatePhysicalPages(0, &count, phys) && count == POOL_PAGES);
    volatile uint32_t* pool =
        (volatile uint32_t*)XMemVirtualAlloc(0, POOL_PAGES * PAGE, MEM_RESERVE | MEM_64K_PAGES, XMEM_GRAPHICS,
                                             PAGE_READWRITE);
    CHECK(2, pool && XMemMapPhysicalPages((void*)pool, POOL_PAGES, phys) == (void*)pool);
    for (uint32_t p = 0; p < POOL_PAGES; ++p)
    {
        for (uint32_t w = 0; w < PAGE / 4; ++w)
        {
            pool[(uint64_t)p * (PAGE / 4) + w] = pattern(p, w);
        }
    }
    // GPU-only destination, as GTA 6 reserves it.
    volatile uint32_t* dest = (volatile uint32_t*)XMemVirtualAlloc(0, DEST_PAGES * PAGE, MEM_RESERVE | MEM_64K_PAGES,
                                                                   XMEM_GRAPHICS, PAGE_NOACCESS);
    CHECK(3, dest != 0);

    uint64_t pool_handle = 0;
    // registerpagepoolx.md: the pool must be fully mapped memory.
    CHECK(4, ((register_pool_fn)FN(dev, ctx->dev_register_pool))(dev, (uint64_t)dest, DEST_PAGES, &pool_handle) ==
                 E_INVALIDARG);
    CHECK(5, ((register_pool_fn)FN(dev, ctx->dev_register_pool))(dev, (uint64_t)pool, POOL_PAGES, &pool_handle) >= 0 &&
                 pool_handle != 0);

    queue_desc qd = {0, 0, 0, 0}; // DIRECT: page-mapping copies are not allowed on compute queues
    void* queue = 0;
    void* alloc = 0;
    void* fence = 0;
    CHECK(6, ((create3_fn)FN(dev, ctx->dev_create_queue))(dev, &qd, &ctx->iid_queue, &queue) >= 0 &&
                 ((create_alloc_fn)FN(dev, ctx->dev_create_allocator))(dev, 0, &ctx->iid_allocator, &alloc) >= 0 &&
                 ((create_fence_fn)FN(dev, ctx->dev_create_fence))(dev, 0, 0, &ctx->iid_fence, &fence) >= 0);

    // Every destination page null first, so the skipped page below has a defined (zero) mapping.
    CHECK(7, ((clear_mappings_fn)FN(queue, ctx->queue_clear_mappings))(queue, (uint64_t)dest, DEST_PAGES, 0) >= 0);

    // Batch 1 at page 0: pool 1, 2 (incrementing), skip one page, pool 3 twice (constant), one null page.
    // Batch 2 at page 6: pool 0. Page 7 stays null.
    const mapping_range first[] = {
        {RANGE_INCREMENTING, 1, 2}, {RANGE_SKIP, 0, 1}, {RANGE_CONSTANT, 3, 2}, {RANGE_NULL, 0, 1}};
    const mapping_range second[] = {{RANGE_INCREMENTING, 0, 1}};
    const mapping_batch batches[] = {{(uint64_t)dest, 4, 0, first}, {(uint64_t)dest + 6 * PAGE, 1, 0, second}};
    copy_batch_fn copy_batch = (copy_batch_fn)FN(queue, ctx->queue_copy_mappings_batch);
    CHECK(8, copy_batch(queue, 2, batches, (uint64_t)pool, POOL_PAGES, 0) >= 0);

    // Out-of-pool indices and a misaligned destination are rejected without touching the mappings.
    const mapping_range outside[] = {{RANGE_INCREMENTING, 3, 2}};
    const mapping_batch bad[] = {{(uint64_t)dest, 1, 0, outside}, {(uint64_t)dest + 4096, 1, 0, second}};
    CHECK(9, copy_batch(queue, 1, &bad[0], (uint64_t)pool, POOL_PAGES, 0) == E_INVALIDARG);
    CHECK(10, copy_batch(queue, 1, &bad[1], (uint64_t)pool, POOL_PAGES, 0) == E_INVALIDARG);

    const uint32_t expect1[DEST_PAGES] = {1, 2, ~0u, 3, 3, ~0u, 0, ~0u};
    CHECK(11, check_pages(dest, expect1, DEST_PAGES) == 0);
    // The destination pages alias the pool's physical pages: writes show through both ways.
    dest[3 * (PAGE / 4) + 5] = 0x12345678u;
    CHECK(12, pool[3 * (PAGE / 4) + 5] == 0x12345678u && dest[4 * (PAGE / 4) + 5] == 0x12345678u);
    pool[3 * (PAGE / 4) + 5] = pattern(3, 5);

    // The GPU sees the same mappings through a placed buffer over the destination.
    heap_props readback_heap = {3, 0, 0, 1, 1};
    resource_desc buffer = {1, 0, 0, DEST_PAGES * PAGE, 1, 1, 1, 0, 1, 0, 1, 0};
    void* readback = 0;
    void* dest_res = 0;
    volatile uint32_t* rb = 0;
    CHECK(13, ((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &readback_heap, 0, &buffer, 0, 0,
                                                                         &ctx->iid_resource, &readback) >= 0 &&
                  ((create_placed_x_fn)FN(dev, ctx->dev_create_placed_x))(dev, (uint64_t)dest, &buffer, 0, 0,
                                                                          &ctx->iid_resource, &dest_res) >= 0 &&
                  ((map_fn)FN(readback, ctx->res_map))(readback, 0, 0, (void**)&rb) >= 0 && rb);
    CHECK(14, gpu_copy(ctx, dev, queue, alloc, dest_res, readback, fence, 1, DEST_PAGES * PAGE));
    CHECK(15, check_pages(rb, expect1, DEST_PAGES) == 0);

    // Remapping a page the GPU has already used: later work sees the new page (the old import is dropped).
    const mapping_range remap[] = {{RANGE_CONSTANT, 2, 1}};
    CHECK(16, ((copy_mappings_fn)FN(queue, ctx->queue_copy_mappings))(queue, (uint64_t)dest, 1, remap, (uint64_t)pool,
                                                                       POOL_PAGES, 0) >= 0);
    const uint32_t expect2[DEST_PAGES] = {2, 2, ~0u, 3, 3, ~0u, 0, ~0u};
    CHECK(17, check_pages(dest, expect2, DEST_PAGES) == 0);
    CHECK(18, gpu_copy(ctx, dev, queue, alloc, dest_res, readback, fence, 2, DEST_PAGES * PAGE));
    CHECK(19, check_pages(rb, expect2, DEST_PAGES) == 0);

    // XMemMapPhysicalPages over a range the GPU has read: later work sees the new page.
    resource_desc pool_buffer = {1, 0, 0, POOL_PAGES * PAGE, 1, 1, 1, 0, 1, 0, 1, 0};
    void* pool_res = 0;
    CHECK(21, ((create_placed_x_fn)FN(dev, ctx->dev_create_placed_x))(dev, (uint64_t)pool, &pool_buffer, 0, 0,
                                                                       &ctx->iid_resource, &pool_res) >= 0);
    const uint32_t expect3[POOL_PAGES] = {0, 1, 2, 3};
    CHECK(22, gpu_copy(ctx, dev, queue, alloc, pool_res, readback, fence, 3, POOL_PAGES * PAGE) &&
                  check_pages(rb, expect3, POOL_PAGES) == 0);
    CHECK(23, XMemMapPhysicalPages((void*)pool, 1, &phys[3]) == (void*)pool);
    const uint32_t expect4[POOL_PAGES] = {3, 1, 2, 3};
    CHECK(24, gpu_copy(ctx, dev, queue, alloc, pool_res, readback, fence, 4, POOL_PAGES * PAGE) &&
                  check_pages(rb, expect4, POOL_PAGES) == 0);
    // GPU writes into the physical pages reach the CPU's view (titles poll GPU-written fence values there).
    pool[1 * (PAGE / 4)] = 0;
    pool[1 * (PAGE / 4) + PAGE / 4 - 1] = 0;
    CHECK(30, gpu_copy(ctx, dev, queue, alloc, readback, pool_res, fence, 5, POOL_PAGES * PAGE) &&
                  check_pages(pool, expect4, POOL_PAGES) == 0);

    // A large range of physical pages in reverse order.
    static uint64_t big_phys[BIG_PAGES];
    static uint64_t big_order[BIG_PAGES];
    static uint32_t expect_big[BIG_PAGES];
    count = BIG_PAGES;
    CHECK(25, XMemAllocatePhysicalPages(0, &count, big_phys) && count == BIG_PAGES);
    for (uint32_t i = 0; i < BIG_PAGES; ++i)
    {
        big_order[i] = big_phys[BIG_PAGES - 1 - i];
        expect_big[i] = i;
    }
    volatile uint32_t* big = (volatile uint32_t*)XMemVirtualAlloc(0, BIG_PAGES * PAGE, MEM_RESERVE | MEM_64K_PAGES,
                                                                  XMEM_GRAPHICS, PAGE_READWRITE);
    CHECK(26, big && XMemMapPhysicalPages((void*)big, BIG_PAGES, big_order) == (void*)big);
    const uint32_t words = (uint32_t)(PAGE / 4);
    for (uint32_t p = 0; p < BIG_PAGES; ++p)
    {
        big[(uint64_t)p * words] = pattern(p, 0);
        big[(uint64_t)p * words + words - 1] = pattern(p, words - 1);
    }
    resource_desc big_buffer = {1, 0, 0, BIG_PAGES * PAGE, 1, 1, 1, 0, 1, 0, 1, 0};
    void* big_res = 0;
    void* big_readback = 0;
    volatile uint32_t* big_rb = 0;
    CHECK(27, ((create_placed_x_fn)FN(dev, ctx->dev_create_placed_x))(dev, (uint64_t)big, &big_buffer, 0, 0,
                                                                       &ctx->iid_resource, &big_res) >= 0 &&
                  ((create_committed_fn)FN(dev, ctx->dev_create_committed))(dev, &readback_heap, 0, &big_buffer, 0, 0,
                                                                            &ctx->iid_resource, &big_readback) >= 0 &&
                  ((map_fn)FN(big_readback, ctx->res_map))(big_readback, 0, 0, (void**)&big_rb) >= 0 && big_rb);
    CHECK(28, gpu_copy(ctx, dev, queue, alloc, big_res, big_readback, fence, 6, BIG_PAGES * PAGE));
    CHECK(29, check_pages(big_rb, expect_big, BIG_PAGES) == 0);

    // Remap the first pool page again and again between GPU copies, the way a streaming texture pool does. Every
    // physical page k holds pattern k by now (the copy back above rewrote them in place).
    for (uint32_t i = 0; i < REMAPS; ++i)
    {
        const uint32_t k = (i + 1) % POOL_PAGES;
        const uint32_t expect5[POOL_PAGES] = {k, 1, 2, 3};
        CHECK(31, XMemMapPhysicalPages((void*)pool, 1, &phys[k]) == (void*)pool);
        CHECK(32, gpu_copy(ctx, dev, queue, alloc, pool_res, readback, fence, 7 + i, POOL_PAGES * PAGE) &&
                      check_pages(rb, expect5, POOL_PAGES) == 0);
    }

    CHECK(20, ((unregister_pool_fn)FN(dev, ctx->dev_unregister_pool))(dev, pool_handle) >= 0);

    void* objects[] = {big_res, big_readback, pool_res, dest_res, readback, fence, alloc, queue, dev};
    for (size_t i = 0; i < sizeof(objects) / sizeof(objects[0]); ++i)
    {
        ((release_fn)FN(objects[i], ctx->unknown_release))(objects[i]);
    }
    return 0x600D0D12u;
}
