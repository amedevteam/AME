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

typedef struct XAsyncBlock
{
    void* queue;
    void* context;
    void (*callback)(struct XAsyncBlock* block);
    uint8_t internal[32];
} XAsyncBlock;

typedef struct
{
    const char* name;
    uint32_t size;
} XGameSaveBlobInfo;

typedef struct
{
    XGameSaveBlobInfo info;
    uint8_t* data;
} XGameSaveBlob;

typedef struct
{
    uint64_t source_type;
    uint16_t capacity;
    int8_t priority;
    const char* name;
} DSTORAGE_QUEUE_DESC;

typedef struct
{
    uint64_t options;
    void* destination; // or DestinationPageArray
    uint16_t destination_page_offset;
    uint8_t pad[6];
    uint32_t destination_size;
    void* file; // IDStorageFileX*, or Source
    uint64_t file_offset;
    uint32_t source_size;
    uint32_t intermediate_size;
    uint64_t cancellation_tag;
    const char* name;
} DSTORAGE_REQUEST;

__declspec(dllimport) void* XMemAlloc(uint64_t size, uint64_t attributes);
__declspec(dllimport) void XMemFree(void* ptr, uint64_t attributes);
__declspec(dllimport) void* XMemVirtualAlloc(void* base, uint64_t size, uint32_t type, uint64_t flags, uint32_t protect);
__declspec(dllimport) int32_t XMemAllocatePhysicalPages(uint64_t flags, uint64_t* count, uint64_t* pages);
__declspec(dllimport) int32_t XMemFreePhysicalPages(uint64_t count, const uint64_t* pages);
__declspec(dllimport) void* XMemMapPhysicalPages(void* va, uint64_t count, const uint64_t* pages);
__declspec(dllimport) uint32_t XSystemGetDeviceType(void);
__declspec(dllimport) HRESULT QueryApiImpl(const GUID* provider, const GUID* iid, void** out);
__declspec(dllimport) HRESULT DStorageGetFactory(const GUID* riid, void** out);
__declspec(dllimport) HRESULT GameInputCreate(void** out);

// Freestanding: the compiler may still emit calls to these for struct copies and zeroing.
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

// MSVC-target objects that use floating point reference this CRT marker.
int _fltused = 0;

static int bytes_equal(const void* a, const void* b, size_t n)
{
    const uint8_t* x = (const uint8_t*)a;
    const uint8_t* y = (const uint8_t*)b;
    for (size_t i = 0; i < n; ++i)
    {
        if (x[i] != y[i])
        {
            return 0;
        }
    }
    return 1;
}

static int32_t nt_qpc_stub(int64_t* counter, int64_t* freq)
{
    int32_t status;
    __asm__ volatile(
        "movq %1, %%r10\n"
        "movq %2, %%rdx\n"
        "movl $0x31, %%eax\n"
        "syscall\n"
        : "=a"(status)
        : "r"(counter), "r"(freq)
        : "rcx", "rdx", "r10", "r11", "memory");
    return status;
}

static uint64_t read_gs_qword(uint32_t offset)
{
    uint64_t val;
    __asm__ volatile("movq %%gs:(%1), %0" : "=r"(val) : "r"((uint64_t)offset));
    return val;
}

// Method slot `byte_offset` of a COM-style object.
#define SLOT(obj, byte_offset) ((*(void***)(obj))[(byte_offset) / 8])

static const GUID kTaskQueueProvider = {0x073b7dcb, 0x1fcf, 0x4030, {0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28}};
static const GUID kUserProvider = {0x01acd177, 0x91f9, 0x4763, {0xa3, 0x8e, 0xcc, 0xbb, 0x55, 0xce, 0x32, 0xe0}};
static const GUID kGameSaveProvider = {0x704c3f58, 0xe629, 0x4cc2, {0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2}};
static const GUID kGameSaveIid2026 = {0x1bfff3af, 0xf14a, 0x40a3, {0x8e, 0x35, 0x9a, 0xda, 0x90, 0x65, 0x93, 0xf9}};
static const GUID kIidDStorageFactoryX = {0xfb3b54ac, 0xbf82, 0x463a, {0xb7, 0x77, 0x73, 0x19, 0x58, 0x37, 0x86, 0x4d}};

#define MEM_RESERVE 0x2000u
#define MEM_64K_PAGES 0x20400000u
#define PAGE_READWRITE 0x04u
#define PHYS_PAGE 0x10000u

typedef HRESULT (*create_queue_fn)(void* self, uint32_t work_mode, uint32_t completion_mode, void** queue);
typedef HRESULT (*run_fn)(void* self, XAsyncBlock* block, HRESULT (*work)(XAsyncBlock*));
typedef _Bool (*dispatch_fn)(void* self, void* queue, uint32_t port, uint32_t timeout_ms);
typedef HRESULT (*get_status_fn)(void* self, XAsyncBlock* block, _Bool wait);
typedef void (*close_queue_fn)(void* self, void* queue);
typedef HRESULT (*user_add_async_fn)(void* self, uint32_t options, XAsyncBlock* block);
typedef HRESULT (*user_add_result_fn)(void* self, XAsyncBlock* block, void** user);
typedef HRESULT (*user_get_id_fn)(void* self, void* user, uint64_t* xuid);

static volatile uint32_t g_work_ran;
static volatile uint32_t g_completion_ran;

static HRESULT async_work(XAsyncBlock* block)
{
    g_work_ran += 1u + (block->context == (void*)0x1234 ? 0x10u : 0u);
    return 0;
}

static void async_completion(XAsyncBlock* block)
{
    (void)block;
    g_completion_ran += 1;
}

static int spin_until(volatile uint32_t* value, uint32_t expected);

// XAsyncRun on a manual queue: work and completion only happen when the title dispatches each port.
static uint32_t test_xasync(void)
{
    void* tq = 0;
    if (QueryApiImpl(&kTaskQueueProvider, &kTaskQueueProvider, &tq) != 0 || !tq)
    {
        return 0x10;
    }
    void* queue = 0;
    if (((create_queue_fn)SLOT(tq, 0x60))(tq, 0 /*Manual*/, 0 /*Manual*/, &queue) != 0 || !queue)
    {
        return 0x11;
    }
    XAsyncBlock block;
    memset(&block, 0, sizeof(block));
    block.queue = queue;
    block.context = (void*)0x1234;
    block.callback = async_completion;
    if (((run_fn)SLOT(tq, 0x30))(tq, &block, async_work) != 0)
    {
        return 0x12;
    }
    if (g_work_ran != 0 || ((get_status_fn)SLOT(tq, 0x18))(tq, &block, 0) != (HRESULT)0x8000000A)
    {
        return 0x13; // must still be pending before any dispatch
    }
    if (!((dispatch_fn)SLOT(tq, 0x80))(tq, queue, 0 /*Work*/, 0) || g_work_ran != 0x11)
    {
        return 0x14;
    }
    if (g_completion_ran != 0 || !((dispatch_fn)SLOT(tq, 0x80))(tq, queue, 1 /*Completion*/, 0) ||
        g_completion_ran != 1)
    {
        return 0x15;
    }
    if (((get_status_fn)SLOT(tq, 0x18))(tq, &block, 0) != 0)
    {
        return 0x16;
    }

    // XUserAddAsync completes through the same queue and hands back the signed-in user.
    void* users = 0;
    if (QueryApiImpl(&kUserProvider, &kUserProvider, &users) != 0 || !users)
    {
        return 0x17;
    }
    XAsyncBlock add;
    memset(&add, 0, sizeof(add));
    add.queue = queue;
    if (((user_add_async_fn)SLOT(users, 0x38))(users, 1 /*AddDefaultUserSilently*/, &add) != 0 ||
        !((dispatch_fn)SLOT(tq, 0x80))(tq, queue, 0, 0))
    {
        return 0x18;
    }
    void* user = 0;
    uint64_t xuid = 0;
    if (((user_add_result_fn)SLOT(users, 0x40))(users, &add, &user) != 0 || !user ||
        ((user_get_id_fn)SLOT(users, 0x58))(users, user, &xuid) != 0 || xuid == 0)
    {
        return 0x19;
    }

    // The default process queue dispatches on thread-pool workers (guest threads). A call without payload may
    // answer XAsyncGetStatus(wait) before its completion callback has run (xasyncgetstatus.md).
    XAsyncBlock pooled;
    memset(&pooled, 0, sizeof(pooled));
    pooled.callback = async_completion;
    if (((run_fn)SLOT(tq, 0x30))(tq, &pooled, async_work) != 0 ||
        ((get_status_fn)SLOT(tq, 0x18))(tq, &pooled, 1 /*wait*/) != 0 || g_work_ran != 0x12 ||
        !spin_until(&g_completion_ran, 2))
    {
        return 0x1A;
    }
    ((close_queue_fn)SLOT(tq, 0x88))(tq, queue);
    return 0;
}

// XAsync / XTaskQueue rules from the GDK docs (xtaskqueueterminate.md, xasynccancel.md, xasyncgetresult.md)
typedef void (*tq_callback)(void* context, _Bool canceled);
typedef void (*tq_terminated_callback)(void* context);
typedef void (*tq_monitor_callback)(void* context, void* queue, uint32_t port);
typedef HRESULT (*xasync_provider_fn)(uint32_t op, const void* data);
typedef HRESULT (*submit_fn)(void* self, void* queue, uint32_t port, void* context, tq_callback callback);
typedef HRESULT (*submit_delayed_fn)(void* self, void* queue, uint32_t port, uint32_t delay_ms, void* context,
                                     tq_callback callback);
typedef HRESULT (*terminate_fn)(void* self, void* queue, _Bool wait, void* context, tq_terminated_callback callback);
typedef HRESULT (*register_monitor_fn)(void* self, void* queue, void* context, tq_monitor_callback callback,
                                       uint64_t* token);
typedef void (*unregister_monitor_fn)(void* self, void* queue, uint64_t token);
typedef HRESULT (*get_port_fn)(void* self, void* queue, uint32_t port, void** port_handle);
typedef HRESULT (*create_composite_fn)(void* self, void* work_port, void* completion_port, void** queue);
typedef void (*set_process_queue_fn)(void* self, void* queue);
typedef _Bool (*get_process_queue_fn)(void* self, void** queue);
typedef HRESULT (*begin_fn)(void* self, XAsyncBlock* block, void* context, const void* identity, const char* name,
                            xasync_provider_fn provider);
typedef HRESULT (*schedule_fn)(void* self, XAsyncBlock* block, uint32_t delay_ms);
typedef void (*complete_fn)(void* self, XAsyncBlock* block, HRESULT result, size_t required);
typedef void (*cancel_fn)(void* self, XAsyncBlock* block);
typedef HRESULT (*get_result_size_fn)(void* self, XAsyncBlock* block, size_t* size);
typedef HRESULT (*get_result_fn)(void* self, XAsyncBlock* block, const void* identity, size_t size, void* buffer,
                                 size_t* used);

// XAsyncProviderData (XAsyncProvider.h).
typedef struct
{
    XAsyncBlock* async;
    size_t buffer_size;
    void* buffer;
    void* context;
} XAsyncProviderData;

#define E_PENDING_ ((HRESULT)0x8000000A)
#define E_ABORT_ ((HRESULT)0x80004004)
#define E_INVALIDARG_ ((HRESULT)0x80070057)
#define E_NOT_SUPPORTED_ ((HRESULT)0x80070032)
#define E_NOT_SUFFICIENT_BUFFER_ ((HRESULT)0x8007007A)
#define E_NO_TASK_QUEUE_ ((HRESULT)0x800701AB)

static void* g_tq;
static volatile uint32_t g_trace[16];
static volatile uint32_t g_trace_len;

static void trace(uint32_t v)
{
    if (g_trace_len < 16)
    {
        g_trace[g_trace_len] = v;
    }
    g_trace_len = g_trace_len + 1;
}

static int trace_is(const uint32_t* expected, uint32_t n)
{
    if (g_trace_len != n)
    {
        return 0;
    }
    for (uint32_t i = 0; i < n; ++i)
    {
        if (g_trace[i] != expected[i])
        {
            return 0;
        }
    }
    return 1;
}

static void tq_record(void* context, _Bool canceled)
{
    trace((uint32_t)(uintptr_t)context | (canceled ? 0x100u : 0u));
}

static void tq_terminated(void* context)
{
    trace((uint32_t)(uintptr_t)context);
}

static volatile uint32_t g_monitor_hits;

static void tq_monitor(void* context, void* queue, uint32_t port)
{
    (void)queue;
    g_monitor_hits += (context == (void*)0x77 ? 1u : 0u) + (port == 1 ? 0x10u : 0u);
}

static int spin_until(volatile uint32_t* value, uint32_t expected)
{
    for (uint32_t i = 0; i < 400000000u; ++i)
    {
        if (*value == expected)
        {
            return 1;
        }
        __builtin_ia32_pause();
    }
    return 0;
}

#define TQ_SUBMIT(q, port, ctx) ((submit_fn)SLOT(g_tq, 0x90))(g_tq, (q), (port), (void*)(uintptr_t)(ctx), tq_record)
#define TQ_DISPATCH(q, port) ((dispatch_fn)SLOT(g_tq, 0x80))(g_tq, (q), (port), 0)

// Records each provider op; Cancel completes with E_ABORT the way a cancelable provider must.
static const char kProviderIdentity[] = "fixture_provider";

static HRESULT recording_provider(uint32_t op, const void* raw)
{
    const XAsyncProviderData* data = (const XAsyncProviderData*)raw;
    trace(0x10u + op);
    switch (op)
    {
    case 0: // Begin
        return ((schedule_fn)SLOT(g_tq, 0x48))(g_tq, data->async, 0);
    case 1: // DoWork
        ((complete_fn)SLOT(g_tq, 0x50))(g_tq, data->async, 0, data->context ? 4 : 0);
        return 0;
    case 2: // GetResult
        if (data->buffer_size < 4)
        {
            return E_INVALIDARG_;
        }
        *(uint32_t*)data->buffer = 0xC0FFEEu;
        return 0;
    case 3: // Cancel
        ((complete_fn)SLOT(g_tq, 0x50))(g_tq, data->async, E_ABORT_, 0);
        return 0;
    default:
        return 0;
    }
}

static void recording_completion(XAsyncBlock* block)
{
    (void)block;
    trace(0x20u);
}

// Waits on its own call from inside the completion callback, then frees the block (poisoned here), the way GTA 6's
// XAsyncRun wrapper releases its op. A block with a context consumes its payload first.
static volatile HRESULT g_self_wait_status = 1;

static void self_wait_completion(XAsyncBlock* block)
{
    uint32_t value = 0;
    if (block->context &&
        ((get_result_fn)SLOT(g_tq, 0x58))(g_tq, block, kProviderIdentity, sizeof(value), &value, 0) != 0)
    {
        g_self_wait_status = 2;
        return;
    }
    g_self_wait_status = ((get_status_fn)SLOT(g_tq, 0x18))(g_tq, block, 1 /*wait*/);
    memset(block, 0xCD, sizeof(*block));
}

// Waits on its own call before fetching its payload: the call is still registered then, so the wait must not
// block on this very callback.
static volatile HRESULT g_wait_then_fetch_status = 1;

static void wait_then_fetch_completion(XAsyncBlock* block)
{
    uint32_t value = 0;
    const HRESULT status = ((get_status_fn)SLOT(g_tq, 0x18))(g_tq, block, 1 /*wait*/);
    if (status != 0 ||
        ((get_result_fn)SLOT(g_tq, 0x58))(g_tq, block, kProviderIdentity, sizeof(value), &value, 0) != 0 ||
        value != 0xC0FFEEu)
    {
        g_wait_then_fetch_status = status != 0 ? status : 2;
        return;
    }
    g_wait_then_fetch_status = 0;
    memset(block, 0xCD, sizeof(*block));
}

static void reuse_completion(XAsyncBlock* block)
{
    (void)block;
    trace(0x30u);
}

static int block_poisoned(const XAsyncBlock* block)
{
    const uint8_t* bytes = (const uint8_t*)block;
    for (size_t i = 0; i < sizeof(*block); ++i)
    {
        if (bytes[i] != 0xCD)
        {
            return 0;
        }
    }
    return 1;
}

static uint32_t test_xasync_rules(void)
{
    if (QueryApiImpl(&kTaskQueueProvider, &kTaskQueueProvider, &g_tq) != 0 || !g_tq)
    {
        return 0x01;
    }
    void* q = 0;
    if (((create_queue_fn)SLOT(g_tq, 0x60))(g_tq, 0, 0, &q) != 0)
    {
        return 0x02;
    }

    // Termination of manual ports: nothing runs inline. Pending (and delayed) callbacks are dispatched as
    // canceled, the termination callback comes last on the completion port, then Dispatch returns false.
    g_trace_len = 0;
    if (TQ_SUBMIT(q, 0, 1) != 0 || TQ_SUBMIT(q, 1, 2) != 0 ||
        ((submit_delayed_fn)SLOT(g_tq, 0x98))(g_tq, q, 0, 60000, (void*)3, tq_record) != 0)
    {
        return 0x03;
    }
    if (((terminate_fn)SLOT(g_tq, 0xB0))(g_tq, q, 0, (void*)0x99, tq_terminated) != 0 || g_trace_len != 0)
    {
        return 0x04;
    }
    if (TQ_SUBMIT(q, 0, 4) != E_ABORT_)
    {
        return 0x05;
    }
    if (TQ_DISPATCH(q, 1) != 1 || !TQ_DISPATCH(q, 0) || !TQ_DISPATCH(q, 0))
    {
        return 0x06;
    }
    // Termination callback queued behind the canceled completion callback.
    if (!TQ_DISPATCH(q, 1) || TQ_DISPATCH(q, 1) || TQ_DISPATCH(q, 0))
    {
        return 0x07;
    }
    {
        const uint32_t expected[] = {0x102, 0x101, 0x103, 0x99};
        if (!trace_is(expected, 4))
        {
            return 0x08;
        }
    }
    ((close_queue_fn)SLOT(g_tq, 0x88))(g_tq, q);

    // Terminating a composite queue leaves the queue that owns the ports usable (XTaskQueue.h).
    void* base = 0;
    void* port = 0;
    void* composite = 0;
    if (((create_queue_fn)SLOT(g_tq, 0x60))(g_tq, 0, 0, &base) != 0 ||
        ((get_port_fn)SLOT(g_tq, 0x70))(g_tq, base, 0, &port) != 0 ||
        ((create_composite_fn)SLOT(g_tq, 0x68))(g_tq, port, port, &composite) != 0)
    {
        return 0x09;
    }
    g_trace_len = 0;
    if (TQ_SUBMIT(composite, 1, 5) != 0 ||
        ((terminate_fn)SLOT(g_tq, 0xB0))(g_tq, composite, 0, (void*)0x98, tq_terminated) != 0 ||
        TQ_SUBMIT(base, 0, 6) != 0 || TQ_SUBMIT(composite, 0, 7) != E_ABORT_)
    {
        return 0x0A;
    }
    // Closing the composite before its queued callbacks ran must not drop them.
    ((close_queue_fn)SLOT(g_tq, 0x88))(g_tq, composite);
    while (TQ_DISPATCH(base, 0))
    {
    }
    {
        // The composite's termination callback queues behind the base queue's callback on the shared port.
        const uint32_t expected[] = {0x105, 0x006, 0x98};
        if (!trace_is(expected, 3))
        {
            return 0x0B;
        }
    }

    // Monitors see every submission, with the port.
    uint64_t token = 0;
    g_monitor_hits = 0;
    if (((register_monitor_fn)SLOT(g_tq, 0xB8))(g_tq, base, (void*)0x77, tq_monitor, &token) != 0 ||
        TQ_SUBMIT(base, 1, 8) != 0 || g_monitor_hits != 0x11)
    {
        return 0x0C;
    }
    ((unregister_monitor_fn)SLOT(g_tq, 0xC0))(g_tq, base, token);
    if (TQ_SUBMIT(base, 1, 9) != 0 || g_monitor_hits != 0x11 || !TQ_DISPATCH(base, 1) || !TQ_DISPATCH(base, 1))
    {
        return 0x0D;
    }

    // Provider op order with a payload: Begin, DoWork, GetResult, Cleanup; identity and buffer checks first.
    XAsyncBlock b;
    memset(&b, 0, sizeof(b));
    b.queue = base;
    b.callback = recording_completion;
    g_trace_len = 0;
    if (((begin_fn)SLOT(g_tq, 0x38))(g_tq, &b, (void*)1, kProviderIdentity, "p", recording_provider) != 0 ||
        !TQ_DISPATCH(base, 0) || !TQ_DISPATCH(base, 1))
    {
        return 0x0E;
    }
    size_t size = 0;
    uint32_t value = 0;
    size_t used = 0;
    if (((get_result_size_fn)SLOT(g_tq, 0x20))(g_tq, &b, &size) != 0 || size != 4 ||
        ((get_result_fn)SLOT(g_tq, 0x58))(g_tq, &b, 0, sizeof(value), &value, &used) != E_INVALIDARG_ ||
        ((get_result_fn)SLOT(g_tq, 0x58))(g_tq, &b, kProviderIdentity, 2, &value, &used) != E_NOT_SUFFICIENT_BUFFER_ ||
        ((get_result_fn)SLOT(g_tq, 0x58))(g_tq, &b, kProviderIdentity, sizeof(value), &value, &used) != 0 ||
        value != 0xC0FFEEu || used != 4)
    {
        return 0x0F;
    }
    {
        const uint32_t expected[] = {0x10, 0x11, 0x20, 0x12, 0x14};
        if (!trace_is(expected, 5))
        {
            return 0x10;
        }
    }

    // A call without payload: cleanup at completion, and XAsyncGetResult answers E_NOT_SUPPORTED.
    memset(&b, 0, sizeof(b));
    b.queue = base;
    g_trace_len = 0;
    if (((begin_fn)SLOT(g_tq, 0x38))(g_tq, &b, 0, kProviderIdentity, "p", recording_provider) != 0 ||
        !TQ_DISPATCH(base, 0) || ((get_status_fn)SLOT(g_tq, 0x18))(g_tq, &b, 0) != 0 ||
        ((get_result_fn)SLOT(g_tq, 0x58))(g_tq, &b, kProviderIdentity, 0, 0, 0) != E_NOT_SUPPORTED_)
    {
        return 0x11;
    }
    {
        const uint32_t expected[] = {0x10, 0x11, 0x14};
        if (!trace_is(expected, 3))
        {
            return 0x12;
        }
    }

    // XAsyncCancel only asks the provider. A cancelable one completes with E_ABORT; the completion callback
    // still goes through the completion port.
    memset(&b, 0, sizeof(b));
    b.queue = base;
    b.callback = recording_completion;
    g_trace_len = 0;
    if (((begin_fn)SLOT(g_tq, 0x38))(g_tq, &b, 0, kProviderIdentity, "p", recording_provider) != 0)
    {
        return 0x13;
    }
    ((cancel_fn)SLOT(g_tq, 0x28))(g_tq, &b);
    if (((get_status_fn)SLOT(g_tq, 0x18))(g_tq, &b, 0) != E_ABORT_ || g_trace_len != 3 || !TQ_DISPATCH(base, 1))
    {
        return 0x14;
    }
    // The scheduled DoWork still runs (and sees the call already completed).
    if (!TQ_DISPATCH(base, 0) ||
        ((get_result_fn)SLOT(g_tq, 0x58))(g_tq, &b, kProviderIdentity, 4, &value, 0) != E_ABORT_)
    {
        return 0x15;
    }
    {
        const uint32_t expected[] = {0x10, 0x13, 0x14, 0x20};
        if (!trace_is(expected, 4))
        {
            return 0x16;
        }
    }

    // XAsyncRun cannot be canceled: the call stays pending and completes normally.
    memset(&b, 0, sizeof(b));
    b.queue = base;
    g_work_ran = 0;
    if (((run_fn)SLOT(g_tq, 0x30))(g_tq, &b, async_work) != 0)
    {
        return 0x17;
    }
    ((cancel_fn)SLOT(g_tq, 0x28))(g_tq, &b);
    if (((get_status_fn)SLOT(g_tq, 0x18))(g_tq, &b, 0) != E_PENDING_ || !TQ_DISPATCH(base, 0) ||
        ((get_status_fn)SLOT(g_tq, 0x18))(g_tq, &b, 0) != 0 || g_work_ran != 1)
    {
        return 0x18;
    }

    // Once a call has nothing left to fetch, XAsyncGetStatus(wait) from its own completion callback answers at
    // once, and the runtime does not write the block after the callback returned.
    memset(&b, 0, sizeof(b));
    b.queue = base;
    b.callback = self_wait_completion;
    g_self_wait_status = 1;
    if (((run_fn)SLOT(g_tq, 0x30))(g_tq, &b, async_work) != 0 || !TQ_DISPATCH(base, 0) || !TQ_DISPATCH(base, 1) ||
        g_self_wait_status != 0 || !block_poisoned(&b))
    {
        return 0x21;
    }
    memset(&b, 0, sizeof(b));
    b.queue = base;
    b.context = (void*)1;
    b.callback = self_wait_completion;
    g_self_wait_status = 1;
    if (((begin_fn)SLOT(g_tq, 0x38))(g_tq, &b, (void*)1, kProviderIdentity, "p", recording_provider) != 0 ||
        !TQ_DISPATCH(base, 0) || !TQ_DISPATCH(base, 1) || g_self_wait_status != 0 || !block_poisoned(&b))
    {
        return 0x22;
    }
    memset(&b, 0, sizeof(b));
    b.queue = base;
    b.context = (void*)1;
    b.callback = wait_then_fetch_completion;
    g_wait_then_fetch_status = 1;
    if (((begin_fn)SLOT(g_tq, 0x38))(g_tq, &b, (void*)1, kProviderIdentity, "p", recording_provider) != 0 ||
        !TQ_DISPATCH(base, 0) || !TQ_DISPATCH(base, 1) || g_wait_then_fetch_status != 0 || !block_poisoned(&b))
    {
        return 0x23;
    }

    // A call without payload leaves the block to the title as soon as it reports its final status. The title may
    // reuse it before the completion callback was dispatched; that callback is still the one the call began with.
    memset(&b, 0, sizeof(b));
    b.queue = base;
    b.callback = recording_completion;
    g_trace_len = 0;
    if (((run_fn)SLOT(g_tq, 0x30))(g_tq, &b, async_work) != 0 || !TQ_DISPATCH(base, 0) ||
        ((get_status_fn)SLOT(g_tq, 0x18))(g_tq, &b, 0) != 0)
    {
        return 0x24;
    }
    memset(&b, 0, sizeof(b));
    b.queue = base;
    b.callback = reuse_completion;
    if (((run_fn)SLOT(g_tq, 0x30))(g_tq, &b, async_work) != 0 || !TQ_DISPATCH(base, 1) || !TQ_DISPATCH(base, 0) ||
        !TQ_DISPATCH(base, 1) || TQ_DISPATCH(base, 1))
    {
        return 0x25;
    }
    {
        const uint32_t expected[] = {0x20, 0x30};
        if (!trace_is(expected, 2))
        {
            return 0x26;
        }
    }
    ((close_queue_fn)SLOT(g_tq, 0x88))(g_tq, base);

    // Closing the last handle of a thread-pool queue still runs its queued callbacks, not canceled.
    void* pool = 0;
    if (((create_queue_fn)SLOT(g_tq, 0x60))(g_tq, 1, 1, &pool) != 0)
    {
        return 0x19;
    }
    g_trace_len = 0;
    if (((submit_delayed_fn)SLOT(g_tq, 0x98))(g_tq, pool, 0, 20, (void*)0xA, tq_record) != 0)
    {
        return 0x1A;
    }
    ((close_queue_fn)SLOT(g_tq, 0x88))(g_tq, pool);
    if (!spin_until(&g_trace_len, 1) || g_trace[0] != 0xA)
    {
        return 0x1B;
    }

    // Thread-pool termination with wait: returns after the termination callback.
    if (((create_queue_fn)SLOT(g_tq, 0x60))(g_tq, 1, 1, &pool) != 0)
    {
        return 0x1C;
    }
    g_trace_len = 0;
    if (((submit_delayed_fn)SLOT(g_tq, 0x98))(g_tq, pool, 1, 60000, (void*)0xB, tq_record) != 0 ||
        ((terminate_fn)SLOT(g_tq, 0xB0))(g_tq, pool, 1, (void*)0x97, tq_terminated) != 0)
    {
        return 0x1D;
    }
    {
        const uint32_t expected[] = {0x10B, 0x97};
        if (!trace_is(expected, 2))
        {
            return 0x1E;
        }
    }
    ((close_queue_fn)SLOT(g_tq, 0x88))(g_tq, pool);

    // With the process queue cleared, a null queue is E_NO_TASK_QUEUE.
    void* saved = 0;
    if (!((get_process_queue_fn)SLOT(g_tq, 0xC8))(g_tq, &saved) || !saved)
    {
        return 0x1F;
    }
    ((set_process_queue_fn)SLOT(g_tq, 0xD0))(g_tq, 0);
    memset(&b, 0, sizeof(b));
    void* none = (void*)1;
    if (((run_fn)SLOT(g_tq, 0x30))(g_tq, &b, async_work) != E_NO_TASK_QUEUE_ ||
        ((get_process_queue_fn)SLOT(g_tq, 0xC8))(g_tq, &none) || none != 0)
    {
        return 0x20;
    }
    ((set_process_queue_fn)SLOT(g_tq, 0xD0))(g_tq, saved);
    ((close_queue_fn)SLOT(g_tq, 0x88))(g_tq, saved);
    return 0;
}

typedef HRESULT (*gs_init_fn)(void* self, void* user, const char* scid, _Bool sync_on_demand, void** provider);
typedef HRESULT (*gs_create_container_fn)(void* self, void* provider, const char* name, void** container);
typedef HRESULT (*gs_create_update_fn)(void* self, void* container, const char* display_name, void** update);
typedef HRESULT (*gs_blob_write_fn)(void* self, void* update, const char* name, const uint8_t* data, size_t size);
typedef HRESULT (*gs_submit_fn)(void* self, void* update);
typedef void (*gs_close_fn)(void* self, void* handle);
typedef HRESULT (*gs_read_fn)(void* self, void* container, const char** names, uint32_t* count, size_t size,
                              XGameSaveBlob* out);
typedef HRESULT (*gs_submit_async_fn)(void* self, void* update, XAsyncBlock* block);
typedef HRESULT (*gs_submit_result_fn)(void* self, XAsyncBlock* block);
typedef HRESULT (*user_find_by_local_id_fn)(void* self, uint64_t local_id, void** user);
typedef HRESULT (*user_find_by_id_fn)(void* self, uint64_t xuid, void** user);
typedef HRESULT (*user_get_gamertag_fn)(void* self, void* user, uint32_t component, size_t size, char* buffer,
                                        size_t* used);
typedef HRESULT (*system_string_fn)(void* self, size_t size, char* buffer, size_t* used);

#define GS_E_INVALID_CONTAINER_NAME ((HRESULT)0x80830001)
#define GS_E_UPDATE_TOO_BIG ((HRESULT)0x80830005)
#define XU_E_INVALIDARG ((HRESULT)0x80070057)
#define XU_E_NOT_FOUND ((HRESULT)0x80070490)              // HRESULT_FROM_WIN32(ERROR_NOT_FOUND)
#define XU_E_GAMEUSER_USER_NOT_FOUND ((HRESULT)0x89245104)
#define XU_E_INSUFFICIENT_BUFFER ((HRESULT)0x8007007A)

static const GUID kSystemProvider = {0xe349bd1a, 0xfc20, 0x4e40, {0xb9, 0x9c, 0x41, 0x78, 0xcc, 0x6b, 0x40, 0x9f}};
static const GUID kSystemIid = {0x6fd71f09, 0x7513, 0x49f0, {0x89, 0xbc, 0xbf, 0xaf, 0x5d, 0xf6, 0xf8, 0x52}};

// XUserFindUserByLocalId with the local user's id (1); XGameSave needs a real user handle.
static void* local_user_handle(void)
{
    void* users = 0;
    void* user = 0;
    if (QueryApiImpl(&kUserProvider, &kUserProvider, &users) != 0 ||
        ((user_find_by_local_id_fn)SLOT(users, 0x50))(users, 1, &user) != 0)
    {
        return 0;
    }
    return user;
}

// GTA 6's autosave: a new container named "GA<slot>_<n>", an update whose display name is the container name,
// two blobs with spaces in their names, submitted async on the process queue; the completion callback reads the
// result itself.
static void* g_gs;
static volatile HRESULT g_autosave_result = 1;
static volatile uint32_t g_autosave_done;

static void autosave_completion(XAsyncBlock* block)
{
    g_autosave_result = ((gs_submit_result_fn)SLOT(g_gs, 0xE8))(g_gs, block);
    g_autosave_done = 1;
}

static uint32_t test_autosave_sequence(void* gs, void* provider)
{
    void* tq = 0;
    void* container = 0;
    void* update = 0;
    static uint8_t header[296];
    static uint8_t data[300000];
    header[0] = 6;
    data[sizeof(data) - 1] = 0x5A;
    g_gs = gs;
    XAsyncBlock submit;
    memset(&submit, 0, sizeof(submit));
    submit.callback = autosave_completion;
    if (QueryApiImpl(&kTaskQueueProvider, &kTaskQueueProvider, &tq) != 0 ||
        ((gs_create_container_fn)SLOT(gs, 0x80))(gs, provider, "GA002_0", &container) != 0 ||
        ((gs_create_update_fn)SLOT(gs, 0xB8))(gs, container, "GA002_0", &update) != 0 ||
        ((gs_blob_write_fn)SLOT(gs, 0xC8))(gs, update, "Save Game Header", header, sizeof(header)) != 0 ||
        ((gs_blob_write_fn)SLOT(gs, 0xC8))(gs, update, "Save Game Data", data, sizeof(data)) != 0 ||
        ((gs_submit_async_fn)SLOT(gs, 0xE0))(gs, update, &submit) != 0)
    {
        return 0x29;
    }
    // The callback may still be running when XAsyncGetStatus(wait) returns.
    if (((get_status_fn)SLOT(tq, 0x18))(tq, &submit, 1 /*wait*/) != 0 || !spin_until(&g_autosave_done, 1) ||
        g_autosave_result != 0)
    {
        return 0x2A;
    }
    ((gs_close_fn)SLOT(gs, 0xC0))(gs, update);
    static uint8_t buffer[sizeof(data) + 1024];
    uint32_t count = 0;
    if (((gs_read_fn)SLOT(gs, 0xA0))(gs, container, 0, &count, sizeof(buffer), (XGameSaveBlob*)buffer) != 0 ||
        count != 2)
    {
        return 0x2B;
    }
    // Blobs come back in name order: "Save Game Data", then "Save Game Header".
    const XGameSaveBlob* blobs = (const XGameSaveBlob*)buffer;
    if (blobs[0].info.size != sizeof(data) || blobs[0].data[sizeof(data) - 1] != 0x5A ||
        blobs[1].info.size != sizeof(header) || blobs[1].data[0] != 6)
    {
        return 0x2C;
    }
    ((gs_close_fn)SLOT(gs, 0x88))(gs, container);
    return 0;
}

static uint32_t test_gamesave(void)
{
    void* gs = 0;
    if (QueryApiImpl(&kGameSaveProvider, &kGameSaveIid2026, &gs) != 0 || !gs)
    {
        return 0x20;
    }
    void* provider = (void*)1;
    void* container = 0;
    void* update = 0;
    const char* scid = "00000000-0000-0000-0000-000079529870";
    // A user handle is required, and the out handle is nulled on failure.
    if (((gs_init_fn)SLOT(gs, 0x18))(gs, 0, scid, 0, &provider) != XU_E_INVALIDARG || provider != 0)
    {
        return 0x25;
    }
    if (((gs_init_fn)SLOT(gs, 0x18))(gs, local_user_handle(), scid, 0, &provider) != 0)
    {
        return 0x21;
    }
    // xgamesavecreatecontainer.md name rules: no spaces, no empty file name, no trailing '.', no "..".
    static const char* const bad_names[] = {"profile/slot 1", "profile/", "slot.", "a..b", "-dir/x"};
    for (uint32_t i = 0; i < sizeof(bad_names) / sizeof(bad_names[0]); ++i)
    {
        container = (void*)1;
        if (((gs_create_container_fn)SLOT(gs, 0x80))(gs, provider, bad_names[i], &container) !=
                GS_E_INVALID_CONTAINER_NAME ||
            container != 0)
        {
            return 0x26;
        }
    }
    if (((gs_create_container_fn)SLOT(gs, 0x80))(gs, provider, "profile/slot_1", &container) != 0 ||
        ((gs_create_update_fn)SLOT(gs, 0xB8))(gs, container, "Slot 1", &update) != 0)
    {
        return 0x21;
    }
    static const uint8_t payload[] = "ame game save payload";
    if (((gs_blob_write_fn)SLOT(gs, 0xC8))(gs, update, "progress.dat", payload, sizeof(payload)) != 0 ||
        ((gs_submit_fn)SLOT(gs, 0xD8))(gs, update) != 0)
    {
        return 0x22;
    }
    ((gs_close_fn)SLOT(gs, 0xC0))(gs, update);

    static uint8_t buffer[256];
    const char* names[1] = {"progress.dat"};
    uint32_t count = 1;
    if (((gs_read_fn)SLOT(gs, 0xA0))(gs, container, names, &count, sizeof(buffer), (XGameSaveBlob*)buffer) != 0 ||
        count != 1)
    {
        return 0x23;
    }
    const XGameSaveBlob* blob = (const XGameSaveBlob*)buffer;
    if (blob->info.size != sizeof(payload) || !bytes_equal(blob->data, payload, sizeof(payload)) ||
        !bytes_equal(blob->info.name, "progress.dat", 13))
    {
        return 0x24;
    }

    // xgamesavesubmitblobwrite.md: GS_MAX_BLOB_SIZE also caps the sum of one update's writes.
    const size_t big = 9u << 20;
    uint8_t* big_data = (uint8_t*)XMemAlloc(big, 0);
    if (!big_data || ((gs_create_update_fn)SLOT(gs, 0xB8))(gs, container, "Slot 1", &update) != 0 ||
        ((gs_blob_write_fn)SLOT(gs, 0xC8))(gs, update, "a.bin", big_data, big) != 0 ||
        ((gs_blob_write_fn)SLOT(gs, 0xC8))(gs, update, "b.bin", big_data, big) != 0 ||
        ((gs_submit_fn)SLOT(gs, 0xD8))(gs, update) != GS_E_UPDATE_TOO_BIG)
    {
        return 0x27;
    }
    ((gs_close_fn)SLOT(gs, 0xC0))(gs, update);
    XMemFree(big_data, 0);

    // A no-payload async result (XGameSaveSubmitUpdateResult) reports the call's status.
    void* tq = 0;
    XAsyncBlock submit;
    memset(&submit, 0, sizeof(submit));
    if (QueryApiImpl(&kTaskQueueProvider, &kTaskQueueProvider, &tq) != 0 ||
        ((gs_create_update_fn)SLOT(gs, 0xB8))(gs, container, "Slot 1", &update) != 0 ||
        ((gs_blob_write_fn)SLOT(gs, 0xC8))(gs, update, "async.dat", payload, 4) != 0 ||
        ((gs_submit_async_fn)SLOT(gs, 0xE0))(gs, update, &submit) != 0 ||
        ((get_status_fn)SLOT(tq, 0x18))(tq, &submit, 1 /*wait*/) != 0 ||
        ((gs_submit_result_fn)SLOT(gs, 0xE8))(gs, &submit) != 0)
    {
        return 0x28;
    }
    ((gs_close_fn)SLOT(gs, 0xC0))(gs, update);
    ((gs_close_fn)SLOT(gs, 0x88))(gs, container);
    const uint32_t rc = test_autosave_sequence(gs, provider);
    ((gs_close_fn)SLOT(gs, 0x30))(gs, provider);
    return rc;
}

// XPersistentLocalStorage.h
typedef struct
{
    uint64_t availableFreeBytes;
    uint64_t totalFreeBytes;
    uint64_t usedBytes;
    uint64_t totalBytes;
} XPersistentLocalStorageSpaceInfo;
typedef HRESULT (*pls_get_path_size_fn)(void* self, size_t* path_size);
typedef HRESULT (*pls_get_path_fn)(void* self, size_t path_size, char* path, size_t* path_used);
typedef HRESULT (*pls_get_space_info_fn)(void* self, XPersistentLocalStorageSpaceInfo* info);
typedef HRESULT (*pls_prompt_async_fn)(void* self, uint64_t requested_bytes, XAsyncBlock* block);
typedef HRESULT (*pls_prompt_result_fn)(void* self, XAsyncBlock* block);

static const GUID kPlsProvider = {0xf4faf4d4, 0x2d04, 0x4fce, {0xb3, 0xe0, 0x47, 0x4a, 0x71, 0x3a, 0x3e, 0x84}};
static const GUID kPlsIid = {0x41a4e10c, 0x5a7e, 0x41d9, {0x8c, 0x37, 0x37, 0xbd, 0xe6, 0x2a, 0x07, 0xd6}};

// test_pe_exec mounts the PLS volume at S:\ with 64 MiB and a 7-byte file in it.
static uint32_t test_pls(void)
{
    void* pls = 0;
    void* tq = 0;
    if (QueryApiImpl(&kPlsProvider, &kPlsIid, &pls) != 0 || !pls ||
        QueryApiImpl(&kTaskQueueProvider, &kTaskQueueProvider, &tq) != 0)
    {
        return 0x80;
    }
    size_t size = 0;
    size_t used = 0;
    char path[256];
    if (((pls_get_path_size_fn)SLOT(pls, 0x18))(pls, &size) != 0 || size != 4)
    {
        return 0x81;
    }
    if (((pls_get_path_fn)SLOT(pls, 0x20))(pls, sizeof(path), path, &used) != 0 || used != 4 ||
        !bytes_equal(path, "S:\\", 4))
    {
        return 0x82;
    }
    // xpersistentlocalstoragegetpath.md: a buffer shorter than the path is E_FAIL on Xbox.
    if (((pls_get_path_fn)SLOT(pls, 0x20))(pls, 3, path, &used) != (HRESULT)0x80004005)
    {
        return 0x83;
    }
    XPersistentLocalStorageSpaceInfo info;
    memset(&info, 0, sizeof(info));
    if (((pls_get_space_info_fn)SLOT(pls, 0x28))(pls, &info) != 0 || info.totalBytes != (64ull << 20) ||
        info.usedBytes != 7 || info.totalFreeBytes != info.totalBytes - 7 ||
        info.availableFreeBytes > info.totalFreeBytes || info.availableFreeBytes == 0)
    {
        return 0x84;
    }
    XAsyncBlock prompt;
    memset(&prompt, 0, sizeof(prompt));
    if (((pls_prompt_async_fn)SLOT(pls, 0x30))(pls, 1u << 20, &prompt) != 0 ||
        ((get_status_fn)SLOT(tq, 0x18))(tq, &prompt, 1 /*wait*/) != 0 ||
        ((pls_prompt_result_fn)SLOT(pls, 0x38))(pls, &prompt) != 0)
    {
        return 0x85;
    }
    return 0;
}

// Documented XUser / XSystem / QueryApiImpl error paths (xuserfinduserbylocalid.md, xusergetgamertag.md,
// xuseraddresult.md, xsystemgetconsoleid.md, xsystemgetxboxlivesandboxid.md).
static uint32_t test_xuser_errors(void)
{
    void* users = 0;
    void* user = local_user_handle();
    void* found = (void*)1;
    if (QueryApiImpl(&kUserProvider, &kUserProvider, &users) != 0 || !user)
    {
        return 0x30;
    }
    if (((user_find_by_local_id_fn)SLOT(users, 0x50))(users, 2, &found) != XU_E_NOT_FOUND ||
        ((user_find_by_id_fn)SLOT(users, 0x60))(users, 0x1234, &found) != XU_E_GAMEUSER_USER_NOT_FOUND)
    {
        return 0x31;
    }
    char tag[32];
    size_t used = 0;
    if (((user_get_gamertag_fn)SLOT(users, 0x78))(users, user, 4, sizeof(tag), tag, &used) != XU_E_INVALIDARG ||
        ((user_get_gamertag_fn)SLOT(users, 0x78))(users, user, 0 /*Classic*/, 3, tag, &used) !=
            XU_E_INSUFFICIENT_BUFFER ||
        ((user_get_gamertag_fn)SLOT(users, 0x78))(users, user, 2 /*ModernSuffix*/, sizeof(tag), tag, &used) != 0 ||
        used != 1 || tag[0] != 0)
    {
        return 0x32;
    }
    XAsyncBlock add;
    memset(&add, 0, sizeof(add));
    if (((user_add_async_fn)SLOT(users, 0x38))(users, 0x3 /*AddDefaultUserSilently | AllowGuests*/, &add) !=
        XU_E_INVALIDARG)
    {
        return 0x33;
    }

    void* sys = 0;
    char id[64];
    if (QueryApiImpl(&kSystemProvider, &kSystemIid, &sys) != 0 ||
        ((system_string_fn)SLOT(sys, 0x18))(sys, 38, id, &used) != XU_E_INSUFFICIENT_BUFFER ||
        ((system_string_fn)SLOT(sys, 0x18))(sys, 39, id, &used) != 0 || used != 39 ||
        !bytes_equal(id, "00000000.00000000.00000000.00000000.00", 39) ||
        // The sandbox buffer must hold XSystemXboxLiveSandboxIdMaxBytes even though "RETAIL" is shorter.
        ((system_string_fn)SLOT(sys, 0x20))(sys, 7, id, &used) != XU_E_INSUFFICIENT_BUFFER ||
        ((system_string_fn)SLOT(sys, 0x20))(sys, 16, id, &used) != 0 || !bytes_equal(id, "RETAIL", 7))
    {
        return 0x34;
    }

    static const GUID kUnknown = {0x12345678, 0x1234, 0x1234, {1, 2, 3, 4, 5, 6, 7, 8}};
    void* none = (void*)1;
    if (QueryApiImpl(&kUnknown, &kUnknown, &none) >= 0 || none != 0)
    {
        return 0x35;
    }
    return 0;
}

typedef HRESULT (*ds_open_fn)(void* self, const uint16_t* path, const GUID* riid, void** out);
typedef HRESULT (*ds_create_queue_fn)(void* self, const DSTORAGE_QUEUE_DESC* desc, const GUID* riid, void** out);
typedef HRESULT (*ds_create_status_fn)(void* self, uint32_t capacity, const char* name, const GUID* riid, void** out);
typedef void (*ds_enqueue_fn)(void* self, const DSTORAGE_REQUEST* request);
typedef void (*ds_enqueue_status_fn)(void* self, void* status, uint32_t index);
typedef void (*ds_submit_fn)(void* self);
typedef _Bool (*ds_is_complete_fn)(void* self, uint32_t index);
typedef HRESULT (*ds_get_hr_fn)(void* self, uint32_t index);
typedef uint32_t (*release_fn)(void* self);

typedef HRESULT (*ds_set_staging_fn)(void* self, uint32_t size);

// DSTORAGE_QUEUE_INFO and DSTORAGE_ERROR_RECORD up to the FirstFailure union, which is only checked by size.
typedef struct
{
    DSTORAGE_QUEUE_DESC desc;
    uint16_t empty_slot_count;
    uint16_t request_count_until_auto_submit;
} DSTORAGE_QUEUE_INFO;

typedef struct
{
    uint32_t failure_count;
    uint32_t pad;
    HRESULT first_hresult;
    int32_t first_command_type;
    uint8_t first_failure_data[640];
} DSTORAGE_ERROR_RECORD;

typedef void (*ds_query_fn)(void* self, DSTORAGE_QUEUE_INFO* info);
typedef void (*ds_retrieve_error_fn)(void* self, DSTORAGE_ERROR_RECORD* record);

static const GUID kIidDStorageQueueX = {0xa3f6649a, 0x8c2c, 0x4b3a, {0x8b, 0x6e, 0x10, 0x18, 0x6a, 0x04, 0xb9, 0xbc}};

// Documented DirectStorage error paths: queue creation checks, staging-buffer rules, status entries reporting
// the first failure since the previous entry, and the error record being consumed by RetrieveErrorRecord.
static uint32_t test_dstorage_errors(void* factory, void* file)
{
    void* queue = (void*)1;
    DSTORAGE_QUEUE_DESC mem_normal = {1 /*MEMORY*/, 128, 0 /*NORMAL*/, "mem"};
    DSTORAGE_QUEUE_DESC too_small = {0 /*FILE*/, 64, 0, "small"};
    if (((ds_create_queue_fn)SLOT(factory, 0x18))(factory, &mem_normal, &kIidDStorageQueueX, &queue) !=
            (HRESULT)0x89240024 || queue != 0 ||
        ((ds_create_queue_fn)SLOT(factory, 0x18))(factory, &too_small, &kIidDStorageQueueX, &queue) !=
            (HRESULT)0x89240003)
    {
        return 0x36; // E_DSTORAGE_INVALID_MEMORY_QUEUE_PRIORITY, E_DSTORAGE_INVALID_QUEUE_CAPACITY
    }
    DSTORAGE_QUEUE_DESC desc = {0 /*FILE*/, 128, 1 /*HIGH*/, "errors"};
    if (((ds_create_queue_fn)SLOT(factory, 0x18))(factory, &desc, &kIidDStorageFactoryX, &queue) !=
        (HRESULT)0x80004002)
    {
        return 0x37; // E_NOINTERFACE for a non-queue riid
    }
    void* status = 0;
    if (((ds_create_queue_fn)SLOT(factory, 0x18))(factory, &desc, &kIidDStorageQueueX, &queue) != 0 ||
        ((ds_create_status_fn)SLOT(factory, 0x28))(factory, 2, "errors", 0, &status) != 0)
    {
        return 0x38;
    }
    DSTORAGE_QUEUE_INFO info;
    memset(&info, 0, sizeof(info));
    ((ds_query_fn)SLOT(queue, 0x58))(queue, &info);
    if (info.desc.capacity != 128 || info.empty_slot_count != 127 || info.request_count_until_auto_submit != 64)
    {
        return 0x38; // an empty queue reports capacity - 1 empty slots
    }
    if (((ds_set_staging_fn)SLOT(factory, 0x40))(factory, 12345) != (HRESULT)0x89240020 ||
        ((ds_set_staging_fn)SLOT(factory, 0x40))(factory, 16u << 20) != (HRESULT)0x8924001F)
    {
        return 0x39; // E_DSTORAGE_INVALID_STAGING_BUFFER_SIZE, E_DSTORAGE_STAGING_BUFFER_LOCKED
    }

    uint8_t dest[8];
    DSTORAGE_REQUEST past_eof;
    memset(&past_eof, 0, sizeof(past_eof));
    past_eof.destination = dest;
    past_eof.destination_size = sizeof(dest);
    past_eof.file = file;
    past_eof.file_offset = 60; // the file is 64 bytes
    past_eof.source_size = sizeof(dest);
    DSTORAGE_REQUEST ok = past_eof;
    ok.file_offset = 0;
    ((ds_enqueue_fn)SLOT(queue, 0x18))(queue, &past_eof);
    ((ds_enqueue_status_fn)SLOT(queue, 0x20))(queue, status, 0);
    ((ds_enqueue_fn)SLOT(queue, 0x18))(queue, &ok);
    ((ds_enqueue_status_fn)SLOT(queue, 0x20))(queue, status, 1);
    ((ds_submit_fn)SLOT(queue, 0x30))(queue);
    if (((ds_get_hr_fn)SLOT(status, 0x20))(status, 0) != (HRESULT)0x89240007 ||
        ((ds_get_hr_fn)SLOT(status, 0x20))(status, 1) != 0 ||
        ((ds_get_hr_fn)SLOT(status, 0x20))(status, 5) != (HRESULT)0x89240015)
    {
        return 0x3A; // E_DSTORAGE_END_OF_FILE only for the first entry; E_DSTORAGE_INDEX_BOUND
    }
    DSTORAGE_ERROR_RECORD record;
    memset(&record, 0xCC, sizeof(record));
    ((ds_retrieve_error_fn)SLOT(queue, 0x50))(queue, &record);
    if (record.failure_count != 1 || record.first_hresult != (HRESULT)0x89240007 || record.first_command_type != 0)
    {
        return 0x3B;
    }
    ((ds_retrieve_error_fn)SLOT(queue, 0x50))(queue, &record);
    if (record.failure_count != 0 || record.first_command_type != -1)
    {
        return 0x3B; // already retrieved: DSTORAGE_COMMAND_TYPE_NONE
    }
    ((release_fn)SLOT(status, 0x10))(status);
    ((release_fn)SLOT(queue, 0x10))(queue);
    return 0;
}

// Reads 8 bytes at offset 4 of G:\dstorage_test.bin into memory, and 16 bytes into a physical page whose
// contents are then checked through `phys_view`.
static uint32_t test_dstorage(uint64_t* phys_pages, const volatile uint8_t* phys_view)
{
    void* factory = 0;
    if (DStorageGetFactory(&kIidDStorageFactoryX, &factory) != 0 || !factory)
    {
        return 0x30;
    }
    static const uint16_t path[] = {'G', ':', '\\', 'd', 's', 't', 'o', 'r', 'a', 'g', 'e', '_',
                                    't', 'e', 's', 't', '.', 'b', 'i', 'n', 0};
    void* file = 0;
    void* queue = 0;
    void* status = 0;
    DSTORAGE_QUEUE_DESC desc = {0 /*FILE*/, 128, 0, "test queue"};
    if (((ds_open_fn)SLOT(factory, 0x20))(factory, path, 0, &file) != 0 ||
        ((ds_create_queue_fn)SLOT(factory, 0x18))(factory, &desc, 0, &queue) != 0 ||
        ((ds_create_status_fn)SLOT(factory, 0x28))(factory, 1, "status", 0, &status) != 0)
    {
        return 0x31;
    }
    uint8_t dest[8];
    memset(dest, 0, sizeof(dest));
    DSTORAGE_REQUEST req;
    memset(&req, 0, sizeof(req));
    req.destination = dest;
    req.destination_size = sizeof(dest);
    req.file = file;
    req.file_offset = 4;
    req.source_size = sizeof(dest);
    ((ds_enqueue_fn)SLOT(queue, 0x18))(queue, &req);

    DSTORAGE_REQUEST phys;
    memset(&phys, 0, sizeof(phys));
    phys.options = 1ull << 21; // DestinationIsPhysicalPages
    phys.destination = phys_pages;
    phys.destination_page_offset = 0x100;
    phys.destination_size = 16;
    phys.file = file;
    phys.file_offset = 0;
    phys.source_size = 16;
    ((ds_enqueue_fn)SLOT(queue, 0x18))(queue, &phys);

    ((ds_enqueue_status_fn)SLOT(queue, 0x20))(queue, status, 0);
    ((ds_submit_fn)SLOT(queue, 0x30))(queue);
    if (!((ds_is_complete_fn)SLOT(status, 0x18))(status, 0) || ((ds_get_hr_fn)SLOT(status, 0x20))(status, 0) != 0)
    {
        return 0x32;
    }
    for (uint32_t i = 0; i < sizeof(dest); ++i)
    {
        if (dest[i] != (uint8_t)(4 + i))
        {
            return 0x33;
        }
    }
    for (uint32_t i = 0; i < 16; ++i)
    {
        if (phys_view[0x100 + i] != (uint8_t)i)
        {
            return 0x34;
        }
    }
    ((release_fn)SLOT(status, 0x10))(status);
    ((release_fn)SLOT(queue, 0x10))(queue);
    const uint32_t errors = test_dstorage_errors(factory, file);
    ((release_fn)SLOT(file, 0x10))(file);
    return errors;
}

// One physical page mapped at two virtual addresses: writes through one view show through the other.
static uint32_t test_physical_aliasing(void)
{
    volatile uint8_t* va1 = (volatile uint8_t*)XMemVirtualAlloc(0, PHYS_PAGE, MEM_RESERVE | MEM_64K_PAGES, 0, PAGE_READWRITE);
    volatile uint8_t* va2 = (volatile uint8_t*)XMemVirtualAlloc(0, PHYS_PAGE, MEM_RESERVE | MEM_64K_PAGES, 0, PAGE_READWRITE);
    if (!va1 || !va2 || va1 == va2 || ((uint64_t)va1 & (PHYS_PAGE - 1)) != 0)
    {
        return 0x40;
    }
    uint64_t pages[1] = {0};
    uint64_t count = 1;
    if (!XMemAllocatePhysicalPages(0, &count, pages) || count != 1 || pages[0] == 0 || (pages[0] & 0xF) != 0)
    {
        return 0x41;
    }
    if (XMemMapPhysicalPages((void*)va1, 1, pages) != (void*)va1 || XMemMapPhysicalPages((void*)va2, 1, pages) != (void*)va2)
    {
        return 0x42;
    }
    va1[0] = 0x5A;
    va1[PHYS_PAGE - 1] = 0xA5;
    if (va2[0] != 0x5A || va2[PHYS_PAGE - 1] != 0xA5)
    {
        return 0x43;
    }
    va2[0x80] = 0x33;
    if (va1[0x80] != 0x33)
    {
        return 0x44;
    }
    const uint32_t ds = test_dstorage(pages, va2);
    if (ds != 0)
    {
        return ds;
    }
    if (XMemMapPhysicalPages((void*)va1, 1, 0) != (void*)va1 || XMemMapPhysicalPages((void*)va2, 1, 0) != (void*)va2 ||
        !XMemFreePhysicalPages(1, pages))
    {
        return 0x45;
    }
    return 0;
}

typedef HRESULT (*gi_reading_fn)(void* self, uint32_t kind, void* device, void** reading);
typedef HRESULT (*gi_temporal_fn)(void* self, uint64_t timestamp, void* device, void** reading);
typedef HRESULT (*gi_step_reading_fn)(void* self, void* reference, uint32_t kind, void* device, void** reading);
typedef void (*gi_device_callback)(uint64_t token, void* context, void* device, uint64_t timestamp,
                                   uint32_t current_status, uint32_t previous_status);
typedef HRESULT (*gi_register_device_callback_fn)(void* self, void* device, uint32_t kind, uint32_t status_filter,
                                                  uint32_t enumeration, void* context, gi_device_callback callback,
                                                  uint64_t* token);
typedef uint8_t (*gi_unregister_fn)(void* self, uint64_t token, uint64_t timeout_us);
typedef uint64_t (*gi_timestamp_fn)(void* self);
typedef HRESULT (*gi_find_device_fn)(void* self, const void* id, void** device);
typedef uint32_t (*gi_u32_fn)(void* self);
typedef uint64_t (*gi_u64_u32_fn)(void* self, uint32_t kind);
typedef void (*gi_get_device_fn)(void* self, void** device);
typedef uint32_t (*gi_release_fn)(void* self);
typedef const uint8_t* (*gi_device_info_fn)(void* self);
typedef void (*gi_rumble_fn)(void* self, const float* params);

#define GI_KIND_GAMEPAD 0x00040000u
#define GI_KIND_KEYBOARD 0x00000010u
#define GI_DEVICE_CONNECTED 0x1u
#define GI_BLOCKING_ENUMERATION 2u

typedef struct
{
    uint32_t buttons;
    float left_trigger;
    float right_trigger;
    float left_thumbstick_x;
    float left_thumbstick_y;
    float right_thumbstick_x;
    float right_thumbstick_y;
} GameInputGamepadState;

static void* volatile g_gi_devices[4];
static volatile uint32_t g_gi_connects;
static volatile uint64_t g_gi_callback_token;

static void gi_on_device(uint64_t token, void* context, void* device, uint64_t timestamp, uint32_t current_status,
                         uint32_t previous_status)
{
    (void)timestamp;
    if (context != (void*)&g_gi_connects || (current_status & GI_DEVICE_CONNECTED) == 0 ||
        (previous_status & GI_DEVICE_CONNECTED) != 0)
    {
        return;
    }
    g_gi_callback_token = token;
    const uint32_t n = g_gi_connects;
    if (n < 4)
    {
        g_gi_devices[n] = device;
    }
    g_gi_connects = n + 1;
}

// Unregisters itself from inside its first invocation, which comes from blocking enumeration on the registering
// thread.
static void* g_gi_self;
static volatile uint32_t g_gi_self_calls;
static volatile uint32_t g_gi_self_unregistered;

static void gi_unregister_self(uint64_t token, void* context, void* device, uint64_t timestamp,
                               uint32_t current_status, uint32_t previous_status)
{
    (void)context;
    (void)device;
    (void)timestamp;
    (void)current_status;
    (void)previous_status;
    g_gi_self_calls = g_gi_self_calls + 1;
    g_gi_self_unregistered = ((gi_unregister_fn)SLOT(g_gi_self, 0x68))(g_gi_self, token, ~0ull);
}

// The host injects one gamepad (neutral reading, then A+X with the left stick half right and the right trigger at a
// quarter), and hot-plugs a second one once it sees the rumble request this sends.
static uint32_t test_gameinput_gamepad(void* gi)
{
    uint64_t token = 0;
    if (((gi_register_device_callback_fn)SLOT(gi, 0x48))(gi, 0, GI_KIND_GAMEPAD, GI_DEVICE_CONNECTED,
                                                         GI_BLOCKING_ENUMERATION, (void*)&g_gi_connects,
                                                         gi_on_device, &token) != 0 ||
        token == 0)
    {
        return 0x60;
    }
    // Blocking enumeration reports the connected pad before RegisterDeviceCallback returns.
    if (g_gi_connects != 1 || g_gi_callback_token != token || !g_gi_devices[0])
    {
        return 0x61;
    }
    void* pad = g_gi_devices[0];

    // GameInputDeviceInfo: infoSize @0, vendorId @4, deviceId @32, supportedInput @104.
    const uint8_t* info = ((gi_device_info_fn)SLOT(pad, 0x18))(pad);
    if (!info || *(const uint32_t*)info != 320 || (uint16_t)(info[4] | (info[5] << 8)) != 0x045E ||
        (*(const uint32_t*)(info + 104) & GI_KIND_GAMEPAD) == 0)
    {
        return 0x62;
    }
    if ((((gi_u32_fn)SLOT(pad, 0x20))(pad) & GI_DEVICE_CONNECTED) == 0)
    {
        return 0x63;
    }
    void* found = 0;
    if (((gi_find_device_fn)SLOT(gi, 0x80))(gi, info + 32 /*deviceId*/, &found) != 0 || found != pad)
    {
        return 0x64;
    }

    void* reading = 0;
    if (((gi_reading_fn)SLOT(gi, 0x20))(gi, GI_KIND_GAMEPAD, pad, &reading) != 0 || !reading)
    {
        return 0x65;
    }
    void* reading_device = 0;
    ((gi_get_device_fn)SLOT(reading, 0x30))(reading, &reading_device);
    if (((gi_u32_fn)SLOT(reading, 0x18))(reading) != GI_KIND_GAMEPAD || reading_device != pad)
    {
        return 0x66;
    }
    GameInputGamepadState state;
    memset(&state, 0xCC, sizeof(state));
    if (!((uint8_t(*)(void*, GameInputGamepadState*))SLOT(reading, 0xB0))(reading, &state) ||
        state.buttons != (0x4u /*A*/ | 0x10u /*X*/) || state.left_thumbstick_x != 0.5f ||
        state.right_trigger != 0.25f || state.left_thumbstick_y != 0.0f)
    {
        return 0x67;
    }

    // Walk the history: the neutral reading precedes it, and stepping forward again lands on it.
    void* previous = 0;
    if (((gi_step_reading_fn)SLOT(gi, 0x30))(gi, reading, GI_KIND_GAMEPAD, pad, &previous) != 0 || !previous)
    {
        return 0x68;
    }
    if (!((uint8_t(*)(void*, GameInputGamepadState*))SLOT(previous, 0xB0))(previous, &state) || state.buttons != 0)
    {
        return 0x69;
    }
    void* next = 0;
    if (((gi_step_reading_fn)SLOT(gi, 0x28))(gi, previous, GI_KIND_GAMEPAD, pad, &next) != 0 ||
        ((gi_u64_u32_fn)SLOT(next, 0x20))(next, GI_KIND_GAMEPAD) !=
            ((gi_u64_u32_fn)SLOT(reading, 0x20))(reading, GI_KIND_GAMEPAD))
    {
        return 0x6A;
    }
    void* none = (void*)1;
    if (((gi_step_reading_fn)SLOT(gi, 0x28))(gi, reading, GI_KIND_GAMEPAD, pad, &none) != (HRESULT)0x838A0003 ||
        none != 0)
    {
        return 0x6B;
    }
    if (((gi_reading_fn)SLOT(gi, 0x20))(gi, GI_KIND_KEYBOARD, 0, &none) != (HRESULT)0x838A0003)
    {
        return 0x6C;
    }
    ((gi_release_fn)SLOT(next, 0x10))(next);
    ((gi_release_fn)SLOT(previous, 0x10))(previous);
    if (((gi_release_fn)SLOT(reading, 0x10))(reading) != 0)
    {
        return 0x6D;
    }

    // Rumble goes to the host; the host answers by hot-plugging a second pad, reported on the callback thread.
    const float rumble[4] = {0.25f, 0.75f, 0.0f, 0.0f};
    ((gi_rumble_fn)SLOT(pad, 0x50))(pad, rumble);
    const uint64_t start = ((gi_timestamp_fn)SLOT(gi, 0x18))(gi);
    while (g_gi_connects < 2)
    {
        if (((gi_timestamp_fn)SLOT(gi, 0x18))(gi) - start > 5000000u)
        {
            return 0x6E;
        }
    }
    if (g_gi_devices[1] == pad || !g_gi_devices[1])
    {
        return 0x6F;
    }
    // Without a device filter the newest reading of any gamepad is returned: the second pad's neutral one.
    reading = 0;
    if (((gi_reading_fn)SLOT(gi, 0x20))(gi, GI_KIND_GAMEPAD, 0, &reading) != 0 || !reading)
    {
        return 0x70;
    }
    ((gi_get_device_fn)SLOT(reading, 0x30))(reading, &reading_device);
    ((gi_release_fn)SLOT(reading, 0x10))(reading);
    if (reading_device != g_gi_devices[1])
    {
        return 0x71;
    }
    if (!((gi_unregister_fn)SLOT(gi, 0x68))(gi, token, ~0ull))
    {
        return 0x72;
    }

    // Both pads are connected, but the callback is gone after its first invocation, and unregistering itself from
    // inside it returns at once.
    g_gi_self = gi;
    token = 0;
    if (((gi_register_device_callback_fn)SLOT(gi, 0x48))(gi, 0, GI_KIND_GAMEPAD, GI_DEVICE_CONNECTED,
                                                         GI_BLOCKING_ENUMERATION, 0, gi_unregister_self, &token) != 0 ||
        token == 0)
    {
        return 0x75;
    }
    if (g_gi_self_calls != 1 || !g_gi_self_unregistered)
    {
        return 0x76;
    }
    return 0;
}

static uint32_t test_gameinput(void)
{
    void* gi = 0;
    if (GameInputCreate(&gi) != 0 || !gi)
    {
        return 0x50;
    }
    void* reading = (void*)1;
    if (((gi_reading_fn)SLOT(gi, 0x20))(gi, 0x4 /*ControllerButton*/, 0, &reading) != (HRESULT)0x838A0003 ||
        reading != 0)
    {
        return 0x51; // GAMEINPUT_E_READING_NOT_FOUND: no button-only controller attached
    }
    reading = (void*)1;
    if (((gi_temporal_fn)SLOT(gi, 0x38))(gi, 0, 0, &reading) != (HRESULT)0x80004001 || reading != 0)
    {
        return 0x52; // GetTemporalReading was never implemented in v0: E_NOTIMPL
    }
    return test_gameinput_gamepad(gi);
}

// Runtime slots GTA 6 calls (XUserResolvePrivilegeWithUi*, XUserGetTokenAndSignature*, XPackageMountWithUi*)
static const GUID kPackageProvider = {0xaf406016, 0xe850, 0x4aa8, {0xa8, 0x8d, 0x2f, 0x3d, 0xcb, 0x9d, 0xac, 0x7e}};
static const GUID kPackageIid2026 = {0x0b9d556e, 0xab70, 0x43f4, {0xba, 0xa0, 0x99, 0x99, 0xac, 0x4c, 0xb0, 0x40}};

typedef HRESULT (*user_find_local_fn)(void* self, uint64_t local_id, void** user);
typedef HRESULT (*user_resolve_async_fn)(void* self, void* user, uint32_t options, uint32_t privilege,
                                         XAsyncBlock* block);
typedef HRESULT (*block_result_fn)(void* self, XAsyncBlock* block);
typedef HRESULT (*user_token_async_fn)(void* self, void* user, uint32_t options, const char* method, const char* url,
                                       size_t header_count, const void* headers, size_t body_size, const void* body,
                                       XAsyncBlock* block);
typedef HRESULT (*user_token_size_fn)(void* self, XAsyncBlock* block, size_t* size);
typedef HRESULT (*user_token_result_fn)(void* self, XAsyncBlock* block, size_t size, void* buffer, void** data,
                                        size_t* used);
typedef HRESULT (*pkg_mount_async_fn)(void* self, const char* id, XAsyncBlock* block);
typedef HRESULT (*pkg_mount_result_fn)(void* self, XAsyncBlock* block, void** mount);
typedef HRESULT (*pkg_mount_path_fn)(void* self, void* mount, size_t size, char* buffer);
typedef void (*pkg_close_mount_fn)(void* self, void* mount);

static uint32_t test_runtime_slots(void)
{
    void* tq = 0;
    void* users = 0;
    void* user = 0;
    if (QueryApiImpl(&kTaskQueueProvider, &kTaskQueueProvider, &tq) != 0 ||
        QueryApiImpl(&kUserProvider, &kUserProvider, &users) != 0 ||
        ((user_find_local_fn)SLOT(users, 0x50))(users, 1, &user) != 0 || !user)
    {
        return 0x60;
    }
    XAsyncBlock b;
    memset(&b, 0, sizeof(b));
    if (((user_resolve_async_fn)SLOT(users, 0xA8))(users, user, 0, 254 /*Multiplayer*/, &b) != 0 ||
        ((get_status_fn)SLOT(tq, 0x18))(tq, &b, 1) != 0 || ((block_result_fn)SLOT(users, 0xB0))(users, &b) != 0)
    {
        return 0x61;
    }
    // No token service offline: AM_E_XSTS_SERVICE_UNAVAILABLE from every result call.
    const HRESULT kXstsUnavailable = (HRESULT)0x87DD0033;
    memset(&b, 0, sizeof(b));
    size_t size = 1;
    void* data = (void*)1;
    if (((user_token_async_fn)SLOT(users, 0xB8))(users, user, 0, "GET", "https://example.invalid/", 0, 0, 0, 0, &b) !=
            0 ||
        ((get_status_fn)SLOT(tq, 0x18))(tq, &b, 1) != kXstsUnavailable ||
        ((user_token_size_fn)SLOT(users, 0xC0))(users, &b, &size) != kXstsUnavailable ||
        ((user_token_result_fn)SLOT(users, 0xC8))(users, &b, 0, 0, &data, 0) != kXstsUnavailable || data != 0)
    {
        return 0x62;
    }

    // Only the title's own package (identifier = title id in hex here) can be mounted.
    void* pkg = 0;
    if (QueryApiImpl(&kPackageProvider, &kPackageIid2026, &pkg) != 0 || !pkg)
    {
        return 0x63;
    }
    memset(&b, 0, sizeof(b));
    void* mount = 0;
    char path[16];
    if (((pkg_mount_async_fn)SLOT(pkg, 0x128))(pkg, "7952987A", &b) != 0 ||
        ((get_status_fn)SLOT(tq, 0x18))(tq, &b, 1) != 0 ||
        ((pkg_mount_result_fn)SLOT(pkg, 0x130))(pkg, &b, &mount) != 0 || !mount ||
        ((pkg_mount_path_fn)SLOT(pkg, 0xC8))(pkg, mount, sizeof(path), path) != 0 || path[0] != 'G' ||
        path[1] != ':')
    {
        return 0x64;
    }
    ((pkg_close_mount_fn)SLOT(pkg, 0xD0))(pkg, mount);
    memset(&b, 0, sizeof(b));
    mount = (void*)1;
    if (((pkg_mount_async_fn)SLOT(pkg, 0x128))(pkg, "NotInstalled", &b) != 0 ||
        ((get_status_fn)SLOT(tq, 0x18))(tq, &b, 1) != (HRESULT)0x80070490 ||
        ((pkg_mount_result_fn)SLOT(pkg, 0x130))(pkg, &b, &mount) != (HRESULT)0x80070490 || mount != 0)
    {
        return 0x65;
    }
    return 0;
}

// XStore.h: an offline console owning the full game (test_pe_exec sets StoreId 9NL3WWNZLZZN) and no add-ons.
static const GUID kStoreProvider = {0x0dd112ac, 0x7c24, 0x448c, {0xb9, 0x2b, 0x39, 0x60, 0xfb, 0x5b, 0xd3, 0x0c}};
static const GUID kStoreIid = {0xb09d803c, 0x2414, 0x4a05, {0x82, 0xc6, 0x66, 0xdf, 0xdc, 0x9e, 0x9a, 0x44}};
static const GUID kStoreDurablesIid = {0x2d42fea5, 0xe71d, 0x4b76, {0x97, 0xcd, 0xc5, 0x0a, 0xfb, 0xb3, 0xae, 0x5d}};

typedef struct
{
    char skuStoreId[18];
    _Bool isActive;
    _Bool isTrialOwnedByThisUser;
    _Bool isDiscLicense;
    _Bool isTrial;
    uint32_t trialTimeRemainingInSeconds;
    char trialUniqueId[64];
    int64_t expirationDate;
} XStoreGameLicense;
_Static_assert(sizeof(XStoreGameLicense) == 104, "XStoreGameLicense layout");

typedef HRESULT (*store_create_context_fn)(void* self, void* user, void** context);
typedef void (*store_close_fn)(void* self, void* handle);
typedef HRESULT (*store_context_async_fn)(void* self, void* context, XAsyncBlock* block);
typedef HRESULT (*store_license_result_fn)(void* self, XAsyncBlock* block, XStoreGameLicense* license);
typedef HRESULT (*store_count_result_fn)(void* self, XAsyncBlock* block, uint32_t* count);
typedef HRESULT (*store_products_async_fn)(void* self, void* context, uint32_t kinds, uint32_t per_page,
                                           XAsyncBlock* block);
typedef HRESULT (*store_handle_result_fn)(void* self, XAsyncBlock* block, void** handle);
typedef HRESULT (*store_enumerate_fn)(void* self, void* query, void* context, _Bool (*cb)(const void*, void*));
typedef _Bool (*store_query_bool_fn)(void* self, void* handle);
typedef HRESULT (*store_string_async_fn)(void* self, void* context, const char* id, XAsyncBlock* block);
typedef HRESULT (*store_package_id_fn)(void* self, const char* store_id, size_t size, char* buffer);
typedef HRESULT (*store_register_fn)(void* self, void* handle, void* queue, void* context, void (*cb)(void*),
                                     uint64_t* token);
typedef _Bool (*store_unregister_fn)(void* self, void* handle, uint64_t token, _Bool wait);
typedef HRESULT (*store_consumable_result_fn)(void* self, XAsyncBlock* block, uint32_t* quantity);

static volatile uint32_t g_store_products_seen;

static _Bool store_product_callback(const void* product, void* context)
{
    (void)product;
    (void)context;
    g_store_products_seen++;
    return 1;
}

static void store_license_changed(void* context)
{
    (void)context;
}

static uint32_t test_store(void)
{
    void* tq = 0;
    void* store = 0;
    void* durables = 0;
    void* context = 0;
    if (QueryApiImpl(&kTaskQueueProvider, &kTaskQueueProvider, &tq) != 0 ||
        QueryApiImpl(&kStoreProvider, &kStoreIid, &store) != 0 || !store ||
        QueryApiImpl(&kStoreProvider, &kStoreDurablesIid, &durables) != 0 || !durables ||
        ((store_create_context_fn)SLOT(store, 0x18))(store, local_user_handle(), &context) != 0 || !context)
    {
        return 0x80;
    }

    // XStoreQueryGameLicenseAsync / Result: a full, active, non-trial license for the game's own SKU.
    XAsyncBlock b;
    memset(&b, 0, sizeof(b));
    XStoreGameLicense license;
    memset(&license, 0xCC, sizeof(license));
    static const char kSku[] = "9NL3WWNZLZZN/0010";
    static const uint8_t kZero[64];
    if (((store_context_async_fn)SLOT(store, 0xE0))(store, context, &b) != 0 ||
        ((get_status_fn)SLOT(tq, 0x18))(tq, &b, 1) != 0 ||
        ((store_license_result_fn)SLOT(store, 0xE8))(store, &b, &license) != 0)
    {
        return 0x81;
    }
    if (!bytes_equal(license.skuStoreId, kSku, sizeof(kSku)) || !license.isActive || license.isTrial ||
        license.isTrialOwnedByThisUser || license.isDiscLicense || license.trialTimeRemainingInSeconds != 0 ||
        !bytes_equal(license.trialUniqueId, kZero, sizeof(license.trialUniqueId)) || license.expirationDate != 0)
    {
        return 0x82;
    }

    // No add-on licenses, and entitled-product queries come back empty with no more pages.
    memset(&b, 0, sizeof(b));
    uint32_t count = 7;
    if (((store_context_async_fn)SLOT(store, 0xF0))(store, context, &b) != 0 ||
        ((get_status_fn)SLOT(tq, 0x18))(tq, &b, 1) != 0 ||
        ((store_count_result_fn)SLOT(store, 0xF8))(store, &b, &count) != 0 || count != 0)
    {
        return 0x83;
    }
    memset(&b, 0, sizeof(b));
    void* query = 0;
    if (((store_products_async_fn)SLOT(store, 0x48))(store, context, 0x1F, 25, &b) != 0 ||
        ((get_status_fn)SLOT(tq, 0x18))(tq, &b, 1) != 0 ||
        ((store_handle_result_fn)SLOT(store, 0x50))(store, &b, &query) != 0 || !query ||
        ((store_enumerate_fn)SLOT(store, 0x78))(store, query, 0, store_product_callback) != 0 ||
        g_store_products_seen != 0 || ((store_query_bool_fn)SLOT(store, 0x80))(store, query))
    {
        return 0x84;
    }
    ((store_close_fn)SLOT(store, 0x98))(store, query);

    // The game's own package is licensed; a package that is not installed has no identifier.
    memset(&b, 0, sizeof(b));
    void* package_license = 0;
    if (((store_string_async_fn)SLOT(store, 0xA0))(store, context, "7952987A", &b) != 0 ||
        ((get_status_fn)SLOT(tq, 0x18))(tq, &b, 1) != 0 ||
        ((store_handle_result_fn)SLOT(store, 0xA8))(store, &b, &package_license) != 0 || !package_license ||
        !((store_query_bool_fn)SLOT(store, 0xB0))(store, package_license))
    {
        return 0x85;
    }
    const HRESULT kNoPackageIdentifier = (HRESULT)0x89245208;
    memset(&b, 0, sizeof(b));
    void* other = (void*)1;
    if (((store_string_async_fn)SLOT(store, 0xA0))(store, context, "NotInstalled", &b) != 0 ||
        ((get_status_fn)SLOT(tq, 0x18))(tq, &b, 1) != kNoPackageIdentifier ||
        ((store_handle_result_fn)SLOT(store, 0xA8))(store, &b, &other) != kNoPackageIdentifier || other != 0)
    {
        return 0x86;
    }

    // License events register but never fire.
    uint64_t token = 0;
    if (((store_register_fn)SLOT(store, 0x210))(store, context, tq, 0, store_license_changed, &token) != 0 ||
        token == 0 || !((store_unregister_fn)SLOT(store, 0x218))(store, context, token, 0) ||
        ((store_register_fn)SLOT(store, 0x220))(store, package_license, tq, 0, store_license_changed, &token) !=
            0 ||
        !((store_unregister_fn)SLOT(store, 0x228))(store, package_license, token, 0))
    {
        return 0x87;
    }
    ((store_close_fn)SLOT(store, 0xB8))(store, package_license);

    // XStoreQueryPackageIdentifier maps only the game's StoreId.
    char package[33];
    if (((store_package_id_fn)SLOT(store, 0x208))(store, "9NL3WWNZLZZN", sizeof(package), package) != 0 ||
        !bytes_equal(package, "7952987A", 9) ||
        ((store_package_id_fn)SLOT(store, 0x208))(store, "9OTHERPRODUC", sizeof(package), package) !=
            (HRESULT)0x80070057)
    {
        return 0x88;
    }

    // Durables without a package (through the second interface) are not owned.
    memset(&b, 0, sizeof(b));
    void* durable_license = 0;
    if (((store_string_async_fn)SLOT(durables, 0x238))(durables, context, "9DURABLEADDON", &b) != 0 ||
        ((get_status_fn)SLOT(tq, 0x18))(tq, &b, 1) != 0 ||
        ((store_handle_result_fn)SLOT(durables, 0x240))(durables, &b, &durable_license) != 0 || !durable_license ||
        ((store_query_bool_fn)SLOT(store, 0xB0))(store, durable_license))
    {
        return 0x89;
    }
    ((store_close_fn)SLOT(store, 0xB8))(store, durable_license);

    // Store-service calls complete with E_GAMESTORE_NETWORK_ERROR.
    const HRESULT kNetworkError = (HRESULT)0x89245301;
    memset(&b, 0, sizeof(b));
    uint32_t quantity = 0;
    if (((store_string_async_fn)SLOT(store, 0x108))(store, context, "9CONSUMABLE1", &b) != 0 ||
        ((get_status_fn)SLOT(tq, 0x18))(tq, &b, 1) != kNetworkError ||
        ((store_consumable_result_fn)SLOT(store, 0x110))(store, &b, &quantity) != kNetworkError)
    {
        return 0x8A;
    }
    ((store_close_fn)SLOT(store, 0x20))(store, context);
    return 0;
}

// XMEM_2MB_CLUSTERS (xmemallocatephysicalpages.md): multiples of 32 pages, each cluster contiguous and 2 MiB aligned.
static uint32_t test_xmem_clusters(void)
{
    uint64_t pages[32];
    uint64_t count = 33;
    if (XMemAllocatePhysicalPages(0x20000000ull, &count, pages) || count != 0)
    {
        return 0x70;
    }
    count = 32;
    if (!XMemAllocatePhysicalPages(0x20000000ull, &count, pages) || count != 32 || (pages[0] % (32u * 16u)) != 0)
    {
        return 0x71;
    }
    for (uint32_t i = 1; i < 32; ++i)
    {
        if (pages[i] != pages[0] + i * 16u)
        {
            return 0x72;
        }
    }
    return XMemFreePhysicalPages(32, pages) ? 0 : 0x73;
}

// AcpHal / APU heap, xapu, chad (apu.h, acphal.h, mf_x/xapu.h, mf_x/xdspaudio.h)
__declspec(dllimport) HRESULT ApuCreateHeap(uint32_t cached, uint32_t non_cached);
__declspec(dllimport) HRESULT ApuAlloc(void** va, uint32_t* pa, uint32_t size, uint32_t alignment, uint32_t flags);
__declspec(dllimport) void ApuFree(void* va);
__declspec(dllimport) uint32_t ApuMapVirtualAddress(const void* va);
__declspec(dllimport) void* ApuMapApuAddress(uint32_t pa);
__declspec(dllimport) _Bool ApuIsVirtualAddressValid(const void* va, uint32_t alignment);
__declspec(dllimport) HRESULT AcpHalCreate(void** acp);
__declspec(dllimport) HRESULT AcpHalAllocateShapeContexts(void* contexts);
__declspec(dllimport) HRESULT AcpHalReleaseShapeContexts(void);
__declspec(dllimport) HRESULT XApuConnect(const void* in, void* out, void** handle);
__declspec(dllimport) HRESULT XApuDisconnect(void* handle);
__declspec(dllimport) HRESULT XApuEnqueueCommand(void* handle, const void* command, uint32_t* total);
__declspec(dllimport) HRESULT XApuDequeueResult(void* handle, void* result);
__declspec(dllimport) uint32_t XApuGetResultCount(void* handle, uint32_t* total);
__declspec(dllimport) HRESULT XDspConnectWithMaximumStreamLimit(float* base, uint32_t length, uint32_t ir_seconds,
                                                                uint32_t max_streams, uint32_t max_channels,
                                                                void** handle);
__declspec(dllimport) HRESULT XDspDisconnect(void* handle);
__declspec(dllimport) HRESULT XDspActivate(void* client, const void* params, void** status, void** stream);
__declspec(dllimport) HRESULT XDspDeactivate(void* stream);
__declspec(dllimport) HRESULT XDspSubmitCommand(void* stream, const void* command, uint32_t* sequence);

#pragma pack(push, 1)
typedef struct
{
    uint32_t counts[6]; // src, eqComp, filtVol, dma, xma, pcm
    void* arrays[6];
    uint32_t apu_arrays[6];
} SHAPE_CONTEXTS;

typedef struct
{
    uint32_t type;
    uint32_t dropped;
    uint32_t usec;
    uint32_t command_type;
    uint64_t command_id;
    uint32_t audio_frame;
} ACP_MESSAGE;

typedef struct
{
    uint32_t process_type, max_streams, max_queued, base_length, max_frames, options;
} XApuConnectInputParameters;

typedef struct
{
    void* base_data;
    void* result_ready_event;
} XApuConnectOutputParameters;

typedef struct
{
    uint32_t type, stream_index, sequence, options;
    void* context;
} XApuCommandId;

typedef struct
{
    XApuCommandId id;
    uint32_t channel_count;
    uint32_t initialize_data_length;
    void* initialize_data;
    float start_pitch;
    uint32_t processing_buffer_length;
    void* processing_buffer;
} XApuDecodeConvertActivateCommand;

typedef struct
{
    XApuCommandId id;
    uint32_t state;
    uint64_t state_data;
    uint64_t usec;
    HRESULT error;
    uint32_t frames, output_length;
    void* output;
    float pitch;
    uint32_t input_length;
    void* input;
} XApuResult;

typedef struct
{
    uint32_t type, options, block_frames, channels, ir_floats;
    const float* ir;
} XDspActivationParameters;

typedef struct
{
    uint32_t last_submitted, last_processed, first_failed;
    HRESULT result;
} XDspStatus;

typedef struct
{
    float begin_scale, end_scale;
    float* input;
    float* output;
    float* multiplier;
} XDspCommand;
#pragma pack(pop)

typedef HRESULT (*acp_connect_fn)(void* self, uint32_t commands, uint32_t messages);
typedef HRESULT (*acp_disconnect_fn)(void* self);
typedef HRESULT (*acp_submit_fn)(void* self, uint32_t command, uint64_t id, uint32_t frame, const void* data,
                                 uint32_t notification);
typedef _Bool (*acp_pop_fn)(void* self, ACP_MESSAGE* message);
typedef uint32_t (*acp_count_fn)(void* self);
typedef void (*acp_release_fn)(void* self);

#define ACP_SLOT(obj, i) ((*(void***)(obj))[i])

static float g_dsp_base[16384] __attribute__((aligned(64)));
static float g_dsp_ir[256];

static uint32_t test_audio(void)
{
    // APU heap: explicit creation once, then APU_E_HEAP_ALREADY_ALLOCATED.
    if (ApuCreateHeap(0, 0) != E_INVALIDARG_ || ApuCreateHeap(4u << 20, 0) != 0 ||
        ApuCreateHeap(4u << 20, 0) != (HRESULT)0x8ACA0001)
    {
        return 0x01;
    }
    void* va = (void*)1;
    uint32_t pa = 1;
    if (ApuAlloc(&va, &pa, 16, 3, 1) != E_INVALIDARG_ || va != 0 || pa != 0 || ApuAlloc(&va, &pa, 16, 4, 3) != E_INVALIDARG_)
    {
        return 0x02;
    }
    if (ApuAlloc(&va, &pa, 64, 64, 2 /*NONCACHED*/) != 0 || !va || (pa & 63) != 0 || ApuMapApuAddress(pa) != va ||
        ApuMapVirtualAddress((uint8_t*)va + 8) != pa + 8 || !ApuIsVirtualAddressValid(va, 64))
    {
        return 0x03;
    }
    volatile uint32_t* notify = (volatile uint32_t*)va;

    // SHAPE contexts: SRC must equal XMA + PCM.
    SHAPE_CONTEXTS ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.counts[0] = 3;
    ctx.counts[4] = 1;
    ctx.counts[5] = 1;
    if (AcpHalAllocateShapeContexts(&ctx) != E_INVALIDARG_)
    {
        return 0x04;
    }
    ctx.counts[0] = 2;
    if (AcpHalAllocateShapeContexts(&ctx) != 0 || !ctx.arrays[0] || !ctx.arrays[4] || !ctx.apu_arrays[5] ||
        ctx.arrays[1] != 0 || AcpHalAllocateShapeContexts(&ctx) != (HRESULT)0x8AC80001)
    {
        return 0x05;
    }

    // IAcpHal has no IUnknown: Connect, Disconnect, SubmitCommand, PopMessage, GetNumMessages, Release.
    void* acp = 0;
    if (AcpHalCreate(&acp) != 0 || !acp)
    {
        return 0x06;
    }
    if (((acp_submit_fn)ACP_SLOT(acp, 2))(acp, 4, 0, 0xFFFFFFFFu, 0, 0) != (HRESULT)0x8AC8000A ||
        ((acp_connect_fn)ACP_SLOT(acp, 0))(acp, 0, 8) != E_INVALIDARG_ ||
        ((acp_connect_fn)ACP_SLOT(acp, 0))(acp, 16, 8) != 0 ||
        ((acp_connect_fn)ACP_SLOT(acp, 0))(acp, 16, 8) != (HRESULT)0x8AC80009)
    {
        return 0x07;
    }
    const uint32_t completed_message = 0x10;
    *notify = 0;
    if (((acp_submit_fn)ACP_SLOT(acp, 2))(acp, 2 /*REGISTER_MESSAGE*/, 0, 0xFFFFFFFFu, &completed_message, 0) != 0 ||
        ((acp_submit_fn)ACP_SLOT(acp, 2))(acp, 99, 0, 0xFFFFFFFFu, 0, 0) != E_INVALIDARG_ ||
        ((acp_submit_fn)ACP_SLOT(acp, 2))(acp, 4 /*START_FLOWGRAPH*/, 0x55, 0xFFFFFFFFu, 0, pa) != 0 || *notify == 0)
    {
        return 0x08;
    }
    ACP_MESSAGE msg;
    memset(&msg, 0, sizeof(msg));
    if (((acp_count_fn)ACP_SLOT(acp, 4))(acp) != 1 || !((acp_pop_fn)ACP_SLOT(acp, 3))(acp, &msg) || msg.type != 0x10 ||
        msg.command_type != 4 || msg.command_id != 0x55 || ((acp_pop_fn)ACP_SLOT(acp, 3))(acp, &msg))
    {
        return 0x09;
    }
    if (AcpHalReleaseShapeContexts() != (HRESULT)0x8AC80010 || ((acp_disconnect_fn)ACP_SLOT(acp, 1))(acp) != 0 ||
        ((acp_disconnect_fn)ACP_SLOT(acp, 1))(acp) != (HRESULT)0x8AC8000A)
    {
        return 0x0A;
    }
    ((acp_release_fn)ACP_SLOT(acp, 5))(acp);
    if (AcpHalReleaseShapeContexts() != 0 || AcpHalReleaseShapeContexts() != (HRESULT)0x8AC80002)
    {
        return 0x0B;
    }
    ApuFree(va);
    if (ApuMapApuAddress(pa) != 0)
    {
        return 0x0C;
    }

    // XAPU: per-stream queue limit, stream/command validation, monotonic totals, ordered results.
    XApuConnectInputParameters in = {1 /*DecodeOpus*/, 0, 2, 4096, 0, 0};
    XApuConnectOutputParameters out;
    memset(&out, 0, sizeof(out));
    void* apu = 0;
    if (XApuConnect(&in, &out, &apu) != E_INVALIDARG_)
    {
        return 0x0D;
    }
    in.max_streams = 2;
    if (XApuConnect(&in, &out, &apu) != 0 || !apu || !out.base_data || out.result_ready_event)
    {
        return 0x0E;
    }
    XApuDecodeConvertActivateCommand act_cmd;
    memset(&act_cmd, 0, sizeof(act_cmd));
    act_cmd.id.type = 1; /*Activate*/
    act_cmd.id.stream_index = 2;
    act_cmd.channel_count = 1;
    uint32_t total = 0;
    if (XApuEnqueueCommand(apu, &act_cmd.id, &total) != (HRESULT)0x8AC81003)
    {
        return 0x0F;
    }
    act_cmd.id.stream_index = 0;
    act_cmd.id.type = 0;
    if (XApuEnqueueCommand(apu, &act_cmd.id, &total) != (HRESULT)0x8AC81002)
    {
        return 0x10;
    }
    act_cmd.id.type = 1;
    if (XApuEnqueueCommand(apu, &act_cmd.id, &total) != 0 || total != 1 ||
        XApuEnqueueCommand(apu, &act_cmd.id, &total) != 0 || total != 2 ||
        XApuEnqueueCommand(apu, &act_cmd.id, &total) != (HRESULT)0x8AC81000)
    {
        return 0x11;
    }
    XApuResult r;
    uint32_t results = 0;
    for (uint32_t spins = 0; spins < 400000000u && XApuGetResultCount(apu, &results) < 2; ++spins)
    {
        __builtin_ia32_pause();
    }
    if (XApuGetResultCount(apu, &results) != 2 || results != 2 || XApuDequeueResult(apu, &r) != 0 || r.error != 0 ||
        r.id.type != 1 || XApuDequeueResult(apu, &r) != 0 || r.error != (HRESULT)0x8AC81005 ||
        XApuDequeueResult(apu, &r) != (HRESULT)0x8AC81001)
    {
        return 0x12;
    }
    XApuCommandId deact = {2 /*Deactivate*/, 0, 0, 0, 0}; // left undequeued
    if (XApuEnqueueCommand(apu, &deact, &total) != 0 || total != 3 || XApuDisconnect(apu) != (HRESULT)0x8AC81001)
    {
        return 0x13;
    }

    // XDSP: activation limits and parameter rules, disconnect with live streams, silence output.
    void* dsp = 0;
    if (XDspConnectWithMaximumStreamLimit(g_dsp_base, sizeof(g_dsp_base), 0, 1, 3, &dsp) != E_INVALIDARG_ || dsp ||
        XDspConnectWithMaximumStreamLimit(g_dsp_base, sizeof(g_dsp_base), 1, 1, 1, &dsp) != 0 || !dsp)
    {
        return 0x14;
    }
    XDspActivationParameters act = {2 /*ForwardFourierTransform*/, 0, 1000, 1, 0, 0};
    void* status = 0;
    void* stream = 0;
    void* stream2 = 0;
    void* status2 = 0;
    if (XDspActivate(dsp, &act, &status, &stream) != E_INVALIDARG_)
    {
        return 0x15;
    }
    act.block_frames = 1024;
    if (XDspActivate(dsp, &act, &status, &stream) != 0 || !status || !stream ||
        XDspActivate(dsp, &act, &status2, &stream2) != (HRESULT)0x8AC810A2 || stream2 || XDspDisconnect(dsp) != (HRESULT)0x8AC810A4)
    {
        return 0x16;
    }
    for (uint32_t i = 0; i < 1024; ++i)
    {
        g_dsp_base[4096 + i] = 1.0f;
    }
    XDspCommand dc = {1.0f, 1.0f, g_dsp_base, g_dsp_base + 4096, 0};
    uint32_t seq = 0;
    const XDspStatus* st = (const XDspStatus*)status;
    if (XDspSubmitCommand(stream, &dc, &seq) != 0 || seq != 1 || st->last_processed != 1 || st->last_submitted != 1 ||
        g_dsp_base[4096] != 0.0f || g_dsp_base[4096 + 1023] != 0.0f)
    {
        return 0x17;
    }
    if (XDspDeactivate(stream) != 0)
    {
        return 0x18;
    }
    // Convolution needs at least 9 blocks of complex impulse response.
    XDspActivationParameters conv = {1 /*Convolution*/, 0, 512, 1, 256, g_dsp_ir};
    if (XDspActivate(dsp, &conv, &status, &stream) != (HRESULT)0x8AC810A7 || XDspDisconnect(dsp) != 0)
    {
        return 0x19;
    }
    return 0;
}

// Global pointer forces a DIR64 base relocation entry in .reloc to exercise PE relocation.
static const uint32_t kExpectedMagic = 0x600D0000u;
static const uint32_t* const g_magic_ptr = &kExpectedMagic;

uint64_t main_entry(uint64_t expected_teb, uint64_t expected_peb, uint64_t unused2, uint64_t unused3)
{
    (void)unused2;
    (void)unused3;
    const uint64_t teb = read_gs_qword(0x30);
    const uint64_t peb = read_gs_qword(0x60);
    if (teb != expected_teb || peb != expected_peb)
    {
        return 0xBAD00001u;
    }

    const uint32_t dev_type = XSystemGetDeviceType();
    if (dev_type != 6u) // XSystemDeviceType::XboxScarlettLockhart (default Series S profile)
    {
        return 0xBAD00002u;
    }

    uint32_t* buf = (uint32_t*)XMemAlloc(256, 0);
    if (!buf)
    {
        return 0xBAD00003u;
    }
    uint32_t sum = 0;
    for (uint32_t i = 0; i < 16; ++i)
    {
        buf[i] = i * 3u + 1u;
        sum += buf[i];
    }
    XMemFree(buf, 0);
    if (sum != 376u)
    {
        return 0xBAD00004u;
    }

    int64_t counter = 0;
    int64_t freq = 0;
    if (nt_qpc_stub(&counter, &freq) != 0 || counter <= 0 || freq != 10000000LL)
    {
        return 0xBAD00005u;
    }

    uint32_t rc = test_physical_aliasing();
    if (rc == 0)
    {
        rc = test_xasync();
    }
    if (rc == 0)
    {
        rc = test_xasync_rules();
        rc = rc ? 0x4000u | rc : 0;
    }
    if (rc == 0)
    {
        rc = test_gamesave();
    }
    if (rc == 0)
    {
        rc = test_pls();
    }
    if (rc == 0)
    {
        rc = test_xuser_errors();
    }
    if (rc == 0)
    {
        rc = test_gameinput();
    }
    if (rc == 0)
    {
        rc = test_runtime_slots();
    }
    if (rc == 0)
    {
        rc = test_store();
    }
    if (rc == 0)
    {
        rc = test_xmem_clusters();
    }
    if (rc == 0)
    {
        rc = test_audio();
        rc = rc ? 0x5000u | rc : 0;
    }
    if (rc != 0)
    {
        return 0xBAD10000u | rc;
    }

    return (uint64_t)(*g_magic_ptr | dev_type);
}
