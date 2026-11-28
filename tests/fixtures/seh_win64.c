#include <stdint.h>

int _fltused = 1;

typedef struct _EXCEPTION_RECORD64
{
    uint32_t ExceptionCode;
    uint32_t ExceptionFlags;
    uint64_t ExceptionRecord;
    uint64_t ExceptionAddress;
    uint32_t NumberParameters;
    uint32_t Padding0;
    uint64_t ExceptionInformation[15];
} EXCEPTION_RECORD64;

__declspec(dllimport) void __stdcall RtlRaiseException(const EXCEPTION_RECORD64* ExceptionRecord);

// MSVC/Clang SEH intrinsics
unsigned long __cdecl _exception_code(void);
#define GetExceptionCode() _exception_code()
#define EXCEPTION_EXECUTE_HANDLER 1
#define EXCEPTION_CONTINUE_SEARCH 0

#define STATUS_ACCESS_VIOLATION      0xC0000005u
#define STATUS_INTEGER_DIVIDE_BY_ZERO 0xC0000094u
#define CUSTOM_SOFTWARE_EXCEPTION    0xE0001337u

static volatile uint32_t g_finally_count = 0;

__attribute__((noinline))
static void trigger_access_violation(volatile uint32_t* bad_ptr)
{
    *bad_ptr = 0xDEADBEEFu;
}

__attribute__((noinline))
static int trigger_divide_by_zero(volatile int num, volatile int den)
{
    return num / den;
}

__attribute__((noinline))
static void nested_finally_and_raise(uint32_t code)
{
    __try
    {
        EXCEPTION_RECORD64 rec;
        for (uint32_t i = 0; i < sizeof(rec); ++i)
        {
            ((uint8_t*)&rec)[i] = 0;
        }
        rec.ExceptionCode = code;
        rec.NumberParameters = 1;
        rec.ExceptionInformation[0] = 0x123456789ABCDEF0ULL;
        RtlRaiseException(&rec);
    }
    __finally
    {
        g_finally_count += 1;
    }
}

__attribute__((noinline))
static uint32_t test_hw_av(void)
{
    uint32_t caught = 0;
    __try
    {
        trigger_access_violation((volatile uint32_t*)0x0000000000000010ULL);
    }
    __except (GetExceptionCode() == STATUS_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH)
    {
        caught = 1;
    }
    return caught;
}

__attribute__((noinline))
static uint32_t test_hw_div0(void)
{
    uint32_t caught = 0;
    volatile int sink = 0;
    __try
    {
        sink = trigger_divide_by_zero(42, 0);
    }
    __except (GetExceptionCode() == STATUS_INTEGER_DIVIDE_BY_ZERO ? EXCEPTION_EXECUTE_HANDLER
                                                                  : EXCEPTION_CONTINUE_SEARCH)
    {
        caught = 1;
    }
    (void)sink;
    return caught;
}

__attribute__((noinline))
static uint32_t test_sw_raise_and_finally(void)
{
    g_finally_count = 0;
    uint32_t caught = 0;
    __try
    {
        nested_finally_and_raise(CUSTOM_SOFTWARE_EXCEPTION);
    }
    __except (GetExceptionCode() == CUSTOM_SOFTWARE_EXCEPTION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH)
    {
        caught = 1;
    }
    return (caught == 1 && g_finally_count == 1) ? 1u : 0u;
}

__attribute__((noinline))
static uint32_t test_callee_saved_across_seh(void)
{
    // Verify Win64 callee-saved GPRs and XMM6..XMM7 survive hardware exception unwind.
    volatile double x6_in = 3.141592653589793;
    volatile double x7_in = 2.718281828459045;
    double a = x6_in;
    double b = x7_in;
    uint64_t gpr_tag = 0x1122334455667788ULL;
    uint32_t caught = 0;

    __try
    {
        trigger_access_violation((volatile uint32_t*)0x0000000000000020ULL);
    }
    __except (GetExceptionCode() == STATUS_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH)
    {
        caught = 1;
    }

    if (!caught)
    {
        return 0;
    }
    if (gpr_tag != 0x1122334455667788ULL)
    {
        return 0;
    }
    double diff = (a + b) - (3.141592653589793 + 2.718281828459045);
    if (diff < -1e-12 || diff > 1e-12)
    {
        return 0;
    }
    return 1;
}

uint64_t main_entry(uint64_t arg0, uint64_t arg1, uint64_t arg2, uint64_t arg3)
{
    (void)arg0;
    (void)arg1;
    (void)arg2;
    (void)arg3;

    uint32_t mask = 0;
    if (test_hw_av())
    {
        mask |= 0x1u;
    }
    if (test_hw_div0())
    {
        mask |= 0x2u;
    }
    if (test_sw_raise_and_finally())
    {
        mask |= 0x4u;
    }
    if (test_callee_saved_across_seh())
    {
        mask |= 0x8u;
    }
    return 0x5E400000ULL | mask;
}
