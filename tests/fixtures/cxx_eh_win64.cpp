// Freestanding C++ EH fixture (no CRT or STL headers). Built twice:
//   clang --target=x86_64-pc-windows-msvc -> __CxxFrameHandler3 (vcruntime140.dll)
//   MSVC /EHsc (prebuilt cxx_eh_win64_fh4.obj) -> __CxxFrameHandler4 (vcruntime140_1.dll)
// Both resolve _CxxThrowException and type_info from the real vcruntime140.dll.

#define NOINLINE __declspec(noinline)

namespace
{
    volatile int g_live = 0;      // Tracker objects currently alive
    volatile int g_dtor_seq = 0;  // Destructor sequence (checks unwind order)

    struct Tracker
    {
        int id;
        explicit Tracker(int i) noexcept
            : id(i)
        {
            g_live = g_live + 1;
        }
        Tracker(const Tracker& o) noexcept
            : id(o.id)
        {
            g_live = g_live + 1;
        }
        ~Tracker()
        {
            g_live = g_live - 1;
            g_dtor_seq = g_dtor_seq * 10 + id;
        }
    };

    struct Base
    {
        int code;
        explicit Base(int c) noexcept
            : code(c)
        {
            g_live = g_live + 1;
        }
        Base(const Base& o) noexcept
            : code(o.code)
        {
            g_live = g_live + 1;
        }
        ~Base() { g_live = g_live - 1; }
    };

    struct Derived : Base
    {
        int extra;
        Derived(int c, int e) noexcept
            : Base(c),
              extra(e)
        {
        }
    };

    struct Unrelated
    {
        int v;
    };

    NOINLINE void throw_int(volatile int v)
    {
        throw static_cast<int>(v);
    }

    NOINLINE void throw_derived(int c, int e)
    {
        throw Derived(c, e);
    }

    // Three non-inline frames with live destructible locals between the throw and the catch.
    NOINLINE void depth3(int v)
    {
        Tracker t(3);
        throw_int(v);
    }
    NOINLINE void depth2(int v)
    {
        Tracker t(2);
        depth3(v);
    }
    NOINLINE void depth1(int v)
    {
        Tracker t(1);
        depth2(v);
    }

    NOINLINE int case_int()
    {
        int got = 0;
        try
        {
            throw_int(0x1234);
        }
        catch (int v)
        {
            got = v;
        }
        return got == 0x1234 ? 1 : 0;
    }

    NOINLINE int case_unwind_frames()
    {
        g_dtor_seq = 0;
        int got = 0;
        try
        {
            depth1(77);
        }
        catch (int v)
        {
            got = v;
        }
        // Innermost frame is destroyed first: 3, then 2, then 1.
        return (got == 77 && g_live == 0 && g_dtor_seq == 321) ? 1 : 0;
    }

    NOINLINE int case_class_by_base_ref()
    {
        int ok = 0;
        try
        {
            Tracker local(9);
            throw_derived(42, 7);
        }
        catch (const Base& b)
        {
            // Exception object is still alive inside the handler; the local was destroyed before it.
            ok = (b.code == 42 && static_cast<const Derived&>(b).extra == 7 && g_live >= 1) ? 1 : 0;
        }
        return (ok && g_live == 0) ? 1 : 0;
    }

    NOINLINE int case_catch_all()
    {
        int hit = 0;
        try
        {
            throw_derived(5, 6);
        }
        catch (const Unrelated&)
        {
            hit = -1;
        }
        catch (...)
        {
            hit = 1;
        }
        return (hit == 1 && g_live == 0) ? 1 : 0;
    }

    NOINLINE void rethrow_inner(volatile int* inner_hits)
    {
        try
        {
            throw_int(99);
        }
        catch (int)
        {
            *inner_hits = *inner_hits + 1;
            throw;
        }
    }

    NOINLINE int case_rethrow()
    {
        volatile int inner_hits = 0;
        int outer = 0;
        try
        {
            rethrow_inner(&inner_hits);
        }
        catch (int v)
        {
            outer = v;
        }
        return (inner_hits == 1 && outer == 99) ? 1 : 0;
    }

    NOINLINE int case_nested()
    {
        int path = 0;
        try
        {
            try
            {
                Tracker t(4);
                throw_derived(11, 12);
            }
            catch (const Unrelated&)
            {
                path = -1;
            }
            catch (int)
            {
                path = -2;
            }
        }
        catch (Derived d)
        {
            // Caught by value one level out: the inner try's handlers did not match.
            path = d.code + d.extra;
        }

        // Throwing a new exception from inside a catch handler.
        int second = 0;
        try
        {
            try
            {
                throw_int(1);
            }
            catch (int)
            {
                throw_derived(2, 3);
            }
        }
        catch (const Derived& d)
        {
            second = d.code * 10 + d.extra;
        }
        return (path == 23 && second == 23 && g_live == 0) ? 1 : 0;
    }

    NOINLINE int case_repeat()
    {
        int sum = 0;
        for (int i = 0; i < 64; ++i)
        {
            try
            {
                depth1(i);
            }
            catch (int v)
            {
                sum += v;
            }
        }
        return (sum == 64 * 63 / 2 && g_live == 0) ? 1 : 0;
    }
} // namespace

extern "C" __declspec(dllexport) unsigned long long cxx_eh_run()
{
    unsigned mask = 0;
    mask |= static_cast<unsigned>(case_int()) << 0;
    mask |= static_cast<unsigned>(case_unwind_frames()) << 1;
    mask |= static_cast<unsigned>(case_class_by_base_ref()) << 2;
    mask |= static_cast<unsigned>(case_catch_all()) << 3;
    mask |= static_cast<unsigned>(case_rethrow()) << 4;
    mask |= static_cast<unsigned>(case_nested()) << 5;
    mask |= static_cast<unsigned>(case_repeat()) << 6;
    return 0xCE000000ULL | mask;
}
