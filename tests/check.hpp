#pragma once

#include <cstdio>

// The test executables' checks. A failed check prints its file, line and expression and counts in g_failures, which
// main turns into the exit status. CHECK goes on; REQUIRE also returns false from the enclosing function, for checks
// the rest of a case depends on.
inline int g_failures = 0;

#define CHECK(expr)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(expr))                                                                                                   \
        {                                                                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #expr);                       \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (false)

#define REQUIRE(expr)                                                                                                  \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(expr))                                                                                                   \
        {                                                                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #expr);                       \
            ++g_failures;                                                                                              \
            return false;                                                                                              \
        }                                                                                                              \
    } while (false)
