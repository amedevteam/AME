// checkBufferDescriptor: a V# binds as RDNA2 reads it for untyped MUBUF accesses (ISA 8.1.4, 8.1.8). Format and
// DST_SEL come from the opcode there, so only the INVALID format (all-zero DST_SEL and FORMAT) and the reserved
// formats make it unbound; NUM_RECORDS only bounds the range.

#include "check.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"

#include <cstdio>

namespace
{
    namespace d3d = ame::xbox::d3d12;
    constexpr uint64_t kVa = 0x80B10000ull;

    void testOwnDescriptors()
    {
        uint32_t d[4]{};
        d3d::BufferDescriptor bd{};
        d3d::encodeBufferDescriptor(d, kVa, 4096u, 0u, 0u, true);
        CHECK(!d3d::checkBufferDescriptor(d, bd).has_value());
        CHECK(bd.va == kVa && bd.bytes == 4096u);
        d3d::encodeBufferDescriptor(d, kVa + 44u, 100u, 44u, 0u, false);
        CHECK(!d3d::checkBufferDescriptor(d, bd).has_value());
        CHECK(bd.va == kVa + 44u && bd.bytes == 4400u && bd.stride == 44u);
    }

    void testFieldsUntypedAccessIgnores()
    {
        uint32_t d[4]{};
        d3d::BufferDescriptor bd{};
        // DST_SEL X, 0, 2 (reserved), 3 (reserved) and FORMAT 32_UINT: untyped loads use an identity DST_SEL.
        d3d::encodeBufferDescriptor(d, kVa, 64u, 16u, 20u, false);
        d[3] = (d[3] & ~0xFFFu) | 4u | (0u << 3) | (2u << 6) | (3u << 9);
        CHECK(!d3d::checkBufferDescriptor(d, bd).has_value());
        // FORMAT 0 with a DST_SEL is how d3d12_xs encodes raw views.
        d3d::encodeBufferDescriptor(d, kVa, 64u, 0u, 0u, true);
        d[3] &= ~0xFFFu;
        d[3] |= 1u;
        CHECK(!d3d::checkBufferDescriptor(d, bd).has_value());
        // An unbounded structured view: 0xFFFFFFFF records of 32 bytes, bound up to the 16 GiB cap.
        d3d::encodeBufferDescriptor(d, kVa, 0xFFFFFFFFu, 32u, 0u, false);
        CHECK(!d3d::checkBufferDescriptor(d, bd).has_value());
        CHECK(bd.bytes == (16ull << 30));
    }

    void testUnbound()
    {
        uint32_t d[4]{};
        d3d::BufferDescriptor bd{};
        d3d::encodeBufferDescriptor(d, kVa, 64u, 0u, 0u, true);
        d[3] &= ~0x7FFFFu; // DST_SEL and FORMAT zero: the INVALID format
        CHECK(d3d::checkBufferDescriptor(d, bd) == d3d::BufferDrop::invalid_format);
        d3d::encodeBufferDescriptor(d, kVa, 64u, 0u, 0x4Eu, true);
        CHECK(d3d::checkBufferDescriptor(d, bd) == d3d::BufferDrop::invalid_format);
        d3d::encodeBufferDescriptor(d, kVa, 0u, 0u, 0u, true);
        CHECK(d3d::checkBufferDescriptor(d, bd) == d3d::BufferDrop::no_records);
        d3d::encodeBufferDescriptor(d, 0x1000u, 64u, 0u, 0u, true);
        CHECK(d3d::checkBufferDescriptor(d, bd) == d3d::BufferDrop::bad_va);
        d3d::encodeBufferDescriptor(d, kVa, 64u, 0u, 0u, true);
        d[3] |= 2u << 30; // TYPE of an image
        CHECK(d3d::checkBufferDescriptor(d, bd) == d3d::BufferDrop::not_buffer);
    }
} // namespace

int main()
{
    testOwnDescriptors();
    testFieldsUntypedAccessIgnores();
    testUnbound();
    if (g_failures)
    {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] buffer descriptor checks follow untyped MUBUF access\n");
    return 0;
}
