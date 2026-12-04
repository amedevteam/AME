// DirectStorage end to end on a booted GameOS ntdll: MDU stages (zlib, BCPack, swizzle), every source and
// destination kind, completion, cancellation and per-stage error codes.
//
// BCPack streams come from BCPackCompress in the GDK DLL, so a request returns the encoder input bit for bit.
// The swizzle stage is checked against the GDK directstorage-shuffles encoders and the compute-shader fixup.
//
// AME_BCPACK_SAMPLES=<dir> adds title requests dumped by AME_DSTORAGE_DUMP=<dir>; each must round-trip and hold
// only valid BC7 or BC6H block modes.
//
// Usage: test_dstorage <sysroot/Windows/System32/ntdll.dll>. Skips without sysroot or native execution.

#include "check.hpp"
#include "nt/ldr.hpp"
#include "nt/runtime.hpp"
#include "platform/native_exec.hpp"
#include "xbox/dstorage.hpp"
#include "xbox/dstorage_bcpack.hpp"
#include "xbox/hle_modules.hpp"
#include "xbox/hle_registry.hpp"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

#ifndef AME_SEH_WIN64_EXE
#error "AME_SEH_WIN64_EXE (the process image for the ntdll bootstrap) must be defined"
#endif

namespace
{
    namespace ds = ame::xbox::dstorage;
    namespace bcpack = ame::xbox::dstorage::bcpack;
    using ame::xbox::Hresult;

    template <class Ret, class... Args>
    Ret callWin64(uint64_t fn_va, Args... args) noexcept
    {
        using FnT = Ret(AME_WINABI*)(Args...);
        ame::platform::GuestExecScope scope{};
        return reinterpret_cast<FnT>(fn_va)(args...);
    }

    uint64_t slot(void* object, uint32_t index)
    {
        return (*static_cast<const uint64_t* const*>(object))[index];
    }

    // dstorage_xs.h (pack 16), transcribed with the unions flattened as the title fills them.
    struct DstorageRequest
    {
        uint64_t options;
        uint64_t destination; // Destination, or DestinationPageArray
        uint16_t destination_page_offset;
        uint8_t pad0[6];
        uint32_t destination_size;
        uint32_t pad1;
        uint64_t source;        // File, Source, or SourcePageArray
        uint64_t source_offset; // FileOffset, or SourcePageOffset
        uint32_t source_size;
        uint32_t intermediate_size;
        uint64_t cancellation_tag;
        const char* name;
    };
    static_assert(sizeof(DstorageRequest) == 72);
    static_assert(offsetof(DstorageRequest, destination_size) == 24);
    static_assert(offsetof(DstorageRequest, intermediate_size) == 52);

    struct DstorageQueueDesc
    {
        uint64_t source_type;
        uint16_t capacity;
        int8_t priority;
        const char* name;
    };
    static_assert(sizeof(DstorageQueueDesc) == 24);

    // DSTORAGE_ERROR_RECORD: FailureCount, then FirstFailure { HResult, CommandType, union (640 bytes) }.
    struct DstorageErrorRecord
    {
        uint32_t failure_count;
        uint8_t pad[4]; // FirstFailure's union holds 64-bit members
        Hresult hr;
        int32_t command_type;
        uint8_t data[640];
    };
    static_assert(sizeof(DstorageErrorRecord) == 656);
    static_assert(offsetof(DstorageErrorRecord, hr) == 8 && offsetof(DstorageErrorRecord, data) == 16);

    constexpr uint64_t kOptZlib = 1;
    constexpr uint64_t kOptDestPhysical = 1ull << 21;
    constexpr uint64_t kOptSourceMemory = 1ull << 22;
    constexpr uint64_t kOptSourcePhysical = 1ull << 23;
    constexpr uint64_t optBcpack(uint32_t mode) { return uint64_t{mode} << 1; }
    constexpr uint64_t optSwizzle(uint32_t mode) { return uint64_t{mode} << 5; }

    constexpr Hresult kHrDsInvalidIntermediateSize = static_cast<Hresult>(0x8924001C);
    constexpr Hresult kHrDsZlibBadHeader = static_cast<Hresult>(0x89240031);
    constexpr Hresult kHrDsZlibParityFail = static_cast<Hresult>(0x89240033);
    constexpr Hresult kHrDsBcpackBadData = static_cast<Hresult>(0x89240035);
    constexpr Hresult kHrDsInvalidSwizzleAlignment = static_cast<Hresult>(0x8924003A);

    // IIDs (dstorage_xs.h)
    constexpr ame::xbox::Guid kIidFactoryX{0xfb3b54ac, 0xbf82, 0x463a, {0xb7, 0x77, 0x73, 0x19, 0x58, 0x37, 0x86, 0x4d}};
    constexpr ame::xbox::Guid kIidQueueX{0xa3f6649a, 0x8c2c, 0x4b3a, {0x8b, 0x6e, 0x10, 0x18, 0x6a, 0x04, 0xb9, 0xbc}};
    constexpr ame::xbox::Guid kIidFileX{0x43704f9f, 0x27c6, 0x4a9f, {0x88, 0x15, 0xd1, 0x65, 0x27, 0x89, 0x4d, 0xf4}};
    constexpr ame::xbox::Guid kIidStatusArrayX{
        0xcd66d752, 0x2786, 0x44f7, {0x90, 0x70, 0xe2, 0xa6, 0xfd, 0xad, 0x3f, 0x1b}};

    size_t blockBytes(uint32_t bc)
    {
        return bc == 1 || bc == 4 ? 8 : 16;
    }

    // Valid, compressible BCn blocks: smooth endpoint gradients over a 64-block grid and a few index patterns,
    // like RDO texture data. BC6H modes 11 and 3, BC7 modes 6 and 1.
    std::vector<uint8_t> makeBlocks(uint32_t bc, size_t bytes)
    {
        std::vector<uint8_t> out(bytes);
        const size_t bb = blockBytes(bc);
        uint32_t lcg = 0x12345678u;
        auto next = [&] {
            lcg = lcg * 1664525u + 1013904223u;
            return lcg >> 16;
        };
        static constexpr uint32_t kIndexPatterns[] = {0x00000000, 0x55555555, 0xAAAAAAAA, 0xFFFFFFFF,
                                                      0x1B1B1B1B, 0xE4E4E4E4, 0x50505050, 0x05AF05AF};
        for (size_t i = 0; i < bytes / bb; ++i)
        {
            uint8_t* b = out.data() + i * bb;
            const auto x = static_cast<uint32_t>(i % 64);
            const auto y = static_cast<uint32_t>(i / 64 % 64);
            const uint32_t r = next();
            const uint32_t pattern = kIndexPatterns[r % 8] ^ ((r & 0x100) ? 0x00010000 : 0);
            const auto e0 = static_cast<uint16_t>(((x >> 1) << 11) | ((y) << 5) | 0x10);
            const auto e1 = static_cast<uint16_t>(e0 > 0x400 ? e0 - 0x400 : 0);
            auto color = [&](uint8_t* p) {
                std::memcpy(p, &e0, 2);
                std::memcpy(p + 2, &e1, 2);
                std::memcpy(p + 4, &pattern, 4);
            };
            auto alpha = [&](uint8_t* p, uint32_t salt) {
                p[0] = static_cast<uint8_t>(x * 4 + salt);
                p[1] = static_cast<uint8_t>(y * 4);
                const uint64_t ind = (uint64_t{pattern} << 16) | (pattern & 0xFFFF);
                std::memcpy(p + 2, &ind, 6);
            };
            switch (bc)
            {
            case 1: color(b); break;
            case 2:
                for (int k = 0; k < 8; ++k)
                {
                    b[k] = static_cast<uint8_t>(pattern >> (k % 4 * 8));
                }
                color(b + 8);
                break;
            case 3:
                alpha(b, 0);
                color(b + 8);
                break;
            case 4: alpha(b, 0); break;
            case 5:
                alpha(b, 0);
                alpha(b + 8, 17);
                break;
            case 6:
            case 7: {
                // Endpoint bytes from a coarse gradient, index bytes from the patterns.
                for (int k = 0; k < 8; ++k)
                {
                    b[k] = static_cast<uint8_t>(x / 8 + y / 8 * 8 + k * 16);
                }
                for (int k = 8; k < 16; ++k)
                {
                    b[k] = static_cast<uint8_t>(pattern >> (k % 4 * 8));
                }
                if (bc == 6)
                {
                    // Mode 11 (five mode bits 00011) or mode 1 (two mode bits 00).
                    b[0] = (r & 0x200) ? static_cast<uint8_t>((b[0] & 0xE0) | 0x03) : static_cast<uint8_t>(b[0] & 0xFC);
                }
                else if (r & 0x200)
                {
                    b[0] = static_cast<uint8_t>(0x40 | (b[0] & 0x80)); // mode 6
                }
                else
                {
                    b[0] = static_cast<uint8_t>(0x02 | (b[0] & 0xFC)); // mode 1
                }
                break;
            }
            default: break;
            }
        }
        return out;
    }

    // The swizzle reference encoders from the GDK (directstorage-shuffles.md), producing the disk layout.
    std::vector<uint8_t> diskLayout(uint32_t mode, const std::vector<uint8_t>& blocks)
    {
        const size_t size = blocks.size();
        std::vector<uint8_t> d(size);
        const uint8_t* s = blocks.data();
        switch (mode)
        {
        case 1: { // shuffle_224, BC1
            uint8_t* d1 = d.data();
            uint8_t* d2 = d.data() + size / 4;
            uint8_t* d3 = d.data() + size / 2;
            for (size_t n = size; n != 0; n -= 8)
            {
                d1 = std::copy_n(s, 2, d1);
                d2 = std::copy_n(s + 2, 2, d2);
                d3 = std::copy_n(s + 4, 4, d3);
                s += 8;
            }
            break;
        }
        case 2: { // shuffle_116, BC4
            uint8_t* d1 = d.data();
            uint8_t* d2 = d.data() + size / 8;
            uint8_t* d3 = d.data() + size / 4;
            for (size_t n = size; n != 0; n -= 8)
            {
                *d1++ = s[0];
                *d2++ = s[1];
                d3 = std::copy_n(s + 2, 6, d3);
                s += 8;
            }
            break;
        }
        case 3: { // shuffle_26_224, BC3
            uint8_t* d1 = d.data();
            uint8_t* d2 = d.data() + 2048;
            uint8_t* d3 = d.data() + size / 8;
            uint8_t* d4 = d.data() + size / 2;
            uint8_t* d5 = d.data() + size / 2 + size / 8;
            uint8_t* d6 = d.data() + size / 2 + size / 4;
            for (size_t n = size; n != 0; n -= 16)
            {
                *d1++ = s[0];
                *d2++ = s[1];
                d3 = std::copy_n(s + 2, 6, d3);
                d4 = std::copy_n(s + 8, 2, d4);
                d5 = std::copy_n(s + 10, 2, d5);
                d6 = std::copy_n(s + 12, 4, d6);
                s += 16;
                if ((n - 16) % (2048 * 16) == 0)
                {
                    d1 += 2048;
                    d2 += 2048;
                }
            }
            break;
        }
        case 4: { // shuffle_26_26, BC5
            uint8_t* d1 = d.data();
            uint8_t* d2 = d.data() + 2048;
            uint8_t* d3 = d.data() + size / 8;
            uint8_t* d4 = d.data() + size / 2;
            uint8_t* d5 = d.data() + size / 2 + 2048;
            uint8_t* d6 = d.data() + size / 2 + size / 8;
            for (size_t n = size; n != 0; n -= 16)
            {
                *d1++ = s[0];
                *d2++ = s[1];
                d3 = std::copy_n(s + 2, 6, d3);
                *d4++ = s[8];
                *d5++ = s[9];
                d6 = std::copy_n(s + 10, 6, d6);
                s += 16;
                if ((n - 16) % (2048 * 16) == 0)
                {
                    d1 += 2048;
                    d2 += 2048;
                    d4 += 2048;
                    d5 += 2048;
                }
            }
            break;
        }
        default: break;
        }
        return d;
    }

    // The compute-shader fixup the diagrams describe: block j of group g gathered from the group's chunks.
    std::vector<uint8_t> fixup(uint32_t mode, const std::vector<uint8_t>& mdu_out)
    {
        std::vector<uint8_t> blocks(mdu_out.size());
        const size_t group = ds::swizzleGroupBytes(mode);
        for (size_t g = 0; g < mdu_out.size() / group; ++g)
        {
            const uint8_t* in = mdu_out.data() + g * group;
            uint8_t* out = blocks.data() + g * group;
            switch (mode)
            {
            case 1: // e0 4K | e1 4K | indices 8K, 2048 BC1 blocks
                for (size_t j = 0; j < 2048; ++j)
                {
                    std::memcpy(out + j * 8, in + j * 2, 2);
                    std::memcpy(out + j * 8 + 2, in + 4096 + j * 2, 2);
                    std::memcpy(out + j * 8 + 4, in + 8192 + j * 4, 4);
                }
                break;
            case 2: // r0 4K | r1 4K | indices 24K, 4096 BC4 blocks
                for (size_t j = 0; j < 4096; ++j)
                {
                    out[j * 8] = in[j];
                    out[j * 8 + 1] = in[4096 + j];
                    std::memcpy(out + j * 8 + 2, in + 8192 + j * 6, 6);
                }
                break;
            case 3: // a0 2K a1 2K | a indices 12K | e0 4K | e1 4K | indices 8K, 2048 BC3 blocks
                for (size_t j = 0; j < 2048; ++j)
                {
                    out[j * 16] = in[j];
                    out[j * 16 + 1] = in[2048 + j];
                    std::memcpy(out + j * 16 + 2, in + 4096 + j * 6, 6);
                    std::memcpy(out + j * 16 + 8, in + 16384 + j * 2, 2);
                    std::memcpy(out + j * 16 + 10, in + 20480 + j * 2, 2);
                    std::memcpy(out + j * 16 + 12, in + 24576 + j * 4, 4);
                }
                break;
            case 4: // r0 2K r1 2K | r indices 12K | g0 2K g1 2K | g indices 12K, 2048 BC5 blocks
                for (size_t j = 0; j < 2048; ++j)
                {
                    out[j * 16] = in[j];
                    out[j * 16 + 1] = in[2048 + j];
                    std::memcpy(out + j * 16 + 2, in + 4096 + j * 6, 6);
                    out[j * 16 + 8] = in[16384 + j];
                    out[j * 16 + 9] = in[18432 + j];
                    std::memcpy(out + j * 16 + 10, in + 20480 + j * 6, 6);
                }
                break;
            default: break;
            }
        }
        return blocks;
    }

    uint32_t swizzleBc(uint32_t mode)
    {
        static constexpr uint32_t kBc[] = {0, 1, 4, 3, 5};
        return kBc[mode];
    }

    void checkSwizzleStage()
    {
        for (uint32_t mode = 1; mode <= 4; ++mode)
        {
            const auto blocks = makeBlocks(swizzleBc(mode), 4 * ds::swizzleGroupBytes(mode));
            const auto disk = diskLayout(mode, blocks);
            std::vector<uint8_t> out(disk.size());
            CHECK(ds::swizzle(mode, disk, out));
            CHECK(fixup(mode, out) == blocks);
            std::vector<uint8_t> short_out(disk.size() - 4096);
            CHECK(!ds::swizzle(mode, std::span(disk).first(short_out.size()), short_out));
        }
        CHECK(ds::swizzleGroupBytes(0) == 0 && ds::swizzleGroupBytes(1) == 16384 &&
              ds::swizzleGroupBytes(2) == 32768 && ds::swizzleGroupBytes(3) == 32768 &&
              ds::swizzleGroupBytes(4) == 32768 && ds::swizzleGroupBytes(5) == 0);
        std::printf("[PASS] swizzle stage: modes 1-4 against the GDK shuffle encoders and the documented groups\n");
    }

    std::vector<uint8_t> zlibCompress(std::span<const uint8_t> in)
    {
        uLongf size = compressBound(static_cast<uLong>(in.size()));
        std::vector<uint8_t> out(size);
        if (compress2(out.data(), &size, in.data(), static_cast<uLong>(in.size()), 9) != Z_OK)
        {
            return {};
        }
        out.resize(size);
        return out;
    }

    struct Harness
    {
        ame::nt::WindowsRuntime& rt;
        void* factory{nullptr};
        void* memory_queue{nullptr};
        void* file_queue{nullptr};
        void* status{nullptr};
        uint64_t bcpack_compress{0};

        uint64_t kernelbase(const char* name) const { return rt.findGuestExport("kernelbase.dll", name); }

        void* createQueue(uint64_t source_type, int8_t priority, const char* name)
        {
            const DstorageQueueDesc desc{.source_type = source_type, .capacity = 256, .priority = priority, .name = name};
            void* q = nullptr;
            const Hresult hr = callWin64<Hresult>(slot(factory, 3), factory, &desc, &kIidQueueX, &q);
            CHECK(hr == 0 && q);
            return q;
        }

        // One request, then a status entry, Submit, and the entry's result.
        Hresult run(void* queue, const DstorageRequest& r)
        {
            callWin64<void>(slot(queue, 3), queue, &r);
            callWin64<void>(slot(queue, 4), queue, status, 0u);
            callWin64<void>(slot(queue, 6), queue);
            CHECK(callWin64<bool>(slot(status, 3), status, 0u));
            return callWin64<Hresult>(slot(status, 4), status, 0u);
        }

        std::vector<uint8_t> bcpack(uint32_t bc, const std::vector<uint8_t>& blocks)
        {
            std::vector<uint8_t> packed(blocks.size());
            size_t packed_size = 0;
            const Hresult hr = callWin64<Hresult>(bcpack_compress, size_t{bc}, &packed_size,
                                                   static_cast<void*>(packed.data()), packed.size(),
                                                   static_cast<const void*>(blocks.data()), blocks.size());
            if (hr != 0 || packed_size >= blocks.size())
            {
                std::fprintf(stderr, "[FAIL] BCPackCompress BC%u: 0x%08X, %zu of %zu bytes\n", bc,
                             static_cast<uint32_t>(hr), packed_size, blocks.size());
                ++g_failures;
                return {};
            }
            packed.resize(packed_size);
            return packed;
        }

        DstorageRequest memoryRequest(uint64_t options, std::span<const uint8_t> src, std::span<uint8_t> dst)
        {
            DstorageRequest r{};
            r.options = options | kOptSourceMemory;
            r.destination = reinterpret_cast<uint64_t>(dst.data());
            r.destination_size = static_cast<uint32_t>(dst.size());
            r.source = reinterpret_cast<uint64_t>(src.data());
            r.source_size = static_cast<uint32_t>(src.size());
            return r;
        }
    };

    const char* statusName(bcpack::Status st)
    {
        switch (st)
        {
        case bcpack::Status::ok: return "ok";
        case bcpack::Status::unsupported: return "unsupported";
        case bcpack::Status::invalid_stream: return "invalid stream";
        case bcpack::Status::incomplete_tables: return "incomplete tables";
        }
        return "?";
    }

    struct NativeResult
    {
        bcpack::Status st;
        bool exact;
        size_t uncertain;
    };

    // The native decoder alone, against a reference decode.
    NativeResult nativeVs(uint32_t bc, std::span<const uint8_t> packed, std::span<const uint8_t> reference)
    {
        std::vector<uint8_t> out(reference.size());
        bcpack::DecodeInfo info{};
        const bcpack::Status st = bcpack::decode(bc, packed, out, &info);
        const bool exact = std::equal(out.begin(), out.end(), reference.begin(), reference.end());
        if (!exact && st != bcpack::Status::unsupported && std::getenv("AME_BCPACK_DIAG"))
        {
            // Which fields differ: per block byte offset, counted over the stream.
            const size_t bb = bc == 1 || bc == 4 ? 8 : 16;
            std::array<size_t, 16> per_byte{};
            size_t blocks = 0;
            size_t first = SIZE_MAX;
            for (size_t i = 0; i < out.size(); i += bb)
            {
                bool any = false;
                for (size_t k = 0; k < bb; ++k)
                {
                    if (out[i + k] != reference[i + k])
                    {
                        ++per_byte[k];
                        any = true;
                    }
                }
                blocks += any;
                if (any && first == SIZE_MAX)
                {
                    first = i / bb;
                }
            }
            std::printf("[DIAG] BC%u: %zu of %zu blocks differ (first %zu); per byte:", bc, blocks, out.size() / bb,
                        first);
            for (size_t k = 0; k < bb; ++k)
            {
                std::printf(" %zu", per_byte[k]);
            }
            if (bc == 1)
            {
                // Per quadrant, the per-pixel difference native - reference in line positions (codes 0, 2, 3, 1 map to
                // positions 0..3).
                constexpr uint32_t kLine[4] = {0, 3, 1, 2};
                std::map<std::array<uint32_t, 4>, size_t> diffs;
                for (size_t i = 0; i < out.size(); i += 8)
                {
                    uint32_t wn = 0;
                    uint32_t wr = 0;
                    std::memcpy(&wn, &out[i + 4], 4);
                    std::memcpy(&wr, &reference[i + 4], 4);
                    for (uint32_t q = 0; q < 4; ++q)
                    {
                        std::array<uint32_t, 4> d{};
                        bool any = false;
                        for (uint32_t k = 0; k < 4; ++k)
                        {
                            const uint32_t x = (q & 1) * 2 + (k & 1);
                            const uint32_t y = (q >> 1) * 2 + (k >> 1);
                            const uint32_t sh = 2 * (4 * y + x);
                            d[k] = (kLine[(wn >> sh) & 3] - kLine[(wr >> sh) & 3]) & 3;
                            any |= d[k] != 0;
                        }
                        if (any)
                        {
                            ++diffs[d];
                        }
                    }
                }
                for (const auto& [d, count] : diffs)
                {
                    std::printf("[DIAG] BC1 quadrant line difference [%u %u %u %u]: %zu\n", d[0], d[1], d[2], d[3],
                                count);
                }
            }
            std::printf("\n[DIAG] first: native");
            for (size_t k = 0; k < bb; ++k)
            {
                std::printf(" %02X", out[first * bb + k]);
            }
            std::printf(" reference");
            for (size_t k = 0; k < bb; ++k)
            {
                std::printf(" %02X", reference[first * bb + k]);
            }
            std::printf("\n");
        }
        return {st, exact, info.uncertain_blocks};
    }

    void checkBcpack(Harness& h)
    {
        for (uint32_t bc = 1; bc <= 7; ++bc)
        {
            const auto blocks = makeBlocks(bc, 65536);
            const auto packed = h.bcpack(bc, blocks);
            if (packed.empty())
            {
                continue;
            }
            std::vector<uint8_t> out(blocks.size(), 0xCD);
            CHECK(h.run(h.memory_queue, h.memoryRequest(optBcpack(bc), packed, out)) == 0);
            CHECK(out == blocks);

            // zlib over BCPack: IntermediateSize is the BCPack stream's size.
            const auto zpacked = zlibCompress(packed);
            if (zpacked.size() < packed.size())
            {
                std::fill(out.begin(), out.end(), 0xCD);
                auto r = h.memoryRequest(kOptZlib | optBcpack(bc), zpacked, out);
                r.intermediate_size = static_cast<uint32_t>(packed.size());
                CHECK(h.run(h.memory_queue, r) == 0);
                CHECK(out == blocks);
                r.intermediate_size = 0;
                CHECK(h.run(h.memory_queue, r) == kHrDsInvalidIntermediateSize);
            }
            const NativeResult nr = nativeVs(bc, packed, blocks);
            // Synthetic blocks reference only each other and the zero state, so the port must be exact on them.
            if (bc != 2 && bc != 6)
            {
                CHECK(nr.st == bcpack::Status::ok && nr.exact);
            }
            std::printf("[INFO] BC%u: 64 KiB of blocks packed to %zu bytes, decoded bit-exact; native port: %s%s\n",
                        bc, packed.size(), statusName(nr.st), nr.exact ? ", exact" : ", differs");
        }

        // Every BC1 index quadrant pattern (codebook fitted on retail data), in both colour modes:
        // fixed endpoints, pseudo-random index words.
        for (const bool four_colour : {true, false})
        {
            std::vector<uint8_t> blocks(65536);
            uint32_t lcg = 0xC0FFEEu;
            for (size_t i = 0; i < blocks.size(); i += 8)
            {
                const uint16_t hi = 0xA514;
                const uint16_t lo = 0x2108;
                const uint16_t c0 = four_colour ? hi : lo;
                const uint16_t c1 = four_colour ? lo : hi;
                lcg = lcg * 1664525u + 1013904223u;
                const uint32_t w = lcg ^ (lcg >> 13);
                std::memcpy(&blocks[i], &c0, 2);
                std::memcpy(&blocks[i + 2], &c1, 2);
                std::memcpy(&blocks[i + 4], &w, 4);
            }
            const auto packed = h.bcpack(1, blocks);
            if (packed.empty())
            {
                continue;
            }
            std::vector<uint8_t> out(blocks.size());
            CHECK(ds::bcpackDecompressDll(1, packed, out) == 0 && out == blocks);
            const NativeResult nr = nativeVs(1, packed, blocks);
            CHECK(nr.st != bcpack::Status::ok || nr.exact);
            std::printf("[INFO] BC1 random indices (%s): native port %s%s\n",
                        four_colour ? "c0 > c1" : "c0 < c1", statusName(nr.st), nr.exact ? ", exact" : ", differs");
        }

        // The fitted BC3/BC4/BC5 index pair ranks and BC3 colour quadrant ranks: fixed endpoints, random indices.
        for (const uint32_t bc : {3u, 4u, 5u})
        {
            std::vector<uint8_t> blocks(65536);
            uint64_t lcg = 0x1234567890ABCDEFull;
            auto next = [&] {
                lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
                return lcg >> 16;
            };
            auto alpha = [&](uint8_t* p, uint8_t e0, uint8_t e1) {
                p[0] = e0;
                p[1] = e1;
                const uint64_t ix = next();
                std::memcpy(p + 2, &ix, 6);
            };
            const size_t bb = blockBytes(bc);
            for (size_t i = 0; i < blocks.size(); i += bb)
            {
                uint8_t* b = &blocks[i];
                // Both alpha orderings (8- and 6-step ramps).
                const bool order = (i / bb) & 1;
                alpha(b, order ? 200 : 40, order ? 40 : 200);
                if (bc == 3)
                {
                    const uint16_t c0 = 0xA514;
                    const uint16_t c1 = 0x2108;
                    const auto w = static_cast<uint32_t>(next());
                    std::memcpy(b + 8, &c0, 2);
                    std::memcpy(b + 10, &c1, 2);
                    std::memcpy(b + 12, &w, 4);
                }
                else if (bc == 5)
                {
                    alpha(b + 8, order ? 30 : 220, order ? 220 : 30);
                }
            }
            const auto packed = h.bcpack(bc, blocks);
            if (packed.empty())
            {
                continue;
            }
            const NativeResult nr = nativeVs(bc, packed, blocks);
            CHECK(nr.st != bcpack::Status::ok || nr.exact);
            std::printf("[INFO] BC%u random indices: native port %s%s\n", bc, statusName(nr.st),
                        nr.exact ? ", exact" : ", differs");
        }

        // A damaged stream: the codec fails or produces other bytes, never a silent success with the input.
        const auto blocks = makeBlocks(7, 65536);
        auto packed = h.bcpack(7, blocks);
        if (!packed.empty())
        {
            packed.resize(packed.size() / 2);
            std::vector<uint8_t> out(blocks.size());
            const Hresult hr = h.run(h.memory_queue, h.memoryRequest(optBcpack(7), packed, out));
            CHECK(hr == kHrDsBcpackBadData || (hr == 0 && out != blocks));
            std::printf("[INFO] truncated BC7 stream -> 0x%08X\n", static_cast<uint32_t>(hr));
        }
        // A non-zero IntermediateSize without zlib.
        {
            const auto packed1 = h.bcpack(1, makeBlocks(1, 16384));
            std::vector<uint8_t> out(16384);
            auto r = h.memoryRequest(optBcpack(1), packed1, out);
            r.intermediate_size = 100;
            CHECK(h.run(h.memory_queue, r) == kHrDsInvalidIntermediateSize);
        }
        std::printf("[PASS] BCPack BC1-BC7 through BCPack.dll (memory, zlib + BCPack, errors)\n");
    }

    void checkSwizzledRequests(Harness& h)
    {
        for (uint32_t mode = 1; mode <= 4; ++mode)
        {
            const uint32_t bc = swizzleBc(mode);
            const auto blocks = makeBlocks(bc, 4 * ds::swizzleGroupBytes(mode));
            const auto disk = diskLayout(mode, blocks);
            std::vector<uint8_t> out(disk.size());

            // zlib + swizzle, as GTA 6 issues it.
            const auto z = zlibCompress(disk);
            CHECK(h.run(h.memory_queue, h.memoryRequest(kOptZlib | optSwizzle(mode), z, out)) == 0);
            CHECK(fixup(mode, out) == blocks);

            // BCPack + swizzle.
            const auto packed = h.bcpack(bc, disk);
            if (!packed.empty())
            {
                std::fill(out.begin(), out.end(), 0);
                CHECK(h.run(h.memory_queue, h.memoryRequest(optBcpack(bc) | optSwizzle(mode), packed, out)) == 0);
                CHECK(fixup(mode, out) == blocks);
                const NativeResult nr = nativeVs(bc, packed, disk);
                std::printf("[INFO] swizzle mode %u, BC%u disk layout: native port %s%s\n", mode, bc,
                            statusName(nr.st), nr.exact ? ", exact" : ", differs");
                CHECK(nr.st != bcpack::Status::ok || nr.exact);
            }

            // A destination that is not a whole number of groups.
            std::vector<uint8_t> odd(disk.size() - 4096);
            const auto z_odd = zlibCompress(std::span(disk).first(odd.size()));
            CHECK(h.run(h.memory_queue, h.memoryRequest(kOptZlib | optSwizzle(mode), z_odd, odd)) ==
                  kHrDsInvalidSwizzleAlignment);
        }
        std::printf("[PASS] swizzled requests: zlib + swizzle and BCPack + swizzle, modes 1-4, alignment errors\n");
    }

    void checkZlibErrors(Harness& h)
    {
        std::vector<uint8_t> data(8192);
        for (size_t i = 0; i < data.size(); ++i)
        {
            data[i] = static_cast<uint8_t>(i / 7);
        }
        auto z = zlibCompress(data);
        std::vector<uint8_t> out(data.size());
        CHECK(h.run(h.memory_queue, h.memoryRequest(kOptZlib, z, out)) == 0);
        CHECK(out == data);

        auto bad_header = z;
        bad_header[1] ^= 1;
        CHECK(h.run(h.memory_queue, h.memoryRequest(kOptZlib, bad_header, out)) == kHrDsZlibBadHeader);
        auto bad_adler = z;
        bad_adler.back() ^= 0xFF;
        CHECK(h.run(h.memory_queue, h.memoryRequest(kOptZlib, bad_adler, out)) == kHrDsZlibParityFail);
        // gzip is not RFC 1950.
        std::vector<uint8_t> gz(compressBound(static_cast<uLong>(data.size())) + 32);
        z_stream zs{};
        deflateInit2(&zs, 9, Z_DEFLATED, 15 + 16, 8, Z_DEFAULT_STRATEGY);
        zs.next_in = data.data();
        zs.avail_in = static_cast<uInt>(data.size());
        zs.next_out = gz.data();
        zs.avail_out = static_cast<uInt>(gz.size());
        deflate(&zs, Z_FINISH);
        gz.resize(zs.total_out);
        deflateEnd(&zs);
        CHECK(h.run(h.memory_queue, h.memoryRequest(kOptZlib, gz, out)) == kHrDsZlibBadHeader);
        std::printf("[PASS] zlib stage: RFC 1950 only, header / Adler-32 errors reported apart\n");
    }

    // Physical pages as source and destination (64 KiB pages, the request's page offset into the first).
    void checkPhysical(Harness& h, const ame::xbox::HleRegistry& reg)
    {
        const uint64_t alloc = reg.resolve("xmem.dll", ame::pe::ImportSymbol{.name = "XMemAllocatePhysicalPages"});
        const uint64_t free_pages = reg.resolve("xmem.dll", ame::pe::ImportSymbol{.name = "XMemFreePhysicalPages"});
        std::array<uint64_t, 3> pages{};
        uint64_t count = pages.size();
        if (!alloc || !callWin64<int32_t>(alloc, uint64_t{0}, &count, pages.data()) || count != pages.size())
        {
            std::fprintf(stderr, "[FAIL] XMemAllocatePhysicalPages\n");
            ++g_failures;
            return;
        }
        const auto blocks = makeBlocks(1, 65536);
        const auto packed = h.bcpack(1, blocks);
        constexpr uint16_t kOffset = 0x1230;
        auto r = h.memoryRequest(optBcpack(1) | kOptDestPhysical, packed, {});
        r.destination = reinterpret_cast<uint64_t>(pages.data());
        r.destination_page_offset = kOffset;
        r.destination_size = static_cast<uint32_t>(blocks.size());
        CHECK(h.run(h.memory_queue, r) == 0);
        std::vector<uint8_t> back(blocks.size());
        CHECK(ame::xbox::xmemCopyPhysical(pages.data(), kOffset, back.data(), back.size(), false));
        CHECK(back == blocks);

        // The same bytes from physical pages back to memory, uncompressed.
        std::vector<uint8_t> out(blocks.size());
        auto rs = h.memoryRequest(kOptSourcePhysical, {}, out);
        rs.source = reinterpret_cast<uint64_t>(pages.data());
        rs.source_offset = kOffset;
        rs.source_size = static_cast<uint32_t>(blocks.size());
        CHECK(h.run(h.memory_queue, rs) == 0);
        CHECK(out == blocks);
        callWin64<int32_t>(free_pages, uint64_t{pages.size()}, static_cast<const uint64_t*>(pages.data()));
        std::printf("[PASS] physical pages: BCPack into pages at offset 0x%X across 2 pages, pages as source\n",
                    kOffset);
    }

    std::vector<ame::xbox::XmemRange> g_remapped;

    // xmem reports the pages whose mapping changed and nothing else: mapping a page again to the frame it shows keeps
    // it (and is not reported), another frame, an unmap, or a frame freed since are changes.
    void checkRemapNotifications(const ame::xbox::HleRegistry& reg)
    {
        const uint64_t alloc = reg.resolve("xmem.dll", ame::pe::ImportSymbol{.name = "XMemAllocatePhysicalPages"});
        const uint64_t free_pages = reg.resolve("xmem.dll", ame::pe::ImportSymbol{.name = "XMemFreePhysicalPages"});
        const uint64_t map = reg.resolve("xmem.dll", ame::pe::ImportSymbol{.name = "XMemMapPhysicalPages"});
        const uint64_t valloc = reg.resolve("xmem.dll", ame::pe::ImportSymbol{.name = "XMemVirtualAlloc"});
        constexpr uint64_t kPage = 64 * 1024;
        constexpr uint32_t kMemReserve = 0x2000;
        constexpr uint32_t kMem64KPages = 0x20400000;
        constexpr uint32_t kPageReadWrite = 0x04;
        std::array<uint64_t, 4> pages{};
        uint64_t count = pages.size();
        if (!alloc || !map || !valloc || !callWin64<int32_t>(alloc, uint64_t{0}, &count, pages.data()) ||
            count != pages.size())
        {
            std::fprintf(stderr, "[FAIL] XMemAllocatePhysicalPages\n");
            ++g_failures;
            return;
        }
        const uint64_t va = callWin64<uint64_t>(valloc, uint64_t{0}, uint64_t{3 * kPage}, kMemReserve | kMem64KPages,
                                                uint64_t{0}, kPageReadWrite);
        CHECK(va != 0);
        if (va == 0)
        {
            return;
        }
        ame::xbox::xmemSetMappingChangeHook([](const ame::xbox::XmemRange* ranges, size_t n) {
            g_remapped.insert(g_remapped.end(), ranges, ranges + n);
        });
        auto map_pages = [&](uint64_t at, std::array<uint64_t, 3> frames) {
            g_remapped.clear();
            CHECK(callWin64<uint64_t>(map, at, uint64_t{frames.size()}, static_cast<const uint64_t*>(frames.data())) ==
                  at);
        };
        auto reported = [](std::initializer_list<ame::xbox::XmemRange> want) {
            return g_remapped.size() == want.size() &&
                   std::equal(want.begin(), want.end(), g_remapped.begin(), [](const auto& a, const auto& b) {
                       return a.va == b.va && a.size == b.size;
                   });
        };
        map_pages(va, {pages[0], pages[1], pages[2]});
        CHECK(reported({{va, 3 * kPage}}));
        auto* bytes = reinterpret_cast<uint8_t*>(va);
        bytes[kPage + 5] = 0x5A;
        map_pages(va, {pages[0], pages[1], pages[2]});
        CHECK(reported({}));
        CHECK(bytes[kPage + 5] == 0x5A);
        map_pages(va, {pages[0], pages[3], pages[2]});
        CHECK(reported({{va + kPage, kPage}}));
        // Freed and allocated again: the same frame number, other contents.
        uint64_t one = 1;
        callWin64<int32_t>(free_pages, uint64_t{1}, static_cast<const uint64_t*>(&pages[2]));
        CHECK(callWin64<int32_t>(alloc, uint64_t{0}, &one, &pages[2]) && one == 1);
        map_pages(va, {pages[0], pages[3], pages[2]});
        CHECK(reported({{va + 2 * kPage, kPage}}));
        g_remapped.clear();
        CHECK(callWin64<uint64_t>(map, va, uint64_t{3}, static_cast<const uint64_t*>(nullptr)) == va);
        CHECK(reported({{va, 3 * kPage}}));
        ame::xbox::xmemSetMappingChangeHook(nullptr);
        callWin64<int32_t>(free_pages, uint64_t{pages.size()}, static_cast<const uint64_t*>(pages.data()));
        std::printf("[PASS] xmem mapping changes: unchanged pages kept and not reported, changed, freed and "
                    "unmapped ones reported\n");
    }

    // The title's path: a file queue reading BCPack streams at an offset.
    void checkFileSource(Harness& h, const std::filesystem::path& dir)
    {
        const auto blocks = makeBlocks(5, 65536);
        const auto packed = h.bcpack(5, blocks);
        {
            std::ofstream f(dir / "bcpack.bin", std::ios::binary);
            const std::string pad(100, 'x');
            f.write(pad.data(), static_cast<std::streamsize>(pad.size()));
            f.write(reinterpret_cast<const char*>(packed.data()), static_cast<std::streamsize>(packed.size()));
        }
        void* file = nullptr;
        CHECK(callWin64<Hresult>(slot(h.factory, 4), h.factory, u"G:\\bcpack.bin", &kIidFileX, &file) == 0 && file);
        if (!file)
        {
            return;
        }
        std::vector<uint8_t> out(blocks.size());
        DstorageRequest r{};
        r.options = optBcpack(5);
        r.destination = reinterpret_cast<uint64_t>(out.data());
        r.destination_size = static_cast<uint32_t>(out.size());
        r.source = reinterpret_cast<uint64_t>(file);
        r.source_offset = 100;
        r.source_size = static_cast<uint32_t>(packed.size());
        CHECK(h.run(h.file_queue, r) == 0);
        CHECK(out == blocks);
        callWin64<uint32_t>(slot(file, 2), file);
        std::printf("[PASS] file source: BC5 BCPack stream at file offset 100\n");
    }

    struct FakeFence
    {
        const uint64_t* vtable;
        uint64_t value;
    };

    Hresult AME_WINABI fakeFenceSignal(FakeFence* self, uint64_t value)
    {
        self->value = value;
        return 0;
    }

    // Completion order, fences, EnqueueSetEvent, the error event and record, cancellation.
    void checkCompletion(Harness& h)
    {
        void* q = h.memory_queue;
        std::vector<uint8_t> src(4096, 0x5A);
        std::vector<uint8_t> dst(4096, 0);

        std::array<uint64_t, 11> fence_table{};
        fence_table[10] = reinterpret_cast<uint64_t>(&fakeFenceSignal);
        FakeFence fence{fence_table.data(), 0};

        const uint64_t create_event = h.kernelbase("CreateEventW");
        const uint64_t wait = h.kernelbase("WaitForSingleObject");
        const uint64_t close = h.kernelbase("CloseHandle");
        void* event = callWin64<void*>(create_event, static_cast<void*>(nullptr), 1, 0, static_cast<const char16_t*>(nullptr));
        CHECK(event != nullptr);

        // Nothing completes before Submit; then the copy, the fence and the event all happen.
        auto r = h.memoryRequest(0, src, dst);
        callWin64<void>(slot(q, 3), q, &r);
        callWin64<void>(slot(q, 4), q, h.status, 0u);
        callWin64<void>(slot(q, 5), q, static_cast<void*>(&fence), uint64_t{7});
        callWin64<void>(slot(q, 12), q, event);
        CHECK(!callWin64<bool>(slot(h.status, 3), h.status, 0u));
        CHECK(callWin64<Hresult>(slot(h.status, 4), h.status, 0u) == ame::xbox::kHrPending);
        CHECK(fence.value == 0 && dst[0] == 0);
        CHECK(callWin64<uint32_t>(wait, event, 0u) != 0);
        callWin64<void>(slot(q, 6), q);
        CHECK(callWin64<bool>(slot(h.status, 3), h.status, 0u));
        CHECK(callWin64<Hresult>(slot(h.status, 4), h.status, 0u) == 0);
        CHECK(fence.value == 7 && dst == src);
        CHECK(callWin64<uint32_t>(wait, event, 0u) == 0);

        // Unretrieved failures (the earlier error checks) make a new error event start set.
        void* error_event = callWin64<void*>(slot(q, 9), q);
        CHECK(error_event != nullptr);
        CHECK(callWin64<uint32_t>(wait, error_event, 0u) == 0);
        DstorageErrorRecord rec{};
        callWin64<void>(slot(q, 10), q, &rec);
        CHECK(rec.failure_count != 0);

        // A failure sets the error event; RetrieveErrorRecord reports it once and resets the event.
        CHECK(callWin64<uint32_t>(wait, error_event, 0u) != 0);
        std::vector<uint8_t> bad(16, 0xFF);
        CHECK(h.run(q, h.memoryRequest(kOptZlib, bad, dst)) == kHrDsZlibBadHeader);
        CHECK(callWin64<uint32_t>(wait, error_event, 0u) == 0);
        callWin64<void>(slot(q, 10), q, &rec);
        CHECK(rec.failure_count == 1 && rec.hr == kHrDsZlibBadHeader && rec.command_type == 0);
        CHECK(callWin64<uint32_t>(wait, error_event, 0u) != 0);
        callWin64<void>(slot(q, 10), q, &rec);
        CHECK(rec.failure_count == 0 && rec.command_type == -1);

        // Cancelled requests do not run and are not failures.
        std::fill(dst.begin(), dst.end(), 0);
        auto tagged = h.memoryRequest(0, src, dst);
        tagged.cancellation_tag = 0xAB12;
        callWin64<void>(slot(q, 3), q, &tagged);
        callWin64<void>(slot(q, 7), q, uint64_t{0xFF00}, uint64_t{0xAB00});
        callWin64<void>(slot(q, 4), q, h.status, 0u);
        callWin64<void>(slot(q, 6), q);
        CHECK(callWin64<Hresult>(slot(h.status, 4), h.status, 0u) == 0);
        CHECK(dst[0] == 0);
        callWin64<void>(slot(q, 10), q, &rec);
        CHECK(rec.failure_count == 0);

        callWin64<int32_t>(close, error_event);
        callWin64<int32_t>(close, event);
        std::printf("[PASS] completion: status before/after Submit, fence, EnqueueSetEvent, error event and record, "
                    "cancellation\n");
    }

    // Records when its Signal starts and returns; with `hold` set, Signal waits for it to clear. No syscalls: it
    // runs as guest code.
    std::atomic<uint32_t> g_signal_seq{0};

    struct OrderFence
    {
        const uint64_t* vtable;
        uint64_t value;
        std::atomic<uint32_t> entered{0};
        std::atomic<uint32_t> left{0};
        std::atomic<bool> hold{false};
    };

    Hresult AME_WINABI orderFenceSignal(OrderFence* self, uint64_t value)
    {
        self->entered.store(++g_signal_seq);
        while (self->hold.load())
        {
            __builtin_ia32_pause();
        }
        self->value = value;
        self->left.store(++g_signal_seq);
        return 0;
    }

    // Two threads submit one queue: the second batch runs only after the first one, so its fence signal cannot
    // overtake the first batch's.
    void checkConcurrentSubmit(Harness& h)
    {
        void* q = h.memory_queue;
        std::array<uint64_t, 11> fence_table{};
        fence_table[10] = reinterpret_cast<uint64_t>(&orderFenceSignal);
        OrderFence first{fence_table.data(), 0};
        OrderFence second{fence_table.data(), 0};
        first.hold.store(true);

        callWin64<void>(slot(q, 5), q, static_cast<void*>(&first), uint64_t{1});
        std::thread submit_first([&] { callWin64<void>(slot(q, 6), q); });
        while (first.entered.load() == 0)
        {
            std::this_thread::yield();
        }
        callWin64<void>(slot(q, 5), q, static_cast<void*>(&second), uint64_t{2});
        std::thread submit_second([&] { callWin64<void>(slot(q, 6), q); });
        // Give the second Submit time to overtake the first batch if it can.
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        CHECK(second.entered.load() == 0);
        first.hold.store(false);
        submit_first.join();
        submit_second.join();
        CHECK(first.value == 1 && second.value == 2);
        CHECK(second.entered.load() > first.left.load());
        std::printf("[PASS] concurrent Submit: one queue's batches run in submission order\n");
    }

    bool validBc7Block(const uint8_t* b)
    {
        return b[0] != 0; // mode 8 (no mode bit set) is reserved
    }

    bool validBc6hBlock(const uint8_t* b)
    {
        const uint32_t two = b[0] & 3;
        if (two < 2)
        {
            return true; // modes 1 and 2
        }
        const uint32_t five = b[0] & 0x1F;
        return five != 0x13 && five != 0x17 && five != 0x1B && five != 0x1F;
    }

    // The title's own requests (AME_DSTORAGE_DUMP output).
    void checkTitleSamples(Harness& h)
    {
        const char* dir = std::getenv("AME_BCPACK_SAMPLES");
        if (!dir || !*dir || !std::filesystem::is_directory(dir))
        {
            std::printf("[SKIP] title BCPack samples: set AME_BCPACK_SAMPLES to an AME_DSTORAGE_DUMP directory\n");
            return;
        }
        size_t checked = 0;
        size_t bytes = 0;
        std::array<size_t, 8> per_mode{};
        struct NativeTally
        {
            size_t ok_exact, ok_differs, incomplete_exact, incomplete_differs, rejected;
        };
        std::array<NativeTally, 8> native{};
        for (const auto& entry : std::filesystem::directory_iterator(dir))
        {
            unsigned long long options = 0;
            unsigned n = 0, src_size = 0, mid_size = 0, dst_size = 0;
            const std::string name = entry.path().filename().string();
            if (std::sscanf(name.c_str(), "%llx_%u_%u_%u_%u.bin", &options, &n, &src_size, &mid_size, &dst_size) != 5)
            {
                continue;
            }
            const auto bc = static_cast<uint32_t>((options >> 1) & 0xF);
            const auto mode = static_cast<uint32_t>((options >> 5) & 0xFFFF);
            std::ifstream f(entry.path(), std::ios::binary);
            std::vector<uint8_t> src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            if (src.size() != src_size)
            {
                continue;
            }
            std::vector<uint8_t> out(dst_size);
            auto r = h.memoryRequest(options & (kOptZlib | optBcpack(0xF) | optSwizzle(0xFFFF)), src, out);
            r.intermediate_size = mid_size;
            const Hresult hr = h.run(h.memory_queue, r);
            if (hr != 0)
            {
                std::fprintf(stderr, "[FAIL] %s: 0x%08X\n", name.c_str(), static_cast<uint32_t>(hr));
                ++g_failures;
                continue;
            }
            if (bc != 0 && mode == 0 && (options & kOptZlib) == 0)
            {
                // BCPack.dll is the reference: the request (native, or the DLL when native is unsure) and the native
                // decoder alone are compared with it.
                std::vector<uint8_t> reference(out.size());
                CHECK(ds::bcpackDecompressDll(bc, src, reference) == 0);
                if (out != reference)
                {
                    std::fprintf(stderr, "[FAIL] %s: request output differs from BCPack.dll\n", name.c_str());
                    ++g_failures;
                }
                const NativeResult nr = nativeVs(bc, src, reference);
                auto& tally = native[bc];
                if (nr.st == bcpack::Status::ok)
                {
                    ++(nr.exact ? tally.ok_exact : tally.ok_differs);
                    if (!nr.exact)
                    {
                        std::fprintf(stderr, "[FAIL] %s: native port claims success but differs\n", name.c_str());
                        ++g_failures;
                    }
                }
                else if (nr.st == bcpack::Status::incomplete_tables)
                {
                    ++(nr.exact ? tally.incomplete_exact : tally.incomplete_differs);
                }
                else
                {
                    ++tally.rejected;
                }
                // The codec's own round trip on the decoded blocks must be stable.
                const auto repacked = h.bcpack(bc, out);
                if (!repacked.empty())
                {
                    std::vector<uint8_t> again(out.size());
                    CHECK(ds::bcpackDecompress(bc, repacked, again) == 0);
                    CHECK(again == out);
                }
                size_t invalid = 0;
                for (size_t i = 0; i + 16 <= out.size(); i += 16)
                {
                    invalid += (bc == 7 && !validBc7Block(&out[i])) || (bc == 6 && !validBc6hBlock(&out[i]));
                }
                if (invalid)
                {
                    std::fprintf(stderr, "[FAIL] %s: %zu reserved-mode blocks\n", name.c_str(), invalid);
                    ++g_failures;
                }
            }
            if (const char* dec = std::getenv("AME_BCPACK_DECODED"); dec && *dec)
            {
                // The decoded bytes, for looking at them (scratch tooling).
                std::ofstream o(std::filesystem::path(dec) / (name + ".dec"), std::ios::binary);
                o.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
            }
            ++per_mode[bc];
            ++checked;
            bytes += out.size();
        }
        std::printf("[PASS] %zu title requests (%zu bytes) decoded; by BCPack mode:", checked, bytes);
        for (size_t i = 0; i < per_mode.size(); ++i)
        {
            std::printf(" %zu:%zu", i, per_mode[i]);
        }
        std::printf("\n");
        for (size_t i = 1; i < native.size(); ++i)
        {
            const auto& t = native[i];
            if (t.ok_exact + t.ok_differs + t.incomplete_exact + t.incomplete_differs + t.rejected == 0)
            {
                continue;
            }
            std::printf("[INFO] native port vs BCPack.dll, BCPack mode %zu: ok+exact %zu, ok+differs %zu, uncertain "
                        "but exact %zu, uncertain and differs %zu, rejected/unsupported %zu\n",
                        i, t.ok_exact, t.ok_differs, t.incomplete_exact, t.incomplete_differs, t.rejected);
        }
    }
} // namespace

int main(int argc, char** argv)
{
    if (!ame::platform::nativeExecAvailable())
    {
        std::printf("[SKIP] test_dstorage requires native syscall dispatch\n");
        return 0;
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    checkSwizzleStage();

    std::error_code ec;
    const std::filesystem::path ntdll_path = argc > 1 && argv[1] && argv[1][0] ? argv[1] : "";
    const std::filesystem::path system32 = ntdll_path.parent_path();
    if (ntdll_path.empty() || !std::filesystem::is_regular_file(ntdll_path, ec) ||
        !std::filesystem::is_regular_file(system32 / "BCPack.dll", ec))
    {
        std::printf("[SKIP] pass sysroot/Windows/System32/ntdll.dll (with BCPack.dll next to it)\n");
        return g_failures ? 1 : 0;
    }
    const std::filesystem::path volume_root = system32.parent_path().parent_path();
    const std::filesystem::path image_path(AME_SEH_WIN64_EXE);
    const std::filesystem::path title_dir = std::filesystem::path(AME_TEST_SCRATCH_DIR) / "title";
    std::filesystem::create_directories(title_dir, ec);

    ame::nt::WindowsRuntime rt;
    if (!rt.initialize())
    {
        std::fprintf(stderr, "[FAIL] windows_runtime::initialize failed\n");
        return 1;
    }
    rt.filesystem().mountDrive('C', volume_root);
    rt.filesystem().mountDrive('G', title_dir);
    rt.loader().setSysroot(volume_root);
    rt.filesystem().mountPath("C:\\Windows\\System32", system32);
    ame::nt::LdrTable::ProcessLaunchParams params{};
    params.image_path = "C:\\" + image_path.filename().string();
    params.command_line = params.image_path;
    params.current_directory = "C:\\";
    params.dll_path = "C:\\;C:\\Windows\\System32";
    rt.ldr().configureProcessParameters(params);

    std::string err;
    if (!rt.loadNtdll(ntdll_path, &err))
    {
        std::fprintf(stderr, "[FAIL] load_ntdll: %s\n", err.c_str());
        return 1;
    }
    auto* image = rt.loader().loadModule(image_path, {}, &err);
    if (!image)
    {
        std::fprintf(stderr, "[FAIL] load_module(%s): %s\n", image_path.string().c_str(), err.c_str());
        return 1;
    }
    rt.peb().image_base_address = image->base_va;
    if (!rt.bootstrapNtdll(image->base_va))
    {
        std::fprintf(stderr, "[FAIL] ntdll!LdrInitializeThunk bootstrap failed\n");
        return 1;
    }

    ame::xbox::HleEnvironment env{};
    env.memory = &rt.memory();
    env.filesystem = &rt.filesystem();
    env.resolve_guest_export = [&rt](std::string_view dll, std::string_view symbol) {
        return rt.findGuestExport(dll, symbol);
    };
    ame::xbox::hleConfigure(std::move(env));
    ame::xbox::HleRegistry reg;
    // BCPack.dll imports kernel32.dll, which only exists as the launcher's synthesized image.
    const auto on_demand = ame::xbox::HleRegistry::onDemandGuestImages(rt.filesystem(), "C:\\Windows\\System32");
    std::vector<const ame::pe::Image*> importers;
    for (const auto& img : on_demand)
    {
        importers.push_back(&img);
    }
    if (importers.empty() || reg.installGuestImages(rt.filesystem(), "C:\\Windows\\System32", importers, &err) == 0)
    {
        std::fprintf(stderr, "[FAIL] install_guest_images for BCPack.dll: %s\n", err.c_str());
        return 1;
    }

    Harness h{rt};
    const uint64_t get_factory = reg.resolve("XCRDAPI.dll", ame::pe::ImportSymbol{.name = "DStorageGetFactory"});
    CHECK(get_factory && callWin64<Hresult>(get_factory, &kIidFactoryX, &h.factory) == 0 && h.factory);
    if (!h.factory)
    {
        ame::xbox::hleShutdown();
        return 1;
    }
    h.memory_queue = h.createQueue(1, 2, "memory");
    h.file_queue = h.createQueue(0, 0, "file");
    CHECK(callWin64<Hresult>(slot(h.factory, 5), h.factory, 1u, "status", &kIidStatusArrayX, &h.status) == 0);

    // The first BCPack request loads BCPack.dll; its encoder makes the test streams.
    CHECK(rt.findGuestExport("BCPack.dll", "BCPackDecompress") == 0);
    std::vector<uint8_t> probe_out(64);
    CHECK(ds::bcpackDecompress(1, std::vector<uint8_t>(8), probe_out) != ame::xbox::kHrNotImpl);
    h.bcpack_compress = rt.findGuestExport("BCPack.dll", "BCPackCompress");
    if (!h.bcpack_compress)
    {
        std::fprintf(stderr, "[FAIL] BCPack.dll was not loaded\n");
        ame::xbox::hleShutdown();
        return 1;
    }
    std::printf("[PASS] BCPack.dll loaded on first use (BCPackCompress at 0x%016" PRIX64 ")\n", h.bcpack_compress);

    checkBcpack(h);
    checkSwizzledRequests(h);
    checkZlibErrors(h);
    checkPhysical(h, reg);
    checkRemapNotifications(reg);
    checkFileSource(h, title_dir);
    checkCompletion(h);
    checkConcurrentSubmit(h);
    checkTitleSamples(h);

    for (void* q : {h.memory_queue, h.file_queue})
    {
        callWin64<void>(slot(q, 8), q);
        callWin64<uint32_t>(slot(q, 2), q);
    }
    callWin64<uint32_t>(slot(h.status, 2), h.status);
    ame::xbox::hleShutdown();
    if (g_failures)
    {
        std::fprintf(stderr, "[FAIL] %d check(s) failed\n", g_failures);
        return 1;
    }
    return 0;
}
