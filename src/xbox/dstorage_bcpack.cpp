#include "xbox/dstorage_bcpack.hpp"

#include "xbox/dstorage_bcpack_tables.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <optional>
#include <utility>
#include <vector>

namespace ame::xbox::dstorage::bcpack
{
    namespace
    {
        namespace t = tables;

        constexpr uint32_t kL = 1u << 24;  // MDU_RANS_LOWER_LIMIT
        constexpr size_t kFeedWindow = 8;  // bytes the feeder hands out per clock
        constexpr size_t kMaxLanes = 16;

        bool legalEndState(uint32_t x)
        {
            return x == kL || x == kL >> 8 || x == kL >> 16;
        }

        struct Model
        {
            const uint16_t* base;
            const uint16_t* freq;
            const uint32_t* rf;
            const uint8_t* rs;
            const uint16_t* rn;
            // Segment thresholds: base[k] for the enabled segments 1..eab+1, 0x10000 (never reached) after.
            uint32_t thr[10];
        };

        const Model& modelFor(uint32_t eab, uint32_t q)
        {
            static const auto models = [] {
                std::array<Model, 9 * 16> m{};
                for (uint32_t e = 0; e < 9; ++e)
                {
                    for (uint32_t k = 0; k < 16; ++k)
                    {
                        const size_t at = (e * 16 + k) * 10;
                        Model& md = m[e * 16 + k];
                        md = {t::kBase + at, t::kFreq + at, t::kRf + at, t::kRs + at, t::kRn + at, {}};
                        for (uint32_t s = 0; s < 10; ++s)
                        {
                            md.thr[s] = s >= 1 && s < e + 2 ? md.base[s] : 0x10000u;
                        }
                    }
                }
                return m;
            }();
            return models[eab * 16 + q];
        }

        // Symbol for the low 16 state bits: the Verilog's comparator chain over the enabled segments (the bases
        // are non-decreasing, so the priority encoder is the count of thresholds reached), then the reciprocal
        // multiply.
        uint16_t inverse(const Model& m, uint16_t cf16)
        {
            const uint32_t cf = cf16;
            size_t seg = 0;
            for (size_t k = 1; k < 10; ++k)
            {
                seg += cf >= m.thr[k];
            }
            const uint32_t base_x = (1u << seg) >> 1;
            const uint32_t dist = (cf - m.base[seg] + m.rn[seg]) & 0xFFFF;
            const uint32_t steps = (((dist * m.rf[seg]) >> 15) >> m.rs[seg]) & 0x1FF;
            return static_cast<uint16_t>((base_x + steps) & 0x1FF);
        }

        // (freq, cumulative freq) of `sym`; slot 0 is reserved, so a symbol starting at 0 gets (f - 1, 1).
        std::pair<uint32_t, uint32_t> forward(const Model& m, uint16_t sym)
        {
            const uint32_t s = sym;
            const auto seg = static_cast<size_t>(std::bit_width(s));
            const uint32_t st = seg == 0 ? 0 : 1u << (seg - 1);
            const uint32_t fa = m.freq[seg];
            const uint32_t cfa = (m.base[seg] + fa * (s - st)) & 0xFFFF;
            if (cfa == 0)
            {
                return {(fa - 1) & 0xFFFF, 1};
            }
            return {fa, cfa};
        }

        uint32_t advance(const Model& m, uint32_t x, uint16_t sym)
        {
            const auto [f, cf] = forward(m, sym);
            return f * (x >> 16) + (x & 0xFFFF) - cf;
        }

        enum LaneState : uint8_t
        {
            kIdle,
            kHdr0,
            kHdr1,
            kHdr2,
            kProc,
            kDrain,
        };

        struct Lane
        {
            uint8_t ab{};
            uint32_t target{};
            LaneState state{kIdle};
            uint8_t ib{};
            bool ib_full{};
            uint16_t sym{};
            bool sym_full{};
            uint32_t in_rem{};
            uint32_t out_rem{};
            uint32_t p0{};
            uint32_t p1{};
            bool hdr3{};
            bool flush{};
            uint8_t q{};
            uint8_t eab{};
            const Model* m{};
            bool done{};
            bool go{true};
            bool stall{};
            uint32_t nsyms{};
            uint32_t final_state{};

            bool needByte() const
            {
                if (ib_full)
                {
                    return false;
                }
                return state == kHdr0 || state == kHdr1 || state == kHdr2 || (state == kProc && in_rem > 0);
            }
        };

        // Lane-major symbols: symbols[lane * target + i].
        struct LaneOutput
        {
            size_t lanes{};
            size_t target{};
            std::vector<uint16_t> symbols{};
            size_t consumed{};

            const uint16_t* lane(size_t i) const { return symbols.data() + i * target; }
        };

        // Phase 1 of one lane: header state machine, renormalisation, symbol decode. False on a header that
        // selects an alphabet wider than 9 bits.
        bool phase1(Lane& ln)
        {
            switch (ln.state)
            {
            case kIdle:
                if (ln.go)
                {
                    ln.go = false;
                    ln.state = kHdr0;
                    ln.out_rem = ln.target;
                    ln.p0 = 0;
                    ln.p1 = 0;
                }
                return true;
            case kHdr0:
                if (ln.ib_full)
                {
                    const uint8_t b = ln.ib;
                    ln.ib_full = false;
                    ln.in_rem = 0;
                    ln.state = kHdr1;
                    ln.q = b & 15;
                    ln.hdr3 = (b & 0x20) != 0;
                    ln.flush = (b & 0x10) != 0;
                    const int e = (ln.ab - (b >> 6)) & 15;
                    ln.eab = static_cast<uint8_t>(e < 10 ? e : 9);
                    if (ln.eab > 8)
                    {
                        return false;
                    }
                }
                return true;
            case kHdr1:
                if (ln.ib_full)
                {
                    ln.ib_full = false;
                    ln.m = &modelFor(ln.eab, ln.q);
                    if (ln.hdr3)
                    {
                        ln.in_rem = ln.ib;
                        ln.state = kHdr2;
                    }
                    else
                    {
                        ln.in_rem = ln.ib + 1u;
                        ln.state = kProc;
                    }
                }
                return true;
            case kHdr2:
                if (ln.ib_full)
                {
                    ln.ib_full = false;
                    ln.in_rem = ((uint32_t{ln.ib} << 8) | (ln.in_rem & 0xFF)) + 257;
                    ln.state = kProc;
                }
                return true;
            case kProc:
            case kDrain: break;
            }
            const LaneState st = ln.state;
            const bool will = st == kProc && ln.p0 < kL && ln.in_rem > 0 && ln.ib_full;
            const uint32_t x = will ? ((ln.p0 & 0xFFFFFF) << 8) | ln.ib : ln.p0;
            const bool nsf = x > kL && ln.out_rem > 0;
            if (nsf)
            {
                --ln.out_rem;
                ln.sym = inverse(*ln.m, static_cast<uint16_t>(x));
            }
            const uint32_t new_out = ln.out_rem;
            ln.p1 = x;
            ln.sym_full = nsf;
            if (st == kProc)
            {
                if (will)
                {
                    --ln.in_rem;
                    ln.ib_full = false;
                }
                if (ln.in_rem == 0)
                {
                    if (new_out > 0)
                    {
                        if (x == kL)
                        {
                            ln.state = kHdr0;
                            if (ln.flush)
                            {
                                ln.p1 = 0;
                            }
                        }
                        else
                        {
                            ln.state = kDrain;
                        }
                    }
                    else
                    {
                        ln.done = true;
                        ln.state = kIdle;
                        ln.final_state = nsf ? advance(*ln.m, x, ln.sym) : x;
                    }
                }
            }
            else if (x <= kL)
            {
                if (new_out > 0)
                {
                    ln.state = kHdr0;
                    if (ln.flush)
                    {
                        ln.p0 = 0;
                        ln.p1 = 0;
                    }
                }
                else
                {
                    ln.state = kIdle;
                    ln.done = true;
                    ln.final_state = nsf ? advance(*ln.m, x, ln.sym) : x;
                }
            }
            return true;
        }

        std::optional<LaneOutput> decodeLanes(std::span<const uint8_t> data, std::span<const uint8_t> alphabet_bits,
                                                size_t target)
        {
            const size_t n = alphabet_bits.size();
            if (n == 0 || n > kMaxLanes || target == 0 || target > UINT32_MAX / 2)
            {
                return std::nullopt;
            }
            LaneOutput out{.lanes = n, .target = target, .symbols = std::vector<uint16_t>(n * target)};
            std::array<Lane, kMaxLanes> lanes{};
            for (size_t i = 0; i < n; ++i)
            {
                lanes[i].ab = alphabet_bits[i];
                lanes[i].target = static_cast<uint32_t>(target);
                lanes[i].m = &modelFor(0, 0);
            }
            uint32_t slots = 0;
            size_t pos = 0;
            uint32_t exhausted = 0;
            const uint64_t max_cycles = 64 * (uint64_t{n} * target + data.size()) + 1000;
            uint64_t total_syms = 0;
            struct Progress
            {
                size_t pos;
                uint64_t syms;
                uint32_t states;
                bool operator==(const Progress&) const = default;
            };
            Progress last{SIZE_MAX, UINT64_MAX, UINT32_MAX};
            uint64_t last_change = 0;
            for (uint64_t cycle = 0; cycle < max_cycles;)
            {
                // Phase 0: forward update, feed, hand-off.
                size_t served = 0;
                for (size_t i = 0; i < n; ++i)
                {
                    Lane& ln = lanes[i];
                    const uint32_t bit = 1u << i;
                    const bool blocked_out = ln.sym_full && (slots & bit) != 0;
                    const bool need = ln.needByte();
                    bool valid = false;
                    uint8_t byte = 0;
                    if (need && !blocked_out && served < kFeedWindow && (exhausted & bit) == 0)
                    {
                        if (pos < data.size())
                        {
                            valid = true;
                            byte = data[pos];
                        }
                        else
                        {
                            exhausted |= bit;
                        }
                    }
                    ln.stall = (need && !valid) || blocked_out;
                    if (ln.stall)
                    {
                        continue;
                    }
                    if (ln.state == kProc || ln.state == kDrain)
                    {
                        ln.p0 = ln.sym_full ? advance(*ln.m, ln.p1, ln.sym) : ln.p1;
                    }
                    if (valid)
                    {
                        ln.ib = byte;
                        ln.ib_full = true;
                        ++pos;
                        ++served;
                    }
                    if (ln.sym_full)
                    {
                        slots |= bit;
                        out.symbols[i * target + ln.nsyms] = ln.sym;
                        ++ln.nsyms;
                        ++total_syms;
                        ln.sym_full = false;
                    }
                }
                // Phase 1, with the lockstep bookkeeping (slots do not change in phase 1).
                uint32_t active = 0;
                bool finished = true;
                uint32_t state_sum = 0;
                for (size_t i = 0; i < n; ++i)
                {
                    Lane& ln = lanes[i];
                    if (!ln.stall && !phase1(ln))
                    {
                        return std::nullopt;
                    }
                    const uint32_t bit = 1u << i;
                    if (!(ln.done && !ln.sym_full && (slots & bit) == 0))
                    {
                        active |= bit;
                    }
                    finished &= ln.done && !ln.sym_full;
                    state_sum += ln.state;
                }
                // The symbol vector is released once every active lane has handed over a symbol.
                if (slots != 0 && (slots & active) == active)
                {
                    slots = 0;
                }
                ++cycle;
                if (finished)
                {
                    for (size_t i = 0; i < n; ++i)
                    {
                        if (!legalEndState(lanes[i].final_state))
                        {
                            return std::nullopt;
                        }
                    }
                    if (std::any_of(data.begin() + static_cast<ptrdiff_t>(pos), data.end(),
                                    [](uint8_t b) { return b != 0; }))
                    {
                        return std::nullopt;
                    }
                    out.consumed = pos;
                    return out;
                }
                const Progress now{pos, total_syms, state_sum};
                if (now != last)
                {
                    last = now;
                    last_change = cycle;
                }
                else if (cycle - last_change > 64)
                {
                    return std::nullopt; // truncated stream or not this format
                }
            }
            return std::nullopt;
        }

        // Lane alphabet widths minus 1 (the Verilog's alphabet_bits).
        constexpr uint8_t kBc1AlphabetBits[12] = {7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7};
        constexpr uint8_t kBc3AlphabetBits[12] = {3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7};
        constexpr uint8_t kBc4AlphabetBits[12] = {7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5};
        constexpr uint8_t kBc5AlphabetBits[12] = {3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5};
        constexpr uint8_t kBc7AlphabetBits[16] = {3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4};

        // Two 4-bit symbols as one byte: `even` on bits 0, 2, 4, 6, `odd` on bits 1, 3, 5, 7.
        uint8_t interleave(uint16_t even, uint16_t odd)
        {
            uint8_t out = 0;
            for (int k = 0; k < 4; ++k)
            {
                out |= static_cast<uint8_t>(((even >> k) & 1) << (2 * k));
                out |= static_cast<uint8_t>(((odd >> k) & 1) << (2 * k + 1));
            }
            return out;
        }

        std::pair<uint16_t, uint16_t> deinterleave(uint8_t b)
        {
            uint16_t even = 0;
            uint16_t odd = 0;
            for (int k = 0; k < 4; ++k)
            {
                even |= static_cast<uint16_t>(((b >> (2 * k)) & 1) << k);
                odd |= static_cast<uint16_t>(((b >> (2 * k + 1)) & 1) << k);
            }
            return {even, odd};
        }

        // Zigzag code -> signed value: 0, 1, 2, 3, 4 -> 0, -1, +1, -2, +2.
        int32_t unzigzag(uint16_t v)
        {
            const int32_t s = v;
            return (s & 1) ? -((s + 1) >> 1) : s >> 1;
        }

        // Zigzag residual as an unsigned value modulo 2^bits.
        uint8_t residual(uint16_t v, uint32_t bits)
        {
            return static_cast<uint8_t>(unzigzag(v) & ((1 << bits) - 1));
        }

        // The record's references (endpoint, index) from the lane-0 value `d` and the lane-1 value `x`.
        std::pair<size_t, size_t> references(uint8_t d, uint8_t x)
        {
            return {static_cast<size_t>((x + unzigzag(d)) & 0xFF), x};
        }

        // Where reference `r` (0..255) of block `i` points: 0 is the zero state, r <= i a block of the chunk,
        // and r > i dictionary entry r - i - 1.
        struct Source
        {
            enum KindT : uint8_t
            {
                zero,
                block,
                dictionary,
            } kind;
            size_t index;
        };

        Source sourceOf(size_t i, size_t r)
        {
            if (r == 0)
            {
                return {Source::zero, 0};
            }
            if (r <= i)
            {
                return {Source::block, i - r};
            }
            return {Source::dictionary, r - i - 1};
        }

        void store16(uint8_t* p, uint16_t v)
        {
            std::memcpy(p, &v, 2);
        }

        void store32(uint8_t* p, uint32_t v)
        {
            std::memcpy(p, &v, 4);
        }

        constexpr uint32_t kBc1EndpointWidths[6] = {5, 6, 5, 5, 6, 5};
        // BC1 codes 0, 2, 3, 1 are positions 0..3 along the endpoint line.
        constexpr uint32_t kCodeToLine[4] = {0, 3, 1, 2};
        constexpr uint32_t kLineToCode[4] = {0, 2, 3, 1};

        uint32_t codesToLines(uint32_t w)
        {
            uint32_t out = 0;
            for (uint32_t p = 0; p < 16; ++p)
            {
                out |= kCodeToLine[(w >> (2 * p)) & 3] << (2 * p);
            }
            return out;
        }

        uint32_t linesToCodes(uint32_t l)
        {
            uint32_t out = 0;
            for (uint32_t p = 0; p < 16; ++p)
            {
                out |= kLineToCode[(l >> (2 * p)) & 3] << (2 * p);
            }
            return out;
        }

        uint32_t addLines(uint32_t a, uint32_t b)
        {
            uint32_t out = 0;
            for (uint32_t p = 0; p < 16; ++p)
            {
                out |= (((a >> (2 * p)) + (b >> (2 * p))) & 3) << (2 * p);
            }
            return out;
        }

        // Per quadrant (TL, TR, BL, BR) and symbol: the bits the symbol contributes to the 32-bit index word.
        const std::array<std::array<uint32_t, 256>, 4>& bc1QuadMasks()
        {
            static const auto masks = [] {
                constexpr uint32_t kOrigin[4][2] = {{0, 0}, {2, 0}, {0, 2}, {2, 2}};
                constexpr uint32_t kPixel[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
                std::array<std::array<uint32_t, 256>, 4> m{};
                for (size_t q = 0; q < 4; ++q)
                {
                    for (size_t s = 0; s < 256; ++s)
                    {
                        uint32_t w = 0;
                        for (size_t k = 0; k < 4; ++k)
                        {
                            const uint32_t x = kOrigin[q][0] + kPixel[k][0];
                            const uint32_t y = kOrigin[q][1] + kPixel[k][1];
                            w |= (t::kBc1Quads[s * 4 + k] & 3u) << (2 * (4 * y + x));
                        }
                        m[q][s] = w;
                    }
                }
                return m;
            }();
            return masks;
        }

        void assembleBc1(const LaneOutput& lanes, std::span<uint8_t> out, DecodeInfo& info)
        {
            const size_t n = lanes.target;
            const auto& masks = bc1QuadMasks();
            // References reach back at most 255 blocks: a 256-entry history ring.
            std::array<std::array<uint8_t, 6>, 256> fields{};
            std::array<bool, 256> uncertain{};
            std::array<uint32_t, 256> lines{};
            for (size_t i = 0; i < n; ++i)
            {
                const auto [d, x] = references(static_cast<uint8_t>(lanes.lane(0)[i]),
                                               static_cast<uint8_t>(lanes.lane(1)[i]));
                std::array<uint8_t, 6> pred{};
                bool tainted = false;
                if (d != 0 && d <= i)
                {
                    pred = fields[(i - d) & 255];
                    tainted = uncertain[(i - d) & 255];
                }
                else if (d > i)
                {
                    ++info.dictionary_refs;
                    const auto slot = static_cast<size_t>((static_cast<ptrdiff_t>(i) - static_cast<ptrdiff_t>(d)) & 255);
                    std::memcpy(pred.data(), &t::kBc1Window[slot * 6], 6);
                    tainted = !t::kBc1WindowFitted[slot];
                }
                std::array<uint8_t, 6> e{};
                for (size_t k = 0; k < 6; ++k)
                {
                    const int32_t m = (1 << kBc1EndpointWidths[k]) - 1;
                    e[k] = static_cast<uint8_t>((pred[k] + unzigzag(lanes.lane(2 + k)[i])) & m);
                }
                fields[i & 255] = e;
                const auto c0 = static_cast<uint16_t>(e[0] << 11 | e[1] << 5 | e[2]);
                const auto c1 = static_cast<uint16_t>(e[3] << 11 | e[4] << 5 | e[5]);
                const uint32_t res = masks[0][lanes.lane(8)[i] & 0xFF] | masks[1][lanes.lane(9)[i] & 0xFF] |
                                     masks[2][lanes.lane(10)[i] & 0xFF] | masks[3][lanes.lane(11)[i] & 0xFF];
                uint32_t ref_line = 0;
                bool ref_tainted = false;
                if (x != 0 && x <= i)
                {
                    ref_line = lines[(i - x) & 255];
                    ref_tainted = uncertain[(i - x) & 255];
                }
                else if (x > i)
                {
                    ref_tainted = true;
                }
                const uint32_t line = addLines(codesToLines(res), ref_line);
                lines[i & 255] = line;
                uncertain[i & 255] = tainted || ref_tainted;
                info.uncertain_blocks += uncertain[i & 255];
                uint8_t* o = out.data() + i * 8;
                store16(o, c0);
                store16(o + 2, c1);
                store32(o + 4, linesToCodes(line));
            }
        }

        // Alpha codes 0, 2..7, 1 are positions 0..7 along the line; colour codes as BC1.
        constexpr uint8_t kAlphaCode[8] = {0, 2, 3, 4, 5, 6, 7, 1};
        constexpr uint8_t kColourCode[4] = {0, 2, 3, 1};

        struct BcnLayout
        {
            uint32_t mode;         // DSTORAGE_BCPACK_MODE
            uint8_t ep_bits[8];    // endpoint fields (alpha e0 e1, then colour or a second alpha)
            size_t alpha_ix;       // 3-bit indices
            size_t colour_ix;      // 2-bit indices
            const t::BcnTables* tables;

            size_t endpoints() const { return static_cast<size_t>(std::count_if(ep_bits, ep_bits + 8, [](uint8_t b) { return b != 0; })); }
            size_t indices() const { return alpha_ix + colour_ix; }
        };

        const BcnLayout kBc3Layout{3, {8, 8, 5, 6, 5, 5, 6, 5}, 16, 16, &t::kBc3Tables};
        const BcnLayout kBc4Layout{4, {8, 8, 0, 0, 0, 0, 0, 0}, 16, 0, &t::kBc4Tables};
        const BcnLayout kBc5Layout{5, {8, 8, 8, 8, 0, 0, 0, 0}, 32, 0, &t::kBc5Tables};

        struct BcnState
        {
            uint8_t ep[8]{};
            uint8_t ix[32]{};
            uint8_t unknown_ep{};
            uint32_t unknown_ix{};
        };

        void packAlpha(uint8_t e0, uint8_t e1, const uint8_t* ix, uint8_t* out)
        {
            uint64_t v = uint64_t{static_cast<uint8_t>(e0 ^ 0x80)} | uint64_t{static_cast<uint8_t>(e1 ^ 0x80)} << 8;
            for (size_t p = 0; p < 16; ++p)
            {
                v |= uint64_t{kAlphaCode[ix[p] & 7]} << (16 + 3 * p);
            }
            std::memcpy(out, &v, 8);
        }

        void packColour(const uint8_t* ep, const uint8_t* ix, uint8_t* out)
        {
            const auto c0 = static_cast<uint16_t>(ep[0] << 11 | ep[1] << 5 | ep[2]);
            const auto c1 = static_cast<uint16_t>(ep[3] << 11 | ep[4] << 5 | ep[5]);
            uint32_t w = 0;
            for (size_t p = 0; p < 16; ++p)
            {
                w |= uint32_t{kColourCode[ix[p] & 3]} << (2 * p);
            }
            store16(out, c0);
            store16(out + 2, c1);
            store32(out + 4, w);
        }

        // The record of block i: references and residuals (endpoints and index ranks) before prediction.
        std::pair<size_t, size_t> bcnRecord(const BcnLayout& layout, const LaneOutput& lanes, size_t i,
                                             BcnState& st)
        {
            const t::BcnTables& tb = *layout.tables;
            auto pair = [&](size_t base, size_t k, uint16_t sym) {
                const size_t s = sym & 63;
                st.ix[base + 2 * k] = tb.pairs[s * 2];
                st.ix[base + 2 * k + 1] = tb.pairs[s * 2 + 1];
                if (!tb.pair_known[s])
                {
                    st.unknown_ix |= 3u << (base + 2 * k);
                }
            };
            if (layout.mode == 4)
            {
                const auto refs = references(static_cast<uint8_t>(lanes.lane(0)[i]), static_cast<uint8_t>(lanes.lane(1)[i]));
                st.ep[0] = residual(lanes.lane(2)[i], 8);
                st.ep[1] = residual(lanes.lane(3)[i], 8);
                for (size_t k = 0; k < 8; ++k)
                {
                    pair(0, k, lanes.lane(4 + k)[i]);
                }
                return refs;
            }
            auto eo = [&](size_t l) { return std::pair{lanes.lane(l)[2 * i], lanes.lane(l)[2 * i + 1]}; };
            const auto [d0, d1] = eo(0);
            const auto [x0, x1] = eo(1);
            const auto refs = references(interleave(d0, d1), interleave(x0, x1));
            if (layout.mode == 5)
            {
                for (size_t c = 0; c < 2; ++c)
                {
                    const auto [a, b] = eo(2 + c);
                    st.ep[2 * c] = residual(a, 8);
                    st.ep[2 * c + 1] = residual(b, 8);
                    for (size_t l = 0; l < 4; ++l)
                    {
                        const auto [pa, pb] = eo(4 + 4 * c + l);
                        pair(16 * c, 2 * l, pa);
                        pair(16 * c, 2 * l + 1, pb);
                    }
                }
                return refs;
            }
            const auto [a, b] = eo(2);
            st.ep[0] = residual(a, 8);
            st.ep[1] = residual(b, 8);
            for (size_t l = 0; l < 4; ++l)
            {
                const auto [pa, pb] = eo(3 + l);
                pair(0, 2 * l, pa);
                pair(0, 2 * l + 1, pb);
            }
            for (size_t c = 0; c < 3; ++c)
            {
                const auto [ca, cb] = eo(7 + c);
                st.ep[2 + c] = residual(ca, layout.ep_bits[2 + c]);
                st.ep[5 + c] = residual(cb, layout.ep_bits[5 + c]);
            }
            const auto [tl, tr] = eo(10);
            const auto [bl, br] = eo(11);
            const uint16_t quads[4] = {tl, tr, bl, br};
            constexpr size_t kPixel[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
            for (size_t q = 0; q < 4; ++q)
            {
                const size_t s = quads[q] & 255;
                const size_t ox = (q & 1) * 2;
                const size_t oy = (q >> 1) * 2;
                for (size_t k = 0; k < 4; ++k)
                {
                    const size_t p = 16 + 4 * (oy + kPixel[k][1]) + ox + kPixel[k][0];
                    st.ix[p] = tb.quads[s * 4 + k];
                    if (!tb.quad_known[s])
                    {
                        st.unknown_ix |= 1u << p;
                    }
                }
            }
            return refs;
        }

        void assembleBcn(const BcnLayout& layout, const LaneOutput& lanes, std::span<uint8_t> out,
                          DecodeInfo& info)
        {
            const size_t per = layout.mode == 4 ? 1 : 2;
            const size_t bb = per * 8;
            const size_t n = lanes.target / per;
            const size_t ne = layout.endpoints();
            const size_t ni = layout.indices();
            std::vector<BcnState> hist(256);
            const BcnState zero{};
            std::array<BcnState, 255> dictionary{};
            for (size_t k = 0; k < 255; ++k)
            {
                const auto& e = layout.tables->dictionary[k];
                std::memcpy(dictionary[k].ep, e.ep, 8);
                std::memcpy(dictionary[k].ix, e.ix, 32);
                dictionary[k].unknown_ep = e.unknown_ep;
                dictionary[k].unknown_ix = e.unknown_ix;
            }
            auto get = [&](Source s) -> const BcnState& {
                switch (s.kind)
                {
                case Source::zero: return zero;
                case Source::block: return hist[s.index & 255];
                case Source::dictionary: break;
                }
                return dictionary[s.index];
            };
            for (size_t i = 0; i < n; ++i)
            {
                BcnState st{};
                const auto [er, xr] = bcnRecord(layout, lanes, i, st);
                const Source es = sourceOf(i, er);
                const Source xs = sourceOf(i, xr);
                info.dictionary_refs += (es.kind == Source::dictionary) + (xs.kind == Source::dictionary);
                const BcnState& e = get(es);
                for (size_t k = 0; k < ne; ++k)
                {
                    const auto mask = static_cast<uint8_t>((1u << layout.ep_bits[k]) - 1);
                    st.ep[k] = static_cast<uint8_t>((st.ep[k] + e.ep[k]) & mask);
                }
                st.unknown_ep |= e.unknown_ep;
                const BcnState& x = get(xs);
                for (size_t p = 0; p < ni; ++p)
                {
                    const uint8_t m = p < layout.alpha_ix ? 7 : 3;
                    st.ix[p] = static_cast<uint8_t>((st.ix[p] + x.ix[p]) & m);
                }
                st.unknown_ix |= x.unknown_ix;
                info.uncertain_blocks += st.unknown_ep != 0 || st.unknown_ix != 0;
                uint8_t* o = out.data() + i * bb;
                if (layout.mode == 4)
                {
                    packAlpha(st.ep[0], st.ep[1], st.ix, o);
                }
                else if (layout.mode == 5)
                {
                    packAlpha(st.ep[0], st.ep[1], st.ix, o);
                    packAlpha(st.ep[2], st.ep[3], st.ix + 16, o + 8);
                }
                else
                {
                    packAlpha(st.ep[0], st.ep[1], st.ix, o);
                    packColour(st.ep + 2, st.ix + 16, o + 8);
                }
                hist[i & 255] = st;
            }
        }

        constexpr uint8_t kSubsets[8] = {3, 2, 3, 2, 1, 1, 1, 2};
        constexpr uint8_t kChannelBits[8][4] = {{4, 4, 4, 0}, {6, 6, 6, 0}, {5, 5, 5, 0}, {7, 7, 7, 0},
                                                {5, 5, 5, 6}, {7, 7, 7, 8}, {7, 7, 7, 7}, {5, 5, 5, 5}};
        constexpr uint8_t kIndexBits[8][2] = {{3, 0}, {3, 0}, {2, 0}, {2, 0}, {3, 2}, {2, 2}, {4, 0}, {2, 0}};
        constexpr uint8_t kPartitionBits[8] = {4, 6, 6, 6, 0, 0, 0, 6};
        constexpr uint8_t kAnchor2[64] = {15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
                                          15, 2,  8,  2,  2,  8,  8,  15, 2,  8,  2,  2,  8,  8,  2,  2,
                                          15, 15, 6,  8,  2,  8,  15, 15, 2,  8,  2,  2,  2,  15, 15, 6,
                                          6,  2,  6,  8,  15, 15, 2,  2,  15, 15, 15, 15, 15, 2,  2,  15};
        constexpr uint8_t kAnchor3a[64] = {3,  3,  15, 15, 8,  3,  15, 15, 8,  8,  6,  6,  6,  5,  3,  3,
                                           3,  3,  8,  15, 3,  3,  6,  10, 5,  8,  8,  6,  8,  5,  15, 15,
                                           8,  15, 3,  5,  6,  10, 8,  15, 15, 3,  15, 5,  15, 15, 15, 15,
                                           3,  15, 5,  5,  5,  8,  5,  10, 5,  10, 8,  13, 15, 12, 3,  3};
        constexpr uint8_t kAnchor3b[64] = {15, 8,  8,  3,  15, 15, 3,  8,  15, 15, 15, 15, 15, 15, 15, 8,
                                           15, 8,  15, 3,  15, 8,  15, 8,  3,  15, 6,  10, 15, 15, 10, 8,
                                           15, 3,  15, 10, 10, 8,  9,  10, 6,  15, 8,  15, 3,  6,  6,  8,
                                           15, 3,  15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3,  15, 15, 8};
        constexpr size_t kIndexLanes[2][4] = {{11, 12, 13, 14}, {6, 7, 8, 10}};

        struct Bc7Control
        {
            uint8_t mode;
            uint8_t partition;
            uint8_t rotation;
            uint8_t index_selection;

            size_t subsets() const { return kSubsets[mode]; }
            bool hasPbits() const { return mode == 0 || mode == 1 || mode == 3 || mode == 6 || mode == 7; }
            std::array<uint8_t, 4> precision() const
            {
                std::array<uint8_t, 4> p{kChannelBits[mode][0], kChannelBits[mode][1], kChannelBits[mode][2],
                                         kChannelBits[mode][3]};
                if (rotation != 0)
                {
                    std::swap(p[3], p[rotation - 1u]);
                }
                else if (hasPbits())
                {
                    ++p[0];
                }
                return p;
            }
            uint16_t anchors() const
            {
                const size_t part = partition & 63;
                switch (subsets())
                {
                case 2: return static_cast<uint16_t>(1 | 1 << kAnchor2[part]);
                case 3: return static_cast<uint16_t>(1 | 1 << kAnchor3a[part] | 1 << kAnchor3b[part]);
                default: return 1;
                }
            }
        };

        struct Bc7State
        {
            uint8_t subsets{};
            uint8_t ep[3][8]{}; // [subset][R0 R1 G0 G1 B0 B1 A0 A1], left-aligned to 8 bits
            uint8_t ix[2][16]{}; // [index set][pixel], left-aligned to 4 bits
        };

        struct Bc7Unknown
        {
            uint8_t ep[3]{};
            uint16_t ix[2]{};
            bool any() const { return ep[0] || ep[1] || ep[2] || ix[0] || ix[1]; }
        };

        // Lane holding the residuals of endpoint row `row` (the subset), channel `ch`; none for fields the
        // record does not carry.
        std::optional<size_t> endpointLane(size_t subsets, size_t row, size_t ch)
        {
            if ((row == 0 || row == 1) && ch == 3 && subsets == 3)
            {
                return std::nullopt;
            }
            if (row == 0)
            {
                return 2 + ch;
            }
            if (row == 1)
            {
                return 6 + ch;
            }
            if (row == 2)
            {
                if (ch == 0)
                {
                    return 10;
                }
                if (ch == 1 && subsets == 3)
                {
                    return 5;
                }
                if (ch == 2 && subsets == 3)
                {
                    return 9;
                }
            }
            return std::nullopt;
        }

        std::pair<uint16_t, uint16_t> indexPair(uint16_t sym, size_t row)
        {
            const auto [even, odd] = deinterleave(static_cast<uint8_t>(sym));
            return row < 3 ? std::pair{odd, even} : std::pair{even, odd};
        }

        struct BitWriter
        {
            uint64_t v[2]{};
            uint32_t at{};

            void put(uint32_t value, uint32_t n)
            {
                for (uint32_t k = 0; k < n; ++k, ++at)
                {
                    if (at < 128 && ((value >> k) & 1))
                    {
                        v[at / 64] |= uint64_t{1} << (at % 64);
                    }
                }
            }
        };

        std::array<size_t, 4> channelOrder(uint8_t rotation)
        {
            std::array<size_t, 4> o{0, 1, 2, 3};
            if (rotation != 0)
            {
                std::swap(o[3], o[rotation - 1u]);
            }
            return o;
        }

        void packBc7(Bc7Control c, const Bc7State& st, uint8_t* out)
        {
            const uint32_t mode = c.mode;
            const size_t subsets = c.subsets();
            const auto prec = c.precision();
            BitWriter w;
            w.put(1u << mode, mode + 1);
            w.put(c.partition, kPartitionBits[mode]);
            if (mode == 4 || mode == 5)
            {
                w.put(c.rotation, 2);
            }
            if (mode == 4)
            {
                w.put(c.index_selection, 1);
            }
            auto field = [&](size_t row, size_t col, uint8_t p) { return uint32_t{st.ep[row][col]} >> (8 - p); };
            for (const size_t ch : channelOrder(c.rotation))
            {
                const uint8_t p = prec[ch];
                if (p == 0)
                {
                    continue;
                }
                // Red's lowest bit is the p-bit, written after the colours.
                const uint32_t drop = ch == 0 && c.hasPbits();
                for (size_t e = 0; e < 2 * subsets; ++e)
                {
                    w.put(field(e / 2, 2 * ch + e % 2, p) >> drop, p - drop);
                }
            }
            if (mode == 1)
            {
                // One shared p-bit per subset.
                for (size_t row = 0; row < subsets; ++row)
                {
                    w.put(field(row, 0, prec[0]) & 1, 1);
                }
            }
            else if (c.hasPbits())
            {
                for (size_t e = 0; e < 2 * subsets; ++e)
                {
                    w.put(field(e / 2, e % 2, prec[0]) & 1, 1);
                }
            }
            const uint16_t anchors = c.anchors();
            auto set = [&](size_t s) {
                const uint32_t b = kIndexBits[mode][s];
                for (size_t p = 0; p < 16; ++p)
                {
                    const uint32_t n = b - ((anchors >> p) & 1);
                    w.put(uint32_t{st.ix[s][p]} >> (4 - b), n);
                }
            };
            if (mode == 4)
            {
                set(1);
                set(0);
            }
            else if (mode == 5)
            {
                set(0);
                set(1);
            }
            else
            {
                set(0);
            }
            std::memcpy(out, w.v, 16);
        }

        struct Bc7Ref
        {
            const Bc7State* state;
            const t::Bc7DictionaryEntry* known; // dictionary entries: known high bits per field
            const Bc7Unknown* unknown;           // blocks of the chunk
        };

        Bc7State applyBc7(Bc7Control c, const LaneOutput& lanes, size_t i, const Bc7Ref& er, const Bc7Ref& xr,
                            Bc7Unknown& unk)
        {
            const size_t subsets = c.subsets();
            const auto prec = c.precision();
            Bc7State st{};
            st.subsets = static_cast<uint8_t>(subsets);
            const size_t common = std::min<size_t>(subsets, er.state->subsets);
            const bool subsets_unknown = er.known && !er.known->subsets_known;
            for (size_t ch = 0; ch < 4; ++ch)
            {
                const uint8_t p = prec[ch];
                if (p == 0)
                {
                    continue;
                }
                for (size_t row = 0; row < subsets; ++row)
                {
                    const size_t from = row < common ? row : 0;
                    const auto lane_index = endpointLane(subsets, row, ch);
                    for (size_t e = 0; e < 2; ++e)
                    {
                        const size_t col = 2 * ch + e;
                        const uint8_t res = lane_index ? residual(lanes.lane(*lane_index)[2 * i + e], p) : 0;
                        const auto base = static_cast<uint8_t>(er.state->ep[from][col] >> (8 - p));
                        st.ep[row][col] =
                            static_cast<uint8_t>(((base + res) & (0xFFu >> (8 - p))) << (8 - p));
                        const bool bad = er.known ? er.known->ep_bits[from * 8 + col] < p || (subsets_unknown && row > 0)
                                                  : ((er.unknown->ep[from] >> col) & 1) != 0;
                        if (bad)
                        {
                            unk.ep[row] = static_cast<uint8_t>(unk.ep[row] | 1u << col);
                        }
                    }
                }
            }
            for (size_t set = 0; set < 2; ++set)
            {
                const uint8_t b = kIndexBits[c.mode][set];
                if (b == 0)
                {
                    continue;
                }
                for (size_t row = 0; row < 4; ++row)
                {
                    const size_t lane_index = kIndexLanes[set][row];
                    for (size_t half = 0; half < 2; ++half)
                    {
                        const auto [l, r] = indexPair(lanes.lane(lane_index)[2 * i + half], row);
                        const uint16_t codes[2] = {l, r};
                        for (size_t h = 0; h < 2; ++h)
                        {
                            const size_t p = 4 * row + 2 * half + h;
                            const uint8_t res = residual(codes[h], b);
                            const auto base = static_cast<uint8_t>(xr.state->ix[set][p] >> (4 - b));
                            st.ix[set][p] = static_cast<uint8_t>(((base + res) & (0xFu >> (4 - b))) << (4 - b));
                            const bool bad = xr.known ? xr.known->ix_bits[set * 16 + p] < b
                                                      : ((xr.unknown->ix[set] >> p) & 1) != 0;
                            if (bad)
                            {
                                unk.ix[set] = static_cast<uint16_t>(unk.ix[set] | 1u << p);
                            }
                        }
                    }
                }
            }
            return st;
        }

        void assembleBc7(const LaneOutput& lanes, std::span<uint8_t> out, DecodeInfo& info)
        {
            const size_t n = lanes.target / 2;
            std::vector<std::pair<Bc7State, Bc7Unknown>> hist(256);
            static const auto dictionary = [] {
                std::array<Bc7State, 255> d{};
                for (size_t k = 0; k < 255; ++k)
                {
                    const auto& e = t::kBc7Dictionary[k];
                    d[k].subsets = e.subsets;
                    std::memcpy(d[k].ep, e.ep, 24);
                    std::memcpy(d[k].ix, e.ix, 32);
                }
                return d;
            }();
            const Bc7State zero_state{};
            const Bc7Unknown zero_unknown{};
            const uint16_t* l0 = lanes.lane(0);
            const uint16_t* l1 = lanes.lane(1);
            const uint16_t* l15 = lanes.lane(15);
            for (size_t i = 0; i < n; ++i)
            {
                const auto [er, xr] = references(interleave(l0[2 * i], l0[2 * i + 1]), interleave(l1[2 * i], l1[2 * i + 1]));
                const size_t code = (size_t{l15[2 * i + 1]} & 15) << 5 | (l15[2 * i] & 31);
                const t::Bc7Control& tc = t::kBc7Control[code];
                if (!tc.valid)
                {
                    // Unknown header: nothing can be written, and later blocks referring to this one are unknown.
                    ++info.uncertain_blocks;
                    hist[i & 255] = {Bc7State{}, Bc7Unknown{{0xFF, 0xFF, 0xFF}, {0xFFFF, 0xFFFF}}};
                    continue;
                }
                const Bc7Control c{tc.mode, tc.partition, tc.rotation, tc.index_selection};
                const Source es = sourceOf(i, er);
                const Source xs = sourceOf(i, xr);
                info.dictionary_refs += (es.kind == Source::dictionary) + (xs.kind == Source::dictionary);
                auto pick = [&](Source s) -> Bc7Ref {
                    switch (s.kind)
                    {
                    case Source::zero: return {&zero_state, nullptr, &zero_unknown};
                    case Source::block: return {&hist[s.index & 255].first, nullptr, &hist[s.index & 255].second};
                    case Source::dictionary: break;
                    }
                    return {&dictionary[s.index], &t::kBc7Dictionary[s.index], &zero_unknown};
                };
                Bc7Unknown unk{};
                const Bc7State st = applyBc7(c, lanes, i, pick(es), pick(xs), unk);
                info.uncertain_blocks += unk.any();
                packBc7(c, st, out.data() + i * 16);
                hist[i & 255] = {st, unk};
            }
        }
    } // namespace

    Status decode(uint32_t mode, std::span<const uint8_t> packed, std::span<uint8_t> out, DecodeInfo* info)
    {
        DecodeInfo local{};
        DecodeInfo& di = info ? *info : local;
        di = {};
        std::span<const uint8_t> bits;
        size_t block_bytes = 16;
        switch (mode)
        {
        case 1:
            bits = kBc1AlphabetBits;
            block_bytes = 8;
            break;
        case 3: bits = kBc3AlphabetBits; break;
        case 4:
            bits = kBc4AlphabetBits;
            block_bytes = 8;
            break;
        case 5: bits = kBc5AlphabetBits; break;
        case 7: bits = kBc7AlphabetBits; break;
        default: return Status::unsupported; // BC2 has no BCPack lanes known; BC6H has no block rebuild
        }
        if (out.empty() || out.size() % block_bytes != 0)
        {
            return Status::invalid_stream;
        }
        // One symbol per lane per 8 unpacked bytes.
        const auto lanes = decodeLanes(packed, bits, out.size() / 8);
        if (!lanes)
        {
            return Status::invalid_stream;
        }
        di.consumed = lanes->consumed;
        switch (mode)
        {
        case 1: assembleBc1(*lanes, out, di); break;
        case 3: assembleBcn(kBc3Layout, *lanes, out, di); break;
        case 4: assembleBcn(kBc4Layout, *lanes, out, di); break;
        case 5: assembleBcn(kBc5Layout, *lanes, out, di); break;
        default: assembleBc7(*lanes, out, di); break;
        }
        return di.uncertain_blocks != 0 ? Status::incomplete_tables : Status::ok;
    }
} // namespace ame::xbox::dstorage::bcpack
