// XMA2 decoder: codebook invariants, half-IMDCT against the naive transforms,
// mixed-size reconstruction, crafted bitstreams, fuzzing, the reference vectors in tests/fixtures/xma2 (within
// 1 LSB of their reference decodes), and title assets from AME_XMA_SAMPLES (a directory of .xma files, skipped
// when unset; AME_XMA_WAV_OUT writes their decodes as WAVs).

#include "xbox/shape_xma.hpp"
#include "xbox/xma2.hpp"

#include "common/file_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#ifndef AME_XMA2_FIXTURES
#error "AME_XMA2_FIXTURES (tests/fixtures/xma2) must be defined"
#endif

namespace
{
    namespace xma2 = ame::xbox::xma2;
    namespace tables = ame::xbox::xma2::tables;

    int g_failures = 0;

#define CHECK(cond)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);                                     \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

    const tables::Codebook* const kBooks[] = {&tables::kScale, &tables::kScaleRl, &tables::kCoef0, &tables::kCoef1,
                                              &tables::kVec4,  &tables::kVec2,    &tables::kVec1};

    void testCodebooks()
    {
        const uint16_t counts[] = {121, 120, 272, 244, 127, 137, 101};
        const uint8_t max_lens[] = {19, 21, 21, 22, 14, 12, 11};
        for (size_t b = 0; b < std::size(kBooks); ++b)
        {
            const auto& book = *kBooks[b];
            std::vector<xma2::detail::Codeword> codes;
            CHECK(xma2::detail::buildCodes(book, codes));
            CHECK(book.count == counts[b]);
            CHECK(*std::max_element(book.lengths, book.lengths + book.count) == max_lens[b]);
            CHECK(book.max_len <= 22);
            // Kraft sum exactly 1 and no codeword a prefix of another.
            uint64_t kraft = 0;
            for (const auto& c : codes)
            {
                kraft += uint64_t{1} << (32 - c.len);
            }
            CHECK(kraft == (uint64_t{1} << 32));
            auto sorted = codes;
            std::sort(sorted.begin(), sorted.end(), [](const auto& x, const auto& y) {
                return (uint64_t{x.code} << (32 - x.len)) < (uint64_t{y.code} << (32 - y.len));
            });
            for (size_t i = 1; i < sorted.size(); ++i)
            {
                const uint64_t prev_end = (uint64_t{sorted[i - 1].code} + 1) << (32 - sorted[i - 1].len);
                CHECK(prev_end <= (uint64_t{sorted[i].code} << (32 - sorted[i].len)));
            }
            // Every decoded value appears once.
            std::map<int32_t, int> seen;
            for (const auto& c : codes)
            {
                ++seen[c.value];
            }
            CHECK(seen.size() == codes.size());
        }
        // 4.1: VEC4 values are the 126 nibble tuples with sum <= 5, VEC2 the 136 pairs with sum <= 15.
        std::vector<xma2::detail::Codeword> codes;
        xma2::detail::buildCodes(tables::kVec4, codes);
        for (const auto& c : codes)
        {
            const int v = c.value;
            CHECK(v == -1 || ((v >> 12) & 15) + ((v >> 8) & 15) + ((v >> 4) & 15) + (v & 15) <= 5);
        }
        xma2::detail::buildCodes(tables::kVec2, codes);
        for (const auto& c : codes)
        {
            CHECK(c.value == -1 || ((c.value >> 4) & 15) + (c.value & 15) <= 15);
        }
    }

    // Unnormalised DCT-IV in double.
    std::vector<double> dct4(const std::vector<double>& x)
    {
        const size_t n = x.size();
        std::vector<double> y(n);
        for (size_t m = 0; m < n; ++m)
        {
            double acc = 0;
            for (size_t k = 0; k < n; ++k)
            {
                acc += x[k] * std::cos(std::numbers::pi * (2.0 * k + 1) * (2.0 * m + 1) / (4.0 * n));
            }
            y[m] = acc;
        }
        return y;
    }

    void testImdct()
    {
        std::mt19937 rng(1);
        std::uniform_real_distribution<float> dist(-30000.0f, 30000.0f);
        for (const uint32_t n : {128u, 256u, 512u})
        {
            const double s = 1.0 / ((n / 2.0) * 32768.0);
            for (int trial = 0; trial < 4; ++trial)
            {
                std::vector<float> spec(n);
                std::vector<double> xd(n);
                for (uint32_t k = 0; k < n; ++k)
                {
                    spec[k] = dist(rng);
                    xd[k] = spec[k];
                }
                std::vector<float> out(n);
                xma2::detail::halfImdct(spec.data(), out.data(), n);
                const auto c = dct4(xd);
                double max_err1 = 0;
                double max_err2 = 0;
                double peak = 0;
                for (uint32_t i = 0; i < n; ++i)
                {
                    const double ref1 = s * c[n - 1 - i];
                    double y = 0;
                    for (uint32_t k = 0; k < n; ++k)
                    {
                        y += xd[k] * std::cos(std::numbers::pi / n * (n / 2.0 + i + 0.5 + n / 2.0) * (k + 0.5));
                    }
                    const double ref2 = -s * y;
                    max_err1 = std::max(max_err1, std::abs(out[i] - ref1));
                    max_err2 = std::max(max_err2, std::abs(out[i] - ref2));
                    peak = std::max(peak, std::abs(ref1));
                }
                // 10: float32 rounding, < 2e-5 * N relative to the output scale.
                CHECK(max_err1 < 1e-5 * peak);
                CHECK(max_err2 < 1e-5 * peak);
            }
        }
    }

    // Mixed tilings through the decoder's synthesis (half-IMDCT + butterfly) after the exact inverse of both.
    void testReconstruction()
    {
        const std::vector<std::vector<uint32_t>> tilings = {{512, 512}, {256, 256, 512}, {128, 128, 256, 512}, {512, 256, 128, 128, 512}};
        std::mt19937 rng(2);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        for (const auto& tiles : tilings)
        {
            uint32_t total = 0;
            for (uint32_t t : tiles)
            {
                total += t;
            }
            // Block i covers [p_i, p_i + N_i) of a buffer that starts with 256 samples of history.
            const uint32_t base = 256;
            std::vector<float> target(base + total + 256, 0.0f);
            for (uint32_t i = base; i < base + total - 256; ++i)
            {
                target[i] = dist(rng);
            }
            // Analysis: undo each boundary's butterfly (an orthogonal rotation per pair), then invert the transform.
            std::vector<float> buf = target;
            uint32_t prev = 512;
            uint32_t p = base;
            std::vector<std::pair<uint32_t, uint32_t>> blocks;
            for (uint32_t n : tiles)
            {
                const uint32_t w = std::min(prev, n);
                std::vector<double> win(w);
                for (uint32_t k = 0; k < w; ++k)
                {
                    win[k] = std::sin(std::numbers::pi * (k + 0.5) / (2.0 * w));
                }
                float* b = buf.data() + p - w / 2;
                for (uint32_t k = 0; k < w / 2; ++k)
                {
                    const double x = b[k];
                    const double y = b[w - 1 - k];
                    // Transpose of [[w1, -w0], [w0, w1]].
                    b[k] = static_cast<float>(x * win[w - 1 - k] + y * win[k]);
                    b[w - 1 - k] = static_cast<float>(-x * win[k] + y * win[w - 1 - k]);
                }
                blocks.emplace_back(p, n);
                prev = n;
                p += n;
            }
            std::vector<float> synth(target.size(), 0.0f);
            std::copy(buf.begin(), buf.begin() + base, synth.begin());
            std::copy(buf.begin() + base + total, buf.end(), synth.begin() + base + total);
            prev = 512;
            for (const auto& [pos, n] : blocks)
            {
                const double s = 1.0 / ((n / 2.0) * 32768.0);
                std::vector<double> h(n);
                for (uint32_t i = 0; i < n; ++i)
                {
                    h[i] = buf[pos + n - 1 - i] / s;
                }
                const auto x = dct4(h);
                std::vector<float> spec(n);
                for (uint32_t k = 0; k < n; ++k)
                {
                    spec[k] = static_cast<float>(x[k] / (n / 2.0));
                }
                xma2::detail::halfImdct(spec.data(), synth.data() + pos, n);
                const uint32_t w = std::min(prev, n);
                xma2::detail::overlapButterfly(synth.data() + pos - w / 2, w);
                prev = n;
            }
            double max_err = 0;
            for (uint32_t i = 0; i < base + total; ++i)
            {
                max_err = std::max(max_err, double(std::abs(synth[i] - target[i])));
            }
            CHECK(max_err < 1e-4);
        }
    }

    // Bitstream writer for crafted packets.
    struct BitWriter
    {
        std::vector<uint8_t> bytes;
        uint64_t pos = 0;

        void put(uint32_t v, uint32_t n)
        {
            for (uint32_t i = n; i-- > 0;)
            {
                if ((pos >> 3) >= bytes.size())
                {
                    bytes.push_back(0);
                }
                if ((v >> i) & 1)
                {
                    bytes[pos >> 3] |= static_cast<uint8_t>(0x80 >> (pos & 7));
                }
                ++pos;
            }
        }
        void putBitsFrom(const BitWriter& o)
        {
            for (uint64_t i = 0; i < o.pos; ++i)
            {
                put((o.bytes[i >> 3] >> (7 - (i & 7))) & 1, 1);
            }
        }
    };

    struct CodeIndex
    {
        std::map<int32_t, xma2::detail::Codeword> by_value;
        explicit CodeIndex(const tables::Codebook& book)
        {
            std::vector<xma2::detail::Codeword> codes;
            xma2::detail::buildCodes(book, codes);
            for (const auto& c : codes)
            {
                by_value[c.value] = c;
            }
        }
        void put(BitWriter& w, int32_t value) const
        {
            const auto& c = by_value.at(value);
            w.put(c.code, c.len);
        }
    };

    // A subframe for the crafted frame writer: integer coefficients (empty = not transmitted).
    struct CraftedChannelSubframe
    {
        std::vector<int32_t> coefs;
        bool read_sf{true}; // the cur_subframe > 0 scale factor bit
    };

    struct Crafted
    {
        const CodeIndex scale{tables::kScale};
        const CodeIndex coef0{tables::kCoef0};
        const CodeIndex vec4{tables::kVec4};
        const CodeIndex vec2{tables::kVec2};
        const CodeIndex vec1{tables::kVec1};
        xma2::detail::BandLayout bands{};

        Crafted()
        {
            xma2::detail::buildBandLayout(48000, bands);
        }

        // Coefficients as 4-vectors through VEC4/VEC2/VEC1, then COEF0 EOB.
        void putCoefs(BitWriter& w, const std::vector<int32_t>& coefs, uint32_t len) const
        {
            w.put(0, 1); // COEF0
            // Vectors until enough zeros switch the decoder to run-level mode (the coefficient layouts here never
            // need run-level codes after that), then EOB.
            uint32_t last = 0;
            for (uint32_t i = 0; i < coefs.size(); ++i)
            {
                if (coefs[i] != 0)
                {
                    last = i + 1;
                }
            }
            uint32_t zeros = 0;
            bool rl = false;
            uint32_t cur = 0;
            while (!rl && cur + 4 <= len)
            {
                uint32_t m[4];
                int32_t sgn[4];
                for (uint32_t j = 0; j < 4; ++j)
                {
                    const int32_t c = cur + j < coefs.size() ? coefs[cur + j] : 0;
                    m[j] = static_cast<uint32_t>(std::abs(c));
                    sgn[j] = c;
                }
                const uint32_t sum = m[0] + m[1] + m[2] + m[3];
                const bool fits4 = m[0] < 16 && m[1] < 16 && m[2] < 16 && m[3] < 16 && sum <= 5;
                if (fits4)
                {
                    vec4.put(w, static_cast<int32_t>((m[0] << 12) | (m[1] << 8) | (m[2] << 4) | m[3]));
                }
                else
                {
                    vec4.put(w, -1);
                    for (uint32_t h = 0; h < 2; ++h)
                    {
                        if (m[2 * h] + m[2 * h + 1] <= 15)
                        {
                            vec2.put(w, static_cast<int32_t>((m[2 * h] << 4) | m[2 * h + 1]));
                        }
                        else
                        {
                            vec2.put(w, -1);
                            for (uint32_t j = 0; j < 2; ++j)
                            {
                                vec1.put(w, static_cast<int32_t>(std::min<uint32_t>(m[2 * h + j], 99)));
                            }
                        }
                    }
                }
                for (uint32_t j = 0; j < 4; ++j)
                {
                    if (m[j] != 0)
                    {
                        w.put(sgn[j] > 0 ? 1 : 0, 1);
                        zeros = 0;
                    }
                    else if (++zeros > (len >> 8))
                    {
                        rl = true;
                    }
                }
                cur += 4;
            }
            if (rl && cur < last)
            {
                std::abort(); // the writer's coefficient layouts never need run-level codes
            }
            if (cur < len)
            {
                coef0.put(w, 1); // EOB
            }
        }

        // One subframe of the given channels (all at the same offset and length).
        void putSubframe(BitWriter& w, uint32_t len, const std::vector<CraftedChannelSubframe*>& part,
                          const std::vector<uint32_t>& cur_subframe, bool transform) const
        {
            const uint32_t table_idx = len == 512 ? 0 : len == 256 ? 1 : 2;
            const uint32_t num_bands = bands.num_sfb[table_idx];
            w.put(0, 1); // no extended header
            w.put(0, 1); // reserved
            if (part.size() == 2)
            {
                w.put(0, 1);
                if (transform)
                {
                    w.put(0, 1);
                    w.put(1, 1); // all bands
                }
                else
                {
                    w.put(1, 1);
                    w.put(0, 1);
                }
            }
            bool any = false;
            for (auto* c : part)
            {
                w.put(c->coefs.empty() ? 0 : 1, 1);
                any |= !c->coefs.empty();
            }
            if (any)
            {
                w.put(0, 1);  // num_vec_coeffs = len
                w.put(0, 6);  // quant_step 90
                if (part.size() == 2)
                {
                    w.put(0, 3); // mod_len
                    w.put(0, 1);
                    w.put(0, 1);
                }
                for (size_t i = 0; i < part.size(); ++i)
                {
                    bool read = true;
                    if (cur_subframe[i] != 0)
                    {
                        read = part[i]->read_sf;
                        w.put(read ? 1 : 0, 1);
                    }
                    if (read)
                    {
                        // The writer only reads new scale factors on a channel's first transmitted set (DPCM).
                        w.put(0, 2); // sf_step 1
                        for (uint32_t b = 0; b < num_bands; ++b)
                        {
                            scale.put(w, 0);
                        }
                    }
                }
            }
            for (auto* c : part)
            {
                if (!c->coefs.empty())
                {
                    putCoefs(w, c->coefs, len);
                }
            }
        }
    };

    // The frame's length field, tile header bits and DRC / trim header are supplied by `body`; this wraps it
    // into a frame of `total_bits` (padding with zeros), ending with the more_frames bit.
    BitWriter makeFrame(const BitWriter& body, uint32_t total_bits, bool more)
    {
        BitWriter f;
        f.put(total_bits, 15);
        f.putBitsFrom(body);
        if (f.pos + 1 > total_bits)
        {
            std::abort();
        }
        while (f.pos < total_bits - 1)
        {
            f.put(0, 1);
        }
        f.put(more ? 1 : 0, 1);
        return f;
    }

    std::vector<uint8_t> makePacket(uint32_t nbp, const std::vector<const BitWriter*>& parts, uint32_t fill_ones_from = 0)
    {
        BitWriter p;
        p.put(1, 6);
        p.put(nbp, 15);
        p.put(0, 3);
        p.put(0, 8);
        for (const auto* part : parts)
        {
            p.putBitsFrom(*part);
        }
        if (fill_ones_from)
        {
            while (p.pos < xma2::kPacketBytes * 8)
            {
                p.put(1, 1);
            }
        }
        p.bytes.resize(xma2::kPacketBytes, 0);
        return p.bytes;
    }

    // Expected channel output from the decoder's own synthesis for a channel's subframe list.
    struct ReferenceChannel
    {
        std::vector<float> out = std::vector<float>(768, 0.0f);
        uint32_t prev = 512;

        void subframe(uint32_t offset, uint32_t len, const std::vector<float>& spec)
        {
            std::vector<float> s(len, 0.0f);
            std::copy(spec.begin(), spec.begin() + std::min<size_t>(spec.size(), len), s.begin());
            xma2::detail::halfImdct(s.data(), out.data() + offset + 256, len);
            const uint32_t w = std::min(prev, len);
            xma2::detail::overlapButterfly(out.data() + offset + 256 - w / 2, w);
            prev = len;
        }
    };

    float gain90()
    {
        return static_cast<float>(std::pow(10.0, 90 / 20.0));
    }

    std::vector<float> scaled(const std::vector<int32_t>& coefs, float k = 1.0f)
    {
        std::vector<float> s(coefs.size());
        for (size_t i = 0; i < coefs.size(); ++i)
        {
            s[i] = static_cast<float>(coefs[i]) * k * gain90();
        }
        return s;
    }

    bool close(const float* a, const float* b, size_t n)
    {
        for (size_t i = 0; i < n; ++i)
        {
            if (std::abs(a[i] - b[i]) > 1e-6f + 1e-4f * std::abs(b[i]))
            {
                return false;
            }
        }
        return true;
    }

    // Mono: one 512 subframe with a positive and a negative coefficient (sign polarity), then a frame with
    // more than one padding bit, then a frame whose rest-of-packet tail is carried as padding and dropped by
    // the next packet's num_bits_prev_frame == 0.
    void testCraftedMono()
    {
        const Crafted cw;
        auto body = [&](const std::vector<int32_t>& coefs) {
            BitWriter b;
            b.put(1, 1); // fixed layout
            b.put(0, 1); // subframe_len 512
            b.put(0, 8); // DRC
            b.put(0, 1); // no trim
            CraftedChannelSubframe c{coefs};
            cw.putSubframe(b, 512, {&c}, {0}, false);
            return b;
        };
        const std::vector<int32_t> a = {3, 0, -2, 0, 1};
        const std::vector<int32_t> b = {0, 0, -1};
        const auto ba = body(a);
        const auto bb = body(b);
        const auto f1 = makeFrame(ba, static_cast<uint32_t>(15 + ba.pos + 1), true);
        const auto f2 = makeFrame(bb, static_cast<uint32_t>(15 + bb.pos + 37), true); // 36 padding bits
        const uint32_t used = static_cast<uint32_t>(f1.pos + f2.pos);
        const auto f3 = makeFrame(ba, 16352 - used - 10, true); // leaves 10 bits: carried, then discarded
        const auto p1 = makePacket(0, {&f1, &f2, &f3});
        const auto f4 = makeFrame(bb, static_cast<uint32_t>(15 + bb.pos + 1), false);
        const auto p2 = makePacket(0, {&f4}, 1);

        ReferenceChannel ref;
        std::vector<std::vector<float>> expected;
        for (const auto* c : {&a, &b, &a, &b})
        {
            ref.subframe(0, 512, scaled(*c));
            expected.emplace_back(ref.out.begin(), ref.out.begin() + 512);
            std::copy(ref.out.begin() + 512, ref.out.end(), ref.out.begin());
        }

        xma2::SubstreamDecoder dec(48000, 1);
        std::vector<std::vector<float>> got;
        auto on = [&](const xma2::Frame& f) { got.emplace_back(f.samples[0], f.samples[0] + 512); };
        CHECK(dec.decodePacket(std::span<const uint8_t, 2048>(p1.data(), 2048), on) == xma2::Status::ok);
        CHECK(dec.decodePacket(std::span<const uint8_t, 2048>(p2.data(), 2048), on) == xma2::Status::ok);
        CHECK(got.size() == 4);
        for (size_t i = 0; i < std::min(got.size(), expected.size()); ++i)
        {
            CHECK(close(got[i].data(), expected[i].data(), 512));
        }
        // Polarity: the negated spectrum must not match.
        ref = {};
        ref.subframe(0, 512, scaled(a, -1.0f));
        CHECK(!got.empty() && !close(got[0].data(), ref.out.data(), 512));
    }

    // Stereo: ch0 [256, 256], ch1 [128, 128, 256] (at_frontier retained across non-takers), a transformed joint
    // last subframe where only ch0 transmits (ch1 active through the group), and channels that decline scale
    // factors at cur_subframe > 0 without having transmitted before (zero scale factors).
    void testCraftedStereo()
    {
        const Crafted cw;
        BitWriter b;
        b.put(0, 1); // not fixed
        // step 1 (frontier 0, both at frontier): ch0 no, ch1 yes, len 128
        b.put(0, 1);
        b.put(1, 1);
        b.put(1, 1);
        b.put(1, 1);
        // step 2 (frontier back at 0, at_frontier 1): ch0 takes implicitly, len 256
        b.put(1, 1);
        b.put(0, 1);
        // step 3 (frontier 128, at_frontier 1): ch1 takes implicitly, len 128
        b.put(1, 1);
        b.put(1, 1);
        // step 4 (frontier 256, both): ch0 yes, ch1 yes, len 256
        b.put(1, 1);
        b.put(1, 1);
        b.put(1, 1);
        b.put(0, 1);
        b.put(0, 1); // post-processing transform: a == 0
        b.put(0, 8); // DRC
        b.put(0, 1); // no trim
        // Subframes in decode order: ch0 @0 256, ch1 @0 128, ch1 @128 128, both @256 256.
        CraftedChannelSubframe s0{{0, 2, 0, 1, 1}};
        CraftedChannelSubframe none{};
        cw.putSubframe(b, 256, {&s0}, {0}, false);
        cw.putSubframe(b, 128, {&none}, {0}, false);
        cw.putSubframe(b, 128, {&none}, {1}, false);
        CraftedChannelSubframe j0{{0, 0, 0, 3}};
        j0.read_sf = false; // ch0 cur 1: reuse_sf is true from subframe 0, so declining resamples them
        CraftedChannelSubframe j1{};
        j1.read_sf = false; // ch1 cur 2 never transmitted: reuse_sf is false and the scale factors are zero
        cw.putSubframe(b, 256, {&j0, &j1}, {1, 2}, true);

        const auto f = makeFrame(b, static_cast<uint32_t>(15 + b.pos + 1), false);
        const auto p = makePacket(0, {&f}, 1);

        ReferenceChannel r0, r1;
        r0.subframe(0, 256, scaled(s0.coefs));
        r1.subframe(0, 128, {});
        r1.subframe(128, 128, {});
        // Joint: L' = L - R, R' = L + R with R = 0; ch0 reuses its scale factors (all equal), ch1's are zero,
        // and every band of both gets exp = quant_step.
        r0.subframe(256, 256, scaled(j0.coefs));
        r1.subframe(256, 256, scaled(j0.coefs));

        xma2::SubstreamDecoder dec(48000, 2);
        std::vector<float> got[2];
        auto on = [&](const xma2::Frame& fr) {
            for (int c = 0; c < 2; ++c)
            {
                got[c].assign(fr.samples[c], fr.samples[c] + 512);
            }
        };
        CHECK(dec.decodePacket(std::span<const uint8_t, 2048>(p.data(), 2048), on) == xma2::Status::ok);
        CHECK(got[0].size() == 512 && got[1].size() == 512);
        if (got[0].size() == 512)
        {
            CHECK(close(got[0].data(), r0.out.data(), 512));
            CHECK(close(got[1].data(), r1.out.data(), 512));
        }
    }

    // A frame split across two packets through the carry buffer, then packet loss resynchronisation.
    void testCraftedCarry()
    {
        const Crafted cw;
        BitWriter body;
        body.put(1, 1);
        body.put(0, 1);
        body.put(0, 8);
        body.put(0, 1);
        CraftedChannelSubframe c{{1, -1}};
        cw.putSubframe(body, 512, {&c}, {0}, false);
        const auto big = makeFrame(body, 12000, true);
        const auto small = makeFrame(body, static_cast<uint32_t>(15 + body.pos + 1), false);
        // Packet 1: big frame, then a second big frame of which only 16352 - 12000 bits fit.
        BitWriter head, tail;
        for (uint64_t i = 0; i < big.pos; ++i)
        {
            ((i < 16352 - 12000) ? head : tail).put((big.bytes[i >> 3] >> (7 - (i & 7))) & 1, 1);
        }
        const auto p1 = makePacket(0, {&big, &head});
        const auto p2 = makePacket(static_cast<uint32_t>(tail.pos), {&tail, &small}, 1);
        int frames = 0;
        auto on = [&](const xma2::Frame&) { ++frames; };
        xma2::SubstreamDecoder dec(48000, 1);
        CHECK(dec.decodePacket(std::span<const uint8_t, 2048>(p1.data(), 2048), on) == xma2::Status::ok);
        CHECK(dec.decodePacket(std::span<const uint8_t, 2048>(p2.data(), 2048), on) == xma2::Status::ok);
        CHECK(frames == 3);
        // After a reset, packet 2 resynchronises at its first new frame and discards it (skip_frame).
        frames = 0;
        dec.reset();
        CHECK(dec.decodePacket(std::span<const uint8_t, 2048>(p2.data(), 2048), on) == xma2::Status::ok);
        CHECK(frames == 0);
    }


    // SHAPE_XMA_CONTEXT bit positions (shapexmacontext.h).
    void testShapeLayout()
    {
        ame::xbox::shape::XmaContext c{};
        c.size_read0 = 0xFFF;
        c.offset_write = 0x1F;
        c.size_read1 = 1;
        c.num_channels = 1;
        c.valid_write = 1;
        c.offset_read = 1;
        c.error_set = 1;
        c.current_buffer = 1;
        c.ptr_write = 0x12345678;
        c.write_buffer_offset_read = 0x1F;
        c.interrupt_when_done = 1;
        uint32_t w[16];
        std::memcpy(w, &c, sizeof(w));
        CHECK(w[0] == 0xF8000FFFu);
        CHECK(w[1] == 0xA0000001u);
        CHECK(w[2] == 0x80000001u);
        CHECK(w[4] == 0x80000000u);
        CHECK(w[7] == 0x12345678u);
        CHECK(w[9] == 0x8000001Fu);
    }

    // A fixture stream through an XMA context: two input buffers, an 8-block output ring drained by a reader
    // that advances writeBufferOffsetRead and sets validWrite, as a title does. The ring must carry the same
    // samples as the substream decoder.
    void testShapeEngine()
    {
        namespace shape = ame::xbox::shape;
        const auto file = ame::readFile(std::filesystem::path(AME_XMA2_FIXTURES) / "mono22.xma");
        xma2::StreamFormat fmt;
        std::span<const uint8_t> data;
        CHECK(file && xma2::parseRiff(*file, fmt, data));
        if (!file)
        {
            return;
        }
        std::vector<int16_t> expected;
        {
            xma2::SubstreamDecoder dec(fmt.sample_rate, 1);
            for (size_t i = 0; i < data.size() / 2048; ++i)
            {
                dec.decodePacket(std::span<const uint8_t, 2048>(data.data() + i * 2048, 2048), [&](const xma2::Frame& f) {
                    for (uint32_t k = 0; k < 512; ++k)
                    {
                        expected.push_back(xma2::toPcm16(f.samples[0][k]));
                    }
                });
            }
        }
        // APU memory: input at 0x10000 (buffer 0 = the first 3 packets, buffer 1 = the rest), output at 0x40000.
        std::vector<uint8_t> mem(0x50000, 0);
        const uint32_t packets = static_cast<uint32_t>(data.size() / 2048);
        std::memcpy(mem.data() + 0x10000, data.data(), data.size());
        shape::XmaContext ctx{};
        ctx.ptr_read0 = 0x10000;
        ctx.size_read0 = 3;
        ctx.ptr_read1 = 0x10000 + 3 * 2048;
        ctx.size_read1 = packets - 3;
        ctx.valid_buffer = 3;
        ctx.ptr_write = 0x40000;
        ctx.size_write = 8;
        ctx.valid_write = 1;
        ctx.num_subframes_to_decode = 4;
        ctx.sample_rate = 0;
        shape::XmaEngine engine(&ctx, 1, [&](uint32_t a, uint32_t n) -> uint8_t* {
            return a + uint64_t{n} <= mem.size() ? mem.data() + a : nullptr;
        });
        engine.setEnabled(0, true);
        std::vector<int16_t> got;
        bool switched = false;
        for (int frame = 0; frame < 4000; ++frame)
        {
            engine.processFrame();
            switched |= ctx.current_buffer == 1;
            // Drain two blocks per audio frame at most, like a slower consumer.
            for (int k = 0; k < 2; ++k)
            {
                const bool full = ctx.offset_write == ctx.write_buffer_offset_read && !ctx.valid_write;
                if (ctx.offset_write == ctx.write_buffer_offset_read && !full)
                {
                    break;
                }
                const int16_t* blk = reinterpret_cast<const int16_t*>(mem.data() + 0x40000 + ctx.write_buffer_offset_read * 256);
                got.insert(got.end(), blk, blk + 128);
                engine.incrementOutputRead(0, 1);
                ctx.valid_write = 1;
            }
        }
        CHECK(switched);
        CHECK(ctx.valid_buffer == 0);
        CHECK(ctx.error_set == 1);
        // Every complete subframe the stream decodes to reaches the ring, in order.
        CHECK(got.size() == expected.size());
        CHECK(std::equal(got.begin(), got.end(), expected.begin(), expected.begin() + std::min(got.size(), expected.size())));
    }

    // Walks an XMA2 single-substream packet array and returns the exact bit offset of each frame (matching
    // xma2defs.h GetXmaFrameBitPosition).
    std::vector<uint32_t> collectFrameBitOffsets(std::span<const uint8_t> data)
    {
        std::vector<uint32_t> offsets;
        const size_t packets = data.size() / xma2::kPacketBytes;
        for (size_t pkt = 0; pkt < packets;)
        {
            const uint8_t* p = data.data() + pkt * xma2::kPacketBytes;
            const xma2::PacketHeader h = xma2::readPacketHeader(p);
            uint32_t bit = 32 + h.num_bits_prev_frame;
            for (uint32_t f = 0; f < h.frame_count && bit + 15 <= xma2::kPacketBytes * 8; ++f)
            {
                const uint32_t byte_off = bit >> 3;
                const uint32_t bit_rem = bit & 7;
                uint32_t len = 0;
                if (bit_rem < 2)
                {
                    len = (((uint32_t{p[byte_off]} << 8) | p[byte_off + 1]) >> (1 - bit_rem)) & 0x7FFFu;
                }
                else
                {
                    len = (((uint32_t{p[byte_off]} << 16) | (uint32_t{p[byte_off + 1]} << 8) | p[byte_off + 2]) >>
                           (9 - bit_rem)) &
                          0x7FFFu;
                }
                if (len <= 15 || len == 0x7FFF)
                {
                    break;
                }
                offsets.push_back(static_cast<uint32_t>(pkt) * xma2::kPacketBytes * 8 + bit);
                bit += len;
            }
            pkt += 1 + h.packet_skip;
        }
        return offsets;
    }

    // Drains all available 256-byte output blocks from `ctx` into `out` (in int16_t units).
    void drainShapeRing(ame::xbox::shape::XmaEngine& engine, ame::xbox::shape::XmaContext& ctx,
                        const std::vector<uint8_t>& mem, uint32_t out_base, std::vector<int16_t>& out,
                        uint32_t max_blocks)
    {
        for (uint32_t k = 0; k < max_blocks; ++k)
        {
            const bool full = ctx.offset_write == ctx.write_buffer_offset_read && !ctx.valid_write;
            if (ctx.offset_write == ctx.write_buffer_offset_read && !full)
            {
                break;
            }
            const int16_t* blk =
                reinterpret_cast<const int16_t*>(mem.data() + out_base + ctx.write_buffer_offset_read * 256);
            out.insert(out.end(), blk, blk + 128);
            engine.incrementOutputRead(0, 1);
            ctx.valid_write = 1;
        }
    }

    // Stereo output layout (interleaved L/R 16-bit samples across 2-block stereo subframes, including ring wrap)
    // and split-frame recovery across an initially-invalid buffer 1 boundary.
    void testShapeStereoAndSplitRecovery()
    {
        namespace shape = ame::xbox::shape;
        const auto file = ame::readFile(std::filesystem::path(AME_XMA2_FIXTURES) / "stereo48_b2.xma");
        xma2::StreamFormat fmt;
        std::span<const uint8_t> data;
        CHECK(file && xma2::parseRiff(*file, fmt, data));
        if (!file)
        {
            return;
        }
        std::vector<int16_t> expected;
        {
            xma2::SubstreamDecoder dec(fmt.sample_rate, 2);
            for (size_t i = 0; i < data.size() / 2048; ++i)
            {
                dec.decodePacket(std::span<const uint8_t, 2048>(data.data() + i * 2048, 2048), [&](const xma2::Frame& f) {
                    for (uint32_t k = 0; k < 512; ++k)
                    {
                        expected.push_back(xma2::toPcm16(f.samples[0][k]));
                        expected.push_back(xma2::toPcm16(f.samples[1][k]));
                    }
                });
            }
        }
        const uint32_t packets = static_cast<uint32_t>(data.size() / 2048);
        std::vector<uint8_t> mem(0x40000 + data.size(), 0);
        std::memcpy(mem.data() + 0x10000, data.data(), data.size());

        shape::XmaContext ctx{};
        ctx.ptr_read0 = 0x10000;
        ctx.size_read0 = 2; // intentionally split mid-stream across buffer 0 -> buffer 1
        ctx.ptr_read1 = 0x10000 + 2 * 2048;
        ctx.size_read1 = packets - 2;
        ctx.valid_buffer = 1; // buffer 1 starts invalid to exercise boundary error + resume
        ctx.ptr_write = 0x4000;
        ctx.size_write = 7; // odd number of 256-byte blocks forces stereo 2-block wrap-around
        ctx.valid_write = 1;
        ctx.num_subframes_to_decode = 2;
        ctx.sample_rate = 3; // 48 kHz
        ctx.num_channels = 1; // stereo

        shape::XmaEngine engine(&ctx, 1, [&](uint32_t a, uint32_t n) -> uint8_t* {
            return a + uint64_t{n} <= mem.size() ? mem.data() + a : nullptr;
        });
        engine.setEnabled(0, true);
        std::vector<int16_t> got;
        bool saw_boundary_stall = false;
        for (int frame = 0; frame < 4000; ++frame)
        {
            engine.processFrame();
            drainShapeRing(engine, ctx, mem, 0x4000, got, 4);
            if (!saw_boundary_stall && ctx.error_set)
            {
                saw_boundary_stall = true;
                CHECK(ctx.error_status == shape::kXmaErrorFrameCrossesInvalidReadBuffer ||
                      ctx.error_status == shape::kXmaErrorReadBufferInvalid);
                ctx.error_set = 0;
                ctx.error_status = 0;
                ctx.valid_buffer = ctx.valid_buffer | 2u; // supply buffer 1
            }
        }
        CHECK(saw_boundary_stall);
        CHECK(ctx.valid_buffer == 0);
        CHECK(got.size() == expected.size());
        CHECK(std::equal(got.begin(), got.end(), expected.begin(),
                         expected.begin() + std::min(got.size(), expected.size())));
    }

    // SHAPE XMA hardware loops: finite loop count with loopSubframeSkip and loopSubframeEnd, infinite loop (255)
    // with priming skip=4 and dynamic exit by clearing numLoops, single-frame loop, and 0-output infinite guard.
    void testShapeLoops()
    {
        namespace shape = ame::xbox::shape;
        const auto file = ame::readFile(std::filesystem::path(AME_XMA2_FIXTURES) / "mono22.xma");
        xma2::StreamFormat fmt;
        std::span<const uint8_t> data;
        CHECK(file && xma2::parseRiff(*file, fmt, data));
        if (!file)
        {
            return;
        }
        const auto offsets = collectFrameBitOffsets(data);
        CHECK(offsets.size() >= 12);
        if (offsets.size() < 12)
        {
            return;
        }
        const uint32_t packets = static_cast<uint32_t>(data.size() / 2048);
        std::vector<uint8_t> mem(0x40000 + data.size(), 0);
        std::memcpy(mem.data() + 0x10000, data.data(), data.size());
        auto map = [&](uint32_t a, uint32_t n) -> uint8_t* {
            return a + uint64_t{n} <= mem.size() ? mem.data() + a : nullptr;
        };

        // 1. Finite loop: numLoops = 2, frames [2..5], loopSubframeSkip = 1, loopSubframeEnd = 2.
        {
            const uint32_t loop_start_frame = 2;
            const uint32_t loop_end_frame = 5;
            const uint32_t skip = 1;
            const uint32_t sf_end = 2; // inclusive -> 3 subframes on loop-end frame
            const uint32_t loops = 2;

            shape::XmaContext ctx{};
            ctx.ptr_read0 = 0x10000;
            ctx.size_read0 = packets;
            ctx.valid_buffer = 1;
            ctx.ptr_write = 0x4000;
            ctx.size_write = 8;
            ctx.valid_write = 1;
            ctx.num_subframes_to_decode = 4;
            ctx.num_loops = loops;
            ctx.loop_start_offset = offsets[loop_start_frame];
            ctx.loop_end_offset = offsets[loop_end_frame];
            ctx.loop_subframe_skip = skip;
            ctx.loop_subframe_end = sf_end;

            shape::XmaEngine engine(&ctx, 1, map);
            engine.setEnabled(0, true);
            std::vector<int16_t> got;
            for (int frame = 0; frame < 4000; ++frame)
            {
                engine.processFrame();
                drainShapeRing(engine, ctx, mem, 0x4000, got, 4);
            }
            CHECK(ctx.num_loops == 0);
            CHECK(ctx.valid_buffer == 0);

            // Expected subframes:
            //   Initial pass: frames 0..4 (5*4=20 sf) + frame 5 truncated to sf 0..2 (3 sf) = 23 sf
            //   Loop rep 1:   frame 2 (4-1=3 sf) + frames 3..4 (8 sf) + frame 5 truncated (3 sf) = 14 sf
            //   Loop rep 2 (numLoops==0 at end): frame 2 (3 sf) + frames 3..end (full, including all 4 sf of frame 5)
            const uint32_t total_frames = static_cast<uint32_t>(offsets.size());
            const uint32_t expected_subframes =
                (loop_end_frame * 4 + (sf_end + 1)) +
                (loops - 1) * ((loop_end_frame - loop_start_frame) * 4 - skip + (sf_end + 1)) +
                ((total_frames - loop_start_frame) * 4 - skip);
            CHECK(got.size() == size_t{expected_subframes} * 128);
        }

        // 2. Infinite loop (255) with priming skip = 4, loopSubframeEnd = 3: repeated iterations must match
        //    bit-for-bit after priming, and clearing numLoops to 0 via update() must exit cleanly.
        {
            const uint32_t prime_frame = 1;
            const uint32_t loop_end_frame = 4;
            const uint32_t body_subframes = (loop_end_frame - prime_frame) * 4; // 3 frames = 12 subframes

            shape::XmaContext ctx{};
            ctx.ptr_read0 = 0x10000;
            ctx.size_read0 = packets;
            ctx.valid_buffer = 1;
            ctx.ptr_write = 0x4000;
            ctx.size_write = 8;
            ctx.valid_write = 1;
            ctx.num_subframes_to_decode = 4;
            ctx.num_loops = shape::kXmaInfiniteLoopCount;
            ctx.loop_start_offset = offsets[prime_frame];
            ctx.loop_end_offset = offsets[loop_end_frame];
            ctx.loop_subframe_skip = 4; // skip priming frame completely
            ctx.loop_subframe_end = 3;  // all 4 subframes of loop_end_frame

            shape::XmaEngine engine(&ctx, 1, map);
            engine.setEnabled(0, true);
            std::vector<int16_t> got;
            // Decode initial intro (frames 0..4 = 20 subframes) plus 5 full loop iterations (60 subframes).
            const size_t target_samples = size_t{20 + 5 * body_subframes} * 128;
            for (int frame = 0; frame < 400 && got.size() < target_samples; ++frame)
            {
                engine.processFrame();
                drainShapeRing(engine, ctx, mem, 0x4000, got, 4);
            }
            CHECK(ctx.num_loops == shape::kXmaInfiniteLoopCount);
            CHECK(ctx.valid_buffer == 1);
            CHECK(got.size() >= target_samples);
            // Because skip=4 primes the overlap-add tail identically every iteration, loop iterations 1..4 must
            // be bit-identical to each other!
            if (got.size() >= target_samples)
            {
                const size_t intro = 20 * 128;
                const size_t body = size_t{body_subframes} * 128;
                CHECK(std::equal(got.begin() + static_cast<ptrdiff_t>(intro),
                                 got.begin() + static_cast<ptrdiff_t>(intro + body),
                                 got.begin() + static_cast<ptrdiff_t>(intro + body)));
                CHECK(std::equal(got.begin() + static_cast<ptrdiff_t>(intro),
                                 got.begin() + static_cast<ptrdiff_t>(intro + body),
                                 got.begin() + static_cast<ptrdiff_t>(intro + 2 * body)));
            }
            // Dynamically clear num_loops = 0: the stream must leave the loop and consume the buffer.
            shape::XmaContext stop_loop{};
            stop_loop.num_loops = 0;
            engine.update(0, shape::kXmaUpdateNumLoops, stop_loop);
            for (int frame = 0; frame < 4000; ++frame)
            {
                engine.processFrame();
                drainShapeRing(engine, ctx, mem, 0x4000, got, 4);
            }
            CHECK(ctx.num_loops == 0);
            CHECK(ctx.valid_buffer == 0);
        }

        // 3. Single-frame loop (loopStartOffset == loopEndOffset) with skip = 1, end = 2 (2 subframes/iter).
        {
            const uint32_t f = 3;
            shape::XmaContext ctx{};
            ctx.ptr_read0 = 0x10000;
            ctx.size_read0 = packets;
            ctx.valid_buffer = 1;
            ctx.ptr_write = 0x4000;
            ctx.size_write = 8;
            ctx.valid_write = 1;
            ctx.num_subframes_to_decode = 4;
            ctx.num_loops = 3;
            ctx.loop_start_offset = offsets[f];
            ctx.loop_end_offset = offsets[f];
            ctx.loop_subframe_skip = 1;
            ctx.loop_subframe_end = 2;

            shape::XmaEngine engine(&ctx, 1, map);
            engine.setEnabled(0, true);
            std::vector<int16_t> got;
            for (int frame = 0; frame < 4000; ++frame)
            {
                engine.processFrame();
                drainShapeRing(engine, ctx, mem, 0x4000, got, 4);
            }
            CHECK(ctx.num_loops == 0);
            CHECK(ctx.valid_buffer == 0);
            // Initial: frames 0..2 (12 sf) + frame 3 sf 0..2 (3 sf) = 15 sf
            // Rep 1 & Rep 2: frame 3 sf 1..2 (2 sf each) = 4 sf
            // Rep 3 (numLoops==0): frame 3 sf 1..3 (3 sf) + frames 4..end
            const uint32_t total_frames = static_cast<uint32_t>(offsets.size());
            const uint32_t expected_subframes = (f * 4 + 3) + 2 * 2 + (3 + (total_frames - f - 1) * 4);
            CHECK(got.size() == size_t{expected_subframes} * 128);
        }

        // 4. Pathological 0-output infinite loop must not hang processFrame().
        {
            shape::XmaContext ctx{};
            ctx.ptr_read0 = 0x10000;
            ctx.size_read0 = packets;
            ctx.valid_buffer = 1;
            ctx.ptr_write = 0x4000;
            ctx.size_write = 8;
            ctx.valid_write = 1;
            ctx.num_subframes_to_decode = 4;
            ctx.num_loops = shape::kXmaInfiniteLoopCount;
            ctx.loop_start_offset = offsets[0];
            ctx.loop_end_offset = offsets[0];
            ctx.loop_subframe_skip = 4;
            ctx.loop_subframe_end = 0;

            shape::XmaEngine engine(&ctx, 1, map);
            engine.setEnabled(0, true);
            engine.processFrame();
            CHECK(ctx.num_loops == shape::kXmaInfiniteLoopCount);
        }
    }

    struct PcmWav
    {
        uint32_t channels{};
        std::vector<int16_t> samples;
    };

    bool readPcmWav(const std::filesystem::path& path, PcmWav& out)
    {
        const auto file = ame::readFile(path);
        if (!file || file->size() < 12)
        {
            return false;
        }
        const auto& d = *file;
        for (size_t off = 12; off + 8 <= d.size();)
        {
            uint32_t size;
            std::memcpy(&size, d.data() + off + 4, 4);
            if (std::memcmp(d.data() + off, "fmt ", 4) == 0)
            {
                uint16_t ch;
                std::memcpy(&ch, d.data() + off + 10, 2);
                out.channels = ch;
            }
            else if (std::memcmp(d.data() + off, "data", 4) == 0)
            {
                out.samples.resize(std::min<size_t>(size, d.size() - off - 8) / 2);
                std::memcpy(out.samples.data(), d.data() + off + 8, out.samples.size() * 2);
            }
            off += 8 + size + (size & 1);
        }
        return out.channels != 0;
    }

    bool decodeFile(const std::filesystem::path& path, xma2::StreamFormat& fmt, std::vector<float>& pcm, xma2::Status& st)
    {
        const auto file = ame::readFile(path);
        std::span<const uint8_t> data;
        if (!file || !xma2::parseRiff(*file, fmt, data))
        {
            return false;
        }
        st = xma2::decodeStream(fmt, data, pcm);
        return true;
    }

    void writeWav(const std::filesystem::path& path, const std::vector<float>& pcm, uint32_t channels, uint32_t rate)
    {
        std::vector<int16_t> s(pcm.size());
        std::transform(pcm.begin(), pcm.end(), s.begin(), xma2::toPcm16);
        auto header = ame::xbox::wavHeader(ame::xbox::kWaveFormatPcm, static_cast<uint16_t>(channels), rate, 16,
                                            static_cast<uint32_t>(s.size() * 2));
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
        f.write(reinterpret_cast<const char*>(s.data()), static_cast<std::streamsize>(s.size() * 2));
    }

    bool allFinite(const std::vector<float>& pcm, float limit)
    {
        return std::all_of(pcm.begin(), pcm.end(), [&](float v) { return std::isfinite(v) && std::abs(v) <= limit; });
    }

    void testFixtures()
    {
        const std::filesystem::path dir = AME_XMA2_FIXTURES;
        for (const char* name : {"tiny48", "short48", "mono22", "stereo48_b2", "sweep48_q100"})
        {
            xma2::StreamFormat fmt;
            std::vector<float> pcm;
            xma2::Status st{};
            const bool parsed = decodeFile(dir / (std::string(name) + ".xma"), fmt, pcm, st);
            CHECK(parsed);
            PcmWav ref;
            CHECK(readPcmWav(dir / (std::string(name) + "_dec.wav"), ref));
            if (!parsed || ref.channels == 0)
            {
                continue;
            }
            CHECK(st == xma2::Status::ok);
            CHECK(ref.channels == fmt.channels);
            CHECK(pcm.size() == ref.samples.size());
            CHECK(pcm.size() == size_t{fmt.wfx.play_length} * fmt.channels);
            size_t off_by_one = 0;
            int max_diff = 0;
            for (size_t i = 0; i < std::min(pcm.size(), ref.samples.size()); ++i)
            {
                const int d = std::abs(int{xma2::toPcm16(pcm[i])} - int{ref.samples[i]});
                max_diff = std::max(max_diff, d);
                off_by_one += d == 1;
            }
            std::printf("  %s: %u ch %u Hz, %zu samples, max diff %d LSB, %zu at 1 LSB\n", name, fmt.channels,
                        fmt.sample_rate, pcm.size(), max_diff, off_by_one);
            CHECK(max_diff <= 1);
            CHECK(off_by_one * 100 <= pcm.size());
        }
        // 5.1 (three substreams), no reference decode.
        xma2::StreamFormat fmt;
        std::vector<float> pcm;
        xma2::Status st{};
        CHECK(decodeFile(dir / "six51.xma", fmt, pcm, st));
        CHECK(st == xma2::Status::ok);
        CHECK(fmt.channels == 6 && fmt.num_streams == 3);
        CHECK(pcm.size() == size_t{fmt.wfx.play_length} * 6);
        CHECK(allFinite(pcm, 1.5f));
    }

    // Random packets and bit-flipped fixture packets: no crash, finite output, bounded frames, recovery.
    void testFuzz()
    {
        std::mt19937 rng(3);
        const auto file = ame::readFile(std::filesystem::path(AME_XMA2_FIXTURES) / "stereo48_b2.xma");
        xma2::StreamFormat fmt;
        std::span<const uint8_t> data;
        CHECK(file && xma2::parseRiff(*file, fmt, data));
        if (!file)
        {
            return;
        }
        bool finite = true;
        size_t max_frames = 0;
        auto run = [&](xma2::SubstreamDecoder& dec, const uint8_t* p) {
            size_t frames = 0;
            dec.decodePacket(std::span<const uint8_t, 2048>(p, 2048), [&](const xma2::Frame& f) {
                ++frames;
                for (uint32_t c = 0; c < f.channels; ++c)
                {
                    for (uint32_t i = 0; i < 512; ++i)
                    {
                        finite &= std::isfinite(f.samples[c][i]);
                    }
                }
            });
            max_frames = std::max(max_frames, frames);
        };
        for (int iter = 0; iter < 300; ++iter)
        {
            xma2::SubstreamDecoder dec(48000, 1 + iter % 2);
            std::vector<uint8_t> pkt(2048);
            for (int k = 0; k < 8; ++k)
            {
                if (iter % 3 == 0)
                {
                    for (auto& b : pkt)
                    {
                        b = static_cast<uint8_t>(rng());
                    }
                }
                else
                {
                    const size_t n = data.size() / 2048;
                    std::memcpy(pkt.data(), data.data() + (rng() % n) * 2048, 2048);
                    for (int f = 0; f < 1 + iter % 7; ++f)
                    {
                        pkt[rng() % 2048] ^= static_cast<uint8_t>(1u << (rng() % 8));
                    }
                }
                run(dec, pkt.data());
            }
            // Recovery: clean packets decode again after garbage.
            size_t clean_frames = 0;
            for (size_t i = 0; i < std::min<size_t>(4, data.size() / 2048); ++i)
            {
                dec.decodePacket(std::span<const uint8_t, 2048>(data.data() + i * 2048, 2048),
                                  [&](const xma2::Frame&) { ++clean_frames; });
            }
            CHECK(iter % 2 == 0 || clean_frames > 0);
        }
        CHECK(finite);
        CHECK(max_frames <= 256);
    }

    void testTitleAssets()
    {
        const char* dir = std::getenv("AME_XMA_SAMPLES");
        if (!dir || !std::filesystem::is_directory(dir))
        {
            std::printf("[SKIP] AME_XMA_SAMPLES not set or missing\n");
            return;
        }
        const char* wav_out = std::getenv("AME_XMA_WAV_OUT");
        std::vector<std::filesystem::path> files;
        for (const auto& e : std::filesystem::directory_iterator(dir))
        {
            if (e.path().extension() == ".xma")
            {
                files.push_back(e.path());
            }
        }
        std::sort(files.begin(), files.end());
        for (const auto& path : files)
        {
            xma2::StreamFormat fmt;
            std::vector<float> pcm;
            xma2::Status st{};
            if (!decodeFile(path, fmt, pcm, st))
            {
                std::fprintf(stderr, "[FAIL] %s: not an XMA2 RIFF file\n", path.c_str());
                ++g_failures;
                continue;
            }
            float peak = 0;
            double energy = 0;
            size_t clipped = 0;
            for (float v : pcm)
            {
                peak = std::max(peak, std::abs(v));
                energy += double(v) * v;
                clipped += std::abs(v) >= 1.0f;
            }
            const double rms = pcm.empty() ? 0 : std::sqrt(energy / pcm.size());
            std::printf("  %s: %u ch %u Hz, %zu frames, status %d, peak %.3f, rms %.4f, clipped %zu\n",
                        path.filename().c_str(), fmt.channels, fmt.sample_rate, pcm.size() / std::max(1u, fmt.channels),
                        int(st), peak, rms, clipped);
            CHECK(st == xma2::Status::ok);
            CHECK(allFinite(pcm, 4.0f));
            CHECK(clipped * 100 <= pcm.size());
            if (wav_out)
            {
                std::filesystem::create_directories(wav_out);
                writeWav(std::filesystem::path(wav_out) / path.filename().replace_extension(".wav"), pcm,
                          fmt.channels, fmt.sample_rate);
            }
        }
    }
} // namespace

int main()
{
    testCodebooks();
    testImdct();
    testReconstruction();
    testCraftedMono();
    testCraftedStereo();
    testCraftedCarry();
    testShapeLayout();
    testShapeEngine();
    testShapeStereoAndSplitRecovery();
    testShapeLoops();
    testFixtures();
    testFuzz();
    testTitleAssets();
    if (g_failures)
    {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_xma2: ok\n");
    return 0;
}
