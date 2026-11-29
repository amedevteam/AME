#include "xbox/xma2.hpp"

#include "common/byte_reader.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <numbers>

namespace ame::xbox::xma2
{
    namespace
    {
        constexpr uint32_t kOutLen = kFrameSamples + kOverlapSamples;
        constexpr uint32_t kMaxBands = 29;
        constexpr uint32_t kMaxSubframes = 32;
        constexpr uint32_t kPacketBits = kPacketBytes * 8;
        constexpr uint32_t kPayloadBits = kPacketBits - 32;
        constexpr uint32_t kFrameLenBits = 15;
        constexpr int kGainMin = -256;
        constexpr int kGainMax = 400;

        constexpr std::array<uint16_t, 28> kCriticalFreq = {
            100,  200,  300,  400,  510,  630,  770,  920,   1080,  1270,  1480,  1720,  2000,  2320,
            2700, 3150, 3700, 4400, 5300, 6400, 7700, 9500, 12000, 15500, 20675, 28575, 41375, 63875,
        };

        uint32_t floorLog2(uint32_t v)
        {
            return 31u - static_cast<uint32_t>(std::countl_zero(v | 1u));
        }

        // MSB-first reader bounded at `end` bits; reads past it latch `error` and return 0 (section 3).
        struct BitReader
        {
            const uint8_t* data{};
            size_t size{}; // bytes readable for peeks
            uint64_t pos{};
            uint64_t end{};
            bool error{false};

            uint64_t window(uint64_t p) const
            {
                const size_t byte = static_cast<size_t>(p >> 3);
                uint64_t w = 0;
                if (byte + 8 <= size)
                {
                    std::memcpy(&w, data + byte, 8);
                    w = __builtin_bswap64(w);
                }
                else
                {
                    for (size_t i = 0; i < 8; ++i)
                    {
                        w = (w << 8) | (byte + i < size ? data[byte + i] : 0u);
                    }
                }
                return w << (p & 7);
            }

            uint32_t peek(uint32_t n) const
            {
                return n == 0 ? 0u : static_cast<uint32_t>(window(pos) >> (64 - n));
            }

            bool skip(uint64_t n)
            {
                if (error || n > end - pos)
                {
                    error = true;
                    pos = end;
                    return false;
                }
                pos += n;
                return true;
            }

            uint32_t bits(uint32_t n)
            {
                const uint32_t v = peek(n);
                return skip(n) ? v : 0u;
            }

            uint32_t bit()
            {
                return bits(1);
            }

            int32_t sbits(uint32_t n)
            {
                const uint32_t v = bits(n);
                const uint32_t sh = 32 - n;
                return static_cast<int32_t>(v << sh) >> sh;
            }

            uint64_t remaining() const
            {
                return end - pos;
            }
        };

        uint32_t largeVal(BitReader& r)
        {
            uint32_t n = 8;
            if (r.bit())
            {
                n += 8;
                if (r.bit())
                {
                    n += 8;
                    if (r.bit())
                    {
                        n += 7;
                    }
                }
            }
            return r.bits(n);
        }

        // Two-level lookup over the 4.3 code: a root of `root_bits`, then one subtable per longer prefix.
        class Vlc
        {
          public:
            Vlc(const tables::Codebook& book, uint32_t root_bits)
                : root_bits_(root_bits)
            {
                std::vector<detail::Codeword> codes;
                if (!detail::buildCodes(book, codes))
                {
                    std::abort();
                }
                table_.assign(size_t{1} << root_bits, Entry{});
                // Subtable widths: the longest code under each root prefix.
                std::vector<uint8_t> sub_bits(size_t{1} << root_bits, 0);
                for (const auto& c : codes)
                {
                    if (c.len > root_bits)
                    {
                        const uint32_t prefix = c.code >> (c.len - root_bits);
                        sub_bits[prefix] = std::max<uint8_t>(sub_bits[prefix], static_cast<uint8_t>(c.len - root_bits));
                    }
                }
                for (uint32_t p = 0; p < sub_bits.size(); ++p)
                {
                    if (sub_bits[p])
                    {
                        table_[p] = Entry{static_cast<int32_t>(table_.size()), 0, sub_bits[p]};
                        table_.resize(table_.size() + (size_t{1} << sub_bits[p]));
                    }
                }
                for (const auto& c : codes)
                {
                    if (c.len <= root_bits)
                    {
                        const uint32_t span = 1u << (root_bits - c.len);
                        const uint32_t first = c.code << (root_bits - c.len);
                        for (uint32_t i = 0; i < span; ++i)
                        {
                            table_[first + i] = Entry{c.value, c.len, 0};
                        }
                    }
                    else
                    {
                        const uint32_t rest = c.len - root_bits;
                        const Entry& sub = table_[c.code >> rest];
                        const uint32_t span = 1u << (sub.sub_bits - rest);
                        const uint32_t first = (c.code & ((1u << rest) - 1)) << (sub.sub_bits - rest);
                        const size_t base = static_cast<size_t>(sub.value);
                        for (uint32_t i = 0; i < span; ++i)
                        {
                            table_[base + first + i] = Entry{c.value, static_cast<uint8_t>(rest), 0};
                        }
                    }
                }
            }

            int32_t read(BitReader& r) const
            {
                Entry e = table_[r.peek(root_bits_)];
                if (e.sub_bits)
                {
                    r.skip(root_bits_);
                    e = table_[static_cast<size_t>(e.value) + r.peek(e.sub_bits)];
                }
                r.skip(e.len);
                return e.value;
            }

          private:
            struct Entry
            {
                int32_t value{};
                uint8_t len{};
                uint8_t sub_bits{};
            };
            uint32_t root_bits_;
            std::vector<Entry> table_;
        };

        struct RunLevel
        {
            std::vector<uint8_t> run;
            std::vector<uint8_t> level;
        };

        // 4.2
        RunLevel buildRunLevel(std::initializer_list<std::pair<uint32_t, uint32_t>> counts)
        {
            RunLevel t{{0, 0}, {0, 0}};
            uint32_t level = 1;
            for (const auto& [count, repeat] : counts)
            {
                for (uint32_t k = 0; k < repeat; ++k, ++level)
                {
                    for (uint32_t r = 0; r < count; ++r)
                    {
                        t.run.push_back(static_cast<uint8_t>(r));
                        t.level.push_back(static_cast<uint8_t>(level));
                    }
                }
            }
            return t;
        }

        struct CodecTables
        {
            Vlc scale{tables::kScale, 8};
            Vlc scale_rl{tables::kScaleRl, 9};
            Vlc coef[2]{{tables::kCoef0, 9}, {tables::kCoef1, 9}};
            Vlc vec4{tables::kVec4, 9};
            Vlc vec2{tables::kVec2, 9};
            Vlc vec1{tables::kVec1, 9};
            RunLevel scale_rl_rl = buildRunLevel({{1, 1}, {25, 4}, {11, 1}, {2, 3}});
            RunLevel coef_rl[2] = {buildRunLevel({{150, 1}, {40, 1}, {20, 1}, {10, 1}, {5, 1}, {2, 22}, {1, 1}}),
                                    buildRunLevel({{100, 1}, {30, 1}, {10, 1}, {6, 1}, {3, 3}, {2, 42}, {1, 3}})};
            std::array<float, kGainMax - kGainMin + 1> gain{};
            alignas(64) float window128[128];
            alignas(64) float window256[256];
            alignas(64) float window512[512];

            CodecTables()
            {
                for (int e = kGainMin; e <= kGainMax; ++e)
                {
                    gain[static_cast<size_t>(e - kGainMin)] = static_cast<float>(std::pow(10.0, e / 20.0));
                }
                auto fill = [](float* w, uint32_t n) {
                    for (uint32_t i = 0; i < n; ++i)
                    {
                        w[i] = static_cast<float>(std::sin(std::numbers::pi * (i + 0.5) / (2.0 * n)));
                    }
                };
                fill(window128, 128);
                fill(window256, 256);
                fill(window512, 512);
            }

            const float* window(uint32_t n) const
            {
                return n == 128 ? window128 : n == 256 ? window256 : window512;
            }
        };

        const CodecTables& tabs()
        {
            static const CodecTables t{};
            return t;
        }

        // Twiddles and FFT plans for the three half-IMDCT sizes (8.3, form 3).
        struct ImdctPlan
        {
            uint32_t n{};
            uint32_t m{};
            std::vector<float> c, s;             // pre/post rotation, length m
            std::vector<float> wr, wi;           // per-stage FFT twiddles, concatenated (m - 1 entries)
            std::vector<uint16_t> bitrev;        // length m

            explicit ImdctPlan(uint32_t size)
                : n(size), m(size / 2)
            {
                c.resize(m);
                s.resize(m);
                for (uint32_t j = 0; j < m; ++j)
                {
                    const double theta = 2.0 * std::numbers::pi * (j + 0.125) / (2.0 * n);
                    c[j] = static_cast<float>(std::cos(theta));
                    s[j] = static_cast<float>(std::sin(theta));
                }
                for (uint32_t len = 2; len <= m; len <<= 1)
                {
                    for (uint32_t k = 0; k < len / 2; ++k)
                    {
                        const double a = -2.0 * std::numbers::pi * k / len;
                        wr.push_back(static_cast<float>(std::cos(a)));
                        wi.push_back(static_cast<float>(std::sin(a)));
                    }
                }
                const uint32_t bits = floorLog2(m);
                bitrev.resize(m);
                for (uint32_t i = 0; i < m; ++i)
                {
                    uint32_t r = 0;
                    for (uint32_t b = 0; b < bits; ++b)
                    {
                        r |= ((i >> b) & 1u) << (bits - 1 - b);
                    }
                    bitrev[i] = static_cast<uint16_t>(r);
                }
            }
        };

        const ImdctPlan& plan(uint32_t n)
        {
            static const ImdctPlan p128{128}, p256{256}, p512{512};
            return n == 128 ? p128 : n == 256 ? p256 : p512;
        }

        struct ChannelState
        {
            alignas(64) float out[kOutLen]{};
            alignas(64) float coefs[kFrameSamples]{};
            uint32_t prev_block_len{kFrameSamples};
            uint32_t num_subframes{};
            uint16_t subframe_len[kMaxSubframes]{};
            uint32_t decoded_samples{};
            uint32_t cur_subframe{};
            uint32_t coeffs_base{};
            bool reuse_sf{};
            bool transmit_coefs{};
            bool active{};
            uint32_t sf_idx{};
            uint32_t saved_table_idx{};
            uint32_t cur_sf_buf{};
            int32_t saved[2][kMaxBands]{};
            int32_t sf_step{1};
            int32_t max_sf{};
            int32_t quant_step{};
            uint32_t num_vec_coeffs{};
        };
    } // namespace

    struct SubstreamDecoder::State
    {
        uint32_t sample_rate{};
        uint32_t channels{};
        detail::BandLayout bands{};
        ChannelState ch[kMaxSubstreamChannels]{};
        alignas(64) float spec[kFrameSamples]{};
        std::vector<uint8_t> carry = std::vector<uint8_t>(kMaxFrameBytes + 8, 0);
        uint64_t carry_bits{};
        bool packet_loss{true};
        bool skip_frame{false};

        void clearCarry()
        {
            std::memset(carry.data(), 0, (carry_bits + 7) / 8);
            carry_bits = 0;
        }

        // Appends bits [from, from + n) of `src`; the carry stays zero past carry_bits so peeks pad with zeros.
        bool appendCarry(const uint8_t* src, uint64_t from, uint64_t n)
        {
            if ((carry_bits + n + 7) / 8 > kMaxFrameBytes)
            {
                return false;
            }
            BitReader r{src, kPacketBytes, from, from + n};
            while (n > 0)
            {
                const uint32_t take = static_cast<uint32_t>(std::min<uint64_t>(n, 8 - (carry_bits & 7)));
                const uint32_t v = r.bits(take);
                carry[carry_bits >> 3] |= static_cast<uint8_t>(v << (8 - (carry_bits & 7) - take));
                carry_bits += take;
                n -= take;
            }
            return true;
        }

        Status decodeFrame(BitReader& r, uint32_t frame_len, bool& more_frames, const FrameCallback& on_frame);
        Status decodeTileHeader(BitReader& r);
        Status decodeSubframe(BitReader& r);
        Status decodeScaleFactors(BitReader& r, ChannelState& c, uint32_t table_idx, uint32_t num_bands);
        Status decodeCoefficients(BitReader& r, ChannelState& c, uint32_t len, bool transmit_num_vec_coeffs);
    };

    PacketHeader readPacketHeader(const uint8_t* packet)
    {
        const uint32_t h = (uint32_t{packet[0]} << 24) | (uint32_t{packet[1]} << 16) | (uint32_t{packet[2]} << 8) | packet[3];
        return PacketHeader{h >> 26, (h >> 11) & 0x7FFF, (h >> 8) & 7, h & 0xFF};
    }

    uint32_t substreamChannels(uint32_t channels, uint32_t substream)
    {
        return std::min<uint32_t>(2, channels - std::min(channels, 2 * substream));
    }

    namespace detail
    {
        bool buildCodes(const tables::Codebook& book, std::vector<Codeword>& out)
        {
            out.clear();
            uint64_t counter = 0;
            for (uint32_t i = 0; i < book.count; ++i)
            {
                const uint32_t len = book.lengths[i];
                if (len == 0)
                {
                    continue;
                }
                if (len > 32 || (counter & ((uint64_t{1} << (32 - len)) - 1)) != 0 || counter >= (uint64_t{1} << 32))
                {
                    return false;
                }
                out.push_back(Codeword{static_cast<uint32_t>(counter >> (32 - len)), static_cast<uint8_t>(len),
                                       int32_t{book.symbols[i]} + book.offset});
                counter += uint64_t{1} << (32 - len);
            }
            return counter == (uint64_t{1} << 32);
        }

        void buildBandLayout(uint32_t sample_rate, BandLayout& out)
        {
            out = {};
            const uint32_t band_rate = sample_rate > 44100 ? 48000 : sample_rate > 32000 ? 44100 : sample_rate > 24000 ? 32000 : 24000;
            for (uint32_t i = 0; i < 3; ++i)
            {
                const uint32_t len = kFrameSamples >> i;
                uint16_t* sfb = out.sfb_offsets[i];
                sfb[0] = 0;
                uint32_t band = 1;
                for (const uint32_t freq : kCriticalFreq)
                {
                    if (sfb[band - 1] >= len)
                    {
                        break;
                    }
                    const uint32_t off = ((len * 2 * freq) / band_rate + 2) & ~3u;
                    if (off > sfb[band - 1])
                    {
                        sfb[band] = static_cast<uint16_t>(off);
                        ++band;
                    }
                    if (off >= len)
                    {
                        break;
                    }
                }
                sfb[band - 1] = static_cast<uint16_t>(len);
                out.num_sfb[i] = static_cast<uint8_t>(band - 1);
            }
            for (uint32_t i = 0; i < 3; ++i)
            {
                for (uint32_t x = 0; x < 3; ++x)
                {
                    for (uint32_t b = 0; b < out.num_sfb[i]; ++b)
                    {
                        const uint32_t mid = ((out.sfb_offsets[i][b] + out.sfb_offsets[i][b + 1] - 1u) << i) >> 1;
                        uint32_t v = 0;
                        while ((uint32_t{out.sfb_offsets[x][v + 1]} << x) < mid)
                        {
                            ++v;
                        }
                        out.sf_offsets[i][x][b] = static_cast<uint8_t>(v);
                    }
                }
            }
        }

        void halfImdct(const float* __restrict spec, float* __restrict out, uint32_t n)
        {
            const ImdctPlan& p = plan(n);
            const uint32_t m = p.m;
            alignas(64) float even[256], odd[256], zr[256], zi[256];
            for (uint32_t j = 0; j < m; ++j)
            {
                even[j] = spec[2 * j];
                odd[j] = spec[n - 1 - 2 * j];
            }
            const float* __restrict c = p.c.data();
            const float* __restrict s = p.s.data();
            alignas(64) float pr[256], pi[256];
            for (uint32_t j = 0; j < m; ++j)
            {
                pr[j] = even[j] * c[j] + odd[j] * s[j];
                pi[j] = odd[j] * c[j] - even[j] * s[j];
            }
            for (uint32_t j = 0; j < m; ++j)
            {
                zr[p.bitrev[j]] = pr[j];
                zi[p.bitrev[j]] = pi[j];
            }
            const float* wr = p.wr.data();
            const float* wi = p.wi.data();
            for (uint32_t len = 2; len <= m; len <<= 1)
            {
                const uint32_t half = len / 2;
                for (uint32_t base = 0; base < m; base += len)
                {
                    float* __restrict ar = zr + base;
                    float* __restrict ai = zi + base;
                    float* __restrict br = zr + base + half;
                    float* __restrict bi = zi + base + half;
                    for (uint32_t k = 0; k < half; ++k)
                    {
                        const float tr = br[k] * wr[k] - bi[k] * wi[k];
                        const float ti = br[k] * wi[k] + bi[k] * wr[k];
                        br[k] = ar[k] - tr;
                        bi[k] = ai[k] - ti;
                        ar[k] += tr;
                        ai[k] += ti;
                    }
                }
                wr += half;
                wi += half;
            }
            const float scale = 1.0f / (static_cast<float>(n / 2) * 32768.0f);
            for (uint32_t q = 0; q < m; ++q)
            {
                even[q] = scale * (zr[q] * s[q] - zi[q] * c[q]);
                odd[q] = scale * (zr[q] * c[q] + zi[q] * s[q]);
            }
            for (uint32_t q = 0; q < m; ++q)
            {
                out[2 * q] = even[q];
                out[2 * q + 1] = odd[m - 1 - q];
            }
        }

        void overlapButterfly(float* __restrict buf, uint32_t winlen)
        {
            const float* __restrict w = tabs().window(winlen);
            const uint32_t l = winlen / 2;
            alignas(64) float lo[256], hi[256];
            for (uint32_t k = 0; k < l; ++k)
            {
                const float a = buf[k];
                const float b = buf[winlen - 1 - k];
                lo[k] = a * w[winlen - 1 - k] - b * w[k];
                hi[k] = a * w[k] + b * w[winlen - 1 - k];
            }
            std::memcpy(buf, lo, l * sizeof(float));
            float* __restrict upper = buf + l;
            for (uint32_t k = 0; k < l; ++k)
            {
                upper[k] = hi[l - 1 - k];
            }
        }
    } // namespace detail

    // 6.2
    Status SubstreamDecoder::State::decodeTileHeader(BitReader& r)
    {
        uint32_t num_samples[kMaxSubstreamChannels]{};
        for (uint32_t c = 0; c < channels; ++c)
        {
            ch[c].num_subframes = 0;
        }
        uint32_t frontier = 0;
        uint32_t at_frontier = channels;
        const bool fixed_layout = r.bit() == 1;
        while (frontier < kFrameSamples && !r.error)
        {
            const bool last = frontier == kFrameSamples - kSubframeSamples;
            bool takes[kMaxSubstreamChannels]{};
            for (uint32_t c = 0; c < channels; ++c)
            {
                if (num_samples[c] == frontier)
                {
                    takes[c] = fixed_layout || at_frontier == 1 || last || r.bit() == 1;
                }
            }
            uint32_t len = kSubframeSamples;
            if (!last)
            {
                uint32_t shift = 0;
                if (r.bit())
                {
                    shift = 1 + r.bit();
                }
                len = kFrameSamples >> shift;
            }
            if (frontier + len > kFrameSamples)
            {
                return Status::malformed;
            }
            frontier += len;
            for (uint32_t c = 0; c < channels; ++c)
            {
                if (takes[c])
                {
                    if (ch[c].num_subframes >= kMaxSubframes)
                    {
                        return Status::malformed;
                    }
                    ch[c].subframe_len[ch[c].num_subframes++] = static_cast<uint16_t>(len);
                    num_samples[c] += len;
                    if (num_samples[c] > kFrameSamples)
                    {
                        return Status::malformed;
                    }
                }
                else if (num_samples[c] <= frontier)
                {
                    if (num_samples[c] < frontier)
                    {
                        at_frontier = 0;
                        frontier = num_samples[c];
                    }
                    ++at_frontier;
                }
            }
        }
        if (r.error)
        {
            return Status::malformed;
        }
        for (uint32_t c = 0; c < channels; ++c)
        {
            if (num_samples[c] != kFrameSamples)
            {
                return Status::malformed;
            }
        }
        return Status::ok;
    }

    // 7.3, scale factors
    Status SubstreamDecoder::State::decodeScaleFactors(BitReader& r, ChannelState& c, uint32_t table_idx,
                                                          uint32_t num_bands)
    {
        const auto& t = tabs();
        const uint32_t dest = 1 - c.sf_idx;
        int32_t* sf = c.saved[dest];
        std::fill_n(sf, kMaxBands, 0);
        if (c.reuse_sf)
        {
            const uint8_t* map = bands.sf_offsets[table_idx][c.saved_table_idx];
            for (uint32_t b = 0; b < num_bands; ++b)
            {
                sf[b] = c.saved[c.sf_idx][map[b]];
            }
        }
        const bool read_new = c.cur_subframe == 0 || r.bit() == 1;
        if (read_new)
        {
            if (!c.reuse_sf)
            {
                c.sf_step = static_cast<int32_t>(r.bits(2)) + 1;
                int32_t val = 45 / c.sf_step;
                for (uint32_t b = 0; b < num_bands; ++b)
                {
                    val += t.scale.read(r);
                    sf[b] = val;
                }
            }
            else
            {
                uint32_t b = 0;
                while (b < num_bands && !r.error)
                {
                    const int32_t idx = t.scale_rl.read(r);
                    if (idx == 1)
                    {
                        break;
                    }
                    int32_t val;
                    uint32_t skip;
                    int32_t sign;
                    if (idx == 0)
                    {
                        const uint32_t code = r.bits(14);
                        val = static_cast<int32_t>(code >> 6);
                        skip = (code >> 1) & 0x1F;
                        sign = static_cast<int32_t>(code & 1) - 1;
                    }
                    else
                    {
                        skip = t.scale_rl_rl.run[static_cast<size_t>(idx)];
                        val = t.scale_rl_rl.level[static_cast<size_t>(idx)];
                        sign = static_cast<int32_t>(r.bit()) - 1;
                    }
                    b += skip;
                    if (b >= num_bands)
                    {
                        return Status::malformed;
                    }
                    sf[b] += (val ^ sign) - sign;
                    ++b;
                }
            }
            c.sf_idx = dest;
            c.saved_table_idx = table_idx;
            c.reuse_sf = true;
        }
        c.cur_sf_buf = dest;
        c.max_sf = *std::max_element(sf, sf + num_bands);
        return r.error ? Status::malformed : Status::ok;
    }

    // 7.4
    Status SubstreamDecoder::State::decodeCoefficients(BitReader& r, ChannelState& c, uint32_t len,
                                                         bool transmit_num_vec_coeffs)
    {
        const auto& t = tabs();
        float* coefs = c.coefs;
        const uint32_t book = r.bit();
        uint32_t cur = 0;
        uint32_t zeros = 0;
        bool rl_mode = false;
        const uint32_t zero_thresh = len >> 8;
        while ((transmit_num_vec_coeffs || !rl_mode) && cur + 4 <= c.num_vec_coeffs && !r.error)
        {
            uint32_t mags[4];
            const int32_t idx4 = t.vec4.read(r);
            if (idx4 >= 0)
            {
                mags[0] = (static_cast<uint32_t>(idx4) >> 12) & 15;
                mags[1] = (static_cast<uint32_t>(idx4) >> 8) & 15;
                mags[2] = (static_cast<uint32_t>(idx4) >> 4) & 15;
                mags[3] = static_cast<uint32_t>(idx4) & 15;
            }
            else
            {
                for (uint32_t h = 0; h < 2; ++h)
                {
                    const int32_t idx2 = t.vec2.read(r);
                    if (idx2 >= 0)
                    {
                        mags[2 * h] = (static_cast<uint32_t>(idx2) >> 4) & 15;
                        mags[2 * h + 1] = static_cast<uint32_t>(idx2) & 15;
                    }
                    else
                    {
                        for (uint32_t j = 0; j < 2; ++j)
                        {
                            uint32_t v = static_cast<uint32_t>(t.vec1.read(r));
                            if (v == 100)
                            {
                                v += largeVal(r);
                            }
                            mags[2 * h + j] = v;
                        }
                    }
                }
            }
            for (const uint32_t m : mags)
            {
                if (m != 0)
                {
                    const float f = static_cast<float>(m);
                    coefs[cur] = r.bit() ? f : -f;
                    zeros = 0;
                }
                else
                {
                    coefs[cur] = 0.0f;
                    if (++zeros > zero_thresh)
                    {
                        rl_mode = true;
                    }
                }
                ++cur;
            }
        }
        if (cur < len)
        {
            std::fill(coefs + cur, coefs + len, 0.0f);
            const RunLevel& rl = t.coef_rl[book];
            const uint32_t esc_len = floorLog2(len - 1) + 1;
            uint32_t offset = cur;
            while (offset < len && !r.error)
            {
                const int32_t code = t.coef[book].read(r);
                if (code == 1)
                {
                    break;
                }
                float level;
                if (code > 1)
                {
                    offset += rl.run[static_cast<size_t>(code)];
                    level = rl.level[static_cast<size_t>(code)];
                }
                else
                {
                    level = static_cast<float>(largeVal(r));
                    if (r.bit())
                    {
                        if (!r.bit())
                        {
                            offset += r.bits(2) + 1;
                        }
                        else if (!r.bit())
                        {
                            offset += r.bits(esc_len) + 4;
                        }
                        else
                        {
                            return Status::malformed;
                        }
                    }
                }
                if (offset >= len)
                {
                    return Status::malformed;
                }
                coefs[offset] = r.bit() ? level : -level;
                ++offset;
            }
        }
        return r.error ? Status::malformed : Status::ok;
    }

    // Section 7 and 8 for one subframe step.
    Status SubstreamDecoder::State::decodeSubframe(BitReader& r)
    {
        const auto& t = tabs();
        // 7.1
        uint32_t offset = kFrameSamples;
        uint32_t first = 0;
        for (uint32_t c = 0; c < channels; ++c)
        {
            if (ch[c].decoded_samples < offset)
            {
                offset = ch[c].decoded_samples;
                first = c;
            }
        }
        if (ch[first].cur_subframe >= ch[first].num_subframes)
        {
            return Status::malformed;
        }
        const uint32_t len = ch[first].subframe_len[ch[first].cur_subframe];
        uint32_t part[kMaxSubstreamChannels];
        uint32_t num_part = 0;
        for (uint32_t c = 0; c < channels; ++c)
        {
            ChannelState& s = ch[c];
            if (s.decoded_samples == offset && s.cur_subframe < s.num_subframes && s.subframe_len[s.cur_subframe] == len)
            {
                part[num_part++] = c;
                s.decoded_samples += len;
                s.coeffs_base = offset + kOverlapSamples;
            }
        }
        const uint32_t table_idx = floorLog2(kFrameSamples / len);
        const uint32_t num_bands = bands.num_sfb[table_idx];
        const uint16_t* sfb = bands.sfb_offsets[table_idx];

        // 7.2
        if (r.bit())
        {
            uint32_t n = r.bits(2);
            if (n == 0)
            {
                const uint32_t w = r.bits(4);
                n = (w == 0 ? 0 : r.bits(w)) + 1;
            }
            r.skip(n);
        }
        if (r.bit() != 0)
        {
            return Status::malformed;
        }
        bool transform = false;
        bool transform_band[kMaxBands]{};
        if (num_part == 2)
        {
            if (r.bit() != 0)
            {
                return Status::unsupported;
            }
            if (r.bit() == 0)
            {
                transform = true;
            }
            else if (r.bit() == 1)
            {
                return Status::unsupported;
            }
            if (transform)
            {
                const bool all_bands = r.bit() == 1;
                for (uint32_t b = 0; b < num_bands; ++b)
                {
                    transform_band[b] = all_bands || r.bit() == 1;
                }
            }
        }

        // 7.3
        bool any_transmits = false;
        for (uint32_t i = 0; i < num_part; ++i)
        {
            ch[part[i]].transmit_coefs = r.bit() == 1;
            any_transmits |= ch[part[i]].transmit_coefs;
        }
        bool transmit_num_vec_coeffs = false;
        if (any_transmits)
        {
            transmit_num_vec_coeffs = r.bit() == 1;
            for (uint32_t i = 0; i < num_part; ++i)
            {
                ChannelState& s = ch[part[i]];
                if (transmit_num_vec_coeffs)
                {
                    const uint32_t w = floorLog2((len + 3) / 4) + 1;
                    s.num_vec_coeffs = r.bits(w) << 2;
                    if (s.num_vec_coeffs > len)
                    {
                        return Status::malformed;
                    }
                }
                else
                {
                    s.num_vec_coeffs = len;
                }
            }
            const int32_t delta = r.sbits(6);
            int32_t quant_step = 90 + delta;
            if (delta == -32 || delta == 31)
            {
                const int32_t sign = delta == 31 ? 0 : -1;
                int32_t extra = 0;
                for (;;)
                {
                    const uint32_t v = r.bits(5);
                    extra += static_cast<int32_t>(v);
                    if (r.error || extra > 1048576)
                    {
                        return Status::malformed;
                    }
                    if (v != 31)
                    {
                        break;
                    }
                }
                quant_step += (extra ^ sign) - sign;
            }
            if (num_part == 1)
            {
                ch[part[0]].quant_step = quant_step;
            }
            else
            {
                const uint32_t mod_len = r.bits(3);
                for (uint32_t i = 0; i < num_part; ++i)
                {
                    ChannelState& s = ch[part[i]];
                    s.quant_step = quant_step;
                    if (r.bit())
                    {
                        s.quant_step += mod_len != 0 ? static_cast<int32_t>(r.bits(mod_len)) + 1 : 1;
                    }
                }
            }
            for (uint32_t i = 0; i < num_part; ++i)
            {
                if (const Status st = decodeScaleFactors(r, ch[part[i]], table_idx, num_bands); st != Status::ok)
                {
                    return st;
                }
            }
        }
        for (uint32_t i = 0; i < num_part; ++i)
        {
            ChannelState& s = ch[part[i]];
            if (!s.transmit_coefs)
            {
                std::fill_n(s.coefs, len, 0.0f);
            }
            else if (const Status st = decodeCoefficients(r, s, len, transmit_num_vec_coeffs); st != Status::ok)
            {
                return st;
            }
        }
        if (r.error)
        {
            return Status::malformed;
        }

        // 8.1
        const bool grouped = num_part == 2 && transform && any_transmits;
        for (uint32_t i = 0; i < num_part; ++i)
        {
            ch[part[i]].active = ch[part[i]].transmit_coefs || grouped;
        }
        if (grouped)
        {
            float* __restrict lc = ch[part[0]].coefs;
            float* __restrict rc = ch[part[1]].coefs;
            for (uint32_t b = 0; b < num_bands; ++b)
            {
                const uint32_t lo = sfb[b];
                const uint32_t hi = std::min<uint32_t>(sfb[b + 1], len);
                if (transform_band[b])
                {
                    for (uint32_t y = lo; y < hi; ++y)
                    {
                        const float l = lc[y];
                        const float rr = rc[y];
                        lc[y] = l - rr;
                        rc[y] = l + rr;
                    }
                }
                else
                {
                    for (uint32_t y = lo; y < hi; ++y)
                    {
                        lc[y] *= 181.0f / 128.0f;
                        rc[y] *= 181.0f / 128.0f;
                    }
                }
            }
        }

        for (uint32_t i = 0; i < num_part; ++i)
        {
            ChannelState& s = ch[part[i]];
            float* dst = s.out + s.coeffs_base;
            if (s.active)
            {
                // 8.2
                const int32_t* sf = s.saved[s.cur_sf_buf];
                for (uint32_t b = 0; b < num_bands; ++b)
                {
                    const int32_t exp = s.quant_step - (s.max_sf - sf[b]) * s.sf_step;
                    if (exp > kGainMax)
                    {
                        return Status::malformed;
                    }
                    const float gain = exp < kGainMin ? 0.0f : t.gain[static_cast<size_t>(exp - kGainMin)];
                    const uint32_t lo = sfb[b];
                    const uint32_t hi = std::min<uint32_t>(sfb[b + 1], len);
                    const float* __restrict src = s.coefs;
                    float* __restrict out = spec;
                    for (uint32_t y = lo; y < hi; ++y)
                    {
                        out[y] = src[y] * gain;
                    }
                }
                detail::halfImdct(spec, dst, len);
            }
            else
            {
                std::fill_n(dst, len, 0.0f);
            }
            // 8.4
            const uint32_t winlen = std::min(s.prev_block_len, len);
            detail::overlapButterfly(s.out + s.coeffs_base - winlen / 2, winlen);
            s.prev_block_len = len;
            ++s.cur_subframe;
        }
        return Status::ok;
    }

    // Section 6, for the frame at r.pos whose 15-bit length is `frame_len`.
    Status SubstreamDecoder::State::decodeFrame(BitReader& r, uint32_t frame_len, bool& more_frames,
                                                  const FrameCallback& on_frame)
    {
        const uint64_t at = r.pos;
        if (frame_len <= kFrameLenBits || frame_len > r.remaining())
        {
            return Status::malformed;
        }
        r.end = at + frame_len;
        if (r.bits(kFrameLenBits) != frame_len)
        {
            return Status::malformed;
        }
        if (const Status st = decodeTileHeader(r); st != Status::ok)
        {
            return st;
        }
        if (channels > 1 && r.bit() && r.bit())
        {
            r.skip(4 * channels * channels);
        }
        r.skip(8);
        Frame f{};
        f.channels = channels;
        if (r.bit())
        {
            if (r.bit())
            {
                f.trim_start = static_cast<int32_t>(r.bits(10));
            }
            if (r.bit())
            {
                f.trim_end = static_cast<int32_t>(r.bits(10));
            }
        }
        if (r.error)
        {
            return Status::malformed;
        }
        for (uint32_t c = 0; c < channels; ++c)
        {
            ch[c].decoded_samples = 0;
            ch[c].cur_subframe = 0;
            ch[c].reuse_sf = false;
        }
        for (;;)
        {
            bool done = true;
            for (uint32_t c = 0; c < channels; ++c)
            {
                done &= ch[c].decoded_samples == kFrameSamples;
            }
            if (done)
            {
                break;
            }
            if (const Status st = decodeSubframe(r); st != Status::ok)
            {
                return st;
            }
        }
        if (r.pos > at + frame_len - 1)
        {
            return Status::malformed;
        }
        r.pos = at + frame_len - 1;
        more_frames = r.bit() == 1;
        f.more_frames = more_frames;
        if (skip_frame)
        {
            skip_frame = false;
        }
        else
        {
            for (uint32_t c = 0; c < channels; ++c)
            {
                f.samples[c] = ch[c].out;
            }
            on_frame(f);
        }
        for (uint32_t c = 0; c < channels; ++c)
        {
            std::memmove(ch[c].out, ch[c].out + kFrameSamples, kOverlapSamples * sizeof(float));
        }
        return Status::ok;
    }

    SubstreamDecoder::SubstreamDecoder(uint32_t sample_rate, uint32_t channels)
        : st_(std::make_unique<State>())
    {
        st_->sample_rate = sample_rate;
        st_->channels = std::clamp<uint32_t>(channels, 1, kMaxSubstreamChannels);
        detail::buildBandLayout(sample_rate, st_->bands);
    }

    SubstreamDecoder::~SubstreamDecoder() = default;

    void SubstreamDecoder::reset()
    {
        for (auto& c : st_->ch)
        {
            c = ChannelState{};
        }
        st_->clearCarry();
        st_->packet_loss = true;
        st_->skip_frame = true;
    }

    const float* SubstreamDecoder::tail(uint32_t c) const
    {
        return st_->ch[std::min(c, st_->channels - 1)].out;
    }

    uint32_t SubstreamDecoder::channels() const
    {
        return st_->channels;
    }

    uint32_t SubstreamDecoder::sampleRate() const
    {
        return st_->sample_rate;
    }

    // 5.2
    Status SubstreamDecoder::decodePacket(std::span<const uint8_t, kPacketBytes> packet, const FrameCallback& on_frame)
    {
        State& s = *st_;
        const PacketHeader h = readPacketHeader(packet.data());
        const uint32_t nbp = h.num_bits_prev_frame;
        BitReader r{packet.data(), kPacketBytes, 32, kPacketBits};
        auto fail = [&](Status st) {
            s.clearCarry();
            s.packet_loss = true;
            return st;
        };
        auto decode_carry = [&]() {
            BitReader cr{s.carry.data(), s.carry.size(), 0, s.carry_bits};
            const uint32_t len = cr.peek(kFrameLenBits);
            bool more = false;
            const Status st = s.decodeFrame(cr, len, more, on_frame);
            s.clearCarry();
            return st;
        };

        if (nbp == 0)
        {
            s.clearCarry();
            s.packet_loss = false;
        }
        else if (s.packet_loss || s.carry_bits == 0)
        {
            s.clearCarry();
            s.packet_loss = false;
            s.skip_frame = true;
            if (nbp >= kPayloadBits)
            {
                return Status::ok;
            }
            r.skip(nbp);
        }
        else
        {
            const uint32_t take = std::min(nbp, kPayloadBits);
            if (!s.appendCarry(packet.data(), 32, take))
            {
                return fail(Status::malformed);
            }
            if (nbp >= kPayloadBits)
            {
                BitReader cr{s.carry.data(), s.carry.size(), 0, s.carry_bits};
                if (s.carry_bits >= cr.peek(kFrameLenBits))
                {
                    if (const Status st = decode_carry(); st != Status::ok)
                    {
                        return fail(st);
                    }
                }
                return Status::ok;
            }
            if (const Status st = decode_carry(); st != Status::ok)
            {
                // The packet's own frames still start at nbp, so only the carried frame is lost.
                s.packet_loss = false;
                s.skip_frame = true;
                r.skip(nbp);
                (void)st;
            }
            else
            {
                r.skip(nbp);
            }
        }

        // 5.2 step 4: the rest continues into a later packet unless padding or a block end stopped the loop.
        uint32_t frames = 0;
        bool save_rest = true;
        while (r.remaining() > kFrameLenBits)
        {
            if (frames >= 256)
            {
                return fail(Status::malformed);
            }
            const uint32_t size = r.peek(kFrameLenBits);
            if (size == 0 || size == 0x7FFF)
            {
                save_rest = false;
                break;
            }
            if (size > r.remaining())
            {
                break;
            }
            if (size <= kFrameLenBits)
            {
                return fail(Status::malformed);
            }
            BitReader fr = r;
            bool more = false;
            if (const Status st = s.decodeFrame(fr, size, more, on_frame); st != Status::ok)
            {
                return fail(st);
            }
            r.pos += size;
            ++frames;
            if (!more)
            {
                save_rest = false;
                break;
            }
        }
        s.clearCarry();
        if (save_rest && !s.appendCarry(packet.data(), r.pos, r.remaining()))
        {
            return fail(Status::malformed);
        }
        return Status::ok;
    }

    Status SubstreamDecoder::decodeSingleFrame(std::span<const uint8_t> frame_bits, uint32_t bit_len,
                                               bool& more_frames, const FrameCallback& on_frame)
    {
        State& s = *st_;
        more_frames = false;
        if (bit_len <= kFrameLenBits || (size_t{bit_len} + 7) / 8 > frame_bits.size())
        {
            return Status::malformed;
        }
        BitReader r{frame_bits.data(), frame_bits.size(), 0, bit_len};
        const uint32_t len = r.peek(kFrameLenBits);
        if (len != bit_len)
        {
            return Status::malformed;
        }
        return s.decodeFrame(r, len, more_frames, on_frame);
    }

    bool parseRiff(std::span<const uint8_t> file, StreamFormat& format, std::span<const uint8_t>& data)
    {
        const ByteReader br(file);
        if (file.size() < 12 || std::memcmp(file.data(), "RIFF", 4) != 0 || std::memcmp(file.data() + 8, "WAVE", 4) != 0)
        {
            return false;
        }
        bool have_fmt = false;
        bool have_data = false;
        for (size_t off = 12; off + 8 <= file.size();)
        {
            const uint32_t size = *br.readAt<uint32_t>(off + 4);
            const auto body = br.slice(off + 8, size);
            if (!body)
            {
                return false;
            }
            if (std::memcmp(file.data() + off, "fmt ", 4) == 0)
            {
                if (size < sizeof(Xma2WaveFormatEx))
                {
                    return false;
                }
                std::memcpy(&format.wfx, body->data(), sizeof(Xma2WaveFormatEx));
                if (format.wfx.wfx.format_tag != kWaveFormatXma2 || format.wfx.wfx.channels == 0)
                {
                    return false;
                }
                format.channels = format.wfx.wfx.channels;
                format.sample_rate = format.wfx.wfx.samples_per_sec;
                format.num_streams = std::clamp<uint32_t>(format.wfx.num_streams, 1, (format.channels + 1) / 2);
                have_fmt = true;
            }
            else if (std::memcmp(file.data() + off, "data", 4) == 0)
            {
                data = *body;
                have_data = true;
            }
            off += 8 + size + (size & 1);
        }
        return have_fmt && have_data;
    }

    Status decodeStream(const StreamFormat& format, std::span<const uint8_t> data, std::vector<float>& interleaved)
    {
        const size_t packets = data.size() / kPacketBytes;
        Status result = Status::ok;
        std::vector<std::vector<float>> planar(format.channels);
        size_t out_len = SIZE_MAX;
        uint32_t ch0 = 0;
        for (uint32_t s = 0; s < format.num_streams; ++s)
        {
            const uint32_t nch = substreamChannels(format.channels, s);
            SubstreamDecoder dec(format.sample_rate, nch);
            std::vector<float> y[kMaxSubstreamChannels];
            int32_t trim_start = -1;
            int32_t trim_end = 0;
            bool first = true;
            auto on_frame = [&](const Frame& f) {
                if (first)
                {
                    trim_start = std::max(f.trim_start, 0);
                    first = false;
                }
                trim_end = std::max(f.trim_end, 0);
                for (uint32_t c = 0; c < nch; ++c)
                {
                    y[c].insert(y[c].end(), f.samples[c], f.samples[c] + kFrameSamples);
                }
            };
            for (size_t i = s; i < packets;)
            {
                const auto* p = data.data() + i * kPacketBytes;
                const Status st = dec.decodePacket(std::span<const uint8_t, kPacketBytes>(p, kPacketBytes), on_frame);
                if (st != Status::ok && result == Status::ok)
                {
                    result = st;
                }
                i += 1 + readPacketHeader(p).packet_skip;
            }
            for (uint32_t c = 0; c < nch; ++c)
            {
                y[c].insert(y[c].end(), dec.tail(c), dec.tail(c) + kOverlapSamples);
                const size_t begin = std::min(y[c].size(), size_t(std::max(trim_start, 0)) + 64);
                const size_t drop_end = size_t(trim_end) + 64;
                const size_t end = y[c].size() > begin + drop_end ? y[c].size() - drop_end : begin;
                planar[ch0 + c].assign(y[c].begin() + static_cast<ptrdiff_t>(begin), y[c].begin() + static_cast<ptrdiff_t>(end));
                out_len = std::min(out_len, planar[ch0 + c].size());
            }
            ch0 += nch;
        }
        if (out_len == SIZE_MAX)
        {
            out_len = 0;
        }
        interleaved.assign(out_len * format.channels, 0.0f);
        for (uint32_t c = 0; c < format.channels; ++c)
        {
            for (size_t i = 0; i < out_len; ++i)
            {
                interleaved[i * format.channels + c] = planar[c][i];
            }
        }
        return result;
    }

    int16_t toPcm16(float sample)
    {
        const float v = std::nearbyint(sample * 32768.0f);
        return static_cast<int16_t>(std::clamp(v, -32768.0f, 32767.0f));
    }
} // namespace ame::xbox::xma2
