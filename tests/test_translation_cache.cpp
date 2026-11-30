// Translation cache: MD5 RFC 1321 vectors, result encoding round trip and damage, and cache behaviour for hits,
// key changes, build changes, damaged entries, failures and concurrent lookups. Every environment switch read
// by the translator must be part of the key.

#include "common/md5.hpp"
#include "shader/build_id.hpp"
#include "shader/serialize.hpp"
#include "xbox/d3d12/translation_cache.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace
{
    int g_failures = 0;

#define CHECK(expr)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(expr))                                                                                                   \
        {                                                                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #expr);                       \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

    namespace d3d = ame::xbox::d3d12;
    namespace sh = ame::shader;

    std::string hex(const ame::Md5Digest& d)
    {
        std::string s;
        char b[3];
        for (const uint8_t x : d)
        {
            std::snprintf(b, sizeof(b), "%02x", x);
            s += b;
        }
        return s;
    }

    void testMd5()
    {
        const std::pair<const char*, const char*> vectors[] = {
            {"", "d41d8cd98f00b204e9800998ecf8427e"},
            {"a", "0cc175b9c0f1b6a831c399e269772661"},
            {"abc", "900150983cd24fb0d6963f7d28e17f72"},
            {"message digest", "f96b697d7cb7938d525a2f31aaf161d0"},
            {"abcdefghijklmnopqrstuvwxyz", "c3fcd3d76192e4007dfb496cca67e13b"},
            {"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789", "d174ab98d277d9f5a5611c2c9f419d9f"},
            {"12345678901234567890123456789012345678901234567890123456789012345678901234567890",
             "57edf4a22be3c955ac49da2e2107b67a"},
        };
        for (const auto& [text, want] : vectors)
        {
            CHECK(hex(ame::Md5::of(text, std::strlen(text))) == want);
        }
        // Fed in uneven pieces across block boundaries.
        std::string big(100000, '\0');
        for (size_t i = 0; i < big.size(); ++i)
        {
            big[i] = static_cast<char>(i * 7 + 3);
        }
        ame::Md5 m;
        for (size_t i = 0; i < big.size(); i += 77)
        {
            m.update(big.data() + i, std::min<size_t>(77, big.size() - i));
        }
        CHECK(m.finish() == ame::Md5::of(big.data(), big.size()));
    }

    sh::ResourcePlan samplePlan()
    {
        sh::ResourcePlan p{};
        p.oracle_abi = false;
        p.tgid_y_en = true;
        sh::ResourceBinding b{};
        b.binding = 3;
        b.kind = sh::ResourceKind::sampled_image;
        b.user_data_dword = 5;
        b.table_offset_bytes = 0x40;
        b.descriptor_dwords = 8;
        b.dim = sh::ImageDim::cube;
        b.is_array = true;
        b.array_stride_bytes = 32;
        b.typed_table_slot = 7;
        b.has_inline_desc = true;
        b.inline_desc = {1, 2, 3, 4, 5, 6, 7, 8};
        b.debug_name = "t3";
        p.bindings.push_back(b);
        b.binding = 4;
        b.debug_name.clear();
        p.bindings.push_back(b);
        p.user_data = {{4, 1}, {9, 2}};
        sh::InstResourceInfo info{};
        info.binding = 3;
        info.indexed = true;
        info.index_sgpr = 12;
        p.inst_map[0x10] = info;
        info.binding = 4;
        p.inst_map[0x80] = info;
        p.waterfall_readfirstlanes = {0x20};
        p.single_trip_branches = {0x30, 0x40};
        return p;
    }

    sh::CompiledCompute sampleCompute(uint32_t seed)
    {
        sh::CompiledCompute c{};
        c.spirv.words = {0x07230203u, 0x00010500u, seed, 4, 5};
        c.spirv.dispatch_blocks = 2;
        c.spirv.cfg = sh::CfgForm::structured;
        c.spirv.address_table_binding = 9;
        c.spirv.subgroup_size = 64;
        c.spirv.local_size = {32, 2, 1};
        c.spirv.dual_bank = true;
        c.plan = samplePlan();
        return c;
    }

    sh::CompiledGraphicsStage sampleGraphics()
    {
        sh::CompiledGraphicsStage g{};
        g.spirv = {0x07230203u, 1, 2, 3};
        g.interface.stage = sh::ShaderStage::pixel;
        g.interface.subgroup_size = 32;
        sh::InterfaceLocation in{};
        in.location = 2;
        in.high_half = true;
        in.mode = sh::InterpMode::flat;
        in.semantics = {{"TEXCOORD", 1, 0xF, 0}, {"COLOR", 0, 0x3, 0}};
        g.interface.inputs.push_back(in);
        g.interface.render_targets.push_back({1, sh::IoType::u32, 0xF});
        g.interface.writes_depth = true;
        g.interface.spirv_extensions = {"SPV_EXT_demote_to_helper_invocation"};
        g.resources = samplePlan();
        g.dispatch_blocks = 1;
        g.cfg = sh::CfgForm::dispatch_loop;
        g.cfg_fallback = "irreducible";
        return g;
    }

    template <class T>
    std::vector<uint8_t> encoded(const T& v)
    {
        std::vector<uint8_t> out;
        sh::serialize(v, out);
        return out;
    }

    void testSerialize()
    {
        const auto compute = encoded(sampleCompute(1));
        sh::CompiledCompute c{};
        CHECK(sh::deserialize(compute, c));
        CHECK(encoded(c) == compute);
        CHECK(c.spirv.words == sampleCompute(1).spirv.words);
        CHECK(c.plan.bindings.size() == 2 && c.plan.bindings[0].debug_name == "t3");
        CHECK(c.plan.inst_map.size() == 2 && c.plan.inst_map.at(0x80).binding == 4);
        CHECK(c.spirv.local_size[0] == 32 && c.spirv.dual_bank);

        const auto graphics = encoded(sampleGraphics());
        sh::CompiledGraphicsStage g{};
        CHECK(sh::deserialize(graphics, g));
        CHECK(encoded(g) == graphics);
        CHECK(g.interface.inputs.size() == 1 && g.interface.inputs[0].semantics[1].name == "COLOR");
        CHECK(g.cfg_fallback == "irreducible");

        // Truncated or with trailing bytes: rejected.
        for (size_t cut : {size_t{0}, size_t{1}, graphics.size() / 2, graphics.size() - 1})
        {
            CHECK(!sh::deserialize(std::span<const uint8_t>(graphics.data(), cut), g));
        }
        auto longer = graphics;
        longer.push_back(0);
        CHECK(!sh::deserialize(longer, g));
        // A huge element count does not allocate it.
        auto huge = compute;
        std::memset(huge.data(), 0xFF, 8);
        CHECK(!sh::deserialize(huge, c));
    }

    struct CacheDir
    {
        std::filesystem::path path = std::filesystem::current_path() / "translation_cache_test";
        CacheDir()
        {
            std::filesystem::remove_all(path);
        }
        ~CacheDir()
        {
            std::filesystem::remove_all(path);
        }
    };

    void testCache()
    {
        CacheDir dir;
        d3d::TranslationCache cache;
        cache.open(dir.path, "build-a");
        CHECK(cache.enabled());

        int translations = 0;
        auto translate = [&](uint32_t seed) {
            return [&translations, seed] {
                ++translations;
                return std::optional<sh::CompiledCompute>(sampleCompute(seed));
            };
        };
        const sh::TargetFeatures features{};
        const uint8_t program[] = {1, 2, 3, 4};
        auto key_for = [&](const sh::TargetFeatures& f) {
            return d3d::TranslationCache::keyBase("compute", f).update(program, sizeof(program)).finish();
        };
        const ame::Md5Digest key = key_for(features);

        // Miss: translated and stored. Hit: the same result without translating.
        auto first = cache.getOrTranslate<sh::CompiledCompute>(key, translate(1));
        CHECK(first && translations == 1);
        auto second = cache.getOrTranslate<sh::CompiledCompute>(key, translate(2));
        CHECK(second && translations == 1);
        CHECK(second && encoded(*second) == encoded(sampleCompute(1)));
        CHECK(cache.stats().hits == 1 && cache.stats().misses == 1 && cache.stats().stores == 1);

        // Another target feature or translator environment is another key.
        sh::TargetFeatures no_texel = features;
        no_texel.texel_buffers = false;
        CHECK(key_for(no_texel) != key);
        cache.getOrTranslate<sh::CompiledCompute>(key_for(no_texel), translate(3));
        CHECK(translations == 2);
        CHECK(d3d::TranslationCache::keyBase("graphics", features).finish() !=
              d3d::TranslationCache::keyBase("compute", features).finish());
        const char* old_opt = std::getenv("AME_SPIRV_OPT");
        const std::string saved = old_opt ? old_opt : "";
        ::setenv("AME_SPIRV_OPT", "1", 1);
        const ame::Md5Digest env_key = key_for(features);
        if (old_opt)
        {
            ::setenv("AME_SPIRV_OPT", saved.c_str(), 1);
        }
        else
        {
            ::unsetenv("AME_SPIRV_OPT");
        }
        CHECK(env_key != key);
        CHECK(key_for(features) == key);

        // Another translator build misses the entry and replaces it; the first build then misses too.
        {
            d3d::TranslationCache rebuilt;
            rebuilt.open(dir.path, "build-b");
            auto r = rebuilt.getOrTranslate<sh::CompiledCompute>(key, translate(4));
            CHECK(r && translations == 3 && encoded(*r) == encoded(sampleCompute(4)));
            rebuilt.getOrTranslate<sh::CompiledCompute>(key, translate(5));
            CHECK(translations == 3);
        }
        auto back = cache.getOrTranslate<sh::CompiledCompute>(key, translate(6));
        CHECK(back && translations == 4 && encoded(*back) == encoded(sampleCompute(6)));

        // A damaged or truncated entry is a miss.
        std::filesystem::path entry;
        for (const auto& e : std::filesystem::directory_iterator(dir.path))
        {
            if (e.path().filename().string().starts_with(hex(key)))
            {
                entry = e.path();
            }
        }
        CHECK(!entry.empty());
        const auto size = std::filesystem::file_size(entry);
        {
            std::fstream f(entry, std::ios::in | std::ios::out | std::ios::binary);
            f.seekg(static_cast<std::streamoff>(size - 3));
            const char c = static_cast<char>(f.get());
            f.seekp(static_cast<std::streamoff>(size - 3));
            f.put(static_cast<char>(c ^ 0x5A));
        }
        cache.getOrTranslate<sh::CompiledCompute>(key, translate(7));
        CHECK(translations == 5);
        std::filesystem::resize_file(entry, size / 2);
        cache.getOrTranslate<sh::CompiledCompute>(key, translate(8));
        CHECK(translations == 6);
        cache.getOrTranslate<sh::CompiledCompute>(key, translate(9));
        CHECK(translations == 6);

        // A failed translation is not stored.
        const ame::Md5Digest failing = d3d::TranslationCache::keyBase("compute", features).update("x").finish();
        auto none = [&] {
            ++translations;
            return std::optional<sh::CompiledCompute>{};
        };
        CHECK(!cache.getOrTranslate<sh::CompiledCompute>(failing, none));
        CHECK(!cache.getOrTranslate<sh::CompiledCompute>(failing, none));
        CHECK(translations == 8);

        // Concurrent lookups and stores of one key agree, and leave no temporary files.
        const ame::Md5Digest shared = d3d::TranslationCache::keyBase("compute", features).update("y").finish();
        std::atomic<int> wrong{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t)
        {
            threads.emplace_back([&] {
                for (int i = 0; i < 50; ++i)
                {
                    auto r = cache.getOrTranslate<sh::CompiledCompute>(
                        shared, [] { return std::optional<sh::CompiledCompute>(sampleCompute(42)); });
                    if (!r || r->spirv.words[2] != 42)
                    {
                        ++wrong;
                    }
                }
            });
        }
        for (auto& t : threads)
        {
            t.join();
        }
        CHECK(wrong == 0);
        for (const auto& e : std::filesystem::directory_iterator(dir.path))
        {
            CHECK(e.path().extension() == ".xlat");
        }

        // Small shaders below minCodeBytes bypass disk reads and writes completely.
        const ame::Md5Digest small_key = d3d::TranslationCache::keyBase("compute", features).update("small").finish();
        const auto stats_before = cache.stats();
        int small_calls = 0;
        auto small_translate = [&] {
            ++small_calls;
            return std::optional<sh::CompiledCompute>(sampleCompute(99));
        };
        CHECK(cache.getOrTranslate<sh::CompiledCompute>(small_key, small_translate, 512).has_value());
        CHECK(cache.getOrTranslate<sh::CompiledCompute>(small_key, small_translate, 512).has_value());
        CHECK(small_calls == 2);
        CHECK(cache.stats().hits == stats_before.hits && cache.stats().misses == stats_before.misses &&
              cache.stats().stores == stats_before.stores);

        // Not opened, or opened without a directory: never stores.
        d3d::TranslationCache off;
        off.open({}, "build-a");
        CHECK(!off.enabled());
        int calls = 0;
        auto counted = [&] {
            ++calls;
            return std::optional<sh::CompiledCompute>(sampleCompute(1));
        };
        off.getOrTranslate<sh::CompiledCompute>(key, counted);
        off.getOrTranslate<sh::CompiledCompute>(key, counted);
        CHECK(calls == 2);
    }

    // Every std::getenv("...") under src/shader names a variable the key includes.
    void testEnvironmentListed()
    {
        const auto listed = sh::translatorEnvironmentVariables();
        const std::regex getenv_call(R"(getenv\(\s*"([A-Z0-9_]+)\"\s*\))");
        int found = 0;
        for (const auto& e : std::filesystem::directory_iterator(std::filesystem::path(AME_SOURCE_DIR) / "src/shader"))
        {
            std::ifstream f(e.path());
            std::stringstream ss;
            ss << f.rdbuf();
            const std::string text = ss.str();
            for (std::sregex_iterator it(text.begin(), text.end(), getenv_call), end; it != end; ++it)
            {
                const std::string name = (*it)[1];
                ++found;
                const bool known = std::find(listed.begin(), listed.end(), name) != listed.end();
                if (!known)
                {
                    std::fprintf(stderr, "[FAIL] %s reads %s, which translator_environment_variables() lacks\n",
                                 e.path().filename().string().c_str(), name.c_str());
                    ++g_failures;
                }
            }
        }
        CHECK(found >= 3);
        const std::string_view id = sh::translatorBuildId();
        CHECK(id.size() == 32 && id.find_first_not_of("0123456789abcdef") == std::string_view::npos);
    }

    void testHashProgram()
    {
        auto digest_of = [](const sh::NativeProgram& p) {
            ame::Md5 h;
            d3d::TranslationCache::hashProgram(h, p);
            return h.finish();
        };

        sh::NativeProgram a{};
        a.stage = sh::HwStage::ps;
        a.wave32 = false;
        a.vgpr_count = 16;
        a.sgpr_count = 32;
        a.code = {0xBF810000u, 0xBF800000u};
        a.root_layout.push_back({1u, 0u, 2u, 0u, 4u, 0u});
        a.used_resources.push_back({2u, 1u, 4u, 0u, 8u, 8u, 4u, 0u});
        a.graphics.cb_shader_mask = 0xFu;
        a.graphics.ps_inputs.push_back({1u, 0u, 0xFu, 0u, 0u, 0u, 0u, 0u});
        a.graphics.input_signature.push_back({"TEXCOORD", 0u, 0u, 3u, 0u, 0xFu, 0xFu, 0u});

        sh::NativeProgram b = a;
        CHECK(digest_of(a) == digest_of(b));

        // Every semantic field affecting translation must change the digest.
        sh::NativeProgram diff_stage = a;
        diff_stage.stage = sh::HwStage::vs;
        CHECK(digest_of(a) != digest_of(diff_stage));

        sh::NativeProgram diff_code = a;
        diff_code.code[1] ^= 1u;
        CHECK(digest_of(a) != digest_of(diff_code));

        sh::NativeProgram diff_root = a;
        diff_root.root_layout[0].table_offset_dwords = 4u;
        CHECK(digest_of(a) != digest_of(diff_root));

        sh::NativeProgram diff_sig = a;
        diff_sig.graphics.input_signature[0].semantic_name = "COLOR";
        CHECK(digest_of(a) != digest_of(diff_sig));

        sh::NativeProgram diff_mrt = a;
        diff_mrt.graphics.mrt_patches[0].offset_dwords = 1u;
        diff_mrt.graphics.mrt_patches[0].variants[0][0] = 0x12345678u;
        CHECK(digest_of(a) != digest_of(diff_mrt));
    }
} // namespace

int main()
{
    testMd5();
    testSerialize();
    testCache();
    testEnvironmentListed();
    testHashProgram();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("translation cache tests passed\n");
    return 0;
}
