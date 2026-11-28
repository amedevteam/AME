#include "xbox/d3d12/translation_cache.hpp"

#include "common/file_util.hpp"
#include "common/log.hpp"
#include "shader/compiler.hpp"

#include <zlib.h>

#include <cstring>
#include <string>
#include <type_traits>

namespace ame::xbox::d3d12
{
    namespace
    {
        constexpr char kMagic[8] = {'A', 'M', 'E', 'X', 'L', 'A', 'T', '1'};

        struct EntryHeader
        {
            char magic[8];
            Md5Digest build_id;
            Md5Digest key;
            uint64_t payload_size; // before compression
        };
        static_assert(sizeof(EntryHeader) == 48 && std::is_trivially_copyable_v<EntryHeader>);

        // Hashed as raw bytes, so a new feature flag changes every key.
        static_assert(std::has_unique_object_representations_v<shader::TargetFeatures>);
    } // namespace

    void TranslationCache::open(std::filesystem::path dir, std::string_view build_id)
    {
        if (dir.empty())
        {
            return;
        }
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec)
        {
            AME_LOG_WARN("d3d12_xs", "translation cache: cannot create %s (%s); disabled", dir.string().c_str(),
                         ec.message().c_str());
            return;
        }
        dir_ = std::move(dir);
        build_id_ = Md5::of(build_id.data(), build_id.size());
        AME_LOG_INFO("d3d12_xs", "translation cache: %s (translator build %.*s)", dir_.string().c_str(),
                     static_cast<int>(build_id.size()), build_id.data());
    }

    Md5 TranslationCache::keyBase(std::string_view kind, const shader::TargetFeatures& features)
    {
        Md5 h;
        const std::string env = shader::translatorEnvironment();
        const uint64_t sizes[2] = {kind.size(), env.size()};
        h.updateValue(sizes).update(kind).update(env).updateValue(features);
        return h;
    }

    std::filesystem::path TranslationCache::pathOf(const Md5Digest& key) const
    {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string name;
        for (const uint8_t b : key)
        {
            name += kHex[b >> 4];
            name += kHex[b & 15];
        }
        return dir_ / (name + ".xlat");
    }

    std::optional<std::vector<uint8_t>> TranslationCache::load(const Md5Digest& key) const
    {
        if (!enabled())
        {
            return std::nullopt;
        }
        const auto file = readFile(pathOf(key));
        EntryHeader h{};
        if (!file || file->size() < sizeof(h))
        {
            return std::nullopt;
        }
        std::memcpy(&h, file->data(), sizeof(h));
        std::optional<std::vector<uint8_t>> out;
        if (std::memcmp(h.magic, kMagic, sizeof(kMagic)) == 0 && h.build_id == build_id_ && h.key == key &&
            h.payload_size <= (uint64_t{1} << 32))
        {
            // zlib checks the stream's Adler-32, so a damaged entry fails here.
            std::vector<uint8_t> payload(h.payload_size);
            uLongf size = static_cast<uLongf>(payload.size());
            if (uncompress(payload.data(), &size, file->data() + sizeof(h),
                           static_cast<uLong>(file->size() - sizeof(h))) == Z_OK &&
                size == payload.size())
            {
                out = std::move(payload);
            }
        }
        return out;
    }

    void TranslationCache::store(const Md5Digest& key, std::span<const uint8_t> payload) const
    {
        if (!enabled())
        {
            return;
        }
        EntryHeader h{};
        std::memcpy(h.magic, kMagic, sizeof(kMagic));
        h.build_id = build_id_;
        h.key = key;
        h.payload_size = payload.size();
        uLongf packed = compressBound(static_cast<uLong>(payload.size()));
        std::vector<uint8_t> file(sizeof(h) + packed);
        // Level 1: GTA 6 translations still shrink about 3x, and the cold boot that fills the cache stays cheap.
        if (compress2(file.data() + sizeof(h), &packed, payload.data(), static_cast<uLong>(payload.size()), 1) != Z_OK)
        {
            return;
        }
        std::memcpy(file.data(), &h, sizeof(h));
        file.resize(sizeof(h) + packed);
        if (writeFileAtomic(pathOf(key), file, uniqueTempSuffix()))
        {
            stores_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void TranslationCache::count(bool hit) const
    {
        (hit ? hits_ : misses_).fetch_add(1, std::memory_order_relaxed);
        if (lookups_.fetch_add(1, std::memory_order_relaxed) % 5000 == 4999)
        {
            const Counts c = stats();
            AME_LOG_INFO("d3d12_xs", "translation cache: %llu hits, %llu misses, %llu stored",
                         static_cast<unsigned long long>(c.hits), static_cast<unsigned long long>(c.misses),
                         static_cast<unsigned long long>(c.stores));
        }
    }

    TranslationCache::Counts TranslationCache::stats() const noexcept
    {
        return {hits_.load(std::memory_order_relaxed), misses_.load(std::memory_order_relaxed),
                stores_.load(std::memory_order_relaxed)};
    }
} // namespace ame::xbox::d3d12
