#pragma once

#include "common/md5.hpp"
#include "shader/compiler.hpp"
#include "shader/serialize.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace ame::xbox::d3d12
{
    // Translation results (shader/serialize.hpp) kept across runs. One zlib-compressed file per key under
    // `<shader cache>/translations/`. An entry is used only when its header names the same key and translator
    // build; damaged entries miss and are replaced on the next store. Thread-safe once opened.
    class TranslationCache
    {
      public:
        // Tiny RDNA2 programs (< 256 instructions) translate in microseconds — faster than disk I/O.
        static constexpr size_t kDefaultMinCodeBytes = 1024;

        // Until opened (or with an empty directory) nothing is loaded or stored.
        void open(std::filesystem::path dir, std::string_view build_id);
        bool enabled() const noexcept { return !dir_.empty(); }
        void setMinCodeBytes(size_t bytes) noexcept { min_code_bytes_ = bytes; }
        size_t minCodeBytes() const noexcept { return min_code_bytes_; }

        // The key of one translation: everything its output depends on besides what the caller adds (the program
        // bytes and the stage's options): the kind of translation, the translator's environment switches and the
        // target features. The translator build is checked separately, so a rebuild replaces entries in place.
        static Md5 keyBase(std::string_view kind, const shader::TargetFeatures& features);
        // Canonical lossless hash of an extracted NativeProgram (machine code + FSSM metadata + D3D signatures),
        // independent of DXBC container headers/names so duplicate shaders across containers share one translation.
        static void hashProgram(Md5& h, const shader::NativeProgram& program);

        // The cached result for `key`, else translate()'s (std::optional<T>), which is stored when it succeeds.
        // Programs smaller than `min_code_bytes_` bypass disk reads and writes completely.
        template <class T, class Translate>
        std::optional<T> getOrTranslate(const Md5Digest& key, Translate&& translate,
                                        size_t code_bytes = SIZE_MAX) const
        {
            const bool cacheable = enabled() && code_bytes >= min_code_bytes_;
            if (cacheable)
            {
                T cached{};
                if (const auto payload = load(key); payload && shader::deserialize(*payload, cached))
                {
                    count(true);
                    return cached;
                }
                count(false);
            }
            std::optional<T> out = translate();
            if (out && cacheable)
            {
                std::vector<uint8_t> payload;
                shader::serialize(*out, payload);
                store(key, payload);
            }
            return out;
        }

        std::optional<std::vector<uint8_t>> load(const Md5Digest& key) const;
        void store(const Md5Digest& key, std::span<const uint8_t> payload) const;

        struct Counts
        {
            uint64_t hits{0};
            uint64_t misses{0};
            uint64_t stores{0};
        };
        Counts stats() const noexcept;

      private:
        std::filesystem::path pathOf(const Md5Digest& key) const;
        void count(bool hit) const;

        std::filesystem::path dir_{};
        Md5Digest build_id_{};
        size_t min_code_bytes_{kDefaultMinCodeBytes};
        mutable std::atomic<uint64_t> hits_{0};
        mutable std::atomic<uint64_t> misses_{0};
        mutable std::atomic<uint64_t> stores_{0};
        mutable std::atomic<uint64_t> lookups_{0};
    };
} // namespace ame::xbox::d3d12
