#pragma once

#include "common/pe_image.hpp"
#include "nt/apiset.hpp"
#include "nt/ldr.hpp"
#include "nt/memory_space.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ame::nt
{
    struct UnresolvedImport
    {
        std::string dll{};
        std::string symbol{};
        uint16_t ordinal{};
        bool by_ordinal{false};
    };

    struct MappedModule
    {
        std::string name{};
        std::filesystem::path path{};
        uint64_t base_va{};
        uint64_t size{};
        uint64_t entry_point_va{};
        uint16_t tls_index{0xFFFF};
        bool is_dll{false};
        bool dll_main_called{false};
        std::vector<uint64_t> tls_callbacks{};
        std::vector<UnresolvedImport> unresolved_imports{};
        pe::Image parsed{};
    };

    using ImportResolverFn = std::function<uint64_t(std::string_view dll, const pe::ImportSymbol& sym)>;

    class PeLoader
    {
      public:
        explicit PeLoader(MemorySpace& mem) noexcept
            : mem_(mem)
        {
        }

        void setLdr(LdrTable* ldr) noexcept { ldr_ = ldr; }
        void setApiset(const ApisetSchema* apiset) noexcept { apiset_ = apiset; }
        void setTlsArray(uint64_t* tls_array, size_t max_slots) noexcept
        {
            tls_array_ = tls_array;
            max_tls_slots_ = max_slots;
            next_tls_slot_ = 0;
        }
        void setSysroot(std::filesystem::path sysroot)
        {
            sysroot_ = std::move(sysroot);
            addSearchPath(sysroot_);
        }
        const std::filesystem::path& sysroot() const noexcept { return sysroot_; }
        void addSearchPath(std::filesystem::path dir);
        void setOnModuleLoaded(std::function<void(const MappedModule&)> cb) { on_module_loaded_ = std::move(cb); }

        MappedModule* loadModule(const std::filesystem::path& path, const ImportResolverFn& resolver,
                                   std::string* error = nullptr);
        MappedModule* loadOrFindModule(std::string_view dll_name, const ImportResolverFn& resolver,
                                           std::string* error = nullptr);

        MappedModule* findModule(std::string_view name) const noexcept;
        const std::vector<std::unique_ptr<MappedModule>>& loadedModules() const noexcept { return modules_; }
        // Modules in topological initialization order (dependencies before dependents).
        const std::vector<MappedModule*>& initOrder() const noexcept { return init_order_; }
        uint64_t resolveExport(const MappedModule& mod, std::string_view name) const noexcept;
        uint64_t resolveExportOrdinal(const MappedModule& mod, uint32_t ordinal) const noexcept;

        static void invokeTlsCallbacks(const MappedModule& mod, uint32_t reason) noexcept;
        static bool invokeDllMain(MappedModule& mod, uint32_t reason) noexcept;

        struct AlignedBlock
        {
            void* ptr{nullptr};
            size_t alignment{16};

            AlignedBlock() = default;
            AlignedBlock(void* p, size_t a) noexcept
                : ptr(p),
                  alignment(a)
            {
            }
            ~AlignedBlock();
            AlignedBlock(const AlignedBlock&) = delete;
            AlignedBlock& operator=(const AlignedBlock&) = delete;
            AlignedBlock(AlignedBlock&& other) noexcept
                : ptr(other.ptr),
                  alignment(other.alignment)
            {
                other.ptr = nullptr;
            }
            AlignedBlock& operator=(AlignedBlock&& other) noexcept;
        };

        // Allocates and copies static TLS templates for all currently loaded modules into a worker thread's TLS array.
        void initializeThreadStaticTls(uint64_t* thread_tls_array, size_t max_slots,
                                          std::vector<AlignedBlock>& out_blocks) const;

      private:
        struct StaticTlsTemplate
        {
            uint32_t slot{};
            uint64_t raw_start{};
            size_t raw_len{};
            size_t alloc_size{};
            size_t alignment{16};
        };

        static std::string normalizeName(std::string_view name);
        std::vector<std::string> candidateDllNames(std::string_view dll_name) const;
        std::filesystem::path findInSearchPaths(std::string_view target_dll) const;

        uint64_t resolveExportSymbol(const MappedModule& mod, const pe::ExportSymbol& exp, int depth) const noexcept;
        uint16_t initializeStaticTls(const pe::Image& parsed, uint64_t base, uint64_t size, int64_t delta,
                                       std::vector<uint64_t>& out_callbacks);

        MemorySpace& mem_;
        LdrTable* ldr_{nullptr};
        const ApisetSchema* apiset_{nullptr};
        uint64_t* tls_array_{nullptr};
        size_t max_tls_slots_{0};
        size_t next_tls_slot_{0};
        std::filesystem::path sysroot_{};
        std::vector<std::filesystem::path> search_paths_{};
        std::function<void(const MappedModule&)> on_module_loaded_{};
        mutable std::mutex tls_mutex_{};
        std::vector<StaticTlsTemplate> tls_templates_{};
        std::vector<AlignedBlock> tls_blocks_{};
        std::vector<std::unique_ptr<MappedModule>> modules_{};
        std::vector<MappedModule*> init_order_{};
        std::unordered_map<std::string, MappedModule*> by_name_{};
    };
} // namespace ame::nt
