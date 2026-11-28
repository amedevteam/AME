#include "nt/pe_loader.hpp"
#include "common/log.hpp"
#include "common/types.hpp"
#include "platform/native_exec.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstring>
#include <new>

namespace ame::nt
{
    namespace
    {
        constexpr uint32_t kSecMemExecute = 0x20000000;
        constexpr uint32_t kSecMemRead = 0x40000000;
        constexpr uint32_t kSecMemWrite = 0x80000000;
        constexpr uint8_t kRelocDir64 = 10;
        constexpr int kMaxForwarderDepth = 8;

        uint32_t sectionToNtProt(uint32_t ch) noexcept
        {
            const bool r = (ch & kSecMemRead) != 0;
            const bool w = (ch & kSecMemWrite) != 0;
            const bool x = (ch & kSecMemExecute) != 0;
            if (x && w) return kPageExecuteReadWrite;
            if (x && r) return kPageExecuteRead;
            if (x) return kPageExecute;
            if (w) return kPageReadWrite;
            if (r) return kPageReadOnly;
            return kPageNoAccess;
        }

        std::string ensureDllExtension(std::string lower_name)
        {
            if (lower_name.find('.') == std::string::npos)
            {
                lower_name += ".dll";
            }
            return lower_name;
        }
    } // namespace

    PeLoader::AlignedBlock::~AlignedBlock()
    {
        if (ptr)
        {
            ::operator delete(ptr, std::align_val_t{alignment});
        }
    }

    PeLoader::AlignedBlock& PeLoader::AlignedBlock::operator=(AlignedBlock&& other) noexcept
    {
        if (this != &other)
        {
            if (ptr)
            {
                ::operator delete(ptr, std::align_val_t{alignment});
            }
            ptr = other.ptr;
            alignment = other.alignment;
            other.ptr = nullptr;
        }
        return *this;
    }

    std::string PeLoader::normalizeName(std::string_view name)
    {
        std::string out;
        out.reserve(name.size());
        for (char c : name)
        {
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
        return out;
    }

    std::vector<std::string> PeLoader::candidateDllNames(std::string_view dll_name) const
    {
        // Strip any path prefix if present.
        const size_t slash = dll_name.find_last_of("\\/");
        if (slash != std::string_view::npos)
        {
            dll_name = dll_name.substr(slash + 1);
        }

        const std::string lower = ensureDllExtension(normalizeName(dll_name));
        std::vector<std::string> candidates;
        candidates.push_back(lower);

        if (apiset_)
        {
            if (auto resolved = apiset_->resolve(lower))
            {
                if (*resolved != lower)
                {
                    candidates.push_back(std::move(*resolved));
                }
            }
        }

        auto push_unique = [&](const char* name) {
            if (std::find(candidates.begin(), candidates.end(), name) == candidates.end())
            {
                candidates.emplace_back(name);
            }
        };

        if (lower == "kernel32.dll")
        {
            push_unique("kernel32legacy.dll");
            push_unique("kernelbase.dll");
            push_unique("ntdll.dll");
        }
        else if (lower.starts_with("api-ms-win-crt-"))
        {
            push_unique("ucrtbase.dll");
        }
        else if (lower.starts_with("api-ms-win-core-") || lower.starts_with("api-ms-win-security-") ||
                 lower.starts_with("api-ms-win-eventing-") || lower.starts_with("ext-ms-win-"))
        {
            if (lower.starts_with("api-ms-win-core-rtlsupport-") ||
                lower.starts_with("api-ms-win-core-apiquery-") ||
                lower.starts_with("api-ms-win-eventing-provider-"))
            {
                push_unique("ntdll.dll");
                push_unique("kernelbase.dll");
            }
            else
            {
                push_unique("kernelbase.dll");
                push_unique("kernel32legacy.dll");
                push_unique("ntdll.dll");
            }
        }
        return candidates;
    }

    void PeLoader::addSearchPath(std::filesystem::path dir)
    {
        if (dir.empty())
        {
            return;
        }
        if (std::find(search_paths_.begin(), search_paths_.end(), dir) == search_paths_.end())
        {
            search_paths_.push_back(std::move(dir));
        }
    }

    std::filesystem::path PeLoader::findInSearchPaths(std::string_view target_dll) const
    {
        if (search_paths_.empty())
        {
            return {};
        }

        const std::string target_lower = normalizeName(target_dll);
        std::error_code ec;

        for (const auto& root : search_paths_)
        {
            const std::filesystem::path dirs[] = {
                root,
                root / "System32",
                root / "system32",
                root / "Windows" / "System32",
                root / "Windows" / "system32",
            };
            for (const auto& dir : dirs)
            {
                if (!std::filesystem::is_directory(dir, ec))
                {
                    continue;
                }
                const auto direct = dir / target_lower;
                if (std::filesystem::is_regular_file(direct, ec))
                {
                    return direct;
                }
                for (const auto& entry : std::filesystem::directory_iterator(dir, ec))
                {
                    if (!entry.is_regular_file(ec))
                    {
                        continue;
                    }
                    if (normalizeName(entry.path().filename().string()) == target_lower)
                    {
                        return entry.path();
                    }
                }
            }
        }
        return {};
    }

    MappedModule* PeLoader::findModule(std::string_view name) const noexcept
    {
        for (const auto& candidate : candidateDllNames(name))
        {
            if (auto it = by_name_.find(candidate); it != by_name_.end())
            {
                return it->second;
            }
        }
        return nullptr;
    }

    uint64_t PeLoader::resolveExportSymbol(const MappedModule& mod, const pe::ExportSymbol& exp,
                                              int depth) const noexcept
    {
        if (depth > kMaxForwarderDepth)
        {
            return 0;
        }
        if (exp.rva != 0)
        {
            return mod.base_va + exp.rva;
        }
        if (exp.forwarder.empty())
        {
            return 0;
        }

        const size_t dot = exp.forwarder.rfind('.');
        if (dot == std::string::npos || dot == 0 || dot + 1 >= exp.forwarder.size())
        {
            return 0;
        }

        const std::string_view fwd_dll = std::string_view(exp.forwarder).substr(0, dot);
        const std::string_view fwd_sym = std::string_view(exp.forwarder).substr(dot + 1);

        for (const auto& candidate : candidateDllNames(fwd_dll))
        {
            auto it = by_name_.find(candidate);
            if (it == by_name_.end())
            {
                continue;
            }
            const MappedModule* target_mod = it->second;
            if (fwd_sym.size() > 1 && fwd_sym[0] == '#')
            {
                uint32_t ordinal = 0;
                const auto [ptr, ec] =
                    std::from_chars(fwd_sym.data() + 1, fwd_sym.data() + fwd_sym.size(), ordinal);
                if (ec != std::errc{} || ptr != fwd_sym.data() + fwd_sym.size())
                {
                    return 0;
                }
                if (auto target_exp = target_mod->parsed.findExportOrdinal(ordinal))
                {
                    if (uint64_t addr = resolveExportSymbol(*target_mod, **target_exp, depth + 1); addr != 0)
                    {
                        return addr;
                    }
                }
            }
            else if (auto target_exp = target_mod->parsed.findExport(fwd_sym))
            {
                if (uint64_t addr = resolveExportSymbol(*target_mod, **target_exp, depth + 1); addr != 0)
                {
                    return addr;
                }
            }
        }
        return 0;
    }

    uint64_t PeLoader::resolveExport(const MappedModule& mod, std::string_view name) const noexcept
    {
        auto exp = mod.parsed.findExport(name);
        if (!exp)
        {
            return 0;
        }
        return resolveExportSymbol(mod, **exp, 0);
    }

    uint64_t PeLoader::resolveExportOrdinal(const MappedModule& mod, uint32_t ordinal) const noexcept
    {
        auto exp = mod.parsed.findExportOrdinal(ordinal);
        if (!exp)
        {
            return 0;
        }
        return resolveExportSymbol(mod, **exp, 0);
    }

    uint16_t PeLoader::initializeStaticTls(const pe::Image& parsed, uint64_t base, uint64_t size, int64_t delta,
                                              std::vector<uint64_t>& out_callbacks)
    {
        if (!parsed.tls)
        {
            return 0xFFFF;
        }

        const auto& tls = *parsed.tls;
        auto relocate_va = [delta](uint64_t va) noexcept -> uint64_t {
            return va ? static_cast<uint64_t>(static_cast<int64_t>(va) + delta) : 0;
        };

        // Extract relocated TLS callbacks (null-terminated array of PIMAGE_TLS_CALLBACK).
        const uint64_t callbacks_va = relocate_va(tls.callbacks_va);
        if (callbacks_va >= base && callbacks_va + sizeof(uint64_t) <= base + size)
        {
            const uint64_t max_entries = (base + size - callbacks_va) / sizeof(uint64_t);
            const auto* cb_table = reinterpret_cast<const uint64_t*>(callbacks_va);
            for (uint64_t i = 0; i < std::min<uint64_t>(max_entries, 64u); ++i)
            {
                if (cb_table[i] == 0)
                {
                    break;
                }
                out_callbacks.push_back(cb_table[i]);
            }
        }

        if (!tls_array_ || next_tls_slot_ >= max_tls_slots_)
        {
            return 0xFFFF;
        }

        const uint64_t raw_start = relocate_va(tls.raw_data_start);
        const uint64_t raw_end = relocate_va(tls.raw_data_end);
        const uint64_t index_va = relocate_va(tls.index_va);

        size_t raw_len = 0;
        if (raw_start != 0 && raw_end > raw_start && raw_start >= base && raw_end <= base + size)
        {
            raw_len = static_cast<size_t>(raw_end - raw_start);
        }

        const size_t total_len = std::max<size_t>(raw_len + static_cast<size_t>(tls.zero_fill_size), 16);
        size_t align = 16;
        const uint32_t align_bits = (tls.characteristics >> 20) & 0xFu;
        if (align_bits > 0)
        {
            align = std::clamp<size_t>(size_t{1} << (align_bits - 1), 16, kPageSize);
        }

        const size_t alloc_size = alignUp(total_len, align);
        void* block = ::operator new(alloc_size, std::align_val_t{align});
        std::memset(block, 0, alloc_size);
        if (raw_len > 0)
        {
            std::memcpy(block, reinterpret_cast<const void*>(raw_start), raw_len);
        }

        const uint32_t slot = static_cast<uint32_t>(next_tls_slot_++);
        tls_array_[slot] = reinterpret_cast<uint64_t>(block);
        {
            std::lock_guard lock(tls_mutex_);
            tls_blocks_.emplace_back(block, align);
            tls_templates_.push_back(StaticTlsTemplate{slot, raw_start, raw_len, alloc_size, align});
        }

        if (index_va >= base && index_va + sizeof(uint32_t) <= base + size)
        {
            std::memcpy(reinterpret_cast<void*>(index_va), &slot, sizeof(slot));
        }

        AME_LOG_INFO("loader", "Initialized static TLS slot %u (raw=%zu, zero=%u, block=0x%llX)", slot, raw_len,
                     tls.zero_fill_size, static_cast<unsigned long long>(reinterpret_cast<uint64_t>(block)));
        return static_cast<uint16_t>(slot);
    }

    void PeLoader::initializeThreadStaticTls(uint64_t* thread_tls_array, size_t max_slots,
                                                 std::vector<AlignedBlock>& out_blocks) const
    {
        if (!thread_tls_array)
        {
            return;
        }
        std::vector<StaticTlsTemplate> templates_copy;
        {
            std::lock_guard lock(tls_mutex_);
            templates_copy = tls_templates_;
        }
        for (const auto& tmpl : templates_copy)
        {
            if (tmpl.slot >= max_slots)
            {
                continue;
            }
            void* block = ::operator new(tmpl.alloc_size, std::align_val_t{tmpl.alignment});
            std::memset(block, 0, tmpl.alloc_size);
            if (tmpl.raw_len > 0 && tmpl.raw_start != 0)
            {
                std::memcpy(block, reinterpret_cast<const void*>(tmpl.raw_start), tmpl.raw_len);
            }
            thread_tls_array[tmpl.slot] = reinterpret_cast<uint64_t>(block);
            out_blocks.emplace_back(block, tmpl.alignment);
        }
    }

    void PeLoader::invokeTlsCallbacks(const MappedModule& mod, uint32_t reason) noexcept
    {
        for (uint64_t cb_va : mod.tls_callbacks)
        {
            if (cb_va != 0)
            {
                (void)platform::callGuestEntry(cb_va, mod.base_va, reason, 0, 0);
            }
        }
    }

    bool PeLoader::invokeDllMain(MappedModule& mod, uint32_t reason) noexcept
    {
        if (!mod.is_dll || mod.entry_point_va == 0)
        {
            return true;
        }
        if (reason == 1u /*DLL_PROCESS_ATTACH*/ && mod.dll_main_called)
        {
            return true;
        }
        const uint64_t ret = platform::callGuestEntry(mod.entry_point_va, mod.base_va, reason, 0, 0);
        if (reason == 1u)
        {
            mod.dll_main_called = true;
        }
        return (ret & 0xFFFFFFFFu) != 0;
    }

    MappedModule* PeLoader::loadOrFindModule(std::string_view dll_name, const ImportResolverFn& resolver,
                                                  std::string* error)
    {
        if (auto* existing = findModule(dll_name))
        {
            return existing;
        }

        for (const auto& candidate : candidateDllNames(dll_name))
        {
            const auto found_path = findInSearchPaths(candidate);
            if (!found_path.empty())
            {
                return loadModule(found_path, resolver, error);
            }
        }

        if (error)
        {
            *error = "module not found in loaded modules or search paths: " + std::string(dll_name);
        }
        return nullptr;
    }

    MappedModule* PeLoader::loadModule(const std::filesystem::path& path, const ImportResolverFn& resolver,
                                          std::string* error)
    {
        const std::string key = normalizeName(path.filename().string());
        if (auto it = by_name_.find(key); it != by_name_.end())
        {
            return it->second;
        }

        auto fail = [&](std::string msg) -> MappedModule* {
            if (error)
            {
                *error = std::move(msg);
            }
            return nullptr;
        };

        auto parsed = pe::Image::loadFile(path, error);
        if (!parsed)
        {
            return nullptr;
        }

        uint64_t base = parsed->image_base;
        uint64_t size = alignUp(parsed->size_of_image, kPageSize);
        if (mem_.allocate(base, size, kMemReserve | kMemCommit, kPageReadWrite) != kStatusSuccess)
        {
            base = 0;
            size = alignUp(parsed->size_of_image, kPageSize);
            if (mem_.allocate(base, size, kMemReserve | kMemCommit, kPageReadWrite) != kStatusSuccess)
            {
                return fail("failed to allocate virtual memory for image");
            }
        }

        auto* dst = reinterpret_cast<uint8_t*>(base);
        const size_t hdr_bytes = std::min<size_t>(parsed->size_of_headers, parsed->raw_bytes.size());
        std::memcpy(dst, parsed->raw_bytes.data(), hdr_bytes);

        for (const auto& sec : parsed->sections)
        {
            if (sec.raw_size == 0)
            {
                continue;
            }
            if (static_cast<size_t>(sec.raw_offset) + sec.raw_size > parsed->raw_bytes.size() ||
                static_cast<uint64_t>(sec.virtual_address) + sec.raw_size > size)
            {
                return fail("section out of image bounds: " + sec.name);
            }
            std::memcpy(dst + sec.virtual_address, parsed->raw_bytes.data() + sec.raw_offset, sec.raw_size);
        }

        // Apply base relocations if not loaded at preferred image base.
        const int64_t delta = static_cast<int64_t>(base - parsed->image_base);
        if (delta != 0)
        {
            for (const auto& rel : parsed->relocations)
            {
                if (rel.type == kRelocDir64 && static_cast<uint64_t>(rel.rva) + 8 <= size)
                {
                    uint64_t val = 0;
                    std::memcpy(&val, dst + rel.rva, 8);
                    val = static_cast<uint64_t>(static_cast<int64_t>(val) + delta);
                    std::memcpy(dst + rel.rva, &val, 8);
                }
            }
        }

        // Initialize static TLS & extract relocated TLS callbacks before locking down section protections.
        std::vector<uint64_t> tls_callbacks;
        const uint16_t tls_index = initializeStaticTls(*parsed, base, size, delta, tls_callbacks);

        auto mod = std::make_unique<MappedModule>();
        mod->name = path.filename().string();
        mod->path = path;
        mod->base_va = base;
        mod->size = size;
        mod->entry_point_va = parsed->entry_point_rva ? (base + parsed->entry_point_rva) : 0;
        mod->tls_index = tls_index;
        mod->is_dll = (parsed->characteristics & 0x2000u /*IMAGE_FILE_DLL*/) != 0;
        mod->tls_callbacks = std::move(tls_callbacks);
        mod->parsed = std::move(*parsed);

        // Register before binding IAT imports so cyclic DLL dependencies resolve cleanly without infinite recursion.
        MappedModule* ptr = mod.get();
        by_name_[key] = ptr;
        modules_.push_back(std::move(mod));

        // Bind IAT imports (recursively loading missing DLLs from search_paths_ when configured).
        size_t resolved_count = 0;
        size_t unresolved_count = 0;
        for (const auto& mod_imp : ptr->parsed.imports)
        {
            for (const auto& sym : mod_imp.symbols)
            {
                if (static_cast<uint64_t>(sym.iat_rva) + 8 > size)
                {
                    continue;
                }
                uint64_t target = resolver ? resolver(mod_imp.dll_name, sym) : 0;
                if (target == 0)
                {
                    for (const auto& candidate : candidateDllNames(mod_imp.dll_name))
                    {
                        MappedModule* dep = nullptr;
                        if (auto it = by_name_.find(candidate); it != by_name_.end())
                        {
                            dep = it->second;
                        }
                        else if (!search_paths_.empty())
                        {
                            const auto dep_path = findInSearchPaths(candidate);
                            if (!dep_path.empty())
                            {
                                dep = loadModule(dep_path, resolver, nullptr);
                            }
                        }
                        if (!dep)
                        {
                            continue;
                        }
                        target = sym.by_ordinal ? resolveExportOrdinal(*dep, sym.ordinal)
                                                : resolveExport(*dep, sym.name);
                        if (target != 0)
                        {
                            break;
                        }
                    }
                }
                if (target != 0)
                {
                    std::memcpy(dst + sym.iat_rva, &target, 8);
                    ++resolved_count;
                }
                else
                {
                    ++unresolved_count;
                    ptr->unresolved_imports.push_back(
                        UnresolvedImport{mod_imp.dll_name, sym.name, sym.ordinal, sym.by_ordinal});
                }
            }
        }

        // Apply final section protections.
        for (const auto& sec : ptr->parsed.sections)
        {
            uint64_t sec_base = base + sec.virtual_address;
            uint64_t sec_size = alignUp(std::max(sec.virtual_size, sec.raw_size), kPageSize);
            if (sec_size == 0)
            {
                continue;
            }
            uint32_t old_prot = 0;
            mem_.protect(sec_base, sec_size, sectionToNtProt(sec.characteristics), old_prot);
        }

        if (ldr_)
        {
            ldr_->addModule(ptr->base_va, static_cast<uint32_t>(ptr->size), ptr->entry_point_va, ptr->name,
                             ptr->path.string(), ptr->tls_index);
        }

        init_order_.push_back(ptr);

        if (on_module_loaded_)
        {
            on_module_loaded_(*ptr);
        }

        AME_LOG_INFO("loader", "Mapped %s at 0x%llX (size 0x%llX, imports resolved=%zu unresolved=%zu, tls_cb=%zu)",
                      ptr->name.c_str(), static_cast<unsigned long long>(ptr->base_va),
                      static_cast<unsigned long long>(ptr->size), resolved_count, unresolved_count,
                      ptr->tls_callbacks.size());
        return ptr;
    }
} // namespace ame::nt
