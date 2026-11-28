#include "common/pe_image.hpp"
#include "common/byte_reader.hpp"
#include "common/pe_structs.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>

namespace ame::pe
{
    namespace
    {
        constexpr uint16_t kDosMagic = 0x5A4D;
        constexpr uint32_t kPeSignature = 0x00004550;
        constexpr uint16_t kPe32PlusMagic = 0x020B;
        constexpr uint16_t kMachineAmd64 = 0x8664;

        constexpr size_t kDirExport = 0;
        constexpr size_t kDirImport = 1;
        constexpr size_t kDirReloc = 5;
        constexpr size_t kDirTls = 9;
    } // namespace

    std::optional<size_t> Image::rvaToFileOffset(uint32_t rva) const noexcept
    {
        if (rva < size_of_headers && rva < raw_bytes.size())
        {
            return rva;
        }
        for (const auto& sec : sections)
        {
            const uint32_t span = std::max(sec.virtual_size, sec.raw_size);
            if (rva >= sec.virtual_address && rva < sec.virtual_address + span)
            {
                const uint32_t delta = rva - sec.virtual_address;
                if (delta < sec.raw_size && static_cast<size_t>(sec.raw_offset) + delta < raw_bytes.size())
                {
                    return static_cast<size_t>(sec.raw_offset) + delta;
                }
                return std::nullopt;
            }
        }
        return std::nullopt;
    }

    std::optional<const ExportSymbol*> Image::findExport(std::string_view name) const noexcept
    {
        for (const auto& exp : exports)
        {
            if (exp.name == name)
            {
                return &exp;
            }
        }
        return std::nullopt;
    }

    std::optional<const ExportSymbol*> Image::findExportOrdinal(uint32_t ordinal) const noexcept
    {
        for (const auto& exp : exports)
        {
            if (exp.ordinal == ordinal)
            {
                return &exp;
            }
        }
        return std::nullopt;
    }

    std::optional<Image> Image::parse(std::span<const uint8_t> data, std::string* error)
    {
        auto fail = [&](std::string msg) -> std::optional<Image> {
            if (error)
            {
                *error = std::move(msg);
            }
            return std::nullopt;
        };

        ByteReader r(data);
        auto dos_magic = r.readAt<uint16_t>(0);
        auto e_lfanew = r.readAt<uint32_t>(0x3C);
        if (!dos_magic || *dos_magic != kDosMagic || !e_lfanew)
        {
            return fail("invalid DOS header");
        }

        const size_t pe_off = *e_lfanew;
        auto pe_sig = r.readAt<uint32_t>(pe_off);
        if (!pe_sig || *pe_sig != kPeSignature)
        {
            return fail("invalid PE signature");
        }

        const size_t coff_off = pe_off + 4;
        auto machine = r.readAt<uint16_t>(coff_off + 0);
        auto num_sections = r.readAt<uint16_t>(coff_off + 2);
        auto opt_size = r.readAt<uint16_t>(coff_off + 16);
        auto characteristics = r.readAt<uint16_t>(coff_off + 18);
        if (!machine || !num_sections || !opt_size || !characteristics)
        {
            return fail("truncated COFF header");
        }
        if (*machine != kMachineAmd64)
        {
            return fail("only x86_64 (AMD64) PE32+ images are supported");
        }

        const size_t opt_off = coff_off + 20;
        auto opt_magic = r.readAt<uint16_t>(opt_off);
        if (!opt_magic || *opt_magic != kPe32PlusMagic || *opt_size < 112)
        {
            return fail("not a PE32+ optional header");
        }

        Image img{};
        img.raw_bytes.assign(data.begin(), data.end());
        img.machine = *machine;
        img.characteristics = *characteristics;
        img.time_date_stamp = r.readAt<uint32_t>(coff_off + offsetof(ImageFileHeader, time_date_stamp)).value_or(0);
        img.entry_point_rva = r.readAt<uint32_t>(opt_off + 16).value_or(0);
        img.image_base = r.readAt<uint64_t>(opt_off + 24).value_or(0);
        img.section_alignment = r.readAt<uint32_t>(opt_off + 32).value_or(0x1000);
        img.file_alignment = r.readAt<uint32_t>(opt_off + 36).value_or(0x200);
        img.size_of_image = r.readAt<uint32_t>(opt_off + 56).value_or(0);
        img.size_of_headers = r.readAt<uint32_t>(opt_off + 60).value_or(0);
        img.check_sum = r.readAt<uint32_t>(opt_off + offsetof(ImageOptionalHeader64, check_sum)).value_or(0);
        img.subsystem = r.readAt<uint16_t>(opt_off + 68).value_or(0);
        img.dll_characteristics = r.readAt<uint16_t>(opt_off + 70).value_or(0);
        img.size_of_stack_reserve = r.readAt<uint64_t>(opt_off + 72).value_or(0);
        img.size_of_stack_commit = r.readAt<uint64_t>(opt_off + 80).value_or(0);
        img.size_of_heap_reserve = r.readAt<uint64_t>(opt_off + 88).value_or(0);
        img.size_of_heap_commit = r.readAt<uint64_t>(opt_off + 96).value_or(0);

        const uint32_t num_dirs = std::min<uint32_t>(r.readAt<uint32_t>(opt_off + 108).value_or(0), 16);
        img.directories.reserve(num_dirs);
        for (uint32_t i = 0; i < num_dirs; ++i)
        {
            DataDirectory dd{};
            dd.rva = r.readAt<uint32_t>(opt_off + 112 + i * 8).value_or(0);
            dd.size = r.readAt<uint32_t>(opt_off + 116 + i * 8).value_or(0);
            img.directories.push_back(dd);
        }

        const size_t sec_table = opt_off + *opt_size;
        img.sections.reserve(*num_sections);
        for (uint16_t i = 0; i < *num_sections; ++i)
        {
            const size_t off = sec_table + static_cast<size_t>(i) * 40;
            auto name_bytes = r.slice(off, 8);
            if (!name_bytes)
            {
                return fail("truncated section table");
            }
            SectionHeader sh{};
            size_t name_len = 0;
            while (name_len < 8 && (*name_bytes)[name_len] != 0)
            {
                ++name_len;
            }
            sh.name.assign(reinterpret_cast<const char*>(name_bytes->data()), name_len);
            sh.virtual_size = r.readAt<uint32_t>(off + 8).value_or(0);
            sh.virtual_address = r.readAt<uint32_t>(off + 12).value_or(0);
            sh.raw_size = r.readAt<uint32_t>(off + 16).value_or(0);
            sh.raw_offset = r.readAt<uint32_t>(off + 20).value_or(0);
            sh.characteristics = r.readAt<uint32_t>(off + 36).value_or(0);
            img.sections.push_back(std::move(sh));
        }

        // Parse exports
        if (img.directories.size() > kDirExport && img.directories[kDirExport].rva != 0)
        {
            const auto& dir = img.directories[kDirExport];
            if (auto exp_off = img.rvaToFileOffset(dir.rva))
            {
                const uint32_t ord_base = r.readAt<uint32_t>(*exp_off + 16).value_or(1);
                const uint32_t num_funcs = r.readAt<uint32_t>(*exp_off + 20).value_or(0);
                const uint32_t num_names = r.readAt<uint32_t>(*exp_off + 24).value_or(0);
                const uint32_t funcs_rva = r.readAt<uint32_t>(*exp_off + 28).value_or(0);
                const uint32_t names_rva = r.readAt<uint32_t>(*exp_off + 32).value_or(0);
                const uint32_t ords_rva = r.readAt<uint32_t>(*exp_off + 36).value_or(0);

                auto funcs_off = img.rvaToFileOffset(funcs_rva);
                if (funcs_off && num_funcs <= 65536)
                {
                    std::vector<ExportSymbol> by_index(num_funcs);
                    for (uint32_t i = 0; i < num_funcs; ++i)
                    {
                        by_index[i].ordinal = ord_base + i;
                        by_index[i].rva = r.readAt<uint32_t>(*funcs_off + static_cast<size_t>(i) * 4).value_or(0);
                        if (by_index[i].rva >= dir.rva && by_index[i].rva < dir.rva + dir.size)
                        {
                            if (auto fwd_off = img.rvaToFileOffset(by_index[i].rva))
                            {
                                by_index[i].forwarder = std::string(r.readCstr(*fwd_off).value_or(""));
                                by_index[i].rva = 0;
                            }
                        }
                    }

                    auto names_off = img.rvaToFileOffset(names_rva);
                    auto ords_off = img.rvaToFileOffset(ords_rva);
                    if (names_off && ords_off)
                    {
                        for (uint32_t i = 0; i < num_names; ++i)
                        {
                            auto name_rva = r.readAt<uint32_t>(*names_off + static_cast<size_t>(i) * 4);
                            auto ord_idx = r.readAt<uint16_t>(*ords_off + static_cast<size_t>(i) * 2);
                            if (name_rva && ord_idx && *ord_idx < num_funcs)
                            {
                                if (auto str_off = img.rvaToFileOffset(*name_rva))
                                {
                                    by_index[*ord_idx].name = std::string(r.readCstr(*str_off).value_or(""));
                                }
                            }
                        }
                    }

                    for (auto& sym : by_index)
                    {
                        if (sym.rva != 0 || !sym.forwarder.empty())
                        {
                            img.exports.push_back(std::move(sym));
                        }
                    }
                }
            }
        }

        // Parse imports
        if (img.directories.size() > kDirImport && img.directories[kDirImport].rva != 0)
        {
            const auto& dir = img.directories[kDirImport];
            if (auto imp_off = img.rvaToFileOffset(dir.rva))
            {
                for (size_t idx = 0;; ++idx)
                {
                    const size_t desc_off = *imp_off + idx * 20;
                    auto orig_first_thunk = r.readAt<uint32_t>(desc_off + 0);
                    auto name_rva = r.readAt<uint32_t>(desc_off + 12);
                    auto first_thunk = r.readAt<uint32_t>(desc_off + 16);
                    if (!orig_first_thunk || !name_rva || !first_thunk ||
                        (*orig_first_thunk == 0 && *name_rva == 0 && *first_thunk == 0))
                    {
                        break;
                    }

                    auto dll_off = img.rvaToFileOffset(*name_rva);
                    if (!dll_off)
                    {
                        continue;
                    }
                    ImportModule mod{};
                    mod.dll_name = std::string(r.readCstr(*dll_off).value_or(""));

                    const uint32_t lookup_rva = (*orig_first_thunk != 0) ? *orig_first_thunk : *first_thunk;
                    auto lookup_off = img.rvaToFileOffset(lookup_rva);
                    if (lookup_off)
                    {
                        for (size_t slot = 0;; ++slot)
                        {
                            auto thunk = r.readAt<uint64_t>(*lookup_off + slot * 8);
                            if (!thunk || *thunk == 0)
                            {
                                break;
                            }
                            ImportSymbol sym{};
                            sym.iat_rva = *first_thunk + static_cast<uint32_t>(slot * 8);
                            if ((*thunk & (1ULL << 63)) != 0)
                            {
                                sym.by_ordinal = true;
                                sym.ordinal = static_cast<uint16_t>(*thunk & 0xFFFF);
                            }
                            else
                            {
                                const uint32_t hint_name_rva = static_cast<uint32_t>(*thunk & 0x7FFFFFFF);
                                if (auto hn_off = img.rvaToFileOffset(hint_name_rva))
                                {
                                    sym.hint = r.readAt<uint16_t>(*hn_off).value_or(0);
                                    sym.name = std::string(r.readCstr(*hn_off + 2).value_or(""));
                                }
                            }
                            mod.symbols.push_back(std::move(sym));
                        }
                    }
                    img.imports.push_back(std::move(mod));
                }
            }
        }

        // Parse base relocations
        if (img.directories.size() > kDirReloc && img.directories[kDirReloc].rva != 0)
        {
            const auto& dir = img.directories[kDirReloc];
            if (auto reloc_off = img.rvaToFileOffset(dir.rva))
            {
                size_t cursor = 0;
                while (cursor + 8 <= dir.size)
                {
                    auto page_rva = r.readAt<uint32_t>(*reloc_off + cursor);
                    auto block_size = r.readAt<uint32_t>(*reloc_off + cursor + 4);
                    if (!page_rva || !block_size || *block_size < 8 || cursor + *block_size > dir.size)
                    {
                        break;
                    }
                    const size_t count = (*block_size - 8) / 2;
                    for (size_t i = 0; i < count; ++i)
                    {
                        auto entry = r.readAt<uint16_t>(*reloc_off + cursor + 8 + i * 2).value_or(0);
                        const uint8_t type = static_cast<uint8_t>(entry >> 12);
                        const uint16_t offset = static_cast<uint16_t>(entry & 0x0FFF);
                        if (type != 0)
                        {
                            img.relocations.push_back({*page_rva + offset, type});
                        }
                    }
                    cursor += *block_size;
                }
            }
        }

        // Parse TLS directory
        if (img.directories.size() > kDirTls && img.directories[kDirTls].rva != 0)
        {
            if (auto tls_off = img.rvaToFileOffset(img.directories[kDirTls].rva))
            {
                TlsDirectory td{};
                td.raw_data_start = r.readAt<uint64_t>(*tls_off + 0).value_or(0);
                td.raw_data_end = r.readAt<uint64_t>(*tls_off + 8).value_or(0);
                td.index_va = r.readAt<uint64_t>(*tls_off + 16).value_or(0);
                td.callbacks_va = r.readAt<uint64_t>(*tls_off + 24).value_or(0);
                td.zero_fill_size = r.readAt<uint32_t>(*tls_off + 32).value_or(0);
                td.characteristics = r.readAt<uint32_t>(*tls_off + 36).value_or(0);
                img.tls = td;
            }
        }

        return img;
    }

    std::optional<Image> Image::loadFile(const std::filesystem::path& path, std::string* error)
    {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f)
        {
            if (error)
            {
                *error = "failed to open PE file: " + path.string();
            }
            return std::nullopt;
        }
        const auto size = f.tellg();
        if (size <= 0)
        {
            if (error)
            {
                *error = "empty PE file: " + path.string();
            }
            return std::nullopt;
        }
        std::vector<uint8_t> buf(static_cast<size_t>(size));
        f.seekg(0);
        f.read(reinterpret_cast<char*>(buf.data()), size);
        return parse(buf, error);
    }

    uint64_t findMappedExport(uint64_t image_base, std::string_view name) noexcept
    {
        if (image_base == 0)
        {
            return 0;
        }
        const auto* base = reinterpret_cast<const uint8_t*>(image_base);
        auto load = [&]<typename T>(uint64_t rva, T& out) { std::memcpy(&out, base + rva, sizeof(T)); };

        ImageDosHeader dos{};
        load(0, dos);
        if (dos.e_magic != kImageDosSignature || dos.e_lfanew <= 0)
        {
            return 0;
        }
        ImageNtHeaders64 nt{};
        load(static_cast<uint64_t>(dos.e_lfanew), nt);
        if (nt.signature != kImageNtSignature || nt.optional_header.magic != kImageNtOptionalHdr64Magic ||
            nt.optional_header.number_of_rva_and_sizes <= kImageDirectoryEntryExport)
        {
            return 0;
        }
        const ImageDataDirectory dir = nt.optional_header.data_directory[kImageDirectoryEntryExport];
        if (dir.virtual_address == 0 || dir.size < sizeof(ImageExportDirectory))
        {
            return 0;
        }
        ImageExportDirectory exp{};
        load(dir.virtual_address, exp);
        for (uint32_t i = 0; i < exp.number_of_names; ++i)
        {
            uint32_t name_rva = 0;
            load(exp.address_of_names + i * uint64_t{sizeof(uint32_t)}, name_rva);
            if (std::string_view(reinterpret_cast<const char*>(base + name_rva)) != name)
            {
                continue;
            }
            uint16_t index = 0;
            load(exp.address_of_name_ordinals + i * uint64_t{sizeof(uint16_t)}, index);
            if (index >= exp.number_of_functions)
            {
                return 0;
            }
            uint32_t fn_rva = 0;
            load(exp.address_of_functions + index * uint64_t{sizeof(uint32_t)}, fn_rva);
            return fn_rva ? image_base + fn_rva : 0;
        }
        return 0;
    }
} // namespace ame::pe
