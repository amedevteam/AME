#include "nt/ldr.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace ame::nt
{
    namespace
    {
        constexpr uint32_t kLdrpImageDll = 0x00000004u;
        constexpr uint32_t kLdrpEntryProcessed = 0x00004000u;
        constexpr uint32_t kLdrpProcessAttachCalled = 0x00080000u;
        constexpr uint32_t kRtlUserProcParamsNormalized = 0x00000001u;

        uint32_t computeLdrNameHash(std::u16string_view name) noexcept
        {
            uint32_t hash = 0;
            for (char16_t ch : name)
            {
                if (ch >= u'a' && ch <= u'z')
                {
                    ch = static_cast<char16_t>(ch - u'a' + u'A');
                }
                hash = hash * 65599u + static_cast<uint32_t>(ch);
            }
            return hash;
        }
    } // namespace

    LdrTable::LdrTable()
        : peb_ldr_(std::make_unique<PebLdrData64>()),
          proc_params_buf_(std::make_unique<ProcessParamsBlock>())
    {
        resetListsLocked();

        ProcessLaunchParams defaults{};
        defaults.current_directory = "C:\\";
        defaults.dll_path = "C:\\Windows\\System32";
        defaults.environment = {
            "SystemRoot=C:\\Windows",
            "WINDIR=C:\\Windows",
            "TEMP=C:\\Temp",
            "TMP=C:\\Temp",
        };
        configureProcessParameters(defaults);
    }

    void LdrTable::rebuildProcessParamsLocked() noexcept
    {
        std::memset(proc_params_buf_->bytes, 0, sizeof(proc_params_buf_->bytes));
        auto* params = reinterpret_cast<RtlUserProcessParameters64*>(proc_params_buf_->bytes);
        params->flags = kRtlUserProcParamsNormalized;

        size_t cursor = sizeof(RtlUserProcessParameters64);
        auto pack_u16 = [&](UnicodeString& dst, const std::u16string& str, size_t min_capacity_chars = 0) {
            cursor = (cursor + 7u) & ~size_t{7u};
            const size_t cap_chars = std::max(str.size() + 1, min_capacity_chars);
            const size_t cap_bytes = cap_chars * sizeof(char16_t);
            if (cursor + cap_bytes > sizeof(proc_params_buf_->bytes))
            {
                dst = {};
                return;
            }
            uint8_t* dst_ptr = proc_params_buf_->bytes + cursor;
            if (!str.empty())
            {
                std::memcpy(dst_ptr, str.data(), str.size() * sizeof(char16_t));
            }
            dst.length = static_cast<uint16_t>(str.size() * sizeof(char16_t));
            dst.maximum_length = static_cast<uint16_t>(cap_bytes);
            dst.padding = 0;
            dst.buffer = reinterpret_cast<uint64_t>(dst_ptr);
            cursor += cap_bytes;
        };

        // Pack all strings contiguously inside proc_params_buf_ so ntdll!LdrpInitializeProcess
        // can relocate ProcessParameters cleanly without producing dangling pointers.
        pack_u16(params->current_directory.dos_path, current_dir_, 260);
        pack_u16(params->dll_path, dll_path_);
        pack_u16(params->image_path_name, image_path_);
        pack_u16(params->command_line, command_line_);
        pack_u16(params->window_title, window_title_);

        params->length = static_cast<uint32_t>(cursor);
        params->maximum_length = params->length;
        params->environment = reinterpret_cast<uint64_t>(environment_block_.data());
        params->environment_size = environment_block_.size() * sizeof(char16_t);
        params->environment_version = 1;
    }

    void LdrTable::initListHead(ListEntry64& head) noexcept
    {
        const uint64_t va = reinterpret_cast<uint64_t>(&head);
        head.flink = va;
        head.blink = va;
    }

    void LdrTable::insertTailList(ListEntry64& head, ListEntry64& entry) noexcept
    {
        const uint64_t head_va = reinterpret_cast<uint64_t>(&head);
        const uint64_t entry_va = reinterpret_cast<uint64_t>(&entry);
        const uint64_t old_blink_va = head.blink;
        auto* old_blink = reinterpret_cast<ListEntry64*>(old_blink_va);

        entry.flink = head_va;
        entry.blink = old_blink_va;
        old_blink->flink = entry_va;
        head.blink = entry_va;
    }

    void LdrTable::resetListsLocked() noexcept
    {
        *peb_ldr_ = PebLdrData64{};
        peb_ldr_->length = sizeof(PebLdrData64);
        peb_ldr_->initialized = 1;
        initListHead(peb_ldr_->in_load_order_module_list);
        initListHead(peb_ldr_->in_memory_order_module_list);
        initListHead(peb_ldr_->in_initialization_order_module_list);
    }

    std::u16string LdrTable::utf8ToUtf16(std::string_view s)
    {
        std::u16string out;
        out.reserve(s.size());
        size_t i = 0;
        while (i < s.size())
        {
            const uint8_t b0 = static_cast<uint8_t>(s[i]);
            if (b0 < 0x80u)
            {
                out.push_back(static_cast<char16_t>(b0));
                ++i;
            }
            else if ((b0 & 0xE0u) == 0xC0u && i + 1 < s.size())
            {
                const uint32_t cp =
                    ((static_cast<uint32_t>(b0 & 0x1Fu)) << 6) | (static_cast<uint32_t>(s[i + 1]) & 0x3Fu);
                out.push_back(static_cast<char16_t>(cp));
                i += 2;
            }
            else if ((b0 & 0xF0u) == 0xE0u && i + 2 < s.size())
            {
                const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x0Fu)) << 12) |
                                    ((static_cast<uint32_t>(s[i + 1]) & 0x3Fu) << 6) |
                                    (static_cast<uint32_t>(s[i + 2]) & 0x3Fu);
                out.push_back(static_cast<char16_t>(cp));
                i += 3;
            }
            else if ((b0 & 0xF8u) == 0xF0u && i + 3 < s.size())
            {
                uint32_t cp = ((static_cast<uint32_t>(b0 & 0x07u)) << 18) |
                              ((static_cast<uint32_t>(s[i + 1]) & 0x3Fu) << 12) |
                              ((static_cast<uint32_t>(s[i + 2]) & 0x3Fu) << 6) |
                              (static_cast<uint32_t>(s[i + 3]) & 0x3Fu);
                cp -= 0x10000u;
                out.push_back(static_cast<char16_t>(0xD800u + (cp >> 10)));
                out.push_back(static_cast<char16_t>(0xDC00u + (cp & 0x3FFu)));
                i += 4;
            }
            else
            {
                out.push_back(u'?');
                ++i;
            }
        }
        return out;
    }

    void LdrTable::assignUnicodeString(UnicodeString& dst, const std::u16string& storage) noexcept
    {
        const size_t max_chars = (std::numeric_limits<uint16_t>::max() / sizeof(char16_t)) - 1;
        const size_t chars = std::min(storage.size(), max_chars);
        dst.length = static_cast<uint16_t>(chars * sizeof(char16_t));
        dst.maximum_length = static_cast<uint16_t>((chars + 1) * sizeof(char16_t));
        dst.padding = 0;
        dst.buffer = reinterpret_cast<uint64_t>(storage.c_str());
    }

    LdrDataTableEntry64* LdrTable::addModule(uint64_t dll_base, uint32_t size_of_image, uint64_t entry_point,
                                                  std::string_view base_name, std::string_view full_path,
                                                  uint16_t tls_index)
    {
        std::lock_guard lock(mutex_);

        auto node = std::make_unique<ModuleNode>();
        node->base_name = utf8ToUtf16(base_name);
        node->full_name = utf8ToUtf16(full_path.empty() ? base_name : full_path);

        auto& e = node->entry;
        e.dll_base = dll_base;
        e.entry_point = entry_point;
        e.size_of_image = size_of_image;
        assignUnicodeString(e.full_dll_name, node->full_name);
        assignUnicodeString(e.base_dll_name, node->base_name);
        e.flags = kLdrpImageDll | kLdrpEntryProcessed | kLdrpProcessAttachCalled;
        e.obsolete_load_count = 0xFFFFu;
        e.tls_index = tls_index;
        initListHead(e.hash_links);
        initListHead(e.node_module_link);
        e.original_base = dll_base;
        e.base_name_hash_value = computeLdrNameHash(node->base_name);
        e.reference_count = 1;

        insertTailList(peb_ldr_->in_load_order_module_list, e.in_load_order_links);
        insertTailList(peb_ldr_->in_memory_order_module_list, e.in_memory_order_links);
        insertTailList(peb_ldr_->in_initialization_order_module_list, e.in_initialization_order_links);
        if (hash_table_ != nullptr)
        {
            insertTailList(hash_table_[e.base_name_hash_value & 31u], e.hash_links);
        }

        LdrDataTableEntry64* ptr = &node->entry;
        nodes_.push_back(std::move(node));
        return ptr;
    }

    void LdrTable::setProcessImage(std::string_view image_path, std::string_view command_line)
    {
        std::lock_guard lock(mutex_);
        image_path_ = utf8ToUtf16(image_path);
        command_line_ = utf8ToUtf16(command_line.empty() ? image_path : command_line);
        rebuildProcessParamsLocked();
    }

    void LdrTable::configureProcessParameters(const ProcessLaunchParams& params)
    {
        std::lock_guard lock(mutex_);
        if (!params.current_directory.empty())
        {
            current_dir_ = utf8ToUtf16(params.current_directory);
        }
        if (!params.dll_path.empty())
        {
            dll_path_ = utf8ToUtf16(params.dll_path);
        }
        if (!params.image_path.empty())
        {
            image_path_ = utf8ToUtf16(params.image_path);
        }
        if (!params.command_line.empty())
        {
            command_line_ = utf8ToUtf16(params.command_line);
        }
        else if (!params.image_path.empty())
        {
            command_line_ = image_path_;
        }
        if (!params.window_title.empty())
        {
            window_title_ = utf8ToUtf16(params.window_title);
        }
        if (!params.environment.empty())
        {
            environment_block_.clear();
            for (const auto& entry : params.environment)
            {
                if (entry.empty())
                {
                    continue;
                }
                environment_block_ += utf8ToUtf16(entry);
                environment_block_.push_back(u'\0');
            }
            environment_block_.push_back(u'\0');
        }
        rebuildProcessParamsLocked();
    }

    void LdrTable::bindHashTable(ListEntry64* table_32) noexcept
    {
        std::lock_guard lock(mutex_);
        hash_table_ = table_32;
        if (!hash_table_)
        {
            return;
        }
        for (size_t i = 0; i < 32; ++i)
        {
            initListHead(hash_table_[i]);
        }
        for (const auto& node : nodes_)
        {
            initListHead(node->entry.hash_links);
            insertTailList(hash_table_[node->entry.base_name_hash_value & 31u], node->entry.hash_links);
        }
    }

    const LdrDataTableEntry64* LdrTable::findByAddress(uint64_t address) const noexcept
    {
        std::lock_guard lock(mutex_);
        for (const auto& node : nodes_)
        {
            const uint64_t base = node->entry.dll_base;
            const uint64_t end = base + node->entry.size_of_image;
            if (address >= base && address < end)
            {
                return &node->entry;
            }
        }
        return nullptr;
    }

    size_t LdrTable::moduleCount() const noexcept
    {
        std::lock_guard lock(mutex_);
        return nodes_.size();
    }

    void LdrTable::clear()
    {
        std::lock_guard lock(mutex_);
        resetListsLocked();
        nodes_.clear();
    }
} // namespace ame::nt
