#include "nt/syscalls/syscalls_internal.hpp"
#include "common/log.hpp"
#include "nt/guest_info.hpp"
#include "nt/nt_structs.hpp"
#include "nt/registry.hpp"

#include <cstddef>
#include <cstring>
#include <memory>
#include <string>

namespace ame::nt::syscalls
{
    namespace
    {
        // KEY_INFORMATION_CLASS
        constexpr uint32_t kKeyBasicInformation = 0;
        constexpr uint32_t kKeyNodeInformation = 1;
        constexpr uint32_t kKeyFullInformation = 2;
        constexpr uint32_t kKeyNameInformation = 3;
        constexpr uint32_t kKeyCachedInformation = 4;
        constexpr uint32_t kKeyFlagsInformation = 5;
        constexpr uint32_t kKeyVirtualizationInformation = 6;
        constexpr uint32_t kKeyHandleTagsInformation = 7;
        constexpr uint32_t kKeyTrustInformation = 8;
        constexpr uint32_t kKeyLayerInformation = 9;

        // KEY_VALUE_INFORMATION_CLASS
        constexpr uint32_t kKeyValueBasicInformation = 0;
        constexpr uint32_t kKeyValueFullInformation = 1;
        constexpr uint32_t kKeyValuePartialInformation = 2;
        constexpr uint32_t kKeyValueFullInformationAlign64 = 3;
        constexpr uint32_t kKeyValuePartialInformationAlign64 = 4;
        constexpr uint32_t kKeyValueLayerInformation = 5;

        constexpr uint32_t kNoClass = 0xFFFFFFFFu; // ClassOffset of a key without a class name

        std::u16string readU16(const UnicodeString* us)
        {
            if (!us || !us->buffer || us->length == 0)
            {
                return {};
            }
            return std::u16string(reinterpret_cast<const char16_t*>(us->buffer), us->length / sizeof(char16_t));
        }

        uint32_t byteLength(std::u16string_view s) noexcept
        {
            return static_cast<uint32_t>(s.size() * sizeof(char16_t));
        }

        std::shared_ptr<NtRegistryKey> lookupKey(WindowsRuntime& rt, uint64_t handle)
        {
            return rt.handles().lookupAs<NtRegistryKey>(handle);
        }

        Ntstatus liveKey(WindowsRuntime& rt, uint64_t handle, std::shared_ptr<NtRegistryKey>& out)
        {
            out = lookupKey(rt, handle);
            if (!out)
            {
                return kStatusInvalidHandle;
            }
            if (rt.registry().isDeleted(*out->node()))
            {
                return kStatusKeyDeleted;
            }
            return kStatusSuccess;
        }

        // Resolves OBJECT_ATTRIBUTES to (parent node, path relative to it). Absolute paths must live under
        // \Registry; anything else is not a registry object.
        Ntstatus resolveKeyPath(WindowsRuntime& rt, const ObjectAttributes* oa,
                                  std::shared_ptr<Registry::KeyNode>& parent, std::u16string& path)
        {
            if (!oa)
            {
                return kStatusInvalidParameter;
            }
            path = readU16(reinterpret_cast<const UnicodeString*>(oa->object_name));
            parent.reset();
            if (oa->root_directory != 0)
            {
                std::shared_ptr<NtRegistryKey> root;
                if (const Ntstatus st = liveKey(rt, oa->root_directory, root); st != kStatusSuccess)
                {
                    return st;
                }
                parent = root->node();
                return kStatusSuccess;
            }
            constexpr std::u16string_view kPrefix = u"\\Registry";
            if (path.size() < kPrefix.size() ||
                !Registry::iequals(std::u16string_view(path).substr(0, kPrefix.size()), kPrefix) ||
                (path.size() > kPrefix.size() && path[kPrefix.size()] != u'\\'))
            {
                return kStatusObjectPathSyntaxBad;
            }
            return kStatusSuccess;
        }

        Ntstatus openKeyCommon(WindowsRuntime& rt, uint64_t* handle_out, const ObjectAttributes* oa)
        {
            if (!handle_out)
            {
                return kStatusInvalidParameter;
            }
            std::shared_ptr<Registry::KeyNode> parent;
            std::u16string path;
            if (const Ntstatus st = resolveKeyPath(rt, oa, parent, path); st != kStatusSuccess)
            {
                return st;
            }
            auto node = rt.registry().openKey(parent, path);
            if (!node)
            {
                AME_LOG_DEBUG("nt", "NtOpenKey: %s not found", Vfs::utf16ToUtf8(path).c_str());
                return kStatusObjectNameNotFound;
            }
            *handle_out = rt.handles().insert(std::make_shared<NtRegistryKey>(std::move(node)));
            return kStatusSuccess;
        }

        // Registry queries report the full size through ResultLength, fail with STATUS_BUFFER_TOO_SMALL when even
        // the fixed part does not fit, and return a truncated copy with STATUS_BUFFER_OVERFLOW otherwise.
        Ntstatus writeKeyInfo(WindowsRuntime& rt, const Registry::KeyNode& node, uint32_t info_class, void* dst,
                                uint32_t length, uint32_t* result_length)
        {
            const auto info = rt.registry().queryInfo(node);
            switch (info_class)
            {
            case kKeyBasicInformation: {
                const auto name = rt.registry().keyName(node);
                GuestInfoBuilder<KeyBasicInformation> out(offsetof(KeyBasicInformation, name));
                out.fixed.last_write_time = info.last_write_time;
                out.fixed.name_length = byteLength(name);
                out.append(name);
                return out.write(dst, length, kStatusBufferTooSmall, result_length);
            }
            case kKeyNodeInformation: {
                const auto name = rt.registry().keyName(node);
                GuestInfoBuilder<KeyNodeInformation> out(offsetof(KeyNodeInformation, name));
                out.fixed.last_write_time = info.last_write_time;
                out.fixed.class_offset = kNoClass;
                out.fixed.name_length = byteLength(name);
                out.append(name);
                return out.write(dst, length, kStatusBufferTooSmall, result_length);
            }
            case kKeyFullInformation: {
                GuestInfoBuilder<KeyFullInformation> out(offsetof(KeyFullInformation, class_name));
                out.fixed.last_write_time = info.last_write_time;
                out.fixed.class_offset = kNoClass;
                out.fixed.sub_keys = info.sub_keys;
                out.fixed.max_name_len = info.max_name_len;
                out.fixed.values = info.values;
                out.fixed.max_value_name_len = info.max_value_name_len;
                out.fixed.max_value_data_len = info.max_value_data_len;
                return out.write(dst, length, kStatusBufferTooSmall, result_length);
            }
            case kKeyNameInformation: {
                const auto path = rt.registry().fullPath(node);
                GuestInfoBuilder<KeyNameInformation> out(offsetof(KeyNameInformation, name));
                out.fixed.name_length = byteLength(path);
                out.append(path);
                return out.write(dst, length, kStatusBufferTooSmall, result_length);
            }
            case kKeyCachedInformation: {
                const KeyCachedInformation cached{
                    .last_write_time = info.last_write_time,
                    .sub_keys = info.sub_keys,
                    .max_name_len = info.max_name_len,
                    .values = info.values,
                    .max_value_name_len = info.max_value_name_len,
                    .max_value_data_len = info.max_value_data_len,
                    .name_length = byteLength(rt.registry().keyName(node)),
                };
                return writeGuestStruct(dst, length, cached, kStatusBufferTooSmall, result_length);
            }
            case kKeyFlagsInformation:
                return writeGuestStruct(dst, length, KeyFlagsInformation{}, kStatusBufferTooSmall, result_length);
            case kKeyVirtualizationInformation:
            case kKeyHandleTagsInformation:
            case kKeyTrustInformation:
            case kKeyLayerInformation:
                return writeGuestStruct(dst, length, KeyUlongInformation{}, kStatusBufferTooSmall, result_length);
            default:
                AME_LOG_WARN("nt", "registry: unsupported key info_class=%u", info_class);
                return kStatusInvalidParameter;
            }
        }

        Ntstatus writeValueInfo(const RegistryValue& value, uint32_t info_class, void* dst, uint32_t length,
                                  uint32_t* result_length)
        {
            const auto data_length = static_cast<uint32_t>(value.data.size());
            switch (info_class)
            {
            case kKeyValueBasicInformation: {
                GuestInfoBuilder<KeyValueBasicInformation> out(offsetof(KeyValueBasicInformation, name));
                out.fixed.type = value.type;
                out.fixed.name_length = byteLength(value.name);
                out.append(value.name);
                return out.write(dst, length, kStatusBufferTooSmall, result_length);
            }
            case kKeyValueFullInformation:
            case kKeyValueFullInformationAlign64: {
                GuestInfoBuilder<KeyValueFullInformation> out(offsetof(KeyValueFullInformation, name));
                out.fixed.type = value.type;
                out.fixed.data_length = data_length;
                out.fixed.name_length = byteLength(value.name);
                out.append(value.name);
                // Data follows the name, 8-byte aligned when there is any.
                out.fixed.data_offset = data_length == 0 ? static_cast<uint32_t>(out.size())
                                                         : out.append(value.data.data(), value.data.size(), 8);
                return out.write(dst, length, kStatusBufferTooSmall, result_length);
            }
            case kKeyValuePartialInformation: {
                GuestInfoBuilder<KeyValuePartialInformation> out(offsetof(KeyValuePartialInformation, data));
                out.fixed.type = value.type;
                out.fixed.data_length = data_length;
                out.append(value.data.data(), value.data.size());
                return out.write(dst, length, kStatusBufferTooSmall, result_length);
            }
            case kKeyValuePartialInformationAlign64: {
                GuestInfoBuilder<KeyValuePartialInformationAlign64> out(
                    offsetof(KeyValuePartialInformationAlign64, data));
                out.fixed.type = value.type;
                out.fixed.data_length = data_length;
                out.append(value.data.data(), value.data.size());
                return out.write(dst, length, kStatusBufferTooSmall, result_length);
            }
            case kKeyValueLayerInformation:
                return writeGuestStruct(dst, length, KeyUlongInformation{}, kStatusBufferTooSmall, result_length);
            default:
                AME_LOG_WARN("nt", "registry: unsupported value info_class=%u", info_class);
                return kStatusInvalidParameter;
            }
        }
    } // namespace

    Ntstatus sysNtOpenKey(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        return openKeyCommon(rt, reinterpret_cast<uint64_t*>(f.arg(0)),
                               reinterpret_cast<const ObjectAttributes*>(f.arg(2)));
    }

    Ntstatus sysNtCreateKey(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        auto* handle_out = reinterpret_cast<uint64_t*>(f.arg(0));
        const auto* oa = reinterpret_cast<const ObjectAttributes*>(f.arg(2));
        auto* disposition_out = reinterpret_cast<uint32_t*>(f.arg(6));
        if (!handle_out)
        {
            return kStatusInvalidParameter;
        }
        std::shared_ptr<Registry::KeyNode> parent;
        std::u16string path;
        if (const Ntstatus st = resolveKeyPath(rt, oa, parent, path); st != kStatusSuccess)
        {
            return st;
        }
        std::shared_ptr<Registry::KeyNode> node;
        uint32_t disposition = 0;
        if (const Ntstatus st = rt.registry().createKey(parent, path, node, disposition); st != kStatusSuccess)
        {
            return st;
        }
        *handle_out = rt.handles().insert(std::make_shared<NtRegistryKey>(std::move(node)));
        if (disposition_out)
        {
            *disposition_out = disposition;
        }
        return kStatusSuccess;
    }

    Ntstatus sysNtDeleteKey(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        auto key = lookupKey(rt, f.arg(0));
        if (!key)
        {
            return kStatusInvalidHandle;
        }
        return rt.registry().deleteKey(key->node());
    }

    Ntstatus sysNtQueryKey(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        std::shared_ptr<NtRegistryKey> key;
        if (const Ntstatus st = liveKey(rt, f.arg(0), key); st != kStatusSuccess)
        {
            return st;
        }
        return writeKeyInfo(rt, *key->node(), static_cast<uint32_t>(f.arg(1)), reinterpret_cast<void*>(f.arg(2)),
                              static_cast<uint32_t>(f.arg(3)), reinterpret_cast<uint32_t*>(f.arg(4)));
    }

    Ntstatus sysNtEnumerateKey(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        std::shared_ptr<NtRegistryKey> key;
        if (const Ntstatus st = liveKey(rt, f.arg(0), key); st != kStatusSuccess)
        {
            return st;
        }
        const auto entry = rt.registry().enumSubKey(*key->node(), static_cast<uint32_t>(f.arg(1)));
        auto child = entry ? rt.registry().openKey(key->node(), entry->name) : nullptr;
        if (!child)
        {
            return kStatusNoMoreEntries;
        }
        return writeKeyInfo(rt, *child, static_cast<uint32_t>(f.arg(2)), reinterpret_cast<void*>(f.arg(3)),
                              static_cast<uint32_t>(f.arg(4)), reinterpret_cast<uint32_t*>(f.arg(5)));
    }

    Ntstatus sysNtQueryValueKey(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        std::shared_ptr<NtRegistryKey> key;
        if (const Ntstatus st = liveKey(rt, f.arg(0), key); st != kStatusSuccess)
        {
            return st;
        }
        const auto name = readU16(reinterpret_cast<const UnicodeString*>(f.arg(1)));
        const auto value = rt.registry().queryValue(*key->node(), name);
        if (!value)
        {
            return kStatusObjectNameNotFound;
        }
        return writeValueInfo(*value, static_cast<uint32_t>(f.arg(2)), reinterpret_cast<void*>(f.arg(3)),
                                static_cast<uint32_t>(f.arg(4)), reinterpret_cast<uint32_t*>(f.arg(5)));
    }

    Ntstatus sysNtEnumerateValueKey(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        std::shared_ptr<NtRegistryKey> key;
        if (const Ntstatus st = liveKey(rt, f.arg(0), key); st != kStatusSuccess)
        {
            return st;
        }
        const auto value = rt.registry().enumValue(*key->node(), static_cast<uint32_t>(f.arg(1)));
        if (!value)
        {
            return kStatusNoMoreEntries;
        }
        return writeValueInfo(*value, static_cast<uint32_t>(f.arg(2)), reinterpret_cast<void*>(f.arg(3)),
                                static_cast<uint32_t>(f.arg(4)), reinterpret_cast<uint32_t*>(f.arg(5)));
    }

    Ntstatus sysNtSetValueKey(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const auto name = readU16(reinterpret_cast<const UnicodeString*>(f.arg(1)));
        const uint32_t type = static_cast<uint32_t>(f.arg(3));
        const void* data = reinterpret_cast<const void*>(f.arg(4));
        const uint32_t size = static_cast<uint32_t>(f.arg(5));
        std::shared_ptr<NtRegistryKey> key;
        if (const Ntstatus st = liveKey(rt, f.arg(0), key); st != kStatusSuccess)
        {
            return st;
        }
        if (size != 0 && !data)
        {
            return kStatusAccessViolation;
        }
        return rt.registry().setValue(key->node(), name, type, data, size);
    }

    Ntstatus sysNtDeleteValueKey(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const auto name = readU16(reinterpret_cast<const UnicodeString*>(f.arg(1)));
        std::shared_ptr<NtRegistryKey> key;
        if (const Ntstatus st = liveKey(rt, f.arg(0), key); st != kStatusSuccess)
        {
            return st;
        }
        return rt.registry().deleteValue(key->node(), name);
    }

    Ntstatus sysNtQueryMultipleValueKey(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        auto* entries = reinterpret_cast<KeyValueEntry64*>(f.arg(1));
        const uint32_t count = static_cast<uint32_t>(f.arg(2));
        auto* value_buffer = reinterpret_cast<uint8_t*>(f.arg(3));
        auto* buffer_length = reinterpret_cast<uint32_t*>(f.arg(4));
        auto* required_length = reinterpret_cast<uint32_t*>(f.arg(5));
        std::shared_ptr<NtRegistryKey> key;
        if (const Ntstatus st = liveKey(rt, f.arg(0), key); st != kStatusSuccess)
        {
            return st;
        }
        if (!buffer_length || (count != 0 && !entries))
        {
            return kStatusInvalidParameter;
        }

        Ntstatus status = kStatusSuccess;
        const uint32_t capacity = *buffer_length;
        uint32_t written = 0;
        uint32_t required = 0;
        for (uint32_t i = 0; i < count; ++i)
        {
            const auto name = readU16(reinterpret_cast<const UnicodeString*>(entries[i].value_name));
            const auto value = rt.registry().queryValue(*key->node(), name);
            if (!value)
            {
                status = kStatusObjectNameNotFound;
                break;
            }
            const auto len = static_cast<uint32_t>(value->data.size());
            if (status == kStatusSuccess && value_buffer && written + len <= capacity)
            {
                if (len != 0)
                {
                    std::memcpy(value_buffer + written, value->data.data(), len);
                }
                entries[i].data_offset = written;
                entries[i].data_length = len;
                entries[i].type = value->type;
                written += len;
            }
            else
            {
                status = kStatusBufferOverflow;
            }
            required += len;
        }
        *buffer_length = written;
        if (required_length)
        {
            *required_length = required;
        }
        return status;
    }

    Ntstatus sysNtNotifyChangeKey(WindowsRuntime&, platform::SyscallFrame& f)
    {
        // Change notifications never fire: the in-memory registry is only mutated by the guest itself.
        // Asynchronous requests stay pending forever; synchronous ones would block indefinitely, so refuse them.
        const bool asynchronous = static_cast<uint8_t>(f.arg(9)) != 0;
        return asynchronous ? kStatusPending : kStatusNotSupported;
    }

    Ntstatus sysNtNotifyChangeMultipleKeys(WindowsRuntime&, platform::SyscallFrame& f)
    {
        const bool asynchronous = static_cast<uint8_t>(f.arg(11)) != 0;
        return asynchronous ? kStatusPending : kStatusNotSupported;
    }

    Ntstatus sysNtRegistryNoop(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        // NtFlushKey / NtSetInformationKey: nothing to persist for an in-memory hive.
        return lookupKey(rt, f.arg(0)) ? kStatusSuccess : kStatusInvalidHandle;
    }
} // namespace ame::nt::syscalls
