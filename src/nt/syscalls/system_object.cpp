#include "nt/syscalls/syscalls_internal.hpp"
#include "common/log.hpp"
#include "common/types.hpp"
#include "nt/guest_info.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <thread>
#include <vector>

namespace ame::nt::syscalls
{
// Placeholder until IO completion ports exist: TpAllocWait creates these eagerly, but associating one
// (NtAssociateWaitCompletionPacket) is still unimplemented and shows up in diagnostics.
class NtWaitCompletionPacket final : public NtObject
{
  public:
    NtWaitCompletionPacket()
        : NtObject(ObjectType::wait_completion_packet)
    {
    }
};

Ntstatus sysNtQueryPerformanceCounter(WindowsRuntime&, platform::SyscallFrame& f)
{
    auto* counter = reinterpret_cast<int64_t*>(f.arg(0));
    auto* freq = reinterpret_cast<int64_t*>(f.arg(1));
    if (!counter)
    {
        return kStatusInvalidParameter;
    }
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    // 10 MHz Windows QPC tick rate (100 ns units).
    *counter = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count() / 100;
    if (freq)
    {
        *freq = Kusd::kQpcFrequencyHz;
    }
    return kStatusSuccess;
}

Ntstatus sysNtClose(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    const uint64_t handle = f.arg(0);
    if (handle == 0 || handle == kCurrentProcessHandle || handle == kCurrentThreadHandle)
    {
        return kStatusSuccess;
    }
    return rt.handles().close(handle) ? kStatusSuccess : kStatusInvalidHandle;
}

Ntstatus sysNtDuplicateObject(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    const uint64_t src_proc = f.arg(0);
    const uint64_t src_handle = f.arg(1);
    const uint64_t dst_proc = f.arg(2);
    auto* target_handle_out = reinterpret_cast<uint64_t*>(f.arg(3));
    const uint32_t options = static_cast<uint32_t>(f.arg(6));

    if (!isCurrentProcess(src_proc) || !isCurrentProcess(dst_proc))
    {
        return kStatusInvalidHandle;
    }
    if (src_handle == kCurrentProcessHandle || src_handle == kCurrentThreadHandle)
    {
        if (target_handle_out)
        {
            *target_handle_out = src_handle;
        }
        return kStatusSuccess;
    }
    auto dup = rt.handles().duplicate(src_handle);
    if (!dup)
    {
        return kStatusInvalidHandle;
    }
    if (target_handle_out)
    {
        *target_handle_out = *dup;
    }
    if ((options & 0x00000001u /*DUPLICATE_CLOSE_SOURCE*/) != 0)
    {
        rt.handles().close(src_handle);
    }
    return kStatusSuccess;
}

Ntstatus sysNtQuerySystemInformation(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    const uint32_t info_class = static_cast<uint32_t>(f.arg(0));
    void* buffer = reinterpret_cast<void*>(f.arg(1));
    const uint32_t length = static_cast<uint32_t>(f.arg(2));
    auto* return_length = reinterpret_cast<uint32_t*>(f.arg(3));

    const uint32_t cpu_count = rt.sharedData().data()
                                   ? rt.sharedData().data()->active_processor_count
                                   : std::max<uint32_t>(1u, std::thread::hardware_concurrency());

    switch (info_class)
    {
    case kSystemBasicInformation:
    case kSystemEmulationBasicInformation: {
        if (return_length)
        {
            *return_length = sizeof(SystemBasicInformation);
        }
        if (!buffer || length < sizeof(SystemBasicInformation))
        {
            return kStatusInfoLengthMismatch;
        }
        SystemBasicInformation info{};
        info.timer_resolution = 156250; // 15.625 ms in 100ns units
        info.page_size = static_cast<uint32_t>(kPageSize);
        info.number_of_physical_pages =
            rt.sharedData().data() ? rt.sharedData().data()->number_of_physical_pages : 0x00400000u;
        info.lowest_physical_page_number = 1;
        info.highest_physical_page_number = info.number_of_physical_pages;
        info.allocation_granularity = static_cast<uint32_t>(kAllocGranularity);
        info.minimum_user_mode_address = 0x0000000000010000ULL;
        info.maximum_user_mode_address = 0x00007FFFFFFEFFFFULL;
        info.active_processors_affinity_mask = (cpu_count >= 64u) ? ~0ULL : ((1ULL << cpu_count) - 1ULL);
        info.number_of_processors = static_cast<int8_t>(std::min<uint32_t>(cpu_count, 64u));
        std::memcpy(buffer, &info, sizeof(info));
        return kStatusSuccess;
    }
    case kSystemProcessorInformation: {
        if (return_length)
        {
            *return_length = sizeof(SystemProcessorInformation);
        }
        if (!buffer || length < sizeof(SystemProcessorInformation))
        {
            return kStatusInfoLengthMismatch;
        }
        SystemProcessorInformation info{};
        info.processor_architecture = 9; // PROCESSOR_ARCHITECTURE_AMD64
        info.processor_level = 23;       // AMD Zen 2 family (Scarlett)
        info.processor_revision = 0x4700;
        info.maximum_processors = static_cast<uint16_t>(std::min<uint32_t>(cpu_count, 64u));
        info.processor_feature_bits = 0x3FFF;
        std::memcpy(buffer, &info, sizeof(info));
        return kStatusSuccess;
    }
    case kSystemTimeOfDayInformation: {
        if (return_length)
        {
            *return_length = sizeof(SystemTimeofdayInformation);
        }
        if (!buffer || length < sizeof(SystemTimeofdayInformation))
        {
            return kStatusInfoLengthMismatch;
        }
        SystemTimeofdayInformation info{};
        const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::system_clock::now().time_since_epoch())
                                .count();
        const int64_t current_ft = unixTimeToFiletime(now_ns / 1'000'000'000LL, now_ns % 1'000'000'000LL);
        const auto up_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();
        info.current_time = current_ft;
        info.boot_time = current_ft - (up_ns / 100LL);
        info.time_zone_bias = 0;
        info.time_zone_id = 0;
        std::memcpy(buffer, &info, sizeof(info));
        return kStatusSuccess;
    }
    case kSystemRangeStartInformation: {
        if (return_length)
        {
            *return_length = sizeof(uint64_t);
        }
        if (!buffer || length < sizeof(uint64_t))
        {
            return kStatusInfoLengthMismatch;
        }
        const uint64_t range_start = 0xFFFF800000000000ULL;
        std::memcpy(buffer, &range_start, sizeof(range_start));
        return kStatusSuccess;
    }
    case kSystemNumaProcessorMap: {
        struct GroupAffinity64
        {
            uint64_t mask{};
            uint16_t group{};
            uint16_t reserved[3]{};
        };
        struct SystemNumaInformation64
        {
            uint32_t highest_node_number{};
            uint32_t reserved{};
            GroupAffinity64 active_processors_group_affinity[64]{};
        };
        if (!buffer || length < 16)
        {
            if (return_length)
            {
                *return_length = sizeof(SystemNumaInformation64);
            }
            return kStatusInfoLengthMismatch;
        }
        SystemNumaInformation64 info{};
        info.highest_node_number = 0;
        info.active_processors_group_affinity[0].mask =
            (cpu_count >= 64u) ? ~0ULL : ((1ULL << cpu_count) - 1ULL);
        const uint32_t copy_len = std::min<uint32_t>(length, sizeof(info));
        std::memcpy(buffer, &info, copy_len);
        if (return_length)
        {
            *return_length = copy_len;
        }
        return kStatusSuccess;
    }
    case kSystemProcessorFeaturesBitMapInformation: {
        // 128-bit bitmap indexed by PF_* feature number, mirroring KUSER_SHARED_DATA.ProcessorFeatures.
        std::array<uint64_t, 2> bitmap{};
        if (const auto* kd = rt.sharedData().data())
        {
            for (size_t i = 0; i < sizeof(kd->processor_features); ++i)
            {
                if (kd->processor_features[i] != 0)
                {
                    bitmap[i / 64] |= 1ULL << (i % 64);
                }
            }
        }
        return writeGuestStruct(buffer, length, bitmap, kStatusInfoLengthMismatch, return_length);
    }
    case kSystemFlushInformation:
    case kSystemHypervisorSharedPageInformation:
        // No cache-flush capabilities and no hypervisor reference TSC page: ntdll falls back to RDTSC/KUSD.
        return kStatusNotSupported;
    default:
        AME_LOG_WARN("nt", "NtQuerySystemInformation: unsupported info_class=%u", info_class);
        return kStatusNotSupported;
    }
}

namespace
{
// GetLogicalProcessorInformation view of the KUSD processor count, laid out like the console's Zen 2: two SMT
// threads per core (when the count is even), private 32 KiB L1I/L1D and 512 KiB L2 per core, a 4 MiB L3 per
// four-core CCX, one package and one NUMA node.
std::vector<SystemLogicalProcessorInformation64> logicalProcessorTopology(WindowsRuntime& rt)
{
    const uint32_t cpu_count = std::clamp<uint32_t>(
        rt.sharedData().data() ? rt.sharedData().data()->active_processor_count : std::thread::hardware_concurrency(),
        1u, 64u);
    const uint32_t threads_per_core = (cpu_count % 2u == 0u) ? 2u : 1u;
    const uint32_t cores = cpu_count / threads_per_core;
    constexpr uint32_t kCoresPerCcx = 4;
    auto mask_of = [](uint32_t first, uint32_t count) {
        return count >= 64u ? ~0ULL : ((1ULL << count) - 1ULL) << first;
    };
    auto entry = [](uint64_t mask, uint32_t relationship) {
        SystemLogicalProcessorInformation64 e{};
        e.processor_mask = mask;
        e.relationship = relationship;
        return e;
    };
    auto cache = [&](uint64_t mask, uint8_t level, uint8_t ways, uint32_t size, uint32_t type) {
        auto e = entry(mask, kRelationCache);
        e.cache = CacheDescriptor{.level = level, .associativity = ways, .line_size = 64, .size = size, .type = type};
        return e;
    };

    std::vector<SystemLogicalProcessorInformation64> out;
    for (uint32_t core = 0; core < cores; ++core)
    {
        const uint64_t mask = mask_of(core * threads_per_core, threads_per_core);
        auto e = entry(mask, kRelationProcessorCore);
        e.processor_core_flags = threads_per_core > 1u ? kLtpPcSmt : 0;
        out.push_back(e);
        out.push_back(cache(mask, 1, 8, 32u << 10, kCacheData));
        out.push_back(cache(mask, 1, 8, 32u << 10, kCacheInstruction));
        out.push_back(cache(mask, 2, 8, 512u << 10, kCacheUnified));
        if (core % kCoresPerCcx == 0)
        {
            const uint32_t ccx_cores = std::min(kCoresPerCcx, cores - core);
            out.push_back(cache(mask_of(core * threads_per_core, ccx_cores * threads_per_core), 3, 16, 4u << 20,
                                kCacheUnified));
        }
    }
    const uint64_t all = mask_of(0, cpu_count);
    out.push_back(entry(all, kRelationProcessorPackage));
    auto node = entry(all, kRelationNumaNode);
    node.numa_node_number = 0;
    out.push_back(node);
    return out;
}
} // namespace

Ntstatus sysNtQuerySystemInformationEx(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    const uint32_t info_class = static_cast<uint32_t>(f.arg(0));
    const void* input_buf = reinterpret_cast<const void*>(f.arg(1));
    const uint32_t input_len = static_cast<uint32_t>(f.arg(2));
    void* output_buf = reinterpret_cast<void*>(f.arg(3));
    const uint32_t output_len = static_cast<uint32_t>(f.arg(4));
    auto* return_length = reinterpret_cast<uint32_t*>(f.arg(5));

    if (info_class == kSystemLogicalProcessorAndGroupInformation)
    {
        uint32_t relationship = 0;
        if (input_buf && input_len >= sizeof(uint32_t))
        {
            std::memcpy(&relationship, input_buf, sizeof(relationship));
        }
        const uint32_t cpu_count =
            std::min<uint32_t>(64u, rt.sharedData().data()
                                        ? rt.sharedData().data()->active_processor_count
                                        : std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
        const uint64_t mask = (cpu_count >= 64u) ? ~0ULL : ((1ULL << cpu_count) - 1ULL);

        if (relationship == kRelationGroup)
        {
            SystemLogicalProcessorInformationEx64<GroupRelationship64> info{.relationship = kRelationGroup};
            info.info.maximum_group_count = 1;
            info.info.active_group_count = 1;
            info.info.group_info[0].maximum_processor_count = static_cast<uint8_t>(cpu_count);
            info.info.group_info[0].active_processor_count = static_cast<uint8_t>(cpu_count);
            info.info.group_info[0].active_processor_mask = mask;
            return writeGuestStruct(output_buf, output_len, info, kStatusInfoLengthMismatch, return_length);
        }
        if (relationship == kRelationNumaNode)
        {
            SystemLogicalProcessorInformationEx64<NumaNodeRelationship64> info{.relationship = kRelationNumaNode};
            info.info.group_count = 1;
            info.info.group_mask.mask = mask;
            return writeGuestStruct(output_buf, output_len, info, kStatusInfoLengthMismatch, return_length);
        }
        return kStatusNotSupported;
    }

    if (info_class == kSystemLogicalProcessorInformation)
    {
        // Input is the processor group (USHORT); there is only group 0.
        uint16_t group = 0;
        if (input_buf && input_len >= sizeof(group))
        {
            std::memcpy(&group, input_buf, sizeof(group));
        }
        if (group != 0)
        {
            return kStatusInvalidParameter;
        }
        const auto entries = logicalProcessorTopology(rt);
        return writeGuestInfo(output_buf, output_len, entries.data(),
                                entries.size() * sizeof(SystemLogicalProcessorInformation64),
                                entries.size() * sizeof(SystemLogicalProcessorInformation64),
                                kStatusInfoLengthMismatch, return_length);
    }

    AME_LOG_WARN("nt", "NtQuerySystemInformationEx: unsupported info_class=%u", info_class);
    return kStatusNotSupported;
}

Ntstatus sysNtTraceEvent(WindowsRuntime&, platform::SyscallFrame&)
{
    return kStatusSuccess;
}

Ntstatus sysNtSetSystemInformation(WindowsRuntime&, platform::SyscallFrame& f)
{
    // Console/ETW/locale-related system state is accepted as a no-op for bring-up fidelity.
    const uint32_t info_class = static_cast<uint32_t>(f.arg(0));
    AME_LOG_INFO("nt", "NtSetSystemInformation class=%u (accepted as no-op)", info_class);
    return kStatusSuccess;
}

Ntstatus sysNtQueryWnfStateNameInformation(WindowsRuntime&, platform::SyscallFrame& f)
{
    auto* out_buf = reinterpret_cast<uint8_t*>(f.arg(3));
    const uint32_t out_len = static_cast<uint32_t>(f.arg(4));
    if (out_buf && out_len >= 1)
    {
        std::memset(out_buf, 0, out_len);
    }
    return kStatusSuccess;
}

Ntstatus sysNtQueryWnfStateData(WindowsRuntime&, platform::SyscallFrame& f)
{
    // Every WNF state name reads as published-but-empty (change stamp 0, no payload).
    auto* change_stamp = reinterpret_cast<uint32_t*>(f.arg(3));
    auto* buffer_size = reinterpret_cast<uint32_t*>(f.arg(5));
    if (!f.arg(0) || !buffer_size)
    {
        return kStatusInvalidParameter;
    }
    if (change_stamp)
    {
        *change_stamp = 0;
    }
    *buffer_size = 0;
    return kStatusSuccess;
}

Ntstatus sysNtUpdateWnfStateData(WindowsRuntime&, platform::SyscallFrame&)
{
    return kStatusSuccess;
}

Ntstatus sysNtCreateWaitCompletionPacket(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    auto* handle_out = reinterpret_cast<uint64_t*>(f.arg(0));
    if (!handle_out)
    {
        return kStatusInvalidParameter;
    }
    *handle_out = rt.handles().insert(std::make_shared<NtWaitCompletionPacket>());
    return kStatusSuccess;
}

Ntstatus sysNtNotSupported(WindowsRuntime&, platform::SyscallFrame&)
{
    return kStatusNotSupported;
}

Ntstatus sysNtQueryDefaultLocale(WindowsRuntime&, platform::SyscallFrame& f)
{
    auto* default_locale = reinterpret_cast<uint32_t*>(f.arg(1));
    if (!default_locale)
    {
        return kStatusInvalidParameter;
    }
    *default_locale = 0x0409u; // en-US
    return kStatusSuccess;
}

namespace
{
    // Maps a host file backing a C:\Windows\System32\<name> file read-only into guest address space.
    bool mapSystem32FileReadonly(WindowsRuntime& rt, std::string_view win_path, uint64_t& out_base,
                                    uint64_t& out_size)
    {
        auto resolved = rt.filesystem().resolve(win_path);
        if (!resolved || !resolved->exists || resolved->is_directory)
        {
            return false;
        }
        std::ifstream file(resolved->host_path, std::ios::binary);
        if (!file)
        {
            return false;
        }
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        if (bytes.empty())
        {
            return false;
        }
        uint64_t base = 0;
        uint64_t size = alignUp(static_cast<uint64_t>(bytes.size()), kPageSize);
        if (rt.memory().allocate(base, size, kMemReserve | kMemCommit, kPageReadWrite) != kStatusSuccess)
        {
            return false;
        }
        std::memcpy(reinterpret_cast<void*>(base), bytes.data(), bytes.size());
        uint64_t pbase = base;
        uint64_t psize = size;
        uint32_t old_prot = 0;
        (void)rt.memory().protect(pbase, psize, kPageReadOnly, old_prot);
        out_base = base;
        out_size = size;
        return true;
    }
} // namespace

Ntstatus sysNtInitializeNlsFiles(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    auto* base_out = reinterpret_cast<uint64_t*>(f.arg(0));
    auto* locale_out = reinterpret_cast<uint32_t*>(f.arg(1));
    auto* casing_size_out = reinterpret_cast<int64_t*>(f.arg(2));

    uint64_t base = 0;
    uint64_t size = 0;
    if (!mapSystem32FileReadonly(rt, "C:\\Windows\\System32\\locale.nls", base, size))
    {
        return kStatusFileInvalid;
    }
    if (base_out)
    {
        *base_out = base;
    }
    if (locale_out)
    {
        *locale_out = 0x0409u; // en-US
    }
    if (casing_size_out)
    {
        // l_intl.nls casing table size, requested up-front by ntdll so it can reserve a matching region.
        auto resolved = rt.filesystem().resolve("C:\\Windows\\System32\\l_intl.nls");
        if (resolved && resolved->exists)
        {
            std::error_code ec;
            *casing_size_out = static_cast<int64_t>(std::filesystem::file_size(resolved->host_path, ec));
        }
        else
        {
            *casing_size_out = 0;
        }
    }
    return kStatusSuccess;
}

Ntstatus sysNtGetNlsSectionPtr(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    const uint32_t section_type = static_cast<uint32_t>(f.arg(0));
    const uint32_t section_data = static_cast<uint32_t>(f.arg(1));
    uint64_t section_ptr_out = f.arg(3);
    auto* address_out = reinterpret_cast<uint64_t*>(f.arg(3));
    auto* size_out = reinterpret_cast<uint64_t*>(f.arg(4));
    (void)section_ptr_out;

    // NLS_FILE_TYPE 14 == CasingTable; other types are code pages backed by C_*.NLS and are unsupported here.
    if (section_type != 14u)
    {
        AME_LOG_WARN("nt", "NtGetNlsSectionPtr: unsupported NLS type %u (data=%u)", section_type, section_data);
        return kStatusNotSupported;
    }

    uint64_t base = 0;
    uint64_t size = 0;
    if (!mapSystem32FileReadonly(rt, "C:\\Windows\\System32\\l_intl.nls", base, size))
    {
        return kStatusFileInvalid;
    }
    if (address_out)
    {
        *address_out = base;
    }
    if (size_out)
    {
        *size_out = size;
    }
    return kStatusSuccess;
}


class NtDirectoryObject final : public NtObject
{
  public:
    explicit NtDirectoryObject(std::string name)
        : NtObject(ObjectType::directory, std::move(name))
    {
    }
};

class NtSymlinkObject final : public NtObject
{
  public:
    NtSymlinkObject(std::string name, std::u16string target)
        : NtObject(ObjectType::symlink, std::move(name)),
          target_(std::move(target))
    {
    }
    const std::u16string& target() const noexcept { return target_; }

  private:
    std::u16string target_{};
};

Ntstatus sysNtOpenDirectoryObject(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    auto* handle_out = reinterpret_cast<uint64_t*>(f.arg(0));
    const auto* oa = reinterpret_cast<const ObjectAttributes*>(f.arg(2));
    if (!handle_out || !oa)
    {
        return kStatusInvalidParameter;
    }
    std::string name = readOptionalObjectName(oa).value_or("");
    auto dir = std::make_shared<NtDirectoryObject>(std::move(name));
    *handle_out = rt.handles().insert(std::move(dir));
    return kStatusSuccess;
}

Ntstatus sysNtOpenSymbolicLinkObject(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    auto* handle_out = reinterpret_cast<uint64_t*>(f.arg(0));
    const auto* oa = reinterpret_cast<const ObjectAttributes*>(f.arg(2));
    if (!handle_out || !oa)
    {
        return kStatusInvalidParameter;
    }
    std::string name = readOptionalObjectName(oa).value_or("");
    std::u16string target = u"C:\\Windows\\System32";
    auto sym = std::make_shared<NtSymlinkObject>(std::move(name), std::move(target));
    *handle_out = rt.handles().insert(std::move(sym));
    return kStatusSuccess;
}

Ntstatus sysNtQuerySymbolicLinkObject(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    const uint64_t handle = f.arg(0);
    auto* link_target = reinterpret_cast<UnicodeString*>(f.arg(1));
    auto* ret_len = reinterpret_cast<uint32_t*>(f.arg(2));
    if (!link_target)
    {
        return kStatusInvalidParameter;
    }
    auto sym = rt.handles().lookupAs<NtSymlinkObject>(handle);
    if (!sym)
    {
        return kStatusInvalidHandle;
    }
    const uint32_t byte_len = static_cast<uint32_t>(sym->target().size() * sizeof(char16_t));
    const uint32_t required = byte_len + sizeof(char16_t);
    if (ret_len)
    {
        *ret_len = required;
    }
    if (!link_target->buffer || link_target->maximum_length < byte_len)
    {
        return kStatusBufferTooSmall;
    }
    std::memcpy(reinterpret_cast<void*>(link_target->buffer), sym->target().data(), byte_len);
    if (link_target->maximum_length >= required)
    {
        const char16_t nul = 0;
        std::memcpy(reinterpret_cast<uint8_t*>(link_target->buffer) + byte_len, &nul, sizeof(nul));
    }
    link_target->length = static_cast<uint16_t>(byte_len);
    return kStatusSuccess;
}


struct PortView64
{
    uint32_t length{};
    uint32_t padding{};
    uint64_t section_handle{};
    uint32_t section_offset{};
    uint32_t padding1{};
    uint64_t view_size{};
    uint64_t view_base{};
    uint64_t view_remote_base{};
};
static_assert(offsetof(PortView64, view_size) == 0x18);
static_assert(offsetof(PortView64, view_base) == 0x20);
static_assert(offsetof(PortView64, view_remote_base) == 0x28);

Ntstatus connectPortCommon(WindowsRuntime& rt, uint64_t* handle_out, PortView64* client_view,
                             void* conn_info, const uint32_t* conn_info_len)
{
    if (!handle_out)
    {
        return kStatusInvalidParameter;
    }
    if (client_view && client_view->view_size > 0)
    {
        uint64_t base = 0;
        uint64_t sz = client_view->view_size;
        if (rt.memory().allocate(base, sz, kMemReserve | kMemCommit, kPageReadWrite) == kStatusSuccess)
        {
            client_view->view_base = base;
            client_view->view_remote_base = base;
        }
    }
    if (conn_info && conn_info_len && *conn_info_len > 0)
    {
        std::memset(conn_info, 0, *conn_info_len);
    }
    auto port = std::make_shared<NtDirectoryObject>("port");
    *handle_out = rt.handles().insert(std::move(port));
    return kStatusSuccess;
}

Ntstatus sysNtConnectPort(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    return connectPortCommon(rt, reinterpret_cast<uint64_t*>(f.arg(0)),
                               reinterpret_cast<PortView64*>(f.arg(3)),
                               reinterpret_cast<void*>(f.arg(6)),
                               reinterpret_cast<const uint32_t*>(f.arg(7)));
}

Ntstatus sysNtSecureConnectPort(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    return connectPortCommon(rt, reinterpret_cast<uint64_t*>(f.arg(0)),
                               reinterpret_cast<PortView64*>(f.arg(3)),
                               reinterpret_cast<void*>(f.arg(7)),
                               reinterpret_cast<const uint32_t*>(f.arg(8)));
}

Ntstatus sysNtRequestWaitReplyPort(WindowsRuntime&, platform::SyscallFrame&)
{
    return kStatusSuccess;
}
} // namespace ame::nt::syscalls
