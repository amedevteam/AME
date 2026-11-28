#include "nt/syscalls/syscalls_internal.hpp"
#include "common/log.hpp"
#include "nt/guest_info.hpp"
#include "nt/nt_structs.hpp"
#include "nt/registry.hpp"

#include <array>
#include <cstddef>
#include <cstring>
#include <initializer_list>
#include <memory>

namespace ame::nt::syscalls
{
    namespace
    {
        // Pseudo-handles accepted by NtQueryInformationToken (NtCurrentProcessToken etc.).
        constexpr uint64_t kCurrentProcessToken = ~3ULL;
        constexpr uint64_t kCurrentThreadToken = ~4ULL;
        constexpr uint64_t kCurrentThreadEffectiveToken = ~5ULL;

        // TOKEN_INFORMATION_CLASS
        constexpr uint32_t kTokenUser = 1;
        constexpr uint32_t kTokenGroups = 2;
        constexpr uint32_t kTokenPrivileges = 3;
        constexpr uint32_t kTokenOwner = 4;
        constexpr uint32_t kTokenPrimaryGroup = 5;
        constexpr uint32_t kTokenType = 8;
        constexpr uint32_t kTokenImpersonationLevel = 9;
        constexpr uint32_t kTokenStatistics = 10;
        constexpr uint32_t kTokenSessionId = 12;
        constexpr uint32_t kTokenElevationType = 18;
        constexpr uint32_t kTokenElevation = 20;
        constexpr uint32_t kTokenHasRestrictions = 21;
        constexpr uint32_t kTokenVirtualizationAllowed = 23;
        constexpr uint32_t kTokenVirtualizationEnabled = 24;
        constexpr uint32_t kTokenIntegrityLevel = 25;
        constexpr uint32_t kTokenUiAccess = 26;
        constexpr uint32_t kTokenMandatoryPolicy = 27;
        constexpr uint32_t kTokenIsAppContainer = 29;
        constexpr uint32_t kTokenCapabilities = 30;
        constexpr uint32_t kTokenAppContainerSid = 31;
        constexpr uint32_t kTokenAppContainerNumber = 32;
        constexpr uint32_t kTokenIsRestricted = 40;
        constexpr uint32_t kTokenProcessTrustLevel = 41;
        constexpr uint32_t kTokenPrivateNameSpace = 42;
        constexpr uint32_t kTokenBnoIsolation = 44;
        constexpr uint32_t kTokenIsLessPrivilegedAppContainer = 46;
        constexpr uint32_t kTokenIsSandboxed = 47;

        constexpr uint32_t kTokenPrimary = 1;
        constexpr uint32_t kTokenElevationTypeDefault = 1;
        constexpr uint32_t kTokenMandatoryPolicyNoWriteUp = 1;

        constexpr uint32_t kSeGroupMandatory = 0x1u;
        constexpr uint32_t kSeGroupEnabledByDefault = 0x2u;
        constexpr uint32_t kSeGroupEnabled = 0x4u;
        constexpr uint32_t kSeGroupIntegrity = 0x20u;
        constexpr uint32_t kMaximumAllowed = 0x02000000u;
        constexpr uint32_t kStandardRightsAll = 0x001F0000u;

        // Primary token of an interactive, non-elevated, medium-integrity user (kRegistryUserSid).
        class NtToken final : public NtObject
        {
          public:
            NtToken()
                : NtObject(ObjectType::token)
            {
            }
        };

        Sid makeSid(uint8_t authority, std::initializer_list<uint32_t> sub_authorities)
        {
            Sid out{};
            out.identifier_authority[5] = authority; // big-endian 48-bit value; only the low byte is used here
            for (const uint32_t sa : sub_authorities)
            {
                out.sub_authority[out.sub_authority_count++] = sa;
            }
            return out;
        }

        Sid userSid()
        {
            const auto& sa = kRegistryUserSidSubAuthorities;
            return makeSid(5, {sa[0], sa[1], sa[2], sa[3], sa[4]});
        }

        // Everyone, LOCAL, INTERACTIVE, Authenticated Users, BUILTIN\Users.
        std::array<Sid, 5> groupSids()
        {
            return {makeSid(1, {0}), makeSid(2, {0}), makeSid(5, {4}), makeSid(5, {11}), makeSid(5, {32, 545})};
        }

        Sid integritySid()
        {
            return makeSid(16, {0x2000}); // SECURITY_MANDATORY_MEDIUM_RID
        }

        bool sidEquals(const uint8_t* guest_sid, const Sid& ref)
        {
            Sid header{};
            std::memcpy(&header, guest_sid, offsetof(Sid, sub_authority));
            return header.sub_authority_count == ref.sub_authority_count &&
                   std::memcmp(guest_sid, &ref, sidLength(ref)) == 0;
        }

        bool tokenHasSid(const uint8_t* guest_sid)
        {
            if (sidEquals(guest_sid, userSid()))
            {
                return true;
            }
            for (const auto& g : groupSids())
            {
                if (sidEquals(guest_sid, g))
                {
                    return true;
                }
            }
            return false;
        }

        bool isTokenHandle(WindowsRuntime& rt, uint64_t handle)
        {
            return handle == kCurrentProcessToken || handle == kCurrentThreadEffectiveToken ||
                   rt.handles().lookupAs<NtToken>(handle) != nullptr;
        }

        // Token queries return the whole structure or STATUS_BUFFER_TOO_SMALL with the required length;
        // they never hand back a truncated copy.
        template <typename T>
        Ntstatus reply(const GuestInfoBuilder<T>& out, void* dst, uint32_t length, uint32_t* return_length)
        {
            if (length < out.size())
            {
                if (return_length)
                {
                    *return_length = static_cast<uint32_t>(out.size());
                }
                return kStatusBufferTooSmall;
            }
            return out.write(dst, length, kStatusBufferTooSmall, return_length);
        }

        template <typename T>
        Ntstatus reply(const T& value, void* dst, uint32_t length, uint32_t* return_length)
        {
            return writeGuestStruct(dst, length, value, kStatusBufferTooSmall, return_length);
        }

        // SID_AND_ATTRIBUTES-headed structures (TOKEN_USER, TOKEN_MANDATORY_LABEL) with the SID appended.
        Ntstatus replySidAndAttributes(const Sid& s, uint32_t attributes, void* dst, uint32_t length,
                                          uint32_t* return_length)
        {
            GuestInfoBuilder<TokenUser64> out;
            out.fixed.user.sid = reinterpret_cast<uint64_t>(dst) + out.append(&s, sidLength(s));
            out.fixed.user.attributes = attributes;
            return reply(out, dst, length, return_length);
        }

        // TOKEN_OWNER / TOKEN_PRIMARY_GROUP with the SID appended.
        Ntstatus replySidPointer(const Sid& s, void* dst, uint32_t length, uint32_t* return_length)
        {
            GuestInfoBuilder<TokenSidPointer64> out;
            out.fixed.sid = reinterpret_cast<uint64_t>(dst) + out.append(&s, sidLength(s));
            return reply(out, dst, length, return_length);
        }

        // TOKEN_GROUPS { GroupCount; SID_AND_ATTRIBUTES Groups[GroupCount]; } followed by the SIDs.
        Ntstatus replyGroups(void* dst, uint32_t length, uint32_t* return_length)
        {
            const auto groups = groupSids();
            std::array<SidAndAttributes64, std::tuple_size_v<decltype(groups)>> entries{};
            size_t sid_offset = offsetof(TokenGroups64, groups) + sizeof(entries);
            for (size_t i = 0; i < groups.size(); ++i)
            {
                entries[i].sid = reinterpret_cast<uint64_t>(dst) + sid_offset;
                entries[i].attributes = kSeGroupMandatory | kSeGroupEnabledByDefault | kSeGroupEnabled;
                sid_offset += sidLength(groups[i]);
            }
            GuestInfoBuilder<TokenGroups64> out(offsetof(TokenGroups64, groups));
            out.fixed.group_count = static_cast<uint32_t>(groups.size());
            out.append(entries.data(), sizeof(entries));
            for (const auto& g : groups)
            {
                out.append(&g, sidLength(g));
            }
            return reply(out, dst, length, return_length);
        }
    } // namespace

    Ntstatus sysNtOpenProcessToken(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        auto* handle_out = reinterpret_cast<uint64_t*>(f.arg(2));
        if (!isCurrentProcess(f.arg(0)))
        {
            return kStatusInvalidHandle;
        }
        if (!handle_out)
        {
            return kStatusInvalidParameter;
        }
        *handle_out = rt.handles().insert(std::make_shared<NtToken>());
        return kStatusSuccess;
    }

    Ntstatus sysNtOpenProcessTokenEx(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        auto* handle_out = reinterpret_cast<uint64_t*>(f.arg(3));
        if (!isCurrentProcess(f.arg(0)))
        {
            return kStatusInvalidHandle;
        }
        if (!handle_out)
        {
            return kStatusInvalidParameter;
        }
        *handle_out = rt.handles().insert(std::make_shared<NtToken>());
        return kStatusSuccess;
    }

    Ntstatus sysNtQueryInformationToken(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const uint64_t handle = f.arg(0);
        const uint32_t info_class = static_cast<uint32_t>(f.arg(1));
        void* buffer = reinterpret_cast<void*>(f.arg(2));
        const uint32_t length = static_cast<uint32_t>(f.arg(3));
        auto* return_length = reinterpret_cast<uint32_t*>(f.arg(4));

        if (handle == kCurrentThreadToken)
        {
            return kStatusNoToken; // threads never impersonate
        }
        if (!isTokenHandle(rt, handle))
        {
            return kStatusInvalidHandle;
        }

        switch (info_class)
        {
        case kTokenUser:
            return replySidAndAttributes(userSid(), 0, buffer, length, return_length);
        case kTokenOwner:
        case kTokenPrimaryGroup:
            return replySidPointer(userSid(), buffer, length, return_length);
        case kTokenGroups:
            return replyGroups(buffer, length, return_length);
        case kTokenIntegrityLevel:
            return replySidAndAttributes(integritySid(), kSeGroupIntegrity, buffer, length, return_length);
        case kTokenCapabilities:
            return reply(GuestInfoBuilder<TokenGroups64>(offsetof(TokenGroups64, groups)), buffer, length,
                         return_length); // GroupCount = 0
        case kTokenPrivileges:
            return reply(GuestInfoBuilder<TokenPrivileges>(offsetof(TokenPrivileges, privileges)), buffer, length,
                         return_length); // PrivilegeCount = 0
        case kTokenType:
            return reply(kTokenPrimary, buffer, length, return_length);
        case kTokenImpersonationLevel:
            return kStatusInvalidInfoClass; // primary tokens have no impersonation level
        case kTokenStatistics:
            return reply(
                TokenStatistics{
                    .token_id = {.low_part = 0x1000},
                    .authentication_id = {.low_part = 0x13E7},
                    .token_type = kTokenPrimary,
                    .group_count = static_cast<uint32_t>(groupSids().size()),
                },
                buffer, length, return_length);
        case kTokenSessionId:
            return reply(uint32_t{1}, buffer, length, return_length);
        case kTokenElevationType:
            return reply(kTokenElevationTypeDefault, buffer, length, return_length);
        case kTokenMandatoryPolicy:
            return reply(kTokenMandatoryPolicyNoWriteUp, buffer, length, return_length);
        case kTokenElevation:
        case kTokenHasRestrictions:
        case kTokenVirtualizationAllowed:
        case kTokenVirtualizationEnabled:
        case kTokenUiAccess:
        case kTokenIsAppContainer:
        case kTokenAppContainerNumber:
        case kTokenIsRestricted:
        case kTokenPrivateNameSpace:
        case kTokenIsLessPrivilegedAppContainer:
        case kTokenIsSandboxed:
            return reply(uint32_t{0}, buffer, length, return_length);
        case kTokenAppContainerSid:
        case kTokenProcessTrustLevel:
            return reply(TokenSidPointer64{}, buffer, length, return_length); // NULL SID
        case kTokenBnoIsolation:
            return reply(TokenBnoIsolationInformation64{}, buffer, length, return_length);
        default:
            AME_LOG_WARN("nt", "NtQueryInformationToken: unsupported info_class=%u", info_class);
            return kStatusInvalidInfoClass;
        }
    }

    Ntstatus sysNtAccessCheck(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        // Evaluates the DACL against the token's user and group SIDs (RtlCheckTokenMembershipEx builds a
        // one-ACE descriptor for the SID it tests). No privileges, no SACL/integrity checks.
        const auto* sd = reinterpret_cast<const uint8_t*>(f.arg(0));
        const uint64_t token = f.arg(1);
        const uint32_t desired_raw = static_cast<uint32_t>(f.arg(2));
        const auto* mapping_ptr = reinterpret_cast<const GenericMapping*>(f.arg(3));
        auto* privileges = reinterpret_cast<PrivilegeSet*>(f.arg(4));
        auto* privileges_length = reinterpret_cast<uint32_t*>(f.arg(5));
        auto* granted_out = reinterpret_cast<uint32_t*>(f.arg(6));
        auto* status_out = reinterpret_cast<Ntstatus*>(f.arg(7));
        if (!sd || !mapping_ptr || !granted_out || !status_out)
        {
            return kStatusInvalidParameter;
        }
        if (!isTokenHandle(rt, token))
        {
            return kStatusInvalidHandle;
        }
        if (privileges && privileges_length && *privileges_length >= offsetof(PrivilegeSet, privilege))
        {
            privileges->privilege_count = 0;
            privileges->control = 0;
        }

        const GenericMapping mapping = *mapping_ptr;
        const auto map_generic = [&](uint32_t mask) {
            uint32_t out = mask & 0x0FFFFFFFu;
            if (mask & kGenericRead) out |= mapping.generic_read;
            if (mask & kGenericWrite) out |= mapping.generic_write;
            if (mask & kGenericExecute) out |= mapping.generic_execute;
            if (mask & kGenericAll) out |= mapping.generic_all;
            return out;
        };
        const uint32_t desired = map_generic(desired_raw);

        SecurityDescriptorRelative header{};
        std::memcpy(&header, sd, sizeof(header));
        const uint8_t* dacl_ptr = nullptr;
        if ((header.control & kSeDaclPresent) != 0)
        {
            if ((header.control & kSeSelfRelative) != 0)
            {
                dacl_ptr = header.dacl ? sd + header.dacl : nullptr;
            }
            else
            {
                SecurityDescriptor64 absolute{};
                std::memcpy(&absolute, sd, sizeof(absolute));
                dacl_ptr = reinterpret_cast<const uint8_t*>(absolute.dacl);
            }
        }

        uint32_t granted = 0;
        uint32_t denied = 0;
        if (!dacl_ptr)
        {
            granted = map_generic(kGenericAll) | kStandardRightsAll; // NULL DACL grants everything
        }
        else
        {
            Acl dacl{};
            std::memcpy(&dacl, dacl_ptr, sizeof(dacl));
            const uint8_t* cursor = dacl_ptr + sizeof(Acl);
            for (uint16_t i = 0; i < dacl.ace_count; ++i)
            {
                AccessAllowedAce ace{};
                std::memcpy(&ace, cursor, sizeof(ace));
                if ((ace.header.ace_flags & kInheritOnlyAce) == 0 &&
                    tokenHasSid(cursor + offsetof(AccessAllowedAce, sid_start)))
                {
                    const uint32_t mask = map_generic(ace.mask);
                    if (ace.header.ace_type == kAccessAllowedAceType)
                    {
                        granted |= mask & ~denied;
                    }
                    else if (ace.header.ace_type == kAccessDeniedAceType)
                    {
                        denied |= mask & ~granted;
                    }
                }
                if (ace.header.ace_size == 0)
                {
                    break;
                }
                cursor += ace.header.ace_size;
            }
        }

        if ((desired & kMaximumAllowed) != 0)
        {
            *granted_out = granted;
            *status_out = granted != 0 ? kStatusSuccess : kStatusAccessDenied;
        }
        else
        {
            const bool ok = desired != 0 && (desired & ~granted) == 0;
            *granted_out = ok ? desired : 0;
            *status_out = ok ? kStatusSuccess : kStatusAccessDenied;
        }
        return kStatusSuccess;
    }
} // namespace ame::nt::syscalls
