// ws2_32.dll with the network down: startup and helpers work, sockets fail with WSAENETDOWN.

#include "xbox/hle_com.hpp"
#include "xbox/hle_modules.hpp"

#include "nt/nt_structs.hpp"
#include "nt/nt_types.hpp"
#include "platform/native_exec.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>

namespace ame::xbox
{
    namespace
    {
        constexpr int32_t kSocketError = -1;
        constexpr uint64_t kInvalidSocket = ~0ULL;
        constexpr int32_t kWsaEFault = 10014;
        constexpr int32_t kWsaEInval = 10022;
        constexpr int32_t kWsaENotSock = 10038;
        constexpr int32_t kWsaENetDown = 10050;
        constexpr int32_t kWsaVerNotSupported = 10092;
        constexpr int32_t kWsaNotInitialised = 10093;
        constexpr int32_t kWsaHostNotFound = 11001;
        constexpr uint32_t kInaddrNone = 0xFFFFFFFFu;

        std::atomic<int32_t> g_startup_count{0};

        void setWsaError(int32_t error)
        {
            if (auto* teb = static_cast<nt::Teb64*>(platform::readGuestGsBase()))
            {
                teb->last_error_value = static_cast<uint32_t>(error);
            }
        }

        int32_t fail(int32_t error)
        {
            setWsaError(error);
            return kSocketError;
        }

        // A socket call: WSANOTINITIALISED before WSAStartup, otherwise the handle cannot be a socket.
        int32_t failSocketCall()
        {
            return fail(g_startup_count.load() > 0 ? kWsaENotSock : kWsaNotInitialised);
        }

        int32_t AME_WINABI hle_wsa_startup(uint16_t requested, nt::Wsadata64* data)
        {
            if (!data)
            {
                return kWsaEFault;
            }
            const uint8_t major = static_cast<uint8_t>(requested & 0xFFu);
            const uint8_t minor = static_cast<uint8_t>(requested >> 8);
            if (major < 1 || (major == 1 && minor < 1))
            {
                return kWsaVerNotSupported;
            }
            *data = nt::Wsadata64{};
            data->version = (major > 2 || (major == 2 && minor >= 2)) ? uint16_t{0x0202} : requested;
            data->high_version = 0x0202;
            std::memcpy(data->description, "WinSock 2.0", sizeof("WinSock 2.0"));
            std::memcpy(data->system_status, "Running", sizeof("Running"));
            g_startup_count.fetch_add(1);
            return 0;
        }

        int32_t AME_WINABI hle_wsa_cleanup()
        {
            int32_t count = g_startup_count.load();
            while (count > 0 && !g_startup_count.compare_exchange_weak(count, count - 1))
            {
            }
            return count > 0 ? 0 : fail(kWsaNotInitialised);
        }

        int32_t AME_WINABI hle_wsa_get_last_error()
        {
            const auto* teb = static_cast<const nt::Teb64*>(platform::readGuestGsBase());
            return teb ? static_cast<int32_t>(teb->last_error_value) : 0;
        }

        void AME_WINABI hle_wsa_set_last_error(int32_t error)
        {
            setWsaError(error);
        }

        uint64_t AME_WINABI hle_socket(int32_t /*af*/, int32_t /*type*/, int32_t /*protocol*/)
        {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true))
            {
                AME_LOG_WARN("ws2_32", "socket(): no network, failing with WSAENETDOWN");
            }
            setWsaError(g_startup_count.load() > 0 ? kWsaENetDown : kWsaNotInitialised);
            return kInvalidSocket;
        }

        // accept, bind, closesocket, connect, getsockname, getsockopt, ioctlsocket, listen, recv, recvfrom,
        // send, sendto, setsockopt, shutdown: all take a SOCKET first.
        uint64_t AME_WINABI hle_accept(uint64_t, void*, int32_t*)
        {
            failSocketCall();
            return kInvalidSocket;
        }
        int32_t AME_WINABI hle_socket_op2(uint64_t, int32_t)
        {
            return failSocketCall();
        }
        int32_t AME_WINABI hleSocketOp3(uint64_t, const void*, int32_t)
        {
            return failSocketCall();
        }
        int32_t AME_WINABI hle_socket_op4(uint64_t, void*, int32_t, int32_t)
        {
            return failSocketCall();
        }
        int32_t AME_WINABI hle_socket_op5(uint64_t, int32_t, int32_t, void*, int32_t*)
        {
            return failSocketCall();
        }
        int32_t AME_WINABI hle_socket_op6(uint64_t, void*, int32_t, int32_t, void*, int32_t*)
        {
            return failSocketCall();
        }

        int32_t AME_WINABI hle_select(int32_t /*nfds*/, nt::FdSet64* read, nt::FdSet64* write, nt::FdSet64* except,
                                      const void* /*timeout*/)
        {
            const bool any = (read && read->fd_count) || (write && write->fd_count) || (except && except->fd_count);
            if (!any)
            {
                return fail(g_startup_count.load() > 0 ? kWsaEInval : kWsaNotInitialised);
            }
            return failSocketCall();
        }

        int32_t AME_WINABI hle_wsa_fd_is_set(uint64_t socket, const nt::FdSet64* set)
        {
            if (!set)
            {
                return 0;
            }
            const uint32_t count = std::min<uint32_t>(set->fd_count, 64u);
            for (uint32_t i = 0; i < count; ++i)
            {
                if (set->fd_array[i] == socket)
                {
                    return 1;
                }
            }
            return 0;
        }

        uint16_t AME_WINABI hle_htons(uint16_t v)
        {
            return static_cast<uint16_t>((v >> 8) | (v << 8));
        }

        uint32_t AME_WINABI hle_htonl(uint32_t v)
        {
            return __builtin_bswap32(v);
        }

        // Dotted IPv4 ("a.b.c.d", each part decimal, octal 0nn or hex 0xnn; fewer parts fill the low bytes
        // like inet_addr) in network byte order, or INADDR_NONE.
        uint32_t AME_WINABI hle_inet_addr(const char* text)
        {
            if (!text)
            {
                return kInaddrNone;
            }
            uint32_t parts[4]{};
            int count = 0;
            const char* p = text;
            while (count < 4)
            {
                uint32_t base = 10;
                if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X'))
                {
                    base = 16;
                    p += 2;
                }
                else if (p[0] == '0' && p[1] >= '0' && p[1] <= '9')
                {
                    base = 8;
                    ++p;
                }
                uint64_t value = 0;
                const char* start = p;
                for (;; ++p)
                {
                    const char c = *p;
                    uint32_t digit = 0;
                    if (c >= '0' && c <= '9')
                    {
                        digit = static_cast<uint32_t>(c - '0');
                    }
                    else if (base == 16 && c >= 'a' && c <= 'f')
                    {
                        digit = static_cast<uint32_t>(c - 'a' + 10);
                    }
                    else if (base == 16 && c >= 'A' && c <= 'F')
                    {
                        digit = static_cast<uint32_t>(c - 'A' + 10);
                    }
                    else
                    {
                        break;
                    }
                    if (digit >= base)
                    {
                        return kInaddrNone;
                    }
                    value = value * base + digit;
                    if (value > 0xFFFFFFFFull)
                    {
                        return kInaddrNone;
                    }
                }
                if (p == start && base != 8)
                {
                    return kInaddrNone;
                }
                parts[count++] = static_cast<uint32_t>(value);
                if (*p == '.')
                {
                    ++p;
                    continue;
                }
                break;
            }
            if (*p != '\0' && *p != ' ')
            {
                return kInaddrNone;
            }
            uint32_t host = 0;
            switch (count)
            {
            case 1:
                host = parts[0];
                break;
            case 2:
                if (parts[0] > 0xFF || parts[1] > 0xFFFFFF) return kInaddrNone;
                host = (parts[0] << 24) | parts[1];
                break;
            case 3:
                if (parts[0] > 0xFF || parts[1] > 0xFF || parts[2] > 0xFFFF) return kInaddrNone;
                host = (parts[0] << 24) | (parts[1] << 16) | parts[2];
                break;
            case 4:
                if (parts[0] > 0xFF || parts[1] > 0xFF || parts[2] > 0xFF || parts[3] > 0xFF) return kInaddrNone;
                host = (parts[0] << 24) | (parts[1] << 16) | (parts[2] << 8) | parts[3];
                break;
            default:
                return kInaddrNone;
            }
            return __builtin_bswap32(host);
        }

        void* AME_WINABI hle_gethostbyname(const char* /*name*/)
        {
            setWsaError(g_startup_count.load() > 0 ? kWsaHostNotFound : kWsaNotInitialised);
            return nullptr;
        }

        int32_t AME_WINABI hle_gethostname(char* name, int32_t length)
        {
            constexpr char kHostName[] = "XboxOne";
            if (g_startup_count.load() == 0)
            {
                return fail(kWsaNotInitialised);
            }
            if (!name || length < static_cast<int32_t>(sizeof(kHostName)))
            {
                return fail(kWsaEFault);
            }
            std::memcpy(name, kHostName, sizeof(kHostName));
            return 0;
        }

        int32_t AME_WINABI hle_getaddrinfo(const char* /*node*/, const char* /*service*/, const void* /*hints*/,
                                           void** result)
        {
            if (result)
            {
                *result = nullptr;
            }
            const int32_t error = g_startup_count.load() > 0 ? kWsaHostNotFound : kWsaNotInitialised;
            setWsaError(error);
            return error;
        }

        void AME_WINABI hle_freeaddrinfo(void* /*info*/)
        {
            // getaddrinfo never returns a list.
        }
    } // namespace

    void registerWs232Exports(HleRegistry& reg)
    {
        constexpr std::string_view kDll = "ws2_32.dll";
        reg.registerExport(kDll, "accept", entryAddr<&hle_accept>(), 1);
        reg.registerExport(kDll, "bind", entryAddr<&hleSocketOp3>(), 2);
        reg.registerExport(kDll, "closesocket", entryAddr<&hle_socket_op2>(), 3);
        reg.registerExport(kDll, "connect", entryAddr<&hleSocketOp3>(), 4);
        reg.registerExport(kDll, "getpeername", entryAddr<&hleSocketOp3>(), 5);
        reg.registerExport(kDll, "getsockname", entryAddr<&hleSocketOp3>(), 6);
        reg.registerExport(kDll, "getsockopt", entryAddr<&hle_socket_op5>(), 7);
        reg.registerExport(kDll, "htonl", entryAddr<&hle_htonl>(), 8);
        reg.registerExport(kDll, "htons", entryAddr<&hle_htons>(), 9);
        reg.registerExport(kDll, "ioctlsocket", entryAddr<&hleSocketOp3>(), 10);
        reg.registerExport(kDll, "inet_addr", entryAddr<&hle_inet_addr>(), 11);
        reg.registerExport(kDll, "listen", entryAddr<&hle_socket_op2>(), 13);
        reg.registerExport(kDll, "ntohl", entryAddr<&hle_htonl>(), 14);
        reg.registerExport(kDll, "ntohs", entryAddr<&hle_htons>(), 15);
        reg.registerExport(kDll, "recv", entryAddr<&hle_socket_op4>(), 16);
        reg.registerExport(kDll, "recvfrom", entryAddr<&hle_socket_op6>(), 17);
        reg.registerExport(kDll, "select", entryAddr<&hle_select>(), 18);
        reg.registerExport(kDll, "send", entryAddr<&hle_socket_op4>(), 19);
        reg.registerExport(kDll, "sendto", entryAddr<&hle_socket_op6>(), 20);
        reg.registerExport(kDll, "setsockopt", entryAddr<&hle_socket_op5>(), 21);
        reg.registerExport(kDll, "shutdown", entryAddr<&hle_socket_op2>(), 22);
        reg.registerExport(kDll, "socket", entryAddr<&hle_socket>(), 23);
        reg.registerExport(kDll, "gethostbyname", entryAddr<&hle_gethostbyname>(), 52);
        reg.registerExport(kDll, "gethostname", entryAddr<&hle_gethostname>(), 57);
        reg.registerExport(kDll, "WSAGetLastError", entryAddr<&hle_wsa_get_last_error>(), 111);
        reg.registerExport(kDll, "WSASetLastError", entryAddr<&hle_wsa_set_last_error>(), 112);
        reg.registerExport(kDll, "WSAStartup", entryAddr<&hle_wsa_startup>(), 115);
        reg.registerExport(kDll, "WSACleanup", entryAddr<&hle_wsa_cleanup>(), 116);
        reg.registerExport(kDll, "__WSAFDIsSet", entryAddr<&hle_wsa_fd_is_set>(), 151);
        reg.registerExport(kDll, "getaddrinfo", entryAddr<&hle_getaddrinfo>());
        reg.registerExport(kDll, "freeaddrinfo", entryAddr<&hle_freeaddrinfo>());
    }
} // namespace ame::xbox
