#include "xbox/hle_com.hpp"

#include <cstdio>
#include <map>
#include <mutex>
#include <string_view>

namespace ame::xbox
{
    std::string formatGuid(const Guid& g)
    {
        char buf[40];
        std::snprintf(buf, sizeof(buf), "%08x-%04x-%04x-%02x%02x-%02x%02x%02x%02x%02x%02x", g.data1, g.data2, g.data3,
                      g.data4[0], g.data4[1], g.data4[2], g.data4[3], g.data4[4], g.data4[5], g.data4[6], g.data4[7]);
        return buf;
    }

    bool hleTraceChanged(const char* api, uint64_t key, uint64_t outcome) noexcept
    {
        static std::mutex mutex;
        static std::map<std::pair<std::string_view, uint64_t>, uint64_t> last;
        std::lock_guard lock(mutex);
        auto [it, inserted] = last.try_emplace({api, key}, outcome);
        if (!inserted && it->second == outcome)
        {
            return false;
        }
        it->second = outcome;
        return true;
    }

    Hresult AME_WINABI hleQueryInterfaceSelf(HleObject* self, const Guid* /*iid*/, void** out)
    {
        if (!out)
        {
            return kHrPointer;
        }
        *out = self;
        return kHrOk;
    }

    uint32_t AME_WINABI hleStaticAddRef(HleObject* /*self*/)
    {
        return 1;
    }

    uint32_t AME_WINABI hleStaticRelease(HleObject* /*self*/)
    {
        return 1;
    }

    Hresult copyStringOut(std::string_view text, size_t size, char* buffer, size_t* used) noexcept
    {
        const size_t needed = text.size() + 1;
        if (used)
        {
            *used = needed;
        }
        if (!buffer || size < needed)
        {
            return kHrNotSufficientBuffer;
        }
        std::memcpy(buffer, text.data(), text.size());
        buffer[text.size()] = '\0';
        return kHrOk;
    }
} // namespace ame::xbox
