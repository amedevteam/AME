#pragma once

// AME_NVTX_RANGE("name"): an NVTX range in the "ame" domain around the rest of the enclosing scope, for Nsight
// Systems timelines (nsys profile --trace=nvtx,vulkan,osrt). Built only with -DAME_NVTX=ON; otherwise it compiles
// to nothing. Without a profiler attached the NVTX calls return at once.

#if defined(AME_NVTX) && AME_NVTX

#include <nvtx3/nvToolsExt.h>

namespace ame::nvtx
{
    inline nvtxDomainHandle_t domain() noexcept
    {
        static const nvtxDomainHandle_t d = nvtxDomainCreateA("ame");
        return d;
    }

    inline nvtxStringHandle_t name(const char* text) noexcept
    {
        return nvtxDomainRegisterStringA(domain(), text);
    }

    class Range
    {
      public:
        explicit Range(nvtxStringHandle_t name) noexcept
        {
            nvtxEventAttributes_t a{};
            a.version = NVTX_VERSION;
            a.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
            a.messageType = NVTX_MESSAGE_TYPE_REGISTERED;
            a.message.registered = name;
            nvtxDomainRangePushEx(domain(), &a);
        }
        ~Range() { nvtxDomainRangePop(domain()); }

        Range(const Range&) = delete;
        Range& operator=(const Range&) = delete;
    };
} // namespace ame::nvtx

#define AME_NVTX_CONCAT_(a, b) a##b
#define AME_NVTX_CONCAT(a, b) AME_NVTX_CONCAT_(a, b)
#define AME_NVTX_RANGE(text)                                                                                           \
    static const nvtxStringHandle_t AME_NVTX_CONCAT(ame_nvtx_name_, __LINE__) = ::ame::nvtx::name(text);              \
    const ::ame::nvtx::Range AME_NVTX_CONCAT(ame_nvtx_range_, __LINE__)(AME_NVTX_CONCAT(ame_nvtx_name_, __LINE__))

#else

#define AME_NVTX_RANGE(text) static_cast<void>(0)

#endif
