#pragma once

// Runtime areas implemented outside xgameruntime.cpp and served through its QueryApiImpl.

#include "xbox/hle_com.hpp"

namespace ame::xbox
{
    constexpr Guid kGameSaveProvider{0x704c3f58, 0xe629, 0x4cc2, {0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2}};
    // As GTA 6 asks for it; every slot it calls takes the public API's arguments in header order.
    constexpr Guid kGameSaveIid2026{0x1bfff3af, 0xf14a, 0x40a3, {0x8e, 0x35, 0x9a, 0xda, 0x90, 0x65, 0x93, 0xf9}};

    HleObject* xgamesaveRuntimeObject();

    constexpr Guid kDisplayHdrProvider{0x03f0fe74, 0xfdd9, 0x4e5c, {0xb6, 0x30, 0xf9, 0x33, 0x9c, 0x47, 0xac, 0xc5}};
    constexpr Guid kDisplayHdrIid{0x35f07670, 0x706e, 0x4bfb, {0x94, 0x76, 0x09, 0x07, 0x98, 0xc5, 0xeb, 0xf3}};
    constexpr Guid kDisplayTimeoutProvider{0x1b339674, 0x328d, 0x4283,
                                           {0xa2, 0x00, 0x31, 0x71, 0xf1, 0x8d, 0x36, 0x39}};

    HleObject* xdisplayHdrRuntimeObject();     // XDisplayTryEnableHdrMode
    HleObject* xdisplayTimeoutRuntimeObject(); // XDisplay{Acquire,Close}TimeoutDeferral*

    // True for an XUserHandle the XUser area handed out.
    bool xuserIsValidHandle(const void* user) noexcept;
} // namespace ame::xbox
