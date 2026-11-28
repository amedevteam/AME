#pragma once

// Optional RenderDoc in-application API (AME_RENDERDOC).

#include <vulkan/vulkan.h>

#include <cstdint>

namespace ame::xbox::d3d12
{
    // Loads RenderDoc when AME_RENDERDOC is set; call before vkCreateInstance. Returns true when it is active.
    bool renderdocLoad();
    // At each PresentX: ends a running capture and starts the next one when requested.
    void renderdocFrameBoundary(VkInstance instance, uint64_t present_index);
} // namespace ame::xbox::d3d12
