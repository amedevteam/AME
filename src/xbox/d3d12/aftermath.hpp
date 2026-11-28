#pragma once

// Nsight Aftermath GPU crash dumps (AME_AFTERMATH, AME_AFTERMATH_DIR).

namespace ame::xbox::d3d12
{
    // Loads the library and enables crash dumps for Vulkan devices created afterwards; true when enabled. Call once,
    // before vkCreateDevice. The device then needs VK_NV_device_diagnostics_config (aftermathDiagnosticsFlags).
    bool aftermathEnable();
    bool aftermathEnabled() noexcept;
    // VkDeviceDiagnosticsConfigFlagsNV for VkDeviceDiagnosticsConfigCreateInfoNV.
    unsigned aftermathDiagnosticsFlags() noexcept;
    // After a device loss: waits (at most a few seconds) until the driver has collected the dump and the callback
    // has written it.
    void aftermathWaitForDump();
} // namespace ame::xbox::d3d12
