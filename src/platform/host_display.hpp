#pragma once

// Which GPUs drive the host's displays (hybrid graphics).

#include <cstdint>
#include <vector>

namespace ame::platform
{
    struct PciAddress
    {
        uint32_t domain{0};
        uint32_t bus{0};
        uint32_t device{0};
        uint32_t function{0};

        bool operator==(const PciAddress&) const = default;
    };

    // PCI addresses of the GPUs with at least one connected and enabled display output. Empty when unknown.
    std::vector<PciAddress> displayGpus();
} // namespace ame::platform
