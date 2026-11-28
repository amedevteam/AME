// HostWindow stub for builds without SDL3.

#include "platform/host_window.hpp"

namespace ame::platform
{
    std::unique_ptr<HostWindow> HostWindow::create(const HostWindowDesc&, InputHub&, std::string* error)
    {
        if (error)
        {
            *error = "built without SDL3";
        }
        return nullptr;
    }
} // namespace ame::platform
