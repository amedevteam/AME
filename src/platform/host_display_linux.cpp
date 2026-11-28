// displayGpus() from DRM sysfs.

#include "platform/host_display.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace ame::platform
{
    namespace
    {
        std::string readLine(const std::filesystem::path& p)
        {
            std::ifstream in(p);
            std::string s;
            std::getline(in, s);
            return s;
        }
    } // namespace

    std::vector<PciAddress> displayGpus()
    {
        // Prefer GPUs with an enabled output. Fall back to connected outputs when none reports enabled: with
        // the display blanked (DPMS off) or on drivers that don't maintain "enabled" (NVIDIA's), the GPU driving
        // the screen would otherwise be missed and the presenter would pick a route the compositor rejects.
        std::vector<PciAddress> enabled;
        std::vector<PciAddress> connected;
        std::error_code ec;
        const std::filesystem::path drm{"/sys/class/drm"};
        for (const auto& entry : std::filesystem::directory_iterator(drm, ec))
        {
            // Connector entries are "card<N>-<name>"; render nodes and cards themselves have no dash.
            const std::string name = entry.path().filename().string();
            const auto dash = name.find('-');
            if (name.rfind("card", 0) != 0 || dash == std::string::npos)
            {
                continue;
            }
            if (readLine(entry.path() / "status") != "connected")
            {
                continue;
            }
            std::error_code dev_ec;
            const auto device = std::filesystem::canonical(drm / name.substr(0, dash) / "device", dev_ec);
            PciAddress a{};
            if (dev_ec || std::sscanf(device.filename().string().c_str(), "%x:%x:%x.%x", &a.domain, &a.bus,
                                      &a.device, &a.function) != 4)
            {
                continue;
            }
            auto& list = readLine(entry.path() / "enabled") == "enabled" ? enabled : connected;
            if (std::find(list.begin(), list.end(), a) == list.end())
            {
                list.push_back(a);
            }
        }
        return enabled.empty() ? connected : enabled;
    }
} // namespace ame::platform
