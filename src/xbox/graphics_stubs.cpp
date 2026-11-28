// d3d12_xs.dll exports; xg_xs.dll runs from the sysroot.

#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/hle_com.hpp"
#include "xbox/hle_modules.hpp"

namespace ame::xbox
{
    namespace
    {
        Hresult nullOut(void** out)
        {
            if (out)
            {
                *out = nullptr;
            }
            return kHrNotImpl;
        }

        Hresult AME_WINABI hle_d3d12_create_device(void* /*adapter*/, uint32_t min_feature_level,
                                                   const void* /*riid*/, void** out_device)
        {
            AME_LOG_WARN("d3d12_xs", "HLE stub called: D3D12CreateDevice(feature_level=0x%X)", min_feature_level);
            return nullOut(out_device);
        }

        Hresult AME_WINABI hle_d3d12_get_debug_interface(const void* /*riid*/, void** out_debug)
        {
            AME_LOG_WARN("d3d12_xs", "HLE stub called: D3D12GetDebugInterface");
            nullOut(out_debug);
            return kHrNoInterface;
        }
    } // namespace

    void graphicsShutdown() noexcept
    {
        d3d12::d3d12Shutdown();
    }

    void registerGraphicsExports(HleRegistry& reg)
    {
        reg.registerExport("d3d12_xs.dll", "D3D12XboxCreateDevice", entryAddr<&d3d12::d3d12XboxCreateDevice>());
        reg.registerExport("d3d12_xs.dll", "D3D12ConfigureVirtualMemoryX",
                            entryAddr<&d3d12::d3d12ConfigureVirtualMemoryX>());
        reg.registerExport("d3d12_xs.dll", "D3D12CreateDevice", entryAddr<&hle_d3d12_create_device>());
        reg.registerExport("d3d12_xs.dll", "D3D12SerializeRootSignature", entryAddr<&d3d12::d3d12SerializeRootSignature>());
        reg.registerExport("d3d12_xs.dll", "D3D12SerializeVersionedRootSignature",
                            entryAddr<&d3d12::d3d12SerializeVersionedRootSignature>());
        reg.registerExport("d3d12_xs.dll", "D3D12CreateRootSignatureDeserializer",
                            entryAddr<&d3d12::d3d12CreateRootSignatureDeserializer>());
        reg.registerExport("d3d12_xs.dll", "D3D12CreateVersionedRootSignatureDeserializer",
                            entryAddr<&d3d12::d3d12CreateVersionedRootSignatureDeserializer>());
        reg.registerExport("d3d12_xs.dll", "D3D12GetDebugInterface", entryAddr<&hle_d3d12_get_debug_interface>());
    }
} // namespace ame::xbox
