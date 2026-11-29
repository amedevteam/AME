#pragma once

// Minimal D3D12X helper for recording scaled linear texture blits from HLE modules (e.g. upscalers)
// onto a guest ID3D12GraphicsCommandList without exposing d3d12_xs internals.

#include <cstdint>

namespace ame::xbox::d3d12
{
    struct TextureBlitRequest
    {
        void* command_list{nullptr};
        void* src_resource{nullptr};
        void* dst_resource{nullptr};
        uint32_t src_width{0};       // 0 = full source resource width
        uint32_t src_height{0};      // 0 = full source resource height
        uint32_t dst_width{0};       // 0 = full destination resource width
        uint32_t dst_height{0};      // 0 = full destination resource height
        uint32_t src_dxgi_format{0}; // 0 = use resource's own DXGI format (non-zero overrides TYPELESS)
        uint32_t dst_dxgi_format{0}; // 0 = use resource's own DXGI format (non-zero overrides TYPELESS)
    };

    // Appends a blit_texture command to an open guest ID3D12GraphicsCommandList. Returns false if any handle
    // is null, not a d3d12_xs object of the expected type, not a texture resource, or if the list is closed.
    bool recordTextureBlit(const TextureBlitRequest& req);
} // namespace ame::xbox::d3d12
