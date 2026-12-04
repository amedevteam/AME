#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

struct amdgpu_device;
struct amdgpu_context;

namespace ame::rdna2_oracle
{
    struct AmdgpuDeviceInfo
    {
        std::string render_node_path{};
        std::string marketing_name{};
        uint32_t device_id{0};
        uint32_t family{0};
        uint32_t chip_rev{0};
        uint32_t external_rev{0};
        uint32_t cu_active_number{0};
        uint32_t wave_front_size{32};
        uint32_t compute_ip_major{0};
        uint32_t compute_ip_minor{0};
        uint32_t available_compute_rings{0};
    };

    struct ComputeDispatchParams
    {
        std::span<const uint32_t> code{};
        std::array<uint32_t, 3> workgroup_size{32, 1, 1};
        std::array<uint32_t, 3> grid_size{1, 1, 1};
        std::array<uint32_t, 4> params{0, 0, 0, 0};
        std::span<const uint32_t> input_dwords{};
        // Input dword of a V# whose base is a byte offset into the input buffer; the input buffer's VA is added.
        uint32_t vsharp_input_dword{UINT32_MAX};
        size_t output_dword_count{32};
        uint32_t vgpr_count{16};
        uint32_t sgpr_count{16};
        uint32_t user_sgprs{8};
        uint32_t lds_bytes{0};
        bool wave32{true};
        bool tgid_x_en{true};
        // COMPUTE_PGM_RSRC1.IEEE_MODE; the title's shaders run with it clear.
        bool ieee_mode{true};
        uint64_t timeout_ns{2'000'000'000ULL};
    };

    // Minimal standalone bare-metal RDNA2 (GFX10.3) Compute UMD over libdrm_amdgpu.
    class AmdgpuComputeDevice
    {
      public:
        AmdgpuComputeDevice() = default;
        ~AmdgpuComputeDevice();

        AmdgpuComputeDevice(const AmdgpuComputeDevice&) = delete;
        AmdgpuComputeDevice& operator=(const AmdgpuComputeDevice&) = delete;

        AmdgpuComputeDevice(AmdgpuComputeDevice&& other) noexcept;
        AmdgpuComputeDevice& operator=(AmdgpuComputeDevice&& other) noexcept;

        // Scans /sys/class/drm/renderD*/device/vendor for PCI vendor 0x1002 (AMD) and opens it.
        static std::optional<AmdgpuComputeDevice> openFirstAmdGpu(std::string* error = nullptr);

        // Opens a specific DRM render node (e.g. "/dev/dri/renderD129").
        static std::optional<AmdgpuComputeDevice> open(const std::string& render_node, std::string* error = nullptr);

        const AmdgpuDeviceInfo& info() const noexcept
        {
            return info_;
        }

        bool dispatchCompute(const ComputeDispatchParams& params,
                              std::vector<uint32_t>& output_dwords,
                              std::string* error = nullptr);

      private:
        void close() noexcept;

        int fd_{-1};
        amdgpu_device* dev_{nullptr};
        amdgpu_context* ctx_{nullptr};
        AmdgpuDeviceInfo info_{};
    };
} // namespace ame::rdna2_oracle
