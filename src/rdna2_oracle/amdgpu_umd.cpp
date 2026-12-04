#include "rdna2_oracle/amdgpu_umd.hpp"

#include <amdgpu.h>
#include <amdgpu_drm.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <sstream>
#include <unistd.h>
#include <utility>

// By the way, my dream one day is to execute RDNA2 shaders natively on 
// compatible hardware (eg. Steam Deck) and implement D3D12X on Linux.
namespace ame::rdna2_oracle
{
    namespace
    {
        constexpr uint32_t kAmdPciVendorId = 0x1002u;

        // GFX10.3 PM4 Type 3 opcodes & helpers
        constexpr uint32_t kPkt3DispatchDirect = 0x15u;
        constexpr uint32_t kPkt3EventWrite = 0x46u;
        constexpr uint32_t kPkt3AcquireMem = 0x58u;
        constexpr uint32_t kPkt3SetShReg = 0x76u;
        constexpr uint32_t kPkt3NopPad = 0xFFFF1000u;

        // GFX10.3 SH register base (0xB000 byte addr = 0x2C00 dword addr) & compute SH register byte addresses
        constexpr uint32_t kShRegBase = 0xB000u;
        constexpr uint32_t kRegComputeStartX = 0xB810u;
        constexpr uint32_t kRegComputePgmLo = 0xB830u;
        constexpr uint32_t kRegComputePgmRsrc1 = 0xB848u;
        constexpr uint32_t kRegComputeResourceLimits = 0xB854u;
        constexpr uint32_t kRegComputePgmRsrc3 = 0xB8A0u;
        constexpr uint32_t kRegComputeUserData0 = 0xB900u;

        // COMPUTE_DISPATCH_INITIATOR (0xB800) bits on GFX10.3
        constexpr uint32_t kDispatchComputeShaderEn = 1u << 0;
        constexpr uint32_t kDispatchForceStartAt000 = 1u << 2;
        constexpr uint32_t kDispatchOrderMode = 1u << 6;
        constexpr uint32_t kDispatchCsW32En = 1u << 15;

        // PKT3_EVENT_WRITE payload for CS_PARTIAL_FLUSH
        constexpr uint32_t kEventCsPartialFlush = (4u << 8) | 7u;

        // GFX10 GCR_CNTL bits for PKT3_ACQUIRE_MEM
        constexpr uint32_t kGcrGliInvAll = 1u << 0;
        constexpr uint32_t kGcrGlmWb = 1u << 4;
        constexpr uint32_t kGcrGlmInv = 1u << 5;
        constexpr uint32_t kGcrGlkWb = 1u << 6;
        constexpr uint32_t kGcrGlkInv = 1u << 7;
        constexpr uint32_t kGcrGlvInv = 1u << 8;
        constexpr uint32_t kGcrGl1Inv = 1u << 9;
        constexpr uint32_t kGcrGl2Inv = 1u << 14;
        constexpr uint32_t kGcrGl2Wb = 1u << 15;

        // Safe GFX10.3 instruction encodings for shader tail padding
        constexpr uint32_t kGfx10SEndpgm = 0xBF810000u;
        constexpr uint32_t kGfx10SNop0 = 0xBF800000u;

        constexpr uint64_t alignUp(uint64_t value, uint64_t alignment) noexcept
        {
            return (value + alignment - 1u) & ~(alignment - 1u);
        }

        constexpr uint32_t pkt3(uint32_t opcode, uint32_t count, bool compute_shader_type) noexcept
        {
            return (3u << 30) | ((count & 0x3FFFu) << 16) | ((opcode & 0xFFu) << 8) |
                   (compute_shader_type ? (1u << 1) : 0u);
        }

        void setError(std::string* error, const std::string& msg)
        {
            if (error != nullptr)
            {
                *error = msg;
            }
        }

        std::string formatErrno(const char* prefix, int rc)
        {
            const int err = (rc < 0) ? -rc : rc;
            std::ostringstream oss;
            oss << prefix << " (err=" << rc << ": " << std::strerror(err) << ")";
            return oss.str();
        }

        std::optional<std::string> discoverAmdRenderNode(std::string* error)
        {
            namespace fs = std::filesystem;
            const fs::path drm_class("/sys/class/drm");
            std::error_code ec;
            if (!fs::exists(drm_class, ec))
            {
                setError(error, "/sys/class/drm does not exist");
                return std::nullopt;
            }

            std::vector<std::string> candidates;
            for (const auto& entry : fs::directory_iterator(drm_class, ec))
            {
                const std::string name = entry.path().filename().string();
                if (name.rfind("renderD", 0) == 0)
                {
                    candidates.push_back(name);
                }
            }
            std::sort(candidates.begin(), candidates.end());

            for (const std::string& name : candidates)
            {
                const fs::path vendor_path = drm_class / name / "device" / "vendor";
                std::ifstream vf(vendor_path);
                if (!vf.is_open())
                {
                    continue;
                }
                std::string vendor_str;
                vf >> vendor_str;
                try
                {
                    const unsigned long vendor_id = std::stoul(vendor_str, nullptr, 0);
                    if (vendor_id == kAmdPciVendorId)
                    {
                        return std::string("/dev/dri/") + name;
                    }
                }
                catch (...)
                {
                    continue;
                }
            }

            setError(error, "No AMD GPU (PCI vendor 0x1002) render node found under /sys/class/drm");
            return std::nullopt;
        }

        // RAII GTT buffer object with GPU VA mapping and coherent CPU mapping.
        class GpuBo
        {
          public:
            GpuBo() = default;
            ~GpuBo()
            {
                reset();
            }

            GpuBo(const GpuBo&) = delete;
            GpuBo& operator=(const GpuBo&) = delete;

            bool allocate(amdgpu_device_handle dev, uint64_t min_bytes, std::string* error)
            {
                reset();
                size_ = alignUp(std::max<uint64_t>(min_bytes, 4096u), 4096u);

                amdgpu_bo_alloc_request req{};
                req.alloc_size = size_;
                req.phys_alignment = 4096u;
                req.preferred_heap = AMDGPU_GEM_DOMAIN_GTT;
                // Deliberately omit AMDGPU_GEM_CREATE_CPU_GTT_USWC so CPU reads/writes are cached & coherent.
                req.flags = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED;

                int rc = amdgpu_bo_alloc(dev, &req, &bo_);
                if (rc != 0)
                {
                    setError(error, formatErrno("amdgpu_bo_alloc failed", rc));
                    reset();
                    return false;
                }

                rc = amdgpu_va_range_alloc(dev, amdgpu_gpu_va_range_general, size_, 4096u, 0u, &gpu_va_, &va_handle_,
                                           0u);
                if (rc != 0)
                {
                    setError(error, formatErrno("amdgpu_va_range_alloc failed", rc));
                    reset();
                    return false;
                }

                constexpr uint64_t kMapFlags =
                    AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_PAGE_EXECUTABLE;
                rc = amdgpu_bo_va_op(bo_, 0u, size_, gpu_va_, kMapFlags, AMDGPU_VA_OP_MAP);
                if (rc != 0)
                {
                    setError(error, formatErrno("amdgpu_bo_va_op(MAP) failed", rc));
                    reset();
                    return false;
                }
                va_mapped_ = true;

                rc = amdgpu_bo_cpu_map(bo_, &cpu_ptr_);
                if (rc != 0)
                {
                    setError(error, formatErrno("amdgpu_bo_cpu_map failed", rc));
                    reset();
                    return false;
                }

                return true;
            }

            void reset() noexcept
            {
                if (cpu_ptr_ != nullptr && bo_ != nullptr)
                {
                    amdgpu_bo_cpu_unmap(bo_);
                    cpu_ptr_ = nullptr;
                }
                if (va_mapped_ && bo_ != nullptr)
                {
                    amdgpu_bo_va_op(bo_, 0u, size_, gpu_va_, 0u, AMDGPU_VA_OP_UNMAP);
                    va_mapped_ = false;
                }
                if (va_handle_ != nullptr)
                {
                    amdgpu_va_range_free(va_handle_);
                    va_handle_ = nullptr;
                }
                if (bo_ != nullptr)
                {
                    amdgpu_bo_free(bo_);
                    bo_ = nullptr;
                }
                gpu_va_ = 0;
                size_ = 0;
            }

            amdgpu_bo_handle handle() const noexcept
            {
                return bo_;
            }

            uint64_t gpuVa() const noexcept
            {
                return gpu_va_;
            }

            void* cpuPtr() const noexcept
            {
                return cpu_ptr_;
            }

            uint64_t size() const noexcept
            {
                return size_;
            }

          private:
            amdgpu_bo_handle bo_{nullptr};
            amdgpu_va_handle va_handle_{nullptr};
            uint64_t gpu_va_{0};
            uint64_t size_{0};
            void* cpu_ptr_{nullptr};
            bool va_mapped_{false};
        };

        struct BoListGuard
        {
            amdgpu_bo_list_handle handle{nullptr};

            ~BoListGuard()
            {
                if (handle != nullptr)
                {
                    amdgpu_bo_list_destroy(handle);
                }
            }
        };
    } // namespace

    AmdgpuComputeDevice::~AmdgpuComputeDevice()
    {
        close();
    }

    AmdgpuComputeDevice::AmdgpuComputeDevice(AmdgpuComputeDevice&& other) noexcept
        : fd_(std::exchange(other.fd_, -1)),
          dev_(std::exchange(other.dev_, nullptr)),
          ctx_(std::exchange(other.ctx_, nullptr)),
          info_(std::move(other.info_))
    {
    }

    AmdgpuComputeDevice& AmdgpuComputeDevice::operator=(AmdgpuComputeDevice&& other) noexcept
    {
        if (this != &other)
        {
            close();
            fd_ = std::exchange(other.fd_, -1);
            dev_ = std::exchange(other.dev_, nullptr);
            ctx_ = std::exchange(other.ctx_, nullptr);
            info_ = std::move(other.info_);
        }
        return *this;
    }

    void AmdgpuComputeDevice::close() noexcept
    {
        if (ctx_ != nullptr)
        {
            amdgpu_cs_ctx_free(ctx_);
            ctx_ = nullptr;
        }
        if (dev_ != nullptr)
        {
            amdgpu_device_deinitialize(dev_);
            dev_ = nullptr;
        }
        if (fd_ >= 0)
        {
            ::close(fd_);
            fd_ = -1;
        }
    }

    std::optional<AmdgpuComputeDevice> AmdgpuComputeDevice::openFirstAmdGpu(std::string* error)
    {
        auto node = discoverAmdRenderNode(error);
        if (!node.has_value())
        {
            return std::nullopt;
        }
        return open(*node, error);
    }

    std::optional<AmdgpuComputeDevice> AmdgpuComputeDevice::open(const std::string& render_node, std::string* error)
    {
        AmdgpuComputeDevice instance;
        instance.info_.render_node_path = render_node;

        instance.fd_ = ::open(render_node.c_str(), O_RDWR | O_CLOEXEC);
        if (instance.fd_ < 0)
        {
            setError(error, formatErrno(("Failed to open " + render_node).c_str(), errno));
            return std::nullopt;
        }

        uint32_t major_ver = 0;
        uint32_t minor_ver = 0;
        int rc = amdgpu_device_initialize(instance.fd_, &major_ver, &minor_ver, &instance.dev_);
        if (rc != 0)
        {
            setError(error, formatErrno("amdgpu_device_initialize failed", rc));
            return std::nullopt;
        }

        amdgpu_gpu_info gpu_info{};
        if (amdgpu_query_gpu_info(instance.dev_, &gpu_info) == 0)
        {
            instance.info_.device_id = gpu_info.asic_id;
            instance.info_.family = gpu_info.family_id;
            instance.info_.chip_rev = gpu_info.chip_rev;
            instance.info_.external_rev = gpu_info.chip_external_rev;
            instance.info_.cu_active_number = gpu_info.cu_active_number;
        }

        drm_amdgpu_info_device dev_info{};
        if (amdgpu_query_info(instance.dev_, AMDGPU_INFO_DEV_INFO, sizeof(dev_info), &dev_info) == 0)
        {
            instance.info_.device_id = dev_info.device_id;
            instance.info_.family = dev_info.family;
            instance.info_.chip_rev = dev_info.chip_rev;
            instance.info_.external_rev = dev_info.external_rev;
            instance.info_.cu_active_number = dev_info.cu_active_number;
            if (dev_info.wave_front_size != 0)
            {
                instance.info_.wave_front_size = dev_info.wave_front_size;
            }
        }

        if (const char* name = amdgpu_get_marketing_name(instance.dev_); name != nullptr)
        {
            instance.info_.marketing_name = name;
        }
        else
        {
            instance.info_.marketing_name = "AMD GPU";
        }

        drm_amdgpu_info_hw_ip compute_ip{};
        rc = amdgpu_query_hw_ip_info(instance.dev_, AMDGPU_HW_IP_COMPUTE, 0u, &compute_ip);
        if (rc != 0)
        {
            setError(error, formatErrno("amdgpu_query_hw_ip_info(COMPUTE) failed", rc));
            return std::nullopt;
        }
        instance.info_.compute_ip_major = compute_ip.hw_ip_version_major;
        instance.info_.compute_ip_minor = compute_ip.hw_ip_version_minor;
        instance.info_.available_compute_rings = compute_ip.available_rings;

        if (compute_ip.available_rings == 0u)
        {
            setError(error, "No AMDGPU_HW_IP_COMPUTE rings available on device");
            return std::nullopt;
        }

        rc = amdgpu_cs_ctx_create(instance.dev_, &instance.ctx_);
        if (rc != 0)
        {
            setError(error, formatErrno("amdgpu_cs_ctx_create failed", rc));
            return std::nullopt;
        }

        return instance;
    }

    bool AmdgpuComputeDevice::dispatchCompute(const ComputeDispatchParams& params,
                                                 std::vector<uint32_t>& output_dwords,
                                                 std::string* error)
    {
        if (dev_ == nullptr || ctx_ == nullptr)
        {
            setError(error, "amdgpu_compute_device is not initialized");
            return false;
        }
        if (params.code.empty())
        {
            setError(error, "Shader code is empty");
            return false;
        }
        if (params.workgroup_size[0] == 0 || params.workgroup_size[1] == 0 || params.workgroup_size[2] == 0)
        {
            setError(error, "Workgroup dimensions must be non-zero");
            return false;
        }
        if (params.grid_size[0] == 0 || params.grid_size[1] == 0 || params.grid_size[2] == 0)
        {
            setError(error, "Grid dimensions must be non-zero");
            return false;
        }

        // Allocate shader code BO (4KB-aligned => 256B-aligned) with safe prefetch tail.
        constexpr size_t kTailPadDwords = 64u;
        const uint64_t code_bytes = (params.code.size() + kTailPadDwords) * sizeof(uint32_t);
        const uint64_t in_bytes = std::max<uint64_t>(params.input_dwords.size() * sizeof(uint32_t), 256u);
        const uint64_t out_bytes = std::max<uint64_t>(params.output_dword_count * sizeof(uint32_t), 256u);

        GpuBo code_bo;
        GpuBo in_bo;
        GpuBo out_bo;
        GpuBo ib_bo;

        if (!code_bo.allocate(dev_, code_bytes, error) || !in_bo.allocate(dev_, in_bytes, error) ||
            !out_bo.allocate(dev_, out_bytes, error) || !ib_bo.allocate(dev_, 4096u, error))
        {
            return false;
        }

        // Upload GFX10.3 shader dwords + s_endpgm + s_nop prefetch guard.
        {
            auto* dst = static_cast<uint32_t*>(code_bo.cpuPtr());
            std::memcpy(dst, params.code.data(), params.code.size() * sizeof(uint32_t));
            dst[params.code.size()] = kGfx10SEndpgm;
            for (size_t i = 1; i < kTailPadDwords; ++i)
            {
                dst[params.code.size() + i] = kGfx10SNop0;
            }
        }

        // Upload input buffer (zero-padded).
        std::memset(in_bo.cpuPtr(), 0, static_cast<size_t>(in_bo.size()));
        if (!params.input_dwords.empty())
        {
            std::memcpy(in_bo.cpuPtr(), params.input_dwords.data(), params.input_dwords.size() * sizeof(uint32_t));
        }
        if (params.vsharp_input_dword != UINT32_MAX)
        {
            if (params.vsharp_input_dword + 4u > params.input_dwords.size())
            {
                setError(error, "the V# does not fit the input buffer");
                return false;
            }
            auto* words = static_cast<uint32_t*>(in_bo.cpuPtr()) + params.vsharp_input_dword;
            const uint64_t base = in_bo.gpuVa() + (words[0] | (uint64_t{words[1] & 0xFFFFu} << 32));
            words[0] = static_cast<uint32_t>(base);
            words[1] = (words[1] & ~0xFFFFu) | static_cast<uint32_t>((base >> 32) & 0xFFFFu);
        }

        // Zero-initialize output buffer to match Vulkan host buffer initialization.
        std::memset(out_bo.cpuPtr(), 0, static_cast<size_t>(out_bo.size()));

        // Build GFX10.3 Compute PM4 Type 3 Indirect Buffer.
        std::vector<uint32_t> ib;
        ib.reserve(128);

        auto emit_set_sh_reg = [&](uint32_t reg_byte_addr, std::initializer_list<uint32_t> values) {
            ib.push_back(pkt3(kPkt3SetShReg, static_cast<uint32_t>(values.size()), true));
            ib.push_back((reg_byte_addr - kShRegBase) >> 2);
            for (uint32_t value : values)
            {
                ib.push_back(value);
            }
        };

        auto emit_acquire_mem = [&](uint32_t gcr_cntl) {
            ib.push_back(pkt3(kPkt3AcquireMem, 6u, false));
            ib.push_back(0u);          // CP_COHER_CNTL (unused on GFX10; GCR_CNTL is dw6)
            ib.push_back(0xFFFFFFFFu); // CP_COHER_SIZE
            ib.push_back(0x00FFFFFFu); // CP_COHER_SIZE_HI
            ib.push_back(0u);          // CP_COHER_BASE
            ib.push_back(0u);          // CP_COHER_BASE_HI
            ib.push_back(0x0000000Au); // POLL_INTERVAL
            ib.push_back(gcr_cntl);    // GCR_CNTL
        };

        auto emit_cs_partial_flush = [&]() {
            ib.push_back(pkt3(kPkt3EventWrite, 0u, false));
            ib.push_back(kEventCsPartialFlush);
        };

        // Pre-dispatch: invalidate I$/K$/V$/GL1/GL2 so the GPU sees freshly uploaded shader & input BOs.
        emit_acquire_mem(kGcrGliInvAll | kGcrGlmInv | kGcrGlkInv | kGcrGlvInv | kGcrGl1Inv | kGcrGl2Inv);

        // COMPUTE_PGM_LO / COMPUTE_PGM_HI (256-byte aligned shader VA >> 8).
        const uint64_t code_va = code_bo.gpuVa();
        emit_set_sh_reg(kRegComputePgmLo,
                        {static_cast<uint32_t>(code_va >> 8), static_cast<uint32_t>(code_va >> 40)});

        // COMPUTE_PGM_RSRC1 & COMPUTE_PGM_RSRC2.
        const uint32_t vgpr_alloc = std::clamp<uint32_t>(params.vgpr_count, 32u, 256u);
        const uint32_t vgpr_gran =
            params.wave32 ? (((vgpr_alloc + 7u) / 8u) - 1u) : (((vgpr_alloc + 3u) / 4u) - 1u);

        const uint32_t rsrc1 = (vgpr_gran & 0x3Fu) | // VGPRS [5:0]
                               (0u << 6) |           // SGPRS [9:6] (fixed allocation on GFX10)
                               (0xC0u << 12) |       // FLOAT_MODE [19:12] (IEEE RTE, fp16/64 denorm preserve)
                               (1u << 21) |          // DX10_CLAMP
                               (params.ieee_mode ? (1u << 23) : 0u) | // IEEE_MODE
                               (1u << 29) |          // WGP_MODE (GFX10+)
                               (1u << 30) |          // MEM_ORDERED (GFX10+)
                               (1u << 31);           // FWD_PROGRESS (GFX10+)

        const uint32_t tidig_comp_cnt =
            (params.workgroup_size[2] > 1u) ? 2u : ((params.workgroup_size[1] > 1u) ? 1u : 0u);
        const uint32_t user_sgprs = std::clamp<uint32_t>(params.user_sgprs, 1u, 16u);
        // On GFX10 (RDNA2), COMPUTE_PGM_RSRC2.LDS_SIZE [23:15] is in 128-dword (512-byte) blocks.
        const uint32_t lds_blocks =
            (params.lds_bytes > 0u) ? std::min<uint32_t>((params.lds_bytes + 511u) / 512u, 0x1FFu) : 0u;
        const uint32_t rsrc2 = (0u << 0) |                           // SCRATCH_EN = 0
                               ((user_sgprs & 0x1Fu) << 1) |         // USER_SGPR [5:1]
                               (params.tgid_x_en ? (1u << 7) : 0u) | // TGID_X_EN [7]
                               ((tidig_comp_cnt & 0x3u) << 11) |     // TIDIG_COMP_CNT [12:11]
                               ((lds_blocks & 0x1FFu) << 15);        // LDS_SIZE [23:15] (512-byte blocks)

        emit_set_sh_reg(kRegComputePgmRsrc1, {rsrc1, rsrc2});

        // COMPUTE_PGM_RSRC3 (0xB8A0): SHARED_VGPR_CNT=0, INST_PREF_SIZE=0.
        emit_set_sh_reg(kRegComputePgmRsrc3, {0u});

        // COMPUTE_RESOURCE_LIMITS (0xB854), STATIC_THREAD_MGMT_SE0/SE1 (0xB858/0xB85C),
        // COMPUTE_TMPRING_SIZE (0xB860), STATIC_THREAD_MGMT_SE2/SE3 (0xB864/0xB868).
        emit_set_sh_reg(kRegComputeResourceLimits, {0u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0xFFFFFFFFu, 0xFFFFFFFFu});

        // COMPUTE_START_X/Y/Z (0xB810..0xB818) & COMPUTE_NUM_THREAD_X/Y/Z (0xB81C..0xB824, 1-based on GFX10).
        emit_set_sh_reg(kRegComputeStartX,
                        {0u, 0u, 0u, params.workgroup_size[0], params.workgroup_size[1], params.workgroup_size[2]});

        // COMPUTE_USER_DATA_0..7 (0xB900..0xB91C):
        //   s[0:1] = input VA, s[2:3] = output VA, s[4..7] = params[0..3].
        const uint64_t in_va = in_bo.gpuVa();
        const uint64_t out_va = out_bo.gpuVa();
        emit_set_sh_reg(kRegComputeUserData0,
                        {static_cast<uint32_t>(in_va & 0xFFFFFFFFu),
                         static_cast<uint32_t>(in_va >> 32),
                         static_cast<uint32_t>(out_va & 0xFFFFFFFFu),
                         static_cast<uint32_t>(out_va >> 32),
                         params.params[0],
                         params.params[1],
                         params.params[2],
                         params.params[3]});

        // PKT3_DISPATCH_DIRECT (dim_x, dim_y, dim_z, dispatch_initiator).
        const uint32_t initiator = kDispatchComputeShaderEn | kDispatchForceStartAt000 | kDispatchOrderMode |
                                   (params.wave32 ? kDispatchCsW32En : 0u);
        ib.push_back(pkt3(kPkt3DispatchDirect, 3u, true));
        ib.push_back(params.grid_size[0]);
        ib.push_back(params.grid_size[1]);
        ib.push_back(params.grid_size[2]);
        ib.push_back(initiator);

        // Post-dispatch: wait for all compute waves to retire, then writeback/invalidate GL2 for CPU visibility.
        emit_cs_partial_flush();
        emit_acquire_mem(kGcrGlmWb | kGcrGlmInv | kGcrGlkWb | kGcrGlkInv | kGcrGlvInv | kGcrGl1Inv | kGcrGl2Inv |
                         kGcrGl2Wb);

        // Pad IB length to a multiple of 8 dwords using GFX10 single-dword NOP packets.
        while ((ib.size() & 7u) != 0u)
        {
            ib.push_back(kPkt3NopPad);
        }

        if (ib.size() * sizeof(uint32_t) > ib_bo.size())
        {
            setError(error, "Generated PM4 IB exceeds IB buffer capacity");
            return false;
        }
        std::memcpy(ib_bo.cpuPtr(), ib.data(), ib.size() * sizeof(uint32_t));

        // Create BO residency list for this submission.
        amdgpu_bo_handle bo_handles[4] = {ib_bo.handle(), code_bo.handle(), in_bo.handle(), out_bo.handle()};
        BoListGuard bo_list;
        int rc = amdgpu_bo_list_create(dev_, 4u, bo_handles, nullptr, &bo_list.handle);
        if (rc != 0)
        {
            setError(error, formatErrno("amdgpu_bo_list_create failed", rc));
            return false;
        }

        // Select first available compute ring.
        uint32_t compute_ring = 0;
        for (uint32_t r = 0; r < 32; ++r)
        {
            if ((info_.available_compute_rings & (1u << r)) != 0u)
            {
                compute_ring = r;
                break;
            }
        }

        amdgpu_cs_ib_info ib_info{};
        ib_info.flags = 0u;
        ib_info.ib_mc_address = ib_bo.gpuVa();
        ib_info.size = static_cast<uint32_t>(ib.size()); // in dwords

        amdgpu_cs_request cs_req{};
        cs_req.ip_type = AMDGPU_HW_IP_COMPUTE;
        cs_req.ip_instance = 0u;
        cs_req.ring = compute_ring;
        cs_req.resources = bo_list.handle;
        cs_req.number_of_ibs = 1u;
        cs_req.ibs = &ib_info;

        rc = amdgpu_cs_submit(ctx_, 0u, &cs_req, 1u);
        if (rc != 0)
        {
            setError(error, formatErrno("amdgpu_cs_submit(COMPUTE) failed", rc));
            return false;
        }

        amdgpu_cs_fence fence{};
        fence.context = ctx_;
        fence.ip_type = AMDGPU_HW_IP_COMPUTE;
        fence.ip_instance = 0u;
        fence.ring = compute_ring;
        fence.fence = cs_req.seq_no;

        uint32_t expired = 0u;
        rc = amdgpu_cs_query_fence_status(&fence, params.timeout_ns, 0u, &expired);
        if (rc != 0)
        {
            setError(error, formatErrno("amdgpu_cs_query_fence_status failed", rc));
            return false;
        }
        if (expired == 0u)
        {
            uint32_t reset_state = 0;
            uint32_t hangs = 0;
            amdgpu_cs_query_reset_state(ctx_, &reset_state, &hangs);
            std::ostringstream oss;
            oss << "Compute dispatch timed out after " << params.timeout_ns << " ns (reset_state=" << reset_state
                << ", hangs=" << hangs << ")";
            setError(error, oss.str());
            return false;
        }

        output_dwords.resize(params.output_dword_count);
        if (params.output_dword_count > 0)
        {
            std::memcpy(output_dwords.data(), out_bo.cpuPtr(), params.output_dword_count * sizeof(uint32_t));
        }

        return true;
    }
} // namespace ame::rdna2_oracle
