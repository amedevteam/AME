// global_atomic_fmin/fmax (and _x2) under contention: 4096 waves hit the same few addresses with signed zeros,
// denormals, infinities, quiet NaNs with payloads and ordinary values, through the device's native float atomics
// (where it has them) and through the compare-exchange lowering. The final values are compared with a CPU model of
// the RDNA2 operation (the oracle-verified one), and every pre-op value returned must be one the address held. The
// atomic forms follow XboxBvhBuilder's bounds reduction: per-lane, one lane per wave (s_ff1 / v_cmpx), and after a
// DPP shuffle so that the program runs wave-emulated. Skips (77) without Vulkan.

#include "shader/compiler.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace
{
    using namespace ame;

    constexpr int kSkip = 77;
    constexpr size_t kBlock = 64 * 1024;
    constexpr uint32_t kGroups = 4096;
    constexpr uint32_t kInputs = 256; // lane g uses input g & 255
    constexpr uint32_t kReturnsDword = 0x1000 / 4;
    constexpr uint32_t kReturns = 1024;

    struct AlignedFree
    {
        void operator()(void* p) const noexcept { std::free(p); }
    };

    // s[0:1] source VA (256 f32, then 256 f64 at +1024), s[2:3] destination VA, s4 TGID. With g = tgid * 32 + lane:
    // dst+0 fmin / +4 fmax of src32[g], +8 fmin_x2 / +16 fmax_x2 of src64[g], +24 fmax glc returning into
    // dst[0x400 + (g & 1023)], +32 / +36 fmin / fmax by the first active lane only, and (wave program) +40 / +44 of
    // the value DPP row_shr:1 bound_ctrl reads (0 in the first lane of each row).
    const std::vector<uint32_t> kHead = {
        0x8F058504u,              // s_lshl_b32 s5, s4, 5
        0x4A020005u,              // v_add_nc_u32 v1, s5, v0
        0x360202FFu, 0x000000FFu, // v_and_b32 v1, 0xff, v1
        0x34040282u,              // v_lshlrev_b32 v2, 2, v1
        0x34060283u,              // v_lshlrev_b32 v3, 3, v1
        0xDC308000u, 0x04000002u, // global_load_dword v4, v2, s[0:1]
        0xDC348400u, 0x05000003u, // global_load_dwordx2 v[5:6], v3, s[0:1] offset:1024
        0x7E1A0202u,              // v_mov_b32 v13, s2
        0x7E1C0203u,              // v_mov_b32 v14, s3
        0xBF8C3F70u,              // s_waitcnt vmcnt(0)
        0xDCFC8000u, 0x007D040Du, // global_atomic_fmin v[13:14], v4, off
        0xDD008004u, 0x007D040Du, // global_atomic_fmax v[13:14], v4, off offset:4
        0xDD7C8008u, 0x007D050Du, // global_atomic_fmin_x2 v[13:14], v[5:6], off offset:8
        0xDD808010u, 0x007D050Du, // global_atomic_fmax_x2 v[13:14], v[5:6], off offset:16
        0xDD018018u, 0x087D040Du, // global_atomic_fmax v8, v[13:14], v4, off offset:24 glc
        0x4A140005u,              // v_add_nc_u32 v10, s5, v0
        0x361414FFu, 0x000003FFu, // v_and_b32 v10, 0x3ff, v10
        0x34141482u,              // v_lshlrev_b32 v10, 2, v10
        0x4A1414FFu, 0x00001000u, // v_add_nc_u32 v10, 0x1000, v10
        0xD765000Bu, 0x020100C1u, // v_mbcnt_lo_u32_b32 v11, -1, 0
        0xBE86137Eu,              // s_ff1_i32_b32 s6, exec_lo
        0xBE87037Eu,              // s_mov_b32 s7, exec_lo
        0x7D241606u,              // v_cmpx_eq_i32 s6, v11
        0xDCFC8020u, 0x007D040Du, // global_atomic_fmin v[13:14], v4, off offset:32
        0xDD008024u, 0x007D040Du, // global_atomic_fmax v[13:14], v4, off offset:36
        0xBEFE0307u,              // s_mov_b32 exec_lo, s7
    };
    const std::vector<uint32_t> kDpp = {
        0x7E1802FAu, 0xFF091104u, // v_mov_b32_dpp v12, v4 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
        0xDCFC8028u, 0x007D0C0Du, // global_atomic_fmin v[13:14], v12, off offset:40
        0xDD00802Cu, 0x007D0C0Du, // global_atomic_fmax v[13:14], v12, off offset:44
    };
    const std::vector<uint32_t> kTail = {
        0xBF8C3F70u,              // s_waitcnt vmcnt(0)
        0xDC708000u, 0x0002080Au, // global_store_dword v10, v8, s[2:3]
        0xBF810000u,              // s_endpgm
    };

    // The Radeon's float min/max on raw bits (tests/test_rdna2_oracle.cpp): IEEE minNum/maxNum with -0 < +0 on
    // flushed f32 operands, a signalling NaN wins quieted, two quiet NaNs give DATA.
    template <typename T>
    struct Ref
    {
        static constexpr bool wide = sizeof(T) == 8;
        static constexpr T sign = T{1} << (sizeof(T) * 8 - 1);
        static constexpr T abs_mask = sign - 1;
        static constexpr T inf = wide ? T(0x7FF0000000000000ull) : T(0x7F800000u);
        static constexpr T quiet = wide ? T(0x0008000000000000ull) : T(0x00400000u);
        static constexpr T min_normal = wide ? T(0x0010000000000000ull) : T(0x00800000u);

        static bool nan(T x) { return (x & abs_mask) > inf; }
        static bool snan(T x) { return nan(x) && (x & quiet) == 0; }
        static T flush(T x) { return (!wide && (x & abs_mask) < min_normal) ? (x & sign) : x; }
        static T key(T x) { return (x & sign) ? T(~x) : T(x | sign); }

        static T minmax(bool is_min, T mem, T data)
        {
            if (snan(data)) return data | quiet;
            if (snan(mem)) return mem | quiet;
            if (nan(data) && nan(mem)) return data;
            const T m = flush(mem);
            const T d = flush(data);
            if (nan(data)) return m;
            if (nan(mem)) return d;
            return (is_min ? key(d) < key(m) : key(d) > key(m)) ? d : m;
        }
    };
    using R32 = Ref<uint32_t>;
    using R64 = Ref<uint64_t>;

    struct Round
    {
        const char* name;
        std::vector<uint32_t> in32;
        std::vector<uint64_t> in64;
        uint32_t init_min32, init_max32;
        uint64_t init_min64, init_max64;
    };

    uint32_t f32(float f) { return std::bit_cast<uint32_t>(f); }
    uint64_t f64(double d) { return std::bit_cast<uint64_t>(d); }

    // Inputs that keep the result independent of the order the lanes land in: no signalling NaN data (it would
    // leave a quiet NaN that the next lane replaces).
    std::vector<Round> makeRounds()
    {
        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> uf(-1000.0f, 1000.0f);
        auto special32 = [&](uint32_t k) -> uint32_t {
            switch (k % 12u)
            {
            case 0: return 0x00000000u;              // +0
            case 1: return 0x80000000u;              // -0
            case 2: return 0x00000001u + (rng() & 0x7FFFFu); // +denormal
            case 3: return 0x80000001u + (rng() & 0x7FFFFu); // -denormal
            case 4: return 0x7F800000u;              // +inf
            case 5: return 0xFF800000u;              // -inf
            case 6: return 0x7FC00000u | (rng() & 0x3FFFFFu); // +qNaN, payload
            case 7: return 0xFFC00000u | (rng() & 0x3FFFFFu); // -qNaN, payload
            case 8: return 0x7F7FFFFFu;              // FLT_MAX
            case 9: return 0x00800000u;              // smallest normal
            default: return f32(uf(rng));
            }
        };
        auto special64 = [&](uint32_t k) -> uint64_t {
            switch (k % 12u)
            {
            case 0: return 0ull;
            case 1: return 0x8000000000000000ull;
            case 2: return 1ull + (rng() & 0xFFFFFu);
            case 3: return 0x8000000000000001ull + (rng() & 0xFFFFFu);
            case 4: return 0x7FF0000000000000ull;
            case 5: return 0xFFF0000000000000ull;
            case 6: return 0x7FF8000000000000ull | rng();
            case 7: return 0xFFF8000000000000ull | rng();
            case 8: return 0x7FEFFFFFFFFFFFFFull;
            case 9: return 0x0010000000000000ull;
            default: return f64(static_cast<double>(uf(rng)) * 1e-300);
            }
        };
        std::vector<Round> rounds;
        auto add = [&](const char* name, auto gen32, auto gen64, uint32_t imin32, uint32_t imax32, uint64_t imin64,
                       uint64_t imax64) {
            Round r{name, {}, {}, imin32, imax32, imin64, imax64};
            for (uint32_t k = 0; k < kInputs; ++k)
            {
                r.in32.push_back(gen32(k));
                r.in64.push_back(gen64(k));
            }
            rounds.push_back(std::move(r));
        };
        const uint32_t pinf = 0x7F800000u, ninf = 0xFF800000u;
        const uint64_t pinf64 = 0x7FF0000000000000ull, ninf64 = 0xFFF0000000000000ull;
        add("ordinary", [&](uint32_t) { return f32(uf(rng)); }, [&](uint32_t) { return f64(uf(rng)); }, pinf, ninf,
            pinf64, ninf64);
        add("mixed specials", special32, special64, pinf, ninf, pinf64, ninf64);
        add("zeros, denormals, quiet NaNs",
            [&](uint32_t k) { return special32(std::array<uint32_t, 6>{0, 1, 2, 3, 6, 7}[k % 6u]); },
            [&](uint32_t k) { return special64(std::array<uint32_t, 6>{0, 1, 2, 3, 6, 7}[k % 6u]); }, pinf, ninf,
            pinf64, ninf64);
        add("zeros against signed-zero memory", [&](uint32_t k) { return special32(k & 1u); },
            [&](uint32_t k) { return special64(k & 1u); }, 0x00000000u, 0x80000000u, 0ull, 0x8000000000000000ull);
        add("quiet NaNs only", [&](uint32_t k) { return special32(6u + (k & 1u)); },
            [&](uint32_t k) { return special64(6u + (k & 1u)); }, 0x3F800000u, 0xBF800000u, f64(1.0), f64(-1.0));
        // Every lane improves on the one before it (in dispatch order): the most exchanges.
        add("monotone", [&](uint32_t k) { return f32(static_cast<float>(k) - 128.0f); },
            [&](uint32_t k) { return f64(static_cast<double>(k) - 128.0); }, pinf, ninf, pinf64, ninf64);
        add("quiet NaN memory", special32, special64, 0x7FC00001u, 0xFFC00002u, 0x7FF8000000000001ull,
            0xFFF8000000000002ull);
        add("signalling NaN memory", special32, special64, 0x7F800001u, 0xFF800002u, 0x7FF0000000000001ull,
            0xFFF0000000000002ull);
        add("denormal memory", special32, special64, 0x00000005u, 0x80000005u, 5ull, 0x8000000000000005ull);
        return rounds;
    }

    template <typename RefT, typename T>
    T fold(bool is_min, T init, const std::vector<T>& data, bool reverse)
    {
        T m = init;
        for (size_t i = 0; i < data.size(); ++i)
        {
            m = RefT::minmax(is_min, m, data[reverse ? data.size() - 1 - i : i]);
        }
        return m;
    }

    struct Runner
    {
        xbox::d3d12::VkBackend& vk;
        std::unique_ptr<uint32_t[], AlignedFree> src{static_cast<uint32_t*>(std::aligned_alloc(kBlock, kBlock))};
        std::unique_ptr<uint32_t[], AlignedFree> dst{static_cast<uint32_t*>(std::aligned_alloc(kBlock, kBlock))};
        VkDescriptorSetLayout set_layout{VK_NULL_HANDLE};
        VkPipelineLayout layout{VK_NULL_HANDLE};
        xbox::d3d12::VkDescriptorArena* arena{nullptr};

        ~Runner()
        {
            if (arena != nullptr)
            {
                vk.releaseArena(arena);
            }
            vkDestroyPipelineLayout(vk.device(), layout, nullptr);
            vkDestroyDescriptorSetLayout(vk.device(), set_layout, nullptr);
        }

        bool setup(std::string& err)
        {
            std::memset(src.get(), 0, kBlock);
            std::memset(dst.get(), 0, kBlock);
            if (!vk.resolve(reinterpret_cast<uint64_t>(src.get()), kBlock) ||
                !vk.resolve(reinterpret_cast<uint64_t>(dst.get()), kBlock))
            {
                err = "cannot import host memory";
                return false;
            }
            VkDeviceSize table_bytes = 0;
            const auto table = vk.addressTable(&table_bytes);
            if (!table)
            {
                err = "no address table";
                return false;
            }
            VkDevice dev = vk.device();
            VkDescriptorSetLayoutBinding binding{};
            binding.binding = 0;
            binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binding.descriptorCount = 1;
            binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            VkDescriptorSetLayoutCreateInfo sl{};
            sl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            sl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
            sl.bindingCount = 1;
            sl.pBindings = &binding;
            vkCreateDescriptorSetLayout(dev, &sl, nullptr, &set_layout);
            const VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, shader::kComputePushDwords * 4u};
            VkPipelineLayoutCreateInfo pl{};
            pl.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pl.setLayoutCount = 1;
            pl.pSetLayouts = &set_layout;
            pl.pushConstantRangeCount = 1;
            pl.pPushConstantRanges = &pc;
            vkCreatePipelineLayout(dev, &pl, nullptr, &layout);

            VkDeviceSize set_size = 0;
            VkDeviceSize binding_offset = 0;
            vk.vkGetDescriptorSetLayoutSizeEXT(dev, set_layout, &set_size);
            vk.vkGetDescriptorSetLayoutBindingOffsetEXT(dev, set_layout, 0, &binding_offset);
            arena = vk.acquireArena(set_size);
            if (arena == nullptr)
            {
                err = "no descriptor arena";
                return false;
            }
            VkDescriptorAddressInfoEXT addr{};
            addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
            addr.address = table->address;
            addr.range = table_bytes;
            VkDescriptorGetInfoEXT gi{};
            gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
            gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            gi.data.pStorageBuffer = &addr;
            vk.vkGetDescriptorEXT(dev, &gi, vk.descriptorSizes().storage_buffer, arena->mapped + binding_offset);
            return true;
        }

        // Returns the dispatch time in ms, or a negative value on failure.
        double dispatch(VkShaderEXT shader, std::string& err)
        {
            auto& queue = vk.universalQueue();
            const auto t0 = std::chrono::steady_clock::now();
            {
                std::lock_guard lock(queue.submit_mutex);
                VkCommandBuffer cb = vk.beginCommands(queue);
                VkDescriptorBufferBindingInfoEXT bind{};
                bind.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
                bind.address = arena->address;
                bind.usage =
                    VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT | VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
                vk.vkCmdBindDescriptorBuffersEXT(cb, 1, &bind);
                const uint32_t buffer_index = 0;
                const VkDeviceSize set_offset = 0;
                vk.vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &buffer_index,
                                                      &set_offset);
                std::array<uint32_t, shader::kComputePushDwords> push{};
                const uint64_t vas[2] = {reinterpret_cast<uint64_t>(src.get()), reinterpret_cast<uint64_t>(dst.get())};
                std::memcpy(push.data(), vas, sizeof(vas));
                push[shader::kComputeDispatchLimitOffsetDwords + 0] = UINT32_MAX;
                push[shader::kComputeDispatchLimitOffsetDwords + 1] = UINT32_MAX;
                push[shader::kComputeDispatchLimitOffsetDwords + 2] = UINT32_MAX;
                vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push.data());
                const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
                vk.vkCmdBindShadersEXT(cb, 1, &stage, &shader);
                vkCmdDispatch(cb, kGroups, 1, 1);
                VkMemoryBarrier barrier{};
                barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                                     &barrier, 0, nullptr, 0, nullptr);
                vkEndCommandBuffer(cb);
                vk.submit(queue, {&cb, 1}, {}, {}, {});
            }
            if (!vk.waitSubmitted(queue, 5'000'000'000ull))
            {
                err = "the dispatch did not complete in 5 s";
                return -1.0;
            }
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }

        // `label` names the path; returns the failures (-1: could not run).
        int run(const char* label, bool wave, bool native, std::string& err)
        {
            shader::NativeProgram program{};
            program.stage = shader::HwStage::cs;
            program.wave32 = true;
            program.threadgroup_size = {32, 1, 1};
            program.compute_pgm_rsrc2 = (4u << 1) | (1u << 7); // 4 user SGPRs, TGID_X_EN
            shader::RootLayoutEntry constants{};
            constants.root_type = shader::root_entry::constants;
            constants.user_sgprs = 4;
            program.root_layout = {constants};
            program.code = kHead;
            if (wave)
            {
                program.code.insert(program.code.end(), kDpp.begin(), kDpp.end());
            }
            program.code.insert(program.code.end(), kTail.begin(), kTail.end());
            shader::TargetFeatures features = vk.shaderFeatures();
            features.atomic_float32_min_max = native;
            features.atomic_float64_min_max = native;
            auto compiled = shader::compileXboxProgram(program, &err, features);
            if (!compiled)
            {
                return -1;
            }
            if (wave && compiled->per_thread)
            {
                err = "the DPP program runs per thread";
                return -1;
            }
            const bool per_thread = compiled->per_thread;
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup{};
            subgroup.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
            subgroup.requiredSubgroupSize = 32;
            VkShaderCreateInfoEXT si{};
            si.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
            si.pNext = &subgroup;
            si.flags = VK_SHADER_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
            si.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            si.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
            si.codeSize = compiled->words.size() * sizeof(uint32_t);
            si.pCode = compiled->words.data();
            si.pName = "main";
            si.setLayoutCount = 1;
            si.pSetLayouts = &set_layout;
            si.pushConstantRangeCount = 1;
            si.pPushConstantRanges = &pc_range;
            VkShaderEXT shader = VK_NULL_HANDLE;
            if (vk.createShader(si, compiled->dispatch_blocks, &shader) != VK_SUCCESS)
            {
                err = "vkCreateShadersEXT failed";
                return -1;
            }
            int failures = 0;
            double worst_ms = 0.0;
            for (const Round& r : makeRounds())
            {
                std::memcpy(src.get(), r.in32.data(), kInputs * 4u);
                std::memcpy(src.get() + kInputs, r.in64.data(), kInputs * 8u);
                std::memset(dst.get(), 0xCD, kBlock);
                dst[0] = r.init_min32;
                dst[1] = r.init_max32;
                std::memcpy(&dst[2], &r.init_min64, 8);
                std::memcpy(&dst[4], &r.init_max64, 8);
                dst[6] = r.init_max32;
                dst[8] = r.init_min32;
                dst[9] = r.init_max32;
                dst[10] = r.init_min32;
                dst[11] = r.init_max32;
                const double ms = dispatch(shader, err);
                if (ms < 0.0)
                {
                    vk.waitIdle();
                    vk.vkDestroyShaderEXT(vk.device(), shader, nullptr);
                    return -1;
                }
                worst_ms = std::max(worst_ms, ms);
                failures += check(label, r, wave, per_thread);
            }
            vk.vkDestroyShaderEXT(vk.device(), shader, nullptr);
            std::printf("  %s (%s): %s, slowest dispatch %.1f ms\n", label,
                        per_thread ? "per thread" : compiled->simt ? "lanes as invocations" : "wave-emulated",
                        failures ? "FAIL" : "ok", worst_ms);
            return failures;
        }

        // A per-thread program is a wave of one: every thread is its wave's first lane.
        int check(const char* label, const Round& r, bool wave, bool per_thread)
        {
            // The data each atomic sees across the dispatch, in dispatch order.
            std::vector<uint32_t> all32, first32, dpp32;
            std::vector<uint64_t> all64;
            for (uint32_t g = 0; g < kGroups * 32u; ++g)
            {
                all32.push_back(r.in32[g & 255u]);
                all64.push_back(r.in64[g & 255u]);
                if (per_thread || (g & 31u) == 0u)
                {
                    first32.push_back(r.in32[g & 255u]);
                }
                dpp32.push_back((g & 15u) == 0u ? 0u : r.in32[(g - 1u) & 255u]);
            }
            int failures = 0;
            auto expect32 = [&](const char* what, uint32_t dword, bool is_min, const std::vector<uint32_t>& data) {
                const uint32_t init = is_min ? r.init_min32 : r.init_max32;
                const uint32_t want = fold<R32>(is_min, init, data, false);
                if (want != fold<R32>(is_min, init, data, true))
                {
                    std::fprintf(stderr, "[FAIL] %s %s: order-dependent round\n", r.name, what);
                    ++failures;
                }
                if (dst[dword] != want)
                {
                    std::fprintf(stderr, "[FAIL] %s, %s, %s: 0x%08X, expected 0x%08X\n", label, r.name, what,
                                 dst[dword], want);
                    ++failures;
                }
                return want;
            };
            auto expect64 = [&](const char* what, uint32_t dword, bool is_min) {
                const uint64_t init = is_min ? r.init_min64 : r.init_max64;
                const uint64_t want = fold<R64>(is_min, init, all64, false);
                uint64_t got = 0;
                std::memcpy(&got, &dst[dword], 8);
                if (got != want || want != fold<R64>(is_min, init, all64, true))
                {
                    std::fprintf(stderr, "[FAIL] %s, %s, %s: 0x%016llX, expected 0x%016llX\n", label, r.name, what,
                                 static_cast<unsigned long long>(got), static_cast<unsigned long long>(want));
                    ++failures;
                }
            };
            expect32("fmin", 0, true, all32);
            expect32("fmax", 1, false, all32);
            expect64("fmin_x2", 2, true);
            expect64("fmax_x2", 4, false);
            const uint32_t final_max = expect32("fmax glc", 6, false, all32);
            expect32("fmin first lane", 8, true, first32);
            expect32("fmax first lane", 9, false, first32);
            if (wave)
            {
                expect32("fmin after DPP", 10, true, dpp32);
                expect32("fmax after DPP", 11, false, dpp32);
            }
            // Pre-op values: something the address held, never above the final maximum.
            int bad_returns = 0;
            for (uint32_t i = 0; i < kReturns; ++i)
            {
                const uint32_t old = dst[kReturnsDword + i];
                bool held = old == r.init_max32 || old == (r.init_max32 | (R32::snan(r.init_max32) ? R32::quiet : 0u));
                for (uint32_t k = 0; k < kInputs && !held; ++k)
                {
                    // Two quiet NaNs give DATA, so NaN data lands only while the address holds a NaN.
                    held = R32::nan(r.in32[k]) ? R32::nan(r.init_max32) && old == r.in32[k]
                                               : old == R32::flush(r.in32[k]);
                }
                if (held && !R32::nan(old) && !R32::nan(final_max) && R32::key(old) > R32::key(final_max))
                {
                    held = false;
                }
                if (!held && bad_returns++ < 4)
                {
                    std::fprintf(stderr, "[FAIL] %s, %s, fmax glc lane %u returned 0x%08X\n", label, r.name, i, old);
                }
            }
            return failures + bad_returns;
        }

        VkPushConstantRange pc_range{VK_SHADER_STAGE_COMPUTE_BIT, 0, shader::kComputePushDwords * 4u};
    };
} // namespace

int main()
{
    std::string err;
    xbox::d3d12::VkConfig config{};
    if (const char* device = std::getenv("AME_VK_DEVICE"))
    {
        config.preferred_device = device;
    }
    auto vk = xbox::d3d12::VkBackend::create(config, &err);
    if (!vk)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", err.c_str());
        return kSkip;
    }
    if (!vk->supportsSubgroupSize(32))
    {
        std::printf("[SKIP] %s cannot run wave32 programs\n", vk->deviceName().c_str());
        return kSkip;
    }
    int failures = 0;
    {
        Runner runner{*vk};
        if (!runner.setup(err))
        {
            std::printf("[SKIP] %s: %s\n", vk->deviceName().c_str(), err.c_str());
            return kSkip;
        }
        const bool has_native = vk->shaderFeatures().atomic_float32_min_max;
        std::printf("%s (native float min/max atomics: %s)\n", vk->deviceName().c_str(), has_native ? "yes" : "no");
        struct Path
        {
            const char* label;
            bool wave;
            bool native;
        };
        const Path paths[] = {{"compare-exchange", false, false},
                              {"compare-exchange + DPP", true, false},
                              {"native", false, true},
                              {"native + DPP", true, true}};
        for (const Path& p : paths)
        {
            if (p.native && !has_native)
            {
                continue;
            }
            const int r = runner.run(p.label, p.wave, p.native, err);
            if (r < 0)
            {
                std::fprintf(stderr, "[FAIL] %s: %s\n", p.label, err.c_str());
                ++failures;
                if (err.find("did not complete") != std::string::npos)
                {
                    break;
                }
                continue;
            }
            failures += r;
        }
        vk->waitIdle();
    }
    if (failures)
    {
        return 1;
    }
    std::printf("[PASS] contended float min/max atomics match the RDNA2 model on %s\n", vk->deviceName().c_str());
    return 0;
}
