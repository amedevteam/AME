// Native ray tracing feasibility check: builds Vulkan BLAS/TLAS from a synthetic two-level scene (instance
// transforms, custom indices, masks, opaque and non-opaque geometry, coplanar duplicates, a watertight grid) and
// runs one closest-hit ray query per ray with an alpha-test candidate loop (vk_ray_query.comp). The results are
// compared with a brute-force CPU traversal that uses the RDNA2 intersection unit's triangle test
// (shader/bvh_reference.hpp, the model the image_bvh emulation follows) on object-space rays, as XboxRayQuery computes
// them. Disagreements that a different but valid traversal could produce (shared edges, equal-T ties, the alpha
// threshold) are counted apart from real mismatches. AME_RT_BENCH=1 adds build/update timings of a large BLAS.
// Skips (77) without a device exposing VK_KHR_acceleration_structure and VK_KHR_ray_query.

#include "shader/bvh_reference.hpp"
#include "common/config.hpp"
#include "common/text.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace
{
    constexpr int kSkip = 77;

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
    alignas(4) constexpr unsigned char kShaderBytes[] = {
#embed "vk_ray_query.spv"
    };
#pragma clang diagnostic pop

    // The shader's buffers (std430).
    struct RayIn
    {
        float origin[3];
        float tmin;
        float dir[3];
        float tmax;
        uint32_t flags;
        uint32_t mask;
        uint32_t pad[2];
    };
    static_assert(sizeof(RayIn) == 48);

    struct HitOut
    {
        uint32_t status;
        float t;
        uint32_t instance_index;
        uint32_t custom_index;
        uint32_t geometry_index;
        uint32_t primitive_index;
        uint32_t front_face;
        uint32_t candidates;
        float bary[2];
        float pad[2];
    };
    static_assert(sizeof(HitOut) == 48);

    constexpr uint32_t kRayFlagOpaque = 0x1u;
    constexpr uint32_t kRandomRays = 16384;

    struct Mesh
    {
        std::vector<std::array<float, 3>> vertices;
        std::vector<uint32_t> indices;
        // Triangles [first_tri[g], first_tri[g + 1]) form geometry g.
        std::vector<uint32_t> first_tri;
        std::vector<bool> opaque;
    };

    struct Instance
    {
        std::array<float, 12> transform; // row-major 3x4, as VkTransformMatrixKHR and D3D12_RAYTRACING_INSTANCE_DESC
        uint32_t custom_index;
        uint32_t mask;
        uint32_t flags; // VkGeometryInstanceFlagsKHR
        uint32_t blas;
    };

    // A height field: shared edges everywhere, the first half of the triangles opaque, the rest alpha-tested.
    Mesh gridMesh(uint32_t n)
    {
        Mesh m{};
        for (uint32_t y = 0; y < n; ++y)
        {
            for (uint32_t x = 0; x < n; ++x)
            {
                const float fx = static_cast<float>(x) / static_cast<float>(n - 1) * 2.0f - 1.0f;
                const float fy = static_cast<float>(y) / static_cast<float>(n - 1) * 2.0f - 1.0f;
                m.vertices.push_back({fx, 0.15f * std::sin(3.0f * fx) * std::cos(2.0f * fy), fy});
            }
        }
        for (uint32_t y = 0; y + 1 < n; ++y)
        {
            for (uint32_t x = 0; x + 1 < n; ++x)
            {
                const uint32_t a = y * n + x, b = a + 1, c = a + n, d = c + 1;
                m.indices.insert(m.indices.end(), {a, c, b, b, c, d});
            }
        }
        const uint32_t tris = static_cast<uint32_t>(m.indices.size() / 3);
        m.first_tri = {0u, tris / 2u, tris};
        m.opaque = {true, false};
        return m;
    }

    // An octahedron (closed, both facings seen from outside rays) plus two coplanar copies of one quad: equal-T
    // candidates whose winner depends on traversal order.
    Mesh octahedronMesh()
    {
        Mesh m{};
        m.vertices = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1},
                      {-0.5f, -0.5f, 2.0f}, {0.5f, -0.5f, 2.0f}, {-0.5f, 0.5f, 2.0f}, {0.5f, 0.5f, 2.0f}};
        m.indices = {0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5};
        m.first_tri = {0u, 8u};
        m.opaque = {true};
        const std::vector<uint32_t> quad = {6, 7, 8, 8, 7, 9};
        for (int copy = 0; copy < 2; ++copy)
        {
            m.indices.insert(m.indices.end(), quad.begin(), quad.end());
        }
        m.first_tri.push_back(12u);
        m.opaque.push_back(true);
        return m;
    }

    std::array<float, 12> makeTransform(float yaw, float pitch, std::array<float, 3> scale, std::array<float, 3> t)
    {
        const float cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
        // R = Ry(yaw) * Rx(pitch), then scaled per column.
        const float r[3][3] = {{cy, sy * sp, sy * cp}, {0.0f, cp, -sp}, {-sy, cy * sp, cy * cp}};
        std::array<float, 12> m{};
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                m[i * 4 + j] = r[i][j] * scale[j];
            }
            m[i * 4 + 3] = t[i];
        }
        return m;
    }

    // The world-to-object 3x4 in float, as the TLAS instance node stores it (XboxBvh4Instance::WorldToObject).
    std::array<float, 12> invert(const std::array<float, 12>& m)
    {
        double a[3][3];
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                a[i][j] = m[i * 4 + j];
            }
        }
        const double det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
                           a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
                           a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
        double inv[3][3];
        inv[0][0] = (a[1][1] * a[2][2] - a[1][2] * a[2][1]) / det;
        inv[0][1] = (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / det;
        inv[0][2] = (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / det;
        inv[1][0] = (a[1][2] * a[2][0] - a[1][0] * a[2][2]) / det;
        inv[1][1] = (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / det;
        inv[1][2] = (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / det;
        inv[2][0] = (a[1][0] * a[2][1] - a[1][1] * a[2][0]) / det;
        inv[2][1] = (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / det;
        inv[2][2] = (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / det;
        std::array<float, 12> out{};
        for (int i = 0; i < 3; ++i)
        {
            double t = 0.0;
            for (int j = 0; j < 3; ++j)
            {
                out[i * 4 + j] = static_cast<float>(inv[i][j]);
                t -= inv[i][j] * m[j * 4 + 3];
            }
            out[i * 4 + 3] = static_cast<float>(t);
        }
        return out;
    }

    struct RefHit
    {
        bool hit{false};
        float t{0};
        uint32_t instance{0}, geometry{0}, primitive{0};
        float bary[2]{};
        bool den_positive{false};
        bool near_edge{false};  // a barycentric within the tolerance of 0: a shared edge or vertex
        bool near_alpha{false}; // bary.x within the tolerance of the alpha threshold
        uint32_t ties{0};       // other candidates at the same t
    };

    bool alphaPasses(uint32_t prim, float bx)
    {
        return (prim & 1u) == 0u || bx < 0.5f;
    }

    // Brute force over every instance and triangle with the intersection unit's triangle test on object-space rays.
    RefHit referenceTrace(const RayIn& ray, std::span<const Instance> instances, std::span<const Mesh> meshes,
                          std::span<const std::array<float, 12>> world_to_object)
    {
        using namespace ame::bvh_ref;
        RefHit best{};
        best.t = ray.tmax;
        Tsharp tsharp{};
        tsharp.return_ij = true;
        tsharp.size = ~0ull;
        for (uint32_t ii = 0; ii < instances.size(); ++ii)
        {
            const Instance& inst = instances[ii];
            if ((inst.mask & ray.mask) == 0u)
            {
                continue;
            }
            const auto& w2o = world_to_object[ii];
            Ray r{};
            r.extent = ray.tmax;
            for (int i = 0; i < 3; ++i)
            {
                r.origin[i] = w2o[i * 4 + 0] * ray.origin[0] + w2o[i * 4 + 1] * ray.origin[1] +
                              w2o[i * 4 + 2] * ray.origin[2] + w2o[i * 4 + 3];
                r.dir[i] = w2o[i * 4 + 0] * ray.dir[0] + w2o[i * 4 + 1] * ray.dir[1] + w2o[i * 4 + 2] * ray.dir[2];
                r.inv_dir[i] = 1.0f / r.dir[i];
            }
            const Mesh& mesh = meshes[inst.blas];
            for (uint32_t g = 0; g + 1 < mesh.first_tri.size(); ++g)
            {
                const bool opaque = mesh.opaque[g] || (inst.flags & VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR) != 0u ||
                                    (ray.flags & kRayFlagOpaque) != 0u;
                for (uint32_t tri = mesh.first_tri[g]; tri < mesh.first_tri[g + 1]; ++tri)
                {
                    // A leaf node holding the triangle as kind 0, its barycentric remap returning (i, j) = (b1, b2).
                    std::array<uint32_t, 16> node{};
                    for (uint32_t v = 0; v < 3; ++v)
                    {
                        for (uint32_t k = 0; k < 3; ++k)
                        {
                            node[v * 3 + k] = u32(mesh.vertices[mesh.indices[tri * 3 + v]][k]);
                        }
                    }
                    node[15] = 1u | (2u << 2);
                    const auto out = intersectTriangle(tsharp, r, 0, 0,
                                                       [&](uint64_t a) { return node[(a / 4) & 15u]; });
                    const float den = f32(out[1]);
                    const float t = f32(out[0]) / den;
                    if (!(t >= ray.tmin && t <= ray.tmax) || std::isinf(f32(out[0])))
                    {
                        continue;
                    }
                    const float b1 = f32(out[2]) / den, b2 = f32(out[3]) / den;
                    if (!opaque && !alphaPasses(tri - mesh.first_tri[g], b1))
                    {
                        continue;
                    }
                    if (best.hit && t == best.t)
                    {
                        ++best.ties;
                    }
                    if (best.hit && t >= best.t)
                    {
                        continue;
                    }
                    constexpr float kEdge = 1e-4f;
                    best = RefHit{};
                    best.hit = true;
                    best.t = t;
                    best.instance = ii;
                    best.geometry = g;
                    best.primitive = tri - mesh.first_tri[g];
                    best.bary[0] = b1;
                    best.bary[1] = b2;
                    best.den_positive = den > 0.0f;
                    best.near_edge = std::min({b1, b2, 1.0f - b1 - b2}) < kEdge;
                    best.near_alpha = !opaque && std::fabs(b1 - 0.5f) < kEdge;
                }
            }
        }
        return best;
    }

    struct Vk
    {
        VkInstance instance{VK_NULL_HANDLE};
        VkPhysicalDevice phys{VK_NULL_HANDLE};
        VkDevice device{VK_NULL_HANDLE};
        VkQueue queue{VK_NULL_HANDLE};
        uint32_t queue_family{0};
        VkCommandPool pool{VK_NULL_HANDLE};
        VkPhysicalDeviceMemoryProperties mem{};
        VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props{};
        float timestamp_ns{1.0f};
        std::string name;
        PFN_vkCreateAccelerationStructureKHR createAs{};
        PFN_vkDestroyAccelerationStructureKHR destroyAs{};
        PFN_vkGetAccelerationStructureBuildSizesKHR buildSizes{};
        PFN_vkCmdBuildAccelerationStructuresKHR cmdBuild{};
        PFN_vkGetAccelerationStructureDeviceAddressKHR asAddress{};

        ~Vk()
        {
            if (device != VK_NULL_HANDLE)
            {
                vkDeviceWaitIdle(device);
                vkDestroyCommandPool(device, pool, nullptr);
                vkDestroyDevice(device, nullptr);
            }
            if (instance != VK_NULL_HANDLE)
            {
                vkDestroyInstance(instance, nullptr);
            }
        }
    };

    struct Buffer
    {
        VkDevice device{VK_NULL_HANDLE};
        VkBuffer buffer{VK_NULL_HANDLE};
        VkDeviceMemory memory{VK_NULL_HANDLE};
        VkDeviceAddress address{0};
        void* mapped{nullptr};
        VkDeviceSize size{0};

        Buffer() = default;
        Buffer(const Buffer&) = delete;
        Buffer& operator=(const Buffer&) = delete;
        Buffer(Buffer&& o) noexcept { *this = std::move(o); }
        Buffer& operator=(Buffer&& o) noexcept
        {
            std::swap(device, o.device);
            std::swap(buffer, o.buffer);
            std::swap(memory, o.memory);
            std::swap(address, o.address);
            std::swap(mapped, o.mapped);
            std::swap(size, o.size);
            return *this;
        }
        ~Buffer()
        {
            if (device != VK_NULL_HANDLE)
            {
                vkDestroyBuffer(device, buffer, nullptr);
                vkFreeMemory(device, memory, nullptr);
            }
        }
    };

    bool makeBuffer(const Vk& vk, VkDeviceSize size, VkBufferUsageFlags usage, bool host, Buffer& out)
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = size;
        bci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        if (vkCreateBuffer(vk.device, &bci, nullptr, &out.buffer) != VK_SUCCESS)
        {
            return false;
        }
        out.device = vk.device;
        out.size = size;
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(vk.device, out.buffer, &req);
        const VkMemoryPropertyFlags want = host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                                                : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < vk.mem.memoryTypeCount; ++i)
        {
            if ((req.memoryTypeBits & (1u << i)) != 0u && (vk.mem.memoryTypes[i].propertyFlags & want) == want)
            {
                type = i;
                break;
            }
        }
        if (type == UINT32_MAX)
        {
            return false;
        }
        VkMemoryAllocateFlagsInfo flags{};
        flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &flags;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = type;
        if (vkAllocateMemory(vk.device, &mai, nullptr, &out.memory) != VK_SUCCESS ||
            vkBindBufferMemory(vk.device, out.buffer, out.memory, 0) != VK_SUCCESS)
        {
            return false;
        }
        if (host && vkMapMemory(vk.device, out.memory, 0, VK_WHOLE_SIZE, 0, &out.mapped) != VK_SUCCESS)
        {
            return false;
        }
        VkBufferDeviceAddressInfo bai{};
        bai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bai.buffer = out.buffer;
        out.address = vkGetBufferDeviceAddress(vk.device, &bai);
        return true;
    }

    template <typename T>
    bool uploadBuffer(const Vk& vk, std::span<const T> data, VkBufferUsageFlags usage, Buffer& out)
    {
        if (!makeBuffer(vk, std::max<VkDeviceSize>(data.size_bytes(), 16), usage, true, out))
        {
            return false;
        }
        std::memcpy(out.mapped, data.data(), data.size_bytes());
        return true;
    }

    // Records into a one-shot command buffer, submits and waits.
    template <typename Fn>
    bool submit(const Vk& vk, Fn&& record)
    {
        VkCommandBufferAllocateInfo cai{};
        cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cai.commandPool = vk.pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VkCommandBuffer cmd{};
        if (vkAllocateCommandBuffers(vk.device, &cai, &cmd) != VK_SUCCESS)
        {
            return false;
        }
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        record(cmd);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        const bool ok = vkQueueSubmit(vk.queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS &&
                        vkQueueWaitIdle(vk.queue) == VK_SUCCESS;
        vkFreeCommandBuffers(vk.device, vk.pool, 1, &cmd);
        return ok;
    }

    void asBarrier(VkCommandBuffer cmd)
    {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        mb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                             VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    int createVk(Vk& vk)
    {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "test_vk_ray_query";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &vk.instance) != VK_SUCCESS)
        {
            std::printf("[SKIP] no Vulkan instance\n");
            return kSkip;
        }
        uint32_t count = 0;
        vkEnumeratePhysicalDevices(vk.instance, &count, nullptr);
        std::vector<VkPhysicalDevice> devices(count);
        vkEnumeratePhysicalDevices(vk.instance, &count, devices.data());
        const std::string& wanted = ame::config().vk.device;
        for (VkPhysicalDevice d : devices)
        {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(d, &p);
            const bool match = !wanted.empty() ? ame::containsIcase(p.deviceName, wanted)
                                                 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
            if (match && vk.phys == VK_NULL_HANDLE)
            {
                vk.phys = d;
            }
        }
        if (vk.phys == VK_NULL_HANDLE && wanted.empty() && !devices.empty())
        {
            vk.phys = devices[0];
        }
        if (vk.phys == VK_NULL_HANDLE)
        {
            std::printf("[SKIP] no Vulkan device matches AME_VK_DEVICE\n");
            return kSkip;
        }
        VkPhysicalDeviceProperties2 props{};
        props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        vk.as_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
        props.pNext = &vk.as_props;
        vkGetPhysicalDeviceProperties2(vk.phys, &props);
        vk.name = props.properties.deviceName;
        vk.timestamp_ns = props.properties.limits.timestampPeriod;
        vkGetPhysicalDeviceMemoryProperties(vk.phys, &vk.mem);

        VkPhysicalDeviceRayQueryFeaturesKHR rq{};
        rq.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
        VkPhysicalDeviceAccelerationStructureFeaturesKHR asf{};
        asf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        asf.pNext = &rq;
        VkPhysicalDeviceVulkan12Features v12{};
        v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        v12.pNext = &asf;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &v12;
        vkGetPhysicalDeviceFeatures2(vk.phys, &f2);
        if (!asf.accelerationStructure || !rq.rayQuery || !v12.bufferDeviceAddress)
        {
            std::printf("[SKIP] %s has no acceleration structures / ray queries\n", vk.name.c_str());
            return kSkip;
        }

        uint32_t qcount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(vk.phys, &qcount, nullptr);
        std::vector<VkQueueFamilyProperties> qprops(qcount);
        vkGetPhysicalDeviceQueueFamilyProperties(vk.phys, &qcount, qprops.data());
        vk.queue_family = UINT32_MAX;
        for (uint32_t i = 0; i < qcount; ++i)
        {
            if ((qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u && qprops[i].timestampValidBits != 0u)
            {
                vk.queue_family = i;
                break;
            }
        }
        if (vk.queue_family == UINT32_MAX)
        {
            std::printf("[SKIP] %s has no compute queue with timestamps\n", vk.name.c_str());
            return kSkip;
        }
        const float priority = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = vk.queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &priority;
        const char* exts[] = {VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, VK_KHR_RAY_QUERY_EXTENSION_NAME,
                              VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
        rq.pNext = nullptr;
        asf.pNext = &rq;
        asf.accelerationStructureCaptureReplay = VK_FALSE;
        asf.accelerationStructureIndirectBuild = VK_FALSE;
        asf.accelerationStructureHostCommands = VK_FALSE;
        VkPhysicalDeviceVulkan12Features want12{};
        want12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        want12.pNext = &asf;
        want12.bufferDeviceAddress = VK_TRUE;
        VkPhysicalDeviceFeatures2 want{};
        want.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        want.pNext = &want12;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &want;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 3;
        dci.ppEnabledExtensionNames = exts;
        if (vkCreateDevice(vk.phys, &dci, nullptr, &vk.device) != VK_SUCCESS)
        {
            std::printf("[SKIP] %s: vkCreateDevice with ray queries failed\n", vk.name.c_str());
            return kSkip;
        }
        vkGetDeviceQueue(vk.device, vk.queue_family, 0, &vk.queue);
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = vk.queue_family;
        vkCreateCommandPool(vk.device, &pci, nullptr, &vk.pool);
        vk.createAs = reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>(
            vkGetDeviceProcAddr(vk.device, "vkCreateAccelerationStructureKHR"));
        vk.destroyAs = reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>(
            vkGetDeviceProcAddr(vk.device, "vkDestroyAccelerationStructureKHR"));
        vk.buildSizes = reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
            vkGetDeviceProcAddr(vk.device, "vkGetAccelerationStructureBuildSizesKHR"));
        vk.cmdBuild = reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(
            vkGetDeviceProcAddr(vk.device, "vkCmdBuildAccelerationStructuresKHR"));
        vk.asAddress = reinterpret_cast<PFN_vkGetAccelerationStructureDeviceAddressKHR>(
            vkGetDeviceProcAddr(vk.device, "vkGetAccelerationStructureDeviceAddressKHR"));
        return 0;
    }

    struct As
    {
        const Vk* vk{nullptr};
        Buffer storage;
        Buffer scratch;
        VkAccelerationStructureKHR handle{VK_NULL_HANDLE};
        VkDeviceAddress address{0};
        VkDeviceSize update_scratch{0};

        As() = default;
        As(const As&) = delete;
        As& operator=(const As&) = delete;
        As(As&& o) noexcept
            : vk(o.vk), storage(std::move(o.storage)), scratch(std::move(o.scratch)), handle(o.handle),
              address(o.address), update_scratch(o.update_scratch)
        {
            o.handle = VK_NULL_HANDLE;
        }
        ~As()
        {
            if (handle != VK_NULL_HANDLE)
            {
                vk->destroyAs(vk->device, handle, nullptr);
            }
        }
    };

    VkDeviceSize alignUp(VkDeviceSize v, VkDeviceSize a)
    {
        return (v + a - 1) / a * a;
    }

    // Creates the structure and its scratch for `info` (geometry and range counts filled in), sized for `counts`.
    bool createAs(const Vk& vk, VkAccelerationStructureTypeKHR type, VkAccelerationStructureBuildGeometryInfoKHR& info,
                  std::span<const uint32_t> counts, As& out)
    {
        out.vk = &vk;
        VkAccelerationStructureBuildSizesInfoKHR sizes{};
        sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        vk.buildSizes(vk.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, counts.data(), &sizes);
        out.update_scratch = sizes.updateScratchSize;
        const VkDeviceSize align = vk.as_props.minAccelerationStructureScratchOffsetAlignment;
        if (!makeBuffer(vk, sizes.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                        false, out.storage) ||
            !makeBuffer(vk, alignUp(std::max(sizes.buildScratchSize, sizes.updateScratchSize), align) + align,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, out.scratch))
        {
            return false;
        }
        VkAccelerationStructureCreateInfoKHR ci{};
        ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        ci.buffer = out.storage.buffer;
        ci.size = sizes.accelerationStructureSize;
        ci.type = type;
        if (vk.createAs(vk.device, &ci, nullptr, &out.handle) != VK_SUCCESS)
        {
            return false;
        }
        VkAccelerationStructureDeviceAddressInfoKHR ai{};
        ai.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
        ai.accelerationStructure = out.handle;
        out.address = vk.asAddress(vk.device, &ai);
        info.dstAccelerationStructure = out.handle;
        info.scratchData.deviceAddress = alignUp(out.scratch.address, align);
        return true;
    }

    struct BlasInput
    {
        Buffer vertices;
        Buffer indices;
        std::vector<VkAccelerationStructureGeometryKHR> geometries;
        std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
        std::vector<uint32_t> counts;
    };

    bool blasInput(const Vk& vk, const Mesh& m, BlasInput& in)
    {
        const VkBufferUsageFlags usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        if (!uploadBuffer(vk, std::span<const std::array<float, 3>>(m.vertices), usage, in.vertices) ||
            !uploadBuffer(vk, std::span<const uint32_t>(m.indices), usage, in.indices))
        {
            return false;
        }
        for (size_t g = 0; g + 1 < m.first_tri.size(); ++g)
        {
            VkAccelerationStructureGeometryKHR geo{};
            geo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
            geo.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            geo.flags = m.opaque[g] ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0u;
            auto& tri = geo.geometry.triangles;
            tri.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            tri.vertexData.deviceAddress = in.vertices.address;
            tri.vertexStride = 12;
            tri.maxVertex = static_cast<uint32_t>(m.vertices.size() - 1);
            tri.indexType = VK_INDEX_TYPE_UINT32;
            tri.indexData.deviceAddress = in.indices.address;
            in.geometries.push_back(geo);
            VkAccelerationStructureBuildRangeInfoKHR range{};
            range.primitiveCount = m.first_tri[g + 1] - m.first_tri[g];
            range.primitiveOffset = m.first_tri[g] * 12u;
            in.ranges.push_back(range);
            in.counts.push_back(range.primitiveCount);
        }
        return true;
    }

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo(VkAccelerationStructureTypeKHR type,
                                                          std::span<const VkAccelerationStructureGeometryKHR> geos,
                                                          VkBuildAccelerationStructureFlagsKHR flags)
    {
        VkAccelerationStructureBuildGeometryInfoKHR info{};
        info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
        info.type = type;
        info.flags = flags;
        info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        info.geometryCount = static_cast<uint32_t>(geos.size());
        info.pGeometries = geos.data();
        return info;
    }

    // Build and refit times of one large deforming BLAS, the per-frame work the title's skinned geometry asks for.
    void bench(const Vk& vk)
    {
        constexpr uint32_t kGrid = 708; // ~1M triangles
        Mesh m = gridMesh(kGrid);
        m.first_tri = {0u, static_cast<uint32_t>(m.indices.size() / 3)};
        m.opaque = {true};
        BlasInput in{};
        if (!blasInput(vk, m, in))
        {
            std::printf("[INFO] bench: buffer allocation failed\n");
            return;
        }
        VkQueryPoolCreateInfo qpi{};
        qpi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpi.queryCount = 2;
        VkQueryPool qp{};
        vkCreateQueryPool(vk.device, &qpi, nullptr, &qp);
        const struct
        {
            const char* name;
            VkBuildAccelerationStructureFlagsKHR flags;
            bool update;
        } modes[] = {
            {"fast trace build", VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR, false},
            {"fast build", VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR, false},
            {"fast build + update", VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR |
                                        VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
             true},
        };
        for (const auto& mode : modes)
        {
            auto info = buildInfo(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, in.geometries, mode.flags);
            As as{};
            if (!createAs(vk, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, info, in.counts, as))
            {
                std::printf("[INFO] bench: %s: allocation failed\n", mode.name);
                continue;
            }
            const VkAccelerationStructureBuildRangeInfoKHR* ranges = in.ranges.data();
            double ms[2] = {0, 0};
            for (int pass = 0; pass < (mode.update ? 2 : 1); ++pass)
            {
                if (pass == 1)
                {
                    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
                    info.srcAccelerationStructure = as.handle;
                }
                submit(vk, [&](VkCommandBuffer cmd) {
                    vkCmdResetQueryPool(cmd, qp, 0, 2);
                    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
                    vk.cmdBuild(cmd, 1, &info, &ranges);
                    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
                });
                uint64_t ts[2]{};
                vkGetQueryPoolResults(vk.device, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                ms[pass] = static_cast<double>(ts[1] - ts[0]) * vk.timestamp_ns * 1e-6;
            }
            std::printf("[INFO] bench %u tris, %s: AS %.1f MiB, build %.2f ms", in.counts[0], mode.name,
                        static_cast<double>(as.storage.size) / 1048576.0, ms[0]);
            if (mode.update)
            {
                std::printf(", update %.2f ms (scratch %.1f MiB)", ms[1],
                            static_cast<double>(as.update_scratch) / 1048576.0);
            }
            std::printf("\n");
        }
        vkDestroyQueryPool(vk.device, qp, nullptr);
    }
} // namespace

int main()
{
    Vk vk{};
    if (const int rc = createVk(vk); rc != 0)
    {
        return rc;
    }
    std::printf("[INFO] device: %s\n", vk.name.c_str());

    const std::vector<Mesh> meshes = {gridMesh(24), octahedronMesh()};
    std::vector<BlasInput> inputs(meshes.size());
    std::vector<As> blas;
    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos;
    for (size_t i = 0; i < meshes.size(); ++i)
    {
        if (!blasInput(vk, meshes[i], inputs[i]))
        {
            std::fprintf(stderr, "[FAIL] BLAS input buffers\n");
            return 1;
        }
        infos.push_back(buildInfo(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, inputs[i].geometries,
                                  VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR));
        blas.emplace_back();
        if (!createAs(vk, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, infos.back(), inputs[i].counts, blas.back()))
        {
            std::fprintf(stderr, "[FAIL] BLAS allocation\n");
            return 1;
        }
    }

    const std::vector<Instance> instances = {
        {makeTransform(0.0f, 0.0f, {1, 1, 1}, {0, 0, 0}), 100, 0x01, 0, 0},
        {makeTransform(0.7f, 1.2f, {2.0f, 1.0f, 0.5f}, {0.5f, 1.0f, -0.3f}), 101, 0x01,
         VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR, 0},
        {makeTransform(0.3f, -0.4f, {0.6f, 0.6f, 0.6f}, {-0.4f, 0.6f, 0.2f}), 102, 0x02, 0, 1},
        {makeTransform(-1.1f, 0.5f, {0.3f, 0.9f, 0.4f}, {0.6f, -0.5f, 0.5f}), 103, 0x03,
         VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR | VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR, 0},
    };
    std::vector<VkAccelerationStructureInstanceKHR> descs;
    std::vector<std::array<float, 12>> world_to_object;
    for (const Instance& inst : instances)
    {
        VkAccelerationStructureInstanceKHR d{};
        std::memcpy(d.transform.matrix, inst.transform.data(), sizeof(d.transform.matrix));
        d.instanceCustomIndex = inst.custom_index;
        d.mask = inst.mask;
        d.flags = inst.flags;
        descs.push_back(d);
        world_to_object.push_back(invert(inst.transform));
    }

    // BLAS builds, then the instance descs get the BLAS device addresses, then the TLAS.
    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> range_ptrs;
    for (auto& in : inputs)
    {
        range_ptrs.push_back(in.ranges.data());
    }
    if (!submit(vk, [&](VkCommandBuffer cmd) {
            vk.cmdBuild(cmd, static_cast<uint32_t>(infos.size()), infos.data(), range_ptrs.data());
        }))
    {
        std::fprintf(stderr, "[FAIL] BLAS build\n");
        return 1;
    }
    for (size_t i = 0; i < descs.size(); ++i)
    {
        descs[i].accelerationStructureReference = blas[instances[i].blas].address;
    }
    Buffer instance_buf{};
    if (!uploadBuffer(vk, std::span<const VkAccelerationStructureInstanceKHR>(descs),
                      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, instance_buf))
    {
        std::fprintf(stderr, "[FAIL] instance buffer\n");
        return 1;
    }
    VkAccelerationStructureGeometryKHR tgeo{};
    tgeo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    tgeo.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tgeo.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    tgeo.geometry.instances.data.deviceAddress = instance_buf.address;
    auto tinfo = buildInfo(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, std::span(&tgeo, 1),
                           VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR);
    const uint32_t instance_count = static_cast<uint32_t>(descs.size());
    As tlas{};
    if (!createAs(vk, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, tinfo, std::span(&instance_count, 1), tlas))
    {
        std::fprintf(stderr, "[FAIL] TLAS allocation\n");
        return 1;
    }
    VkAccelerationStructureBuildRangeInfoKHR trange{};
    trange.primitiveCount = instance_count;
    const VkAccelerationStructureBuildRangeInfoKHR* trange_ptr = &trange;
    if (!submit(vk, [&](VkCommandBuffer cmd) { vk.cmdBuild(cmd, 1, &tinfo, &trange_ptr); }))
    {
        std::fprintf(stderr, "[FAIL] TLAS build\n");
        return 1;
    }

    // Random rays through the scene's bounds, plus rays straight down onto the first grid's vertices and edge
    // midpoints (shared edges: a watertight traversal hits exactly one triangle).
    std::vector<RayIn> rays;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> uni(-1.5f, 1.5f);
    for (uint32_t i = 0; i < kRandomRays; ++i)
    {
        RayIn r{};
        float d[3];
        float len = 0;
        do
        {
            for (float& c : d)
            {
                c = uni(rng);
            }
            len = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        } while (len < 0.1f);
        for (int k = 0; k < 3; ++k)
        {
            r.origin[k] = uni(rng) * 2.0f;
            r.dir[k] = d[k] / len;
        }
        r.tmin = (i % 7 == 0) ? 0.5f : 0.0f;
        r.tmax = (i % 5 == 0) ? 2.0f : 100.0f;
        r.flags = (i % 3 == 0) ? kRayFlagOpaque : 0u;
        r.mask = (i % 4 == 0) ? 0x01u : 0xFFu;
        rays.push_back(r);
    }
    const Mesh& grid = meshes[0];
    for (size_t v = 0; v < grid.vertices.size(); ++v)
    {
        for (int mid = 0; mid < 2; ++mid)
        {
            const auto& a = grid.vertices[v];
            const auto& b = grid.vertices[std::min(v + 1, grid.vertices.size() - 1)];
            RayIn r{};
            r.origin[0] = mid ? 0.5f * (a[0] + b[0]) : a[0];
            r.origin[1] = 3.0f;
            r.origin[2] = mid ? 0.5f * (a[2] + b[2]) : a[2];
            r.dir[1] = -1.0f;
            r.tmax = 100.0f;
            r.mask = 0x01u;
            rays.push_back(r);
        }
    }
    const uint32_t ray_count = static_cast<uint32_t>(rays.size());

    Buffer ray_buf{}, hit_buf{};
    if (!uploadBuffer(vk, std::span<const RayIn>(rays), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, ray_buf) ||
        !makeBuffer(vk, sizeof(HitOut) * ray_count, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, hit_buf))
    {
        std::fprintf(stderr, "[FAIL] ray buffers\n");
        return 1;
    }

    // The compute pipeline: TLAS, rays, hits; push constant ray count.
    const VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dli{};
    dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dli.bindingCount = 3;
    dli.pBindings = bindings;
    VkDescriptorSetLayout dsl{};
    vkCreateDescriptorSetLayout(vk.device, &dli, nullptr, &dsl);
    const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VkPipelineLayout layout{};
    vkCreatePipelineLayout(vk.device, &pli, nullptr, &layout);
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    std::vector<uint32_t> code(sizeof(kShaderBytes) / 4);
    std::memcpy(code.data(), kShaderBytes, code.size() * 4);
    smi.codeSize = code.size() * 4;
    smi.pCode = code.data();
    VkShaderModule module{};
    vkCreateShaderModule(vk.device, &smi, nullptr, &module);
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = layout;
    VkPipeline pipeline{};
    if (vkCreateComputePipelines(vk.device, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipeline) != VK_SUCCESS)
    {
        std::fprintf(stderr, "[FAIL] ray query pipeline\n");
        return 1;
    }
    const VkDescriptorPoolSize pool_sizes[] = {{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
                                               {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}};
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = pool_sizes;
    VkDescriptorPool dpool{};
    vkCreateDescriptorPool(vk.device, &dpi, nullptr, &dpool);
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet set{};
    vkAllocateDescriptorSets(vk.device, &dsai, &set);
    VkWriteDescriptorSetAccelerationStructureKHR was{};
    was.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    was.accelerationStructureCount = 1;
    was.pAccelerationStructures = &tlas.handle;
    const VkDescriptorBufferInfo rbi{ray_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo hbi{hit_buf.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet writes[3]{};
    for (uint32_t i = 0; i < 3; ++i)
    {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = bindings[i].descriptorType;
    }
    writes[0].pNext = &was;
    writes[1].pBufferInfo = &rbi;
    writes[2].pBufferInfo = &hbi;
    vkUpdateDescriptorSets(vk.device, 3, writes, 0, nullptr);
    const bool ran = submit(vk, [&](VkCommandBuffer cmd) {
        asBarrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &ray_count);
        vkCmdDispatch(cmd, (ray_count + 63) / 64, 1, 1);
    });
    vkDestroyPipeline(vk.device, pipeline, nullptr);
    vkDestroyShaderModule(vk.device, module, nullptr);
    vkDestroyDescriptorPool(vk.device, dpool, nullptr);
    vkDestroyPipelineLayout(vk.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(vk.device, dsl, nullptr);
    if (!ran)
    {
        std::fprintf(stderr, "[FAIL] ray query dispatch\n");
        return 1;
    }

    // Compare. The native front face is compared with the sign of the unit's denominator (flipped by
    // TRIANGLE_FLIP_FACING): the mapping must be the same for every hit, whichever it is.
    const auto* hits = static_cast<const HitOut*>(hit_buf.mapped);
    uint32_t both_hit = 0, both_miss = 0, same_prim = 0, tie_or_edge = 0, alpha_edge = 0, mismatch = 0;
    uint32_t facing_agree = 0, facing_differ = 0, ties = 0, bad_ids = 0;
    // Identical outcomes (both miss, or the same primitive) among the random and among the edge-aimed rays.
    uint32_t identical[2] = {0, 0}, total[2] = {0, 0};
    double max_t_rel = 0.0, max_bary = 0.0;
    for (uint32_t i = 0; i < ray_count; ++i)
    {
        const RefHit ref = referenceTrace(rays[i], instances, meshes, world_to_object);
        const HitOut& h = hits[i];
        const uint32_t kind = i < kRandomRays ? 0u : 1u;
        ++total[kind];
        ties += ref.ties != 0u ? 1u : 0u;
        if (!ref.hit && h.status == 0u)
        {
            ++both_miss;
            ++identical[kind];
            continue;
        }
        const bool native_edge =
            h.status != 0u && std::min({h.bary[0], h.bary[1], 1.0f - h.bary[0] - h.bary[1]}) < 1e-4f;
        if (ref.hit != (h.status != 0u))
        {
            if (ref.near_edge || ref.near_alpha || native_edge)
            {
                ++(ref.near_alpha ? alpha_edge : tie_or_edge);
            }
            else
            {
                ++mismatch;
                if (mismatch <= 8)
                {
                    std::fprintf(stderr, "[INFO] ray %u: reference %s t=%g inst %u prim %u, native %s t=%g\n", i,
                                 ref.hit ? "hit" : "miss", ref.t, ref.instance, ref.primitive,
                                 h.status ? "hit" : "miss", h.t);
                }
            }
            continue;
        }
        ++both_hit;
        if (h.custom_index != instances[h.instance_index].custom_index)
        {
            ++bad_ids;
        }
        const double t_rel = std::fabs(static_cast<double>(h.t) - ref.t) / std::max(1e-6, std::fabs(static_cast<double>(ref.t)));
        if (h.instance_index == ref.instance && h.geometry_index == ref.geometry && h.primitive_index == ref.primitive)
        {
            ++same_prim;
            ++identical[kind];
            max_t_rel = std::max(max_t_rel, t_rel);
            max_bary = std::max({max_bary, static_cast<double>(std::fabs(h.bary[0] - ref.bary[0])),
                                 static_cast<double>(std::fabs(h.bary[1] - ref.bary[1]))});
            const bool flip = (instances[h.instance_index].flags & VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR) != 0u;
            ((ref.den_positive != flip) == (h.front_face != 0u) ? facing_agree : facing_differ)++;
        }
        else if (t_rel < 1e-4 || ref.near_edge || native_edge || ref.ties != 0u)
        {
            ++tie_or_edge;
        }
        else if (ref.near_alpha)
        {
            ++alpha_edge;
        }
        else
        {
            ++mismatch;
            if (mismatch <= 8)
            {
                std::fprintf(stderr, "[INFO] ray %u: reference t=%g inst %u geo %u prim %u, native t=%g inst %u geo %u prim %u\n",
                             i, ref.t, ref.instance, ref.geometry, ref.primitive, h.t, h.instance_index,
                             h.geometry_index, h.primitive_index);
            }
        }
    }
    std::printf("[INFO] %u rays: %u both miss, %u both hit (%u same primitive), %u shared-edge/tie, %u alpha-threshold, "
                "%u mismatches; rays with equal-t candidates %u\n",
                ray_count, both_miss, both_hit, same_prim, tie_or_edge, alpha_edge, mismatch, ties);
    std::printf("[INFO] identical outcomes: %u of %u random rays, %u of %u rays aimed at grid vertices and edges\n",
                identical[0], total[0], identical[1], total[1]);
    std::printf("[INFO] same primitive: max |dt|/t %.3g, max |dbary| %.3g; front face vs denominator sign: %u agree, "
                "%u inverted\n",
                max_t_rel, max_bary, facing_agree, facing_differ);
    bool ok = true;
    if (bad_ids != 0u)
    {
        std::fprintf(stderr, "[FAIL] %u hits report a custom index that is not their instance's\n", bad_ids);
        ok = false;
    }
    if (mismatch > ray_count / 1000u)
    {
        std::fprintf(stderr, "[FAIL] %u unexplained hit mismatches\n", mismatch);
        ok = false;
    }
    if (max_t_rel > 1e-4 || max_bary > 1e-3)
    {
        std::fprintf(stderr, "[FAIL] hit attributes differ beyond the tolerance\n");
        ok = false;
    }
    if (facing_agree != 0u && facing_differ != 0u)
    {
        std::fprintf(stderr, "[FAIL] the front face does not map consistently onto the denominator sign\n");
        ok = false;
    }
    if (std::getenv("AME_RT_BENCH") != nullptr)
    {
        bench(vk);
    }
    if (ok)
    {
        std::printf("[PASS] native ray queries agree with the intersection unit model\n");
    }
    return ok ? 0 : 1;
}
