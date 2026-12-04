#include "apps/dev/diff_runner.hpp"

#include <algorithm>
#include <cstring>
#include <deque>

namespace ame::dev
{
    namespace
    {
        struct AccelBuffer
        {
            VkBuffer buffer{VK_NULL_HANDLE};
            VkDeviceMemory memory{VK_NULL_HANDLE};
            VkDeviceAddress address{0};
            void* mapped{nullptr};
        };

        VkDeviceSize alignUp(VkDeviceSize v, VkDeviceSize a) noexcept
        {
            return (v + a - 1u) / a * a;
        }
    } // namespace

    struct DiffRunner::Accel::State
    {
        DiffRunner* runner{nullptr};
        std::deque<AccelBuffer> buffers{};
        std::vector<VkAccelerationStructureKHR> structures{};
        VkDeviceAddress tlas{0};

        ~State()
        {
            if (runner == nullptr || runner->dead_.load()) return;
            const VkDevice device = runner->device_;
            for (const VkAccelerationStructureKHR as : structures)
            {
                runner->as_.destroy(device, as, nullptr);
            }
            for (const AccelBuffer& b : buffers)
            {
                if (b.buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, b.buffer, nullptr);
                if (b.memory != VK_NULL_HANDLE) vkFreeMemory(device, b.memory, nullptr);
            }
        }
    };

    DiffRunner::Accel::~Accel() = default;

    VkDeviceAddress DiffRunner::Accel::tlas() const noexcept
    {
        return s_->tlas;
    }

    std::unique_ptr<DiffRunner::Accel> DiffRunner::buildAccel(std::span<const DiffAccelMesh> meshes,
                                                              std::span<const DiffAccelInstance> instances,
                                                              std::string* error)
    {
        const auto fail = [&](std::string msg) -> std::unique_ptr<Accel> {
            if (error != nullptr) *error = std::move(msg);
            return nullptr;
        };
        if (!rayQuery()) return fail("the device has no acceleration structures or ray queries");
        std::unique_ptr<Accel> accel(new Accel());
        accel->s_ = std::make_unique<Accel::State>();
        Accel::State& st = *accel->s_;
        st.runner = this;

        VkPhysicalDeviceMemoryProperties mem{};
        vkGetPhysicalDeviceMemoryProperties(physical_device_, &mem);
        // Host-visible buffers for the build inputs, device-local ones for the structures and scratch.
        const auto makeBuffer = [&](VkDeviceSize bytes, VkBufferUsageFlags usage, bool host) -> AccelBuffer* {
            AccelBuffer& b = st.buffers.emplace_back();
            VkBufferCreateInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bi.size = std::max<VkDeviceSize>(bytes, 16u);
            bi.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            if (vkCreateBuffer(device_, &bi, nullptr, &b.buffer) != VK_SUCCESS) return nullptr;
            VkMemoryRequirements reqs{};
            vkGetBufferMemoryRequirements(device_, b.buffer, &reqs);
            const VkMemoryPropertyFlags want = host
                                                   ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                                   : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            uint32_t type = UINT32_MAX;
            for (uint32_t i = 0; i < mem.memoryTypeCount && type == UINT32_MAX; ++i)
            {
                if ((reqs.memoryTypeBits & (1u << i)) != 0u && (mem.memoryTypes[i].propertyFlags & want) == want) type = i;
            }
            if (type == UINT32_MAX) return nullptr;
            VkMemoryAllocateFlagsInfo flags{};
            flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
            flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            VkMemoryAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            ai.pNext = &flags;
            ai.allocationSize = reqs.size;
            ai.memoryTypeIndex = type;
            if (vkAllocateMemory(device_, &ai, nullptr, &b.memory) != VK_SUCCESS ||
                vkBindBufferMemory(device_, b.buffer, b.memory, 0) != VK_SUCCESS)
            {
                return nullptr;
            }
            if (host && vkMapMemory(device_, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped) != VK_SUCCESS) return nullptr;
            VkBufferDeviceAddressInfo dai{};
            dai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
            dai.buffer = b.buffer;
            b.address = vkGetBufferDeviceAddress(device_, &dai);
            return &b;
        };
        const auto upload = [&](const void* data, VkDeviceSize bytes) -> AccelBuffer* {
            AccelBuffer* b = makeBuffer(bytes, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, true);
            if (b != nullptr && bytes != 0u) std::memcpy(b->mapped, data, bytes);
            return b;
        };

        // One build per structure: sizes, storage, scratch.
        struct Build
        {
            std::vector<VkAccelerationStructureGeometryKHR> geometries{};
            std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges{};
            VkAccelerationStructureBuildGeometryInfoKHR info{};
            VkDeviceAddress address{0};
        };
        std::deque<Build> builds;
        const auto create = [&](Build& b, VkAccelerationStructureTypeKHR type) -> bool {
            b.info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
            b.info.type = type;
            b.info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
            b.info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            b.info.geometryCount = static_cast<uint32_t>(b.geometries.size());
            b.info.pGeometries = b.geometries.data();
            std::vector<uint32_t> counts;
            for (const auto& r : b.ranges) counts.push_back(r.primitiveCount);
            VkAccelerationStructureBuildSizesInfoKHR sizes{};
            sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
            as_.build_sizes(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &b.info, counts.data(), &sizes);
            const AccelBuffer* storage =
                makeBuffer(sizes.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, false);
            const AccelBuffer* scratch =
                makeBuffer(sizes.buildScratchSize + as_.scratch_alignment, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
            if (storage == nullptr || scratch == nullptr) return false;
            VkAccelerationStructureCreateInfoKHR ci{};
            ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
            ci.buffer = storage->buffer;
            ci.size = sizes.accelerationStructureSize;
            ci.type = type;
            VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
            if (as_.create(device_, &ci, nullptr, &handle) != VK_SUCCESS) return false;
            st.structures.push_back(handle);
            VkAccelerationStructureDeviceAddressInfoKHR ai{};
            ai.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
            ai.accelerationStructure = handle;
            b.address = as_.address(device_, &ai);
            b.info.dstAccelerationStructure = handle;
            b.info.scratchData.deviceAddress = alignUp(scratch->address, as_.scratch_alignment);
            return true;
        };

        for (const DiffAccelMesh& m : meshes)
        {
            const AccelBuffer* vertices = upload(m.vertices.data(), m.vertices.size() * sizeof(m.vertices[0]));
            const AccelBuffer* indices = upload(m.indices.data(), m.indices.size() * sizeof(uint32_t));
            if (vertices == nullptr || indices == nullptr) return fail("creating acceleration structure inputs failed");
            Build& b = builds.emplace_back();
            for (size_t g = 0; g + 1 < m.first_tri.size(); ++g)
            {
                VkAccelerationStructureGeometryKHR geo{};
                geo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
                geo.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                geo.flags = g < m.opaque.size() && m.opaque[g] ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0u;
                auto& tri = geo.geometry.triangles;
                tri.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
                tri.vertexData.deviceAddress = vertices->address;
                tri.vertexStride = sizeof(m.vertices[0]);
                tri.maxVertex = static_cast<uint32_t>(m.vertices.empty() ? 0u : m.vertices.size() - 1u);
                tri.indexType = VK_INDEX_TYPE_UINT32;
                tri.indexData.deviceAddress = indices->address;
                b.geometries.push_back(geo);
                VkAccelerationStructureBuildRangeInfoKHR range{};
                range.primitiveCount = m.first_tri[g + 1] - m.first_tri[g];
                range.primitiveOffset = m.first_tri[g] * 3u * static_cast<uint32_t>(sizeof(uint32_t));
                b.ranges.push_back(range);
            }
            if (!create(b, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR)) return fail("creating a BLAS failed");
        }

        std::vector<VkAccelerationStructureInstanceKHR> descs;
        for (const DiffAccelInstance& in : instances)
        {
            if (in.mesh >= builds.size()) return fail("an instance names a mesh that does not exist");
            VkAccelerationStructureInstanceKHR d{};
            std::memcpy(d.transform.matrix, in.transform.data(), sizeof(d.transform.matrix));
            d.instanceCustomIndex = in.custom_index & 0xFFFFFFu;
            d.mask = in.mask;
            d.flags = in.flags & 0xFFu;
            d.accelerationStructureReference = builds[in.mesh].address;
            descs.push_back(d);
        }
        const AccelBuffer* instance_buffer = upload(descs.data(), descs.size() * sizeof(descs[0]));
        if (instance_buffer == nullptr) return fail("creating the instance buffer failed");
        Build& top = builds.emplace_back();
        VkAccelerationStructureGeometryKHR tgeo{};
        tgeo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        tgeo.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        tgeo.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        tgeo.geometry.instances.data.deviceAddress = instance_buffer->address;
        top.geometries.push_back(tgeo);
        VkAccelerationStructureBuildRangeInfoKHR trange{};
        trange.primitiveCount = static_cast<uint32_t>(descs.size());
        top.ranges.push_back(trange);
        if (!create(top, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)) return fail("creating the TLAS failed");
        st.tlas = top.address;

        // Every BLAS, a barrier, then the TLAS, in one submission.
        std::lock_guard lock(dispatch_mutex_);
        if (dead_.load()) return fail("an earlier dispatch left the device unusable");
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandPoolCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpi.queueFamilyIndex = queue_family_;
        if (vkCreateCommandPool(device_, &cpi, nullptr, &pool) != VK_SUCCESS) return fail("vkCreateCommandPool failed");
        VkCommandBufferAllocateInfo cai{};
        cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cai.commandPool = pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkFenceCreateInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VkResult res = vkAllocateCommandBuffers(device_, &cai, &cb);
        if (res == VK_SUCCESS) res = vkCreateFence(device_, &fi, nullptr, &fence);
        if (res == VK_SUCCESS) res = vkBeginCommandBuffer(cb, &bi);
        if (res == VK_SUCCESS)
        {
            VkMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
            barrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
            for (Build& b : builds)
            {
                if (&b == &top)
                {
                    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1, &barrier, 0, nullptr,
                                         0, nullptr);
                }
                const VkAccelerationStructureBuildRangeInfoKHR* ranges = b.ranges.data();
                as_.cmd_build(cb, 1, &b.info, &ranges);
            }
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
            res = vkEndCommandBuffer(cb);
        }
        if (res == VK_SUCCESS)
        {
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cb;
            res = vkQueueSubmit(queue_, 1, &si, fence);
            if (res == VK_SUCCESS) res = vkWaitForFences(device_, 1, &fence, VK_TRUE, 10'000'000'000ull);
        }
        if (res == VK_TIMEOUT || res == VK_ERROR_DEVICE_LOST)
        {
            dead_.store(true);
            return fail("building the acceleration structures did not finish");
        }
        if (fence != VK_NULL_HANDLE) vkDestroyFence(device_, fence, nullptr);
        vkDestroyCommandPool(device_, pool, nullptr);
        if (res != VK_SUCCESS) return fail("building the acceleration structures failed (VkResult " + std::to_string(res) + ")");
        return accel;
    }
} // namespace ame::dev
