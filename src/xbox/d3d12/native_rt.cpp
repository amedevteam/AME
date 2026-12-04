// Native acceleration structures for the HLE XboxBvhBuilder.dll (native_rt.hpp).

#include "xbox/d3d12/native_rt.hpp"

#include "common/log.hpp"
#include "common/range_allocator.hpp"
#include "shader/resource_tracker.hpp"
#include "shader/xdxr.hpp"
#include "shader/xdxr_shadow.hpp"
#include "xbox/d3d12/command_execute_internal.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/hle_modules.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cinttypes>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace ame::xbox::d3d12
{
    namespace
    {
        namespace x = shader::xdxr;
        namespace shadow = shader::xdxr_shadow;

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
        alignas(uint32_t) constexpr uint8_t kNativeAsSpirv[] = {
#embed "native_as.spv"
        };
#pragma clang diagnostic pop
        static_assert(sizeof(kNativeAsSpirv) % 4 == 0);

        // native_as.comp's push constants.
        struct PassConstants
        {
            uint64_t addr[5];
            uint32_t u[6];
            uint32_t mode;
            uint32_t pad;
        };
        static_assert(sizeof(PassConstants) == 72);

        constexpr uint32_t kPassGroupSize = 64;
        constexpr uint32_t kMaxGroupsX = 65535;
        constexpr uint32_t kModeTriangles = 0;
        constexpr uint32_t kModeInstances = 1;
        constexpr uint32_t kBuildVertexBytes = 36; // three float3 per triangle

        constexpr uint64_t alignUp(uint64_t v, uint64_t a) noexcept
        {
            return (v + a - 1u) / a * a;
        }

        // Bytes native_as.comp reads per vertex of a DXGI vertex format (0: not supported).
        uint32_t vertexBytes(uint32_t dxgi) noexcept
        {
            switch (dxgi)
            {
            case 6: return 12;                                  // R32G32B32_FLOAT
            case 16: case 10: case 13: case 11: return 8;       // quantized, R16G16B16A16_FLOAT/SNORM/UNORM
            case 34: case 37: case 35: case 24: case 28: case 31: return 4;
            case 49: case 51: return 2;                         // R8G8_UNORM/SNORM
            default: return 0;
            }
        }

        // XboxBvhBuilder.dll's LoadTriangles (DXIL of the kernel at file offset 0x802D0) takes the stride from the
        // low 15 bits of StrideInBytes; the title sets bit 15 for packed-index geometry wound the other way.
        constexpr uint32_t kStrideMask = 0x7FFFu;
        constexpr uint64_t kPackedWindingFlip = 0x8000u;
        // LoadTriangles reads R32G32_FLOAT as the title's quantized positions (vertex mode 0, native_as.comp), with
        // a 128-byte header before VertexBuffer.StartAddress.
        constexpr uint32_t kFormatQuantizedPositions = 16;
        constexpr uint64_t kQuantizedHeaderBytes = 128;

        // The title's packed index stream (IndexFormat R16_TYPELESS), as LoadTriangles reads it from IndexBuffer
        // rounded down to a dword: dword 0 is the meshlet count (17 bits), dword 1 the dwords of triangle records
        // before the index table; 16-byte meshlet headers follow from byte 12, then one dword per triangle (three
        // 7-bit corners from bit 0, the meshlet from bit 21), then 16-bit vertex indices. A meshlet's first table
        // entry is bits 0-15 of its header's dword 1 plus bit 14 of dword 0 as bit 16. Offsets wrap at 32 bits as
        // in the kernel.
        constexpr uint32_t kPackedHeaderBytes = 12;
        constexpr uint32_t kPackedMeshletBytes = 16;

        // Calls fn(triangle, byte offsets of its three table entries from the stream start) for the first `tris`
        // triangles. False (having called nothing) when the stream's header, meshlets or records are not mapped.
        // `end`: the end of the header, meshlets and records read, from the stream start.
        template <typename Fn>
        bool walkPacked(uint64_t index_buffer, uint32_t tris, uint64_t& end, Fn&& fn)
        {
            const uint64_t stream = index_buffer & ~uint64_t{3};
            if (!xmemRangeMapped(stream, 8u))
            {
                return false;
            }
            const auto* head = reinterpret_cast<const uint32_t*>(stream);
            const uint32_t records = ((head[0] << 4) & 0x1FFFF0u) | kPackedHeaderBytes;
            const uint32_t table = records + (head[1] << 2);
            end = 8u;
            if (tris == 0)
            {
                return true;
            }
            if (!xmemRangeMapped(stream + records, uint64_t{tris} * 4u))
            {
                return false;
            }
            const auto* rec = reinterpret_cast<const uint32_t*>(stream + records);
            uint32_t meshlets = 0;
            for (uint32_t t = 0; t < tris; ++t) meshlets = std::max(meshlets, (rec[t] >> 21) + 1u);
            if (!xmemRangeMapped(stream + kPackedHeaderBytes, uint64_t{meshlets} * kPackedMeshletBytes))
            {
                return false;
            }
            end = std::max(kPackedHeaderBytes + uint64_t{meshlets} * kPackedMeshletBytes,
                           uint64_t{records} + uint64_t{tris} * 4u);
            for (uint32_t t = 0; t < tris; ++t)
            {
                const auto* m = reinterpret_cast<const uint32_t*>(stream + kPackedHeaderBytes +
                                                                  uint64_t{rec[t] >> 21} * kPackedMeshletBytes);
                const uint32_t first = table + (((m[1] & 0xFFFFu) | ((m[0] << 2) & 0x10000u)) << 1);
                const uint32_t at[3] = {first + ((rec[t] << 1) & 0xFEu), first + ((rec[t] >> 6) & 0xFEu),
                                        first + ((rec[t] >> 13) & 0xFEu)};
                fn(t, at);
            }
            return true;
        }

        VkBuildAccelerationStructureFlagsKHR buildFlags(uint32_t d3d) noexcept
        {
            VkBuildAccelerationStructureFlagsKHR f = 0;
            if (d3d & kRaytracingBuildFlagAllowUpdate) f |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
            // ALLOW_COMPACTION is left out: COMPACT copies clone (copyAccelerationStructure), and the flag makes drivers
            // keep compaction data at build time for nothing.
            if (d3d & kRaytracingBuildFlagPreferFastTrace) f |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
            if (d3d & kRaytracingBuildFlagPreferFastBuild) f |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
            if (d3d & kRaytracingBuildFlagMinimizeMemory) f |= VK_BUILD_ACCELERATION_STRUCTURE_LOW_MEMORY_BIT_KHR;
            return f;
        }

        VkGeometryFlagsKHR geometryFlags(uint32_t d3d) noexcept
        {
            VkGeometryFlagsKHR f = 0;
            if (d3d & kRaytracingGeometryFlagOpaque) f |= VK_GEOMETRY_OPAQUE_BIT_KHR;
            if (d3d & kRaytracingGeometryFlagNoDuplicateAnyhitInvocation)
                f |= VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
            return f;
        }

        struct OwnedBuffer
        {
            VkBuffer buffer{VK_NULL_HANDLE};
            VkDeviceMemory memory{VK_NULL_HANDLE};
            VkDeviceAddress address{0};
            uint8_t* mapped{nullptr};
        };

        OwnedBuffer createBuffer(VkBackend& vk, VkDeviceSize size, VkBufferUsageFlags usage, bool host_visible,
                                 float priority)
        {
            OwnedBuffer out{};
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = std::max<VkDeviceSize>(size, 256u);
            bci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            vk.setSharing(bci.sharingMode, bci.queueFamilyIndexCount, bci.pQueueFamilyIndices);
            if (vkCreateBuffer(vk.device(), &bci, nullptr, &out.buffer) != VK_SUCCESS)
            {
                return {};
            }
            VkMemoryAllocateFlagsInfo flags{};
            flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
            flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            VkMemoryAllocRequest req{};
            vkGetBufferMemoryRequirements(vk.device(), out.buffer, &req.requirements);
            if (host_visible)
            {
                req.required_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            }
            else
            {
                req.preferred_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            }
            req.priority = priority;
            req.next = &flags;
            req.what = "a ray tracing buffer";
            out.memory = vk.allocateMemory(req).memory;
            if (out.memory == VK_NULL_HANDLE || vkBindBufferMemory(vk.device(), out.buffer, out.memory, 0) != VK_SUCCESS)
            {
                vkDestroyBuffer(vk.device(), out.buffer, nullptr);
                vk.freeMemory(out.memory);
                return {};
            }
            if (host_visible)
            {
                void* p = nullptr;
                vkMapMemory(vk.device(), out.memory, 0, VK_WHOLE_SIZE, 0, &p);
                out.mapped = static_cast<uint8_t*>(p);
            }
            VkBufferDeviceAddressInfo bda{};
            bda.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
            bda.buffer = out.buffer;
            out.address = vkGetBufferDeviceAddress(vk.device(), &bda);
            return out;
        }

        void destroyBuffer(VkBackend& vk, const OwnedBuffer& b)
        {
            if (b.buffer != VK_NULL_HANDLE) vkDestroyBuffer(vk.device(), b.buffer, nullptr);
            vk.freeMemory(b.memory);
        }

        // Buffers reused across build_as commands: a buffer goes back to its pool once the submission that used it
        // has completed. Builds on several queues at once each take their own.
        class BufferPool
        {
        public:
            BufferPool(VkBackend& vk, VkBufferUsageFlags usage, bool host_visible, VkDeviceSize min_size)
                : vk_(vk), usage_(usage), host_visible_(host_visible), min_size_(min_size)
            {
            }
            BufferPool(const BufferPool&) = delete;
            BufferPool& operator=(const BufferPool&) = delete;

            ~BufferPool()
            {
                for (const Entry& e : free_) destroyBuffer(vk_, e.buffer);
            }

            struct Entry
            {
                OwnedBuffer buffer{};
                VkDeviceSize size{0};
            };

            // The smallest free buffer of at least `size` bytes, or a new one (sizes in powers of two).
            Entry take(VkDeviceSize size)
            {
                {
                    std::lock_guard lock(mutex_);
                    auto best = free_.end();
                    for (auto it = free_.begin(); it != free_.end(); ++it)
                    {
                        if (it->size >= size && (best == free_.end() || it->size < best->size))
                        {
                            best = it;
                        }
                    }
                    if (best != free_.end())
                    {
                        Entry e = *best;
                        free_bytes_ -= e.size;
                        free_.erase(best);
                        return e;
                    }
                }
                Entry e{};
                e.size = std::bit_ceil(std::max(size, min_size_));
                // Scratch and inputs are read many times per build: they belong in VRAM even when the title's own
                // allocations have filled the budget (a staging priority would place them in host memory then).
                e.buffer = createBuffer(vk_, e.size, usage_, host_visible_,
                                        host_visible_ ? memory_priority::kStaging : memory_priority::kCritical);
                if (e.buffer.buffer == VK_NULL_HANDLE || (host_visible_ && !e.buffer.mapped))
                {
                    destroyBuffer(vk_, e.buffer);
                    return {};
                }
                return e;
            }

            void give(const Entry& e)
            {
                std::lock_guard lock(mutex_);
                if (free_bytes_ + e.size > kKeepBytes)
                {
                    destroyBuffer(vk_, e.buffer);
                    return;
                }
                free_bytes_ += e.size;
                free_.push_back(e);
            }

        private:
            static constexpr VkDeviceSize kKeepBytes = VkDeviceSize{256} << 20;

            VkBackend& vk_;
            VkBufferUsageFlags usage_;
            bool host_visible_;
            VkDeviceSize min_size_;
            std::mutex mutex_{};
            std::vector<Entry> free_{};
            VkDeviceSize free_bytes_{0};
        };

        void barrier(VkCommandBuffer cb, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                     VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access)
        {
            VkMemoryBarrier2 mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask = src_stage;
            mb.srcAccessMask = src_access;
            mb.dstStageMask = dst_stage;
            mb.dstAccessMask = dst_access;
            VkDependencyInfo di{};
            di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            di.memoryBarrierCount = 1;
            di.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cb, &di);
        }

        // native_rt::takeStats(), summed over all queues.
        struct StatCounters
        {
            std::atomic<uint64_t> blas_builds{0}, blas_build_triangles{0}, blas_refits{0}, blas_refit_triangles{0},
                update_fallbacks{0}, tlas_builds{0}, tlas_instances{0}, compact_copies{0}, structures_created{0};
        };
        StatCounters g_stats{};

        constexpr VkPipelineStageFlags2 kBuildStage = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        constexpr VkAccessFlags2 kAsRead = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        constexpr VkAccessFlags2 kAsWrite = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;

        template <class... Args>
        void warnOnce(std::atomic<bool>& flag, const char* fmt, Args... args)
        {
            if (!flag.exchange(true))
            {
                AME_LOG_WARN("native_rt", fmt, args...);
            }
        }
    } // namespace

    // Guest memory for shadow tables that do not fit where the title put the structure: rehydrated BLASes, whose
    // blob the console builder sized, not our PrebuildInfo. Chunks are allocated on the title's threads
    // (reserveShadowSpace) and handed out to the builds as they execute.
    struct ShadowArena
    {
        struct Chunk
        {
            uint64_t va{0};
            RangeAllocator ranges;
        };
        struct Range
        {
            uint64_t va{0};
            uint64_t bytes{0};
        };

        std::mutex mutex{};
        std::vector<Chunk> chunks{};

        std::optional<Range> allocate(uint64_t bytes)
        {
            std::lock_guard lock(mutex);
            for (Chunk& c : chunks)
            {
                if (const auto at = c.ranges.allocate(bytes, kRaytracingAccelerationStructureByteAlignment))
                {
                    return Range{c.va + *at, bytes};
                }
            }
            return std::nullopt;
        }

        void free(const Range& r)
        {
            std::lock_guard lock(mutex);
            for (Chunk& c : chunks)
            {
                if (r.va >= c.va && r.va - c.va < c.ranges.size())
                {
                    c.ranges.free(r.va - c.va, r.bytes);
                    return;
                }
            }
        }

        uint64_t largestFree()
        {
            std::lock_guard lock(mutex);
            uint64_t largest = 0;
            for (const Chunk& c : chunks) largest = std::max(largest, c.ranges.largestFree());
            return largest;
        }
    };

    // One native acceleration structure, keyed in NativeRtState::structures by the guest VA the title built at.
    struct NativeAs
    {
        VkAccelerationStructureKHR handle{VK_NULL_HANDLE};
        OwnedBuffer storage{};
        VkDeviceAddress address{0};
        VkDeviceSize size{0};
        uint32_t type{0};
        VkBuildAccelerationStructureFlagsKHR flags{0};
        std::vector<uint32_t> primitives{}; // per geometry (BLAS) or {instances} (TLAS)
        uint64_t shadow_bytes{0};
        uint64_t guest_bytes{0}; // of the title's range at the key VA
        std::optional<ShadowArena::Range> relocated{}; // the shadow tables, when they are not at the key VA
        // Guest VAs in NativeRtState::structures that hold this structure: a COMPACT copy adds its destination
        // instead of cloning. Builds never change a structure held under more than one VA.
        uint32_t keys{0};
    };

    struct NativeRtState
    {
        VkBackend* vk{nullptr};
        std::mutex mutex{};
        bool tried{false};
        VkPipelineLayout layout{VK_NULL_HANDLE};
        VkShaderEXT shader{VK_NULL_HANDLE};
        std::map<uint64_t, std::shared_ptr<NativeAs>> structures{};
        // Scratch with the build inputs after it, and the instance pass's BLAS tables.
        std::shared_ptr<BufferPool> work_pool{};
        std::shared_ptr<BufferPool> table_pool{};
        std::shared_ptr<ShadowArena> arena{std::make_shared<ShadowArena>()};

        // Destroys `as` once the work submitted so far no longer uses it.
        void retire(std::shared_ptr<NativeAs> as)
        {
            if (!as)
            {
                return;
            }
            VkBackend* backend = vk;
            vk->retireAfterQueues([backend, as, arena = arena] {
                if (as->handle != VK_NULL_HANDLE)
                {
                    backend->vkDestroyAccelerationStructureKHR(backend->device(), as->handle, nullptr);
                }
                destroyBuffer(*backend, as->storage);
                if (as->relocated)
                {
                    arena->free(*as->relocated);
                }
            });
        }

        // Gives relocated shadow tables back once the work submitted so far no longer reads them.
        void retireRelocated(const ShadowArena::Range& r)
        {
            vk->retireAfterQueues([arena = arena, r] { arena->free(r); });
        }

        ~NativeRtState()
        {
            if (!vk)
            {
                return;
            }
            for (auto& [va, as] : structures)
            {
                if (--as->keys != 0)
                {
                    continue;
                }
                if (as->handle != VK_NULL_HANDLE)
                {
                    vk->vkDestroyAccelerationStructureKHR(vk->device(), as->handle, nullptr);
                }
                destroyBuffer(*vk, as->storage);
            }
            if (shader != VK_NULL_HANDLE) vk->destroyShader(shader);
            if (layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device(), layout, nullptr);
        }

        // Removes one VA of a structure; the structure goes with its last one.
        std::map<uint64_t, std::shared_ptr<NativeAs>>::iterator eraseLocked(
            std::map<uint64_t, std::shared_ptr<NativeAs>>::iterator it)
        {
            if (--it->second->keys == 0)
            {
                retire(it->second);
            }
            return structures.erase(it);
        }

        void setLocked(uint64_t va, std::shared_ptr<NativeAs> as)
        {
            if (auto it = structures.find(va); it != structures.end())
            {
                eraseLocked(it);
            }
            ++as->keys;
            structures.emplace(va, std::move(as));
        }

        // Entries other than `keep` whose shadow tables overlap [va, va + bytes): a build there replaced them.
        void dropOverlapsLocked(uint64_t va, uint64_t bytes, uint64_t keep)
        {
            auto it = structures.lower_bound(va);
            if (it != structures.begin())
            {
                --it;
            }
            while (it != structures.end() && it->first < va + bytes)
            {
                if (it->first != keep && it->first + std::max<uint64_t>(it->second->guest_bytes, 1u) > va)
                {
                    it = eraseLocked(it);
                    continue;
                }
                ++it;
            }
        }
    };

    void NativeRtStateDeleter::operator()(NativeRtState* state) const noexcept
    {
        delete state;
    }

    namespace
    {
        NativeRtState* nativeState(Device& dev)
        {
            if (!dev.vk || !dev.vk->rayQuery())
            {
                return nullptr;
            }
            std::lock_guard lock(dev.shader_mutex);
            if (!dev.native_rt)
            {
                dev.native_rt.reset(new NativeRtState{});
                dev.native_rt->vk = dev.vk.get();
            }
            NativeRtState& st = *dev.native_rt;
            if (st.tried)
            {
                return st.shader != VK_NULL_HANDLE ? &st : nullptr;
            }
            st.tried = true;
            VkBackend& vk = *dev.vk;
            st.work_pool = std::make_shared<BufferPool>(
                vk, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                false, VkDeviceSize{1} << 20);
            st.table_pool = std::make_shared<BufferPool>(vk, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true,
                                                         VkDeviceSize{64} << 10);
            const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PassConstants)};
            VkPipelineLayoutCreateInfo plci{};
            plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            plci.pushConstantRangeCount = 1;
            plci.pPushConstantRanges = &range;
            if (vkCreatePipelineLayout(vk.device(), &plci, nullptr, &st.layout) != VK_SUCCESS)
            {
                st.layout = VK_NULL_HANDLE;
                return nullptr;
            }
            VkShaderCreateInfoEXT si{};
            si.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
            si.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            si.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
            si.codeSize = sizeof(kNativeAsSpirv);
            si.pCode = kNativeAsSpirv;
            si.pName = "main";
            si.pushConstantRangeCount = 1;
            si.pPushConstantRanges = &range;
            if (VkResult r = vk.createShader(si, 0, &st.shader); r != VK_SUCCESS)
            {
                st.shader = VK_NULL_HANDLE;
                AME_LOG_ERROR("native_rt", "native_as.comp did not compile (%d): no native acceleration structures", r);
                return nullptr;
            }
            return &st;
        }

        void dispatchPass(VkBackend& vk, const NativeRtState& st, VkCommandBuffer cb, const PassConstants& pc,
                          uint32_t threads)
        {
            if (threads == 0)
            {
                return;
            }
            const uint32_t groups = (threads + kPassGroupSize - 1u) / kPassGroupSize;
            vkCmdPushConstants(cb, st.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            // native_as.comp flattens (x, y) with the x group count.
            vkCmdDispatch(cb, std::min(groups, kMaxGroupsX), (groups + kMaxGroupsX - 1u) / kMaxGroupsX, 1u);
        }

        // Writes `bytes` (a multiple of 4) at a resolved guest range, in pieces vkCmdUpdateBuffer takes.
        void updateGuest(VkCommandBuffer cb, const VkGpuRange& r, VkDeviceSize offset, const void* data, size_t bytes)
        {
            constexpr size_t kMaxUpdate = 65536;
            const auto* p = static_cast<const uint8_t*>(data);
            for (size_t done = 0; done < bytes; done += kMaxUpdate)
            {
                vkCmdUpdateBuffer(cb, r.buffer, r.offset + offset + done, std::min(kMaxUpdate, bytes - done), p + done);
            }
        }

        // The device address of guest [va, va + bytes) through one import, read from its dword-aligned start.
        std::optional<VkDeviceAddress> guestAddress(VkBackend& vk, uint64_t va, uint64_t bytes)
        {
            const uint64_t base = va & ~uint64_t{3};
            const auto r = vk.resolve(base, alignUp(va + bytes, 4u) - base);
            if (!r)
            {
                return std::nullopt;
            }
            return r->address + (va - base);
        }
    } // namespace

    namespace native_rt
    {
        uint32_t blasLeavesOffset(uint32_t geometries) noexcept
        {
            return static_cast<uint32_t>(alignUp(shadow::kHeaderBytes + uint64_t{geometries} * 4u, 64u));
        }

        uint64_t blasShadowBytes(uint32_t geometries, uint64_t triangles) noexcept
        {
            return blasLeavesOffset(geometries) + triangles * shadow::kLeafBytes;
        }

        uint64_t tlasShadowBytes(uint64_t instances) noexcept
        {
            return shadow::kHeaderBytes + instances * shadow::kInstanceBytes;
        }

        IndexEncoding indexEncoding(uint32_t dxgi) noexcept
        {
            // The DLL's BLAS build (sub_18001C460) maps these to LoadTriangles' index modes 1, 2 and 4.
            switch (dxgi)
            {
            case 57: return IndexEncoding::u16;    // R16_UINT
            case 42: return IndexEncoding::u32;    // R32_UINT
            case 53: return IndexEncoding::packed; // R16_TYPELESS
            default: return IndexEncoding::none;   // UNKNOWN: not indexed
            }
        }

        uint32_t triangleCount(const RaytracingGeometryDesc& g) noexcept
        {
            if (g.type != kRaytracingGeometryTypeTriangles)
            {
                return 0;
            }
            const bool indexed = indexEncoding(g.triangles.index_format) != IndexEncoding::none;
            return (indexed ? g.triangles.index_count : g.triangles.vertex_count) / 3u;
        }

        uint32_t vertexStride(const RaytracingGeometryTrianglesDesc& t) noexcept
        {
            return static_cast<uint32_t>(t.vertex_buffer.stride_in_bytes) & kStrideMask;
        }

        bool packedWindingFlip(const RaytracingGeometryTrianglesDesc& t) noexcept
        {
            return (t.vertex_buffer.stride_in_bytes & kPackedWindingFlip) != 0;
        }

        bool indexBytes(const RaytracingGeometryTrianglesDesc& t, uint32_t tris, uint64_t& bytes)
        {
            switch (indexEncoding(t.index_format))
            {
            case IndexEncoding::none: bytes = 0; return true;
            case IndexEncoding::u16: bytes = uint64_t{tris} * 6u; return true;
            case IndexEncoding::u32: bytes = uint64_t{tris} * 12u; return true;
            case IndexEncoding::packed: break;
            }
            uint64_t end = 0;
            uint32_t table_end = 0;
            const bool ok = walkPacked(t.index_buffer, tris, end, [&](uint32_t, const uint32_t (&at)[3]) {
                table_end = std::max({table_end, at[0] + 2u, at[1] + 2u, at[2] + 2u});
            });
            bytes = std::max<uint64_t>(end, table_end);
            return ok;
        }

        bool triangleIndices(const RaytracingGeometryTrianglesDesc& t, uint32_t tris, std::vector<uint32_t>& out)
        {
            out.clear();
            const IndexEncoding enc = indexEncoding(t.index_format);
            uint64_t bytes = 0;
            if (!indexBytes(t, tris, bytes))
            {
                return false;
            }
            const uint64_t stream = enc == IndexEncoding::packed ? t.index_buffer & ~uint64_t{3} : t.index_buffer;
            if (bytes != 0 && !xmemRangeMapped(stream, bytes))
            {
                return false;
            }
            out.reserve(uint64_t{tris} * 3u);
            const auto* p = reinterpret_cast<const uint8_t*>(stream);
            switch (enc)
            {
            case IndexEncoding::none:
                for (uint32_t i = 0; i < tris * 3u; ++i) out.push_back(i);
                return true;
            case IndexEncoding::u16:
            case IndexEncoding::u32:
            {
                const uint32_t size = static_cast<uint32_t>(enc) / 8u;
                for (uint32_t i = 0; i < tris * 3u; ++i)
                {
                    uint32_t v = 0;
                    std::memcpy(&v, p + uint64_t{i} * size, size);
                    out.push_back(v);
                }
                return true;
            }
            case IndexEncoding::packed: break;
            }
            const bool flip = packedWindingFlip(t);
            uint64_t read_end = 0;
            walkPacked(t.index_buffer, tris, read_end, [&](uint32_t, const uint32_t (&at)[3]) {
                uint16_t v[3];
                for (uint32_t k = 0; k < 3u; ++k) std::memcpy(&v[k], p + at[k], 2u);
                out.insert(out.end(), {v[flip ? 2u : 0u], v[1], v[flip ? 0u : 2u]});
            });
            return true;
        }

        bool available(const Device& dev) noexcept
        {
            return dev.vk && dev.vk->rayQuery();
        }

        void reserveShadowSpace(Device& dev, uint64_t bytes)
        {
            NativeRtState* st = bytes != 0 ? nativeState(dev) : nullptr;
            if (!st)
            {
                return;
            }
            // Headroom for other threads' reservations: the builds draw from the arena only when they execute.
            constexpr uint64_t kChunkBytes = 32ull << 20;
            constexpr uint64_t kHeadroom = 8ull << 20;
            const std::shared_ptr<ShadowArena> arena = st->arena;
            if (arena->largestFree() >= bytes + kHeadroom)
            {
                return;
            }
            const uint64_t size = alignUp(bytes + kHeadroom, kChunkBytes);
            void* mem = guestAlloc(size);
            if (!mem)
            {
                static std::atomic<bool> once{false};
                warnOnce(once, "no guest memory for %" PRIu64 " bytes of relocated shadow tables", size);
                return;
            }
            std::lock_guard lock(arena->mutex);
            arena->chunks.push_back({reinterpret_cast<uint64_t>(mem), RangeAllocator(size)});
        }

        bool recordBuild(CommandListObj& list, const AsBuildBatch& batch)
        {
            std::lock_guard lock(list.record_mutex);
            if (!list.open)
            {
                return false;
            }
            auto append = [&](const auto& v) {
                const auto* bytes = reinterpret_cast<const uint8_t*>(v.data());
                list.stream->data.insert(list.stream->data.end(), bytes, bytes + v.size() * sizeof(v[0]));
            };
            RecordedCommand cmd{.op = RecordedCommand::Kind::build_as};
            cmd.count = static_cast<uint32_t>(batch.records.size());
            cmd.index = static_cast<uint32_t>(batch.geometries.size());
            cmd.size = batch.postbuild.size();
            cmd.data_offset = static_cast<uint32_t>(list.stream->data.size());
            append(batch.records);
            append(batch.geometries);
            append(batch.postbuild);
            list.stream->commands.push_back(cmd);
            return true;
        }

        bool recordCopy(CommandListObj& list, GpuVa dst, GpuVa src, uint32_t mode)
        {
            std::lock_guard lock(list.record_mutex);
            if (!list.open)
            {
                return false;
            }
            list.stream->commands.push_back({.op = RecordedCommand::Kind::copy_as, .index = mode, .a = dst, .b = src});
            return true;
        }

        std::vector<uint32_t> asTableWords(Device& dev)
        {
            std::vector<shader::address_table_layout::Range> ranges;
            if (NativeRtState* st = dev.native_rt.get())
            {
                std::lock_guard lock(st->mutex);
                for (const auto& [va, as] : st->structures)
                {
                    if (as->type == kRaytracingTypeTopLevel)
                    {
                        ranges.push_back({va, as->shadow_bytes, as->address});
                    }
                }
            }
            return shader::address_table_layout::rangeTableWords(std::move(ranges));
        }

        ExecStats takeStats() noexcept
        {
            ExecStats out{};
            out.blas_builds = g_stats.blas_builds.exchange(0);
            out.blas_build_triangles = g_stats.blas_build_triangles.exchange(0);
            out.blas_refits = g_stats.blas_refits.exchange(0);
            out.blas_refit_triangles = g_stats.blas_refit_triangles.exchange(0);
            out.update_fallbacks = g_stats.update_fallbacks.exchange(0);
            out.tlas_builds = g_stats.tlas_builds.exchange(0);
            out.tlas_instances = g_stats.tlas_instances.exchange(0);
            out.compact_copies = g_stats.compact_copies.exchange(0);
            out.structures_created = g_stats.structures_created.exchange(0);
            return out;
        }

        uint64_t deviceAddressAt(Device& dev, GpuVa va)
        {
            NativeRtState* st = dev.native_rt.get();
            if (!st)
            {
                return 0;
            }
            std::lock_guard lock(st->mutex);
            const auto it = st->structures.find(va);
            return it != st->structures.end() ? it->second->address : 0u;
        }

        uint64_t shadowAddressAt(Device& dev, GpuVa va)
        {
            NativeRtState* st = dev.native_rt.get();
            if (!st)
            {
                return 0;
            }
            std::lock_guard lock(st->mutex);
            const auto it = st->structures.find(va);
            if (it == st->structures.end())
            {
                return 0;
            }
            return it->second->relocated ? it->second->relocated->va : va;
        }
    } // namespace native_rt

    namespace
    {
        using native_rt::AsBuildRecord;

        // A structure of one build_as command as it is being built.
        struct BuildJob
        {
            const AsBuildRecord* record{nullptr};
            std::shared_ptr<NativeAs> target{};
            std::shared_ptr<NativeAs> source{}; // update mode
            VkGpuRange shadow{};
            uint64_t shadow_bytes{0};
            bool relocate{false}; // the shadow tables do not fit at the record's dest
            std::vector<VkAccelerationStructureGeometryKHR> geometries{};
            std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges{};
            VkAccelerationStructureBuildGeometryInfoKHR info{};
            VkDeviceSize scratch_size{0};
            VkDeviceSize scratch_offset{0};
            VkDeviceSize input_offset{0}; // build vertices (BLAS) or instances (TLAS) in the inputs buffer
            uint64_t triangles{0};
        };

        std::shared_ptr<NativeAs> createStructure(VkBackend& vk, uint32_t type, VkDeviceSize size)
        {
            auto as = std::make_shared<NativeAs>();
            as->storage = createBuffer(vk, size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, false,
                                       memory_priority::kCritical);
            if (as->storage.buffer == VK_NULL_HANDLE)
            {
                return nullptr;
            }
            VkAccelerationStructureCreateInfoKHR ci{};
            ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
            ci.buffer = as->storage.buffer;
            ci.size = size;
            ci.type = type == kRaytracingTypeTopLevel ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
                                                      : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            if (vk.vkCreateAccelerationStructureKHR(vk.device(), &ci, nullptr, &as->handle) != VK_SUCCESS)
            {
                destroyBuffer(vk, as->storage);
                return nullptr;
            }
            VkAccelerationStructureDeviceAddressInfoKHR ai{};
            ai.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
            ai.accelerationStructure = as->handle;
            as->address = vk.vkGetAccelerationStructureDeviceAddressKHR(vk.device(), &ai);
            as->size = size;
            as->type = type;
            g_stats.structures_created.fetch_add(1, std::memory_order_relaxed);
            return as;
        }

        // The postbuild values of a structure whose shadow tables take `bytes`, written where the title asked.
        void writePostbuild(VkBackend& vk, VkCommandBuffer cb, const RaytracingPostbuildInfoDesc& p, uint64_t bytes,
                            uint64_t blas_pointers)
        {
            uint64_t words[2] = {bytes, 0u};
            size_t size = sizeof(uint64_t);
            switch (p.info_type)
            {
            case kRaytracingPostbuildCompactedSize:
            case kRaytracingPostbuildCurrentSize:
            case kRaytracingPostbuildToolsVisualization: break;
            case kRaytracingPostbuildSerialization:
                words[1] = blas_pointers;
                size = sizeof(RaytracingPostbuildSerializationDesc);
                break;
            default: {
                static std::atomic<bool> once{false};
                warnOnce(once, "postbuild info type 0x%X is not written", p.info_type);
                return;
            }
            }
            if (const auto r = vk.resolve(p.dest_buffer, size))
            {
                updateGuest(cb, *r, 0, words, size);
            }
        }
    } // namespace

    void Translation::buildAccelerationStructures(const Cmd& c, const CommandListStream& list)
    {
        NativeRtState* st = nativeState(dev);
        if (!st)
        {
            static std::atomic<bool> once{false};
            warnOnce(once, "build_as without native ray tracing support: skipped");
            return;
        }
        endRendering();
        const auto records = payload<AsBuildRecord>(list, c, c.count);
        std::vector<RaytracingGeometryDesc> geometries(c.index);
        std::memcpy(geometries.data(), list.data.data() + c.data_offset + c.count * sizeof(AsBuildRecord),
                    geometries.size() * sizeof(RaytracingGeometryDesc));
        std::vector<RaytracingPostbuildInfoDesc> postbuild(c.size);
        std::memcpy(postbuild.data(),
                    list.data.data() + c.data_offset + c.count * sizeof(AsBuildRecord) +
                        geometries.size() * sizeof(RaytracingGeometryDesc),
                    postbuild.size() * sizeof(RaytracingPostbuildInfoDesc));

        // The inputs (vertices, indices, instance descs) may come from GPU work recorded before the build.
        barrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT | kBuildStage,
                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | kAsRead |
                    kAsWrite);

        const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
        vk.vkCmdBindShadersEXT(cb, 1, &stage, &st->shader);
        // BLASes first: a TLAS of the same batch may instance them (the DLL orders them so too).
        for (const uint32_t level : {kRaytracingTypeBottomLevel, kRaytracingTypeTopLevel})
        {
            const bool tlas = level == kRaytracingTypeTopLevel;
            std::vector<BuildJob> jobs;
            for (const AsBuildRecord& r : records)
            {
                if (r.type != level)
                {
                    continue;
                }
                BuildJob job{};
                job.record = &r;
                for (uint32_t g = 0; !tlas && g < r.count; ++g)
                {
                    job.triangles += native_rt::triangleCount(geometries[r.first_geometry + g]);
                }
                job.shadow_bytes = tlas ? native_rt::tlasShadowBytes(r.count) : native_rt::blasShadowBytes(r.count, job.triangles);
                // Tables that do not fit the title's buffer go to the arena (resolved with the target below): past
                // its end lies whatever the title keeps there.
                job.relocate = job.shadow_bytes > r.capacity;
                const auto shadow_range =
                    job.relocate ? std::optional<VkGpuRange>{VkGpuRange{}} : vk.resolve(r.dest, job.shadow_bytes);
                if (!shadow_range || (r.dest & (kRaytracingAccelerationStructureByteAlignment - 1u)) != 0)
                {
                    static std::atomic<bool> once{false};
                    warnOnce(once, "acceleration structure at 0x%" PRIX64 " (%" PRIu64 " bytes) is not GPU-visible or "
                                   "not 256-byte aligned: not built",
                             r.dest, job.shadow_bytes);
                    continue;
                }
                job.shadow = *shadow_range;
                jobs.push_back(std::move(job));
            }
            if (jobs.empty())
            {
                continue;
            }

            // Sizes, targets and the inputs buffer layout.
            VkDeviceSize scratch_total = 0;
            VkDeviceSize input_total = 0;
            const VkDeviceSize scratch_align = vk.accelerationStructureScratchAlignment();
            for (BuildJob& job : jobs)
            {
                const AsBuildRecord& r = *job.record;
                if (tlas)
                {
                    VkAccelerationStructureGeometryKHR geo{};
                    geo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
                    geo.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
                    geo.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
                    job.geometries.push_back(geo);
                    job.ranges.push_back({r.count, 0, 0, 0});
                    job.input_offset = alignUp(input_total, 16u);
                    input_total = job.input_offset + uint64_t{r.count} * sizeof(VkAccelerationStructureInstanceKHR);
                }
                else
                {
                    job.input_offset = alignUp(input_total, 256u);
                    VkDeviceSize at = job.input_offset;
                    for (uint32_t g = 0; g < r.count; ++g)
                    {
                        const RaytracingGeometryDesc& d = geometries[r.first_geometry + g];
                        const uint32_t tris = native_rt::triangleCount(d);
                        VkAccelerationStructureGeometryKHR geo{};
                        geo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
                        // AABB geometries become empty triangle geometries, so geometry indices stay the title's.
                        geo.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                        geo.flags = geometryFlags(d.flags);
                        auto& t = geo.geometry.triangles;
                        t.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                        t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
                        t.vertexStride = 12;
                        t.maxVertex = tris != 0 ? tris * 3u - 1u : 0u;
                        t.indexType = VK_INDEX_TYPE_NONE_KHR;
                        job.geometries.push_back(geo);
                        job.ranges.push_back({tris, 0, 0, 0});
                        at += uint64_t{tris} * kBuildVertexBytes;
                    }
                    input_total = at;
                }
                std::vector<uint32_t> primitives;
                for (const auto& range : job.ranges) primitives.push_back(range.primitiveCount);

                VkAccelerationStructureBuildGeometryInfoKHR& info = job.info;
                info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
                info.type = tlas ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
                info.flags = buildFlags(r.flags);
                info.geometryCount = static_cast<uint32_t>(job.geometries.size());
                VkAccelerationStructureBuildSizesInfoKHR sizes{};
                sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
                info.pGeometries = job.geometries.data();
                vk.vkGetAccelerationStructureBuildSizesKHR(vk.device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                          &info, primitives.data(), &sizes);

                std::lock_guard lock(st->mutex);
                // An update needs the structure it updates, built for updates with the same inputs.
                if ((r.flags & kRaytracingBuildFlagPerformUpdate) != 0)
                {
                    const auto src = st->structures.find(r.source != 0 ? r.source : r.dest);
                    if (src != st->structures.end() &&
                        (src->second->flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) != 0 &&
                        src->second->primitives == primitives && src->second->type == r.type)
                    {
                        job.source = src->second;
                    }
                    else
                    {
                        g_stats.update_fallbacks.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                auto it = st->structures.find(r.dest);
                std::shared_ptr<NativeAs> target = it != st->structures.end() ? it->second : nullptr;
                const VkDeviceSize need = job.source ? job.source->size : sizes.accelerationStructureSize;
                if (target && (target->type != r.type || target->size < need || target->keys > 1))
                {
                    // A structure another VA still holds (a COMPACT copy's) stays as it is, so an update of it can
                    // read it as the source; one this was the last VA of goes.
                    if (job.source == target && target->keys == 1)
                    {
                        job.source = nullptr;
                    }
                    st->eraseLocked(it);
                    target = nullptr;
                }
                if (!target)
                {
                    target = createStructure(vk, r.type, need);
                    if (!target)
                    {
                        static std::atomic<bool> once{false};
                        warnOnce(once, "could not create a %" PRIu64 "-byte acceleration structure", uint64_t{need});
                        job.record = nullptr;
                        continue;
                    }
                    st->setLocked(r.dest, target);
                }
                if (job.relocate)
                {
                    if (!target->relocated || target->relocated->bytes < job.shadow_bytes)
                    {
                        const auto range = st->arena->allocate(job.shadow_bytes);
                        if (target->relocated && range)
                        {
                            st->retireRelocated(*target->relocated);
                            target->relocated.reset();
                        }
                        if (range)
                        {
                            target->relocated = range;
                        }
                    }
                    const auto shadow_range =
                        target->relocated ? vk.resolve(target->relocated->va, job.shadow_bytes) : std::nullopt;
                    if (!shadow_range)
                    {
                        static std::atomic<bool> once{false};
                        warnOnce(once, "no room for the %" PRIu64 "-byte shadow tables of the BLAS at 0x%" PRIX64
                                       " (%" PRIu64 " bytes there): not built",
                                 job.shadow_bytes, r.dest, r.capacity);
                        st->eraseLocked(st->structures.find(r.dest));
                        job.record = nullptr;
                        continue;
                    }
                    job.shadow = *shadow_range;
                }
                else if (target->relocated)
                {
                    st->retireRelocated(*target->relocated);
                    target->relocated.reset();
                }
                target->guest_bytes = job.relocate ? std::max<uint64_t>(r.capacity, 1u) : job.shadow_bytes;
                st->dropOverlapsLocked(r.dest, target->guest_bytes, r.dest);
                // A full build: the structure takes these inputs and flags from now on; an update keeps the
                // source's, which Vulkan requires of its destination.
                target->flags = job.source ? job.source->flags : info.flags;
                target->primitives = primitives;
                target->shadow_bytes = job.shadow_bytes;
                job.target = target;
                info.mode = job.source ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                                       : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
                info.flags = target->flags;
                info.srcAccelerationStructure = job.source ? job.source->handle : VK_NULL_HANDLE;
                info.dstAccelerationStructure = target->handle;
                job.scratch_size = job.source ? sizes.updateScratchSize : sizes.buildScratchSize;
                job.scratch_offset = alignUp(scratch_total, scratch_align);
                scratch_total = job.scratch_offset + job.scratch_size;
            }
            std::erase_if(jobs, [](const BuildJob& j) { return j.record == nullptr; });
            if (jobs.empty())
            {
                continue;
            }

            // Scratch and inputs are held until this submission completes. The scratch base is aligned up from the
            // buffer's address, so the inputs start past that slack.
            const VkDeviceSize inputs_at = alignUp(scratch_total + scratch_align, 256u);
            const BufferPool::Entry work_entry = st->work_pool->take(inputs_at + input_total);
            const OwnedBuffer& work = work_entry.buffer;
            if (work.buffer == VK_NULL_HANDLE)
            {
                static std::atomic<bool> once{false};
                warnOnce(once, "no memory for acceleration structure builds: skipped");
                continue;
            }
            completions.push_back([pool = st->work_pool, work_entry] { pool->give(work_entry); });
            const VkDeviceAddress scratch_base = alignUp(work.address, scratch_align);
            const VkDeviceAddress inputs_base = work.address + inputs_at;

            // Shadow headers (and the BLAS first-leaf table) by transfer, then the per-element passes.
            VkDeviceAddress table_address = 0;
            uint32_t table_entries = 0;
            for (BuildJob& job : jobs)
            {
                const AsBuildRecord& r = *job.record;
                x::XboxBvh4Header h{};
                h.flags = x::kVersion2403 | (tlas ? 0u : x::kHeaderBottomLevel);
                h.totalSizeIn64BNodes = static_cast<uint32_t>(alignUp(job.shadow_bytes, 64u) / 64u - 1u);
                h.numElements = tlas ? r.count : static_cast<uint32_t>(job.triangles);
                h.offsetToElements = tlas ? shadow::kHeaderBytes : native_rt::blasLeavesOffset(r.count);
                h.rootNodePtr = x::kInvalidNodePtr;
                h.compressionParams = x::kUnscaledPackedExponents;
                std::vector<uint32_t> words(sizeof(h) / 4u);
                std::memcpy(words.data(), &h, sizeof(h));
                uint32_t first = h.offsetToElements;
                for (uint32_t g = 0; !tlas && g < r.count; ++g)
                {
                    words.push_back(first);
                    first += native_rt::triangleCount(geometries[r.first_geometry + g]) * shadow::kLeafBytes;
                }
                // Zeros up to the first leaf: relocated tables start in reused arena memory.
                words.resize(h.offsetToElements / 4u, 0u);
                updateGuest(cb, job.shadow, 0, words.data(), words.size() * 4u);
                job.info.scratchData.deviceAddress = scratch_base + job.scratch_offset;
                if (tlas)
                {
                    job.geometries[0].geometry.instances.data.deviceAddress = inputs_base + job.input_offset;
                }
            }
            if (tlas)
            {
                // The native BLASes by guest VA, for the instance pass to look the title's BLAS pointers up in.
                struct BlasEntry
                {
                    uint64_t va;
                    uint64_t address;
                    uint64_t shadow; // the guest VA of its shadow tables, which instance nodes point lifted code at
                    uint64_t pad;
                };
                static_assert(sizeof(BlasEntry) == 32); // native_as.comp blasAddress
                std::vector<BlasEntry> blases;
                {
                    std::lock_guard lock(st->mutex);
                    for (const auto& [va, as] : st->structures)
                    {
                        if (as->type == kRaytracingTypeBottomLevel)
                        {
                            blases.push_back({va, as->address, as->relocated ? as->relocated->va : va, 0u});
                        }
                    }
                }
                const BufferPool::Entry table =
                    st->table_pool->take(std::max<size_t>(blases.size(), 1u) * sizeof(BlasEntry));
                if (table.buffer.buffer == VK_NULL_HANDLE)
                {
                    continue;
                }
                std::memcpy(table.buffer.mapped, blases.data(), blases.size() * sizeof(BlasEntry));
                table_entries = static_cast<uint32_t>(blases.size());
                table_address = table.buffer.address;
                completions.push_back([pool = st->table_pool, table] { pool->give(table); });
            }
            barrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
            for (BuildJob& job : jobs)
            {
                const AsBuildRecord& r = *job.record;
                if (tlas)
                {
                    const auto descs = guestAddress(vk, r.instances, uint64_t{r.count} * sizeof(RaytracingInstanceDesc));
                    if (r.count != 0 && !descs)
                    {
                        static std::atomic<bool> once{false};
                        warnOnce(once, "TLAS instance descs at 0x%" PRIX64 " are not GPU-visible", r.instances);
                        job.ranges[0].primitiveCount = 0;
                        continue;
                    }
                    PassConstants pc{};
                    pc.addr[0] = descs.value_or(0u);
                    pc.addr[1] = inputs_base + job.input_offset;
                    pc.addr[2] = job.shadow.address + shadow::kHeaderBytes;
                    pc.addr[3] = job.shadow.address + offsetof(x::XboxBvh4Header, rootNodePtr);
                    pc.addr[4] = table_address;
                    pc.u[0] = r.count;
                    pc.u[1] = table_entries;
                    pc.mode = kModeInstances;
                    dispatchPass(vk, *st, cb, pc, r.count);
                    continue;
                }
                VkDeviceSize vertices = inputs_base + job.input_offset;
                uint32_t leaf = native_rt::blasLeavesOffset(r.count);
                for (uint32_t g = 0; g < r.count; ++g)
                {
                    const RaytracingGeometryDesc& d = geometries[r.first_geometry + g];
                    const uint32_t tris = native_rt::triangleCount(d);
                    job.geometries[g].geometry.triangles.vertexData.deviceAddress = vertices;
                    const auto& t = d.triangles;
                    const native_rt::IndexEncoding enc = native_rt::indexEncoding(t.index_format);
                    const uint32_t vbytes = vertexBytes(t.vertex_format);
                    const uint64_t vcount = enc != native_rt::IndexEncoding::none ? t.vertex_count : uint64_t{tris} * 3u;
                    uint64_t ibytes = 0;
                    const bool ib_read = tris == 0 || native_rt::indexBytes(t, tris, ibytes);
                    const uint64_t ib_va =
                        enc == native_rt::IndexEncoding::packed ? t.index_buffer & ~uint64_t{3} : t.index_buffer;
                    const auto ib = !ib_read      ? std::nullopt
                                    : ibytes != 0 ? guestAddress(vk, ib_va, ibytes)
                                                  : std::optional<VkDeviceAddress>{0u};
                    // Quantized positions are scaled by a header the title keeps right before the vertices.
                    const uint64_t vhead = t.vertex_format == kFormatQuantizedPositions ? kQuantizedHeaderBytes : 0u;
                    const auto vb = vcount != 0 ? guestAddress(vk, t.vertex_buffer.start_address - vhead,
                                                               vhead + (vcount - 1u) * native_rt::vertexStride(t) + vbytes)
                                                : std::nullopt;
                    const auto xf = t.transform3x4 != 0 ? guestAddress(vk, t.transform3x4, 48u)
                                                        : std::optional<VkDeviceAddress>{0u};
                    if (tris != 0 && (!ib || !vb || !xf || vbytes == 0))
                    {
                        static std::atomic<bool> once{false};
                        warnOnce(once, "BLAS 0x%" PRIX64 " geometry %u (vertex format %u, index format %u) is not "
                                       "readable: built empty",
                                 r.dest, g, t.vertex_format, t.index_format);
                        job.ranges[g].primitiveCount = 0;
                    }
                    else if (tris != 0)
                    {
                        PassConstants pc{};
                        pc.addr[0] = *ib;
                        pc.addr[1] = *vb + vhead;
                        pc.addr[2] = *xf;
                        pc.addr[3] = job.shadow.address + leaf;
                        pc.addr[4] = vertices;
                        pc.u[0] = static_cast<uint32_t>(t.vertex_buffer.stride_in_bytes);
                        pc.u[1] = static_cast<uint32_t>(enc);
                        pc.u[2] = t.vertex_format;
                        pc.u[3] = tris;
                        pc.u[4] = (g << x::kGeometryIndexShift) |
                                  ((d.flags & kRaytracingGeometryFlagOpaque) != 0 ? x::kGeometryFlagOpaque : 0u);
                        pc.u[5] = static_cast<uint32_t>(vcount);
                        pc.mode = kModeTriangles;
                        dispatchPass(vk, *st, cb, pc, tris);
                    }
                    vertices += uint64_t{tris} * kBuildVertexBytes;
                    leaf += tris * shadow::kLeafBytes;
                }
            }
            uint64_t primitives = 0;
            for (const BuildJob& job : jobs)
            {
                const uint64_t n = tlas ? job.ranges[0].primitiveCount : job.triangles;
                primitives += n;
                if (tlas)
                {
                    g_stats.tlas_builds.fetch_add(1, std::memory_order_relaxed);
                    g_stats.tlas_instances.fetch_add(n, std::memory_order_relaxed);
                }
                else
                {
                    (job.source ? g_stats.blas_refits : g_stats.blas_builds).fetch_add(1, std::memory_order_relaxed);
                    (job.source ? g_stats.blas_refit_triangles : g_stats.blas_build_triangles)
                        .fetch_add(n, std::memory_order_relaxed);
                }
            }
            // AME_GPU_PROFILE: the passes and the driver's builds apart from the rest of build_as.
            const auto profilePart = [&](uint8_t op) {
                if (profile)
                {
                    gpuProfileMark(*profile, cb,
                                   {.op = op,
                                    .dims = {static_cast<uint32_t>(std::min<uint64_t>(primitives, UINT32_MAX)),
                                             static_cast<uint32_t>(jobs.size()), 1u}});
                }
            };
            profilePart(kGpuProfileAsPasses);
            barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT, kBuildStage,
                    VK_ACCESS_2_SHADER_READ_BIT | kAsRead | kAsWrite);

            std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos;
            std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> range_ptrs;
            for (BuildJob& job : jobs)
            {
                job.info.pGeometries = job.geometries.data();
                infos.push_back(job.info);
                range_ptrs.push_back(job.ranges.data());
            }
            vk.vkCmdBuildAccelerationStructuresKHR(cb, static_cast<uint32_t>(infos.size()), infos.data(),
                                                   range_ptrs.data());
            profilePart(tlas ? kGpuProfileAsTlas : kGpuProfileAsBlas);
            for (const BuildJob& job : jobs)
            {
                const AsBuildRecord& r = *job.record;
                for (uint32_t p = 0; p < r.num_postbuild; ++p)
                {
                    writePostbuild(vk, cb, postbuild[r.first_postbuild + p], job.shadow_bytes, tlas ? r.count : 0u);
                }
            }
            // The TLAS phase reads the BLASes; whatever follows traces or copies the results.
            barrier(cb, kBuildStage | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    kAsWrite | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        }
        copies_written = false;
    }

    void Translation::copyAccelerationStructure(const Cmd& c)
    {
        NativeRtState* st = nativeState(dev);
        // The DLL implements COMPACT only; the other modes are no-ops there too.
        if (!st || c.index != kRaytracingCopyModeCompact)
        {
            return;
        }
        if (c.a == c.b)
        {
            return;
        }
        endRendering();
        uint64_t shadow_bytes = 0;
        {
            std::lock_guard lock(st->mutex);
            const auto it = st->structures.find(c.b);
            if (it == st->structures.end())
            {
                static std::atomic<bool> once{false};
                warnOnce(once, "COMPACT copy from 0x%" PRIX64 ", which holds no native acceleration structure", c.b);
                return;
            }
            const std::shared_ptr<NativeAs> src = it->second;
            if (src->relocated)
            {
                // The title sized the destination from a size we never reported (rehydrated BLASes have no
                // postbuild queries): the tables would not fit there either.
                static std::atomic<bool> once{false};
                warnOnce(once, "COMPACT copy from 0x%" PRIX64 ", whose shadow tables are relocated: not copied", c.b);
                return;
            }
            // The destination shares the source's structure (no smaller size to compact to without reading a
            // query back first); builds at either VA then make their own (see `keys`).
            shadow_bytes = src->shadow_bytes;
            st->setLocked(c.a, src);
            st->dropOverlapsLocked(c.a, shadow_bytes, c.a);
        }
        g_stats.compact_copies.fetch_add(1, std::memory_order_relaxed);
        barrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const auto from = vk.resolve(c.b, shadow_bytes);
        const auto to = vk.resolve(c.a, shadow_bytes);
        if (from && to)
        {
            const VkBufferCopy region{from->offset, to->offset, shadow_bytes};
            vkCmdCopyBuffer(cb, from->buffer, to->buffer, 1, &region);
        }
        barrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        copies_written = false;
    }
} // namespace ame::xbox::d3d12
