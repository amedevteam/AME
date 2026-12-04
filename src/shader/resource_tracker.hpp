#pragma once

#include "shader/gfx10_isa.hpp"
#include "shader/xbox_container.hpp"

#include <algorithm>
#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace ame::shader
{
    enum class ResourceKind : uint8_t
    {
        unknown = 0,
        ssbo_ro,
        ssbo_rw,
        storage_image,        // UAV texture (OpImageRead/Write/atomics)
        sampled_image,        // SRV texture (OpImageFetch/Sample/Gather/Query)
        sampler,              // S# (VkSampler)
        uniform_texel_buffer, // Typed SRV buffer whose V# format is only known at runtime
        storage_texel_buffer, // Typed UAV buffer whose V# format is only known at runtime
    };

    // Matches the MIMG DIM field encoding.
    enum class ImageDim : uint8_t
    {
        d1 = 0,
        d2 = 1,
        d3 = 2,
        cube = 3,
        d1_array = 4,
        d2_array = 5,
        d2_msaa = 6,
        d2_msaa_array = 7,
    };

    // SPIR-V sampled type of an image / texel buffer view. The T#/V# format is runtime state, so the runtime
    // must create views whose numeric format class matches this.
    enum class SampledType : uint8_t
    {
        f32,
        u32,
        i32,
    };

    constexpr bool isImageKind(ResourceKind k) noexcept
    {
        return k == ResourceKind::storage_image || k == ResourceKind::sampled_image;
    }

    constexpr bool isTexelBufferKind(ResourceKind k) noexcept
    {
        return k == ResourceKind::uniform_texel_buffer || k == ResourceKind::storage_texel_buffer;
    }

    // FSSM root-layout entry types (RootLayoutEntry::root_type), recovered from the shaders.rpf corpus: each says
    // what the user-data dwords at first_user_data_dword hold when the wave starts.
    namespace root_entry
    {
        constexpr uint32_t constants = 0;     // user_sgprs root 32-bit constants
        constexpr uint32_t descriptor = 1;    // root CBV/SRV/UAV: 64-bit VA in two dwords
        constexpr uint32_t table = 3;         // one range of a descriptor table: 32-bit table address
        constexpr uint32_t static_sampler = 4; // no user data (the S# is built into the code)
        constexpr uint32_t resource_heap = 5; // 32-bit address of the bound CBV/SRV/UAV heap (dynamic indexing)
        constexpr uint32_t sampler_heap = 6;  // 32-bit address of the bound sampler heap
    } // namespace rootEntry

    // Where a fallback binding's descriptor SGPRs came from (why the tracker could not resolve it).
    enum class FallbackSource : uint8_t
    {
        none = 0,
        unknown,          // computed value (ALU result, merge of different provenances)
        loaded,           // read from memory by s_load / s_buffer_load (descriptor stored in a buffer)
        driver_user_data, // user data without a root-layout entry (driver-internal tables)
        root_pointer,     // a root VA / table address combined with a non-constant offset
    };

    // Whole-heap bindless layout: bindless arrays live in dedicated persistent descriptor sets backed by an interned
    // device-wide descriptor pool, indexed through a per-heap uint32 indirection SSBO in Set 0 (element 0 = permanent
    // null descriptor). Compute keeps sets 1 and 2; graphics remaps them to sets 3 and 4 behind the per-stage sets.
    namespace bindless_layout
    {
        constexpr uint32_t kResourceSet = 1;
        constexpr uint32_t kSamplerSet = 2;

        // Bindings inside kResourceSet (multiple SPIR-V image dims / numeric classes alias the same binding).
        constexpr uint32_t kBindingSampledImage = 0;
        constexpr uint32_t kBindingStorageImage = 1;
        constexpr uint32_t kBindingStorageBuffer = 2;
        constexpr uint32_t kBindingUniformTexelBuffer = 3;
        constexpr uint32_t kBindingStorageTexelBuffer = 4;
        constexpr uint32_t kBindingTypedTable = 5; // 4-dword V# metadata per interned resource pool slot

        // Binding inside kSamplerSet.
        constexpr uint32_t kBindingSampler = 0;

        // Per-heap indirection SSBO (Set 0): 4-word header [base_va, num_descriptors, pool_max_index, 0], followed by
        // one uint32 interned pool slot per guest heap slot (0 = permanent null descriptor).
        constexpr uint32_t kIndirHeaderWords = 4;
        constexpr uint32_t kResourceSlotShift = 5; // 32-byte CBV/SRV/UAV heap slot
        constexpr uint32_t kSamplerSlotShift = 4;  // 16-byte sampler heap slot

        // Default interned pool capacities (well within Vulkan descriptor set limits on RTX and Radeon).
        constexpr uint32_t kDefaultResourcePoolSlots = 131072;
        constexpr uint32_t kDefaultSamplerPoolSlots = 2048;

        constexpr uint32_t bindingForKind(ResourceKind k) noexcept
        {
            switch (k)
            {
            case ResourceKind::sampled_image: return kBindingSampledImage;
            case ResourceKind::storage_image: return kBindingStorageImage;
            case ResourceKind::uniform_texel_buffer: return kBindingUniformTexelBuffer;
            case ResourceKind::storage_texel_buffer: return kBindingStorageTexelBuffer;
            case ResourceKind::sampler: return kBindingSampler;
            default: return kBindingStorageBuffer;
            }
        }
    } // namespace bindless_layout

    struct ResourceBinding
    {
        uint32_t binding{0};
        ResourceKind kind{ResourceKind::ssbo_rw};
        uint32_t stride_bytes{0};       // Structured buffer stride (0 = raw byte-addressed)
        // FSSM user-data dword (not SGPR: merged stages start their user data at s8) holding the table / heap
        // address or the root descriptor VA.
        uint8_t user_data_dword{0};
        uint32_t table_offset_bytes{0}; // Byte offset in descriptor table, or from the root descriptor VA
        uint8_t descriptor_dwords{4};   // 4 for V#/S#, 8 for T#
        bool is_oracle_builtin{false};  // True for oracle binding 0 (in_buf) / binding 1 (out_buf)
        bool is_fallback{false};        // Descriptor could not be traced to a root table / oracle VA
        FallbackSource fallback{FallbackSource::none};
        // A buffer at the root descriptor VA in user_data_dword (+ table_offset_bytes), not a descriptor in memory.
        bool is_root_descriptor{false};
        ImageDim dim{ImageDim::d2};
        SampledType stype{SampledType::f32};
        bool atomic_image{false};       // Storage image used by image_atomic_* (declared R32ui/R32i)
        bool atomic64{false};           // atomic_image of 64-bit atomics: declared R64ui, bound as an R64_UINT view
        // Sampled with a depth comparison (image_sample_c* / image_gather4_c*): a depth/stencil resource is viewed
        // as itself, since no colour format (its planes) supports comparison sampling.
        bool depth_compare{false};
        // Bindless descriptor array (dynamic descriptor offset, e.g. from a v_readfirstlane waterfall):
        // the binding is an unsized array whose element i lives at table_offset_bytes + i * array_stride_bytes.
        bool is_array{false};
        uint32_t array_stride_bytes{0};
        // Guest VA -> device address translation table for raw global addresses (address_table_layout); the
        // runtime binds it as a read-only storage buffer.
        bool is_address_table{false};
        // TLAS guest VA -> acceleration structure device address table of natively traced ray queries
        // (TargetFeatures::rt_native, addAsTableBinding), in address_table_layout: an entry's base is the XDXR
        // header address and its delta maps it to the VkAccelerationStructureKHR's device address. Read-only
        // storage buffer.
        bool is_as_table{false};
        // Runtime-format typed buffer lowered to a storage buffer (lowerTypedBuffersToStorage), a storage buffer
        // with runtime_stride or one with offset_entry: the V# words of element i are entry typed_table_slot + i of
        // the typed buffer table. UINT32_MAX otherwise.
        uint32_t typed_table_slot{UINT32_MAX};
        // A table descriptor whose words the program computes with (InstResourceInfo::loads_descriptor_words): the
        // runtime copies them, as it reads them to bind the descriptor, into typed buffer table entries
        // words_table_slot.. (descriptor_dwords words), and the fetch reads them there. UINT32_MAX otherwise.
        uint32_t words_table_slot{UINT32_MAX};
        // Storage buffer indexed (idxen) by a stride only its V# holds. Unless it has offset_entry, its table entries
        // carry byte offset 0: the runtime binds the V# base as is.
        bool runtime_stride{false};
        // Bound from the aligned address at or below its V# base (TargetFeatures::ssbo_offset_entries,
        // assignOffsetEntries): word 3 of its table entry (typed_table_slot, or the heap typed table for an array)
        // holds the bytes between the two, which every access adds.
        bool offset_entry{false};
        bool is_typed_buffer_table{false};
        bool is_bindless_resource_indir{false}; // Set 0 SSBO: resource heap slot -> interned pool slot table
        bool is_bindless_sampler_indir{false};  // Set 0 SSBO: sampler heap slot -> interned pool slot table
        bool uses_heap_typed_table{false};      // Bindless typed / runtime-stride buffer reading kBindingTypedTable
        bool has_inline_desc{false};            // Descriptor built from compile-time constants (e.g. static sampler)
        std::array<uint32_t, 8> inline_desc{};
        std::string debug_name{};
    };

    struct InstResourceInfo
    {
        uint32_t binding{0};
        ResourceKind kind{ResourceKind::ssbo_rw};
        uint32_t stride_bytes{0};
        bool is_descriptor_fetch{false}; // True => elide s_load_dwordx4/x8 in SPIR-V
        // Descriptor fetch whose words the program also computes with: besides binding the descriptor, the emitter
        // loads the words into the SGPRs through the address table.
        bool loads_descriptor_words{false};
        bool resolved{false};
        // GLOBAL access whose base has no binding (a raw 64-bit VGPR address, or an SGPR base of unknown
        // provenance): the address is translated through the plan's address table. `resolved` stays false.
        bool raw_address{false};
        // GLOBAL load whose address is always derived from s_getpc_b64: a constant table inside the program, read
        // from the embedded code words (other addresses read 0) without the address table.
        bool code_address{false};

        // MIMG sample/gather/get_lod: sampler binding.
        bool has_sampler{false};
        uint32_t sampler_binding{0};

        // MUBUF typed access: V# word3 when it is a compile-time constant (inline V#).
        bool buf_word3_known{false};
        uint32_t buf_word3{0};

        // Bindless array access: element index = SGPR value >> index_shift.
        bool indexed{false};
        uint8_t index_sgpr{0};
        uint8_t index_shift{0};
        bool index_non_uniform{false};
        bool sampler_indexed{false};
        uint8_t sampler_index_sgpr{0};
        uint8_t sampler_index_shift{0};
    };

    // An SGPR the program reads with its initial value, which the runtime supplies as user-data dword `dword`
    // (a root constant).
    struct UserDataRead
    {
        uint8_t sgpr{0};
        uint8_t dword{0};
    };

    // The address table binding: a std430 `uint words[]` holding `count` at word 0 (word 1 is padding), the device
    // address of the miss log (0 = none) at words 2-3, then per entry 6 words: guest base lo/hi, guest end lo/hi
    // (exclusive) and (device address - guest base) lo/hi. Entries are sorted by base and disjoint. A guest address
    // outside every entry reads as 0 and drops writes.
    //
    // AME_ADDRESS_MISSES=1 (translator): each such access also counts itself in the miss log: word 0 counts misses
    // at 64 KiB and above, word 1 those below (a null base plus an offset), word 2 those of programs that found no
    // bucket. From byte 16, kMissPrograms MissBuckets count misses per program: a program takes the first of up to
    // kMissProbes buckets, starting from its code hash, whose key is 0 or its own.
    namespace address_table_layout
    {
        constexpr uint32_t kHeaderWords = 4;
        constexpr uint32_t kEntryWords = 6;
        constexpr uint32_t kMissPrograms = 4096;
        constexpr uint32_t kMissProbes = 16;

        struct MissBucket
        {
            uint32_t key; // missKey(program), 0 while free
            uint32_t program_lo;
            uint32_t program_hi;
            uint32_t misses;     // at 64 KiB and above
            uint32_t null_bases; // below 64 KiB
            uint32_t sample_lo;  // guest address of one of `misses`
            uint32_t sample_hi;
            uint32_t pad;
        };
        constexpr uint32_t kMissBucketWords = sizeof(MissBucket) / 4u;
        constexpr uint32_t kMissLogBytes = 16u + sizeof(MissBucket) * kMissPrograms;
        static_assert((kMissPrograms & (kMissPrograms - 1u)) == 0u);

        constexpr uint32_t missKey(uint64_t program)
        {
            const uint32_t k = static_cast<uint32_t>(program) ^ static_cast<uint32_t>(program >> 32);
            return k != 0u ? k : 1u;
        }

        // One entry: guest [va, va + bytes) at `device_address`.
        struct Range
        {
            uint64_t va{0};
            uint64_t bytes{0};
            uint64_t device_address{0};
        };
        // The table as the lookup reads it: the entry count, then (base, end, device_address - base) per entry in
        // base order. Room for one entry even when empty, since the lookup reads entry 0 regardless.
        inline std::vector<uint32_t> rangeTableWords(std::vector<Range> ranges)
        {
            std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) { return a.va < b.va; });
            std::vector<uint32_t> words{static_cast<uint32_t>(ranges.size()), 0u, 0u, 0u};
            for (const Range& r : ranges)
            {
                for (const uint64_t v : {r.va, r.va + r.bytes, r.device_address - r.va})
                {
                    words.push_back(static_cast<uint32_t>(v));
                    words.push_back(static_cast<uint32_t>(v >> 32));
                }
            }
            words.resize(std::max<size_t>(words.size(), kHeaderWords + kEntryWords), 0u);
            return words;
        }
    } // namespace address_table_layout

    // The typed buffer table binding: a std430 uint array of kEntryWords per entry, one entry per lowered
    // typed buffer element. An entry holds V# words 1..3 and the base byte offset from the bound storage
    // buffer. An all-zero entry has no records: loads read 0 and stores are dropped.
    namespace typed_buffer_table_layout
    {
        constexpr uint32_t kEntryWords = 4;
        // The GFX10 buffer formats the in-shader conversion handles: those of D3D12 typed buffer views (every DXGI
        // format d3d12_xs maps to a V# format). Others read 0 and drop stores; each extra format costs code in
        // every module with such an access.
        constexpr uint8_t kFormats[] = {1,  2,  5,  6,  7,  8,  11, 12, 13, 14, 15, 18, 19, 20, 21, 22, 23, 24, 27, 28, 29,
                                        36, 50, 54, 56, 57, 60, 61, 62, 63, 64, 65, 66, 69, 70, 71, 72, 73, 74, 75, 76, 77};
    } // namespace typed_buffer_table_layout

    // Typed buffer table entries that hold a binding's descriptor words (ResourceBinding::words_table_slot).
    uint32_t descriptorWordEntries(const ResourceBinding& b) noexcept;

    struct ResourcePlan
    {
        bool oracle_abi{true};
        bool tgid_y_en{false};
        bool tgid_z_en{false};
        std::vector<ResourceBinding> bindings{};
        // Root constants the program reads, sorted by SGPR. The emitter loads them from the user-data push-constant
        // block (CompileOptions::user_data_offset_dwords) at entry.
        std::vector<UserDataRead> user_data{};
        std::unordered_map<size_t, InstResourceInfo> inst_map{};
        // Offsets of v_readfirstlane_b32 instructions recognized as the head of a non-uniform descriptor
        // waterfall loop; they are lowered as per-lane identity so the loop body runs once per lane.
        std::vector<size_t> waterfall_readfirstlanes{};
        // Offsets of the s_cbranch_execnz closing such a loop when it is one block whose back edge the identity
        // lowering never takes (singleTripLatch); the emitter drops that edge, so the driver sees no loop.
        std::vector<size_t> single_trip_branches{};

        const InstResourceInfo* findInst(size_t offset_bytes) const noexcept;
        const ResourceBinding* findBinding(uint32_t binding) const noexcept;
        const ResourceBinding* addressTable() const noexcept;
        const ResourceBinding* asTable() const noexcept;
        const ResourceBinding* typedBufferTable() const noexcept;
        const ResourceBinding* bindlessResourceIndir() const noexcept;
        const ResourceBinding* bindlessSamplerIndir() const noexcept;
        bool hasBindlessResources() const noexcept;
        bool hasBindlessSamplers() const noexcept;
        bool usesHeapTypedTable() const noexcept;
        // Entries of the per-draw typed buffer table (0 without one; bindless arrays use the heap typed table).
        uint32_t typedTableEntries() const noexcept;
        // The binding whose words_table_slot entries a descriptor fetch of `dwords` dwords reads its words from,
        // null when the fetch reads them from guest memory (or does not load them).
        const ResourceBinding* descriptorWordsBinding(const InstResourceInfo& info, uint32_t dwords) const noexcept;
        bool isWaterfallReadfirstlane(size_t offset_bytes) const noexcept;
    };

    // Dataflow analysis over decoded GFX10.3 instructions and optional FSSM root metadata. Resolves SGPR
    // descriptors (oracle VAs, root tables and heaps, root descriptor VAs, inline/loaded V#, T# and S#) to
    // Vulkan bindings and finds the root constants the program reads.
    ResourcePlan analyzeResources(std::span<const gfx10::Instruction> insts,
                                    std::span<const RootLayoutEntry> root_layout = {},
                                    std::span<const UsedResourceEntry> used_resources = {},
                                    uint32_t compute_pgm_rsrc2 = 0, uint8_t user_sgpr_base = 0);

    // For targets without texel buffers (TargetFeatures::texel_buffers): turns the uniform / storage texel buffer
    // bindings into read-only / read-write storage buffers with typed buffer table slots and appends the table
    // binding. The emitter and the runtime must see the same plan; applying it again changes nothing.
    void lowerTypedBuffersToStorage(ResourcePlan& plan);

    // For targets whose storage buffer offsets must be aligned (TargetFeatures::ssbo_offset_entries): gives every
    // storage-buffer binding the runtime fills from a descriptor (table, heap, root descriptor or inline V#)
    // offset_entry and a typed buffer table entry, appending the table binding when needed. Runs after
    // lowerTypedBuffersToStorage; applying it again changes nothing.
    void assignOffsetEntries(ResourcePlan& plan);

    // Appends the is_as_table binding after the plan's highest binding (or returns the one it has) and returns its
    // number. The emitter and the runtime call it on the same plan, so both see the same binding.
    uint32_t addAsTableBinding(ResourcePlan& plan);

    // Image bindings (bits by binding number) declared with a given sampled type. MIMG data conversion follows the
    // T# format at run time, but a Vulkan view's numeric class must match the declared type, and no float view keeps
    // the bits of an 8- or 16-bit integer texel (nor an integer view the value of a normalized or 16-bit float one):
    // the translation declares each binding of imageClassBindings with the class the program uses its texels as
    // (inferImageClasses), and the runtime translates a variant naming the bindings whose bound descriptor has a
    // format of the other class.
    struct ImageClasses
    {
        uint64_t u32{0};
        uint64_t i32{0};
        uint64_t f32{0}; // only meaningful as an override of an inferred integer class
        bool empty() const noexcept { return (u32 | i32 | f32) == 0u; }
        bool operator==(const ImageClasses&) const = default;
        auto operator<=>(const ImageClasses&) const = default;
    };

    // The image bindings whose sampled type may follow the bound descriptor's numeric class: single (not bindless)
    // non-atomic images below binding 64 that no instruction samples, gathers or takes a LOD of through a sampler
    // (integer views cannot be filtered) and that are not compared.
    uint64_t imageClassBindings(const ResourcePlan& plan);

    // Declares the bindings in `classes` (restricted to imageClassBindings) with that class's sampled type.
    void applyImageClasses(ResourcePlan& plan, const ImageClasses& classes);
} // namespace ame::shader
