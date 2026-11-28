#pragma once

#include "shader/gfx10_isa.hpp"
#include "shader/xbox_container.hpp"

#include <array>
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

    // A bindless array (ResourceBinding::is_array) binds the first kBindlessArrayElements elements of its table or
    // heap, then one null descriptor. The translated code clamps element indices to that null element: a console
    // heap index past the window would otherwise read descriptors from beyond the set, and the GPU faults on the
    // addresses in them.
    constexpr uint32_t kBindlessArrayElements = 256;
    constexpr uint32_t kBindlessArrayDescriptors = kBindlessArrayElements + 1;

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
        // Bindless descriptor array (dynamic descriptor offset, e.g. from a v_readfirstlane waterfall):
        // the binding is an unsized array whose element i lives at table_offset_bytes + i * array_stride_bytes.
        bool is_array{false};
        uint32_t array_stride_bytes{0};
        // Guest VA -> device address translation table for raw global addresses (address_table_layout); the
        // runtime binds it as a read-only storage buffer.
        bool is_address_table{false};
        // Runtime-format typed buffer lowered to a storage buffer (lowerTypedBuffersToStorage), or a storage
        // buffer with runtime_stride: the V# words of element i are entry typed_table_slot + i of the typed buffer
        // table. UINT32_MAX otherwise.
        uint32_t typed_table_slot{UINT32_MAX};
        // Storage buffer indexed (idxen) by a stride only its V# holds. Its table entries carry byte offset 0: the
        // runtime binds the V# base as is.
        bool runtime_stride{false};
        bool is_typed_buffer_table{false};
        bool has_inline_desc{false};    // Descriptor built from compile-time constants (e.g. static sampler)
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

    // The address table binding: a std430 `uint words[]` holding `count` at word 0 (word 1 is padding), then per
    // entry 6 words: guest base lo/hi, guest end lo/hi (exclusive) and (device address - guest base) lo/hi. Entries
    // are sorted by base and disjoint. A guest address outside every entry reads as 0 and drops writes.
    namespace address_table_layout
    {
        constexpr uint32_t kHeaderWords = 2;
        constexpr uint32_t kEntryWords = 6;
    } // namespace address_table_layout

    // The typed buffer table binding: a std430 uint array of kEntryWords per entry, one entry per lowered
    // typed buffer element. An entry holds V# words 1..3 and the base byte offset from the bound storage
    // buffer. An all-zero entry has no records: loads read 0 and stores are dropped.
    namespace typed_buffer_table_layout
    {
        constexpr uint32_t kEntryWords = 4;
        constexpr uint32_t kArrayEntries = kBindlessArrayElements;
        // The GFX10 buffer formats the in-shader conversion handles: those of D3D12 typed buffer views (every DXGI
        // format d3d12_xs maps to a V# format). Others read 0 and drop stores; each extra format costs code in
        // every module with such an access.
        constexpr uint8_t kFormats[] = {1,  2,  5,  6,  7,  8,  11, 12, 13, 14, 15, 18, 19, 20, 21, 22, 23, 24, 27, 28, 29,
                                        36, 50, 54, 56, 57, 60, 61, 62, 63, 64, 65, 66, 69, 70, 71, 72, 73, 74, 75, 76, 77};
    } // namespace typed_buffer_table_layout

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
        const ResourceBinding* typedBufferTable() const noexcept;
        // Entries of the typed buffer table (0 without one).
        uint32_t typedTableEntries() const noexcept;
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
} // namespace ame::shader
