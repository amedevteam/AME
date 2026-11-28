// Root signature serialization, parsing and deserializers.

#include "xbox/d3d12/d3d12x_internal.hpp"

#include <cstring>

namespace ame::xbox::d3d12
{
    namespace
    {
        struct Rts0Header
        {
            uint32_t version;
            uint32_t num_parameters;
            uint32_t parameters_offset;
            uint32_t num_static_samplers;
            uint32_t static_samplers_offset;
            uint32_t flags;
        };
        static_assert(sizeof(Rts0Header) == 24);

        struct Rts0Parameter
        {
            uint32_t type;
            uint32_t visibility;
            uint32_t payload_offset;
        };
        static_assert(sizeof(Rts0Parameter) == 12);

        constexpr uint32_t kFourccDxbc = 0x43425844; // "DXBC"
        constexpr uint32_t kFourccRts0 = 0x30535452; // "RTS0"

        template <class T>
        bool readAt(const uint8_t* base, size_t size, size_t off, T& out)
        {
            if (off > size || size - off < sizeof(T))
            {
                return false;
            }
            std::memcpy(&out, base + off, sizeof(T));
            return true;
        }

        void putU32(std::vector<uint8_t>& out, uint32_t v)
        {
            const size_t at = out.size();
            out.resize(at + 4);
            std::memcpy(out.data() + at, &v, 4);
        }

        void setU32(std::vector<uint8_t>& out, size_t at, uint32_t v)
        {
            std::memcpy(out.data() + at, &v, 4);
        }

        // Locates the RTS0 payload in a DXBC container, or treats the whole blob as RTS0.
        bool findRts0(const uint8_t* blob, size_t size, const uint8_t*& data, size_t& data_size)
        {
            uint32_t magic = 0;
            if (!readAt(blob, size, 0, magic))
            {
                return false;
            }
            if (magic != kFourccDxbc)
            {
                data = blob;
                data_size = size;
                return true;
            }
            uint32_t part_count = 0;
            if (!readAt(blob, size, 28, part_count) || part_count > 64)
            {
                return false;
            }
            for (uint32_t i = 0; i < part_count; ++i)
            {
                uint32_t off = 0;
                uint32_t fourcc = 0;
                uint32_t part_size = 0;
                if (!readAt(blob, size, 32 + i * 4, off) || !readAt(blob, size, off, fourcc) ||
                    !readAt(blob, size, off + 4, part_size) || off + 8 + uint64_t(part_size) > size)
                {
                    return false;
                }
                if (fourcc == kFourccRts0)
                {
                    data = blob + off + 8;
                    data_size = part_size;
                    return true;
                }
            }
            return false;
        }

        struct BlobObj : Object<PlainFields>
        {
            using Iface = slots::ID3D10Blob;
            std::vector<uint8_t> bytes{};
        };

        void* AME_WINABI blob_get_buffer_pointer(BlobObj* self)
        {
            return self->bytes.data();
        }

        size_t AME_WINABI blob_get_buffer_size(BlobObj* self)
        {
            return self->bytes.size();
        }

        const uint64_t* blobTable()
        {
            static const FunctionTable<slots::ID3D10Blob> table = [] {
                FunctionTable<slots::ID3D10Blob> t;
                addObjectMethods<BlobObj>(t);
                t.impl<slots::ID3D10Blob::GetBufferPointer, &blob_get_buffer_pointer>();
                t.impl<slots::ID3D10Blob::GetBufferSize, &blob_get_buffer_size>();
                return t;
            }();
            return reinterpret_cast<const uint64_t*>(table.address());
        }

        BlobObj* makeBlob(std::vector<uint8_t> bytes)
        {
            auto* b = new BlobObj();
            initObject(*b, nullptr, reinterpret_cast<uint64_t>(blobTable()));
            b->bytes = std::move(bytes);
            return b;
        }

        void returnErrorBlob(void** out_error, const std::string& message)
        {
            if (!out_error)
            {
                return;
            }
            std::vector<uint8_t> text(message.begin(), message.end());
            text.push_back(0);
            *out_error = makeBlob(std::move(text));
        }

        // Keeps guest-visible D3D12 desc structs (both versions) whose pointers reference vectors in the object.
        struct DescStorage
        {
            std::vector<RootParameter> params10{};
            std::vector<RootParameter> params11{};
            std::vector<std::vector<DescriptorRange>> ranges10{};
            std::vector<std::vector<DescriptorRange1>> ranges11{};
            std::vector<StaticSamplerDesc> samplers{};
            VersionedRootSignatureDesc v10{};
            VersionedRootSignatureDesc v11{};

            void build(const RootSignatureLayout& l)
            {
                samplers = l.static_samplers;
                for (const auto& p : l.parameters)
                {
                    RootParameter rp{};
                    rp.parameter_type = p.type;
                    rp.shader_visibility = p.visibility;
                    std::vector<DescriptorRange> r10;
                    std::vector<DescriptorRange1> r11;
                    if (p.type == kRootParameterTypeDescriptorTable)
                    {
                        for (const auto& r : p.ranges)
                        {
                            r10.push_back({r.type, r.num_descriptors, r.base_register, r.space, r.offset});
                            r11.push_back({r.type, r.num_descriptors, r.base_register, r.space, r.flags, r.offset});
                        }
                        rp.descriptor_table.num_descriptor_ranges = static_cast<uint32_t>(p.ranges.size());
                    }
                    else if (p.type == kRootParameterType32BitConstants)
                    {
                        rp.constants = {p.shader_register, p.space, p.num_32bit_values};
                    }
                    else
                    {
                        rp.descriptor = {p.shader_register, p.space, p.flags};
                    }
                    params10.push_back(rp);
                    params11.push_back(rp);
                    ranges10.push_back(std::move(r10));
                    ranges11.push_back(std::move(r11));
                }
                for (size_t i = 0; i < l.parameters.size(); ++i)
                {
                    if (l.parameters[i].type == kRootParameterTypeDescriptorTable)
                    {
                        params10[i].descriptor_table.descriptor_ranges = reinterpret_cast<uint64_t>(ranges10[i].data());
                        params11[i].descriptor_table.descriptor_ranges = reinterpret_cast<uint64_t>(ranges11[i].data());
                    }
                    else if (l.parameters[i].type != kRootParameterType32BitConstants)
                    {
                        params10[i].descriptor.flags = 0; // D3D12_ROOT_DESCRIPTOR has no flags
                    }
                }
                auto fill = [&](VersionedRootSignatureDesc& d, uint32_t version, std::vector<RootParameter>& p) {
                    d.version = version;
                    d.desc.num_parameters = static_cast<uint32_t>(p.size());
                    d.desc.parameters = reinterpret_cast<uint64_t>(p.data());
                    d.desc.num_static_samplers = static_cast<uint32_t>(samplers.size());
                    d.desc.static_samplers = reinterpret_cast<uint64_t>(samplers.data());
                    d.desc.flags = l.flags;
                };
                fill(v10, kRootSignatureVersion1_0, params10);
                fill(v11, kRootSignatureVersion1_1, params11);
            }
        };

        struct DeserializerObj : Object<PlainFields>
        {
            using Iface = slots::ID3D12RootSignatureDeserializer;
            RootSignatureLayout layout{};
            DescStorage storage{};
        };

        struct VersionedDeserializerObj : Object<PlainFields>
        {
            using Iface = slots::ID3D12VersionedRootSignatureDeserializer;
            RootSignatureLayout layout{};
            DescStorage storage{};
        };

        const RootSignatureDesc* AME_WINABI deserializerGetRootSignature(DeserializerObj* self)
        {
            return &self->storage.v10.desc;
        }

        Hresult AME_WINABI versioned_get_desc_at_version(VersionedDeserializerObj* self, uint32_t version,
                                                         const VersionedRootSignatureDesc** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            if (version == kRootSignatureVersion1_0)
            {
                *out = &self->storage.v10;
            }
            else if (version == kRootSignatureVersion1_1)
            {
                *out = &self->storage.v11;
            }
            else
            {
                *out = nullptr;
                return kHrInvalidArg;
            }
            return kHrOk;
        }

        const VersionedRootSignatureDesc* AME_WINABI versioned_get_unconverted(VersionedDeserializerObj* self)
        {
            return self->layout.version == kRootSignatureVersion1_0 ? &self->storage.v10 : &self->storage.v11;
        }

        template <class T, class I>
        Hresult createDeserializer(const void* data, size_t size, const Guid* riid, void** out,
                                    const FunctionTable<I>& table)
        {
            if (!out)
            {
                return kHrPointer;
            }
            *out = nullptr;
            auto* d = new T();
            initObject(*d, nullptr, table.address());
            std::string err;
            if (!data || !parseRootSignature(static_cast<const uint8_t*>(data), size, d->layout, &err))
            {
                AME_LOG_WARN("d3d12_xs", "root signature deserializer: %s", err.c_str());
                delete d;
                return kHrInvalidArg;
            }
            d->storage.build(d->layout);
            return returnObject(d, riid, out);
        }
    } // namespace

    bool parseRootSignature(const uint8_t* blob, size_t size, RootSignatureLayout& out, std::string* error)
    {
        auto fail = [&](const char* msg) {
            if (error)
            {
                *error = msg;
            }
            return false;
        };
        const uint8_t* data = nullptr;
        size_t n = 0;
        if (!findRts0(blob, size, data, n))
        {
            return fail("no RTS0 part");
        }
        Rts0Header h{};
        if (!readAt(data, n, 0, h))
        {
            return fail("truncated RTS0 header");
        }
        if (h.version != kRootSignatureVersion1_0 && h.version != kRootSignatureVersion1_1)
        {
            return fail("unknown RTS0 version");
        }
        const bool v11 = h.version == kRootSignatureVersion1_1;
        out = {};
        out.version = h.version;
        out.flags = h.flags;
        if (h.num_parameters > 4096 || h.num_static_samplers > 4096)
        {
            return fail("implausible RTS0 counts");
        }
        for (uint32_t i = 0; i < h.num_parameters; ++i)
        {
            Rts0Parameter rp{};
            if (!readAt(data, n, h.parameters_offset + i * sizeof(Rts0Parameter), rp))
            {
                return fail("truncated RTS0 parameter");
            }
            RootSignatureLayout::Parameter p{};
            p.type = rp.type;
            p.visibility = rp.visibility;
            switch (rp.type)
            {
            case kRootParameterTypeDescriptorTable: {
                uint32_t num_ranges = 0;
                uint32_t ranges_offset = 0;
                if (!readAt(data, n, rp.payload_offset, num_ranges) ||
                    !readAt(data, n, rp.payload_offset + 4, ranges_offset) || num_ranges > 4096)
                {
                    return fail("truncated RTS0 table");
                }
                for (uint32_t r = 0; r < num_ranges; ++r)
                {
                    RootSignatureLayout::Range rr{};
                    if (v11)
                    {
                        DescriptorRange1 d{};
                        if (!readAt(data, n, ranges_offset + r * sizeof(d), d))
                        {
                            return fail("truncated RTS0 range");
                        }
                        rr = {d.range_type, d.num_descriptors, d.base_shader_register, d.register_space, d.flags,
                              d.offset_in_descriptors_from_table_start};
                    }
                    else
                    {
                        DescriptorRange d{};
                        if (!readAt(data, n, ranges_offset + r * sizeof(d), d))
                        {
                            return fail("truncated RTS0 range");
                        }
                        rr = {d.range_type, d.num_descriptors, d.base_shader_register, d.register_space, 0,
                              d.offset_in_descriptors_from_table_start};
                    }
                    p.ranges.push_back(rr);
                }
                break;
            }
            case kRootParameterType32BitConstants: {
                RootConstants c{};
                if (!readAt(data, n, rp.payload_offset, c))
                {
                    return fail("truncated RTS0 constants");
                }
                p.shader_register = c.shader_register;
                p.space = c.register_space;
                p.num_32bit_values = c.num_32bit_values;
                break;
            }
            case kRootParameterTypeCbv:
            case kRootParameterTypeSrv:
            case kRootParameterTypeUav: {
                RootDescriptor1 d{};
                const bool ok = v11 ? readAt(data, n, rp.payload_offset, d)
                                    : readAt(data, n, rp.payload_offset, d.shader_register) &&
                                          readAt(data, n, rp.payload_offset + 4, d.register_space);
                if (!ok)
                {
                    return fail("truncated RTS0 descriptor");
                }
                p.shader_register = d.shader_register;
                p.space = d.register_space;
                p.flags = v11 ? d.flags : 0;
                break;
            }
            default:
                return fail("unknown root parameter type");
            }
            out.parameters.push_back(std::move(p));
        }
        for (uint32_t i = 0; i < h.num_static_samplers; ++i)
        {
            StaticSamplerDesc s{};
            if (!readAt(data, n, h.static_samplers_offset + i * sizeof(s), s))
            {
                return fail("truncated RTS0 static sampler");
            }
            out.static_samplers.push_back(s);
        }
        return true;
    }

    std::vector<uint8_t> serializeRootSignature(const RootSignatureLayout& l)
    {
        const bool v11 = l.version == kRootSignatureVersion1_1;
        std::vector<uint8_t> rts;
        rts.resize(sizeof(Rts0Header) + l.parameters.size() * sizeof(Rts0Parameter));
        Rts0Header h{};
        h.version = l.version;
        h.num_parameters = static_cast<uint32_t>(l.parameters.size());
        h.parameters_offset = sizeof(Rts0Header);
        h.num_static_samplers = static_cast<uint32_t>(l.static_samplers.size());
        h.flags = l.flags;
        for (size_t i = 0; i < l.parameters.size(); ++i)
        {
            const auto& p = l.parameters[i];
            Rts0Parameter rp{p.type, p.visibility, static_cast<uint32_t>(rts.size())};
            switch (p.type)
            {
            case kRootParameterTypeDescriptorTable: {
                putU32(rts, static_cast<uint32_t>(p.ranges.size()));
                const size_t ranges_at = rts.size();
                putU32(rts, 0);
                setU32(rts, ranges_at, static_cast<uint32_t>(rts.size()));
                for (const auto& r : p.ranges)
                {
                    putU32(rts, r.type);
                    putU32(rts, r.num_descriptors);
                    putU32(rts, r.base_register);
                    putU32(rts, r.space);
                    if (v11)
                    {
                        putU32(rts, r.flags);
                    }
                    putU32(rts, r.offset);
                }
                break;
            }
            case kRootParameterType32BitConstants:
                putU32(rts, p.shader_register);
                putU32(rts, p.space);
                putU32(rts, p.num_32bit_values);
                break;
            default:
                putU32(rts, p.shader_register);
                putU32(rts, p.space);
                if (v11)
                {
                    putU32(rts, p.flags);
                }
                break;
            }
            std::memcpy(rts.data() + sizeof(Rts0Header) + i * sizeof(Rts0Parameter), &rp, sizeof(rp));
        }
        h.static_samplers_offset = static_cast<uint32_t>(rts.size());
        for (const auto& s : l.static_samplers)
        {
            const size_t at = rts.size();
            rts.resize(at + sizeof(s));
            std::memcpy(rts.data() + at, &s, sizeof(s));
        }
        std::memcpy(rts.data(), &h, sizeof(h));

        // DXBC container: magic, 16-byte digest, version 1.0, total size, part count, part offsets, parts.
        std::vector<uint8_t> out;
        putU32(out, kFourccDxbc);
        out.resize(out.size() + 16);
        putU32(out, 1);
        const size_t total_at = out.size();
        putU32(out, 0);
        putU32(out, 1);
        putU32(out, static_cast<uint32_t>(out.size() + 4));
        putU32(out, kFourccRts0);
        putU32(out, static_cast<uint32_t>(rts.size()));
        out.insert(out.end(), rts.begin(), rts.end());
        setU32(out, total_at, static_cast<uint32_t>(out.size()));
        return out;
    }

    bool layoutFromDesc(const VersionedRootSignatureDesc& vd, RootSignatureLayout& out, std::string* error)
    {
        auto fail = [&](const char* msg) {
            if (error)
            {
                *error = msg;
            }
            return false;
        };
        if (vd.version != kRootSignatureVersion1_0 && vd.version != kRootSignatureVersion1_1)
        {
            return fail("unsupported root signature version");
        }
        const bool v11 = vd.version == kRootSignatureVersion1_1;
        const RootSignatureDesc& d = vd.desc;
        if ((d.num_parameters && !d.parameters) || (d.num_static_samplers && !d.static_samplers))
        {
            return fail("null parameter or sampler array");
        }
        out = {};
        out.version = vd.version;
        out.flags = d.flags;
        const auto* params = reinterpret_cast<const RootParameter*>(d.parameters);
        for (uint32_t i = 0; i < d.num_parameters; ++i)
        {
            const RootParameter& rp = params[i];
            RootSignatureLayout::Parameter p{};
            p.type = rp.parameter_type;
            p.visibility = rp.shader_visibility;
            switch (rp.parameter_type)
            {
            case kRootParameterTypeDescriptorTable: {
                const uint32_t count = rp.descriptor_table.num_descriptor_ranges;
                if (count && !rp.descriptor_table.descriptor_ranges)
                {
                    return fail("null descriptor range array");
                }
                for (uint32_t r = 0; r < count; ++r)
                {
                    if (v11)
                    {
                        const auto& s = reinterpret_cast<const DescriptorRange1*>(rp.descriptor_table.descriptor_ranges)[r];
                        p.ranges.push_back({s.range_type, s.num_descriptors, s.base_shader_register, s.register_space,
                                            s.flags, s.offset_in_descriptors_from_table_start});
                    }
                    else
                    {
                        const auto& s = reinterpret_cast<const DescriptorRange*>(rp.descriptor_table.descriptor_ranges)[r];
                        p.ranges.push_back({s.range_type, s.num_descriptors, s.base_shader_register, s.register_space, 0,
                                            s.offset_in_descriptors_from_table_start});
                    }
                }
                break;
            }
            case kRootParameterType32BitConstants:
                p.shader_register = rp.constants.shader_register;
                p.space = rp.constants.register_space;
                p.num_32bit_values = rp.constants.num_32bit_values;
                break;
            case kRootParameterTypeCbv:
            case kRootParameterTypeSrv:
            case kRootParameterTypeUav:
                p.shader_register = rp.descriptor.shader_register;
                p.space = rp.descriptor.register_space;
                p.flags = v11 ? rp.descriptor.flags : 0;
                break;
            default:
                return fail("unknown root parameter type");
            }
            out.parameters.push_back(std::move(p));
        }
        const auto* samplers = reinterpret_cast<const StaticSamplerDesc*>(d.static_samplers);
        out.static_samplers.assign(samplers, samplers + d.num_static_samplers);
        return true;
    }

    Hresult AME_WINABI d3d12SerializeVersionedRootSignature(const VersionedRootSignatureDesc* desc,
                                                                void** out_blob, void** out_error)
    {
        if (out_error)
        {
            *out_error = nullptr;
        }
        if (!out_blob)
        {
            return kHrPointer;
        }
        *out_blob = nullptr;
        if (!desc)
        {
            return kHrInvalidArg;
        }
        RootSignatureLayout layout;
        std::string err;
        if (!layoutFromDesc(*desc, layout, &err))
        {
            returnErrorBlob(out_error, err);
            return kHrInvalidArg;
        }
        *out_blob = makeBlob(serializeRootSignature(layout));
        return kHrOk;
    }

    Hresult AME_WINABI d3d12SerializeRootSignature(const RootSignatureDesc* desc, uint32_t version,
                                                      void** out_blob, void** out_error)
    {
        if (!desc || version != kRootSignatureVersion1_0)
        {
            if (out_blob)
            {
                *out_blob = nullptr;
            }
            return kHrInvalidArg;
        }
        VersionedRootSignatureDesc vd{};
        vd.version = kRootSignatureVersion1_0;
        vd.desc = *desc;
        return d3d12SerializeVersionedRootSignature(&vd, out_blob, out_error);
    }

    Hresult AME_WINABI d3d12CreateRootSignatureDeserializer(const void* data, size_t size, const Guid* riid,
                                                                void** out)
    {
        static const FunctionTable<slots::ID3D12RootSignatureDeserializer> table = [] {
            FunctionTable<slots::ID3D12RootSignatureDeserializer> t;
            addObjectMethods<DeserializerObj>(t);
            t.impl<slots::ID3D12RootSignatureDeserializer::GetRootSignature, &deserializerGetRootSignature>();
            return t;
        }();
        return createDeserializer<DeserializerObj>(data, size, riid, out, table);
    }

    Hresult AME_WINABI d3d12CreateVersionedRootSignatureDeserializer(const void* data, size_t size,
                                                                          const Guid* riid, void** out)
    {
        static const FunctionTable<slots::ID3D12VersionedRootSignatureDeserializer> table = [] {
            FunctionTable<slots::ID3D12VersionedRootSignatureDeserializer> t;
            addObjectMethods<VersionedDeserializerObj>(t);
            t.impl<slots::ID3D12VersionedRootSignatureDeserializer::GetRootSignatureDescAtVersion,
                   &versioned_get_desc_at_version>();
            t.impl<slots::ID3D12VersionedRootSignatureDeserializer::GetUnconvertedRootSignatureDesc,
                   &versioned_get_unconverted>();
            return t;
        }();
        return createDeserializer<VersionedDeserializerObj>(data, size, riid, out, table);
    }
} // namespace ame::xbox::d3d12
