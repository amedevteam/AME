#include "shader/tir_lowerer.hpp"

namespace ame::shader::tir::lowering
{
    // MIMG lowering. Address dwords follow the GFX10 layout: [offset] [bias] [z-compare] coords... [lod].
    uint32_t Lowerer::smemByteOffset(const ir::Instruction& ins)
    {
        uint32_t byte_addr = constU32(0u);
        bool has_term = false;
        if (ins.src_count >= 2u && ins.src[1].type != ir::ValueRef::Kind::none &&
            ins.src[1].type != ir::ValueRef::Kind::null_reg &&
            !(ins.src[1].type == ir::ValueRef::Kind::imm_u32 && ins.src[1].imm == 0u))
        {
            byte_addr = readU32(ins.src[1]);
            has_term = true;
        }
        if (ins.simm != 0)
        {
            const uint32_t c_off = constU32(static_cast<uint32_t>(ins.simm));
            byte_addr = has_term ? emitBinop(spv::OpIAdd, ty_u32_, byte_addr, c_off) : c_off;
        }
        return byte_addr;
    }
    uint32_t Lowerer::emitMubufByteAddr(const ir::Instruction& ins, uint32_t stride_bytes, uint32_t stride_id)
    {
        uint32_t byte_addr = constU32(0u);
        bool has_term = false;
        auto scale = [&](uint32_t idx_val) {
            if (stride_id != 0u)
            {
                return emitBinop(spv::OpIMul, ty_u32_, idx_val, stride_id);
            }
            const uint32_t stride = (stride_bytes > 0u) ? stride_bytes : 4u;
            return (stride == 1u) ? idx_val : emitBinop(spv::OpIMul, ty_u32_, idx_val, constU32(stride));
        };

        if (ins.mubuf_idxen && ins.mubuf_offen)
        {
            const uint32_t idx_val = emitLoad(ty_u32_, v_regs_[ins.vaddr]);
            const uint32_t off_val = emitLoad(ty_u32_, v_regs_[ins.vaddr + 1u]);
            byte_addr = emitBinop(spv::OpIAdd, ty_u32_, scale(idx_val), off_val);
            has_term = true;
        }
        else if (ins.mubuf_idxen)
        {
            byte_addr = scale(emitLoad(ty_u32_, v_regs_[ins.vaddr]));
            has_term = true;
        }
        else if (ins.mubuf_offen)
        {
            byte_addr = emitLoad(ty_u32_, v_regs_[ins.vaddr]);
            has_term = true;
        }

        if (ins.mubuf_offset != 0u)
        {
            const uint32_t c_off = constU32(ins.mubuf_offset);
            byte_addr = has_term ? emitBinop(spv::OpIAdd, ty_u32_, byte_addr, c_off) : c_off;
            has_term = true;
        }

        if (ins.src_count >= 3u && ins.src[2].type != ir::ValueRef::Kind::none &&
            ins.src[2].type != ir::ValueRef::Kind::null_reg &&
            !(ins.src[2].type == ir::ValueRef::Kind::imm_u32 && ins.src[2].imm == 0u))
        {
            const uint32_t soff = readU32(ins.src[2]);
            byte_addr = has_term ? emitBinop(spv::OpIAdd, ty_u32_, byte_addr, soff) : soff;
        }
        return byte_addr;
    }

    // ---- Memory ----

    uint32_t Lowerer::bufLoad(uint32_t binding, uint32_t dword_idx, uint32_t pred, uint32_t array_index,
                              bool non_uniform)
    {
        std::vector<uint32_t> ops{pred, dword_idx};
        if (array_index != 0u) ops.push_back(array_index);
        const uint32_t id = fn_.add(Op::buf_load, kU32, cur_, std::move(ops), binding);
        fn_.at(id).d = non_uniform ? kNonUniform : 0u;
        return id;
    }

    void Lowerer::bufStore(uint32_t binding, uint32_t dword_idx, uint32_t value, uint32_t pred, uint32_t array_index,
                           bool non_uniform)
    {
        std::vector<uint32_t> ops{pred, dword_idx, value};
        if (array_index != 0u) ops.push_back(array_index);
        const uint32_t id = fn_.add(Op::buf_store, kVoid, cur_, std::move(ops), binding);
        fn_.at(id).d = non_uniform ? kNonUniform : 0u;
    }

    uint32_t Lowerer::indirWord(bool is_sampler, uint32_t word)
    {
        const auto* b = is_sampler ? plan_.bindlessSamplerIndir() : plan_.bindlessResourceIndir();
        return bufLoad(b->binding, word, const_true_);
    }

    // Bindless interned pool slot (the emitter's descriptorArrayIndex): the SGPR's slot, clamped to the
    // pool's max index from the indirection header.
    uint32_t Lowerer::descriptorArrayIndex(uint8_t head_sgpr, bool non_uniform, bool is_sampler)
    {
        const auto* indir = is_sampler ? plan_.bindlessSamplerIndir() : plan_.bindlessResourceIndir();
        uint32_t idx = constU32(0u);
        if (head_sgpr < num_sgprs_ && indir != nullptr)
        {
            idx = emitGlsl2(GLSLstd450UMin, ty_u32_, emitLoad(ty_u32_, s_regs_[head_sgpr]),
                            indirWord(is_sampler, constU32(2u)));
        }
        if (non_uniform) fn_.at(idx).d |= kNonUniform;
        return idx;
    }

    Lowerer::BufRef Lowerer::resolveBuffer(const ir::Instruction& ins, uint32_t fallback_binding)
    {
        uint32_t binding = fallback_binding;
        const auto* info = plan_.findInst(ins.source_offset);
        if (info != nullptr)
        {
            if (!info->resolved) return {};
            binding = info->binding;
        }
        const auto* rb = plan_.findBinding(binding);
        if (rb == nullptr ||
            (rb->kind != ResourceKind::ssbo_ro && rb->kind != ResourceKind::ssbo_rw && rb->kind != ResourceKind::unknown))
        {
            return {};
        }
        BufRef r{};
        r.binding = binding;
        r.valid = true;
        if (rb->is_array && info != nullptr)
        {
            r.non_uniform = info->index_non_uniform;
            const uint8_t head_sgpr =
                (ins.op == ir::OpKind::s_buffer_load || ins.op == ir::OpKind::s_load) ? ins.sbase : ins.srsrc;
            r.array_index = descriptorArrayIndex(head_sgpr, r.non_uniform, false);
        }
        if (rb->offset_entry)
        {
            if (rb->uses_heap_typed_table && plan_.usesHeapTypedTable())
            {
                r.offset_table = kHeapTypedTableBinding;
                r.offset_entry = r.array_index != 0u ? r.array_index : constU32(0u);
            }
            else if (rb->typed_table_slot != UINT32_MAX && plan_.typedBufferTable() != nullptr)
            {
                r.offset_table = plan_.typedBufferTable()->binding;
                r.offset_entry = constU32(rb->typed_table_slot);
            }
        }
        return r;
    }

    // `byte_addr` (from the V# base) as an offset into the bound storage buffer: the emitter's addBufferOffset.
    uint32_t Lowerer::addBufferOffset(const BufRef& buf, uint32_t byte_addr)
    {
        if (buf.offset_entry == 0u) return byte_addr;
        const uint32_t word = emitBinop(
            spv::OpIAdd, ty_u32_,
            emitBinop(spv::OpIMul, ty_u32_, buf.offset_entry, constU32(typed_buffer_table_layout::kEntryWords)),
            constU32(3u));
        // An address past 4 GiB (a negative offset) stays out of bounds instead of wrapping into the bytes below.
        const uint32_t sum = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, bufLoad(buf.offset_table, word, const_true_));
        return emitGlsl2(GLSLstd450UMax, ty_u32_, sum, byte_addr);
    }

    bool Lowerer::lowerSmem(const ir::Instruction& ins)
    {
        const auto* info = plan_.findInst(ins.source_offset);
        if (info != nullptr && info->is_descriptor_fetch)
        {
            if (info->indexed && ins.sdata < num_sgprs_)
            {
                const auto* b = plan_.findBinding(info->binding);
                const bool is_sampler = b != nullptr && b->kind == ResourceKind::sampler;
                const auto* indir = is_sampler ? plan_.bindlessSamplerIndir() : plan_.bindlessResourceIndir();
                if (b != nullptr && indir != nullptr)
                {
                    const uint32_t rel_byte_off = emitBinop(spv::OpIAdd, ty_u32_, readU32(ins.src[0]), smemByteOffset(ins));
                    const uint32_t table_va = input(Op::user_data, ty_u32_, b->user_data_dword);
                    const uint32_t heap_base = indirWord(is_sampler, constU32(0u));
                    const uint32_t heap_count = indirWord(is_sampler, constU32(1u));
                    const uint32_t guest_va = emitBinop(spv::OpIAdd, ty_u32_, table_va, rel_byte_off);
                    const uint32_t heap_byte_off = emitBinop(spv::OpISub, ty_u32_, guest_va, heap_base);
                    const uint32_t slot_shift =
                        is_sampler ? bindless_layout::kSamplerSlotShift : bindless_layout::kResourceSlotShift;
                    const uint32_t slot = emitBinop(spv::OpShiftRightLogical, ty_u32_, heap_byte_off, constU32(slot_shift));
                    const uint32_t has_table = emitBinop(spv::OpINotEqual, ty_bool_, table_va, constU32(0u));
                    const uint32_t slot_ok = emitBinop(spv::OpULessThan, ty_bool_, slot, heap_count);
                    const uint32_t in_bounds = emitBinop(spv::OpLogicalAnd, ty_bool_, has_table, slot_ok);
                    const uint32_t word_idx =
                        emitSelect(ty_u32_, in_bounds,
                                   emitBinop(spv::OpIAdd, ty_u32_, slot, constU32(bindless_layout::kIndirHeaderWords)),
                                   constU32(0u));
                    const uint32_t raw_pool_slot = indirWord(is_sampler, word_idx);
                    emitStore(s_regs_[ins.sdata], emitSelect(ty_u32_, in_bounds, raw_pool_slot, constU32(0u)));
                }
                else
                {
                    emitStore(s_regs_[ins.sdata], constU32(0u));
                }
            }
            else if (const auto* b = plan_.descriptorWordsBinding(*info, ins.data_dwords))
            {
                for (uint32_t k = 0; k < ins.data_dwords; ++k)
                {
                    const uint32_t word = b->words_table_slot * typed_buffer_table_layout::kEntryWords + k;
                    writeSgprU32(ir::ValueRef::makeSgpr(static_cast<uint16_t>(ins.sdata + k), 1u),
                                 bufLoad(plan_.typedBufferTable()->binding, constU32(word), const_true_));
                }
            }
            else if (info->loads_descriptor_words)
            {
                return lowerSmemGuest(ins, smemByteOffset(ins));
            }
            return true;
        }
        if (info != nullptr && info->raw_address) return lowerSmemGuest(ins, smemByteOffset(ins));
        const BufRef buf = resolveBuffer(ins, 0u);
        if (!buf.valid) return fail(ins, "unresolved SMEM buffer");
        const uint32_t byte_addr = smemByteOffset(ins);
        // A pointer derived from s_getpc_b64 reads the constant table embedded in the program (the emitter
        // branches on the base's high word; here both sides are values and the data load is guarded).
        uint32_t is_code = 0u;
        uint32_t code_idx = 0u;
        if (ins.op == ir::OpKind::s_load && prog_.uses_getpc && !prog_.code_words.empty() &&
            ins.sbase + 1u < num_sgprs_)
        {
            is_code = codeCheck(emitLoad(ty_u32_, s_regs_[ins.sbase + 1u]));
            const uint32_t code_addr = emitBinop(spv::OpIAdd, ty_u32_, emitLoad(ty_u32_, s_regs_[ins.sbase]), byte_addr);
            code_idx = emitBinop(spv::OpShiftRightLogical, ty_u32_, code_addr, constU32(2u));
        }
        const uint32_t base_idx =
            emitBinop(spv::OpShiftRightLogical, ty_u32_, addBufferOffset(buf, byte_addr), constU32(2u));
        const uint32_t data_pred = is_code != 0u ? emitUnop(spv::OpLogicalNot, ty_bool_, is_code) : const_true_;
        for (uint32_t k = 0; k < ins.data_dwords; ++k)
        {
            const uint32_t idx = (k == 0u) ? base_idx : emitBinop(spv::OpIAdd, ty_u32_, base_idx, constU32(k));
            uint32_t val = bufLoad(buf.binding, idx, data_pred, buf.array_index, buf.non_uniform);
            if (ins.glc) fn_.at(val).d |= kCoherentRead;
            if (is_code != 0u)
            {
                const uint32_t word = emitBinop(spv::OpIAdd, ty_u32_, code_idx, constU32(k));
                val = emitSelect(ty_u32_, is_code, fn_.add(tir::Op::code_word, kU32, cur_, {word}), val);
            }
            writeSgprU32(ir::ValueRef::makeSgpr(static_cast<uint16_t>(ins.sdata + k), 1u), val);
        }
        return true;
    }

    bool Lowerer::lowerMubuf(const ir::Instruction& ins, bool store)
    {
        const auto* info = plan_.findInst(ins.source_offset);
        if (info != nullptr && info->raw_address) return lowerMubufGuest(ins, store);
        const uint32_t stride = (info != nullptr) ? info->stride_bytes : 0u;
        const BufRef buf = resolveBuffer(ins, store ? 1u : 0u);
        if (!buf.valid) return fail(ins, "unresolved MUBUF buffer");
        // An idxen access without a traced stride to a runtime-stride binding scales the index by the stride
        // in its V# word 1, from the typed buffer table (the emitter's emitMubufByteAddr with a BufRef).
        uint32_t stride_id = 0u;
        if (const auto* rb = plan_.findBinding(buf.binding); rb != nullptr && rb->runtime_stride && ins.mubuf_idxen &&
                                                             stride == 0u)
        {
            uint32_t table = kNone;
            uint32_t entry = 0u;
            if (rb->uses_heap_typed_table && plan_.usesHeapTypedTable())
            {
                table = kHeapTypedTableBinding;
                entry = buf.array_index != 0u ? buf.array_index : constU32(0u);
            }
            else if (rb->typed_table_slot != UINT32_MAX && plan_.typedBufferTable() != nullptr)
            {
                table = plan_.typedBufferTable()->binding;
                entry = constU32(rb->typed_table_slot);
            }
            if (table != kNone)
            {
                const uint32_t vw1 = bufLoad(
                    table, emitBinop(spv::OpIMul, ty_u32_, entry, constU32(typed_buffer_table_layout::kEntryWords)),
                    const_true_);
                stride_id = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw1, constU32(16u)), 0x3FFFu);
            }
        }
        const uint32_t active = execValue();
        const uint32_t base_idx = emitBinop(spv::OpShiftRightLogical, ty_u32_,
                                            addBufferOffset(buf, emitMubufByteAddr(ins, stride, stride_id)),
                                            constU32(2u));
        for (uint32_t k = 0; k < ins.data_dwords; ++k)
        {
            const uint32_t idx = (k == 0u) ? base_idx : emitBinop(spv::OpIAdd, ty_u32_, base_idx, constU32(k));
            if (store)
            {
                bufStore(buf.binding, idx, emitLoad(ty_u32_, v_regs_[ins.vdata + k]), active, buf.array_index,
                         buf.non_uniform);
            }
            else
            {
                const uint32_t val = bufLoad(buf.binding, idx, active, buf.array_index, buf.non_uniform);
                if (ins.glc) fn_.at(val).d |= kCoherentRead;
                writeVgprU32(static_cast<uint16_t>(ins.vdata + k), val);
            }
        }
        return true;
    }


    // Exactly rounded x / d for integer-valued x (|x| < 2^24): reciprocal estimate plus one FMA
    // Newton step, which is correctly rounded for these operand ranges.
    uint32_t Lowerer::emitExactDiv(uint32_t x, float d)
    {
        const uint32_t r = constF32(1.0f / d);
        const uint32_t q = emitBinop(spv::OpFMul, ty_f32_, x, r);
        const uint32_t nq = emitUnop(spv::OpFNegate, ty_f32_, q);
        const uint32_t e = emitGlsl3(GLSLstd450Fma, ty_f32_, nq, constF32(d), x);
        const uint32_t res = emitGlsl3(GLSLstd450Fma, ty_f32_, e, r, q);
        // Keep drivers from re-associating the Newton step.
        for (const uint32_t id : {q, nq, e, res})
        {
            fn_.at(id).d |= kNoContraction;
        }
        return res;
    }

    // Decodes an unsigned small float (5-bit exponent, `mbits` mantissa) or IEEE half to f32 bits.
    uint32_t Lowerer::emitSmallFloatToF32(uint32_t raw, uint32_t mbits, bool has_sign)
    {
        const uint32_t mant = laneAnd(raw, (1u << mbits) - 1u);
        const uint32_t exp = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, raw, constU32(mbits)), 0x1Fu);
        const uint32_t norm = emitBinop(spv::OpBitwiseOr, ty_u32_,
                                         emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                                                    emitBinop(spv::OpIAdd, ty_u32_, exp, constU32(112u)),
                                                    constU32(23u)),
                                         emitBinop(spv::OpShiftLeftLogical, ty_u32_, mant, constU32(23u - mbits)));
        const uint32_t special = emitBinop(spv::OpBitwiseOr, ty_u32_, constU32(0x7F800000u),
                                            emitBinop(spv::OpShiftLeftLogical, ty_u32_, mant, constU32(23u - mbits)));
        // Denormal: mant * 2^(-14 - mbits), exact in f32.
        const uint32_t denorm = bitcastF32ToU32(
            emitBinop(spv::OpFMul, ty_f32_, emitUnop(spv::OpConvertUToF, ty_f32_, mant),
                       constF32(std::ldexp(1.0f, -14 - static_cast<int>(mbits)))));
        uint32_t r = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, exp, constU32(31u)), special, norm);
        r = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, exp, constU32(0u)), denorm, r);
        if (has_sign)
        {
            const uint32_t sign = emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                                             laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, raw,
                                                                 constU32(mbits + 5u)),
                                                      1u),
                                             constU32(31u));
            r = emitBinop(spv::OpBitwiseOr, ty_u32_, r, sign);
        }
        return r;
    }

    // Converts one raw channel (already shifted down, `bits` wide) to the 32-bit register value.
    uint32_t Lowerer::emitChannelToReg(uint32_t raw, uint32_t bits, NumKind k)
    {
        auto sext = [&](uint32_t v) {
            if (bits >= 32u) return v;
            const uint32_t sh = constU32(32u - bits);
            return emitBinop(spv::OpShiftRightArithmetic, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, sh), sh);
        };
        switch (k)
        {
        case NumKind::uint: return raw;
        case NumKind::sint: return sext(raw);
        case NumKind::uscaled: return bitcastF32ToU32(emitUnop(spv::OpConvertUToF, ty_f32_, raw));
        case NumKind::sscaled: return bitcastF32ToU32(emitUnop(spv::OpConvertSToF, ty_f32_, sext(raw)));
        case NumKind::unorm:
        {
            if (bits >= 32u) return bitcastF32ToU32(emitUnop(spv::OpConvertUToF, ty_f32_, raw));
            const float maxv = static_cast<float>((1u << bits) - 1u);
            return bitcastF32ToU32(emitExactDiv(emitUnop(spv::OpConvertUToF, ty_f32_, raw), maxv));
        }
        case NumKind::snorm:
        {
            const float maxv = static_cast<float>((1u << (bits - 1u)) - 1u);
            const uint32_t q = emitExactDiv(emitUnop(spv::OpConvertSToF, ty_f32_, sext(raw)), maxv);
            return bitcastF32ToU32(emitGlsl2(GLSLstd450FMax, ty_f32_, q, constF32(-1.0f)));
        }
        case NumKind::flt:
            if (bits == 32u) return raw;
            if (bits == 16u) return emitSmallFloatToF32(raw, 10u, true);
            return emitSmallFloatToF32(raw, bits - 5u, false);
        }
        return raw;
    }
    // A typed access whose format is only in the V# at run time, on a texel buffer lowered to a storage
    // buffer: the emitter's emitBufferTypedRuntime, through the same SpirvModule code (a load is one call of
    // the typed_load helper, a store typed_encode and the bounded stores). D16 forms are not lowered yet.
    bool Lowerer::lowerTypedRuntime(const ir::Instruction& ins, const ResourceBinding& rb)
    {
        if (ins.mem_d16) return fail(ins, "runtime-format D16 typed buffer access");
        const bool is_load = ins.op == ir::OpKind::buffer_load_format;
        const BufRef buf = resolveBuffer(ins, is_load ? 0u : 1u);
        if (!buf.valid) return fail(ins, "unresolved typed buffer");
        const uint32_t active = execValue();
        // An inactive lane's descriptor index may be anything: it reads entry and element 0 instead.
        const uint32_t array_index =
            buf.array_index != 0u ? emitSelect(ty_u32_, active, buf.array_index, constU32(0u)) : 0u;
        uint32_t entry = 0u;
        if (rb.uses_heap_typed_table)
        {
            if (!plan_.usesHeapTypedTable()) return fail(ins, "unresolved typed buffer");
            entry = array_index != 0u ? array_index : constU32(0u);
        }
        else
        {
            if (plan_.typedBufferTable() == nullptr) return fail(ins, "unresolved typed buffer");
            entry = constU32(rb.typed_table_slot);
        }
        // The element's byte offset without the index term, which the helper scales by the V#'s stride.
        ir::Instruction rest = ins;
        if (ins.mubuf_idxen)
        {
            rest.mubuf_idxen = false;
            rest.vaddr = static_cast<uint8_t>(ins.vaddr + (ins.mubuf_offen ? 1u : 0u));
        }
        const uint32_t off = emitMubufByteAddr(rest, 1u);
        const uint32_t index = ins.mubuf_idxen ? emitLoad(ty_u32_, v_regs_[ins.vaddr]) : constU32(0u);
        std::vector<uint32_t> ops{active, entry, index, off};
        if (!is_load)
        {
            for (uint32_t c = 0; c < 4u; ++c)
            {
                ops.push_back(c < ins.fmt_channels ? emitLoad(ty_u32_, v_regs_[ins.vdata + c]) : constU32(0u));
            }
            if (array_index != 0u) ops.push_back(array_index);
            const uint32_t st = fn_.add(Op::typed_store, kVoid, cur_, std::move(ops), buf.binding,
                                        rb.uses_heap_typed_table ? 1u : 0u);
            fn_.at(st).d = buf.non_uniform ? kNonUniform : 0u;
            return true;
        }
        if (array_index != 0u) ops.push_back(array_index);
        const uint32_t texel = fn_.add(Op::typed_load, vec(kU32, 4), cur_, std::move(ops), buf.binding,
                                       rb.uses_heap_typed_table ? 1u : 0u);
        fn_.at(texel).d = buf.non_uniform ? kNonUniform : 0u;
        for (uint32_t c = 0; c < ins.fmt_channels; ++c)
        {
            writeVgprU32(static_cast<uint16_t>(ins.vdata + c), extract(ty_u32_, texel, c));
        }
        return true;
    }

    // [t]buffer_{load,store}_format_*: a texel buffer view or, for a static format (MTBUF, or a V# word 3
    // known at compile time), software conversion; runtime formats without texel buffers go through
    // lowerTypedRuntime.
    bool Lowerer::lowerTyped(const ir::Instruction& ins)
    {
        const bool is_load = (ins.op == ir::OpKind::buffer_load_format);
        const auto* info = plan_.findInst(ins.source_offset);
        if (info == nullptr || !info->resolved) return fail(ins, "unresolved typed buffer");
        const auto* rb = plan_.findBinding(info->binding);
        if (rb == nullptr) return fail(ins, "unresolved typed buffer");
        const uint32_t channels = ins.fmt_channels;
        std::array<uint32_t, 4> sel{4u, 5u, 6u, 7u};
        if (info->buf_word3_known)
        {
            for (uint32_t c = 0; c < 4u; ++c) sel[c] = (info->buf_word3 >> (3u * c)) & 7u;
        }
        auto write_channels = [&](const std::array<uint32_t, 4>& vals, bool float_kind) {
            if (!ins.mem_d16)
            {
                for (uint32_t c = 0; c < channels; ++c) writeVgprU32(static_cast<uint16_t>(ins.vdata + c), vals[c]);
                return;
            }
            for (uint32_t c = 0; c < channels; c += 2)
            {
                const uint32_t lo = vals[c];
                const uint32_t hi = (c + 1u < channels) ? vals[c + 1u] : constU32(0u);
                uint32_t packed =
                    float_kind ? emitPackHalf2x16(bitcastU32ToF32(lo), bitcastU32ToF32(hi)) : packU16x2(lo, hi);
                if (ins.mem_d16_hi)
                {
                    const uint32_t old_val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
                    packed = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(old_val, 0xFFFFu),
                                       emitBinop(spv::OpShiftLeftLogical, ty_u32_, packed, constU32(16u)));
                }
                else if (c + 1u == channels)
                {
                    // An odd last channel fills the low half; the high half keeps its value (RDNA2 oracle).
                    const uint32_t old_val = emitLoad(ty_u32_, v_regs_[ins.vdata + c / 2u]);
                    packed = emitBinop(spv::OpBitwiseOr, ty_u32_, emitBinop(spv::OpBitwiseAnd, ty_u32_, old_val, constU32(0xFFFF0000u)),
                                       laneAnd(packed, 0xFFFFu));
                }
                writeVgprU32(static_cast<uint16_t>(ins.vdata + c / 2u), packed);
            }
        };
        auto read_channels = [&](bool float_kind) {
            std::array<uint32_t, 4> vals{constU32(0u), constU32(0u), constU32(0u), constU32(0u)};
            for (uint32_t c = 0; c < channels; ++c)
            {
                if (!ins.mem_d16)
                {
                    vals[c] = emitLoad(ty_u32_, v_regs_[ins.vdata + c]);
                    continue;
                }
                const uint32_t word = emitLoad(ty_u32_, v_regs_[ins.vdata + c / 2u]);
                const bool use_hi = ins.mem_d16_hi || ((c & 1u) != 0u);
                if (float_kind)
                {
                    const auto [lo, hi] = emitUnpackHalf2x16(word);
                    vals[c] = bitcastF32ToU32(use_hi ? hi : lo);
                }
                else
                {
                    vals[c] = laneAnd(use_hi ? emitBinop(spv::OpShiftRightLogical, ty_u32_, word, constU32(16u)) : word,
                                      0xFFFFu);
                }
            }
            return vals;
        };
        if (!ins.buf_fmt_static && !info->buf_word3_known &&
            (rb->typed_table_slot != UINT32_MAX || rb->uses_heap_typed_table))
        {
            return lowerTypedRuntime(ins, *rb);
        }
        if (isTexelBufferKind(rb->kind))
        {
            if (ins.mubuf_offen || ins.mubuf_offset != 0u ||
                !(ins.src[2].type == ir::ValueRef::Kind::null_reg ||
                  (ins.src[2].type == ir::ValueRef::Kind::imm_u32 && ins.src[2].imm == 0u)))
            {
                return fail(ins, "byte offset on a texel buffer access");
            }
            const SampledType st = rb->stype;
            const uint32_t sty = st == SampledType::u32 ? ty_u32_ : (st == SampledType::i32 ? ty_i32_ : ty_f32_);
            ImageInfo ii{};
            ii.binding = info->binding;
            ii.non_uniform = info->index_non_uniform;
            uint32_t res_index = 0;
            if (rb->is_array)
            {
                ii.indexed = true;
                res_index =
                    info->indexed ? descriptorArrayIndex(ins.srsrc, info->index_non_uniform, false) : constU32(0u);
            }
            const uint32_t index = ins.mubuf_idxen ? emitLoad(ty_u32_, v_regs_[ins.vaddr]) : constU32(0u);
            if (is_load)
            {
                ii.opcode = rb->kind == ResourceKind::storage_texel_buffer ? spv::OpImageRead : spv::OpImageFetch;
                const uint32_t texel = emitImage(ii, vec(typeOf(sty), 4u), execValue(), res_index, 0u, {index}, {});
                write_channels(texelToU32(texel, st), st == SampledType::f32);
                return true;
            }
            if (rb->kind != ResourceKind::storage_texel_buffer) return fail(ins, "typed store to a read-only texel buffer");
            const auto vals = read_channels(st == SampledType::f32);
            std::vector<uint32_t> comps;
            for (const uint32_t v : vals) comps.push_back(st == SampledType::u32 ? v : emitUnop(spv::OpBitcast, sty, v));
            ii.opcode = spv::OpImageWrite;
            ii.writes = true;
            emitImage(ii, kVoid, execValue(), res_index, 0u, {index, makeVector(sty, comps)}, {});
            return true;
        }
        if (!is_load) return fail(ins, "typed buffer store with a static format");
        const uint32_t fmt_id =
            ins.buf_fmt_static ? ins.buf_fmt : (info->buf_word3_known ? ((info->buf_word3 >> 12) & 0x7Fu) : 0u);
        const auto fmt = decodeBufFormat(fmt_id);
        if (!fmt.has_value()) return fail(ins, "unknown buffer format");
        const BufRef buf = resolveBuffer(ins, 0u);
        if (!buf.valid) return fail(ins, "unresolved typed buffer");
        if (rb->runtime_stride && ins.mubuf_idxen && info->stride_bytes == 0u)
        {
            return fail(ins, "typed buffer with a runtime V# stride");
        }
        const bool float_kind = !isIntKind(fmt->kind);
        const uint32_t active = execValue();
        const uint32_t byte_addr = addBufferOffset(buf, emitMubufByteAddr(ins, info->stride_bytes));
        const uint32_t dw_idx = emitBinop(spv::OpShiftRightLogical, ty_u32_, byte_addr, constU32(2u));
        const uint32_t elem_dwords = std::max<uint32_t>(1u, fmt->bytes / 4u);
        std::vector<uint32_t> words;
        for (uint32_t k = 0; k < elem_dwords; ++k)
        {
            const uint32_t idx = (k == 0u) ? dw_idx : emitBinop(spv::OpIAdd, ty_u32_, dw_idx, constU32(k));
            words.push_back(bufLoad(buf.binding, idx, active, buf.array_index, buf.non_uniform));
            if (ins.glc) fn_.at(words.back()).d |= kCoherentRead;
        }
        if (fmt->bytes < 4u)
        {
            const uint32_t sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(byte_addr, 3u), constU32(3u));
            words[0] = emitBinop(spv::OpShiftRightLogical, ty_u32_, words[0], sh);
        }
        const uint32_t one = float_kind ? constU32(0x3F800000u) : constU32(1u);
        // Channels missing from the format (including W) read as 0, as the emitter verified on RDNA2.
        std::array<uint32_t, 4> conv{constU32(0u), constU32(0u), constU32(0u), constU32(0u)};
        for (uint32_t c = 0; c < fmt->channels; ++c)
        {
            const uint32_t w = fmt->bytes <= 4u ? words[0] : words[fmt->shift[c] / 32u];
            const uint32_t sh = fmt->bytes <= 4u ? fmt->shift[c] : fmt->shift[c] % 32u;
            uint32_t raw = (sh == 0u) ? w : emitBinop(spv::OpShiftRightLogical, ty_u32_, w, constU32(sh));
            if (fmt->bits[c] < 32u) raw = laneAnd(raw, (1u << fmt->bits[c]) - 1u);
            conv[c] = emitChannelToReg(raw, fmt->bits[c], fmt->kind);
        }
        std::array<uint32_t, 4> out{};
        for (uint32_t c = 0; c < 4u; ++c)
        {
            switch (sel[c])
            {
            case 0u: out[c] = constU32(0u); break;
            case 1u: out[c] = one; break;
            case 4u:
            case 5u:
            case 6u:
            case 7u: out[c] = conv[sel[c] - 4u]; break;
            default: out[c] = constU32(0u); break;
            }
        }
        write_channels(out, float_kind);
        return true;
    }

    // Atomic kinds that are one SPIR-V instruction (the emitter's emitAtomicRmw without its CAS loop).
    bool Lowerer::simpleAtomic(ir::AtomicKind k) noexcept
    {
        switch (k)
        {
        case ir::AtomicKind::add:
        case ir::AtomicKind::sub:
        case ir::AtomicKind::and_:
        case ir::AtomicKind::or_:
        case ir::AtomicKind::xor_:
        case ir::AtomicKind::umin:
        case ir::AtomicKind::umax:
        case ir::AtomicKind::smin:
        case ir::AtomicKind::smax:
        case ir::AtomicKind::swap:
        case ir::AtomicKind::cmpswap:
            return true;
        default:
            return false;
        }
    }

    bool Lowerer::lowerBufferAtomic(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
        ir::AtomicKind kind = ir::AtomicKind::add;
        switch (ins.op)
        {
        case Op::buffer_atomic_add: kind = ir::AtomicKind::add; break;
        case Op::buffer_atomic_sub: kind = ir::AtomicKind::sub; break;
        case Op::buffer_atomic_and: kind = ir::AtomicKind::and_; break;
        case Op::buffer_atomic_or: kind = ir::AtomicKind::or_; break;
        case Op::buffer_atomic_xor: kind = ir::AtomicKind::xor_; break;
        case Op::buffer_atomic_umin: kind = ir::AtomicKind::umin; break;
        case Op::buffer_atomic_umax: kind = ir::AtomicKind::umax; break;
        case Op::buffer_atomic_smin: kind = ir::AtomicKind::smin; break;
        case Op::buffer_atomic_smax: kind = ir::AtomicKind::smax; break;
        case Op::buffer_atomic_swap: kind = ir::AtomicKind::swap; break;
        case Op::buffer_atomic_cmpswap: kind = ir::AtomicKind::cmpswap; break;
        case Op::buffer_atomic_inc: kind = ir::AtomicKind::inc; break;
        case Op::buffer_atomic_dec: kind = ir::AtomicKind::dec; break;
        default: break;
        }
        if (!simpleAtomic(kind)) return fail(ins, "buffer atomic kind without a single SPIR-V instruction");
        const auto* info = plan_.findInst(ins.source_offset);
        if (info != nullptr && info->raw_address) return fail(ins, "MUBUF through the address table");
        const uint32_t stride = (info != nullptr) ? info->stride_bytes : 0u;
        const BufRef buf = resolveBuffer(ins, 1u);
        if (!buf.valid) return fail(ins, "unresolved MUBUF buffer");
        if (const auto* rb = plan_.findBinding(buf.binding); rb != nullptr && rb->runtime_stride && ins.mubuf_idxen &&
                                                             stride == 0u)
        {
            return fail(ins, "buffer atomic with a runtime V# stride");
        }
        const uint32_t idx = emitBinop(spv::OpShiftRightLogical, ty_u32_,
                                       addBufferOffset(buf, emitMubufByteAddr(ins, stride)), constU32(2u));
        const uint32_t val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
        const uint32_t cmp = (kind == ir::AtomicKind::cmpswap) ? emitLoad(ty_u32_, v_regs_[ins.vdata + 1u]) : val;
        std::vector<uint32_t> ops{execValue(), idx, val, cmp};
        if (buf.array_index != 0u) ops.push_back(buf.array_index);
        const uint32_t old_val =
            fn_.add(tir::Op::buf_atomic, kU32, cur_, std::move(ops), buf.binding, static_cast<uint32_t>(kind));
        fn_.at(old_val).d = buf.non_uniform ? kNonUniform : 0u;
        if (ins.glc) writeVgprU32(ins.vdata, old_val);
        return true;
    }

    // ---- Compute memory ----

    // Dword index of a byte address, as the emitter's elemIndex (a bitfield extract, not a shift).
    uint32_t Lowerer::dwordIndex(uint32_t byte_addr)
    {
        return fn_.add(Op::spv, kU32, cur_, {byte_addr, constU32(2u), constU32(30u)}, spv::OpBitFieldUExtract);
    }

    uint32_t Lowerer::dsByteAddr(uint8_t vaddr_reg, uint32_t byte_offset)
    {
        const uint32_t a = emitLoad(ty_u32_, v_regs_[vaddr_reg]);
        return byte_offset != 0u ? emitBinop(spv::OpIAdd, ty_u32_, a, constU32(byte_offset)) : a;
    }

    // One guarded read of the LDS dwords at `idx` (u32, or vecN when several).
    uint32_t Lowerer::ldsLoad(const std::vector<uint32_t>& idx)
    {
        std::vector<uint32_t> ops{execValue()};
        ops.insert(ops.end(), idx.begin(), idx.end());
        const Type t = idx.size() == 1u ? kU32 : vec(kU32, static_cast<uint8_t>(idx.size()));
        return fn_.add(Op::lds_load, t, cur_, std::move(ops));
    }

    // One guarded write of (dword index, value) pairs.
    void Lowerer::ldsStore(const std::vector<std::pair<uint32_t, uint32_t>>& writes)
    {
        std::vector<uint32_t> ops{execValue()};
        for (const auto& [i, v] : writes)
        {
            ops.push_back(i);
            ops.push_back(v);
        }
        fn_.add(Op::lds_store, kVoid, cur_, std::move(ops));
    }

    bool Lowerer::lowerDs(const ir::Instruction& ins)
    {
        using K = ir::OpKind;
        const uint32_t off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
        switch (ins.op)
        {
        case K::ds_read_b32:
        case K::ds_read_b64:
        case K::ds_read_b128:
        {
            const uint32_t n = ins.op == K::ds_read_b128 ? 4u : (ins.op == K::ds_read_b64 ? 2u : 1u);
            const uint32_t base = dwordIndex(dsByteAddr(ins.vaddr, off));
            std::vector<uint32_t> idx;
            for (uint32_t k = 0; k < n; ++k) idx.push_back(plus(base, k));
            const uint32_t v = ldsLoad(idx);
            for (uint32_t k = 0; k < n; ++k) writeVgprU32(static_cast<uint16_t>(ins.vdst + k), component(v, n, k));
            return true;
        }
        case K::ds_write_b32:
        case K::ds_write_b64:
        case K::ds_write_b128:
        {
            const uint32_t n = ins.op == K::ds_write_b128 ? 4u : (ins.op == K::ds_write_b64 ? 2u : 1u);
            const uint32_t base = dwordIndex(dsByteAddr(ins.vaddr, off));
            std::vector<std::pair<uint32_t, uint32_t>> w;
            for (uint32_t k = 0; k < n; ++k) w.emplace_back(plus(base, k), emitLoad(ty_u32_, v_regs_[ins.vdata + k]));
            ldsStore(w);
            return true;
        }
        case K::ds_read2_b32:
        case K::ds_read2st64_b32:
        case K::ds_read2_b64:
        case K::ds_read2st64_b64:
        case K::ds_write2_b32:
        case K::ds_write2st64_b32:
        case K::ds_write2_b64:
        case K::ds_write2st64_b64:
        {
            const bool b64 = ins.op == K::ds_read2_b64 || ins.op == K::ds_read2st64_b64 ||
                             ins.op == K::ds_write2_b64 || ins.op == K::ds_write2st64_b64;
            const bool st64 = ins.op == K::ds_read2st64_b32 || ins.op == K::ds_read2st64_b64 ||
                              ins.op == K::ds_write2st64_b32 || ins.op == K::ds_write2st64_b64;
            const bool read = ins.op == K::ds_read2_b32 || ins.op == K::ds_read2st64_b32 ||
                              ins.op == K::ds_read2_b64 || ins.op == K::ds_read2st64_b64;
            const uint32_t dw = b64 ? 2u : 1u;
            const uint32_t stride = (b64 ? 8u : 4u) * (st64 ? 64u : 1u);
            const std::array<uint32_t, 2> base{
                dwordIndex(dsByteAddr(ins.vaddr, static_cast<uint32_t>(ins.ds_offset0) * stride)),
                dwordIndex(dsByteAddr(ins.vaddr, static_cast<uint32_t>(ins.ds_offset1) * stride))};
            if (read)
            {
                std::vector<uint32_t> idx;
                for (uint32_t q = 0; q < 2u; ++q)
                {
                    for (uint32_t k = 0; k < dw; ++k) idx.push_back(plus(base[q], k));
                }
                const uint32_t v = ldsLoad(idx);
                for (uint32_t k = 0; k < 2u * dw; ++k) writeVgprU32(static_cast<uint16_t>(ins.vdst + k), extract(ty_u32_, v, k));
                return true;
            }
            std::vector<std::pair<uint32_t, uint32_t>> w;
            for (uint32_t q = 0; q < 2u; ++q)
            {
                for (uint32_t k = 0; k < dw; ++k)
                {
                    w.emplace_back(plus(base[q], k), emitLoad(ty_u32_, v_regs_[(q == 0u ? ins.vdata : ins.vdata1) + k]));
                }
            }
            ldsStore(w);
            return true;
        }
        case K::ds_add_u32:
        case K::ds_add_rtn_u32:
        case K::ds_atomic:
        case K::ds_atomic_rtn:
        case K::ds_cmpst_rtn_b32:
        {
            ir::AtomicKind kind = ir::AtomicKind::add;
            if (ins.op == K::ds_atomic || ins.op == K::ds_atomic_rtn) kind = ins.atomic;
            if (ins.op == K::ds_cmpst_rtn_b32) kind = ir::AtomicKind::cmpswap;
            if (!simpleAtomic(kind)) return fail(ins, "LDS atomic kind without a single SPIR-V instruction");
            const uint32_t idx = dwordIndex(dsByteAddr(ins.vaddr, off));
            // ds_cmpst: LDS = (LDS == DATA) ? DATA2 : LDS, operands swapped against cmpswap.
            const bool cmpst = ins.op == K::ds_cmpst_rtn_b32;
            const uint32_t val = emitLoad(ty_u32_, v_regs_[cmpst ? ins.vdata1 : ins.vdata]);
            const uint32_t cmp = cmpst ? emitLoad(ty_u32_, v_regs_[ins.vdata]) : constU32(0u);
            const uint32_t old =
                fn_.add(Op::lds_atomic, kU32, cur_, {execValue(), idx, val, cmp}, 0u, static_cast<uint32_t>(kind));
            const bool rtn = ins.op == K::ds_add_rtn_u32 || ins.op == K::ds_atomic_rtn || cmpst;
            if (rtn) writeVgprU32(ins.vdst, old);
            return true;
        }
        case K::ds_read_sub:
        {
            // ds_read_{u,i}{8,16}[_d16[_hi]]: the low bytes extended, or into one half of the register.
            const uint32_t addr = dsByteAddr(ins.vaddr, off);
            const uint32_t sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(addr, 3u), constU32(3u));
            const uint32_t bits = ins.mem_bytes * 8u;
            uint32_t v = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, ldsLoad({dwordIndex(addr)}), sh),
                                 (1u << bits) - 1u);
            if (ins.mem_signed)
            {
                const uint32_t s = constU32(32u - bits);
                v = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, s), s);
            }
            if (ins.mem_d16)
            {
                const uint32_t old = emitLoad(ty_u32_, v_regs_[ins.vdst]);
                v = ins.mem_d16_hi
                        ? emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(old, 0x0000FFFFu),
                                    emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, constU32(16u)))
                        : emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(old, 0xFFFF0000u), laneAnd(v, 0xFFFFu));
            }
            writeVgprU32(ins.vdst, v);
            return true;
        }
        case K::ds_write_b16:
        case K::ds_write_b8:
        {
            // As the emitter's emitSubdwordStore: clear the bytes, then set them, both atomically, since
            // other lanes may write the other bytes of the dword at the same time.
            const uint32_t addr = dsByteAddr(ins.vaddr, off);
            const uint32_t low = ins.op == K::ds_write_b16 ? 0xFFFFu : 0xFFu;
            uint32_t data = emitLoad(ty_u32_, v_regs_[ins.vdata]);
            if (ins.mem_d16_hi) data = emitBinop(spv::OpShiftRightLogical, ty_u32_, data, constU32(16u));
            const uint32_t sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(addr, 3u), constU32(3u));
            const uint32_t mask = emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(low), sh);
            const uint32_t bits = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(data, low), sh);
            const uint32_t idx = dwordIndex(addr);
            const uint32_t ex = execValue();
            fn_.add(Op::lds_atomic, kU32, cur_, {ex, idx, emitUnop(spv::OpNot, ty_u32_, mask), constU32(0u)}, 0u,
                    static_cast<uint32_t>(ir::AtomicKind::and_));
            fn_.add(Op::lds_atomic, kU32, cur_, {ex, idx, bits, constU32(0u)}, 0u,
                    static_cast<uint32_t>(ir::AtomicKind::or_));
            return true;
        }
        default:
            return fail(ins, "LDS instruction");
        }
    }

    // hi == the emitter's code address high word: the access reads the program's embedded words.
    uint32_t Lowerer::codeCheck(uint32_t hi)
    {
        const uint32_t c = emitBinop(spv::OpIEqual, ty_bool_, hi, constU32(kCodeAddrHi));
        fn_.at(c).d |= kCodeCheck;
        return c;
    }

    // `n` dwords at a guest address through the address table (Op::guest_load), in loads of up to four
    // dwords that each translate the whole access.
    std::vector<uint32_t> Lowerer::guestLoad(uint32_t pred, uint32_t lo, uint32_t hi, uint32_t off, uint32_t in_bounds,
                                             uint32_t n, uint32_t flags, int32_t imm)
    {
        std::vector<uint32_t> vals;
        for (uint32_t first = 0; first < n; first += 4u)
        {
            const uint32_t m = std::min<uint32_t>(4u, n - first);
            const Type t = m == 1u ? kU32 : vec(kU32, static_cast<uint8_t>(m));
            const uint32_t v = fn_.add(Op::guest_load, t, cur_, {pred, lo, hi, off, in_bounds}, m, flags,
                                       static_cast<uint32_t>(imm));
            fn_.at(v).d = (first << 8) | n;
            for (uint32_t k = 0; k < m; ++k) vals.push_back(component(v, m, k));
        }
        return vals;
    }

    // s_load / s_buffer_load from a base the program holds at run time (the emitter's emitSmemGuestLoad).
    bool Lowerer::lowerSmemGuest(const ir::Instruction& ins, uint32_t byte_offset)
    {
        if (plan_.addressTable() == nullptr) return fail(ins, "SMEM through the address table without a table");
        // A pointer derived from s_getpc_b64 reads the constant table embedded in the program.
        uint32_t is_code = 0u;
        uint32_t code_base = 0u;
        if (ins.op == ir::OpKind::s_load && prog_.uses_getpc && !prog_.code_words.empty())
        {
            is_code = codeCheck(sgprValue(ins.sbase + 1u));
            // Read before the loop below writes sdata, which may overlap sbase (s_load_dwordx4 s[20:23], s[20:21]).
            code_base = dwordIndex(emitBinop(spv::OpIAdd, ty_u32_, sgprValue(ins.sbase), byte_offset));
        }
        const bool buffer = ins.op == ir::OpKind::s_buffer_load;
        const uint32_t n = ins.data_dwords;
        std::vector<uint32_t> vals;
        const uint32_t coherent = ins.glc ? kGuestCoherent : 0u;
        uint32_t off = constU32(0u);
        if (buffer)
        {
            off = emitBinop(spv::OpISub, ty_u32_, byte_offset, laneAnd(byte_offset, 3u));
            vals = guestLoad(const_true_, sgprValue(ins.sbase), sgprValue(ins.sbase + 1u), off, const_true_, n,
                             kGuestSext48 | coherent, 0);
        }
        else
        {
            if (ins.src_count >= 2u && ins.src[1].type != ir::ValueRef::Kind::none &&
                ins.src[1].type != ir::ValueRef::Kind::null_reg &&
                !(ins.src[1].type == ir::ValueRef::Kind::imm_u32 && ins.src[1].imm == 0u))
            {
                off = readU32(ins.src[1]);
            }
            const uint32_t pred = is_code != 0u ? emitUnop(spv::OpLogicalNot, ty_bool_, is_code) : const_true_;
            vals = guestLoad(pred, sgprValue(ins.sbase), sgprValue(ins.sbase + 1u), off, const_true_, n,
                             kGuestAlign | coherent, ins.simm);
        }
        const uint32_t records = buffer ? sgprValue(ins.sbase + 2u) : 0u;
        for (uint32_t k = 0; k < n; ++k)
        {
            uint32_t val = vals[k];
            if (buffer)
            {
                // Dwords not wholly below NUM_RECORDS read 0.
                const uint32_t end = emitBinop(spv::OpIAdd, ty_u32_, off, constU32(4u * k + 4u));
                val = emitSelect(ty_u32_, emitBinop(spv::OpULessThanEqual, ty_bool_, end, records), val, constU32(0u));
            }
            if (is_code != 0u)
            {
                val = emitSelect(ty_u32_, is_code, fn_.add(tir::Op::code_word, kU32, cur_, {plus(code_base, k)}), val);
            }
            writeSgprU32(ir::ValueRef::makeSgpr(static_cast<uint16_t>(ins.sdata + k), 1u), val);
        }
        return true;
    }

    // A MUBUF load whose V# the program builds at run time: bounds from the V# as the hardware checks them,
    // the address through the address table (the emitter's emitMubufGuest).
    bool Lowerer::lowerMubufGuest(const ir::Instruction& ins, bool store)
    {
        if (ins.op != ir::OpKind::buffer_load && ins.op != ir::OpKind::buffer_store)
        {
            return fail(ins, "MUBUF access through the address table");
        }
        if (plan_.addressTable() == nullptr) return fail(ins, "raw MUBUF address without an address table");
        const uint32_t vw0 = sgprValue(ins.srsrc);
        const uint32_t vw1 = sgprValue(ins.srsrc + 1u);
        const uint32_t vw2 = sgprValue(ins.srsrc + 2u);
        const uint32_t vw3 = sgprValue(ins.srsrc + 3u);
        const uint32_t stride = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw1, constU32(16u)), 0x3FFFu);
        const uint32_t oob_sel = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw3, constU32(28u)), 3u);
        const uint32_t byte_addr = emitMubufByteAddr(ins, 0u, stride);
        const uint32_t index = ins.mubuf_idxen ? emitLoad(ty_u32_, v_regs_[ins.vaddr]) : constU32(0u);
        const uint32_t idx_ok = emitBinop(spv::OpULessThan, ty_bool_, index, vw2);
        const uint32_t raw_ok = emitBinop(spv::OpULessThan, ty_bool_, byte_addr, vw2);
        const uint32_t nz_ok = emitBinop(spv::OpINotEqual, ty_bool_, vw2, constU32(0u));
        uint32_t elem_off = constU32(ins.mubuf_offset);
        bool has_elem_term = ins.mubuf_offset != 0u;
        if (ins.mubuf_offen)
        {
            const uint32_t voff = emitLoad(ty_u32_, v_regs_[ins.mubuf_idxen ? ins.vaddr + 1u : ins.vaddr]);
            elem_off = has_elem_term ? emitBinop(spv::OpIAdd, ty_u32_, voff, elem_off) : voff;
            has_elem_term = true;
        }
        if (ins.src_count >= 3u && ins.src[2].type != ir::ValueRef::Kind::none &&
            ins.src[2].type != ir::ValueRef::Kind::null_reg &&
            !(ins.src[2].type == ir::ValueRef::Kind::imm_u32 && ins.src[2].imm == 0u))
        {
            const uint32_t soff = readU32(ins.src[2]);
            elem_off = has_elem_term ? emitBinop(spv::OpIAdd, ty_u32_, elem_off, soff) : soff;
        }
        const uint32_t oob0_ok =
            emitBinop(spv::OpLogicalAnd, ty_bool_, idx_ok, emitBinop(spv::OpULessThan, ty_bool_, elem_off, stride));
        const uint32_t is_oob1 = emitBinop(spv::OpIEqual, ty_bool_, oob_sel, constU32(1u));
        const uint32_t is_oob2 = emitBinop(spv::OpIEqual, ty_bool_, oob_sel, constU32(2u));
        const uint32_t is_oob3 = emitBinop(spv::OpIEqual, ty_bool_, oob_sel, constU32(3u));
        const uint32_t is_raw =
            emitBinop(spv::OpLogicalOr, ty_bool_, is_oob3, emitBinop(spv::OpIEqual, ty_bool_, stride, constU32(0u)));
        const uint32_t in_bounds =
            emitSelect(ty_bool_, is_raw, raw_ok,
                       emitSelect(ty_bool_, is_oob2, nz_ok, emitSelect(ty_bool_, is_oob1, idx_ok, oob0_ok)));
        const uint32_t n = ins.data_dwords;
        // Dword loads and stores range-check each dword (a load straddling the end returns its leading dwords and
        // zeros): dword k ends at byte 4 (k + 1) of the access, within NUM_RECORDS (raw) or the stride (OOB 0).
        auto dword_ok = [&](uint32_t k) {
            if (k == 0u) return in_bounds;
            const uint32_t end = constU32(4u * (k + 1u));
            auto fits = [&](uint32_t off, uint32_t limit) {
                return emitBinop(spv::OpLogicalAnd, ty_bool_, emitBinop(spv::OpULessThanEqual, ty_bool_, end, limit),
                                 emitBinop(spv::OpULessThanEqual, ty_bool_, off,
                                           emitBinop(spv::OpISub, ty_u32_, limit, end)));
            };
            return emitSelect(ty_bool_, is_raw, fits(byte_addr, vw2),
                              emitSelect(ty_bool_, emitBinop(spv::OpLogicalOr, ty_bool_, is_oob1, is_oob2), in_bounds,
                                         emitBinop(spv::OpLogicalAnd, ty_bool_, idx_ok, fits(elem_off, stride))));
        };
        const uint32_t flags = kGuestSext48 | (ins.glc ? kGuestCoherent : 0u);
        if (store)
        {
            // One store per dword, each under its own bounds.
            for (uint32_t k = 0; k < n; ++k)
            {
                const uint32_t at = k == 0u ? byte_addr : emitBinop(spv::OpIAdd, ty_u32_, byte_addr, constU32(4u * k));
                fn_.add(Op::guest_store, kVoid, cur_, {execValue(), vw0, vw1, at, dword_ok(k), vgprValue(ins.vdata + k)}, 1u,
                        flags);
            }
            return true;
        }
        const std::vector<uint32_t> vals = guestLoad(execValue(), vw0, vw1, byte_addr, in_bounds, n, flags, 0);
        for (uint32_t k = 0; k < n; ++k)
        {
            const uint32_t v = k == 0u ? vals[k] : emitSelect(ty_u32_, dword_ok(k), vals[k], constU32(0u));
            writeVgprU32(static_cast<uint16_t>(ins.vdata + k), v);
        }
        return true;
    }

    // GLOBAL loads and stores of whole dwords: to the binding the tracker resolved, or through the address
    // table (loads).
    bool Lowerer::lowerGlobal(const ir::Instruction& ins)
    {
        using K = ir::OpKind;
        if (ins.op != K::global_load && ins.op != K::global_store) return fail(ins, "global sub-dword or atomic");
        const auto* info = plan_.findInst(ins.source_offset);
        const bool raw = info != nullptr && info->raw_address;
        const bool is_load = ins.op == K::global_load;
        const uint32_t n = std::max<uint32_t>(1u, ins.data_dwords);
        const bool sgpr_base = ins.saddr < 106u;
        const bool has_code = prog_.uses_getpc && !prog_.code_words.empty();
        const bool code_only = info != nullptr && info->code_address && is_load && has_code;
        // A 64-bit VGPR address formed from s_getpc_b64 plus an offset reads a table inside the program.
        uint32_t is_code = 0u;
        std::vector<uint32_t> code_vals;
        if (is_load && has_code && !sgpr_base && ins.vaddr + 1u < num_vgprs_ && (raw || code_only))
        {
            is_code = codeCheck(vgprValue(ins.vaddr + 1u));
            uint32_t byte_addr = vgprValue(ins.vaddr);
            if (ins.simm != 0) byte_addr = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, constU32(static_cast<uint32_t>(ins.simm)));
            const uint32_t base = dwordIndex(byte_addr);
            for (uint32_t k = 0; k < n; ++k) code_vals.push_back(fn_.add(tir::Op::code_word, kU32, cur_, {plus(base, k)}));
        }
        if (code_only)
        {
            for (uint32_t k = 0; k < n; ++k)
            {
                const uint32_t val = is_code != 0u ? emitSelect(ty_u32_, is_code, code_vals[k], constU32(0u)) : constU32(0u);
                writeVgprU32(static_cast<uint16_t>(ins.vdata + k), val);
            }
            return true;
        }
        if (info != nullptr && info->code_address) return fail(ins, "global access to the program's code");
        if (!raw)
        {
            const BufRef buf = resolveBuffer(ins, is_load ? ((ins.saddr == 2u) ? 1u : 0u) : 1u);
            if (!buf.valid) return fail(ins, "unresolved global buffer");
            uint32_t byte_addr = emitLoad(ty_u32_, v_regs_[ins.vaddr]);
            if (ins.simm != 0) byte_addr = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, constU32(static_cast<uint32_t>(ins.simm)));
            const uint32_t base = dwordIndex(addBufferOffset(buf, byte_addr));
            for (uint32_t k = 0; k < n; ++k)
            {
                if (is_load)
                {
                    const uint32_t val = bufLoad(buf.binding, plus(base, k), execValue(), buf.array_index, buf.non_uniform);
                    if (ins.glc) fn_.at(val).d |= kCoherentRead;
                    writeVgprU32(static_cast<uint16_t>(ins.vdata + k), val);
                }
                else
                {
                    bufStore(buf.binding, plus(base, k), emitLoad(ty_u32_, v_regs_[ins.vdata + k]), execValue(),
                             buf.array_index, buf.non_uniform);
                }
            }
            return true;
        }
        if (plan_.addressTable() == nullptr) return fail(ins, "raw global address without an address table");
        const uint32_t lo = sgpr_base ? sgprValue(ins.saddr) : vgprValue(ins.vaddr);
        const uint32_t hi = sgpr_base ? sgprValue(ins.saddr + 1u) : vgprValue(ins.vaddr + 1u);
        const uint32_t off = sgpr_base ? vgprValue(ins.vaddr) : constU32(0u);
        if (!is_load)
        {
            std::vector<uint32_t> ops{execValue(), lo, hi, off, const_true_};
            for (uint32_t k = 0; k < n; ++k) ops.push_back(vgprValue(ins.vdata + k));
            fn_.add(Op::guest_store, kVoid, cur_, std::move(ops), n, ins.glc ? kGuestCoherent : 0u,
                    static_cast<uint32_t>(ins.simm));
            return true;
        }
        const uint32_t pred = is_code != 0u ? emitBinop(spv::OpLogicalAnd, ty_bool_, execValue(),
                                                        emitUnop(spv::OpLogicalNot, ty_bool_, is_code))
                                            : execValue();
        const std::vector<uint32_t> vals =
            guestLoad(pred, lo, hi, off, const_true_, n, ins.glc ? kGuestCoherent : 0u, ins.simm);
        for (uint32_t k = 0; k < n; ++k)
        {
            uint32_t val = vals[k];
            if (is_code != 0u) val = emitSelect(ty_u32_, is_code, code_vals[k], val);
            writeVgprU32(static_cast<uint16_t>(ins.vdata + k), val);
        }
        return true;
    }
} // namespace ame::shader::tir::lowering
