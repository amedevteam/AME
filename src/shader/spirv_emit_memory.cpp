#include "shader/spirv_emitter.hpp"

namespace ame::shader::emit
{
    // `v` (u32 or u64 type `ty`) rounded down to a multiple of the power of two `bytes`, as v - (v & (bytes - 1))
    // rather than v & ~(bytes - 1): nir_opt_algebraic's iand(a, -4) rules ask is_unsigned_multiple_of_4 of
    // `a` and of each term of an iadd under the mask, which walks the address's phi/bcsel web (see elemIndex;
    // 1,112 such masks in b1ff265b9d060f84, mostly on translate_guest_address results).
    uint32_t SpirvEmitter::alignDown(uint32_t ty, uint32_t v, uint32_t bytes)
    {
        const uint32_t low_mask = (ty == ty_u32_) ? constU32(bytes - 1u) : constU64(bytes - 1u);
        return emitBinop(spv::OpISub, ty, v, emitBinop(spv::OpBitwiseAnd, ty, v, low_mask));
    }

    // Bindless interned pool slot: the elided descriptor fetch mapped guest heap slot -> pool slot via the
    // per-heap indirection SSBO (0 = permanent null descriptor). Clamp against the pool's max index from the
    // header so an uninitialized SGPR can never index past the descriptor buffer.
    uint32_t SpirvEmitter::descriptorArrayIndex(uint8_t head_sgpr, bool non_uniform, bool is_sampler)
    {
        const uint32_t indir_var = bindlessIndirVar(is_sampler);
        uint32_t idx = constU32(0u);
        if (head_sgpr < num_sgprs_ && indir_var != 0u)
        {
            const uint32_t max_slot = addressTableWord(indir_var, constU32(2u));
            idx = emitGlsl2(GLSLstd450UMin, ty_u32_, emitLoad(ty_u32_, s_regs_[head_sgpr]), max_slot);
        }
        if (non_uniform)
        {
            decorateNonUniform(idx);
        }
        return idx;
    }

    SpirvEmitter::BufRef SpirvEmitter::resolveBuffer(const ir::Instruction& ins, uint32_t fallback_binding)
    {
        uint32_t binding = fallback_binding;
        const auto* info = plan_.findInst(ins.source_offset);
        if (info != nullptr)
        {
            if (!info->resolved)
            {
                return {};
            }
            binding = info->binding;
        }
        const auto it = descriptors_.find(binding);
        if (it == descriptors_.end() ||
            (it->second.kind != ResourceKind::ssbo_ro && it->second.kind != ResourceKind::ssbo_rw &&
             it->second.kind != ResourceKind::unknown))
        {
            return {};
        }
        BufRef r{};
        r.var = it->second.var;
        r.binding = binding;
        if (it->second.is_array && info != nullptr)
        {
            r.non_uniform = info->index_non_uniform;
            const uint8_t head_sgpr =
                (ins.op == ir::OpKind::s_buffer_load || ins.op == ir::OpKind::s_load) ? ins.sbase : ins.srsrc;
            r.array_index = descriptorArrayIndex(head_sgpr, r.non_uniform, false);
            if (r.non_uniform)
            {
                requireNonUniformCap(it->second.kind);
            }
        }
        if (const auto* rb = plan_.findBinding(binding); rb != nullptr && (rb->runtime_stride || rb->offset_entry))
        {
            uint32_t entry = 0u;
            if (rb->uses_heap_typed_table && heap_typed_table_var_ != 0u)
            {
                r.uses_heap_typed_table = true;
                entry = r.array_index != 0u ? r.array_index : constU32(0u);
            }
            else if (rb->typed_table_slot != UINT32_MAX && plan_.typedBufferTable())
            {
                entry = constU32(rb->typed_table_slot);
            }
            r.table_entry = rb->runtime_stride ? entry : 0u;
            r.offset_entry = rb->offset_entry ? entry : 0u;
        }
        return r;
    }

    // Program word `word` (dword index from the start of the code), clamped into the embedded window.
    uint32_t SpirvEmitter::loadCodeWord(uint32_t word)
    {
        if (code_base_words_ != 0u)
        {
            word = emitBinop(spv::OpISub, ty_u32_, emitGlsl2(GLSLstd450UMax, ty_u32_, word, constU32(code_base_words_)),
                              constU32(code_base_words_));
        }
        const uint32_t idx = emitGlsl2(GLSLstd450UMin, ty_u32_, word, constU32(code_words_ - 1u));
        return emitLoad(ty_u32_, access(typePtr(spv::StorageClassPrivate, ty_u32_), code_var_, {idx}));
    }

    bool SpirvEmitter::failUnresolvedBuffer(const ir::Instruction& ins, std::string* error)
    {
        if (error != nullptr)
        {
            *error = "Unresolved buffer descriptor (raw 64-bit VGPR address or non-SSBO binding) at offset " +
                     std::to_string(ins.source_offset);
        }
        return false;
    }

    // Guest VA of a GLOBAL access without a binding: SGPR pair + 32-bit VGPR offset, or a 64-bit VGPR pair,
    // plus the signed instruction offset.
    uint32_t SpirvEmitter::globalGuestAddress(const ir::Instruction& ins)
    {
        auto sgpr = [&](uint32_t r) { return (r < num_sgprs_) ? emitLoad(ty_u32_, s_regs_[r]) : constU32(0u); };
        auto vgpr = [&](uint32_t r) { return (r < num_vgprs_) ? emitLoad(ty_u32_, v_regs_[r]) : constU32(0u); };
        uint32_t addr = 0;
        if (globalHasSgprBase(ins))
        {
            addr = emitBinop(spv::OpIAdd, u64Type(), makeU64(sgpr(ins.saddr), sgpr(ins.saddr + 1u)),
                              emitUnop(spv::OpUConvert, u64Type(), vgpr(ins.vaddr)));
        }
        else
        {
            addr = makeU64(vgpr(ins.vaddr), vgpr(ins.vaddr + 1u));
        }
        if (ins.simm != 0)
        {
            addr = emitBinop(spv::OpIAdd, u64Type(), addr,
                              constU64(static_cast<uint64_t>(static_cast<int64_t>(ins.simm))));
        }
        return addr;
    }

    // SMEM byte offset: the SGPR / M0 offset operand plus the immediate.
    uint32_t SpirvEmitter::smemByteOffset(const ir::Instruction& ins)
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

    // s_load / s_buffer_load from a base the program holds at run time: the guest address (s_load: the
    // SGPR pair, s_buffer_load: the V# base) translated through the address table. s_buffer_load dwords at
    // not wholly below NUM_RECORDS read 0, as does an address outside every table entry.
    void SpirvEmitter::emitSmemGuestLoad(const ir::Instruction& ins, uint32_t byte_offset)
    {
        const uint32_t u64 = u64Type();
        auto sgpr = [&](uint32_t r) { return (r < num_sgprs_) ? emitLoad(ty_u32_, s_regs_[r]) : constU32(0u); };
        const bool buffer = ins.op == ir::OpKind::s_buffer_load;
        uint32_t base = 0;
        uint32_t records = 0;
        if (buffer)
        {
            base = emitSext48(makeU64(sgpr(ins.sbase), laneAnd(sgpr(ins.sbase + 1u), 0xFFFFu)));
            records = sgpr(ins.sbase + 2u);
        }
        else
        {
            base = makeU64(sgpr(ins.sbase), sgpr(ins.sbase + 1u));
        }
        uint32_t offset = 0;
        uint32_t va = 0;
        if (buffer)
        {
            offset = alignDown(ty_u32_, byte_offset, 4u);
            va = emitBinop(spv::OpIAdd, u64, base, emitUnop(spv::OpUConvert, u64, offset));
        }
        else
        {
            // s_load: optional unsigned 32-bit SGPR offset + signed 21-bit immediate, dword-aligned.
            va = base;
            if (ins.src_count >= 2u && ins.src[1].type != ir::ValueRef::Kind::none &&
                ins.src[1].type != ir::ValueRef::Kind::null_reg &&
                !(ins.src[1].type == ir::ValueRef::Kind::imm_u32 && ins.src[1].imm == 0u))
            {
                va = emitBinop(spv::OpIAdd, u64, va, emitUnop(spv::OpUConvert, u64, readU32(ins.src[1])));
            }
            if (ins.simm != 0)
            {
                va = emitBinop(spv::OpIAdd, u64, va,
                               constU64(static_cast<uint64_t>(static_cast<int64_t>(ins.simm))));
            }
            va = alignDown(u64, va, 4u);
        }
        const uint32_t device = emitTranslateGuestAddress(va, 4u * ins.data_dwords);
        const uint32_t mapped = emitBinop(spv::OpINotEqual, ty_bool_, device, constU64(0u));
        for (uint32_t k = 0; k < ins.data_dwords; ++k)
        {
            writeSgprU32(ir::ValueRef::makeSgpr(static_cast<uint16_t>(ins.sdata + k), 1u), constU32(0u));
        }
        auto load = [&](uint32_t k, uint32_t at) {
            const uint32_t ptr =
                emitUnop(spv::OpConvertUToPtr, typePtr(spv::StorageClassPhysicalStorageBuffer, ty_u32_), at);
            uint32_t val = allocId();
            if (ins.glc)
            {
                pushInst(body_, spv::OpAtomicLoad,
                         {ty_u32_, val, ptr, constU32(spv::ScopeDevice), constU32(kMemSemAcquireDevice)});
            }
            else
            {
                pushInst(body_, spv::OpLoad, {ty_u32_, val, ptr, spv::MemoryAccessAlignedMask, 4u});
            }
            if (buffer)
            {
                const uint32_t end = emitBinop(spv::OpIAdd, ty_u32_, offset, constU32(4u * k + 4u));
                val = emitSelect(ty_u32_, emitBinop(spv::OpULessThanEqual, ty_bool_, end, records), val,
                                  constU32(0u));
            }
            writeSgprU32(ir::ValueRef::makeSgpr(static_cast<uint16_t>(ins.sdata + k), 1u), val);
        };
        emitIf(mapped, [&] {
            for (uint32_t k = 0; k < ins.data_dwords; ++k)
            {
                load(k, (k == 0u) ? device : emitBinop(spv::OpIAdd, u64, device, constU64(4u * k)));
            }
        });
        if (ins.data_dwords > 1u)
        {
            emitDwordsAcrossEntries(emitUnop(spv::OpLogicalNot, ty_bool_, mapped), va, ins.data_dwords, load);
        }
    }

    // Pointer to element `k` (of `elem_bytes`) at the target; 0 when the binding cannot be viewed as `elem_ty`.
    uint32_t SpirvEmitter::targetPtr(const MemTarget& t, uint32_t elem_ty, uint32_t elem_bytes, uint32_t k)
    {
        if (t.device != 0u)
        {
            const uint32_t u64 = u64Type();
            uint32_t a = (elem_bytes == 4u && t.device_dw != 0u) ? t.device_dw : alignDown(u64, t.device, elem_bytes);
            if (k != 0u)
            {
                a = emitBinop(spv::OpIAdd, u64, a, constU64(static_cast<uint64_t>(k) * elem_bytes));
            }
            return emitUnop(spv::OpConvertUToPtr, typePtr(spv::StorageClassPhysicalStorageBuffer, elem_ty), a);
        }
        if (elem_bytes == 4u && elem_ty == ty_u32_)
        {
            return bufPtr(t.buf, (k == 0u) ? t.dword_idx : emitBinop(spv::OpIAdd, ty_u32_, t.dword_idx, constU32(k)));
        }
        const uint32_t view = descriptors_.at(t.binding).is_array ? 0u : bufferView(t.binding, elem_ty, elem_bytes);
        if (view == 0u)
        {
            return 0u;
        }
        uint32_t idx = (elem_bytes == 4u) ? t.dword_idx
                                          : elemIndex(t.byte_addr, 3u);
        if (k != 0u)
        {
            idx = emitBinop(spv::OpIAdd, ty_u32_, idx, constU32(k));
        }
        return access(typePtr(spv::StorageClassStorageBuffer, elem_ty), view, {constU32(0u), idx});
    }

    uint32_t SpirvEmitter::targetLoad(const MemTarget& t, uint32_t ptr, bool coherent)
    {
        if (t.device == 0u)
        {
            return emitLoad(ty_u32_, ptr);
        }
        const uint32_t id = allocId();
        if (coherent)
        {
            pushInst(body_, spv::OpAtomicLoad,
                     {ty_u32_, id, ptr, constU32(spv::ScopeDevice), constU32(kMemSemAcquireDevice)});
        }
        else
        {
            pushInst(body_, spv::OpLoad, {ty_u32_, id, ptr, spv::MemoryAccessAlignedMask, 4u});
        }
        return id;
    }

    void SpirvEmitter::targetStore(const MemTarget& t, uint32_t ptr, uint32_t val, bool coherent)
    {
        if (t.device == 0u)
        {
            emitStore(ptr, val);
            return;
        }
        if (coherent)
        {
            pushInst(body_, spv::OpAtomicStore,
                     {ptr, constU32(spv::ScopeDevice), constU32(kMemSemReleaseDevice), val});
            return;
        }
        pushInst(body_, spv::OpStore, {ptr, val, spv::MemoryAccessAlignedMask, 4u});
    }

    // The low `bytes` (1 or 2) bytes of `val` at the target. A coherent (GLC) store at a device address keeps the
    // atomic pair: there is no 8- or 16-bit atomic store to make it device-coherent.
    void SpirvEmitter::targetSubdwordStore(const MemTarget& t, uint32_t val, uint32_t bytes, bool coherent)
    {
        if (t.device == 0u)
        {
            emitBufferSubdwordStore(t.buf, t.byte_addr, t.dword_idx, val, bytes);
            return;
        }
        if (!opts_.features.narrow_stores || coherent)
        {
            emitSubdwordStore(targetPtr(t, ty_u32_, 4u, 0u), spv::ScopeDevice, t.byte_addr, val, bytes);
            return;
        }
        emitNarrowStore(u64Type(), t.device, val, bytes, [&](uint32_t ty, uint32_t at) {
            return emitUnop(spv::OpConvertUToPtr, typePtr(spv::StorageClassPhysicalStorageBuffer, ty), at);
        });
    }

    // emitDwordsAcrossEntries for a multi-dword VMEM load or store between the VGPRs from `vdata` and the
    // device target `t`, under `cond` (0: always).
    void SpirvEmitter::emitRawDwordsAcrossEntries(const ir::Instruction& ins, const MemTarget& t, uint32_t cond,
                                                  uint32_t va_dw, uint32_t vdata, bool store)
    {
        const uint32_t ptr_ty = typePtr(spv::StorageClassPhysicalStorageBuffer, ty_u32_);
        emitDwordsAcrossEntries(cond, va_dw, ins.data_dwords, [&](uint32_t k, uint32_t device) {
            const uint32_t ptr = emitUnop(spv::OpConvertUToPtr, ptr_ty, device);
            if (store)
            {
                targetStore(t, ptr, emitLoad(ty_u32_, v_regs_[vdata + k]), ins.glc);
            }
            else
            {
                emitStore(v_regs_[vdata + k], targetLoad(t, ptr, ins.glc));
            }
        });
    }

    // A {buffer,global}_atomic_* on the target; returns the pre-op value (u32, or u64 for `wide`).
    uint32_t SpirvEmitter::emitTargetAtomic(const MemTarget& t, ir::AtomicKind kind, bool wide, uint32_t val,
                                            uint32_t cmp)
    {
        const uint32_t ity = wide ? u64Type() : ty_u32_;
        const uint32_t bytes = wide ? 8u : 4u;
        if (wide)
        {
            requireCap(spv::CapabilityInt64Atomics);
        }
        const bool float_minmax = kind == ir::AtomicKind::fmin || kind == ir::AtomicKind::fmax;
        if (float_minmax && (wide ? opts_.features.atomic_float64_min_max : opts_.features.atomic_float32_min_max))
        {
            const uint32_t fty = wide ? f64Type() : ty_f32_;
            if (const uint32_t fptr = targetPtr(t, fty, bytes, 0u); fptr != 0u)
            {
                requireCap(wide ? spv::CapabilityAtomicFloat64MinMaxEXT : spv::CapabilityAtomicFloat32MinMaxEXT);
                extensions_.insert("SPV_EXT_shader_atomic_float_min_max");
                const uint32_t old_val = allocId();
                pushInst(body_, kind == ir::AtomicKind::fmin ? spv::OpAtomicFMinEXT : spv::OpAtomicFMaxEXT,
                          {fty, old_val, fptr, constU32(spv::ScopeDevice),
                           constU32(kMemSemAcquireReleaseDevice), emitUnop(spv::OpBitcast, fty, val)});
                return emitUnop(spv::OpBitcast, ity, old_val);
            }
        }
        const uint32_t ptr = targetPtr(t, ity, bytes, 0u);
        if (ptr == 0u)
        {
            return 0u;
        }
        return emitAtomicRmw(kind, ptr, spv::ScopeDevice, val, cmp, ity);
    }

    uint32_t SpirvEmitter::emitMubufDwordIdx(const ir::Instruction& ins, uint32_t stride_bytes, const BufRef& buf)
    {
        return elemIndex(emitMubufByteAddr(ins, stride_bytes, buf));
    }

    // An idxen access without a traced stride to a runtime-stride binding scales the index by the stride in
    // its V# word 1, from the typed buffer table. The address is from the bound start (addBufferOffset).
    uint32_t SpirvEmitter::emitMubufByteAddr(const ir::Instruction& ins, uint32_t stride_bytes, const BufRef& buf)
    {
        if (buf.table_entry == 0u || !ins.mubuf_idxen || stride_bytes != 0u)
        {
            return addBufferOffset(buf, emitMubufByteAddr(ins, stride_bytes));
        }
        const uint32_t vw1 = typedTableWord(buf, buf.table_entry, 0u);
        const uint32_t stride = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw1, constU32(16u)), 0x3FFFu);
        return addBufferOffset(buf, emitMubufByteAddr(ins, 0u, stride));
    }

    // Word `word` of typed buffer table entry `entry`, in the table `buf` reads (typed_buffer_table_layout).
    uint32_t SpirvEmitter::typedTableWord(const BufRef& buf, uint32_t entry, uint32_t word)
    {
        const uint32_t table = buf.uses_heap_typed_table ? heap_typed_table_var_
                                                         : descriptors_.at(plan_.typedBufferTable()->binding).var;
        uint32_t idx = emitBinop(spv::OpIMul, ty_u32_, entry, constU32(typed_buffer_table_layout::kEntryWords));
        if (word != 0u)
        {
            idx = emitBinop(spv::OpIAdd, ty_u32_, idx, constU32(word));
        }
        return addressTableWord(table, idx);
    }

    // `byte_addr` (from the V# base) as an offset into the bound storage buffer: a binding with an offset entry is
    // bound from the aligned address below the base, and word 3 of its entry holds the bytes in between.
    uint32_t SpirvEmitter::addBufferOffset(const BufRef& buf, uint32_t byte_addr)
    {
        if (buf.offset_entry == 0u)
        {
            return byte_addr;
        }
        // An address past 4 GiB (a negative offset) stays out of bounds instead of wrapping into the bytes below.
        const uint32_t sum = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, typedTableWord(buf, buf.offset_entry, 3u));
        return emitGlsl2(GLSLstd450UMax, ty_u32_, sum, byte_addr);
    }

    // `stride_id`, when nonzero, is the stride as a run-time value (from the typed buffer table).
    uint32_t SpirvEmitter::emitMubufByteAddr(const ir::Instruction& ins, uint32_t stride_bytes, uint32_t stride_id)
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

    // Untyped MUBUF (buffer_{load,store}[_sub], buffer_atomic*) through a run-time V# in s[srsrc..srsrc+3]:
    // decodes BASE/STRIDE/NUM_RECORDS/OOB_SELECT from the SGPRs, translates the guest VA through the address
    // table, and accesses PhysicalStorageBuffer64. Out-of-bounds or unmapped lanes read 0 and drop writes.
    bool SpirvEmitter::emitMubufGuest(const ir::Instruction& ins, ir::AtomicKind legacy_atomic_kind,
                                      bool is_legacy_atomic, std::string* error)
    {
        using Op = ir::OpKind;
        if (plan_.addressTable() == nullptr)
        {
            return failMsg(error, "Raw MUBUF address without an address table binding");
        }

        uint32_t merge_lbl = 0;
        beginExecGuard(merge_lbl);

        const uint32_t u64 = u64Type();
        auto sgpr = [&](uint32_t r) { return (r < num_sgprs_) ? emitLoad(ty_u32_, s_regs_[r]) : constU32(0u); };
        const uint32_t vw0 = sgpr(ins.srsrc);
        const uint32_t vw1 = sgpr(ins.srsrc + 1u);
        const uint32_t vw2 = sgpr(ins.srsrc + 2u);
        const uint32_t vw3 = sgpr(ins.srsrc + 3u);

        const uint32_t base = emitSext48(makeU64(vw0, laneAnd(vw1, 0xFFFFu)));
        const uint32_t stride =
            laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw1, constU32(16u)), 0x3FFFu);
        const uint32_t oob_sel =
            laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw3, constU32(28u)), 3u);
        const uint32_t byte_addr = emitMubufByteAddr(ins, 0u, stride);

        const uint32_t index = ins.mubuf_idxen ? emitLoad(ty_u32_, v_regs_[ins.vaddr]) : constU32(0u);
        const uint32_t idx_ok = emitBinop(spv::OpULessThan, ty_bool_, index, vw2);
        const uint32_t raw_ok = emitBinop(spv::OpULessThan, ty_bool_, byte_addr, vw2);
        const uint32_t nz_ok = emitBinop(spv::OpINotEqual, ty_bool_, vw2, constU32(0u));

        uint32_t elem_off = constU32(ins.mubuf_offset);
        bool has_elem_term = (ins.mubuf_offset != 0u);
        if (ins.mubuf_offen)
        {
            const uint32_t voff_reg = ins.mubuf_idxen ? (ins.vaddr + 1u) : ins.vaddr;
            const uint32_t voff = emitLoad(ty_u32_, v_regs_[voff_reg]);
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
        const uint32_t is_raw = emitBinop(
            spv::OpLogicalOr, ty_bool_, is_oob3, emitBinop(spv::OpIEqual, ty_bool_, stride, constU32(0u)));
        const uint32_t in_bounds = emitSelect(
            ty_bool_, is_raw, raw_ok,
            emitSelect(ty_bool_, is_oob2, nz_ok, emitSelect(ty_bool_, is_oob1, idx_ok, oob0_ok)));
        // Dword loads and stores range-check each dword (a load straddling the end returns its leading dwords and
        // zeros): dword k ends at byte 4 (k + 1) of the access, within NUM_RECORDS (raw) or the stride (OOB 0).
        const bool per_dword = (ins.op == Op::buffer_load || ins.op == Op::buffer_store) && ins.data_dwords > 1u;
        auto dword_ok = [&](uint32_t k) {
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
        auto if_dword = [&](uint32_t k, const auto& body) {
            if (!per_dword || k == 0u)
            {
                body();
                return;
            }
            emitIf(dword_ok(k), body);
        };

        const uint32_t va = emitBinop(spv::OpIAdd, u64, base, emitUnop(spv::OpUConvert, u64, byte_addr));
        MemTarget t{};
        t.device = emitTranslateGuestAddress(
            va, (ins.op == Op::buffer_load || ins.op == Op::buffer_store) ? 4u * ins.data_dwords : 4u);
        t.byte_addr = emitUnop(spv::OpUConvert, ty_u32_, va);
        const uint32_t mapped = emitBinop(spv::OpINotEqual, ty_bool_, t.device, constU64(0u));
        const uint32_t hit = emitBinop(spv::OpLogicalAnd, ty_bool_, in_bounds, mapped);

        const uint32_t hit_lbl = allocId();
        const uint32_t miss_lbl = allocId();
        const uint32_t hit_merge = allocId();
        pushInst(body_, spv::OpSelectionMerge, {hit_merge, 0u});
        pushInst(body_, spv::OpBranchConditional, {hit, hit_lbl, miss_lbl});

        pushInst(body_, spv::OpLabel, {hit_lbl});
        t.device_dw = alignDown(u64, t.device, 4u);
        if (ins.op == Op::buffer_load)
        {
            for (uint32_t k = 0; k < ins.data_dwords; ++k)
            {
                const uint32_t ptr = targetPtr(t, ty_u32_, 4u, k);
                const uint32_t val = targetLoad(t, ptr, ins.glc);
                emitStore(v_regs_[ins.vdata + k], k != 0u && per_dword ? emitSelect(ty_u32_, dword_ok(k), val, constU32(0u)) : val);
            }
        }
        else if (ins.op == Op::buffer_store)
        {
            for (uint32_t k = 0; k < ins.data_dwords; ++k)
            {
                if_dword(k, [&] {
                    const uint32_t ptr = targetPtr(t, ty_u32_, 4u, k);
                    targetStore(t, ptr, emitLoad(ty_u32_, v_regs_[ins.vdata + k]), ins.glc);
                });
            }
        }
        else if (ins.op == Op::buffer_load_sub)
        {
            emitStore(v_regs_[ins.vdata],
                      subdwordLoadResult(ins, targetLoad(t, targetPtr(t, ty_u32_, 4u, 0u), ins.glc), t.byte_addr));
        }
        else if (ins.op == Op::buffer_store_sub)
        {
            targetSubdwordStore(t, subdwordStoreValue(ins), ins.mem_bytes, ins.glc);
        }
        else if (is_legacy_atomic)
        {
            const uint32_t ptr = targetPtr(t, ty_u32_, 4u, 0u);
            const uint32_t val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
            const uint32_t cmp = (legacy_atomic_kind == ir::AtomicKind::cmpswap)
                                     ? emitLoad(ty_u32_, v_regs_[ins.vdata + 1u])
                                     : 0u;
            const uint32_t old_val = emitAtomicRmw(legacy_atomic_kind, ptr, spv::ScopeDevice, val, cmp);
            if (ins.glc)
            {
                emitStore(v_regs_[ins.vdata], old_val);
            }
        }
        else
        {
            const bool wide = ins.mem_bytes == 8u;
            const auto [val, cmp] = atomicOperands(ins, ins.vdata, wide);
            const uint32_t old_val = emitTargetAtomic(t, ins.atomic, wide, val, cmp);
            if (old_val == 0u)
            {
                return failMsg(error, "Unsupported raw MUBUF atomic");
            }
            if (ins.glc)
            {
                writeAtomicResult(ins.vdata, old_val, wide);
            }
        }
        pushInst(body_, spv::OpBranch, {hit_merge});

        pushInst(body_, spv::OpLabel, {miss_lbl});
        if (ins.op == Op::buffer_load)
        {
            for (uint32_t k = 0; k < ins.data_dwords; ++k)
            {
                emitStore(v_regs_[ins.vdata + k], constU32(0u));
            }
        }
        else if (ins.op == Op::buffer_load_sub)
        {
            emitStore(v_regs_[ins.vdata], subdwordLoadResult(ins, constU32(0u), t.byte_addr));
        }
        else if ((is_legacy_atomic || ins.op == Op::buffer_atomic) && ins.glc)
        {
            emitStore(v_regs_[ins.vdata], constU32(0u));
            if (ins.op == Op::buffer_atomic && ins.mem_bytes == 8u && ins.vdata + 1u < num_vgprs_)
            {
                emitStore(v_regs_[ins.vdata + 1u], constU32(0u));
            }
        }
        if ((ins.op == Op::buffer_load || ins.op == Op::buffer_store) && ins.data_dwords > 1u)
        {
            const uint32_t ptr_ty = typePtr(spv::StorageClassPhysicalStorageBuffer, ty_u32_);
            emitDwordsAcrossEntries(in_bounds, alignDown(u64, va, 4u), ins.data_dwords, [&](uint32_t k, uint32_t device) {
                if_dword(k, [&] {
                    const uint32_t ptr = emitUnop(spv::OpConvertUToPtr, ptr_ty, device);
                    if (ins.op == Op::buffer_store)
                    {
                        targetStore(t, ptr, emitLoad(ty_u32_, v_regs_[ins.vdata + k]), ins.glc);
                    }
                    else
                    {
                        emitStore(v_regs_[ins.vdata + k], targetLoad(t, ptr, ins.glc));
                    }
                });
            });
        }
        pushInst(body_, spv::OpBranch, {hit_merge});

        pushInst(body_, spv::OpLabel, {hit_merge});
        endExecGuard(merge_lbl);
        return true;
    }

    // buffer_{load,store}_{u,s}{byte,short}[_d16[_hi]]
    bool SpirvEmitter::emitBufferSub(const ir::Instruction& ins, std::string* error)
    {
        const auto* info = plan_.findInst(ins.source_offset);
        if (info != nullptr && info->raw_address)
        {
            return emitMubufGuest(ins, ir::AtomicKind::add, false, error);
        }
        const uint32_t stride = (info != nullptr) ? info->stride_bytes : 0u;
        const bool is_load = (ins.op == ir::OpKind::buffer_load_sub);
        const BufRef buf = resolveBuffer(ins, is_load ? 0u : 1u);
        if (buf.var == 0u)
        {
            return failUnresolvedBuffer(ins, error);
        }
        uint32_t merge_lbl = 0;
        beginExecGuard(merge_lbl);
        const uint32_t byte_addr = emitMubufByteAddr(ins, stride, buf);
        const uint32_t dword_idx = elemIndex(byte_addr);
        if (is_load)
        {
            emitStore(v_regs_[ins.vdata],
                      subdwordLoadResult(ins, emitLoad(ty_u32_, bufPtr(buf, dword_idx)), byte_addr));
        }
        else
        {
            emitBufferSubdwordStore(buf, byte_addr, dword_idx, subdwordStoreValue(ins), ins.mem_bytes);
        }
        endExecGuard(merge_lbl);
        return true;
    }

    // A sub-dword load's VDATA value from its containing dword `word` at `byte_addr` (D16 forms keep the other
    // half of VDATA).
    uint32_t SpirvEmitter::subdwordLoadResult(const ir::Instruction& ins, uint32_t word, uint32_t byte_addr)
    {
        const uint32_t bits = ins.mem_bytes * 8u;
        const uint32_t sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(byte_addr, 3u), constU32(3u));
        uint32_t v = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, word, sh), (1u << bits) - 1u);
        if (ins.mem_signed)
        {
            const uint32_t s = constU32(32u - bits);
            v = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, s), s);
        }
        if (ins.mem_d16)
        {
            const uint32_t old_val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
            v = ins.mem_d16_hi
                    ? emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(old_val, 0x0000FFFFu),
                                 emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, constU32(16u)))
                    : emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(old_val, 0xFFFF0000u), laneAnd(v, 0xFFFFu));
        }
        return v;
    }

    uint32_t SpirvEmitter::subdwordStoreValue(const ir::Instruction& ins)
    {
        uint32_t v = emitLoad(ty_u32_, v_regs_[ins.vdata]);
        if (ins.mem_d16_hi)
        {
            v = emitBinop(spv::OpShiftRightLogical, ty_u32_, v, constU32(16u));
        }
        return v;
    }

    // Data operands of a 32- or 64-bit atomic starting at VGPR `vdata`: the source, and the compare value of
    // the cmpswap kinds (which follows the source).
    std::pair<uint32_t, uint32_t> SpirvEmitter::atomicOperands(const ir::Instruction& ins, uint32_t vdata, bool wide)
    {
        auto v = [&](uint32_t r) { return (r < num_vgprs_) ? emitLoad(ty_u32_, v_regs_[r]) : constU32(0u); };
        const bool has_cmp = ins.atomic == ir::AtomicKind::cmpswap || ins.atomic == ir::AtomicKind::fcmpswap;
        if (!wide)
        {
            return {v(vdata), has_cmp ? v(vdata + 1u) : 0u};
        }
        const uint32_t val = makeU64(v(vdata), v(vdata + 1u));
        return {val, has_cmp ? makeU64(v(vdata + 2u), v(vdata + 3u)) : 0u};
    }

    // Writes an atomic's pre-op value (u32, or u64 for `wide`) to VGPR `reg` (and reg + 1).
    void SpirvEmitter::writeAtomicResult(uint32_t reg, uint32_t old_val, bool wide)
    {
        if (!wide)
        {
            emitStore(v_regs_[reg], old_val);
            return;
        }
        const auto [lo, hi] = splitU64(old_val);
        emitStore(v_regs_[reg], lo);
        if (reg + 1u < num_vgprs_)
        {
            emitStore(v_regs_[reg + 1u], hi);
        }
    }

    // The memory part of a GLOBAL instruction at `t`, inside its EXEC guard.
    bool SpirvEmitter::emitGlobalAccess(const ir::Instruction& ins, const MemTarget& t, std::string* error)
    {
        using Op = ir::OpKind;
        switch (ins.op)
        {
        case Op::global_load:
            for (uint32_t k = 0; k < ins.data_dwords; ++k)
            {
                const uint32_t ptr = targetPtr(t, ty_u32_, 4u, k);
                emitStore(v_regs_[ins.vdata + k], targetLoad(t, ptr, ins.glc));
            }
            return true;
        case Op::global_store:
            for (uint32_t k = 0; k < ins.data_dwords; ++k)
            {
                const uint32_t ptr = targetPtr(t, ty_u32_, 4u, k);
                targetStore(t, ptr, emitLoad(ty_u32_, v_regs_[ins.vdata + k]), ins.glc);
            }
            return true;
        case Op::global_load_sub:
            emitStore(v_regs_[ins.vdata],
                       subdwordLoadResult(ins, targetLoad(t, targetPtr(t, ty_u32_, 4u, 0u), ins.glc),
                                          t.byte_addr));
            return true;
        case Op::global_store_sub:
            targetSubdwordStore(t, subdwordStoreValue(ins), ins.mem_bytes, ins.glc);
            return true;
        default:
        {
            const bool wide = ins.mem_bytes == 8u;
            const auto [val, cmp] = atomicOperands(ins, ins.vdata, wide);
            const uint32_t old_val = emitTargetAtomic(t, ins.atomic, wide, val, cmp);
            if (old_val == 0u)
            {
                return failMsg(error, "64-bit or float atomic on a bindless buffer array");
            }
            if (ins.dst.type == ir::ValueRef::Kind::vgpr)
            {
                writeAtomicResult(ins.vdst, old_val, wide);
            }
            return true;
        }
        }
    }

    // What a GLOBAL access that reaches no memory returns: 0 for loads (D16 forms keep the other half) and
    // atomic results.
    void SpirvEmitter::writeGlobalMiss(const ir::Instruction& ins, uint32_t byte_addr)
    {
        using Op = ir::OpKind;
        if (ins.op == Op::global_load)
        {
            for (uint32_t k = 0; k < ins.data_dwords; ++k)
            {
                emitStore(v_regs_[ins.vdata + k], constU32(0u));
            }
        }
        else if (ins.op == Op::global_load_sub)
        {
            emitStore(v_regs_[ins.vdata], subdwordLoadResult(ins, constU32(0u), byte_addr));
        }
        else if (ins.op == Op::global_atomic && ins.dst.type == ir::ValueRef::Kind::vgpr)
        {
            for (uint32_t k = 0; k < ins.dst.dwords && ins.vdst + k < num_vgprs_; ++k)
            {
                emitStore(v_regs_[ins.vdst + k], constU32(0u));
            }
        }
    }

    // GLOBAL load/store/atomic. Accesses whose base the resource tracker bound go to that binding at the
    // 32-bit offset; the others (raw_address) translate their 64-bit guest VA through the address table and
    // use a PhysicalStorageBuffer pointer. A VA outside the table reads 0 and drops writes. Loads from
    // s_getpc_b64-derived addresses read the embedded code words.
    bool SpirvEmitter::emitGlobal(const ir::Instruction& ins, std::string* error)
    {
        using Op = ir::OpKind;
        const auto* info = plan_.findInst(ins.source_offset);
        const bool raw = info != nullptr && info->raw_address;
        const bool is_load = ins.op == Op::global_load || ins.op == Op::global_load_sub;
        const bool code_only = info != nullptr && info->code_address && is_load && code_var_ != 0u;
        MemTarget t{};
        if (!raw && !code_only)
        {
            const uint32_t fallback = is_load ? ((ins.saddr == 2u) ? 1u : 0u) : 1u;
            t.buf = resolveBuffer(ins, fallback);
            if (t.buf.var == 0u)
            {
                return failUnresolvedBuffer(ins, error);
            }
            t.binding = (info != nullptr) ? info->binding : fallback;
        }
        else if (raw && plan_.addressTable() == nullptr)
        {
            return failMsg(error, "Raw global address without an address table binding");
        }

        uint32_t merge_lbl = 0;
        beginExecGuard(merge_lbl);
        if (!raw && !code_only)
        {
            uint32_t byte_addr = emitLoad(ty_u32_, v_regs_[ins.vaddr]);
            if (ins.simm != 0)
            {
                byte_addr = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, constU32(static_cast<uint32_t>(ins.simm)));
            }
            t.byte_addr = addBufferOffset(t.buf, byte_addr);
            t.dword_idx = elemIndex(t.byte_addr);
            if (!emitGlobalAccess(ins, t, error))
            {
                return false;
            }
            endExecGuard(merge_lbl);
            return true;
        }

        uint32_t code_merge = 0;
        if (is_load && code_var_ != 0u && !globalHasSgprBase(ins) && ins.vaddr + 1u < num_vgprs_)
        {
            // A 64-bit VGPR address formed from s_getpc_b64 plus an offset: a lookup table inside the program.
            const uint32_t hi = emitLoad(ty_u32_, v_regs_[ins.vaddr + 1u]);
            const uint32_t is_code = emitBinop(spv::OpIEqual, ty_bool_, hi, constU32(kCodeAddrHi));
            const uint32_t code_lbl = allocId();
            const uint32_t data_lbl = allocId();
            code_merge = allocId();
            pushInst(body_, spv::OpSelectionMerge, {code_merge, 0u});
            pushInst(body_, spv::OpBranchConditional, {is_code, code_lbl, data_lbl});
            pushInst(body_, spv::OpLabel, {code_lbl});
            uint32_t byte_addr = emitLoad(ty_u32_, v_regs_[ins.vaddr]);
            if (ins.simm != 0)
            {
                byte_addr = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, constU32(static_cast<uint32_t>(ins.simm)));
            }
            const uint32_t base_idx = elemIndex(byte_addr);
            if (ins.op == Op::global_load_sub)
            {
                emitStore(v_regs_[ins.vdata], subdwordLoadResult(ins, loadCodeWord(base_idx), byte_addr));
            }
            for (uint32_t k = 0; ins.op == Op::global_load && k < ins.data_dwords; ++k)
            {
                emitStore(v_regs_[ins.vdata + k],
                           loadCodeWord(emitBinop(spv::OpIAdd, ty_u32_, base_idx, constU32(k))));
            }
            pushInst(body_, spv::OpBranch, {code_merge});
            pushInst(body_, spv::OpLabel, {data_lbl});
        }
        if (code_only)
        {
            writeGlobalMiss(ins, emitLoad(ty_u32_, v_regs_[ins.vaddr]));
            if (code_merge != 0u)
            {
                pushInst(body_, spv::OpBranch, {code_merge});
                pushInst(body_, spv::OpLabel, {code_merge});
            }
            endExecGuard(merge_lbl);
            return true;
        }
        const uint32_t va = globalGuestAddress(ins);
        t.device = emitTranslateGuestAddress(
            va, (ins.op == Op::global_load || ins.op == Op::global_store) ? 4u * ins.data_dwords : 4u);
        t.byte_addr = emitUnop(spv::OpUConvert, ty_u32_, va);
        const uint32_t hit = emitBinop(spv::OpINotEqual, ty_bool_, t.device, constU64(0u));
        const uint32_t hit_lbl = allocId();
        const uint32_t miss_lbl = allocId();
        const uint32_t hit_merge = allocId();
        pushInst(body_, spv::OpSelectionMerge, {hit_merge, 0u});
        pushInst(body_, spv::OpBranchConditional, {hit, hit_lbl, miss_lbl});
        pushInst(body_, spv::OpLabel, {hit_lbl});
        t.device_dw = alignDown(u64Type(), t.device, 4u);
        if (!emitGlobalAccess(ins, t, error))
        {
            return false;
        }
        pushInst(body_, spv::OpBranch, {hit_merge});
        pushInst(body_, spv::OpLabel, {miss_lbl});
        writeGlobalMiss(ins, t.byte_addr);
        if ((ins.op == Op::global_load || ins.op == Op::global_store) && ins.data_dwords > 1u)
        {
            emitRawDwordsAcrossEntries(ins, t, 0u, alignDown(u64Type(), va, 4u), ins.vdata,
                                       ins.op == Op::global_store);
        }
        pushInst(body_, spv::OpBranch, {hit_merge});
        pushInst(body_, spv::OpLabel, {hit_merge});
        if (code_merge != 0u)
        {
            pushInst(body_, spv::OpBranch, {code_merge});
            pushInst(body_, spv::OpLabel, {code_merge});
        }
        endExecGuard(merge_lbl);
        return true;
    }

    // A typed access whose format is only in the V# at run time, on a texel buffer lowered to a storage
    // buffer (lowerTypedBuffersToStorage). Stride, NUM_RECORDS, FORMAT, DST_SEL and OOB_SELECT come from
    // the typed buffer table. Out-of-bounds elements (index >= NUM_RECORDS when structured, byte offset >=
    // NUM_RECORDS when raw) read 0 and drop stores, and no access leaves the V#'s range.
    bool SpirvEmitter::emitBufferTypedRuntime(const ir::Instruction& ins, const ResourceBinding& rb,
                                              std::string* error)
    {
        const bool is_load = (ins.op == ir::OpKind::buffer_load_format);
        const BufRef buf = resolveBuffer(ins, is_load ? 0u : 1u);
        if (buf.var == 0u)
        {
            return failUnresolvedBuffer(ins, error);
        }
        const uint32_t active = emitLoad(ty_bool_, exec_var_);
        uint32_t table = 0u;
        uint32_t entry = 0u;
        if (rb.uses_heap_typed_table)
        {
            if (heap_typed_table_var_ == 0u)
            {
                return failUnresolvedBuffer(ins, error);
            }
            table = heap_typed_table_var_;
            entry = buf.array_index != 0u ? emitSelect(ty_u32_, active, buf.array_index, constU32(0u))
                                          : constU32(0u);
        }
        else
        {
            const auto* table_b = plan_.typedBufferTable();
            if (table_b == nullptr)
            {
                return failUnresolvedBuffer(ins, error);
            }
            table = descriptors_.at(table_b->binding).var;
            entry = constU32(rb.typed_table_slot);
        }
        if (is_load && !ins.mem_d16)
        {
            // The element's byte offset without the index term, which the helper scales by the V#'s stride.
            ir::Instruction rest = ins;
            if (ins.mubuf_idxen)
            {
                rest.mubuf_idxen = false;
                rest.vaddr = static_cast<uint8_t>(ins.vaddr + (ins.mubuf_offen ? 1u : 0u));
            }
            const uint32_t off = emitMubufByteAddr(rest, 1u);
            const uint32_t index = ins.mubuf_idxen ? emitLoad(ty_u32_, v_regs_[ins.vaddr]) : constU32(0u);
            const uint32_t array_index =
                buf.array_index != 0u ? emitSelect(ty_u32_, active, buf.array_index, constU32(0u)) : 0u;
            const uint32_t texel = emitTypedLoadCall(buf, table, entry, array_index, index, off);
            for (uint32_t c = 0; c < ins.fmt_channels; ++c)
            {
                writeVgprU32(static_cast<uint16_t>(ins.vdata + c), extract(ty_u32_, texel, c));
            }
            return true;
        }
        const TypedElement el = typedRuntimeElement(
            table, entry, active, [&](uint32_t stride) { return emitMubufByteAddr(ins, 0u, stride); },
            [&]() { return ins.mubuf_idxen ? emitLoad(ty_u32_, v_regs_[ins.vaddr]) : constU32(0u); });
        const uint32_t channels = ins.fmt_channels;

        if (is_load)
        {
            const uint32_t result_var = allocId();
            pushInst(func_vars_, spv::OpVariable,
                      {typePtr(spv::StorageClassFunction, ty_uvec4_), result_var, spv::StorageClassFunction});
            emitStore(result_var, makeVector(ty_u32_, {constU32(0u), constU32(0u), constU32(0u), constU32(0u)}));
            const uint32_t m = openIf(el.in_bounds);
            std::array<uint32_t, 4> words{};
            for (uint32_t k = 0; k < 4u; ++k)
            {
                words[k] = emitLoad(ty_u32_, bufPtr(buf, emitGlsl2(GLSLstd450UMin, ty_u32_, el.dwordAt(*this, k), el.last_dw)));
            }
            const uint32_t sub_shift = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(el.addr, 3u), constU32(3u));
            emitStore(result_var, emitTypedDecodeCall(el.fmt, el.sel, sub_shift, words));
            closeIf(m);
            const uint32_t texel = emitLoad(ty_uvec4_, result_var);
            std::array<uint32_t, 4> vals{};
            for (uint32_t c = 0; c < 4u; ++c)
            {
                vals[c] = extract(ty_u32_, texel, c);
            }
            if (!ins.mem_d16)
            {
                for (uint32_t c = 0; c < channels; ++c)
                {
                    writeVgprU32(static_cast<uint16_t>(ins.vdata + c), vals[c]);
                }
            }
            else
            {
                for (uint32_t c = 0; c < channels; c += 2)
                {
                    const uint32_t lo = vals[c];
                    const uint32_t hi = (c + 1u < channels) ? vals[c + 1u] : constU32(0u);
                    uint32_t packed = emitSelect(ty_u32_, el.is_float,
                                                  emitPackHalf2x16(bitcastU32ToF32(lo), bitcastU32ToF32(hi)),
                                                  packU16x2(lo, hi));
                    if (ins.mem_d16_hi)
                    {
                        const uint32_t old_val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
                        packed = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(old_val, 0xFFFFu),
                                            emitBinop(spv::OpShiftLeftLogical, ty_u32_, packed, constU32(16u)));
                    }
                    writeVgprU32(static_cast<uint16_t>(ins.vdata + c / 2u), packed);
                }
            }
        }
        else
        {
            std::array<uint32_t, 4> vals = readTypedChannels(ins, true);
            if (ins.mem_d16)
            {
                const auto ints = readTypedChannels(ins, false);
                for (uint32_t c = 0; c < 4u; ++c)
                {
                    vals[c] = emitSelect(ty_u32_, el.is_float, vals[c], ints[c]);
                }
            }
            for (uint32_t c = channels; c < 4u; ++c)
            {
                vals[c] = constU32(0u);
            }
            typedRuntimeStore(buf, el, vals);
        }
        return true;
    }

    // [t]buffer_{load,store}_format_*: software conversion when the format is static (MTBUF) or comes
    // from a compile-time V#; otherwise a texel buffer view performs it, or without texel buffers
    // emitBufferTypedRuntime from the V# words in the typed buffer table.
    bool SpirvEmitter::emitBufferTyped(const ir::Instruction& ins, std::string* error)
    {
        const auto* info = plan_.findInst(ins.source_offset);
        if (info == nullptr || !info->resolved)
        {
            return failUnresolvedBuffer(ins, error);
        }
        const auto& di = descriptors_.at(info->binding);

        std::array<uint32_t, 4> sel{4u, 5u, 6u, 7u};
        if (info->buf_word3_known)
        {
            for (uint32_t c = 0; c < 4u; ++c)
            {
                sel[c] = (info->buf_word3 >> (3u * c)) & 7u;
            }
        }

        if (!ins.buf_fmt_static && !info->buf_word3_known)
        {
            if (const auto* rb = plan_.findBinding(info->binding);
                rb != nullptr && (rb->typed_table_slot != UINT32_MAX || rb->uses_heap_typed_table))
            {
                return emitBufferTypedRuntime(ins, *rb, error);
            }
        }

        if (isTexelBufferKind(di.kind))
        {
            return emitTexelBufferAccess(ins, *info, di, error);
        }
        return emitFormattedBufferAccess(ins, *info, sel, error);
    }

    std::array<uint32_t, 4> SpirvEmitter::readTypedChannels(const ir::Instruction& ins, bool float_kind)
    {
        const uint32_t channels = ins.fmt_channels;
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
    }

    void SpirvEmitter::writeTypedChannels(const ir::Instruction& ins, const std::array<uint32_t, 4>& vals,
                                          bool float_kind)
    {
        const uint32_t channels = ins.fmt_channels;
        if (!ins.mem_d16)
        {
            for (uint32_t c = 0; c < channels; ++c)
            {
                emitStore(v_regs_[ins.vdata + c], vals[c]);
            }
            return;
        }
        for (uint32_t c = 0; c < channels; c += 2)
        {
            const uint32_t lo = vals[c];
            const uint32_t hi = (c + 1u < channels) ? vals[c + 1u] : constU32(0u);
            uint32_t packed = float_kind ? emitPackHalf2x16(bitcastU32ToF32(lo), bitcastU32ToF32(hi))
                                         : packU16x2(lo, hi);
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
            emitStore(v_regs_[ins.vdata + c / 2u], packed);
        }
    }

    // A typed access through a texel buffer view, which converts the format.
    bool SpirvEmitter::emitTexelBufferAccess(const ir::Instruction& ins, const InstResourceInfo& info,
                                             const DescriptorInfo& di, std::string* error)
    {
        const bool is_load = (ins.op == ir::OpKind::buffer_load_format);
        const uint32_t channels = ins.fmt_channels;
        if (ins.mubuf_offen || ins.mubuf_offset != 0u ||
            !(ins.src[2].type == ir::ValueRef::Kind::null_reg ||
              (ins.src[2].type == ir::ValueRef::Kind::imm_u32 && ins.src[2].imm == 0u)))
        {
            return failMsg(error, "Unsupported byte offset on a runtime-format typed buffer access");
        }
        if (is_load && !info.indexed && !ins.mem_d16)
        {
            // No EXEC guard: the fetch runs for every lane and only the register writes are selected
            // on EXEC. The hardware bounds-checks a texel buffer fetch against NUM_RECORDS (out of range
            // reads 0), which active lanes already rely on, so any index from an inactive lane is safe;
            // only a bindless array index could be out of range, hence !indexed. Guarded, the RADV form
            // of ScreenProbes_ActivateRays had 1,915 `if (exec)` around fetches all branching on one
            // EXEC phi, and nir_opt_if's evaluate_condition_use, which visits every use of an if's
            // condition for each such if, took 12.5 s of its 25.5 s compile (drm-shim RADV, 2026-11-30).
            const uint32_t tb = loadDescriptor(info.binding, false, ins.srsrc, info.index_non_uniform);
            const uint32_t index = ins.mubuf_idxen ? emitLoad(ty_u32_, v_regs_[ins.vaddr]) : constU32(0u);
            const uint32_t texel = allocId();
            pushInst(body_, (di.kind == ResourceKind::storage_texel_buffer) ? spv::OpImageRead : spv::OpImageFetch,
                      {vec4TypeOf(di.stype), texel, tb, index});
            const auto vals = texelToU32(texel, di.stype);
            for (uint32_t c = 0; c < channels; ++c)
            {
                writeVgprU32(static_cast<uint16_t>(ins.vdata + c), vals[c]);
            }
            return true;
        }
        uint32_t merge_lbl = 0;
        beginExecGuard(merge_lbl);
        const uint32_t tb = loadDescriptor(info.binding, info.indexed, ins.srsrc, info.index_non_uniform);
        const uint32_t index = ins.mubuf_idxen ? emitLoad(ty_u32_, v_regs_[ins.vaddr]) : constU32(0u);
        if (is_load)
        {
            const uint32_t texel = allocId();
            pushInst(body_, (di.kind == ResourceKind::storage_texel_buffer) ? spv::OpImageRead : spv::OpImageFetch,
                      {vec4TypeOf(di.stype), texel, tb, index});
            writeTypedChannels(ins, texelToU32(texel, di.stype), di.stype == SampledType::f32);
        }
        else
        {
            if (di.kind != ResourceKind::storage_texel_buffer)
            {
                return failMsg(error, "Typed buffer store to a read-only texel buffer binding");
            }
            const auto vals = readTypedChannels(ins, di.stype == SampledType::f32);
            std::vector<uint32_t> comps;
            for (const uint32_t v : vals)
            {
                comps.push_back((di.stype == SampledType::u32) ? v
                                                                : emitUnop(spv::OpBitcast, scalarTypeOf(di.stype), v));
            }
            pushInst(body_, spv::OpImageWrite, {tb, index, makeVector(scalarTypeOf(di.stype), comps)});
        }
        endExecGuard(merge_lbl);
        return true;
    }

    // A typed access converted in the shader: the format is static (MTBUF) or comes from a compile-time V#.
    bool SpirvEmitter::emitFormattedBufferAccess(const ir::Instruction& ins, const InstResourceInfo& info,
                                                 const std::array<uint32_t, 4>& sel, std::string* error)
    {
        const bool is_load = (ins.op == ir::OpKind::buffer_load_format);
        const uint32_t fmt_id = ins.buf_fmt_static ? ins.buf_fmt
                                                   : (info.buf_word3_known ? ((info.buf_word3 >> 12) & 0x7Fu) : 0u);
        const auto fmt = decodeBufFormat(fmt_id);
        if (!fmt.has_value())
        {
            return failMsg(error, "Unsupported or unknown buffer format " + std::to_string(fmt_id));
        }
        const BufRef buf = resolveBuffer(ins, is_load ? 0u : 1u);
        if (buf.var == 0u)
        {
            return failUnresolvedBuffer(ins, error);
        }
        uint32_t merge_lbl = 0;
        beginExecGuard(merge_lbl);
        const uint32_t byte_addr = emitMubufByteAddr(ins, info.stride_bytes, buf);
        const uint32_t dw_idx = elemIndex(byte_addr);
        if (is_load)
        {
            emitFormattedLoad(ins, *fmt, buf, byte_addr, dw_idx, sel);
        }
        else if (!emitFormattedStore(ins, *fmt, fmt_id, buf, byte_addr, dw_idx, error))
        {
            return false;
        }
        endExecGuard(merge_lbl);
        return true;
    }

    void SpirvEmitter::emitFormattedLoad(const ir::Instruction& ins, const BufFormat& fmt, const BufRef& buf,
                                         uint32_t byte_addr, uint32_t dw_idx, const std::array<uint32_t, 4>& sel)
    {
        const bool float_kind = !isIntKind(fmt.kind);
        const uint32_t elem_dwords = std::max<uint32_t>(1u, fmt.bytes / 4u);
        auto channel_word = [&](uint32_t c, const std::vector<uint32_t>& words) -> std::pair<uint32_t, uint32_t> {
            // Returns (word, bit shift inside that word) holding channel c.
            if (fmt.bytes <= 4u)
            {
                return {words[0], fmt.shift[c]};
            }
            return {words[fmt.shift[c] / 32u], fmt.shift[c] % 32u};
        };

        std::vector<uint32_t> words;
        for (uint32_t k = 0; k < elem_dwords; ++k)
        {
            const uint32_t idx = (k == 0u) ? dw_idx : emitBinop(spv::OpIAdd, ty_u32_, dw_idx, constU32(k));
            words.push_back(emitLoad(ty_u32_, bufPtr(buf, idx)));
        }
        if (fmt.bytes < 4u)
        {
            const uint32_t sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(byte_addr, 3u), constU32(3u));
            words[0] = emitBinop(spv::OpShiftRightLogical, ty_u32_, words[0], sh);
        }
        const uint32_t one = float_kind ? constU32(0x3F800000u) : constU32(1u);
        // Verified on RDNA2: channels missing from the format (including W) read as 0.
        std::array<uint32_t, 4> conv{constU32(0u), constU32(0u), constU32(0u), constU32(0u)};
        for (uint32_t c = 0; c < fmt.channels; ++c)
        {
            const auto [w, sh] = channel_word(c, words);
            uint32_t raw = (sh == 0u) ? w : emitBinop(spv::OpShiftRightLogical, ty_u32_, w, constU32(sh));
            if (fmt.bits[c] < 32u)
            {
                raw = laneAnd(raw, (1u << fmt.bits[c]) - 1u);
            }
            conv[c] = emitChannelToReg(raw, fmt.bits[c], fmt.kind);
        }
        std::array<uint32_t, 4> out{};
        for (uint32_t c = 0; c < 4u; ++c)
        {
            switch (sel[c])
            {
            case 0u: out[c] = constU32(0u); break;
            case 1u: out[c] = one; break;
            case 4u: case 5u: case 6u: case 7u: out[c] = conv[sel[c] - 4u]; break;
            default: out[c] = constU32(0u); break;
            }
        }
        writeTypedChannels(ins, out, float_kind);
    }

    bool SpirvEmitter::emitFormattedStore(const ir::Instruction& ins, const BufFormat& fmt, uint32_t fmt_id,
                                          const BufRef& buf, uint32_t byte_addr, uint32_t dw_idx,
                                          std::string* error)
    {
        const uint32_t channels = ins.fmt_channels;
        const bool float_kind = !isIntKind(fmt.kind);
        const uint32_t elem_dwords = std::max<uint32_t>(1u, fmt.bytes / 4u);
        const auto vals = readTypedChannels(ins, float_kind);
        std::vector<uint32_t> words(elem_dwords, constU32(0u));
        for (uint32_t c = 0; c < fmt.channels; ++c)
        {
            const uint32_t src = (c < channels) ? vals[c] : constU32(0u);
            const auto raw = emitRegToChannel(src, fmt.bits[c], fmt.kind);
            if (!raw.has_value())
            {
                return failMsg(error, "Unsupported typed buffer store format " + std::to_string(fmt_id));
            }
            const uint32_t w = (fmt.bytes <= 4u) ? 0u : fmt.shift[c] / 32u;
            const uint32_t sh = (fmt.bytes <= 4u) ? fmt.shift[c] : fmt.shift[c] % 32u;
            const uint32_t placed = (sh == 0u) ? *raw : emitBinop(spv::OpShiftLeftLogical, ty_u32_, *raw, constU32(sh));
            words[w] = emitBinop(spv::OpBitwiseOr, ty_u32_, words[w], placed);
        }
        if (fmt.bytes < 4u)
        {
            emitBufferSubdwordStore(buf, byte_addr, dw_idx, words[0], fmt.bytes);
        }
        else
        {
            for (uint32_t k = 0; k < elem_dwords; ++k)
            {
                const uint32_t idx = (k == 0u) ? dw_idx : emitBinop(spv::OpIAdd, ty_u32_, dw_idx, constU32(k));
                emitStore(bufPtr(buf, idx), words[k]);
            }
        }
        return true;
    }

    SpirvEmitter::FloatBits SpirvEmitter::floatBitConsts(uint32_t ty)
    {
        const bool wide = ty != ty_u32_;
        return {constUint(ty, wide ? 0x8000000000000000ull : 0x80000000u),
                constUint(ty, wide ? 0x7FFFFFFFFFFFFFFFull : 0x7FFFFFFFu),
                constUint(ty, wide ? 0x7FF0000000000000ull : 0x7F800000u),
                constUint(ty, wide ? 0x0008000000000000ull : 0x00400000u),
                constUint(ty, wide ? 0x0010000000000000ull : 0x00800000u)};
    }

    uint32_t SpirvEmitter::floatBitsIsNan(uint32_t ty, const FloatBits& c, uint32_t x)
    {
        return emitBinop(spv::OpUGreaterThan, ty_bool_, emitBinop(spv::OpBitwiseAnd, ty, x, c.abs_mask), c.inf);
    }

    uint32_t SpirvEmitter::floatBitsIsSnan(uint32_t ty, const FloatBits& c, uint32_t x)
    {
        return emitBinop(spv::OpLogicalAnd, ty_bool_, floatBitsIsNan(ty, c, x),
                          emitBinop(spv::OpIEqual, ty_bool_, emitBinop(spv::OpBitwiseAnd, ty, x, c.quiet),
                                     constUint(ty, 0u)));
    }

    // Denormals become zero of the same sign where the mode flushes them (fp32 only).
    uint32_t SpirvEmitter::floatBitsFlush(uint32_t ty, const FloatBits& c, uint32_t x)
    {
        if (ty != ty_u32_ || !kAtomicFp32DenormFlush)
        {
            return x;
        }
        const uint32_t tiny =
            emitBinop(spv::OpULessThan, ty_bool_, emitBinop(spv::OpBitwiseAnd, ty, x, c.abs_mask), c.min_normal);
        return emitSelect(ty, tiny, emitBinop(spv::OpBitwiseAnd, ty, x, c.sign), x);
    }

    // RDNA2 buffer/global fmin/fmax on raw bits (verified on the Radeon): IEEE minNum/maxNum with -0 < +0 on the
    // flushed operands; a signalling NaN wins (DATA's before MEM's) and comes back quieted, two quiet NaNs give
    // DATA, and one quiet NaN gives the other operand.
    uint32_t SpirvEmitter::emitFloatMinmaxBits(bool is_min, uint32_t ty, uint32_t mem, uint32_t data)
    {
        const FloatBits c = floatBitConsts(ty);
        const uint32_t m = floatBitsFlush(ty, c, mem);
        const uint32_t d = floatBitsFlush(ty, c, data);
        // Unsigned keys in float order: negative values reversed, below the positive ones.
        auto key = [&](uint32_t x) {
            const uint32_t neg = emitBinop(spv::OpINotEqual, ty_bool_, emitBinop(spv::OpBitwiseAnd, ty, x, c.sign),
                                            constUint(ty, 0u));
            return emitSelect(ty, neg, emitUnop(spv::OpNot, ty, x), emitBinop(spv::OpBitwiseOr, ty, x, c.sign));
        };
        const uint32_t pick_d = emitBinop(is_min ? spv::OpULessThan : spv::OpUGreaterThan, ty_bool_, key(d), key(m));
        const uint32_t m_nan = floatBitsIsNan(ty, c, mem);
        const uint32_t d_nan = floatBitsIsNan(ty, c, data);
        uint32_t r = emitSelect(ty, pick_d, d, m);
        r = emitSelect(ty, m_nan, d, r);
        r = emitSelect(ty, d_nan, m, r);
        r = emitSelect(ty, emitBinop(spv::OpLogicalAnd, ty_bool_, m_nan, d_nan), data, r);
        r = emitSelect(ty, floatBitsIsSnan(ty, c, mem), emitBinop(spv::OpBitwiseOr, ty, mem, c.quiet), r);
        r = emitSelect(ty, floatBitsIsSnan(ty, c, data), emitBinop(spv::OpBitwiseOr, ty, data, c.quiet), r);
        return r;
    }

    // fcmpswap's compare: ordered float equality on the flushed operands (+0 == -0, NaN never equal).
    uint32_t SpirvEmitter::emitFloatBitsEqual(uint32_t ty, uint32_t a, uint32_t b)
    {
        const FloatBits c = floatBitConsts(ty);
        const uint32_t fa = floatBitsFlush(ty, c, a);
        const uint32_t fb = floatBitsFlush(ty, c, b);
        const uint32_t both_zero =
            emitBinop(spv::OpIEqual, ty_bool_,
                       emitBinop(spv::OpBitwiseAnd, ty, emitBinop(spv::OpBitwiseOr, ty, fa, fb), c.abs_mask),
                       constUint(ty, 0u));
        const uint32_t same = emitBinop(spv::OpLogicalOr, ty_bool_, emitBinop(spv::OpIEqual, ty_bool_, fa, fb), both_zero);
        const uint32_t any_nan =
            emitBinop(spv::OpLogicalOr, ty_bool_, floatBitsIsNan(ty, c, a), floatBitsIsNan(ty, c, b));
        return emitBinop(spv::OpLogicalAnd, ty_bool_, same, emitUnop(spv::OpLogicalNot, ty_bool_, any_nan));
    }

    // Float atomic min/max without native support, as one integer atomic on the bits: a value with the sign bit
    // clear orders against the stored float like a signed integer, one with it set like an unsigned integer in
    // reverse (https://stackoverflow.com/questions/17399119/how-do-i-use-atomicmax-on-floating-point-values-in-cuda,
    // the signbit variant, which also orders -0 below +0). Unlike a compare-exchange loop it cannot spin, and
    // it is far faster under contention. That is exact (emitFloatMinmaxBits) for a non-NaN operand, flushed,
    // against a stored number that is not an fp32 denormal. A stored NaN or denormal is corrected with the
    // compare-exchange loop, which also takes in what other invocations stored meanwhile; a signalling NaN
    // operand is an exchange with its quieted value, and a quiet NaN operand (which changes only a stored NaN or
    // denormal) takes the loop.
    uint32_t SpirvEmitter::emitFloatMinmaxSignSplit(bool is_min, uint32_t ty, uint32_t ptr, uint32_t c_scope,
                                                    uint32_t c_sem, uint32_t c_sem_load, uint32_t val)
    {
        // Bounds reductions mostly leave the value as it is, and a load that shows that is far cheaper under
        // contention than a read-modify-write (2-8x on the RTX against host memory); the op takes effect at
        // the load then.
        const uint32_t pre = allocId();
        const uint32_t rmw_lbl = allocId();
        const uint32_t outer = allocId();
        pushInst(body_, spv::OpBranch, {pre});
        pushInst(body_, spv::OpLabel, {pre});
        const uint32_t seen = allocId();
        pushInst(body_, spv::OpAtomicLoad, {ty, seen, ptr, c_scope, c_sem_load});
        const uint32_t stays =
            emitBinop(spv::OpIEqual, ty_bool_, emitFloatMinmaxBits(is_min, ty, seen, val), seen);
        pushInst(body_, spv::OpSelectionMerge, {outer, 0u});
        pushInst(body_, spv::OpBranchConditional, {stays, outer, rmw_lbl});
        pushInst(body_, spv::OpLabel, {rmw_lbl});

        const FloatBits c = floatBitConsts(ty);
        const uint32_t is_nan = floatBitsIsNan(ty, c, val);
        const uint32_t num = floatBitsFlush(ty, c, val);
        const uint32_t negative =
            emitBinop(spv::OpINotEqual, ty_bool_, emitBinop(spv::OpBitwiseAnd, ty, num, c.sign), constUint(ty, 0u));
        const uint32_t nan_lbl = allocId();
        const uint32_t snan_lbl = allocId();
        const uint32_t qnan_lbl = allocId();
        const uint32_t nan_merge = allocId();
        const uint32_t num_lbl = allocId();
        const uint32_t neg_lbl = allocId();
        const uint32_t pos_lbl = allocId();
        const uint32_t num_merge = allocId();
        const uint32_t fix_lbl = allocId();
        const uint32_t fix_cas = allocId();
        const uint32_t fix_merge = allocId();
        const uint32_t merge = allocId();
        pushInst(body_, spv::OpSelectionMerge, {merge, 0u});
        pushInst(body_, spv::OpBranchConditional, {is_nan, nan_lbl, num_lbl});

        pushInst(body_, spv::OpLabel, {nan_lbl});
        const uint32_t is_snan = floatBitsIsSnan(ty, c, val);
        pushInst(body_, spv::OpSelectionMerge, {nan_merge, 0u});
        pushInst(body_, spv::OpBranchConditional, {is_snan, snan_lbl, qnan_lbl});
        pushInst(body_, spv::OpLabel, {snan_lbl});
        const uint32_t old_snan = allocId();
        pushInst(body_, spv::OpAtomicExchange,
                 {ty, old_snan, ptr, c_scope, c_sem, emitBinop(spv::OpBitwiseOr, ty, val, c.quiet)});
        pushInst(body_, spv::OpBranch, {nan_merge});
        pushInst(body_, spv::OpLabel, {qnan_lbl});
        uint32_t qnan_end = 0;
        const uint32_t old_qnan = emitCasLoop(is_min ? ir::AtomicKind::fmin : ir::AtomicKind::fmax, ty, ptr,
                                              c_scope, c_sem, c_sem_load, val, 0u, qnan_end);
        pushInst(body_, spv::OpBranch, {nan_merge});
        pushInst(body_, spv::OpLabel, {nan_merge});
        const uint32_t old_nan = allocId();
        pushInst(body_, spv::OpPhi, {ty, old_nan, old_snan, snan_lbl, old_qnan, qnan_end});
        pushInst(body_, spv::OpBranch, {merge});

        pushInst(body_, spv::OpLabel, {num_lbl});
        pushInst(body_, spv::OpSelectionMerge, {num_merge, 0u});
        pushInst(body_, spv::OpBranchConditional, {negative, neg_lbl, pos_lbl});
        pushInst(body_, spv::OpLabel, {neg_lbl});
        const uint32_t old_neg = allocId();
        pushInst(body_, is_min ? spv::OpAtomicUMax : spv::OpAtomicUMin, {ty, old_neg, ptr, c_scope, c_sem, num});
        pushInst(body_, spv::OpBranch, {num_merge});
        pushInst(body_, spv::OpLabel, {pos_lbl});
        const uint32_t old_pos = allocId();
        pushInst(body_, is_min ? spv::OpAtomicSMin : spv::OpAtomicSMax, {ty, old_pos, ptr, c_scope, c_sem, num});
        pushInst(body_, spv::OpBranch, {num_merge});
        pushInst(body_, spv::OpLabel, {num_merge});
        const uint32_t old_num = allocId();
        pushInst(body_, spv::OpPhi, {ty, old_num, old_neg, neg_lbl, old_pos, pos_lbl});
        uint32_t odd = floatBitsIsNan(ty, c, old_num);
        if (ty == ty_u32_ && kAtomicFp32DenormFlush)
        {
            odd = emitBinop(spv::OpLogicalOr, ty_bool_, odd,
                            emitBinop(spv::OpINotEqual, ty_bool_, floatBitsFlush(ty, c, old_num), old_num));
        }
        pushInst(body_, spv::OpSelectionMerge, {fix_merge, 0u});
        pushInst(body_, spv::OpBranchConditional, {odd, fix_lbl, fix_merge});
        pushInst(body_, spv::OpLabel, {fix_lbl});
        const uint32_t lt = emitBinop(spv::OpULessThan, ty_bool_, num, old_num);
        const uint32_t slt = emitBinop(spv::OpSLessThan, ty_bool_, num, old_num);
        const uint32_t pick = is_min ? emitSelect(ty_bool_, negative, emitUnop(spv::OpLogicalNot, ty_bool_, lt), slt)
                                     : emitSelect(ty_bool_, negative, lt, emitUnop(spv::OpLogicalNot, ty_bool_, slt));
        const uint32_t written = emitSelect(ty, pick, num, old_num);
        const uint32_t want = emitFloatMinmaxBits(is_min, ty, old_num, val);
        const uint32_t differs = emitBinop(spv::OpINotEqual, ty_bool_, want, written);
        const uint32_t fix_do = allocId();
        pushInst(body_, spv::OpSelectionMerge, {fix_cas, 0u});
        pushInst(body_, spv::OpBranchConditional, {differs, fix_do, fix_cas});
        pushInst(body_, spv::OpLabel, {fix_do});
        // `want` for `written`, then, when another invocation got there first, ours applied again to what it
        // stored: its integer atomic against the same stored NaN or denormal may have left a value never
        // ordered against ours, which a lone failed exchange would drop. min / max is idempotent, so that is
        // exact.
        uint32_t fix_end = 0;
        emitCasLoop(is_min ? ir::AtomicKind::fmin : ir::AtomicKind::fmax, ty, ptr, c_scope, c_sem, c_sem_load,
                    val, 0u, fix_end, written, want);
        pushInst(body_, spv::OpBranch, {fix_cas});
        pushInst(body_, spv::OpLabel, {fix_cas});
        pushInst(body_, spv::OpBranch, {fix_merge});
        pushInst(body_, spv::OpLabel, {fix_merge});
        pushInst(body_, spv::OpBranch, {merge});

        pushInst(body_, spv::OpLabel, {merge});
        const uint32_t old_val = allocId();
        pushInst(body_, spv::OpPhi, {ty, old_val, old_nan, nan_merge, old_num, fix_merge});
        pushInst(body_, spv::OpBranch, {outer});

        pushInst(body_, spv::OpLabel, {outer});
        const uint32_t result = allocId();
        pushInst(body_, spv::OpPhi, {ty, result, seen, pre, old_val, merge});
        return result;
    }

    // Compare-exchange loop for the atomics without a SPIR-V instruction; returns the pre-op value and the
    // label of the block it ends in (`end`). Each retry starts from the value the failed exchange saw rather
    // than a reload, so a load that disagrees with the exchange (a stale line, an out-of-bounds access under
    // robustness, whose atomics return undefined values) cannot spin it, and kAtomicLoopTurns bounds it.
    // `first_seen` / `first_next` (both 0 unless given): the first exchange replaces `first_seen` with
    // `first_next` instead of loading the value and computing the op on it.
    uint32_t SpirvEmitter::emitCasLoop(ir::AtomicKind kind, uint32_t ty, uint32_t ptr, uint32_t c_scope, uint32_t c_sem,
                                       uint32_t c_sem_load, uint32_t val, uint32_t cmp, uint32_t& end,
                                       uint32_t first_seen, uint32_t first_next)
    {
        const uint32_t pre = allocId();
        const uint32_t header = allocId();
        const uint32_t body = allocId();
        const uint32_t cont = allocId();
        const uint32_t merge = allocId();
        const uint32_t cur = allocId();
        const uint32_t turns = allocId();
        const uint32_t seen = allocId();
        const uint32_t turns_next = allocId();
        pushInst(body_, spv::OpBranch, {pre});
        pushInst(body_, spv::OpLabel, {pre});
        uint32_t first = first_seen;
        if (first == 0u)
        {
            first = allocId();
            pushInst(body_, spv::OpAtomicLoad, {ty, first, ptr, c_scope, c_sem_load});
        }
        pushInst(body_, spv::OpBranch, {header});
        pushInst(body_, spv::OpLabel, {header});
        pushInst(body_, spv::OpPhi, {ty, cur, first, pre, seen, cont});
        pushInst(body_, spv::OpPhi, {ty_u32_, turns, constU32(0u), pre, turns_next, cont});
        pushInst(body_, spv::OpLoopMerge, {merge, cont, 0u});
        pushInst(body_, spv::OpBranch, {body});
        pushInst(body_, spv::OpLabel, {body});
        uint32_t next = 0;
        switch (kind)
        {
        case ir::AtomicKind::inc:
            next = emitSelect(ty, emitBinop(spv::OpUGreaterThanEqual, ty_bool_, cur, val), constUint(ty, 0u),
                               emitBinop(spv::OpIAdd, ty, cur, constUint(ty, 1u)));
            break;
        case ir::AtomicKind::dec:
        {
            const uint32_t wrap = emitBinop(spv::OpLogicalOr, ty_bool_,
                                             emitBinop(spv::OpIEqual, ty_bool_, cur, constUint(ty, 0u)),
                                             emitBinop(spv::OpUGreaterThan, ty_bool_, cur, val));
            next = emitSelect(ty, wrap, val, emitBinop(spv::OpISub, ty, cur, constUint(ty, 1u)));
            break;
        }
        case ir::AtomicKind::csub:
            next = emitSelect(ty, emitBinop(spv::OpUGreaterThanEqual, ty_bool_, cur, val),
                               emitBinop(spv::OpISub, ty, cur, val), constUint(ty, 0u));
            break;
        case ir::AtomicKind::fmin:
        case ir::AtomicKind::fmax:
            next = emitFloatMinmaxBits(kind == ir::AtomicKind::fmin, ty, cur, val);
            break;
        default: // fcmpswap
            next = emitSelect(ty, emitFloatBitsEqual(ty, cur, cmp), val, cur);
            break;
        }
        if (first_next != 0u)
        {
            next = emitSelect(ty, emitBinop(spv::OpIEqual, ty_bool_, turns, constU32(0u)), first_next, next);
        }
        if (kind == ir::AtomicKind::fmin || kind == ir::AtomicKind::fmax)
        {
            const uint32_t exchange = allocId();
            pushInst(body_, spv::OpBranchConditional, {emitBinop(spv::OpIEqual, ty_bool_, next, cur), merge, exchange});
            pushInst(body_, spv::OpLabel, {exchange});
        }
        pushInst(body_, spv::OpAtomicCompareExchange, {ty, seen, ptr, c_scope, c_sem, c_sem_load, next, cur});
        pushInst(body_, spv::OpIAdd, {ty_u32_, turns_next, turns, constU32(1u)});
        const uint32_t done =
            emitBinop(spv::OpLogicalOr, ty_bool_, emitBinop(spv::OpIEqual, ty_bool_, seen, cur),
                       emitBinop(spv::OpUGreaterThanEqual, ty_bool_, turns_next, constU32(kAtomicLoopTurns)));
        pushInst(body_, spv::OpBranchConditional, {done, merge, cont});
        pushInst(body_, spv::OpLabel, {cont});
        pushInst(body_, spv::OpBranch, {header});
        pushInst(body_, spv::OpLabel, {merge});
        end = merge;
        return cur;
    }

    // Emits an atomic read-modify-write on a u32 (or `ty`: u64) pointer and returns the pre-op value. inc/dec
    // use AMD wrapping semantics (inc: old >= src ? 0 : old + 1; dec: old == 0 || old > src ? src : old - 1),
    // csub saturates at 0 and the float kinds compare as RDNA2 does. None has a SPIR-V equivalent: fmin/fmax
    // become sign-split integer atomics (emitFloatMinmaxSignSplit), the others a compare-exchange loop.
    uint32_t SpirvEmitter::emitAtomicRmw(ir::AtomicKind kind, uint32_t ptr, uint32_t scope, uint32_t val, uint32_t cmp,
                                         uint32_t ty, bool image_mem)
    {
        if (ty == 0u)
        {
            ty = ty_u32_;
        }
        const uint32_t c_scope = constU32(scope);
        uint32_t sem_rmw = spv::MemorySemanticsMaskNone;
        uint32_t sem_load = spv::MemorySemanticsMaskNone;
        if (scope == spv::ScopeDevice && !image_mem)
        {
            sem_rmw = kMemSemAcquireReleaseDevice;
            sem_load = kMemSemAcquireDevice;
        }
        const uint32_t c_sem = constU32(sem_rmw);
        const uint32_t c_sem_load = constU32(sem_load);
        uint16_t simple_op = 0;
        switch (kind)
        {
        case ir::AtomicKind::add: simple_op = spv::OpAtomicIAdd; break;
        case ir::AtomicKind::sub: simple_op = spv::OpAtomicISub; break;
        case ir::AtomicKind::and_: simple_op = spv::OpAtomicAnd; break;
        case ir::AtomicKind::or_: simple_op = spv::OpAtomicOr; break;
        case ir::AtomicKind::xor_: simple_op = spv::OpAtomicXor; break;
        case ir::AtomicKind::umin: simple_op = spv::OpAtomicUMin; break;
        case ir::AtomicKind::umax: simple_op = spv::OpAtomicUMax; break;
        case ir::AtomicKind::smin: simple_op = spv::OpAtomicSMin; break;
        case ir::AtomicKind::smax: simple_op = spv::OpAtomicSMax; break;
        case ir::AtomicKind::swap: simple_op = spv::OpAtomicExchange; break;
        default: break;
        }
        if (simple_op != 0)
        {
            const uint32_t old_val = allocId();
            pushInst(body_, simple_op, {ty, old_val, ptr, c_scope, c_sem, val});
            return old_val;
        }
        if (kind == ir::AtomicKind::fmin || kind == ir::AtomicKind::fmax)
        {
            return emitFloatMinmaxSignSplit(kind == ir::AtomicKind::fmin, ty, ptr, c_scope, c_sem, c_sem_load,
                                            val);
        }
        if (kind == ir::AtomicKind::cmpswap)
        {
            const uint32_t old_val = allocId();
            pushInst(body_, spv::OpAtomicCompareExchange,
                     {ty, old_val, ptr, c_scope, c_sem, c_sem_load, val, cmp});
            return old_val;
        }

        uint32_t end = 0;
        return emitCasLoop(kind, ty, ptr, c_scope, c_sem, c_sem_load, val, cmp, end);
    }

    std::optional<bool> SpirvEmitter::emitMemoryInstruction(const ir::Instruction& ins, std::string* error)
    {
        using Op = ir::OpKind;
        switch (ins.op)
        {
        case Op::global_load:
        case Op::global_store:
        case Op::global_load_sub:
        case Op::global_store_sub:
        case Op::global_atomic:
            return emitGlobal(ins, error);

        case Op::s_load:
        case Op::s_buffer_load:
            return emitScalarLoad(ins, error);

        case Op::buffer_load:
            return emitBufferLoad(ins, error);

        case Op::buffer_store:
            return emitBufferStore(ins, error);

        case Op::buffer_atomic_add:
        case Op::buffer_atomic_sub:
        case Op::buffer_atomic_and:
        case Op::buffer_atomic_or:
        case Op::buffer_atomic_xor:
        case Op::buffer_atomic_umin:
        case Op::buffer_atomic_umax:
        case Op::buffer_atomic_smin:
        case Op::buffer_atomic_smax:
        case Op::buffer_atomic_swap:
        case Op::buffer_atomic_cmpswap:
        case Op::buffer_atomic_inc:
        case Op::buffer_atomic_dec:
            return emitBufferAtomic32(ins, error);

        case Op::buffer_atomic:
            return emitBufferAtomicWide(ins, error);

        case Op::buffer_load_sub:
        case Op::buffer_store_sub:
            return emitBufferSub(ins, error);

        case Op::buffer_load_format:
        case Op::buffer_store_format:
            return emitBufferTyped(ins, error);
        default: return std::nullopt;
        }
    }

    bool SpirvEmitter::emitScalarLoad(const ir::Instruction& ins, std::string* error)
    {
        using Op = ir::OpKind;
        const auto* info = plan_.findInst(ins.source_offset);
        if (info != nullptr && info->is_descriptor_fetch)
        {
            // Descriptor fetch from root table / heap: elided because Vulkan binds descriptors directly.
            // For a bindless array, translate the guest descriptor VA into the interned pool slot through
            // the bound heap's indirection SSBO (0 = permanent null descriptor).
            if (info->indexed && ins.sdata < num_sgprs_)
            {
                const auto* b = plan_.findBinding(info->binding);
                const bool is_sampler = b != nullptr && b->kind == ResourceKind::sampler;
                const uint32_t indir_var = bindlessIndirVar(is_sampler);
                if (b != nullptr && indir_var != 0u && user_data_var_ != 0u)
                {
                    const uint32_t rel_byte_off =
                        emitBinop(spv::OpIAdd, ty_u32_, readU32(ins.src[0]), smemByteOffset(ins));
                    const uint32_t ud_ptr = allocId();
                    pushInst(body_, spv::OpAccessChain,
                             {ty_ptr_pc_u32_, ud_ptr, user_data_var_, constU32(0u),
                              constU32(static_cast<uint32_t>(b->user_data_dword))});
                    const uint32_t table_va = emitLoad(ty_u32_, ud_ptr);
                    const uint32_t heap_base = addressTableWord(indir_var, constU32(0u));
                    const uint32_t heap_count = addressTableWord(indir_var, constU32(1u));
                    const uint32_t guest_va = emitBinop(spv::OpIAdd, ty_u32_, table_va, rel_byte_off);
                    const uint32_t heap_byte_off = emitBinop(spv::OpISub, ty_u32_, guest_va, heap_base);
                    const uint32_t slot_shift = is_sampler ? bindless_layout::kSamplerSlotShift
                                                           : bindless_layout::kResourceSlotShift;
                    const uint32_t slot =
                        emitBinop(spv::OpShiftRightLogical, ty_u32_, heap_byte_off, constU32(slot_shift));
                    const uint32_t has_table =
                        emitBinop(spv::OpINotEqual, ty_bool_, table_va, constU32(0u));
                    const uint32_t slot_ok = emitBinop(spv::OpULessThan, ty_bool_, slot, heap_count);
                    const uint32_t in_bounds = emitBinop(spv::OpLogicalAnd, ty_bool_, has_table, slot_ok);
                    const uint32_t word_idx = emitSelect(
                        ty_u32_, in_bounds,
                        emitBinop(spv::OpIAdd, ty_u32_, slot,
                                  constU32(bindless_layout::kIndirHeaderWords)),
                        constU32(0u));
                    const uint32_t raw_pool_slot = addressTableWord(indir_var, word_idx);
                    const uint32_t pool_slot = emitSelect(ty_u32_, in_bounds, raw_pool_slot, constU32(0u));
                    emitStore(s_regs_[ins.sdata], pool_slot);
                }
                else
                {
                    emitStore(s_regs_[ins.sdata], constU32(0u));
                }
            }
            else if (const auto* b = plan_.descriptorWordsBinding(*info, ins.data_dwords))
            {
                const uint32_t table = descriptors_.at(plan_.typedBufferTable()->binding).var;
                for (uint32_t k = 0; k < ins.data_dwords; ++k)
                {
                    const uint32_t word = b->words_table_slot * typed_buffer_table_layout::kEntryWords + k;
                    writeSgprU32(ir::ValueRef::makeSgpr(static_cast<uint16_t>(ins.sdata + k), 1u),
                                 addressTableWord(table, constU32(word)));
                }
            }
            else if (info->loads_descriptor_words)
            {
                emitSmemGuestLoad(ins, smemByteOffset(ins));
            }
            return true;
        }

        const bool guest = info != nullptr && info->raw_address;
        BufRef buf_var{};
        if (!guest)
        {
            buf_var = resolveBuffer(ins, 0u);
            if (buf_var.var == 0u)
            {
                return failUnresolvedBuffer(ins, error);
            }
        }
        const uint32_t byte_addr = smemByteOffset(ins);
        uint32_t code_merge = 0;
        if (ins.op == Op::s_load && code_var_ != 0u && ins.sbase + 1u < num_sgprs_)
        {
            // Pointer derived from s_getpc_b64: read the constant table embedded in the program.
            const uint32_t base_hi = emitLoad(ty_u32_, s_regs_[ins.sbase + 1u]);
            const uint32_t is_code = emitBinop(spv::OpIEqual, ty_bool_, base_hi, constU32(kCodeAddrHi));
            const uint32_t code_lbl = allocId();
            const uint32_t data_lbl = allocId();
            code_merge = allocId();
            pushInst(body_, spv::OpSelectionMerge, {code_merge, 0u});
            pushInst(body_, spv::OpBranchConditional, {is_code, code_lbl, data_lbl});
            pushInst(body_, spv::OpLabel, {code_lbl});
            const uint32_t code_addr = emitBinop(spv::OpIAdd, ty_u32_, emitLoad(ty_u32_, s_regs_[ins.sbase]), byte_addr);
            const uint32_t code_idx = elemIndex(code_addr);
            for (uint32_t k = 0; k < ins.data_dwords; ++k)
            {
                const uint32_t word = emitBinop(spv::OpIAdd, ty_u32_, code_idx, constU32(k));
                writeSgprU32(ir::ValueRef::makeSgpr(static_cast<uint16_t>(ins.sdata + k), 1u),
                               loadCodeWord(word));
            }
            pushInst(body_, spv::OpBranch, {code_merge});
            pushInst(body_, spv::OpLabel, {data_lbl});
        }

        if (guest)
        {
            emitSmemGuestLoad(ins, byte_addr);
        }
        else
        {
            const uint32_t base_idx = elemIndex(addBufferOffset(buf_var, byte_addr));
            for (uint32_t k = 0; k < ins.data_dwords; ++k)
            {
                const uint32_t idx =
                    (k == 0u) ? base_idx : emitBinop(spv::OpIAdd, ty_u32_, base_idx, constU32(k));
                const uint32_t ptr = bufPtr(buf_var, idx);
                const uint32_t val = emitLoad(ty_u32_, ptr);
                writeSgprU32(ir::ValueRef::makeSgpr(static_cast<uint16_t>(ins.sdata + k), 1u), val);
            }
        }
        if (code_merge != 0u)
        {
            pushInst(body_, spv::OpBranch, {code_merge});
            pushInst(body_, spv::OpLabel, {code_merge});
        }
        return true;
    }

    bool SpirvEmitter::emitBufferLoad(const ir::Instruction& ins, std::string* error)
    {
        const auto* info = plan_.findInst(ins.source_offset);
        if (info != nullptr && info->raw_address)
        {
            return emitMubufGuest(ins, ir::AtomicKind::add, false, error);
        }
        const uint32_t stride = (info != nullptr) ? info->stride_bytes : 0u;
        const BufRef buf_var = resolveBuffer(ins, 0u);
        if (buf_var.var == 0u)
        {
            return failUnresolvedBuffer(ins, error);
        }

        const uint32_t active = emitLoad(ty_bool_, exec_var_);
        const uint32_t then_lbl = allocId();
        const uint32_t merge_lbl = allocId();
        pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
        pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

        pushInst(body_, spv::OpLabel, {then_lbl});
        const uint32_t base_idx = emitMubufDwordIdx(ins, stride, buf_var);
        for (uint32_t k = 0; k < ins.data_dwords; ++k)
        {
            const uint32_t idx = (k == 0u) ? base_idx : emitBinop(spv::OpIAdd, ty_u32_, base_idx, constU32(k));
            const uint32_t ptr = bufPtr(buf_var, idx);
            const uint32_t val = emitLoad(ty_u32_, ptr);
            emitStore(v_regs_[ins.vdata + k], val);
        }
        pushInst(body_, spv::OpBranch, {merge_lbl});

        pushInst(body_, spv::OpLabel, {merge_lbl});
        return true;
    }

    bool SpirvEmitter::emitBufferStore(const ir::Instruction& ins, std::string* error)
    {
        const auto* info = plan_.findInst(ins.source_offset);
        if (info != nullptr && info->raw_address)
        {
            return emitMubufGuest(ins, ir::AtomicKind::add, false, error);
        }
        const uint32_t stride = (info != nullptr) ? info->stride_bytes : 0u;
        const BufRef buf_var = resolveBuffer(ins, 1u);
        if (buf_var.var == 0u)
        {
            return failUnresolvedBuffer(ins, error);
        }

        const uint32_t active = emitLoad(ty_bool_, exec_var_);
        const uint32_t then_lbl = allocId();
        const uint32_t merge_lbl = allocId();
        pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
        pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

        pushInst(body_, spv::OpLabel, {then_lbl});
        const uint32_t base_idx = emitMubufDwordIdx(ins, stride, buf_var);
        for (uint32_t k = 0; k < ins.data_dwords; ++k)
        {
            const uint32_t idx = (k == 0u) ? base_idx : emitBinop(spv::OpIAdd, ty_u32_, base_idx, constU32(k));
            const uint32_t ptr = bufPtr(buf_var, idx);
            const uint32_t val = emitLoad(ty_u32_, v_regs_[ins.vdata + k]);
            emitStore(ptr, val);
        }
        pushInst(body_, spv::OpBranch, {merge_lbl});

        pushInst(body_, spv::OpLabel, {merge_lbl});
        return true;
    }

    bool SpirvEmitter::emitBufferAtomic32(const ir::Instruction& ins, std::string* error)
    {
        using Op = ir::OpKind;
        const auto* info = plan_.findInst(ins.source_offset);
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
        if (info != nullptr && info->raw_address)
        {
            return emitMubufGuest(ins, kind, true, error);
        }
        const uint32_t stride = (info != nullptr) ? info->stride_bytes : 0u;
        const BufRef buf_var = resolveBuffer(ins, 1u);
        if (buf_var.var == 0u)
        {
            return failUnresolvedBuffer(ins, error);
        }

        const uint32_t active = emitLoad(ty_bool_, exec_var_);
        const uint32_t then_lbl = allocId();
        const uint32_t merge_lbl = allocId();
        pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
        pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

        pushInst(body_, spv::OpLabel, {then_lbl});
        const uint32_t idx = emitMubufDwordIdx(ins, stride, buf_var);
        const uint32_t ptr = bufPtr(buf_var, idx);
        const uint32_t val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
        const uint32_t cmp = (kind == ir::AtomicKind::cmpswap)
                                 ? emitLoad(ty_u32_, v_regs_[ins.vdata + 1u])
                                 : 0u;
        const uint32_t old_val = emitAtomicRmw(kind, ptr, spv::ScopeDevice, val, cmp);
        if (ins.glc)
        {
            emitStore(v_regs_[ins.vdata], old_val);
        }
        pushInst(body_, spv::OpBranch, {merge_lbl});

        pushInst(body_, spv::OpLabel, {merge_lbl});
        return true;
    }

    bool SpirvEmitter::emitBufferAtomicWide(const ir::Instruction& ins, std::string* error)
    {
        // 64-bit, csub and float forms; the 32-bit integer ones above keep their direct lowering.
        const auto* info = plan_.findInst(ins.source_offset);
        if (info != nullptr && info->raw_address)
        {
            return emitMubufGuest(ins, ir::AtomicKind::add, false, error);
        }
        const uint32_t stride = (info != nullptr) ? info->stride_bytes : 0u;
        MemTarget t{};
        t.buf = resolveBuffer(ins, 1u);
        if (t.buf.var == 0u)
        {
            return failUnresolvedBuffer(ins, error);
        }
        t.binding = (info != nullptr) ? info->binding : 1u;
        uint32_t merge_lbl = 0;
        beginExecGuard(merge_lbl);
        t.byte_addr = emitMubufByteAddr(ins, stride, t.buf);
        t.dword_idx = elemIndex(t.byte_addr);
        const bool wide = ins.mem_bytes == 8u;
        const auto [val, cmp] = atomicOperands(ins, ins.vdata, wide);
        const uint32_t old_val = emitTargetAtomic(t, ins.atomic, wide, val, cmp);
        if (old_val == 0u)
        {
            return failMsg(error, "64-bit or float atomic on a bindless buffer array");
        }
        if (ins.glc)
        {
            writeAtomicResult(ins.vdata, old_val, wide);
        }
        endExecGuard(merge_lbl);
        return true;
    }
} // namespace ame::shader::emit
