#include "shader/spirv_emitter.hpp"

namespace ame::shader::emit
{
    // The hardware checks LDS addresses against the workgroup's allocation: a read beyond it returns 0 and
    // a write is dropped. NVIDIA faults the device instead ("Out-Of-Range Address", CS_SortRayTiles at
    // byte 0x4800 on 2026-11-30), so out-of-range indices go to the spare dwords past the array.
    uint32_t SpirvEmitter::ldsIndex(uint32_t idx, bool write)
    {
        const uint32_t oob = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, idx, constU32(lds_dwords_));
        return emitSelect(ty_u32_, oob, constU32(write ? lds_dwords_ : lds_dwords_ + 1u), idx);
    }

    // What an access at dword `idx` reads: `value` in range, 0 past the allocation. Nothing zeroes the spare
    // dwords (Workgroup memory starts undefined) and every out-of-range access of the workgroup shares them.
    uint32_t SpirvEmitter::ldsReadResult(uint32_t idx, uint32_t value)
    {
        const uint32_t oob = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, idx, constU32(lds_dwords_));
        return emitSelect(ty_u32_, oob, constU32(0u), value);
    }

    uint32_t SpirvEmitter::emitDsDwordIdx(uint8_t vaddr_reg, uint32_t byte_offset)
    {
        uint32_t byte_addr = emitLoad(ty_u32_, v_regs_[vaddr_reg]);
        if (byte_offset != 0u)
        {
            byte_addr = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, constU32(byte_offset));
        }
        return elemIndex(byte_addr);
    }

    // Stores the low `bytes` bytes of `val` at byte address `byte_addr` inside the dword `ptr` without
    // disturbing neighbouring bytes written concurrently by other lanes.
    // Low `bytes` bytes of `raw`, zero- or sign-extended to 32 bits.
    uint32_t SpirvEmitter::extendSubdword(uint32_t raw, uint32_t bytes, bool is_signed)
    {
        const uint32_t bits = bytes * 8u;
        uint32_t v = laneAnd(raw, (1u << bits) - 1u);
        if (is_signed)
        {
            const uint32_t s = constU32(32u - bits);
            v = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, s), s);
        }
        return v;
    }

    // Writes a sub-dword DS load result to VDST: whole register, or one half for the _d16[_hi] forms (the
    // other half is preserved). Callers are inside the EXEC guard.
    void SpirvEmitter::storeDsResult(const ir::Instruction& ins, uint32_t value)
    {
        uint32_t v = value;
        if (ins.mem_d16)
        {
            const uint32_t old_val = emitLoad(ty_u32_, v_regs_[ins.vdst]);
            v = ins.mem_d16_hi
                    ? emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(old_val, 0x0000FFFFu),
                                 emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, constU32(16u)))
                    : emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(old_val, 0xFFFF0000u), laneAnd(v, 0xFFFFu));
        }
        emitStore(v_regs_[ins.vdst], v);
    }

    std::optional<bool> SpirvEmitter::emitLdsInstruction(const ir::Instruction& ins, std::string* error)
    {
        using Op = ir::OpKind;
        switch (ins.op)
        {
        case Op::ds_atomic:
        case Op::ds_atomic_rtn:
        {
            const uint32_t active = emitLoad(ty_bool_, exec_var_);
            const uint32_t then_lbl = allocId();
            const uint32_t merge_lbl = allocId();
            pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
            pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

            pushInst(body_, spv::OpLabel, {then_lbl});
            const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
            const uint32_t idx = emitDsDwordIdx(ins.vaddr, byte_off);
            const uint32_t ptr = allocId();
            pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr, lds_var_, ldsIndex(idx, true)});
            const uint32_t val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
            const uint32_t old_val = emitAtomicRmw(ins.atomic, ptr, spv::ScopeWorkgroup, val, 0u);
            if (ins.op == Op::ds_atomic_rtn)
            {
                emitStore(v_regs_[ins.vdst], ldsReadResult(idx, old_val));
            }
            pushInst(body_, spv::OpBranch, {merge_lbl});
            pushInst(body_, spv::OpLabel, {merge_lbl});
            return true;
        }

        case Op::ds_write_b16:
        case Op::ds_write_b8:
            return emitDsWriteSubdword(ins);

        case Op::ds_read_sub:
            return emitDsReadSubdword(ins);

        case Op::ds_write2_b64:
        case Op::ds_write2st64_b64:
        case Op::ds_read2_b64:
        case Op::ds_read2st64_b64:
            return emitDsAccess2x64(ins);

        case Op::ds_cmpst_rtn_b32:
        {
            // tmp = LDS[A]; LDS[A] = (tmp == DATA) ? DATA2 : tmp; return tmp (operands swapped vs cmpswap).
            const uint32_t active = emitLoad(ty_bool_, exec_var_);
            const uint32_t then_lbl = allocId();
            const uint32_t merge_lbl = allocId();
            pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
            pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

            pushInst(body_, spv::OpLabel, {then_lbl});
            const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
            const uint32_t idx = emitDsDwordIdx(ins.vaddr, byte_off);
            const uint32_t ptr = allocId();
            pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr, lds_var_, ldsIndex(idx, true)});
            const uint32_t old_val = allocId();
            const uint32_t c_sem = constU32(spv::MemorySemanticsMaskNone);
            pushInst(body_, spv::OpAtomicCompareExchange,
                      {ty_u32_, old_val, ptr, constU32(spv::ScopeWorkgroup), c_sem, c_sem,
                       emitLoad(ty_u32_, v_regs_[ins.vdata1]), emitLoad(ty_u32_, v_regs_[ins.vdata])});
            emitStore(v_regs_[ins.vdst], ldsReadResult(idx, old_val));
            pushInst(body_, spv::OpBranch, {merge_lbl});
            pushInst(body_, spv::OpLabel, {merge_lbl});
            return true;
        }

        case Op::ds_write_b32:
        case Op::ds_write_b64:
        case Op::ds_write_b128:
            return emitDsWrite(ins);

        case Op::ds_read_b32:
        case Op::ds_read_b64:
        case Op::ds_read_b128:
            return emitDsRead(ins);

        case Op::ds_write2_b32:
        case Op::ds_write2st64_b32:
            return emitDsWrite2(ins);

        case Op::ds_read2_b32:
        case Op::ds_read2st64_b32:
            return emitDsRead2(ins);

        case Op::ds_add_u32:
        case Op::ds_add_rtn_u32:
            return emitDsAdd(ins);
        default: return std::nullopt;
        }
    }

    bool SpirvEmitter::emitDsWriteSubdword(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
        const uint32_t active = emitLoad(ty_bool_, exec_var_);
        const uint32_t then_lbl = allocId();
        const uint32_t merge_lbl = allocId();
        pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
        pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

        pushInst(body_, spv::OpLabel, {then_lbl});
        const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
        uint32_t byte_addr = emitLoad(ty_u32_, v_regs_[ins.vaddr]);
        if (byte_off != 0u)
        {
            byte_addr = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, constU32(byte_off));
        }
        const uint32_t idx = elemIndex(byte_addr);
        const uint32_t ptr = allocId();
        pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr, lds_var_, ldsIndex(idx, true)});
        uint32_t data = emitLoad(ty_u32_, v_regs_[ins.vdata]);
        if (ins.mem_d16_hi)
        {
            data = emitBinop(spv::OpShiftRightLogical, ty_u32_, data, constU32(16u));
        }
        emitSubdwordStore(ptr, spv::ScopeWorkgroup, byte_addr, data, (ins.op == Op::ds_write_b16) ? 2u : 1u);
        pushInst(body_, spv::OpBranch, {merge_lbl});
        pushInst(body_, spv::OpLabel, {merge_lbl});
        return true;
    }

    bool SpirvEmitter::emitDsReadSubdword(const ir::Instruction& ins)
    {
        const uint32_t active = emitLoad(ty_bool_, exec_var_);
        const uint32_t then_lbl = allocId();
        const uint32_t merge_lbl = allocId();
        pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
        pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

        pushInst(body_, spv::OpLabel, {then_lbl});
        const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
        uint32_t byte_addr = emitLoad(ty_u32_, v_regs_[ins.vaddr]);
        if (byte_off != 0u)
        {
            byte_addr = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, constU32(byte_off));
        }
        const uint32_t idx = elemIndex(byte_addr);
        const uint32_t ptr = allocId();
        pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr, lds_var_, ldsIndex(idx, false)});
        const uint32_t sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(byte_addr, 3u), constU32(3u));
        const uint32_t raw = emitBinop(spv::OpShiftRightLogical, ty_u32_, ldsReadResult(idx, emitLoad(ty_u32_, ptr)), sh);
        const uint32_t value = extendSubdword(raw, ins.mem_bytes, ins.mem_signed);
        storeDsResult(ins, value);
        pushInst(body_, spv::OpBranch, {merge_lbl});
        pushInst(body_, spv::OpLabel, {merge_lbl});
        return true;
    }

    bool SpirvEmitter::emitDsAccess2x64(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
        const bool is_read = ins.op == Op::ds_read2_b64 || ins.op == Op::ds_read2st64_b64;
        const uint32_t active = emitLoad(ty_bool_, exec_var_);
        const uint32_t then_lbl = allocId();
        const uint32_t merge_lbl = allocId();
        pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
        pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

        pushInst(body_, spv::OpLabel, {then_lbl});
        const uint32_t stride = (ins.op == Op::ds_write2st64_b64 || ins.op == Op::ds_read2st64_b64) ? 512u : 8u;
        const std::array<uint32_t, 2> offs = {static_cast<uint32_t>(ins.ds_offset0) * stride,
                                              static_cast<uint32_t>(ins.ds_offset1) * stride};
        for (uint32_t q = 0; q < 2u; ++q)
        {
            const uint32_t base_idx = emitDsDwordIdx(ins.vaddr, offs[q]);
            for (uint32_t k = 0; k < 2u; ++k)
            {
                const uint32_t idx = (k == 0u) ? base_idx : emitBinop(spv::OpIAdd, ty_u32_, base_idx, constU32(k));
                const uint32_t ptr = allocId();
                pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr, lds_var_, ldsIndex(idx, !is_read)});
                if (is_read)
                {
                    emitStore(v_regs_[ins.vdst + 2u * q + k], ldsReadResult(idx, emitLoad(ty_u32_, ptr)));
                }
                else
                {
                    emitStore(ptr, emitLoad(ty_u32_, v_regs_[(q == 0u ? ins.vdata : ins.vdata1) + k]));
                }
            }
        }
        pushInst(body_, spv::OpBranch, {merge_lbl});
        pushInst(body_, spv::OpLabel, {merge_lbl});
        return true;
    }

    bool SpirvEmitter::emitDsWrite(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
        const uint32_t active = emitLoad(ty_bool_, exec_var_);
        const uint32_t then_lbl = allocId();
        const uint32_t merge_lbl = allocId();
        pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
        pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

        pushInst(body_, spv::OpLabel, {then_lbl});
        const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
        const uint32_t base_idx = emitDsDwordIdx(ins.vaddr, byte_off);
        const uint32_t dw = (ins.op == Op::ds_write_b128) ? 4u : ((ins.op == Op::ds_write_b64) ? 2u : 1u);
        for (uint32_t k = 0; k < dw; ++k)
        {
            const uint32_t idx = (k == 0u) ? base_idx : emitBinop(spv::OpIAdd, ty_u32_, base_idx, constU32(k));
            const uint32_t ptr = allocId();
            pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr, lds_var_, ldsIndex(idx, true)});
            const uint32_t val = emitLoad(ty_u32_, v_regs_[ins.vdata + k]);
            emitStore(ptr, val);
        }
        pushInst(body_, spv::OpBranch, {merge_lbl});

        pushInst(body_, spv::OpLabel, {merge_lbl});
        return true;
    }

    bool SpirvEmitter::emitDsRead(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
        const uint32_t active = emitLoad(ty_bool_, exec_var_);
        const uint32_t then_lbl = allocId();
        const uint32_t merge_lbl = allocId();
        pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
        pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

        pushInst(body_, spv::OpLabel, {then_lbl});
        const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
        const uint32_t base_idx = emitDsDwordIdx(ins.vaddr, byte_off);
        const uint32_t dw = (ins.op == Op::ds_read_b128) ? 4u : ((ins.op == Op::ds_read_b64) ? 2u : 1u);
        for (uint32_t k = 0; k < dw; ++k)
        {
            const uint32_t idx = (k == 0u) ? base_idx : emitBinop(spv::OpIAdd, ty_u32_, base_idx, constU32(k));
            const uint32_t ptr = allocId();
            pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr, lds_var_, ldsIndex(idx, false)});
            emitStore(v_regs_[ins.vdst + k], ldsReadResult(idx, emitLoad(ty_u32_, ptr)));
        }
        pushInst(body_, spv::OpBranch, {merge_lbl});

        pushInst(body_, spv::OpLabel, {merge_lbl});
        return true;
    }

    bool SpirvEmitter::emitDsWrite2(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
        const uint32_t active = emitLoad(ty_bool_, exec_var_);
        const uint32_t then_lbl = allocId();
        const uint32_t merge_lbl = allocId();
        pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
        pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

        pushInst(body_, spv::OpLabel, {then_lbl});
        const uint32_t stride = (ins.op == Op::ds_write2st64_b32) ? 256u : 4u;
        const uint32_t idx0 = emitDsDwordIdx(ins.vaddr, static_cast<uint32_t>(ins.ds_offset0) * stride);
        const uint32_t idx1 = emitDsDwordIdx(ins.vaddr, static_cast<uint32_t>(ins.ds_offset1) * stride);
        const uint32_t ptr0 = allocId();
        pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr0, lds_var_, ldsIndex(idx0, true)});
        emitStore(ptr0, emitLoad(ty_u32_, v_regs_[ins.vdata]));
        const uint32_t ptr1 = allocId();
        pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr1, lds_var_, ldsIndex(idx1, true)});
        emitStore(ptr1, emitLoad(ty_u32_, v_regs_[ins.vdata1]));
        pushInst(body_, spv::OpBranch, {merge_lbl});

        pushInst(body_, spv::OpLabel, {merge_lbl});
        return true;
    }

    bool SpirvEmitter::emitDsRead2(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
        const uint32_t active = emitLoad(ty_bool_, exec_var_);
        const uint32_t then_lbl = allocId();
        const uint32_t merge_lbl = allocId();
        pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
        pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

        pushInst(body_, spv::OpLabel, {then_lbl});
        const uint32_t stride = (ins.op == Op::ds_read2st64_b32) ? 256u : 4u;
        const uint32_t idx0 = emitDsDwordIdx(ins.vaddr, static_cast<uint32_t>(ins.ds_offset0) * stride);
        const uint32_t idx1 = emitDsDwordIdx(ins.vaddr, static_cast<uint32_t>(ins.ds_offset1) * stride);
        const uint32_t ptr0 = allocId();
        pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr0, lds_var_, ldsIndex(idx0, false)});
        const uint32_t val0 = ldsReadResult(idx0, emitLoad(ty_u32_, ptr0));
        const uint32_t ptr1 = allocId();
        pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr1, lds_var_, ldsIndex(idx1, false)});
        const uint32_t val1 = ldsReadResult(idx1, emitLoad(ty_u32_, ptr1));
        emitStore(v_regs_[ins.vdst], val0);
        emitStore(v_regs_[ins.vdst + 1u], val1);
        pushInst(body_, spv::OpBranch, {merge_lbl});

        pushInst(body_, spv::OpLabel, {merge_lbl});
        return true;
    }

    bool SpirvEmitter::emitDsAdd(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
        const uint32_t active = emitLoad(ty_bool_, exec_var_);
        const uint32_t then_lbl = allocId();
        const uint32_t merge_lbl = allocId();
        pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
        pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});

        pushInst(body_, spv::OpLabel, {then_lbl});
        const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
        const uint32_t idx = emitDsDwordIdx(ins.vaddr, byte_off);
        const uint32_t ptr = allocId();
        pushInst(body_, spv::OpAccessChain, {ty_ptr_wg_u32_, ptr, lds_var_, ldsIndex(idx, true)});
        const uint32_t val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
        const uint32_t old_val = allocId();
        pushInst(body_, spv::OpAtomicIAdd,
                  {ty_u32_, old_val, ptr, constU32(spv::ScopeWorkgroup),
                   constU32(spv::MemorySemanticsMaskNone), val});
        if (ins.op == Op::ds_add_rtn_u32)
        {
            emitStore(v_regs_[ins.vdst], ldsReadResult(idx, old_val));
        }
        pushInst(body_, spv::OpBranch, {merge_lbl});

        pushInst(body_, spv::OpLabel, {merge_lbl});
        return true;
    }
} // namespace ame::shader::emit
