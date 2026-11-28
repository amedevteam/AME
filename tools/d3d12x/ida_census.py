# IDAPython: census of how the open title uses d3d12_xs. READ-ONLY: it never patches, renames, retypes,
# comments, defines/undefines or saves the database.
#
# Run inside IDA (e.g. the IDA MCP `py_exec_file` tool, or File > Script file). Paths:
#   idc.ARGV[1] / AME_D3D12X_VTABLES   slot table from gen_vtables.py (default: <script dir>/data/vtables.json)
#   idc.ARGV[2] / AME_D3D12X_CENSUS_OUT output JSON                    (default: <script dir>/data/census.json)
#
# d3d12_xs objects start with `m_pFunction` (a function table laid out like a vtable), so an out-of-line API call
# is `mov rT, [obj]; call [rT+slot*8]`. Objects are followed from their creation points:
#   - D3D12XboxCreateDevice's out-pointer (and every global the device is copied into),
#   - every function-table call whose signature has (riid, void**) parameters: the riid argument is resolved to
#     an IID from the slot table and the out-pointer location (global / stack slot / struct field) is seeded
#     with that interface,
#   - struct fields that receive an interface pointer are then followed in every function that loads them
#     (lower confidence; the field offset alone identifies the object).
# A short linear register/stack-slot tracker walks forward from each load of a typed location.
#
# Many command-list APIs are inlined into the title as raw command-processor packets written to the put buffer
# (`m_Putter`) behind a `pPut < m_Putter.m_pLimit_*` check; those only reach the function table on the slow
# path. The census therefore also counts the inline packet headers and inline descriptor writes, and records
# whether the guarding compare reads the put-buffer limit fields.

import bisect
import hashlib
import json
import os
import re
import time

import ida_bytes
import ida_funcs
import ida_nalt
import ida_segment
import ida_ua
import idautils
import idc

BADADDR = idc.BADADDR

# d3d12_xs.h (GDK 2026.04, "Xbox One hardware definitions for Build-Your-Own-Bundle support"): command
# processor packet headers the inline command-list APIs emit.
PACKETS = {
    "DRAW_INDEXED_INSTANCED": 0x4004C200,
    "DRAW_INSTANCED": 0x4003C300,
    "DISPATCH": 0x4002C400,
    "SET_PRIMITIVE_TOPOLOGY": 0xC000B600,
    "SET_INDEX_BUFFER": 0x4001B700,
    "SET_STENCIL_REF": 0xC000B800,
    "SET_VERTEX_BUFFERS": 0x3FFFC600,
    "CLEAR_VERTEX_BUFFERS": 0x4000C700,
    "DISPATCH_X": 0x4003CC00,
    "DRAW_INDEXED_X": 0x4004CD00,
    "NOP_WITH_COUNT": 0xBFFE1000,
    "DISPATCH_MESH": 0x4003D500,
    "DRAW_INSTANCED_NO_SHMEM": 0x4003E600,
    "DRAW_INDEXED_INSTANCED_NO_SHMEM": 0x4004E700,
    "DISPATCH_NO_SHMEM": 0x4002E800,
}
# D3D12XBOX_DESCRIPTOR_CONSTANT_BUFFER_VIEW_NATIVE_FORMAT (inline CreateConstantBufferView).
CBV_NATIVE_FORMAT = 0x0002403C00000000

# ID3D12GraphicsCommandList field offsets (IGraphicsUnknown header 0x10, m_Type 0x10, m_Putter 0x18):
PUTTER_FIELDS = {0x18: "m_pCurrent", 0x20: "m_pLimit", 0x28: "m_pLimit_Draw", 0x30: "m_pLimit_Api",
                 0x38: "m_pUnbiasedLimit_Api"}
GFX_ROOT_HEADERS = 0x144     # m_GraphicsRootPacketHeader[128]
COMPUTE_ROOT_HEADERS = 0x344  # m_ComputeRootPacketHeader[128]

D3D12_EXPORTS = ("D3D12XboxCreateDevice", "D3D12ConfigureVirtualMemoryX", "D3D12SerializeVersionedRootSignature",
                 "D3D12CreateRootSignatureDeserializer")

WALK_LIMIT = 80
FIELD_WALK_LIMIT = 16
MAX_VAS = 8
# Debug aid: AME_D3D12X_CENSUS_PHASES=objects,fields,inline (default: all) skips the slower passes.
PHASES = set((os.environ.get("AME_D3D12X_CENSUS_PHASES") or "objects,fields,inline").split(","))

REG64 = {}
for i, (q, d, w, b) in enumerate([("rax", "eax", "ax", "al"), ("rcx", "ecx", "cx", "cl"), ("rdx", "edx", "dx", "dl"),
                                  ("rbx", "ebx", "bx", "bl"), ("rsp", "esp", "sp", "spl"), ("rbp", "ebp", "bp", "bpl"),
                                  ("rsi", "esi", "si", "sil"), ("rdi", "edi", "di", "dil")]):
    for n in (q, d, w, b):
        REG64[n] = q
for i in range(8, 16):
    for suf in ("", "d", "w", "b"):
        REG64["r%d%s" % (i, suf)] = "r%d" % i
VOLATILE = ("rax", "rcx", "rdx", "r8", "r9", "r10", "r11")
ARG_REGS = ("rcx", "rdx", "r8", "r9")


def resolve_paths():
    here = os.path.dirname(os.path.abspath(globals().get("__file__", "."))) if globals().get("__file__") else "."
    argv = list(getattr(idc, "ARGV", []) or [])
    vt = (argv[1] if len(argv) > 1 else None) or os.environ.get("AME_D3D12X_VTABLES") or \
        os.path.join(here, "data", "vtables.json")
    out = (argv[2] if len(argv) > 2 else None) or os.environ.get("AME_D3D12X_CENSUS_OUT") or \
        os.path.join(here, "data", "census.json")
    return vt, out


def guid_bytes(text):
    p = text.split("-")
    d1, d2, d3 = int(p[0], 16), int(p[1], 16), int(p[2], 16)
    tail = bytes.fromhex(p[3] + p[4])
    return d1.to_bytes(4, "little") + d2.to_bytes(2, "little") + d3.to_bytes(2, "little") + tail


class SlotTable:
    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            self.ifaces = json.load(f)["interfaces"]
        self.by_guid = {}
        for name, info in self.ifaces.items():
            self.by_guid[guid_bytes(info["iid"])] = name
        self.sigs = {}  # declared signatures
        for name, info in self.ifaces.items():
            for r in info["methods"]:
                if "params" in r:
                    self.sigs[(r["declared_in"], r["name"])] = r

    def method(self, iface, offset):
        info = self.ifaces.get(iface)
        if not info or offset % 8:
            return None
        slot = offset // 8
        if slot >= len(info["methods"]):
            return None
        return info["methods"][slot]

    def signature(self, row):
        return self.sigs.get((row["declared_in"], row["name"]))

    def iid_at(self, ea):
        b = ida_bytes.get_bytes(ea, 16)
        return self.by_guid.get(bytes(b)) if b else None


def norm(reg):
    return REG64.get(reg.lower()) if reg else None


MEM_RE = re.compile(r"\[(?P<base>[a-z0-9]+)(?P<rest>[^\]]*)\]")


def mem_operand(ea, n):
    """(base_reg, disp, has_index) for a [base+...] operand, or None."""
    t = idc.get_operand_type(ea, n)
    if t not in (idc.o_phrase, idc.o_displ):
        return None
    text = idc.print_operand(ea, n)
    m = MEM_RE.search(text)
    if not m:
        return None
    base = norm(m.group("base"))
    if base is None:
        return None
    has_index = bool(re.search(r"\+(?:r[a-z0-9]+|e[a-z]{2})\*?", m.group("rest")))
    disp = idc.get_operand_value(ea, n) if t == idc.o_displ else 0
    if disp >= 1 << 63:
        disp -= 1 << 64
    return base, disp, has_index


def reg_operand(ea, n):
    if idc.get_operand_type(ea, n) != idc.o_reg:
        return None
    return norm(idc.print_operand(ea, n))


def global_operand(ea, n):
    if idc.get_operand_type(ea, n) == idc.o_mem:
        return idc.get_operand_value(ea, n)
    return None


class Census:
    def __init__(self, table):
        self.t = table
        self.calls = {}           # va -> record
        self.global_types = {}    # global ea -> iface
        self.field_types = {}     # disp -> {iface: [creation vas]}
        self.pending_globals = []
        self.creations = []
        self.field_access = {}    # (iface, disp, read|write) -> vas: inline accesses to d3d12_xs object fields

    # ---- recording -------------------------------------------------------------------------------------------
    def record_call(self, ea, iface, off, conf, evidence):
        row = self.t.method(iface, off)
        if row is None:
            return None
        # Field-offset guesses that land in IUnknown/ID3D12Object/DeviceChild slots are nearly always ordinary C++
        # virtual calls on unrelated objects sharing the field offset.
        if conf == "low" and row["slot"] < 8:
            return None
        prev = self.calls.get(ea)
        rank = {"high": 3, "medium": 2, "low": 1}
        if prev and rank[prev["confidence"]] >= rank[conf]:
            return prev
        rec = {"va": "0x%X" % ea, "func": "0x%X" % (ida_funcs.get_func(ea).start_ea if ida_funcs.get_func(ea) else 0),
               "interface": iface, "slot": off // 8, "offset": "0x%X" % off, "method": row["name"],
               "declared_in": row["declared_in"], "confidence": conf, "evidence": evidence}
        self.calls[ea] = rec
        if prev is None or rank[prev["confidence"]] < rank[conf]:
            self.on_call(ea, iface, row, conf)
        return rec

    def seed_global(self, g, iface, why):
        if g in self.global_types:
            return
        self.global_types[g] = iface
        self.pending_globals.append((g, iface, why))

    # ---- argument recovery ----------------------------------------------------------------------------------
    def arg_source(self, call_ea, pos, limit=30):
        """Instruction that last set argument `pos` before call_ea within the block: (ea, kind, value)."""
        func = ida_funcs.get_func(call_ea)
        lo = func.start_ea if func else call_ea - 0x200
        ea = call_ea
        for _ in range(limit):
            ea = idc.prev_head(ea, lo)
            if ea == BADADDR or ea < lo:
                return None
            mn = idc.print_insn_mnem(ea)
            if mn == "call":
                return None
            if pos < 4:
                if reg_operand(ea, 0) == ARG_REGS[pos] and mn in ("lea", "mov"):
                    return ea, mn, 1
            else:
                mo = mem_operand(ea, 0)
                if mo and mo[0] == "rsp" and mo[1] == 8 * pos and mn == "mov":
                    return ea, "store", 1
        return None

    def value_address(self, ea, n, depth=0):
        """Resolves operand n at ea to an absolute address if it is `lea r, mem` / a register set from one."""
        mn = idc.print_insn_mnem(ea)
        if mn == "lea" and idc.get_operand_type(ea, n) == idc.o_mem:
            return ("global", idc.get_operand_value(ea, n))
        if mn == "lea":
            mo = mem_operand(ea, n)
            if mo and not mo[2]:
                return ("stack", mo[1]) if mo[0] == "rsp" else ("field", mo[0], mo[1])
        if mn in ("mov", "store") or idc.print_insn_mnem(ea) == "mov":
            src = reg_operand(ea, n)
            if src and depth < 3:
                lo = ida_funcs.get_func(ea).start_ea if ida_funcs.get_func(ea) else ea - 0x200
                e = ea
                for _ in range(20):
                    e = idc.prev_head(e, lo)
                    if e == BADADDR or idc.print_insn_mnem(e) == "call":
                        break
                    if reg_operand(e, 0) == src:
                        return self.value_address(e, 1, depth + 1)
        return None

    def on_call(self, ea, iface, row, conf):
        """Follows (riid, void**) out-parameters of a recorded call."""
        sig = self.t.signature(row)
        if not sig:
            return
        params = sig["params"]
        ret_struct = sig["return"].startswith("D3D12_") and not sig["return"].endswith("*") and \
            sig["return"] not in ("D3D12_COMMAND_LIST_TYPE", "D3D12_FENCE_FLAGS")
        base_pos = 2 if ret_struct else 1
        for i, p in enumerate(params):
            if p["name"].lower() not in ("riid", "riidresource") and "IID" not in p["type"]:
                continue
            if i + 1 >= len(params) or "**" not in params[i + 1]["type"]:
                continue
            src = self.arg_source(ea, base_pos + i)
            iid_iface = None
            if src:
                if src[1] == "store":
                    v = self.value_address(src[0], 1)
                else:
                    v = self.value_address(src[0], 1)
                if v and v[0] == "global":
                    iid_iface = self.t.iid_at(v[1])
            if not iid_iface:
                continue
            out = self.arg_source(ea, base_pos + i + 1)
            loc = self.value_address(out[0], 1) if out else None
            self.creations.append({"va": "0x%X" % ea, "method": row["name"], "interface": iid_iface,
                                   "out": None if not loc else (
                                       "global 0x%X" % loc[1] if loc[0] == "global" else
                                       "stack+0x%X" % loc[1] if loc[0] == "stack" else
                                       "field %s%+#x" % (loc[1], loc[2]))})
            if not loc:
                continue
            why = "%s out-param at 0x%X" % (row["name"], ea)
            if loc[0] == "global":
                self.seed_global(loc[1], iid_iface, why)
            elif loc[0] == "stack":
                self.walk(idc.next_head(ea, BADADDR), {}, {loc[1]: iid_iface}, conf, why)
            elif loc[1] != "rbp":  # rbp-relative out-params are frame locals, not struct fields
                self.field_types.setdefault(loc[2], {}).setdefault(iid_iface, []).append(ea)

    # ---- forward tracker ------------------------------------------------------------------------------------
    def walk(self, ea, regs, stack, conf, why, limit=WALK_LIMIT):
        """regs: reg -> ('obj'|'tbl', iface); stack: rsp disp -> iface."""
        regs, stack = dict(regs), dict(stack)
        func = ida_funcs.get_func(ea)
        if not func:
            return
        for _ in range(limit):
            if ea == BADADDR or ea >= func.end_ea or (not regs and not stack):
                return
            mn = idc.print_insn_mnem(ea)
            d0 = reg_operand(ea, 0)
            for n in (0, 1):
                fo = mem_operand(ea, n)
                if fo and fo[1] != 0 and not fo[2] and regs.get(fo[0], (None,))[0] == "obj" and mn != "lea":
                    key = (regs[fo[0]][1], fo[1], "write" if n == 0 and mn == "mov" else "read")
                    self.field_access.setdefault(key, []).append(ea)
            if mn in ("call", "jmp"):
                mo = mem_operand(ea, 0)
                if mo and not mo[2] and regs.get(mo[0], (None,))[0] == "tbl":
                    self.record_call(ea, regs[mo[0]][1], mo[1], conf, why)
                elif d0 and regs.get(d0, (None,))[0] == "fn":
                    self.record_call(ea, regs[d0][1], regs[d0][2], conf, why)
                if mn == "jmp":
                    return
                for r in VOLATILE:
                    regs.pop(r, None)
            elif mn in ("retn", "ret", "int3", "ud2"):
                return
            elif mn == "mov" and d0:
                s_reg = reg_operand(ea, 1)
                s_mem = mem_operand(ea, 1)
                g = global_operand(ea, 1)
                new = None
                if s_reg and s_reg in regs:
                    new = regs[s_reg]
                elif s_mem and not s_mem[2]:
                    base, disp = s_mem[0], s_mem[1]
                    kind = regs.get(base, (None,))[0]
                    if kind == "obj" and disp == 0:
                        new = ("tbl", regs[base][1])
                    elif kind == "tbl":  # mov rax, [rax+70h] ... jmp rax (tail call through the table)
                        new = ("fn", regs[base][1], disp)
                    elif base == "rsp" and disp in stack:
                        new = ("obj", stack[disp])
                elif g is not None and g in self.global_types:
                    new = ("obj", self.global_types[g])
                regs.pop(d0, None)
                if new:
                    regs[d0] = new
            elif mn == "mov":
                dst = mem_operand(ea, 0)
                g = global_operand(ea, 0)
                s_reg = reg_operand(ea, 1)
                tracked = regs.get(s_reg) if s_reg else None
                if dst and dst[0] == "rsp" and not dst[2]:
                    if tracked and tracked[0] == "obj":
                        stack[dst[1]] = tracked[1]
                    else:
                        stack.pop(dst[1], None)
                elif g is not None and tracked and tracked[0] == "obj":
                    self.seed_global(g, tracked[1], "copy at 0x%X" % ea)
                elif dst and dst[0] != "rbp" and tracked and tracked[0] == "obj" and conf == "high":
                    self.field_types.setdefault(dst[1], {}).setdefault(tracked[1], []).append(ea)
            elif d0 and mn not in ("cmp", "test", "push", "bt"):
                regs.pop(d0, None)
            ea = idc.next_head(ea, func.end_ea)

    def drain_globals(self, conf):
        while self.pending_globals:
            g, iface, why = self.pending_globals.pop()
            for ref in idautils.DataRefsTo(g):
                if idc.print_insn_mnem(ref) == "mov" and reg_operand(ref, 0) and global_operand(ref, 1) == g:
                    self.walk(idc.next_head(ref, BADADDR), {reg_operand(ref, 0): ("obj", iface)}, {}, conf,
                              "global 0x%X (%s)" % (g, why))

    # ---- put-buffer guard pass ------------------------------------------------------------------------------
    def putter_pass(self, iface):
        """Every inline command-list API starts with `mov p, [list+18h] (m_pCurrent); cmp p, [list+m_pLimit_*]`.
        That pair identifies `list` as a graphics command list; the slow path behind the compare is the
        out-of-line function-table call. Returns {guard field: site count}."""
        guards = {}
        self.putter_sites = []
        pat = re.compile(rb"[\x48-\x4f]\x3b[\x40-\x7f][\x28\x30\x38]", re.S)
        names = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi") + tuple("r%d" % i for i in range(8, 16))
        for lo, data in text_bytes():
            for m in pat.finditer(data):
                i = m.start()
                rex, modrm = data[i], data[i + 2]
                rm = modrm & 7
                if rm == 4:
                    continue
                base = names[rm | ((rex & 1) << 3)]
                cur = names[((modrm >> 3) & 7) | (((rex >> 2) & 1) << 3)]
                ea = lo + i
                if base in ("rsp", "rbp") or idc.get_item_head(ea) != ea or not idc.is_code(idc.get_full_flags(ea)):
                    continue
                f = ida_funcs.get_func(ea)
                if not f:
                    continue
                prev, ok = ea, False
                for _ in range(4):
                    prev = idc.prev_head(prev, f.start_ea)
                    if prev == BADADDR:
                        break
                    mo = mem_operand(prev, 1)
                    if idc.print_insn_mnem(prev) == "mov" and reg_operand(prev, 0) == cur and mo and \
                            mo[0] == base and mo[1] == 0x18 and not mo[2]:
                        ok = True
                        break
                if not ok:
                    continue
                field = PUTTER_FIELDS[data[i + 3]]
                guards[field] = guards.get(field, 0) + 1
                self.putter_sites.append(ea)
                jcc = idc.next_head(ea, f.end_ea)
                why = "put-buffer guard [%s+%s] at 0x%X" % (base, field, ea)
                self.walk(idc.next_head(jcc, f.end_ea), {base: ("obj", iface)}, {}, "medium", why, FIELD_WALK_LIMIT)
                if idc.print_insn_mnem(jcc).startswith("j"):
                    tgt = idc.get_operand_value(jcc, 0)
                    if f.start_ea <= tgt < f.end_ea:
                        self.walk(tgt, {base: ("obj", iface)}, {}, "medium", why, FIELD_WALK_LIMIT)
        return guards

    # ---- field pass -----------------------------------------------------------------------------------------
    def field_pass(self):
        """Follows struct fields that received exactly one interface type. Field offsets are not unique to one
        struct, so these calls are 'low' unless the same function also created the object ('medium')."""
        unique = {d: next(iter(v)) for d, v in self.field_types.items() if len(v) == 1 and d >= 0x18}
        creator_funcs = {}
        for d, v in self.field_types.items():
            for iface, vas in v.items():
                for va in vas:
                    f = ida_funcs.get_func(va)
                    if f:
                        creator_funcs.setdefault((d, iface), set()).add(f.start_ea)
        if not unique:
            return
        names = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi") + tuple("r%d" % i for i in range(8, 16))
        # Byte-level prefilter over .text (decoding every instruction in Python is far too slow):
        #   mov r64, [base+disp8|disp32]  immediately followed by  mov r64, [that register]
        pat = re.compile(rb"[\x48-\x4f]\x8b(?:[\x40-\x7f].|[\x80-\xbf]....)[\x48-\x4f]\x8b[\x00-\x3f]", re.S)
        for lo, data in text_bytes():
            for m in pat.finditer(data):
                i = m.start()
                rex, modrm = data[i], data[i + 2]
                mod, rm = modrm >> 6, modrm & 7
                if rm == 4:
                    continue
                if mod == 1:
                    disp = int.from_bytes(data[i + 3:i + 4], "little", signed=True)
                    j = i + 4
                else:
                    disp = int.from_bytes(data[i + 3:i + 7], "little", signed=True)
                    j = i + 7
                if disp not in unique:
                    continue
                reg = ((modrm >> 3) & 7) | (((rex >> 2) & 1) << 3)
                rex2, modrm2 = data[j], data[j + 2]
                rm2 = modrm2 & 7
                if rm2 in (4, 5) or (rm2 | ((rex2 & 1) << 3)) != reg:
                    continue
                ea = lo + i
                f = ida_funcs.get_func(ea)
                if not f or idc.get_item_head(ea) != ea or not idc.is_code(idc.get_full_flags(ea)):
                    continue
                iface = unique[disp]
                conf = "medium" if f.start_ea in creator_funcs.get((disp, iface), ()) else "low"
                self.walk(lo + j, {names[reg]: ("obj", iface)}, {}, conf, "field +0x%X holds %s" % (disp, iface),
                          FIELD_WALK_LIMIT)


def find_imports():
    want = {n.lower(): n for n in D3D12_EXPORTS}
    found = []

    for i in range(ida_nalt.get_import_module_qty()):
        mod = ida_nalt.get_import_module_name(i) or ""
        if not mod.lower().startswith("d3d12"):
            continue

        def cb(ea, name, ordinal, mod=mod):
            found.append((mod, ea, name or "#%d" % ordinal))
            return True

        ida_nalt.enum_import_names(i, cb)
    exports = []
    for mod, iat, name in found:
        sites = []
        for x in idautils.XrefsTo(iat):
            if idc.print_insn_mnem(x.frm) == "jmp":  # import thunk
                for y in idautils.CodeRefsTo(x.frm, 0):
                    f = ida_funcs.get_func(y)
                    sites.append({"va": "0x%X" % y, "func": "0x%X" % (f.start_ea if f else 0), "via_thunk": "0x%X" % x.frm})
            elif idc.print_insn_mnem(x.frm) == "call":
                f = ida_funcs.get_func(x.frm)
                sites.append({"va": "0x%X" % x.frm, "func": "0x%X" % (f.start_ea if f else 0), "via_thunk": None})
        exports.append({"module": mod, "name": name, "iat": "0x%X" % iat, "call_sites": sites})
    for n in D3D12_EXPORTS:
        if not any(e["name"] == n for e in exports):
            exports.append({"module": "d3d12_xs", "name": n, "iat": None, "call_sites": [], "note": "not imported"})
    return exports


def code_segments():
    for seg_ea in idautils.Segments():
        seg = ida_segment.getseg(seg_ea)
        if seg and (seg.perm & ida_segment.SEGPERM_EXEC):
            yield seg.start_ea, seg.end_ea


_TEXT_CACHE = []


def text_bytes():
    if not _TEXT_CACHE:
        for lo, hi in code_segments():
            _TEXT_CACHE.append((lo, ida_bytes.get_bytes(lo, hi - lo) or b""))
    return _TEXT_CACHE


def find_all(pattern):
    for lo, data in text_bytes():
        i = data.find(pattern)
        while i >= 0:
            yield lo + i
            i = data.find(pattern, i + 1)


_GUARDS = []  # sorted put-buffer guard compares from Census.putter_pass


def guarded_by_limit(ea):
    """The `cmp pPut, [list+m_pLimit_*]` guard of an inline API: the closest guard compare earlier in the same
    function (the inline body is often laid out after the slow path, so this is not a linear look-back)."""
    f = ida_funcs.get_func(ea)
    i = bisect.bisect_left(_GUARDS, ea) - 1
    if i < 0 or not f or _GUARDS[i] < f.start_ea or ea - _GUARDS[i] > 0x180:
        return None
    mo = mem_operand(_GUARDS[i], 1)
    return PUTTER_FIELDS.get(mo[1]) if mo else None


def inline_scan():
    packets = {}
    for name, value in PACKETS.items():
        vas, guards = [], {}
        for hit in find_all(value.to_bytes(4, "little")):
            head = idc.get_item_head(hit)
            if not idc.is_code(idc.get_full_flags(head)):
                continue
            ok = False
            for n in (0, 1, 2):
                if idc.get_operand_type(head, n) == idc.o_imm and \
                        (idc.get_operand_value(head, n) & 0xFFFFFFFF) == value:
                    ok = True
            if not ok or (vas and vas[-1] == head):
                continue
            vas.append(head)
            g = guarded_by_limit(head) or "unguarded/unknown"
            guards[g] = guards.get(g, 0) + 1
        if vas:
            packets[name] = {"value": "0x%08X" % value, "count": len(vas), "guard_fields": guards,
                             "first_vas": ["0x%X" % v for v in vas[:MAX_VAS]]}

    def disp_users(disp, label):
        vas, guards = [], {}
        for hit in find_all(disp.to_bytes(4, "little")):
            head = idc.get_item_head(hit)
            if not idc.is_code(idc.get_full_flags(head)) or idc.print_insn_mnem(head) != "mov":
                continue
            mo = mem_operand(head, 1)
            if not mo or mo[1] != disp or not mo[2]:
                continue
            if vas and vas[-1] == head:
                continue
            g = guarded_by_limit(head)
            if not g:
                # Other structs have arrays at the same offset; only loads behind a put-buffer guard count.
                guards["unattributed"] = guards.get("unattributed", 0) + 1
                continue
            vas.append(head)
            guards[g] = guards.get(g, 0) + 1
        return {"what": label, "count": len(vas), "guard_fields": guards, "first_vas": ["0x%X" % v for v in vas[:MAX_VAS]]}

    root = {
        "compute_root_header_reads": disp_users(COMPUTE_ROOT_HEADERS,
                                                "indexed loads of m_ComputeRootPacketHeader[] (inline SetComputeRoot*)"),
        "graphics_root_header_reads": disp_users(GFX_ROOT_HEADERS,
                                                 "indexed loads of m_GraphicsRootPacketHeader[] (inline SetGraphicsRoot*)"),
    }
    cbv = []
    for hit in find_all(CBV_NATIVE_FORMAT.to_bytes(8, "little")):
        head = idc.get_item_head(hit)
        if idc.is_code(idc.get_full_flags(head)) and (not cbv or cbv[-1] != head):
            cbv.append(head)
    root["inline_cbv_descriptor_writes"] = {"what": "movabs of D3D12XBOX_DESCRIPTOR_CONSTANT_BUFFER_VIEW_NATIVE_FORMAT",
                                            "count": len(cbv), "first_vas": ["0x%X" % v for v in cbv[:MAX_VAS]]}
    return packets, root


def main():
    vt_path, out_path = resolve_paths()
    table = SlotTable(vt_path)
    census = Census(table)
    exports = find_imports()

    # The device: D3D12XboxCreateDevice(adapter, params, riid, ppDevice) stores into the r9 out-pointer.
    for e in exports:
        if e["name"] != "D3D12XboxCreateDevice":
            continue
        for site in e["call_sites"]:
            va = int(site["va"], 16)
            iface = "ID3D12Device"
            src = census.arg_source(va, 2)
            v = census.value_address(src[0], 1) if src else None
            if v and v[0] == "global" and table.iid_at(v[1]):
                iface = table.iid_at(v[1])
            out = census.arg_source(va, 3)
            loc = census.value_address(out[0], 1) if out else None
            site["riid_interface"] = iface
            if loc and loc[0] == "global":
                site["out"] = "global 0x%X" % loc[1]
                census.seed_global(loc[1], iface, "D3D12XboxCreateDevice out-param")
                # The result is read back from the out global right after the call and copied elsewhere.
                census.walk(idc.next_head(va, BADADDR), {}, {}, "high", "")
                f = ida_funcs.get_func(va)
                for ea in idautils.Heads(va, f.end_ea if f else va + 0x200):
                    if idc.print_insn_mnem(ea) == "mov" and global_operand(ea, 1) == loc[1] and reg_operand(ea, 0):
                        census.walk(idc.next_head(ea, BADADDR), {reg_operand(ea, 0): ("obj", iface)}, {}, "high",
                                    "D3D12XboxCreateDevice result")
                        break

    for _ in range(8):
        before = (len(census.calls), len(census.global_types))
        census.drain_globals("high")
        if (len(census.calls), len(census.global_types)) == before:
            break
    t0 = time.time()
    # Inline put-buffer users are typed as the most derived command list interface the title creates.
    lists = sorted({c["interface"] for c in census.creations if c["interface"].startswith("ID3D12GraphicsCommandList")},
                   key=lambda n: len(table.ifaces[n]["methods"]))
    list_iface = lists[-1] if lists else "ID3D12GraphicsCommandList"
    guards = census.putter_pass(list_iface)
    _GUARDS[:] = sorted(census.putter_sites)
    if "fields" in PHASES:
        census.field_pass()
        census.drain_globals("medium")
    t1 = time.time()
    packets, inline_other = inline_scan() if "inline" in PHASES else ({}, {})
    inline_other["put_buffer_guards"] = {
        "what": "mov p,[list+18h] (m_pCurrent); cmp p,[list+m_pLimit_*] pairs = inline command-list API sites",
        "interface": list_iface, "count": len(_GUARDS), "by_field": guards,
        "first_vas": ["0x%X" % v for v in _GUARDS[:MAX_VAS]]}
    print("object passes %.1fs, inline scan %.1fs" % (t1 - t0, time.time() - t1))

    calls = sorted(census.calls.values(), key=lambda r: int(r["va"], 16))
    doc = {
        "meta": {
            "image": ida_nalt.get_root_filename(),
            "image_base": "0x%X" % ida_nalt.get_imagebase(),
            "generator": "tools/d3d12x/ida_census.py",
            "vtables_sha256": None,
        },
        "exports": exports,
        "typed_globals": {"0x%X" % g: i for g, i in sorted(census.global_types.items())},
        "creations": census.creations,
        "typed_fields": {"0x%X" % d: {i: len(v) for i, v in m.items()} for d, m in sorted(census.field_types.items())},
        "calls": calls,
        "object_field_access": [
            {"interface": k[0], "offset": "0x%X" % k[1], "access": k[2], "count": len(set(v)),
             "first_vas": ["0x%X" % x for x in sorted(set(v))[:MAX_VAS]]}
            for k, v in sorted(census.field_access.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2]))],
        "inline_packets": packets,
        "inline_other": inline_other,
    }
    with open(vt_path, "rb") as f:
        doc["meta"]["vtables_sha256"] = hashlib.sha256(f.read()).hexdigest()
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    by_conf = {}
    for c in calls:
        by_conf[c["confidence"]] = by_conf.get(c["confidence"], 0) + 1
    print("census: %d calls %s, %d typed globals, %d creations, %d packet kinds -> %s" % (
        len(calls), by_conf, len(census.global_types), len(census.creations), len(packets), out_path))


main()
