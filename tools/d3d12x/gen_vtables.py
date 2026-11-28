#!/usr/bin/env python3
"""Builds the d3d12_xs method slot table from the GDK headers and emits the C++ slot header from it.

Xbox Series d3d12_xs.h does not use COM vtables. Every object starts with `m_pFunction`, a pointer to a
`<Name>_Function_Table` struct of function pointers whose first member embeds the base interface's table, so
slot N lives at byte 8*N exactly like a vtable. The PC d3d12.h (mingw-w64 / Windows SDK) uses
`typedef struct <I>Vtbl { ... }` instead; both forms are parsed, and when a PC header is given each Xbox
method is marked xbox_only (absent from the PC interface of the same name) with its PC slot if any.

  gen_vtables.py scan --header d3d12_xs.h [--pc-header d3d12.h] --out data/vtables.json
  gen_vtables.py emit-cpp --json data/vtables.json --out ../../src/xbox/d3d12/d3d12x_slots.hpp
  gen_vtables.py emit-cpp --json data/vtables.json --check ../../src/xbox/d3d12/d3d12x_slots.hpp

The header paths can also come from AME_D3D12X_HEADER / AME_D3D12_PC_HEADER.
"""

import argparse
import hashlib
import json
import os
import re
import sys

SLOT_BYTES = 8

SAL_RE = re.compile(r"\b_(?:In|Out|Inout|Outptr|Deref|Ret|Field|Pre|Post|Always|When|Check|Success|Use|Reserved|"
                    r"Printf|Null|Notnull|Maybenull|Readable|Writable|Analysis|Frees|Post|Out_writes|In_reads)"
                    r"[A-Za-z0-9_]*_?\b")


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def match_brace(text, open_index):
    """Index one past the brace matching text[open_index] == '{'."""
    depth = 0
    for i in range(open_index, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    raise ValueError("unbalanced braces at %d" % open_index)


def split_top_level(text, sep):
    parts, depth, cur = [], 0, []
    for c in text:
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if c == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
    if "".join(cur).strip():
        parts.append("".join(cur))
    return parts


def strip_sal(decl):
    # SAL annotations may carry arguments (_In_reads_(Count)); drop the macro and its balanced argument list.
    out, i = [], 0
    while i < len(decl):
        m = SAL_RE.match(decl, i) if (i == 0 or not (decl[i - 1].isalnum() or decl[i - 1] == "_")) else None
        if m:
            j = m.end()
            while j < len(decl) and decl[j] == " ":
                j += 1
            if j < len(decl) and decl[j] == "(":
                depth = 0
                for k in range(j, len(decl)):
                    if decl[k] == "(":
                        depth += 1
                    elif decl[k] == ")":
                        depth -= 1
                        if depth == 0:
                            j = k + 1
                            break
            i = j
            continue
        out.append(decl[i])
        i += 1
    return " ".join("".join(out).split())


def parse_param(text):
    text = strip_sal(text)
    if not text or text == "void":
        return None
    m = re.match(r"^(.*?)(\w+)\s*\[\s*\d*\s*\]$", text)  # FLOAT BlendFactor[4] decays to a pointer
    if m:
        text = m.group(1) + "* " + m.group(2)
    m = re.match(r"^(.*?)(\w+)$", text)
    if not m or not m.group(1).strip():
        return {"type": text, "name": ""}
    return {"type": " ".join(m.group(1).replace("*", " * ").replace("&", " & ").split()).replace(" *", "*")
            .replace(" &", "&"), "name": m.group(2)}


FNPTR_RE = re.compile(r"^(?P<ret>.+?)\(\s*(?:D3DAPI|STDMETHODCALLTYPE|WINAPI|__stdcall)?\s*\*\s*(?P<name>\w+)\s*\)\s*"
                      r"\((?P<params>.*)\)$", re.S)


def parse_table_body(body):
    """Members of a function table / Vtbl body: ('embed', table) or ('method', dict)."""
    members = []
    body = re.sub(r"\b(?:BEGIN_INTERFACE|END_INTERFACE)\b", " ", body)
    for raw in split_top_level(body, ";"):
        decl = " ".join(raw.split())
        if not decl:
            continue
        m = re.match(r"^(\w+_Function_Table)\s+\w+$", decl)
        if m:
            members.append(("embed", m.group(1)))
            continue
        m = FNPTR_RE.match(decl)
        if not m:
            raise ValueError("unrecognised function-table member: %r" % decl)
        params = [p for p in (parse_param(x) for x in split_top_level(m.group("params"), ",")) if p]
        members.append(("method", {
            "name": m.group("name"),
            "return": strip_sal(m.group("ret")),
            # The first parameter is the object itself (pDevice / This); callers see it as `this`.
            "params": params[1:],
        }))
    return members


def guid_from_parts(parts):
    p = [x.strip() for x in parts]
    d4 = "".join(x.zfill(2) for x in p[3:11]).lower()
    return "%s-%s-%s-%s-%s" % (p[0].zfill(8).lower(), p[1].zfill(4).lower(), p[2].zfill(4).lower(), d4[:4], d4[4:])


def parse_xbox(text):
    tables = {}
    for m in re.finditer(r"\bstruct\s+(\w+_Function_Table)\s*\{", text):
        end = match_brace(text, m.end() - 1)
        tables[m.group(1)] = parse_table_body(text[m.end():end - 1])

    interfaces = {}
    for m in re.finditer(r"\bD3DINTERFACE\(\s*(\w+)\s*,([^)]*)\)\s*(?::\s*public\s+(\w+))?\s*\{", text):
        name, guid_parts, base = m.group(1), m.group(2).split(","), m.group(3)
        end = match_brace(text, m.end() - 1)
        body = text[m.end():end - 1]
        t = re.search(r"\(\s*(\w+_Function_Table)\s*\*\s*\)\s*m_pFunction", body) or \
            re.search(r"\b(\w+_Function_Table)\s*\*\s*m_pFunction\s*;", body)
        interfaces[name] = {"iid": guid_from_parts(guid_parts), "base": base, "table": t.group(1) if t else None}
    return tables, interfaces


def parse_pc(text):
    tables = {}
    for m in re.finditer(r"\btypedef\s+struct\s+(\w+)Vtbl\s*\{", text):
        end = match_brace(text, m.end() - 1)
        tables[m.group(1)] = parse_table_body(text[m.end():end - 1])
    guids = {}
    for m in re.finditer(r"DEFINE_GUID\(\s*IID_(\w+)\s*,([^)]*)\)", text):
        parts = [x.strip().replace("0x", "") for x in m.group(2).split(",")]
        guids[m.group(1)] = guid_from_parts(parts)
    bases = {}
    for m in re.finditer(r'MIDL_INTERFACE\("[^"]+"\)\s*(\w+)\s*:\s*public\s+(\w+)', text):
        bases[m.group(1)] = m.group(2)
    return tables, guids, bases


def flatten(tables, table, owner_of_table, seen=None):
    seen = seen or set()
    if table in seen:
        raise ValueError("recursive function table " + table)
    seen.add(table)
    out = []
    for kind, val in tables[table]:
        if kind == "embed":
            out.extend(flatten(tables, val, owner_of_table, seen))
        else:
            out.append(dict(val, declared_in=owner_of_table.get(table, table)))
    return out


def build(xbox_text, pc_text=None):
    tables, ifaces = parse_xbox(strip_comments(xbox_text))
    owner_of_table = {}
    for name, info in ifaces.items():
        if info["table"] and info["table"] not in owner_of_table:
            # A table cast by several interfaces belongs to the first (outermost) declarer.
            owner_of_table[info["table"]] = name

    def resolve_table(name):
        seen = set()
        while name and name in ifaces and name not in seen:
            seen.add(name)
            if ifaces[name]["table"]:
                return ifaces[name]["table"]
            name = ifaces[name]["base"]
        return None

    pc_methods = {}
    if pc_text:
        pc_tables, pc_guids, pc_bases = parse_pc(strip_comments(pc_text))
        for name, members in pc_tables.items():
            pc_methods[name] = [v["name"] for k, v in members if k == "method"]

    out = {}
    for name in sorted(ifaces):
        info = ifaces[name]
        table = resolve_table(name)
        if table is None or table not in tables:
            continue
        methods = flatten(tables, table, owner_of_table)
        pc_list = pc_methods.get(name)
        rows = []
        for slot, meth in enumerate(methods):
            row = {"slot": slot, "offset": slot * SLOT_BYTES, "name": meth["name"], "declared_in": meth["declared_in"]}
            if meth["declared_in"] == name:
                # Inherited rows refer to the declaring interface for the signature, which keeps the table small.
                row["return"] = meth["return"]
                row["params"] = meth["params"]
            if pc_list is not None:
                row["pc_slot"] = pc_list.index(meth["name"]) if meth["name"] in pc_list else None
                row["xbox_only"] = meth["name"] not in pc_list
            else:
                row["xbox_only"] = bool(re.search(r"[a-z0-9]X$", meth["name"]))
            rows.append(row)
        out[name] = {"iid": info["iid"], "base": info["base"], "function_table": table,
                     "table_embeds_base": bool(tables[table]) and tables[table][0] == ("embed", resolve_table(info["base"])),
                     "has_pc_counterpart": pc_list is not None, "methods": rows}
    return out


def validate(ifaces):
    """Known-good slots (PC d3d12.h and the d3d12_xs inline wrappers agree on these) plus prefix consistency."""
    expect = [
        ("IGraphicsUnknown", "QueryInterface", 0), ("IGraphicsUnknown", "AddRef", 1),
        ("IGraphicsUnknown", "Release", 2), ("ID3D12Object", "SetName", 6),
        ("ID3D12Device", "GetNodeCount", 7), ("ID3D12Device", "CreateCommandQueue", 8),
        ("ID3D12Device", "CreateCommandAllocator", 9), ("ID3D12Device", "CreateComputePipelineState", 11),
        ("ID3D12Device", "CreateCommandList", 12), ("ID3D12Device", "CreateDescriptorHeap", 14),
        ("ID3D12Device", "CreateRootSignature", 16), ("ID3D12CommandQueue", "ExecuteCommandLists", 10),
        # Xbox inserts InsertGpuMarker/InsertTimingMarker before Signal (PC slot 14).
        ("ID3D12CommandQueue", "Signal", 16), ("ID3D12Fence", "GetCompletedValue", 8),
        ("ID3D12GraphicsCommandList", "Close", 9), ("ID3D12GraphicsCommandList", "Dispatch", 14),
    ]
    errors = []
    for iface, meth, slot in expect:
        rows = {r["name"]: r["slot"] for r in ifaces.get(iface, {}).get("methods", [])}
        if rows.get(meth) != slot:
            errors.append("%s::%s expected slot %d, got %r" % (iface, meth, slot, rows.get(meth)))
    for name, info in ifaces.items():
        base = info["base"]
        # Some debug-layer tables (ID3D12Debug1, DRED, ...) do not embed their declared base's table.
        if base and base in ifaces and info["table_embeds_base"]:
            mine = [r["name"] for r in info["methods"]]
            theirs = [r["name"] for r in ifaces[base]["methods"]]
            if mine[:len(theirs)] != theirs:
                errors.append("%s does not extend %s's table as a prefix" % (name, base))
    return errors


def dump_json(doc):
    """Indented structure with one method row per line, so diffs of the committed table stay readable."""
    out = ['{', ' "source": %s,' % json.dumps(doc["source"]), ' "interfaces": {']
    names = list(doc["interfaces"])
    for i, name in enumerate(names):
        info = doc["interfaces"][name]
        out.append('  %s: {' % json.dumps(name))
        for k, v in info.items():
            if k != "methods":
                out.append('   %s: %s,' % (json.dumps(k), json.dumps(v)))
        out.append('   "methods": [')
        rows = info["methods"]
        for j, r in enumerate(rows):
            out.append('    %s%s' % (json.dumps(r), "," if j + 1 < len(rows) else ""))
        out.append('   ]')
        out.append('  }%s' % ("," if i + 1 < len(names) else ""))
    out.append(' }')
    out.append('}')
    return "\n".join(out) + "\n"


def cmd_scan(args):
    header = args.header or os.environ.get("AME_D3D12X_HEADER")
    pc = args.pc_header or os.environ.get("AME_D3D12_PC_HEADER")
    if not header:
        sys.exit("no header: pass --header or set AME_D3D12X_HEADER")
    with open(header, "rb") as f:
        raw = f.read()
    pc_text = None
    if pc:
        with open(pc, encoding="utf-8", errors="replace") as f:
            pc_text = f.read()
    ifaces = build(raw.decode("utf-8", errors="replace"), pc_text)
    errors = validate(ifaces)
    if errors:
        sys.exit("slot validation failed:\n  " + "\n  ".join(errors))
    doc = {
        "source": {"header": os.path.basename(header), "sha256": hashlib.sha256(raw).hexdigest(),
                   "pc_header": os.path.basename(pc) if pc else None, "slot_bytes": SLOT_BYTES},
        "interfaces": ifaces,
    }
    text = dump_json(doc)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("%d interfaces, %d slots -> %s" % (len(ifaces), sum(len(i["methods"]) for i in ifaces.values()), args.out))


def emit_cpp(doc):
    ifaces = doc["interfaces"]
    lines = [
        "#pragma once",
        "",
        "// Generated by tools/d3d12x/gen_vtables.py from %s; do not edit." % doc["source"]["header"],
        "",
        "#include <cstdint>",
        "",
        "namespace ame::xbox::d3d12::slots",
        "{",
    ]
    order, done = [], set()

    def visit(n):
        if n in done or n not in ifaces:
            return
        b = ifaces[n]["base"]
        if b:
            visit(b)
        done.add(n)
        order.append(n)

    for n in sorted(ifaces):
        visit(n)
    for n in order:
        info = ifaces[n]
        # A table that does not embed its declared base's table must not inherit the base's slot numbers.
        base = info["base"] if info["base"] in ifaces and info["table_embeds_base"] else None
        own = [r for r in info["methods"] if base is None or r["declared_in"] == n]
        first = own[0]["slot"] if own else len(info["methods"])
        if [r["slot"] for r in own] != list(range(first, first + len(own))):
            raise ValueError("%s: declared slots are not contiguous" % n)
        g = info["iid"].replace("-", "")
        raw = bytes.fromhex(g)
        iid = raw[3::-1] + raw[5:3:-1] + raw[7:5:-1] + raw[8:]  # GUID in memory: data1..3 little-endian
        lines.append("    struct %s%s" % (n, (" : " + base) if base else ""))
        lines.append("    {")
        lines.append("        using Base = %s;" % (base or "void"))
        lines.append('        static constexpr const char* kName = "%s";' % n)
        lines.append("        static constexpr uint8_t kIid[16] = {%s};" % ", ".join("0x%02X" % b for b in iid))
        seen = set()
        for r in own:
            # Some debug-layer tables repeat a method name; the first slot keeps the constant.
            if r["name"] not in seen:
                seen.add(r["name"])
                lines.append("        static constexpr uint32_t %s = %d;" % (r["name"], r["slot"]))
        lines.append("        static constexpr uint32_t kFirstSlot = %d;" % first)
        lines.append("        static constexpr uint32_t kSlotCount = %d;" % len(info["methods"]))
        if own:
            lines.append("        static constexpr const char* kNames[] = {%s};" %
                         ", ".join('"%s"' % r["name"] for r in own))
        lines.append("    };")
    lines.append("} // namespace ame::xbox::d3d12::slots")
    return "\n".join(lines) + "\n"


def cmd_emit_cpp(args):
    with open(args.json, encoding="utf-8") as f:
        doc = json.load(f)
    text = emit_cpp(doc)
    if args.check:
        with open(args.check, encoding="utf-8") as f:
            if f.read() != text:
                sys.exit("%s is stale; rerun: gen_vtables.py emit-cpp --json %s --out %s" % (args.check, args.json,
                                                                                         args.check))
        return
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", help="parse headers into the JSON slot table")
    s.add_argument("--header", help="Xbox d3d12_xs.h (or AME_D3D12X_HEADER)")
    s.add_argument("--pc-header", help="PC d3d12.h with C Vtbl structs (or AME_D3D12_PC_HEADER)")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_scan)
    e = sub.add_parser("emit-cpp", help="emit the C++ slot header from the JSON slot table")
    e.add_argument("--json", required=True)
    g = e.add_mutually_exclusive_group(required=True)
    g.add_argument("--out")
    g.add_argument("--check", help="fail if this file differs from what would be generated")
    e.set_defaults(fn=cmd_emit_cpp)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
