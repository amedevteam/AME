#!/usr/bin/env python3
"""Converts a fixed-width X11 PCF font into the bitmap the d3d12_xs present overlay embeds.

  pcf_to_bitmap.py            rewrite src/xbox/d3d12/overlay_font.bin
  pcf_to_bitmap.py --check    exit 1 if the output is stale

Output layout (all bytes):
  0..3   "AMEF"
  4      cell width in pixels (at most 8)
  5      cell height in pixels
  6      first character code
  7      character count
  8..    count x height rows, one byte per row, most significant bit = leftmost pixel
Characters the font lacks are blank cells. Glyphs are placed in the cell by their bearings and the font ascent.
"""

import argparse
import os
import struct
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

PCF_ACCELERATORS = 1 << 1
PCF_METRICS = 1 << 2
PCF_BITMAPS = 1 << 3
PCF_BDF_ENCODINGS = 1 << 5
PCF_BDF_ACCELERATORS = 1 << 8

PCF_GLYPH_PAD_MASK = 3
PCF_BYTE_MASK = 1 << 2
PCF_BIT_MASK = 1 << 3
PCF_SCAN_UNIT_MASK = 3 << 4
PCF_COMPRESSED_METRICS = 1 << 8

FIRST_CHAR = 0x20
CHAR_COUNT = 0x7F - FIRST_CHAR


class table:
    def __init__(self, data, offset):
        (self.format,) = struct.unpack_from("<I", data, offset)
        self.data = data
        self.pos = offset + 4
        self.endian = ">" if self.format & PCF_BYTE_MASK else "<"

    def read(self, fmt):
        values = struct.unpack_from(self.endian + fmt, self.data, self.pos)
        self.pos += struct.calcsize(self.endian + fmt)
        return values if len(values) > 1 else values[0]


def parse_pcf(data):
    if data[:4] != b"\x01fcp":
        raise ValueError("not a PCF font")
    (count,) = struct.unpack_from("<I", data, 4)
    toc = {}
    for i in range(count):
        kind, _fmt, _size, offset = struct.unpack_from("<IIII", data, 8 + 16 * i)
        toc[kind] = offset

    t = table(data, toc.get(PCF_BDF_ACCELERATORS, toc[PCF_ACCELERATORS]))
    t.pos += 8  # noOverlap .. padding
    ascent, descent = t.read("ii")

    t = table(data, toc[PCF_METRICS])
    metrics = []
    if t.format & PCF_COMPRESSED_METRICS:
        for _ in range(t.read("H")):
            lsb, rsb, width, asc, desc = (b - 0x80 for b in t.read("5B"))
            metrics.append((lsb, rsb, width, asc, desc))
    else:
        for _ in range(t.read("I")):
            lsb, rsb, width, asc, desc, _attr = t.read("hhhhhH")
            metrics.append((lsb, rsb, width, asc, desc))

    t = table(data, toc[PCF_BITMAPS])
    if not t.format & PCF_BIT_MASK:
        raise ValueError("LSB-first bitmaps are not supported")
    if t.format & PCF_SCAN_UNIT_MASK and not t.format & PCF_BYTE_MASK:
        raise ValueError("little-endian scan units wider than a byte are not supported")
    glyphs = t.read("I")
    offsets = [t.read("I") for _ in range(glyphs)]
    t.pos += 16  # bitmapSizes[4]
    bitmap_base = t.pos
    pad = 1 << (t.format & PCF_GLYPH_PAD_MASK)

    t = table(data, toc[PCF_BDF_ENCODINGS])
    min2, max2, min1, max1, _default = t.read("hhhhh")
    cols = max2 - min2 + 1
    indices = [t.read("H") for _ in range(cols * (max1 - min1 + 1))]

    def glyph_index(code):
        b1, b2 = code >> 8, code & 0xFF
        if not (min1 <= b1 <= max1 and min2 <= b2 <= max2):
            return None
        i = indices[(b1 - min1) * cols + (b2 - min2)]
        return None if i == 0xFFFF else i

    def rows(index):
        lsb, rsb, _width, asc, desc = metrics[index]
        w = rsb - lsb
        stride = (w + pad * 8 - 1) // (pad * 8) * pad
        base = bitmap_base + offsets[index]
        out = []
        for y in range(asc + desc):
            row = data[base + y * stride : base + (y + 1) * stride]
            bits = int.from_bytes(row, "big")
            out.append([(bits >> (stride * 8 - 1 - x)) & 1 for x in range(w)])
        return lsb, asc, out

    return ascent, descent, metrics, glyph_index, rows


def convert(data):
    ascent, descent, metrics, glyph_index, rows = parse_pcf(data)
    height = ascent + descent
    widths = {metrics[i][2] for c in range(FIRST_CHAR, FIRST_CHAR + CHAR_COUNT) if (i := glyph_index(c)) is not None}
    if len(widths) != 1 or not 0 < next(iter(widths)) <= 8:
        raise ValueError(f"expected one advance width of at most 8 pixels, got {sorted(widths)}")
    width = widths.pop()
    out = bytearray(b"AMEF" + bytes([width, height, FIRST_CHAR, CHAR_COUNT]))
    for c in range(FIRST_CHAR, FIRST_CHAR + CHAR_COUNT):
        cell = [0] * height
        i = glyph_index(c)
        if i is not None:
            lsb, asc, glyph = rows(i)
            for gy, row in enumerate(glyph):
                y = ascent - asc + gy
                for gx, bit in enumerate(row):
                    x = lsb + gx
                    if bit and 0 <= y < height and 0 <= x < width:
                        cell[y] |= 0x80 >> x
        out += bytes(cell)
    return bytes(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pcf", default=os.path.join(ROOT, "third_party", "terminus", "ter-powerline-x12n.pcf"))
    ap.add_argument("--out", default=os.path.join(ROOT, "src", "xbox", "d3d12", "overlay_font.bin"))
    ap.add_argument("--check", action="store_true", help="fail if --out differs from the converted font")
    args = ap.parse_args()
    with open(args.pcf, "rb") as f:
        result = convert(f.read())
    if args.check:
        try:
            with open(args.out, "rb") as f:
                current = f.read()
        except FileNotFoundError:
            current = None
        if current != result:
            print(f"{args.out} is stale; run tools/fonts/pcf_to_bitmap.py", file=sys.stderr)
            return 1
        return 0
    with open(args.out, "wb") as f:
        f.write(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
