#!/usr/bin/env python3
"""Compiles the GLSL compute shaders d3d12_xs and the tests embed into the SPIR-V files next to them.

  compile_spirv.py            rewrite every listed <name>.spv from its <name>.comp
  compile_spirv.py --check    exit 1 if an output is stale, 77 (skip) without glslangValidator

The .spv files are checked in so builds need no shader compiler; the check compares against a fresh compile, so
a different glslang release may report them stale even when the source did not change.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SHADERS = [
    os.path.join(ROOT, "src", "xbox", "d3d12", name)
    for name in (
        "detile.comp", "indirect_expand.comp", "native_as.comp", "present_color.comp", "query_sum.comp",
        "rgb9e5_convert.comp", "texture_blit.comp"
    )
] + [os.path.join(ROOT, "tests", name) for name in ("native_rt_trace.comp", "vk_ray_query.comp")]


def compile_one(glslang, source):
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out.spv")
        subprocess.run([glslang, "-V", "--target-env", "vulkan1.3", "-o", out, source], check=True,
                       stdout=subprocess.DEVNULL)
        with open(out, "rb") as f:
            return f.read()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="fail if a .spv differs from a fresh compile")
    args = ap.parse_args()
    glslang = shutil.which("glslangValidator")
    if not glslang:
        print("glslangValidator not found", file=sys.stderr)
        return 77 if args.check else 1
    stale = 0
    for source in SHADERS:
        spv = os.path.splitext(source)[0] + ".spv"
        result = compile_one(glslang, source)
        if args.check:
            try:
                with open(spv, "rb") as f:
                    current = f.read()
            except FileNotFoundError:
                current = None
            if current != result:
                print(f"{spv} is stale; run tools/shaders/compile_spirv.py", file=sys.stderr)
                stale = 1
            continue
        with open(spv, "wb") as f:
            f.write(result)
    return stale


if __name__ == "__main__":
    sys.exit(main())
