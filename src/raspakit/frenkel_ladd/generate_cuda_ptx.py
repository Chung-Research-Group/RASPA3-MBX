#!/usr/bin/env python3
"""Regenerate frenkel_ladd_cuda_ptx.cpp from frenkel_ladd_kernels.cu.

The Frenkel-Ladd CUDA backend loads PTX through the CUDA driver API at run time, so RASPA3 builds without a CUDA
toolkit. The PTX is embedded as a byte array; this script is the only supported way to produce it.

Usage:
    python3 generate_cuda_ptx.py [--nvcc /path/to/nvcc] [--ptx existing.ptx]

With --ptx an already compiled PTX file is embedded (e.g. compiled in a CUDA container); otherwise nvcc is run with
the flags below. compute_70 PTX is JIT-compiled by the driver for any GPU of compute capability >= 7.0.

The generated file records the SHA-256 of the kernel source, and a unit test compares it with the source in the
tree, so that a PTX older than the source is found in a build without CUDA. The hash is taken with LF line endings:
a Windows checkout with CRLF and a Linux checkout then give the same value.
"""

import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "frenkel_ladd_kernels.cu"
OUTPUT = HERE / "frenkel_ladd_cuda_ptx.cpp"
NVCC_FLAGS = ["-ptx", "-arch=compute_70", "-O3", "--fmad=false"]


def compile_ptx(nvcc: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "frenkel_ladd_kernels.ptx"
        subprocess.run([nvcc, *NVCC_FLAGS, str(SOURCE), "-o", str(out)], check=True)
        return out.read_bytes()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--ptx", type=Path, default=None)
    args = parser.parse_args()

    ptx = args.ptx.read_bytes() if args.ptx is not None else compile_ptx(args.nvcc)
    source_sha = hashlib.sha256(SOURCE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    blob = ptx + b"\x00"

    lines = [
        "// GENERATED FILE - do not edit. Regenerate with generate_cuda_ptx.py from frenkel_ladd_kernels.cu.",
        f"// nvcc flags: {' '.join(NVCC_FLAGS)}",
        f"// frenkel_ladd_kernels.cu sha256: {source_sha}",
        'extern "C" const char* raspa_get_frenkel_ladd_cuda_ptx() noexcept;',
        'extern "C" const char* raspa_get_frenkel_ladd_cuda_ptx() noexcept',
        "{",
        "  static constexpr unsigned char kPtxBytes[] = {",
    ]
    for i in range(0, len(blob), 16):
        chunk = ", ".join(f"0x{b:02x}" for b in blob[i : i + 16])
        lines.append(f"      {chunk}{',' if i + 16 < len(blob) else ''}")
    lines += ["  };", "  return reinterpret_cast<const char*>(kPtxBytes);", "}", ""]
    OUTPUT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT} ({len(ptx)} bytes of PTX, source sha256 {source_sha[:16]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
