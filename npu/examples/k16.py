"""Run a single tile using only Python's standard library and the C++ model."""
from pathlib import Path
from struct import Struct

from npu.isa import assemble, encode, require
from npu.machine import verify
from npu.runtime import Device


def run():
    program = assemble(Path(__file__).with_suffix(".s").read_text())
    programs = [program] + [[encode("EXIT")] for _ in range(15)]
    stats = verify(programs, 3, readable={0, 1}, writable={2}, outputs={2})

    # Two FP16 inputs in Shared blocks 0 and 1. Overwrite every byte of block 2.
    tile = Struct("<256e")
    a = tile.pack(*(i + 1 for i in range(16) for k in range(16)))
    b = tile.pack(*(j + 1 for k in range(16) for j in range(16)))
    image = bytearray(a + b + b"\xa5" * tile.size)
    Device().launch(programs, image, "fp16")

    # A[i,k] * B[k,j] is constant along K. The loop uses the same pair twice.
    c = [32 * (i + 1) * (j + 1) for i in range(16) for j in range(16)]
    require(image == a + b + tile.pack(*c), "unexpected result or overwritten input")
    print(f"PASS  core 0: {stats['cores'][0]['ops']['MMA']} MMA, "
          f"256 outputs checked, C[0,0]={c[0]}, C[15,15]={c[-1]}")


if __name__ == "__main__":
    run()
