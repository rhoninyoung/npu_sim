"""ROM boundary tests independent of AOT admission and its default image size."""
import argparse
from pathlib import Path
import struct
import subprocess

from ..isa import emit_programs, encode, pack, require
from ..runtime import Device
from .timing import predict


def rejected(exe, path, rom, original, dt, model):
    data = bytearray(original)
    for operation in (lambda: predict(rom, len(data)//512),
                      lambda: model.launch(rom, data, dt)):
        try:
            operation()
        except ValueError:
            continue
        raise AssertionError("invalid ROM or image accepted")
    require(data == original, "rejection modified Shared")
    result = subprocess.check_output([exe, path/"program", path/"input.bin",
                                      path, dt, "-1"], text=True)
    require(result.strip() == "reject", "RTL rejection")


def images(root, exe, model=None):
    model = model or Device()
    # A and B contain only ones. Every valid output lane must equal
    # exactly 16, independently of packing, C-Model and simulator code.
    rom = [[encode("MMA.PANEL", 64, 64, 16), encode("EXIT")] for _ in range(16)]
    count = 0
    for dt in ("fp16", "bf16"):
        def scalar(value):
            return struct.pack("<e", value) if dt == "fp16" else struct.pack("<f", value)[2:]
        for blocks in (23, 24, 25, 8192, 8193, 65536):
            path = root/f"{dt}-{blocks}"
            emit_programs(rom, path/"program")
            data = scalar(1)*2048 + bytes(range(256))*(2*(blocks-8))
            (path/"input.bin").write_bytes(data)
            if blocks < 24:
                rejected(exe, path, rom, data, dt, model)
            else:
                expected = data[:4096] + scalar(16)*4096 + data[12288:]
                require(model.launch(rom, bytearray(data), dt) == expected, "C-Model image")
                ticks = subprocess.check_output([exe, path/"program", path/"input.bin",
                                                 path, dt, "0"], text=True)
                require(int(ticks) == predict(rom, blocks)[0]["cycles"], "completion")
                require((path/"result.bin").read_bytes() == expected, f"{path} RTL image")
            count += 1
    return count


def malformed(root, exe, model=None):
    model = model or Device()
    # Bypass assembler admission. In particular, the last core must be
    # unable to hide a WAIT in place of EXIT until after publication.
    head, tail = encode("MMA.PANEL", 64, 64, 16), encode("EXIT")
    data = bytes(24*512)
    count = 0
    for core in range(16):
        for replacement in ([head], [head, tail, tail], [tail, tail],
                            [head, encode("WAIT", 0)], [head, tail | 1],
                            [head | (1 << 48), tail]):
            rom = [[head, tail] for _ in range(16)]
            rom[core] = replacement
            path = root/str(count)
            (path/"program").mkdir(parents=True)
            for z, program in enumerate(rom):
                (path/f"program/c{z:02d}.bin").write_bytes(pack(program))
            (path/"input.bin").write_bytes(data)
            rejected(exe, path, rom, data, "fp16", model)
            count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("exe", type=Path)
    args = parser.parse_args()
    print("PASS images", images(args.out, args.exe))
    print("PASS malformed", malformed(args.out/"malformed", args.exe))
