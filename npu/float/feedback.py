#!/usr/bin/env python3
"""Drive a synthetic 128-cubed GEMM through one pipelined FP16 TensorCore."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

if __package__:
    from .check import ROOT, TILE, PKG, SRC, STAGES, fp32, tile_check
else:
    from check import ROOT, TILE, PKG, SRC, STAGES, fp32, tile_check


if not __package__:
    import sys
    sys.path.insert(0, str(ROOT))
from npu.fixtures import square128, SEED


def batches():
    a, w, c = square128()
    golden = [struct.unpack("<128H",struct.pack("<128e",*row)) for row in c]
    for row in range(0, 128, 16):
        for col in range(0, 128, 16):
            acc = [0]*256
            for start in range(0, 128, 16):
                left = [fp32(a[m][k]) for m in range(row,row+16) for k in range(start,start+16)]
                right = [fp32(w[n][k]) for k in range(start,start+16) for n in range(col,col+16)]
                for idx in range(256):
                    m, n = row+idx//16, col+idx%16
                    acc[idx] += sum(a[m][k]*w[n][k] for k in range(start,start+16))
                # Every partial dot fits exactly in both FP32 and FP16 (<= 1152).
                store = list(struct.unpack("<256H",struct.pack("<256e",*acc)))
                if start == 112:
                    expected = [golden[m][n] for m in range(row,row+16) for n in range(col,col+16)]
                    if store != expected:
                        raise ValueError(f"golden disagreement at [{row}, {col}]")
                    store = expected
                # Testbench uses its own feedback wire instead of this poisoned seed.
                yield 0, int(start == 0), left, right, [0x7fc00000]*256, list(map(fp32,acc)), store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    summary = out / "summary.json"
    summary.write_text('{"status":"RUNNING"}\n')
    # Interleave 64 different output tiles. At t+121 the exact FP32 tail is
    # the seed of the next panel of that same tile (standalone datapath).
    grouped = list(batches())
    data = [grouped[8*slot+k] if slot<64 else None
            for k in range(8) for slot in range(STAGES)]
    if sum(t is not None for t in data) != 512:
        raise ValueError("incomplete problem")
    stats = tile_check(out / "square128", data, stress=False, feedback=True)
    report = {
        "status":"PASS", "source":"synthetic", "seed":SEED,
        "scope":"Synthetic inputs and integer dot products on standalone NPU FP16 tile only",
        "mnk":[128,128,128], "matrix":"A @ W.T", "dtype":"fp16",
        "fp32_accumulation":f"out_acc looped back to in_acc {STAGES} edges later",
        "checked_final_fp16_codes":128*128, "fma_operations":128**3, "rtl":stats,
        "source_sha256":{f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                         for f in [TILE,PKG,SRC/"tile_tb.sv",SRC/"check.py",Path(__file__)]},
    }
    summary.write_text(json.dumps(report, indent=2)+"\n")
    print(summary.read_text())


if __name__ == "__main__":
    main()
