"""Change one design choice per row and replay the same NPU v0.2 instructions."""
import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from npu import isa, machine
from npu.isa import require
from npu.sim.replay import DEFAULT_BINARY, Profile, estimate, replay, wire

DESIGNS = {
    "base": {},
    "stripe8": {"placement": "stripe8"},
    "stripe12": {"placement": "stripe12"},
    "df32": {"df_width": 32},
    "local128": {"local_width": 128},
    "tdma16": {"tdma_interval": 16},
    "local64": {"local_width": 64},
    "vlm2": {"vlm_words": 2},
    "vlm1": {"vlm_words": 1},
    "vp64": {"vp_lanes": 64},
    "sfu32": {"sfu_lanes": 32},
    "pause": {},
}
FIELDS = ("case,cycles,delta_cycles,proxy_cycles,proxy_minus_replay,critical_core,"
          "critical_wait,wait_cycles,rounds,transactions,bytes,byte_hops,df_flit_hops")
PATTERNS = ("linear", "stride8", "xor_collision")


def blocks(core, pattern):
    # Adding 128 blocks leaves the two XOR fields unchanged.
    index = {"linear": core, "stride8": 8*core,
             "xor_collision": 9*(core % 8)+64*(core//8)}[pattern]
    return [index+128*phase for phase in range(5)]


def synthetic(pattern):
    """Four K16 products with one repeated pair followed by a masked softmax."""
    programs = []
    for core in range(16):
        a, b, c, d, out = blocks(core, pattern)
        programs.append(isa.assemble(f"""
            TDMA_LD 0,0,{a}
            TDMA_LD 1,1,{b}
            TDMA_LD 2,2,{c}
            TDMA_LD 3,3,{d}
            WAIT 0
            LDS 0,0
            WAIT 1
            LDS 1,1
            MMA.Z 0,0,1
            WAIT 2
            LDS 2,2
            WAIT 3
            LDS 3,3
            MMA 0,2,3
            LOOP 2,1
            MMA 0,0,1
            ACC2V 4,0
            VRMAX 5,4,13
            VSUB 4,4,5
            VEXP 4,4
            VZERO_TAIL 4,4,13
            VRSUM 5,4,13
            VRCP 5,5
            VMUL 4,4,5
            VST 4,4
            TDMA_ST 0,4,{out}
            WAIT 0
            EXIT
        """))
    return programs


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def narrow(x, dtype):
    if dtype == "fp16":
        return struct.pack("<e", x)
    bits = isa.fbits(x)
    return struct.pack("<H", (bits + 32767 + ((bits >> 16) & 1)) >> 16)


def images(pattern, dtype):
    # A is constant along k. B is constant down its rows. All products and all
    # 64 partial sums are exactly representable. The logits at row m are
    # (m+1)*n/16. The last three columns do not participate in normalization.
    memory = bytearray(640*512)
    a = b"".join(narrow((i//16+1)/1024, dtype) for i in range(256))
    b = b"".join(narrow(i % 16, dtype) for i in range(256))
    expected = bytearray()
    for m in range(16):
        numerators = [f32(math.exp((m+1)*(n-12)/16)) for n in range(13)]
        total = 0.0
        for value in numerators:
            total = f32(total+value)
        for value in numerators + [0.0]*3:
            expected.extend(narrow(f32(value*f32(1/total)), dtype))
    for core in range(16):
        for block, data in zip(blocks(core, pattern), (a, b, a, b)):
            memory[block*512:(block+1)*512] = data
    output = memory.copy()
    for core in range(16):
        dst = blocks(core, pattern)[-1]
        output[dst*512:(dst+1)*512] = expected
    return memory, output


def functional(program, out, cmodel, pattern):
    traces = []
    for dtype in ("fp16", "bf16"):
        data, expected = images(pattern, dtype)
        path = out / f"{dtype}.bin"
        path.write_bytes(data)
        dest = out / dtype
        subprocess.run([Path(cmodel).resolve(), dtype, program, path, dest], check=True, timeout=30)
        require((dest/"shared.bin").read_bytes() == expected, f"{dtype} output mismatch")
        traces.append(dest/"trace.csv")
    return traces


def sweep(out, mesh_binary=DEFAULT_BINARY, program=None, pattern="stride8", cmodel=None):
    require(program is None or cmodel is None, "CModel images available for synthetic runs only")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    custom = program is not None
    if not custom:
        program = out / "program"
        isa.emit_programs(synthetic(pattern), program)
    programs = isa.load_programs(program)
    shared = 65536 if custom else 640
    machine.verify(programs, shared)
    traces = functional(program, out, cmodel, pattern) if cmodel else []
    rows = []
    for case, changes in DESIGNS.items():
        profile = Profile(**changes)
        info = replay(program, out/case, mesh_binary, profile, pause=case == "pause",
                      shared_blocks=shared, compare_trace=traces)
        if case == "base":
            base = info
        for key in ("trace_sha256", "program_sha256", "bytes", "transactions", "dynamic"):
            require(info[key] == base[key], f"{case} changes {key}")
        t = info["cycles"]
        critical = info["per_core"][info["critical_core"]]
        # An injected pause is a forced disturbance outside the search proxy.
        proxy = estimate(programs, profile)["cycles"] if case != "pause" else None
        rows.append((case, t, t-base["cycles"], proxy, None if proxy is None else proxy-t,
                     info["critical_core"], critical["stalls"].get("WAIT", 0),
                     info["wait_cycles"], info["rounds"], info["transactions"], info["bytes"],
                     info["byte_hops"], info["df_flit_hops"]))
    wire.write_csv(out/"results.csv", FIELDS, rows)
    result = dict(status=base["status"], measurement="UNMEASURED", rtl_correlation="NOT_RUN",
                  abi=isa.ABI, pattern="custom" if custom else pattern,
                  trace_sha256=base["trace_sha256"], shared_blocks=shared, cases=len(rows),
                  synthetic_fp16_bf16="PASS" if cmodel else "NOT_RUN",
                  base_cycles=base["cycles"], transactions=base["transactions"],
                  changes={**DESIGNS, "pause": {"pause": True}},
                  replay_min=min(rows[:-1], key=lambda r: r[1])[0],
                  proxy_min=min(rows[:-1], key=lambda r: r[3])[0],
                  scope="single launch, one change per row, fixed instructions, no PPA")
    isa.write_json(out/"summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--program", type=Path, help="use existing c00..c15.bin")
    parser.add_argument("--mesh-binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--cmodel", type=Path, help="also check both synthetic data types")
    parser.add_argument("--pattern", choices=PATTERNS, default="stride8")
    args = parser.parse_args()
    print(json.dumps(sweep(**vars(args))))
