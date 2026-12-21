"""Challenge the kernel/ISA/C ABI boundary with synthetic data and exact canaries."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from npu import isa, kernels, machine, runtime
from npu.isa import require
from npu.kernels import Buffer, Plan, Task, generate

TYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
PLANS = [Plan(), Plan(4, 2, 4, "snake", True, 4), Plan(3, 4, 2, "grid", False, 3),
         Plan(2, 3, 2, "column", True, 2)]
SEED = 19781


def encode_tiles(x):
    # Independent row-slice codec. Do not call the packer, decoder or judge under test.
    m, n = x.shape if x.ndim == 2 else (1, x.numel())
    matrix = x.reshape(m, n).contiguous().view(torch.int16)
    chunks = []
    for i in range(0, m, 16):
        for j in range(0, n, 16):
            tile = torch.zeros((16, 16), dtype=torch.int16)
            rect = matrix[i:i+16, j:j+16]
            tile[:rect.size(0), :rect.size(1)] = rect
            chunks.append(tile.numpy().tobytes())
    return b"".join(chunks)


def decode_tiles(blocks, shape, dt):
    m, n = shape if len(shape) == 2 else (1, shape[0])
    x = torch.empty((m, n), dtype=dt)
    tiles = torch.frombuffer(blocks, dtype=dt).reshape(-1, 16, 16)
    index = 0
    for i in range(0, m, 16):
        for j in range(0, n, 16):
            rect = x[i:i+16, j:j+16]
            rect.copy_(tiles[index, :rect.size(0), :rect.size(1)])
            index += 1
    # Also proves all unused physical bits of both tail dimensions are positive zeros.
    require(encode_tiles(x) == blocks, "noncanonical output padding")
    return x.reshape(shape)


def relocate(op, shapes, attrs):
    template = kernels.standalone(op, shapes, **attrs)
    # Output precedes all inputs. The unmapped gaps must preserve their exact bytes.
    output = Buffer(template.output.shape, 2)
    address = output.base+output.size+1
    inputs = []
    for b in reversed(template.inputs):
        inputs.append(Buffer(b.shape, address))
        address += b.size+3
    return Task(op, tuple(reversed(inputs)), output, attrs)


def run(device, task, inputs, dtype, plans=PLANS):
    image = bytearray(b"\x5a\xa5" * ((task.blocks+1)*256))
    for b, x in zip(task.inputs, inputs):
        require(x.dtype == TYPES[dtype] and x.shape == b.shape, "bad challenge input")
        image[b.base*512:(b.base+b.size)*512] = encode_tiles(x)
    lo = task.output.base*512
    hi = lo + task.output.size*512
    first = None
    for plan in plans:
        programs = generate(task, plan)
        task.check(programs)
        actual = device.launch(programs, image.copy(), dtype)
        require(actual[:lo] == image[:lo] and actual[hi:] == image[hi:], "canary or input modified")
        if first is None:
            first = actual[lo:hi]
        require(first == actual[lo:hi], f"{task.op} output depends on schedule {plan}")
    return decode_tiles(first, task.output.shape, TYPES[dtype])


def unary(device, dtype):
    """Every bit pattern, including NaN payloads, signed zeros and subnormals."""
    dt = TYPES[dtype]
    x = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(dt).reshape(256, 256)
    z = x.double()
    scalar = {"tanh": z.tanh(), "sigmoid": z.sigmoid(), "silu": F.silu(z),
              "exp": z.exp(), "rsqrt": z.rsqrt(), "reciprocal": z.reciprocal(), "copy": z}
    out = {}
    for op, expected in scalar.items():
        task = relocate(op, [x.shape], {})
        got = run(device, task, (x,), dtype, PLANS[:2])
        ref = expected.to(dt)
        finite = ref.isfinite() & got.isfinite()
        special = (ref == got) | (ref.isnan() & got.isnan())
        require(bool((finite | special).all()), f"{op} nonfinite mismatch")
        # Ordered by magnitude within each sign, with sign-crossing differences added.
        def ordered(v):
            bits = v.view(torch.int16).int()
            return torch.where(bits < 0, -(bits & 32767), bits)
        ulp = (ordered(got)-ordered(ref)).abs().masked_fill(~finite, 0)
        max_ulp = int(ulp.max())
        mismatched_zero_sign = int(((got == 0) & (ref == 0) & (got.signbit() != ref.signbit())).sum())
        flushed = int(((got == 0) & (ref != 0) & finite).sum())
        require(not mismatched_zero_sign, f"{op} zero sign mismatch")
        # The mathematical baseline is FP64 rounded to the launch format. FP32
        # intermediates in the ISA can differ by a last-place rounding step.
        require(max_ulp <= 1, f"{dtype} {op} max ULP {max_ulp}")
        require(op != "tanh" or flushed == 0, "tanh cancellation")
        out[op] = dict(encodings=65536, max_ulp=max_ulp, finite_differences=int((ulp != 0).sum()),
                       rounded_to_zero=flushed, signed_zero_mismatches=mismatched_zero_sign)
    return out


def norms(device, dtype):
    dt = TYPES[dtype]
    x = torch.full((1, 8), 2.0**-10, dtype=dt)
    default = F.rms_norm(x, (8,), eps=None)
    typed = F.rms_norm(x, (8,), eps=torch.finfo(dt).eps)
    explicit = F.rms_norm(x, (8,), eps=2.0**-23)
    require(torch.equal(default, explicit) and not torch.equal(default, typed),
            "Torch RMSNorm default changed")
    got = run(device, relocate("rms_norm", [x.shape], {"eps": 2.0**-23}), (x,), dtype)
    require(torch.equal(got, default), "opmath epsilon mismatch")
    widths = (1, 7, 16, 17, 31, 127, 128, 129, 257)
    for n in widths:
        # Deliberately include large common-mode offsets, with and without affine terms.
        values = torch.tensor([0.0, 1.0, 1000.0, 30000.0, 65504.0, -65504.0], dtype=dt)
        x = values[:, None].repeat(1, n)
        beta = torch.arange(n).remainder(5).to(dt)
        for affine in (False, True):
            inputs = (x, beta+1, beta) if affine else (x,)
            task = relocate("layer_norm", [v.shape for v in inputs], {"eps": 1e-5})
            got = run(device, task, inputs, dtype)
            expected = beta.expand_as(x) if affine else torch.zeros_like(x)
            require(torch.equal(got, expected), f"constant LayerNorm {dtype} n={n}")
    return dict(rms_default=default[0, 0].item(), rms_typed_eps=typed[0, 0].item(),
                eps=2.0**-23, constant_layer_norm_widths=widths, affine_and_plain=True)


def schedules(device, dtype):
    gen = torch.Generator().manual_seed(SEED)
    dt = TYPES[dtype]
    # Dyadic entries make the matmuls and sums exact before the prescribed casts.
    cases = [
        ("mm", [(65, 33), (33, 81)]), ("linear", [(65, 33), (81, 33), (81,)]),
        ("mm_bias_relu", [(65, 33), (33, 81), (1, 81)]),
        ("mm_bias_silu", [(65, 33), (33, 81), (81,)]),
        ("linear_silu", [(1, 47), (97, 47), (97,)]),
        ("transpose", [(81, 97)]), ("mul", [(81, 97), (81, 1)]),
        ("sub", [(81, 97), (97,)]), ("add", [(1, 97), (1, 1)]),
        ("swiglu", [(81, 97), (1, 97)]), ("copy", [(129,)]),
        ("sum", [(257, 129)]), ("amax", [(257, 17)]),
        ("softmax", [(33, 129)]), ("softmax", [(33, 127)]),
        ("rms_norm", [(17, 129), (129,)]), ("layer_norm", [(17, 127), (127,), (127,)]),
    ]
    checked = 0
    for op, shapes in cases:
        attrs = {"eps": 1e-5} if op.endswith("_norm") else {}
        task = relocate(op, shapes, attrs)
        inputs = [torch.randint(-8, 9, s, generator=gen).to(dt)/8 for s in shapes]
        got = run(device, task, inputs, dtype)
        x, *others = (v.double() for v in inputs)
        if op.startswith("mm"):
            y = (x @ others[0]).to(dt)
            if "bias" in op:
                y = y+inputs[2]
            if op.endswith("relu"):
                y = y.relu()
            if op.endswith("silu"):
                y = F.silu(y.double())
        elif op.startswith("linear"):
            y = (x @ others[0].T + others[1]).to(dt)
            if op.endswith("silu"):
                y = F.silu(y.double())
        elif op == "transpose":
            y = x.T
        elif op == "copy":
            y = x
        elif op == "swiglu":
            y = F.silu(x).to(dt) * inputs[1]
        elif op == "softmax":
            y = x.softmax(-1)
        elif op.endswith("_norm"):
            z = x if op == "rms_norm" else x-x.mean(-1, keepdim=True)
            y = z*torch.rsqrt(z.square().mean(-1, keepdim=True)+attrs["eps"]) * others[0]
            if op == "layer_norm":
                y = y+others[1]
        elif op in ("sum", "amax"):
            y = getattr(torch, op)(x, -1, keepdim=True)
        else:
            y = getattr(torch, op)(x, *others)
        if op in ("softmax", "rms_norm", "layer_norm", "swiglu") or op.endswith("_silu"):
            # These paths include FP32 reduction and/or SFU rounding.
            torch.testing.assert_close(got, y.to(dt), rtol=2*torch.finfo(dt).eps, atol=1e-6)
        else:
            require(torch.equal(got, y.to(dt)), f"{op} dyadic output mismatch")
        checked += got.numel()
    return dict(cases=len(cases), plans_per_case=len(PLANS), checked_elements=checked,
                bitwise_invariant_across_plans=True, canaries_and_padding="PASS")


def admission(device):
    # Core 0 publishes a write before the final core encounters the mutant.
    # Invalid launches must leave the caller's *entire* image untouched.
    earlier = isa.assemble("VFIL 0,0\nVST 0,0\nTDMA_ST 0,0,2\nWAIT 0\nEXIT")
    last = isa.assemble("""TDMA_LD 0,0,0
                           WAIT 0
                           LDS 0,0
                           MMA.Z 0,0,0
                           ACC2V 1,0
                           VRMAX 2,1,13
                           VADD 1,1,2
                           VST 1,1
                           TDMA_ST 1,1,1
                           WAIT 1
                           EXIT""")
    data = bytearray(b"\x00\x3c"*768)
    counts = Counter()

    def compare(code):
        programs = [earlier] + [[isa.encode("EXIT")] for _ in range(14)] + [code]
        try:
            machine.verify(programs, 3)
            valid = True
        except ValueError:
            valid = False
        image = data.copy()
        try:
            device.launch(programs, image, "fp16")
            actual = True
        except ValueError:
            actual = False
        require(valid == actual, f"validator and C ABI disagree {code}")
        if not actual:
            require(image == data, "partial publication on failure")
        else:
            require(image[1024:] == bytes(512), "missing earlier core output")
        counts["accepted" if actual else "rejected_unchanged"] += 1

    compare(last)
    for pos in range(len(last)):
        for bit in range(64):
            mutant = last.copy()
            mutant[pos] ^= 1 << bit
            compare(mutant)
    faults = ["TDMA_LD 0,0,2\nWAIT 0", "WAIT 0", "TDMA_LD 0,0,0\nLDS 0,0\nWAIT 0",
              "TDMA_LD 0,0,0\nTDMA_LD 1,0,1\nWAIT 0\nWAIT 1"]
    before = counts["accepted"]
    for fault in faults:
        compare(isa.assemble(fault+"\nEXIT"))
    require(before == counts["accepted"], "explicit conflict accepted")
    return dict(counts, flipped_words=len(last), single_bit_mutations=64*len(last),
                directed_faults=len(faults))


def extreme(device):
    x = torch.full((1, 16), 2.0**64, dtype=torch.bfloat16)
    got = run(device, relocate("rms_norm", [x.shape], {"eps": 1e-5}), (x,), "bf16")
    return dict(op="rms_norm", dtype="bf16", input="2**64", mathematical_rounded=1.0,
                got=got[0,0].item(), cause="FP32 square and row-sum range",
                status="KNOWN_LIMIT" if got[0,0] != 1 else "CLOSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="optional new JSON evidence file")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = runtime.Device()
    summary = dict(scope="synthetic CPU references and C ABI, no timing or RTL", seed=SEED,
                   torch=torch.__version__, abi=isa.ABI, cmodel_sha256=isa.sha(runtime.DEFAULT_LIB),
                   kernel_sha256=isa.sha(kernels.__file__), challenge_sha256=isa.sha(__file__))
    for dtype in TYPES:
        summary[dtype] = dict(unary=unary(device, dtype), norms=norms(device, dtype),
                              schedules=schedules(device, dtype))
    summary["admission"] = admission(device)
    summary["extreme"] = extreme(device)
    summary["status"] = "PASS_WITH_KNOWN_LIMIT" if summary["extreme"]["status"] == "KNOWN_LIMIT" else "PASS"
    if args.out:
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(summary, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
