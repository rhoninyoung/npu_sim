"""NPU experimental tile ISA. Assembly is intentionally numeric and unambiguous."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parent
ISA_FILE = ROOT / "spec/isa.json"
SPEC = json.loads(ISA_FILE.read_bytes())
ABI = SPEC["abi"]
OPS = SPEC["ops"]
BY_CODE = {fields[0]: name for name, fields in OPS.items()}
MAX_STATIC = SPEC["max_static_words_per_core"]
MAX_DYNAMIC = SPEC["max_dynamic_instructions_per_core"]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True,
                                     allow_nan=False) + "\n", encoding="utf-8")


def fbits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def encode(name, *args):
    require(name in OPS, f"illegal opcode {name}")
    opcode, *operands = OPS[name]
    require(len(operands) == len(args), f"{name}: expected {len(operands)} operands")
    word = opcode << 56
    for desc, x in zip(operands, args):
        field, kind = desc.split(":")
        lo, hi = SPEC["limits"][kind]
        require(type(x) is int and lo <= x <= hi, f"{name}.{field}: {x} outside {lo}..{hi}")
        word |= x << SPEC["fields"][field][1]
    return word


def decode(word):
    require(type(word) is int and 0 <= word < 1 << 64, "invalid uint64 instruction")
    name = BY_CODE.get(word >> 56)
    require(name is not None, f"illegal opcode 0x{word >> 56:02x}")
    args = []
    for key in OPS[name][1:]:
        high, low = SPEC["fields"][key.split(":")[0]]
        args.append(word >> low & ((1 << (high - low + 1)) - 1))
    require(encode(name, *args) == word, f"{name}: nonzero reserved bits")
    return name, tuple(args)


def expand(program):
    """Return static word indices, with the loop header retired only once."""
    require(0 < len(program) <= MAX_STATIC, "invalid ROM length")
    count, end = len(program), 0
    for pc, word in enumerate(program):
        name, args = decode(word)
        require((name == "EXIT") == (pc == len(program)-1), f"EXIT placement at pc={pc}")
        if name == "LOOP":
            n, span = args
            require(pc >= end, f"nested loop at {pc}")
            end = pc + 1 + span
            require(end < len(program), f"loop includes EXIT or overflows at {pc}")
            count += (n-1)*span
            require(count <= MAX_DYNAMIC, "dynamic instruction limit")
    pc = 0
    while pc < len(program):
        yield pc
        if program[pc] >> 56 == 64:
            n, span = program[pc] >> 16 & 65535, program[pc] & 65535
            for _ in range(n):
                yield from range(pc+1, pc+1+span)
            pc += span
        pc += 1


def pack(program):
    return struct.pack(f"<{len(program)}Q", *program)


def unpack(binary):
    require(0 < len(binary) <= 8*MAX_STATIC and len(binary) % 8 == 0, "invalid binary size")
    return [w for w, in struct.iter_unpack("<Q", binary)]


def text(word):
    name, args = decode(word)
    return (name + " " + ", ".join(f"0x{x:08x}" if name == "VFIL" and i == 1 else str(x)
                                  for i,x in enumerate(args))).rstrip()


def assemble(source):
    program = []
    for line_no, line in enumerate(source.splitlines(), 1):
        parts = line.partition("#")[0].split(None, 1)
        if not parts:
            continue
        try:
            args = [int(x.strip(), 0) for x in parts[1].split(",")] if len(parts) > 1 else []
            program.append(encode(parts[0].upper(), *args))
        except ValueError as exc:
            raise ValueError(f"line {line_no}: {exc}") from exc
    # Validates the full ROM before yielding the first PC.
    next(expand(program))
    return program


def emit_programs(programs, dest):
    require(len(programs) == 16, "must supply all sixteen programs")
    dest = Path(dest)
    dest.mkdir(parents=True)
    for i, prog in enumerate(programs):
        source = "".join(text(word)+"\n" for word in prog)
        require(assemble(source) == list(prog), "assembly roundtrip")
        (dest/f"c{i:02d}.bin").write_bytes(pack(prog))
        (dest/f"c{i:02d}.s").write_text(source)


def load_programs(path):
    return [unpack((Path(path)/f"c{i:02d}.bin").read_bytes()) for i in range(16)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["asm", "dis"])
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    if args.mode == "asm":
        result = pack(assemble(args.src.read_text()))
    else:
        prog = unpack(args.src.read_bytes())
        next(expand(prog))
        result = "".join(text(w)+"\n" for w in prog).encode()
    with args.dst.open("xb") as output:
        output.write(result)
