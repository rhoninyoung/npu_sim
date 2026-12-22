"""Explicit, opt-in ROM to D8 lowering. No implicit change to the core ABI."""
from ..isa import require
from ..oplab.gate import NumericGate
from .model import Panel, SPEC, prove_mm


MODES = ("base", "wide", "compact")


def lower(task, programs, gate, modes=MODES):
    require(isinstance(gate, NumericGate) and gate.task == task and len(gate.dtypes) == 1,
            "one launch dtype required")
    dtype, = gate.dtypes
    # The ROM and its inputs are invariant under the physical tiling search.
    proof = gate(programs)
    require(proof["status"] == "PASS", "C-Model failed")
    updates = prove_mm(task, programs)
    require(all(mode in MODES for mode in modes), "unknown D8 profile")
    return [_search(task, dtype, mode, proof, updates) for mode in modes]


def _search(task, dtype, mode, proof, updates):
    m, k = task.inputs[0].shape
    n = task.output.cols
    choices = []
    for r in range(1, SPEC["max_panel_side"]+1):
        for c in range(1, SPEC["max_panel_side"]+1):
            if m % (64*r) or n % (64*c):
                continue
            panel = Panel(m,n,k,dtype,r,c,mode == "wide")
            if mode == "compact" and not panel.fits_compact():
                continue
            panel.check_schedule(updates)
            stats, meta, _ = panel.predict()
            choices.append(dict(word=f"{panel.word:016x}", r=r, c=c, **stats, **meta))
    require(choices, "no legal panel")
    choices.sort(key=lambda row: (row["cycles"], row["read_beats"], row["word"]))
    return Panel.parse(int(choices[0]["word"],16)), dict(profile=mode, gate=proof, mma=updates, ranked=choices)
