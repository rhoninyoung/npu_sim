"""Optional external AXI timing adapter. No NoC simulator sources are linked."""
from collections import Counter
import csv
from pathlib import Path
import os
import shutil
import subprocess
from typing import NamedTuple

from npu.isa import require

DEFAULT_BINARY = Path(os.environ.get("NPU_MESHSIM",
    Path(__file__).resolve().parents[2] / ".local/bin/meshsim"))
BASE, WINDOW, TILE, DMA_BEAT, DF = 0, 1 << 30, 512, 32, 128
ENDPOINT_BEATS = TILE // DMA_BEAT
AXI_HEADER = "id,offer,src,fabric,op,address,axi_id,beats,beat_bytes,w_start,w_gap,fanout,bitmap"
ADAPTER_HEADER = ("id,core,op,shared_block,logical_offset,mesh_address,dma_beats,dma_beat_bytes,"
                  "pack_start,pack_end,offer,completed,unpack_start,unpack_end,dma_visible")


class Burst(NamedTuple):
    txn: str
    core: int
    block: int
    src: int
    dst: int
    op: str
    token: int
    address: str


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header.split(","))
        writer.writerows(rows)


def adapter(offers, completions, cost):
    # One independent W packing and R unpacking pipe per proposed logical endpoint.
    # Sort by observed response time, not issue order: distinct IDs can reorder.
    read_free, write_free = Counter(), Counter()
    delay, rows = {}, []
    conversion = cost["conversion"]
    for b, offer in sorted(offers.items(), key=lambda item: completions[item[0].txn]):
        complete = completions[b.txn]
        start_w = end_w = start_r = end_r = ""
        done = complete + 1
        if conversion and b.op == "R":
            start_r = max(done, read_free[b.core])
            done = end_r = read_free[b.core] = start_r + conversion
        if conversion and b.op == "W":
            start_w, end_w = offer - conversion, offer
        delay[b.txn] = done - 1 - offer
        rows.append((b.txn, b.core, b.op, b.block, b.block * TILE, b.address, ENDPOINT_BEATS,
                     DMA_BEAT, start_w, end_w, offer, complete, start_r, end_r, done + cost["completion"]))
    for b, offer in offers.items():
        if b.op == "W":
            require(offer - conversion >= write_free[b.core], "write adapter overbooked")
            write_free[b.core] = offer
    return delay, rows


def simulate(binary, tmp, offers, links, cost, pause, timeout):
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise FileNotFoundError(f"AXI timing requires an executable at {binary}. "
                                "Set NPU_MESHSIM or pass --mesh-binary.")
    cfg, stimulus, out = tmp / "mesh.cfg", tmp / "axi.csv", tmp / "mesh"
    beat = DF if cost["conversion"] else DMA_BEAT
    rows, expected = [], {}
    for b, offer in offers.items():
        rows.append((b.txn, offer, b.src, "DF", b.op, b.address, b.token,
                     TILE // beat, beat, offer, 1, "U", "-"))
        expected[b.txn] = (offer, b.src, b.dst, b.op, b.token)
    write_csv(stimulus, AXI_HEADER, sorted(rows, key=lambda r: r[1]))

    # Avoid a long idle window in each iteration. If a hotspot drains later than
    # expected, repeat exactly once with the observed drain cycle as window end.
    window = max(max(offers.values()), 512 if pause else 0) + cost["slave_latency"] + 512
    for attempt in range(2):
        cfg.write_text(f"nx=6\nny=6\nslave_latency={cost['slave_latency']}\n"
                       f"address_base={hex(BASE)}\nnode_window={WINDOW}\n"
                       f"measure_end={window}\nmax_cycles={window + 10000}\n"
                       + ("pause=master_R,7,0,512\n" if pause else ""))
        subprocess.run([binary, "axi", cfg, stimulus, out], check=True, timeout=timeout)
        meta, = table(out / "run.csv")
        summary = table(out / "summary.csv")
        require((meta["nx"], meta["ny"], meta["mode"]) == ("6", "6", "axi")
                and meta["status"] == "SIMULATED" and summary
                and all(r["status"] == "SIMULATED" and r["drained"] == "1" for r in summary),
                "wrong topology/mode or incomplete drain")
        drained = max(int(r["cycles"]) for r in summary)
        if drained <= window:
            break
        require(not attempt, "inconsistent AXI drain cycle")
        window = drained
        shutil.rmtree(out)
    require(sum(int(r["completed_bytes"]) for r in summary) == len(offers) * TILE,
            "incomplete AXI payload")
    completions = {}
    for r in table(out / "transactions.csv"):
        txn = r["id"]
        identity = (int(r["offer"]), int(r["src"]), int(r["dst"]), r["op"], int(r["axi_id"]))
        require(expected.pop(txn, None) == identity and r["fabric"] == "DF" and r["fanout"] == "U"
                and int(r["targets"]) == 1 and int(r["beats"]) == TILE // beat
                and int(r["beat_bytes"]) == beat, f"unexpected AXI burst: {txn}")
        completed = int(r["completed"])
        require(identity[0] <= int(r["accepted"]) <= completed < window, f"bad completion: {txn}")
        completions[txn] = completed
    require(not expected, "missing AXI burst")
    actual = {}
    for r in table(out / "ports.csv"):
        if r["plane"] == "df_data" and int(r["peer"]) >= 0 and int(r["wire_flits"]):
            size = int(r["wire_payload_bytes"])
            require(size == int(r["wire_flits"]) * beat, "DF data width mismatch")
            actual[int(r["node"]), int(r["peer"])] = size
    require(actual == links, "directed DF link payload mismatch")
    latencies, evidence = adapter(offers, completions, cost)
    return latencies, meta, evidence
