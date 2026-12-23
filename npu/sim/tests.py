"""Directed instruction, ownership, resource and AXI feedback tests on real meshsim."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from npu import isa
from npu.sim import replay as timing
from npu.sim.sweep import synthetic

BINARY = timing.DEFAULT_BINARY
EXIT = isa.encode("EXIT")


def single(source):
    return [isa.assemble(source)] + [[EXIT] for _ in range(15)]


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class Timing(unittest.TestCase):
    def run_case(self, programs, **kw):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        site = Path(tmp.name)
        isa.emit_programs(programs, site/"prog")
        out = site/"out"
        info = timing.replay(site/"prog", out, BINARY, **kw)
        self.assertEqual(json.loads((out/"summary.json").read_text()), info)
        self.assertEqual(info["trace_sha256"], isa.sha(out/"trace.csv"))
        flat = rows(out/"core.csv")
        identity = rows(out/"trace.csv")
        self.assertEqual(len(flat), info["dynamic"])
        self.assertEqual(len(flat), len(identity))
        for t, u in zip(flat, identity):
            self.assertEqual({k:t[k] for k in u}, u)
        # Check causal invariants independently of simulation calendars.
        for core, prog in enumerate(programs):
            front = drain = 0
            port = 4//info["profile"]["vlm_words"]
            occupied = Counter()
            trace = [t for t in flat if int(t["core"]) == core]
            self.assertEqual(list(isa.expand(prog)), [int(t["pc"]) for t in trace])
            for seq, t in enumerate(trace):
                issue, end = int(t["issue"]), int(t["end"])
                self.assertEqual(int(t["seq"]), seq)
                self.assertEqual(t["word"], f'{prog[int(t["pc"])]:016x}')
                self.assertEqual(int(t["ready"]), front)
                self.assertEqual(issue-front, int(t["stall"]))
                self.assertGreaterEqual(issue, front)
                self.assertGreater(end, issue)
                reads = int(t["vlm_reads"])
                if t["engine"] in ("VP", "PERM", "RED", "SFU"):
                    offset = port if reads else 1
                else:
                    offset = 0 if t["engine"]=="VMAT" else port*reads
                self.assertEqual(issue+offset,int(t["exec_start"]))
                if reads:
                    occupied.update(range(issue, int(t["exec_start"])))
                if t["wb_start"]:
                    wb = int(t["wb_start"])
                    self.assertGreaterEqual(wb, int(t["exec_end"]))
                    self.assertEqual(wb+port, end)
                    occupied.update(range(wb, end))
                if t["op"] == "EXIT":
                    self.assertGreaterEqual(issue, drain)
                front = issue+1
                drain = max(end, drain)
            self.assertLessEqual(max(occupied.values(), default=0), 1)
            self.assertEqual(info["core_ends"][core], front)
            self.assertEqual(sum(info["per_core"][core]["stalls"].values())+len(trace), front)
        adapter = {t["id"]: t for t in rows(out/"adapter.csv")}
        self.assertEqual(len(adapter), info["transactions"])
        if adapter:
            self.assertEqual(rows(out/"iterations.csv")[-1]["changed_offers"], "0")
            tx = {t["id"]: t for t in rows(out/"mesh/transactions.csv")}
            self.assertEqual(set(tx), set(adapter))
            for t in flat:
                if not t["txn"]:
                    continue
                a = adapter[t["txn"]]
                self.assertEqual(a["dma_visible"], t["dma_visible"])
                if t["op"] == "WAIT":
                    self.assertGreaterEqual(int(t["issue"]), int(a["dma_visible"]))
                else:
                    self.assertEqual(t["end"], t["dma_visible"])
                    self.assertEqual(t["offer"], tx[a["id"]]["offer"])
                    self.assertEqual(a["completed"], tx[a["id"]]["completed"])
        return info, [t for t in flat if t["core"] == "0"], out

    def test_geometry(self):
        self.assertEqual(timing.check_geometry()["data_bits"], 256)
        locations = {timing.vlm_map(v, t, w, warp) for v in range(16) for t in range(16)
                     for w in range(4) for warp in range(8)}
        self.assertEqual(len(locations), 8192)
        self.assertIn((3, 3, 3, 3, 215), locations)
        for profile in ({"tdma_interval": 15}, {"local_width": 100}, {"sfu_lanes": 0},
                        {"df_width": 64}, {"vlm_words": 3}, {"tdma_start": -1}):
            with self.assertRaises(ValueError):
                timing.Profile(**profile)

    def test_tensorcore(self):
        p=single("VFIL 0,0\nVFIL 1,0\nLOOP 32,1\nMMA.Z 0,0,1\n"
                 "MMA 0,1,0\nMMA 0,0,1\nSTS 0,0\nEXIT")
        info,t,_=self.run_case(p)
        matrix=[r for r in t if r["engine"]=="VMAT"]
        first=int(matrix[0]["issue"])
        self.assertEqual([int(r["issue"])-first for r in matrix], [*range(32),152,273])
        self.assertEqual(int(t[-2]["issue"]), first+394)
        self.assertTrue(all(int(r["end"])-int(r["issue"])==121 for r in matrix))
        self.assertEqual(info["per_core"][0]["service"]["VMAT_VLM_READS"],68)
        with self.assertRaises(ValueError):
            timing.Profile(mma_interval=16)

    def test_matrix_and_move_order(self):
        # Only matrix-to-matrix overwrites share guaranteed retirement order.
        p=single("VFIL 0,0\nV2ACC 2,0\nMMA.Z 2,0,0\nMMA.Z 2,0,0\n"
                 "ACC2V 1,2\nMMA 2,0,0\nV2ACC 2,0\nEXIT")
        _,t,_=self.run_case(p)
        self.assertEqual(t[2]["issue"],t[1]["end"])
        self.assertEqual(int(t[3]["issue"]),int(t[2]["issue"])+1)
        self.assertEqual(t[4]["issue"],t[3]["end"])
        self.assertEqual(t[6]["issue"],t[5]["end"])
        self.assertEqual(t[7]["issue"],t[6]["end"])

    def test_alias_war_waw_raw(self):
        # Consecutive VFILs serialize at the vector slot. Use two loads
        # of one VLM slot to exercise a real WAW in the LSU calendar.
        p = single("""VFIL 0,0
        VFIL 1,0
        MMA.Z 0,0,1
        VFIL 0,0
        VFIL 0,0
        MMA 0,0,0
        STS 0,0
        LDS 2,0
        LDS 2,0
        VST 1,0
        EXIT""")
        info, t, _ = self.run_case(p)
        stalls = info["per_core"][0]["stalls"]
        for hazard in ("RAW","WAW","WAR","DRAIN"):
            self.assertGreater(stalls[hazard], 0)
        for dep, use in ((1,2), (3,4), (4,5), (5,6), (6,7), (7,8), (8,9)):
            self.assertGreaterEqual(int(t[use]["issue"]), int(t[dep]["end"]))
        self.assertEqual(t[2]["vlm_reads"], "2")
        self.assertEqual(t[5]["vlm_reads"], "1")
        self.assertEqual(info["rounds"], 0)
        self.assertEqual(info["transactions"], 0)

    def test_vector_units(self):
        lines = ["VFIL 0,0", "VFIL 1,0", "V2ACC 0,0", "ACC2V 0,0"]
        for op, schema in isa.OPS.items():
            if op.startswith("V") and op not in ("V2ACC","VFIL","VST"):
                last = ",1" if "b:v" in schema else ",13" if "b:cols" in schema else ""
                lines.append(op+" 0,0"+last)
        p = single("\n".join(lines+["EXIT"]))
        info, t, _ = self.run_case(p)
        by_op = {r["op"]: r for r in t}
        for op, expected in (("VRCP",528),("VRSQRT",944),("VEXP",416),("VRSUM",91),("VRMAX",13),("VTRANS",16),("VADD",22),("VMUL",22),("VROUND",48)):
            self.assertEqual(int(by_op[op]["exec_end"])-int(by_op[op]["exec_start"]), expected)
        stream = [r for r in t if r["core"]=="0"]
        for a,b in zip(stream,stream[1:]):
            if a["engine"] in ("SFU","RED","VP","PERM"):
                self.assertEqual(int(b["issue"]),int(a["end"]))
        self.assertLess(timing.estimate(p,timing.Profile(sfu_lanes=32))["cycles"], info["cycles"])
        self.assertGreater(timing.estimate(p,timing.Profile(vlm_words=1))["cycles"], info["cycles"])

    def test_loop_and_token_reuse(self):
        p = single("""LOOP 3,2
        TDMA_LD 0,0,0
        WAIT 0
        EXIT""")
        info, t, out = self.run_case(p)
        self.assertEqual([int(r["pc"]) for r in t], [0,1,2,1,2,1,2,3])
        self.assertEqual(info["cycles"], 1+3*120+1)
        self.assertEqual(info["bytes"], 1536)
        self.assertEqual([r["id"] for r in rows(out/"adapter.csv")],
                         ["c00.q1","c00.q3","c00.q5"])
        self.assertEqual(timing.estimate(p)["cycles"], info["cycles"])

    def test_single_hop_and_pause(self):
        p = single("TDMA_LD 0,0,0\nWAIT 0\nTDMA_ST 0,0,0\nWAIT 0\nEXIT")
        base, t, _ = self.run_case(p)
        narrow, _, _ = self.run_case(p, profile=timing.Profile(df_width=32))
        self.assertEqual((base["cycles"], narrow["cycles"]), (241,233))
        self.assertEqual([int(r["issue"]) for r in t], [0,119,120,239,240])
        self.assertEqual((base["df_flit_hops"], narrow["df_flit_hops"]), (8,32))
        paused, paused_t, _ = self.run_case(p, pause=True)
        self.assertGreaterEqual(int(paused_t[1]["issue"]), 512)
        self.assertGreater(paused["rounds"], 1)
        self.assertEqual(paused["cycles"]-base["cycles"], int(paused_t[2]["offer"])-168)
        with self.assertRaisesRegex(RuntimeError,"did not converge"):
            self.run_case(p,pause=True,max_rounds=1)

    def test_out_of_order_unpack(self):
        p = single("TDMA_LD 0,0,7\nTDMA_LD 1,1,0\nWAIT 0\nWAIT 1\nEXIT")
        _, _, out = self.run_case(p, profile=timing.Profile(tdma_interval=16))
        a, b = rows(out/"adapter.csv")
        self.assertEqual(a["id"], "c00.q1")
        self.assertLess(int(b["completed"]), int(a["unpack_end"]))
        self.assertEqual(a["unpack_end"], b["unpack_start"])

    def test_layout_reversal(self):
        for pattern, xor_wins in (("stride8",True),("xor_collision",False)):
            prog = synthetic(pattern)
            base, _, _ = self.run_case(prog)
            other, _, _ = self.run_case(prog, profile=timing.Profile(placement="stripe8"))
            self.assertEqual((base["transactions"],base["bytes"]), (80,40960))
            self.assertEqual(base["trace_sha256"], other["trace_sha256"])
            self.assertEqual(base["cycles"] < other["cycles"], xor_wins)
            self.assertEqual(timing.estimate(prog), timing.estimate(prog))

    def test_reject_invalid(self):
        for text in ("TDMA_LD 0,0,0\nLDS 0,0\nWAIT 0", "WAIT 0",
                     "MMA 0,0,1","TDMA_LD 1,1,1","VFIL 0,0\nVADD 0,1,0"):
            with self.assertRaises(ValueError):
                self.run_case(single(text+"\nEXIT"))
        p = single("TDMA_LD 0,0,1\nWAIT 0\nEXIT")
        with self.assertRaises(ValueError):
            self.run_case(p, shared_blocks=1)
        p[1] = isa.assemble("VFIL 0,0\nVST 0,0\nTDMA_ST 0,0,1\nWAIT 0\nEXIT")
        with self.assertRaisesRegex(ValueError,"cross-core"):
            self.run_case(p)

    def test_cli_trace_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            isa.emit_programs(single("EXIT"),d/"prog")
            command = [sys.executable, Path(timing.__file__), d/"prog",d/"out",
                       "--compare-trace",d/"prog/c00.s"]
            result = subprocess.run(command, cwd=d, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"identity mismatch", result.stderr)
            self.assertFalse((d/"out/summary.json").exists())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh_binary", type=Path, default=BINARY, nargs="?")
    BINARY = parser.parse_args().mesh_binary
    unittest.main(argv=[sys.argv[0]], verbosity=2)
