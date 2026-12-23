"""Witnesses for audit failures in target narrowing, constant handling and trace identity."""
import tempfile
import unittest
from pathlib import Path

import torch
from npu.compiler import compile_export
from npu.demo import put_inputs,read_outputs
from npu.execute import execute
from npu.isa import encode,sha,emit_programs
from npu.kernels import standalone,generate,Plan
from npu.oracle import random_inputs,make_image
from npu.runtime import Device
from npu.tile.cycles import simulate
from npu.tile.correlate import check_identity
from npu.tile.stream import generate_stream
from npu.tile.target import choose
from npu.tile.tensor_check import validate
from npu.tune import search


class Tile(unittest.TestCase):
    def test_constant_target(self):
        class Constant(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("w",torch.eye(16,dtype=torch.float16))
            def forward(self,x):
                return x@self.w
        x=torch.arange(256,dtype=torch.float16).reshape(16,16)
        ep=torch.export.export(Constant(),(x,))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            m=compile_export(ep,path/"aot",target="blocking-gemm")
            self.assertEqual(m["schedule_target"],"blocking-gemm")
            put_inputs(path/"inputs",m,(x,))
            execute(path/"aot",path/"inputs",path/"result")
            self.assertTrue(torch.equal(x,read_outputs(path/"result")[0]))

    def test_tensor_pipeline(self):
        # Same-tag WAW can stream. Reads must see the newest in-flight
        # writer, including on the exact writeback edge.
        p=[encode("TDMA_LD",0,0,0),encode("WAIT",0),encode("LDS",0,0),
           encode("LOOP",32,1),encode("MMA.Z",3,0,0),encode("MMA",3,0,0),
           encode("MMA.Z",1,0,0),encode("MMA",3,0,0),encode("STS",3,1),
           encode("MMA.Z",0,0,0),encode("EXIT")]
        trace,info=simulate([p]+[[encode("EXIT")]]*15,1,1)
        first=trace[4][0]
        self.assertEqual([r[0]-first for r in trace[4:]],
                         [*range(32),152,153,273,394,411,532])
        self.assertEqual(info["cycles"],first+533)

    def test_matrix_trace_corruption(self):
        # A later write overwrites ACC0. The first write must still be
        # checked even though both final memory images are identical.
        with tempfile.TemporaryDirectory() as folder:
            case=Path(folder)
            ref=case/"cmodel"
            pred=case/"prediction"
            ref.mkdir()
            pred.mkdir()
            for path in (case,ref):
                (path/"shared.bin").write_bytes(bytes(512))
            word=f'{encode("MMA.Z",0,0,0):016x}'
            trace=[f'0,{i},{i},{word}\n' for i in range(2)]
            (ref/"trace.csv").write_text('core,seq,pc,word\n'+''.join(trace))
            (case/"issue.csv").write_text('cycle,core,seq,pc,word\n10,'+trace[0]+'11,'+trace[1])
            # At the first retirement bits 120 and 119 are both valid.
            both,tail=f"{3<<119:x}",f"{1<<120:x}"
            (pred/"matrix.csv").write_text(
                f'cycle,core,seq,acc,stages\n131,0,0,0,{both}\n132,0,1,0,{tail}\n')
            bits='0'*2048
            (ref/"matrix.csv").write_text(f'core,seq,acc,fp32\n0,0,0,{bits}\n0,1,0,{bits}\n')
            def compare(first):
                (case/"matrix.csv").write_text(
                    f'cycle,core,acc,stages,fp32\n{first}\n132,0,0,{tail},{bits}\n')
                return validate(case,pred,1,False)
            self.assertEqual(compare(f'131,0,0,{both},{bits}')['checked_fp32'],512)
            for row in (f'130,0,0,{both}',f'131,0,1,{both}',f'131,0,0,{tail}'):
                with self.assertRaisesRegex(ValueError,"retirement"):
                    compare(row+','+bits)
            with self.assertRaisesRegex(ValueError,"FP32 mismatch"):
                compare(f'131,0,0,{both},1'+bits[1:])

    def test_physical_limits(self):
        exit_op=encode("EXIT")
        programs=[[exit_op] for _ in range(16)]
        with self.assertRaisesRegex(ValueError,"Shared capacity"):
            simulate(programs,16,513)
        programs[0]=[encode("TDMA_LD",0,64,0),encode("WAIT",0),exit_op]
        with self.assertRaisesRegex(ValueError,"local capacity"):
            simulate(programs,16,1)
        programs[0]=[exit_op]*257
        with self.assertRaisesRegex(ValueError,"ROM capacity"):
            simulate(programs,16,1)

    def test_identity(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            prog=path/"program"
            emit_programs([[encode("EXIT")] for _ in range(16)],prog)
            for name in ("input.bin","expected.bin","shared.bin"):
                (path/name).write_bytes(bytes(512))
            hw=dict(cores=1,input_sha256=sha(path/"input.bin"),shared_sha256=sha(path/"shared.bin"),
                    program_sha256=[sha(prog/f"c{i:02}.bin") for i in range(16)])
            trace=path/"issue.csv"
            trace.write_text("cycle,core,seq,pc,word\n0,0,0,0,ff00000000000000\n")
            check_identity(path,hw)
            trace.write_text(trace.read_text().replace("ff00","1000"))
            with self.assertRaisesRegex(ValueError,"issue/ROM"):
                check_identity(path,hw)
            (prog/"c00.bin").write_bytes(bytes(8))
            with self.assertRaisesRegex(ValueError,"ROM drift"):
                check_identity(path,hw)

    def test_matrix_rerank(self):
        from npu.tune import rerank_matrix
        task=standalone("mm",[(128,128)]*2)
        result=search(task,dtype="fp16")
        rows=result["trials"]
        self.assertEqual(result["selection_model"],"XY_CLOCK_STEP")
        pair=[next(r for r in rows if r["plan"]==vars(Plan(w,2,2,"column",True,4))) for w in (3,4)]
        self.assertEqual([r["xy_cycles"] for r in pair],[1542,1571])
        self.assertGreater(pair[0]["cycles"],pair[1]["cycles"])
        self.assertLessEqual(rows[result["winner"]]["xy_cycles"],1542)
        self.assertEqual(rerank_matrix(task,pair)["extra_cycles"],29)
        pair[0]["admission"]["rom"]="tampered"
        with self.assertRaisesRegex(ValueError,"requires admission"):
            rerank_matrix(task,pair)
        mixed=search(standalone("mm_relu",[(16,16)]*2),dtype="bf16")
        self.assertIsNone(mixed["xy"])

    def test_fallback(self):
        task=standalone("mm",[(32,256),(256,272)])
        result=choose(task,search(task),task.blocks)
        plan=Plan(**result["trials"][result["winner"]]["plan"])
        self.assertLessEqual(max(map(len,generate(task,plan))),256)

    def test_early_stores(self):
        device=Device()
        for dtype,k in (("fp16",7),("bf16",47)):
            t=standalone("mm",[(64,k),(k,64)])
            original=make_image(t,random_inputs(t,dtype,721),dtype)
            golden=device.launch(generate(t),original.copy(),dtype)
            for w in (2,3,4):
                for r in range(4):
                    p=generate_stream(t,Plan(w,2,2,"snake",True,4),r)
                    t.check(p)
                    self.assertEqual(device.launch(p,original.copy(),dtype),golden)
