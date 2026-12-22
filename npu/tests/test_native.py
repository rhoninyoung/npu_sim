"""V0.3 native collective tests, including cases where a simple dot-product check passes."""
import tempfile
from pathlib import Path
import unittest

import torch

from npu.compiler import compile_export
from npu.execute import load_package
from npu.isa import ABI, OPS, assemble, decode, encode, text
from npu.kernels import Plan, standalone, generate
from npu.machine import verify
from npu.panel.isa import collective
from npu.panel.timing import calendar, geometry, predict
from npu.runtime import Device
from npu.sim.replay import estimate
from npu.tile.aot import Gemm
from npu.tile.cycles import simulate


class Native(unittest.TestCase):
    def test_abi(self):
        self.assertEqual((ABI,len(OPS)),("npu.v0.3",29))
        rom=assemble("MMA.PANEL 320, 384, 97\nEXIT")
        self.assertEqual(rom[0],0xd800014001800061)
        self.assertEqual(assemble("\n".join(map(text,rom))),rom)
        with self.assertRaises(ValueError):
            decode(rom[0] | 1<<48)  # dtype comes only from the launch

    def test_lower_and_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            inputs=(torch.ones(64,33,dtype=torch.bfloat16),torch.ones(33,128,dtype=torch.bfloat16))
            path=Path(temp)/"aot"
            manifest=compile_export(torch.export.export(Gemm(),inputs),path)
            _,_,(rom,)=load_package(path)
            self.assertTrue(collective(rom))
            self.assertEqual(manifest["shared_layout"],"panel")
            self.assertEqual(manifest["predicted_rtl_edges"], estimate(rom)["cycles"])
            self.assertEqual(rom,generate(standalone("mm",[(64,33),(33,128)])))
            self.assertFalse(collective(generate(standalone("mm",[(48,33),(33,128)]))))

    def test_matching_votes_and_dimensions(self):
        task=standalone("mm",[(64,33),(33,64)])
        rom=generate(task)
        task.check(rom)
        bad=[p.copy() for p in rom]
        bad[-1][0]=encode("MMA.PANEL",64,64,34)
        image=bytearray(b"\xac"*task.blocks*512)
        for p in (bad, [[encode("EXIT")]]+rom[1:], [x+x[1:] for x in rom]):
            with self.assertRaises(ValueError):
                verify(p,task.blocks)
            with self.assertRaises(ValueError):
                predict(p)
            with self.assertRaises(ValueError):
                Device().launch(p,image,"bf16")
            self.assertEqual(image,b"\xac"*task.blocks*512)
        with self.assertRaises(ValueError):
            task.check([bad[-1]]*16)
        with self.assertRaises(ValueError):
            verify(rom,task.blocks-1)
        with self.assertRaises(ValueError):
            simulate(rom,1,task.blocks)
        self.assertFalse(collective(generate(task,Plan())))

    def test_native_geometry(self):
        # Exhaust all legal group shapes. A narrower final panel must
        # never need an extra phase, VLM entry or operand slot.
        shapes=set()
        for y in range(1,257):
            for x in range(1,256//y+1):
                r,c,d=geometry(y,x,3)
                shapes.add((r,c))
                self.assertEqual(d,r*c)
                self.assertLessEqual(d-16,14)
                self.assertLessEqual((1+(y-1)//r)*(1+(x-1)//c)*d,
                                     ((y+3)//4)*((x+3)//4)*16)
                self.assertEqual(geometry(y,x,1),(4,4,32))
                entries=calendar(y,x,r,c,d)
                self.assertEqual(len(entries),min(y,r)*min(x,c))
                self.assertEqual(len({t for t,_,_ in entries}),len(entries))
        self.assertEqual(len(shapes),8)

    def test_short_k_vs_fixed(self):
        # Replay final-K arrival and drain without any arithmetic. At Q=2
        # a denser panel can lose because it starts publishing too late.
        def finish(y,x,q,r,c,d,order):
            free=phase=0
            for i in range(0,y,r):
                for j in range(0,x,c):
                    phase+=q*d
                    for offset,u,v in order:
                        if i+u<y and j+v<x:
                            free=max(free,phase-d+offset+16+1)+2
            return free+3

        for q in (1,2,3):
            period=32 if q==1 else 16
            original=calendar(4,4,4,4,period)
            for y in range(1,257):
                for x in range(1,256//y+1):
                    r,c,d=geometry(y,x,q)
                    self.assertLessEqual(finish(y,x,q,r,c,d,calendar(y,x,r,c,d)),
                                         finish(y,x,q,4,4,period,original),(y,x,q))

    def test_latency_and_feedback(self):
        for size,cycles,depth,full in ((128,150,0,0),(320,557,9,485),(512,2096,0,2033)):
            rom=generate(standalone("mm",[(size,size)]*2))
            info,rows=predict(rom,trace=True)
            self.assertEqual((info["cycles"],info["vlm_feedback"],info["full_pipeline"]),
                             (cycles,depth,full))
            self.assertEqual(info["backpressure"],0)
            self.assertEqual([r[0] for r in rows if r[4]==0],
                             [(10 if size==128 else 12)+i*info["period"]
                              for i in range(size//16)])

    def test_narrow_pressure(self):
        rom=generate(standalone("mm",[(640,32),(32,384)]))
        info,rows=predict(rom,trace=True,return_bytes=128)
        self.assertEqual((info["max_queue"],info["backpressure"],info["cycles"]),(16,88,302))
        self.assertEqual(sum(row[-1] for row in rows),88)
        for row in rows:
            if row[-1]:
                self.assertEqual(row[2:8],(-1,-1,-1,0,0,-1))
                self.assertEqual(row[-2],16)
        self.assertEqual(sum(bool(row[8]) for row in rows),4*60)
        paused,more=predict(rom,pause=3,trace=True,return_bytes=128)
        self.assertEqual(paused["cycles"]-paused["stalls"],info["cycles"])
        self.assertEqual([r[2:] for r in more if r[1]],[r[2:] for r in rows])
        with self.assertRaises(ValueError):
            predict(rom,return_bytes=64)

    def test_partial_panels(self):
        for m,n,k in ((320,320,320),(448,320,113),(512,512,16),(512,512,32),(256,256,256)):
            task=standalone("mm",[(m,k),(k,n)])
            p=generate(task)
            summary,rows=predict(p,task.blocks,trace=True)
            groups=m*n//4096
            self.assertEqual(sorted(r[7] for r in rows if r[7]>=0),list(range(groups)))
            self.assertEqual(sum(r[4]>=0 for r in rows), groups*((k+15)//16))
            self.assertEqual(sum(bool(r[8]) for r in rows),groups*2)
            self.assertLessEqual(summary["max_queue"],16)
            self.assertEqual(summary["cycles"],summary["edge"]+1)
            self.assertEqual(simulate(p,16,task.blocks)[1],summary)
            paused,more=predict(p,task.blocks,2,True)
            self.assertEqual(paused["cycles"]-paused["stalls"],summary["cycles"])
            self.assertEqual([r[2:] for r in more if r[1]],[r[2:] for r in rows])


if __name__=="__main__":
    unittest.main()
