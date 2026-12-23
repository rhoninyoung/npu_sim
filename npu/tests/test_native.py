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
from npu.tensor import STAGES, K_TILE, MAC_PER_TILE
from npu.tile.aot import Gemm
from npu.tile.cycles import simulate


class Native(unittest.TestCase):
    def test_sta_uses_matrix_cuts(self):
        from npu.experiments.fma_sta import lane,verify_cuts
        model=lane(feedback=True,shared_enable=True)
        self.assertEqual(len(verify_cuts(model)["operations"]),15)
        with self.assertRaisesRegex(ValueError,"width drift"):
            verify_cuts(model.replace("[73:0] c1","[72:0] c1"))
        with self.assertRaisesRegex(ValueError,"timing probe"):
            verify_cuts(model.replace("ce[11]) c3","ce[12]) c3"))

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
                self.assertTrue(0<=d-STAGES<=7)
                self.assertLessEqual(r*c,30)
                self.assertLessEqual((1+(y-1)//r)*(1+(x-1)//c)*r*c,
                                     ((y+3)//4)*((x+3)//4)*16)
                self.assertEqual(geometry(y,x,1),(4,4,32))
                entries=calendar(y,x,r,c,r*c)
                self.assertEqual(len(entries),min(y,r)*min(x,c))
                self.assertEqual(len({t for t,_,_ in entries}),len(entries))
        self.assertEqual(len(shapes),8)

    def test_interleaved_windows(self):
        # Exercise direct, 4-slot and 7-slot forwarding plus a final fragment.
        self.assertEqual((K_TILE,MAC_PER_TILE,STAGES),(16,4096,121))
        for m,n,q,groups,delay in ((640,960,3,125,4),(1024,1024,3,128,7),
                                   (512,512,2,64,0),(320,320,3,25,0)):
            rom=[[encode("MMA.PANEL",m,n,16*q),encode("EXIT")] for _ in range(16)]
            info,rows=predict(rom,pause=5,trace=True)
            advances=[r for r in rows if r[1] and not r[-1]]
            self.assertEqual(info["vlm_feedback"],delay)
            self.assertEqual(info["period"],STAGES+delay)
            issues=[(t,r[4]) for t,r in enumerate(advances) if r[4]>=0]
            self.assertEqual(len(issues),m*n*q//4096)
            self.assertEqual(len(set(g for _,g in issues[:groups])),groups)
            self.assertEqual(issues[groups][1],issues[0][1])
            times={}
            for t,g in issues:
                if g in times:
                    self.assertEqual(t-times[g],STAGES+delay)
                times[g]=t
                self.assertEqual(advances[t+STAGES][6],65535)
            self.assertEqual(sorted(times),list(range(m*n//4096)))

    def test_joint_orientation(self):
        # Scan the complete Y,X domain. Equal geometries are identical
        # schedules. Price all changed cases on BOTH return interfaces.
        changed=set()
        for y in range(1,257):
            for x in range(1,256//y+1):
                cap=min(4096,(8192-2*y*x)//max(y,x))
                for q in (1,2,3,8,cap):
                    old=geometry(y,x,q,joint=False)
                    new=geometry(y,x,q)
                    if old==new:
                        continue
                    changed.add((y,x))
                    self.assertEqual(new,(old[1],old[0],old[2]))
                    k=min(q*16,65535)
                    rom=[[encode("MMA.PANEL",64*y,64*x,k),encode("EXIT")]]*16
                    for width in (128,256):
                        prior=predict(rom,return_bytes=width,joint=False)[0]
                        now=predict(rom,return_bytes=width)[0]
                        self.assertLess(now["cycles"],prior["cycles"])
                        if (y,x,q,width)==(18,6,8,256):
                            self.assertEqual((prior["cycles"],now["cycles"]),(2030,1212))
        self.assertEqual(changed,{(17,6),(18,6)})

    def test_short_k(self):
        # One K tile has no feedback. It retains paced writes even though
        # its return tag now crosses the entire retimed datapath.
        for y,x in ((1,1),(4,5),(6,6),(16,16),(1,256)):
            rom=[[encode("MMA.PANEL",y*64,x*64,1),encode("EXIT")] for _ in range(16)]
            info,rows=predict(rom,trace=True)
            self.assertEqual((info["period"],info["vlm_feedback"],info["backpressure"]),(32,0,0))
            self.assertEqual([r[4] for r in rows if r[4]>=0],
                             [r[7] for r in rows if r[7]>=0])
            self.assertEqual(sum(bool(r[8]) for r in rows),2*y*x)

    def test_latency_and_feedback(self):
        for size,cycles,pressure,full in ((128,1002,0,0),(320,2498,0,0),
                                          (512,4028,34,0),(1024,16759,196,16264)):
            rom=generate(standalone("mm",[(size,size)]*2))
            info,rows=predict(rom,trace=True)
            self.assertEqual((info["cycles"],info["backpressure"],info["full_pipeline"]),
                             (cycles,pressure,full))
            self.assertEqual([r[0] for r in rows if r[4]==0],
                             [(22 if size==128 else 24)+i*info["period"]
                              for i in range(size//16)])

    def test_narrow_pressure(self):
        rom=generate(standalone("mm",[(640,32),(32,384)]))
        info,rows=predict(rom,trace=True,return_bytes=128)
        self.assertEqual((info["max_queue"],info["backpressure"],info["cycles"]),(16,118,510))
        self.assertEqual(sum(row[-1] for row in rows),118)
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
