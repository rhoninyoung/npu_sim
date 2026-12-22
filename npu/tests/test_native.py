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
from npu.panel.timing import predict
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
