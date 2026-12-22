"""Failures that a GEMM shape check or a numerical tolerance alone can miss."""
import unittest

from npu.isa import decode, encode
from npu.kernels import Plan, generate, standalone
from npu.panel.model import Panel, prove_mm


class PanelTests(unittest.TestCase):
    def test_symbolic_lowering(self):
        task = standalone("mm", [(64,33),(33,64)])
        rom = generate(task,Plan())
        self.assertEqual(prove_mm(task, rom), 48)
        # Still legal V0.2. K pairing and operand roles must be proved.
        pc = next(i for i,w in enumerate(rom[0]) if decode(w)[0] == "MMA.Z")
        _, (d,a,b) = decode(rom[0][pc])
        rom[0][pc] = encode("MMA.Z",d,b,a)
        task.check(rom)
        with self.assertRaisesRegex(ValueError, "chain"):
            prove_mm(task, rom)

    def test_command(self):
        p = Panel(256,256,256,"fp16",4,4,False)
        self.assertEqual(p.word, 0xd890010001000100)
        self.assertEqual(p, Panel.parse(p.word))
        for word in (p.word | 1<<32, p.word ^ 1<<56, 1<<64, p.word ^ 1<<53,
                     p.word | 65535, p.word & ~65535):
            with self.assertRaises(ValueError):
                Panel.parse(word)
        with self.assertRaisesRegex(ValueError, "work"):
            p.check_schedule(256)

    def test_cycle_decomposition(self):
        for wide, cycles in ((False,399),(True,286)):
            p = Panel(256,256,256,"bf16",4,4,wide)
            s, m, rows = p.predict(trace=True)
            self.assertEqual((s["local"], s["cycles"]), (284,cycles))
            self.assertEqual((m["full_pipeline"], m["longest_issue"]), (241,256))
            self.assertEqual([r[0] for r in rows if r[4] >= 0], list(range(12,268)))
            self.assertEqual([r[0] for r in rows if r[7] >= 0], list(range(268,284)))
            self.assertEqual(sum(r[8].bit_count()*(4 if wide else 1) for r in rows), 1024)
            self.assertEqual(s["read_beats"]*128, 256*1024)

    def test_compact_bursts(self):
        self.assertFalse(Panel(512,512,64,"fp16",4,4,False).fits_compact())
        self.assertFalse(Panel(384,384,384,"bf16",6,6,False).fits_compact())
        self.assertFalse(Panel(256,256,256,"bf16",4,4,True).fits_compact())
        self.assertTrue(Panel(256,256,16,"bf16",4,4,False).fits_compact())
        # Four output rectangles, including exact equality of service
        # and issue periods. The first result starts shipping a cycle later.
        for r in range(1,5):
            for c in range(1,5):
                for q in range(1,10):
                    p = Panel(128*r,128*c,16*q,"fp16",r,c,False)
                    if p.fits_compact():
                        stats, meta, _ = p.predict()
                        self.assertLessEqual(stats["max_queue"],16)
                        self.assertEqual(meta["period"],16)

    def test_padding_and_stalls(self):
        p = Panel(128,128,97,"bf16",2,2,False)
        s, m, rows = p.predict(trace=True)
        self.assertEqual((s["issued"], m["ideal"]), (28,24.25))
        for period in (2,3,7,15):
            stats, _, more = p.predict(period, trace=True)
            self.assertEqual([r[1:] for r in more if r[1]], [r[1:] for r in rows])
            self.assertEqual(stats["cycles"]-stats["stalls"], s["cycles"])
            self.assertTrue(all(not any((r[5],r[6],r[8])) for r in more if not r[1]))


if __name__ == "__main__":
    unittest.main()
