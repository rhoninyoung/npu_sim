"""Make self-contained execution and optional timing observable in a fresh checkout."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from npu import isa
from npu.experiments.gemm_cost.run import plan
from npu.fixtures import square128
from npu.kernels import generate, standalone
from npu.sim.replay import estimate, replay


class Boundaries(unittest.TestCase):
    def test_estimate_and_local_program_need_no_network(self):
        with patch("npu.sim.meshsim.subprocess.run", side_effect=AssertionError("external tool")):
            mm = generate(standalone("mm", [(16, 16), (16, 16)]))
            self.assertGreater(estimate(mm)["cycles"], 0)
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                local = [[isa.encode("EXIT")] for _ in range(16)]
                isa.emit_programs(local, root / "program")
                info = replay(root / "program", root / "out", root / "missing")
                self.assertEqual(info["status"], "ANALYTICAL_ESTIMATE")
                self.assertEqual(info["transactions"], 0)
                self.assertIsNone(info["mesh_sha256"])

    def test_external_replay_does_not_silently_estimate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mm = generate(standalone("mm", [(16, 16), (16, 16)]))
            isa.emit_programs(mm, root / "program")
            with self.assertRaisesRegex(FileNotFoundError, "NPU_MESHSIM"):
                replay(root / "program", root / "out", root / "missing")
            self.assertFalse((root / "out/summary.json").exists())

    def test_synthetic_integer_reference(self):
        a, bt, c = square128()
        self.assertEqual(len(c), 128)
        self.assertEqual(c[3][7], sum(a[3][k] * bt[7][k] for k in range(128)))
        self.assertLessEqual(max(abs(v) for row in c for v in row), 1152)

    def test_cluster_command_is_outside_the_tile_isa(self):
        d7 = plan(256, 256, 256, "fp16")
        word = int(d7["word"], 16)
        self.assertEqual(word >> 56, 0xD7)
        with self.assertRaises(ValueError):
            isa.decode(word)
