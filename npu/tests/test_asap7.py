"""Unit and provenance checks. No downloaded EDA tools needed here."""
import tempfile
import unittest
from pathlib import Path

from npu.experiments import asap7
from npu.experiments.panel_sta import parse_slack


class PhysicalProbes(unittest.TestCase):
    def test_slack_units(self):
        report = """ time 1ps
 capacitance 1fF
 -2942.58740  slack (VIOLATED)
 75.79604  slack (MET)
 3357.41260  slack (MET)
"""
        values = parse_slack(report)
        self.assertAlmostEqual(values["setup_ns"], -2.9425874)
        self.assertAlmostEqual(values["hold_ns"], 0.07579604)
        self.assertAlmostEqual(values["setup_125MHz_ns"], 3.3574126)
        for bad in ("1ps", "1fF", "3357.41260"):
            with self.assertRaises(ValueError):
                parse_slack(report.replace(bad, "0"))

    def test_reject_wrong_corner_and_modified_library(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fast = '''time_unit : "1ps";
capacitive_load_unit (1,ff);
nom_voltage : 0.77;
nom_temperature : 0;'''
            for name in asap7.names("FF"):
                (root/name).write_text(fast)
            with self.assertRaisesRegex(ValueError,"library drift"):
                asap7.libraries("FF",root)
            (root/asap7.names("FF")[-1]).write_text(fast.replace("0.77","0.7"))
            with self.assertRaisesRegex(ValueError,"nom_voltage"):
                asap7.libraries("FF",root)
