"""Reject partial or stale evidence even if every old stage passed."""
from pathlib import Path
import tempfile
import unittest
from npu.release import REQUIRED, STAGES, grade, record


class Evidence(unittest.TestCase):
    def test_grades(self):
        clean=dict(revision="a",dirty=False)
        dirty=dict(clean,dirty=True)
        stages={name:dict(status="PASS") for name in REQUIRED}
        self.assertEqual(grade(clean,clean,stages),"SOFTWARE_VERIFIED")
        self.assertEqual(grade(dirty,dirty,stages),"PARTIAL")
        self.assertEqual(grade(clean,dict(clean,revision="b"),stages),"FAIL")
        self.assertEqual(grade(clean,clean,{n:stages[n] for n in STAGES}),"PARTIAL")
        for key in REQUIRED:
            self.assertEqual(grade(clean,clean,dict(stages,**{key:dict(status="NOT_RUN")})),"PARTIAL")
            self.assertEqual(grade(clean,clean,dict(stages,**{key:dict(status="FAIL")})),"FAIL")

    def test_no_import(self):
        with tempfile.TemporaryDirectory(dir=".") as d:
            root=Path(d)
            (root/"ledger.json").write_text("old")
            with self.assertRaises(FileExistsError):
                record(root,False,Path("no-tool"))
            self.assertEqual((root/"ledger.json").read_text(),"old")
