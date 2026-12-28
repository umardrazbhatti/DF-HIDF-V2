"""Local synthetic tests. No model download, GPU, Drive or private cases required."""
from pathlib import Path
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch
import io
import json
import sys
import tempfile
import time
import unittest
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
import execute as ex
import inputs
from inputs import d,worker
from journal import Journal,Lease,encode,digest
from test_package import example


def sample(stage,key):
    c,row = example(stage,key)
    c.update(target="unit.mp4",donor=None,candidates=list("abcde"),nearest="a",pilot=False,
             e12=True,exact_coverage=c["coverage"])
    if stage=="E12":
        for name,cells,info in d.perturbations(c["coverage"],c["idx"]):
            r = row["scores"][name]
            r.update(cells=cells.tolist(),cells_changed=int(sum(cells!=c["coverage"])),
                     mass=d.mass(cells,c["coverage"]),blur_fake_curve=[r["blur"]]*21,
                     blur_original_curve=[r["blur"]-r["paired_blur"]]*21)
    else:
        row["reference_ids"] = inputs.references(c)
        for r in row["scores"].values():
            r["alternatives"]["nearest"] = r["alternatives"]["draw0"]
            r["alternative_curves"] = {k:dict(score=v,curve=[v]*9,residual=0.)
                                       for k,v in r["alternatives"].items()}
    row.update(metrics=d.summarize_case(stage,row),weight="dummy",inputs=inputs.MANIFEST,
               mode="production",environment=dict(gpu="dummy"),seconds=1,peak_bytes=1,
               prediction_delta=0,max_coverage_error=0,check={})
    return c,row


class FakeEngine:
    def __init__(self,base,tmp,stage,progress,weights):
        self.stage=stage

    def score(self,c,pilot):
        _,row = sample(self.stage,c["case"])
        if pilot:
            row["check"] = {s:dict(repeat_delta=0.,historical_delta=0.) for s in ("fake","original")}
        return row


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.stage = "E13"
        self.key = ex.identity(self.stage,"a"*40)
        self.folder = self.root/self.stage
        self.folder.mkdir()
        self.cases = [sample(self.stage,k)[0] for k in ("a","b","c")]

    def manager(self,name):
        return Journal(self.folder,self.root/name,self.stage,self.key,self.cases,
                       lambda row,c:inputs.validate(row,c,self.stage,self.key,"dummy"))

    def row(self,k):
        row = sample(self.stage,k)[1]
        row.update(run=self.key)
        return row

    def test_stages_revisions_and_pilot_gate(self):
        self.assertNotEqual(self.key,ex.identity("E12","a"*40))
        self.assertNotEqual(self.key,ex.identity(self.stage,"b"*40))
        with self.assertRaises(ValueError):
            ex.identity("E11","a"*40)
        with self.assertRaisesRegex(ValueError,"pilot first"):
            ex.plan(self.cases,["a"],{},"production")
        self.assertEqual(ex.plan(self.cases,["a"],{"a"},"production"),self.cases[1:])

    def test_mutual_exclusion(self):
        with Lease(self.folder):
            with self.assertRaisesRegex(ValueError,"recent runtime"):
                with Lease(self.folder):
                    pass
            with Lease(self.root):
                pass
        with Lease(self.folder):
            pass

    def test_interrupted_after_save_before_snapshot(self):
        a = self.manager("one")
        a.save(self.row("a"))
        a.snapshot("PARTIAL",["a"])
        a.save(self.row("b"))
        b = self.manager("two")
        self.assertEqual(b.restore(),2)
        self.assertEqual(b.seen,a.seen)
        with self.assertRaisesRegex(ValueError,"already saved"):
            b.save(self.row("a"))
        with self.assertRaisesRegex(ValueError,"partial"):
            b.snapshot("COMPLETE",["a"])

    def test_reject_corruption_conflict_and_missing_progress(self):
        a = self.manager("one")
        a.save(self.row("a"))
        bad = self.row("a")
        bad["seconds"] = 9
        with self.assertRaisesRegex(ValueError,"Conflicting"):
            a.accept("a",encode(bad),digest(encode(bad)))
        with self.assertRaisesRegex(ValueError,"digest"):
            a.accept("b",b"wrong","0"*64)
        a.status.write_bytes(encode(dict(run=self.key,saved=3)))
        with self.assertRaisesRegex(ValueError,"Missing"):
            self.manager("next").restore()

    def test_invalid_alternative(self):
        c,r = sample("E13","a")
        r["scores"]["mask"]["alternative_curves"]["nearest"]["residual"] = .01
        with self.assertRaisesRegex(ValueError,"alternate"):
            inputs.validate(r,c,"E13",r["run"],"dummy")

    def test_invalid_perturbation(self):
        c,r = sample("E12","a")
        r["scores"]["base"]["cells"][0]+=1
        with self.assertRaisesRegex(ValueError,"corruption"):
            inputs.validate(r,c,"E12",r["run"],"dummy")

    def test_existing_inputs_only(self):
        with patch.object(worker,"get_pair",side_effect=AssertionError("Unexpected construction")):
            with self.assertRaisesRegex(ValueError,"prepared input"):
                inputs.pair({"dataset":"HiDF"},None,None)

    def test_flow(self):
        for stage in ("E12","E13"):
            folder = self.root/("flow"+stage)
            folder.mkdir()
            cases = [sample(stage,k)[0] for k in ("a","b","c")]
            with patch.object(inputs,"prepare",return_value=(cases,["a"],{"unit":"dummy"})):
                for index,mode in enumerate(("pilot","pilot","production","production")):
                    args = SimpleNamespace(stage=stage,mode=mode,hours=1,session="test",
                                           archive=None,revision="a"*40)
                    temp = folder/str(index)
                    temp.mkdir()
                    with Lease(folder) as lease, redirect_stdout(io.StringIO()):
                        progress = ex.Progress(stage,lease,time.monotonic(),1)
                        ex.execute(args,folder,temp,progress,FakeEngine)
                    with zipfile.ZipFile(folder/(stage+"-resume.zip")) as z:
                        state = json.loads(z.read("checkpoint.json"))
                        self.assertEqual(state["saved"],1 if mode=="pilot" else 3)
                        self.assertEqual("summary.json" in z.namelist(),mode=="production")
                        self.assertEqual(state["status"],"PILOT_PASS" if mode=="pilot" else "COMPLETE")
                    self.assertEqual(len(list((folder/"cases").glob("*.json"))),state["saved"])


if __name__=="__main__":
    unittest.main(verbosity=2)
