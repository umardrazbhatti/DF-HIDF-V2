"""Synthetic restart checks for a reviewed input correction."""
from pathlib import Path
import io
import json
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crop_review as cr
from design import atomic, sha
import live
import run
from test_package import example


class ReviewedCropTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        self.input = root/"input"
        self.work = root/"work"
        self.dest = root/"dest"
        for path in (self.input,self.work,self.dest/"records"):
            path.mkdir(parents=True)
        self.payload = root/"bundle.bin"
        self.asset = "hidf/sample_T16.npy"
        data = io.BytesIO()
        np.save(data,np.zeros((16,224,224,3),dtype=np.uint8))
        self.pixels = data.getvalue()
        with zipfile.ZipFile(self.payload,"w") as z:
            z.writestr(self.asset,b"cached")
        self.spec = dict(format=1,stage="E11",bundle=run.INPUT,asset=self.asset,
                         cached=cr.digest(b"cached"),replacement=cr.digest(self.pixels),cases=["b"])
        self.cases = []
        for key,source in (("a","previous"),("b","sample"),("c","elsewhere")):
            case,_ = example(key=key)
            self.cases.append(dict(case,target=source+".mp4",donor=None,candidates=[]))
        _,row = example(key="a")
        row["run"] = run.run_id("E11",run.LIVE_E11)
        p = self.dest/"records/a.json"
        atomic(p,row)
        self.seen = {"a":sha(p)}
        self.spec.update(previous_count=1,previous_sha256=cr.digest(
            json.dumps(self.seen,sort_keys=True,separators=(",",":")).encode()))
        raw = json.dumps(self.spec).encode()
        (self.input/cr.MANIFEST).write_bytes(raw)
        (self.input/cr.CROP).write_bytes(self.pixels)
        pin = patch.object(cr,"REVIEW",cr.digest(raw))
        pin.start()
        self.addCleanup(pin.stop)
        self.current = run.run_id("E11","c"*40)

    def prepare(self,base=None):
        return cr.prepare(self.input,self.work,self.payload,base,self.cases,self.dest)

    def test_checked_private_copy(self):
        base = self.root/"unpacked"
        (base/"hidf").mkdir(parents=True)
        (base/self.asset).write_bytes(b"cached")
        self.assertEqual(self.prepare(base),self.spec)
        self.assertEqual((base/self.asset).read_bytes(),self.pixels)
        with zipfile.ZipFile(self.payload) as z:
            self.assertEqual(z.read(self.asset),b"cached")
        self.assertEqual(cr.prioritize(["c","b","a"],["b"]),["b","c","a"])

    def test_damaged_or_unexpected(self):
        self.cases[0]["donor"] = "sample.mp4"
        with self.assertRaisesRegex(ValueError,"donor"):
            self.prepare()
        (self.input/cr.CROP).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError,"Damaged"):
            self.prepare()
        (self.input/cr.MANIFEST).write_bytes(b"untrusted")
        with self.assertRaisesRegex(ValueError,"manifest"):
            self.prepare()

    def test_prior_records_and_crop_binding(self):
        spec = self.prepare()
        cr.verify_previous(spec,self.seen,self.dest,self.current)
        with self.assertRaisesRegex(ValueError,"missing or changed"):
            cr.verify_previous(spec,{},self.dest,self.current)
        _,row = example(key="b")
        row["run"] = self.current
        with self.assertRaisesRegex(ValueError,"replacement"):
            run.validate(row,self.cases[1],"E11",self.current)
        row.update(crop_sha256=spec["replacement"],crop_review=cr.REVIEW)
        run.validate(row,self.cases[1],"E11",self.current)
        row["run"] = run.run_id("E11",run.LIVE_E11)
        with self.assertRaisesRegex(ValueError,"replacement"):
            run.validate(row,self.cases[1],"E11",self.current)

    def test_second_restart(self):
        spec = self.prepare()
        job = dict(run=self.current,deadline=time.time()+60,review=spec,crop_review=cr.REVIEW)
        atomic(self.dest/"run.json",job)
        _,row = example(key="b")
        row.update(run=self.current,crop_sha256=spec["replacement"],crop_review=cr.REVIEW)
        p = self.dest/"records/b.json"
        atomic(p,row)
        self.seen["b"] = sha(p)
        ctl = live.Controller(self.cases,self.seen,self.root,self.work,self.dest,job,[],time.time())
        ctl.save("PARTIAL")
        nxt = self.root/"next"
        (nxt/"records").mkdir(parents=True)
        reviewed = cr.prepare(self.work,nxt,self.payload,None,self.cases,nxt)
        key,seen,_ = live.restored(self.work,nxt,nxt,self.cases,"c"*40,2)
        cr.verify_previous(reviewed,seen,nxt,key)
        self.assertEqual(seen,self.seen)
        self.assertEqual(list(ctl.todo),["c"])


if __name__=="__main__":
    unittest.main(verbosity=2)
