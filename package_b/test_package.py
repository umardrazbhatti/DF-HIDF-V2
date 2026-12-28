"""Offline tests with synthetic cases. No private assets or GPU are required."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis
import design as d
import run
import worker
import direct


def example(stage="E11", key="a"):
    case = dict(case=key, detector="unit", control="test", method="mock", idx=0,
                dataset="HiDF",prob=.9,p_original=.2,threshold=.5,
                group="x", block=1, coverage=list(range(49)), maps=dict.fromkeys((*d.METHODS,"center")))
    row = dict(run=run.run_id(stage,"0"*40),stage=stage,scores={},seed=3000,
               prob=.9,p_original=.2,coverage=case["coverage"],
               **{k:case[k] for k in ("case","detector","control","method","idx","group")})
    def item(i):
        x = .4+.01*i
        z = .1+.02*i
        return dict(mass=i/20,order=str(i),ordinary=x,paired=x-z,blur=x,paired_blur=x-z,restore=x,
                    fake=dict(score=x,curve=[x]*9,residual=0.),original=dict(score=z,curve=[z]*9,residual=0.))
    if stage=="E12":
        for i,(name,m,meta) in enumerate(d.perturbations(case["coverage"],0)):
            v = item(i)
            v.update(meta,cells_changed=i)
            row["scores"][name] = v
    else:
        names = ["mask",*d.REFS]
        if stage!="E13":
            names.extend(case["maps"])
        for i,name in enumerate(names):
            v = item(i)
            if stage=="E13":
                v["alternatives"] = dict(draw0=.1,draw1=.2,draw2=.3,nearest=.4)
            row["scores"][name] = v
    row["metrics"] = d.summarize_case(stage,row)
    return case,row


class Tests(unittest.TestCase):
    def test_rank(self):
        self.assertIsNone(d.spearman([1,1,1],[1,2,3]))
        self.assertIsNone(d.spearman([1,2],[1,2]))
        self.assertAlmostEqual(d.spearman([1,1,3],[3,3,1]),-1.)
        self.assertAlmostEqual(d.spearman([1,1,3],[1,2,3]),np.sqrt(.75))

    def test_mass(self):
        self.assertIsNone(d.mass(np.zeros(49),np.ones(49)))
        self.assertEqual(d.mass([-1,2]+[0]*47,[0,.3]+[0]*47),.3)
        with self.assertRaises(ValueError):
            d.mass(np.full(49,np.nan),np.zeros(49))

    def test_selection(self):
        cases = [dict(case=str(i),pilot=i==0,e12=i<2,dataset="HiDF" if i==2 else "FF++")
                 for i in range(3)]
        self.assertEqual([len(d.selected(cases,s)) for s in d.STAGES],[1,2,2,1])
        with self.assertRaises(ValueError):
            d.selected(cases*2,"pilot")

    def test_changes(self):
        x = np.arange(49)
        batch = list(d.perturbations(x,0))
        self.assertEqual(len(batch),19)
        for (name,m,meta),(_,n,_) in zip(batch,d.perturbations(x,0)):
            np.testing.assert_array_equal(np.sort(m),x)
            np.testing.assert_array_equal(m,n)
            if meta["family"]=="shuffle":
                self.assertEqual(np.sum(m!=x),round(49*meta["level"]/100))

    def test_e11(self):
        c,r = example()
        run.validate(r,c,"E11",r["run"])
        self.assertAlmostEqual(analysis.measurements("E11",r)["delta"],2.)
        for k in d.METHODS:
            r["scores"][k]["order"] = "same"
        self.assertIsNone(analysis.measurements("E11",r)["delta"])

    def test_e12(self):
        c,r = example("E12")
        run.validate(r,c,"E12",r["run"])
        m = analysis.measurements("E12",r)
        for k in ("shift","shuffle"):
            self.assertAlmostEqual(m[k+"_delta"],2.)
            self.assertAlmostEqual(m[k+"_paired_minus_paired_blur"],0.)
            self.assertEqual(m[k+"_ordinary_reversals"],1.)
            self.assertEqual(m[k+"_paired_reversals"],0.)
        self.assertEqual(m["shift_valid_repeats"],4)
        self.assertEqual(m["shuffle_valid_repeats"],2)

    def test_e13(self):
        c,r = example("E13")
        run.validate(r,c,"E13",r["run"])
        m = analysis.measurements("E13",r)
        self.assertAlmostEqual(m["random_ordinary"],-.01)
        self.assertAlmostEqual(m["random_paired"],.01)
        self.assertAlmostEqual(m["random_change"],.02)
        self.assertAlmostEqual(m["mask_scrambled_change"],.06)

    def test_intervals(self):
        samples = [(i,dict(m=i,missing=None)) for i in range(20)]+[(0,dict(m=0))]
        m = analysis.estimates(samples,512)
        self.assertEqual(m["m"]["groups"],20)
        self.assertEqual(m["m"]["estimate"],190/21)
        self.assertIsNone(m["missing"]["estimate"])
        self.assertIsNone(analysis.estimates(samples[:19])["m"]["ci95"])
        draws = np.random.default_rng(0).integers(20,size=(512,20))
        x = draws.sum(1)/(20+(draws==0).sum(1))
        np.testing.assert_allclose(m["m"]["ci95"],np.percentile(x,[2.5,97.5]))

    def test_order_integrity(self):
        a = np.arange(224*224)
        self.assertEqual(worker.order_digest(a),worker.order_digest(a.astype(np.int32)))
        self.assertNotEqual(worker.order_digest(a),worker.order_digest(a[::-1]))
        for f in d.FRACTIONS:
            k = round(len(a)*f)
            keep = np.ones(len(a),bool)
            order = np.random.default_rng(10).permutation(a)
            keep[order[:k]] = False
            np.testing.assert_array_equal(keep,np.argsort(order)>=k)

    def test_incompatible_or_incomplete(self):
        c,r = example()
        with self.assertRaises(ValueError):
            run.validate(r,c,"E11","wrong")
        r["scores"].pop("mask")
        with self.assertRaises(ValueError):
            run.validate(r,c,"E11",r["run"])

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            dest = work/"first"
            new = work/"second"
            (new/"records").mkdir(parents=True)
            c,r = example()
            other,q = example(key="b")
            cases = [c,other]
            d.atomic(dest/"records/a.json",r)
            seen = {}
            self.assertFalse(run.checkpoint(dest,work,cases,"E11",r["run"],seen,True))
            self.assertFalse((dest/"summary.json").exists())
            self.assertEqual(run.recover(work,new,new,cases,"E11",r["run"]),seen)
            with self.assertRaises(ValueError):
                run.recover(work,new,new,cases,"E11","bad")
            d.atomic(new/"records/b.json",q)
            self.assertTrue(run.checkpoint(new,work,cases,"E11",r["run"],seen,True))
            with zipfile.ZipFile(work/"trace-b-e11-resume.zip") as z:
                self.assertEqual(json.loads(z.read("summary.json"))["cases"],2)
            (dest/"records/a.json").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                run.recover(work,new,new,cases,"E11",r["run"])

    def test_direct_system(self):
        rng = np.random.default_rng(173)
        for h,w in [(3,4),(7,7),(8,11)]:
            x = rng.random((6,h,w),dtype=np.float32)
            x[0] = 0
            x[1] = .5
            x[2] *= 1e-13
            for keep_count in (1, h*w//2, h*w-1):
                keep = rng.permutation(h*w).reshape(h,w)<keep_count
                y,err = direct.solve(keep,x,dense=True)
                self.assertLess(err,1e-10)
                np.testing.assert_array_equal(x[:,keep],y[:,keep])
                for i,j in zip(*np.where(~keep)):
                    total = np.zeros(len(x))
                    weight = 0
                    for a in range(max(0,i-1),min(h,i+2)):
                        for b in range(max(0,j-1),min(w,j+2)):
                            if (i,j)==(a,b):
                                continue
                            scale = 1 if a!=i and b!=j else 2
                            total += scale*y[:,a,b]
                            weight += scale
                    np.testing.assert_allclose(y[:,i,j],total/weight,atol=1e-7)
        with self.assertRaises(ValueError):
            direct.solve(np.zeros((3,4),bool),np.zeros((3,3,4)),dense=True)

    def test_sparse_reference(self):
        try:
            import scipy
        except ImportError:
            self.skipTest("Sparse runner is checked on the Kaggle image")
        rng = np.random.default_rng(751)
        keep = rng.random((9,10))<.24
        x = rng.random((48,9,10),dtype=np.float32)
        a,err = direct.solve(keep,x)
        b,_ = direct.solve(keep,x,dense=True)
        np.testing.assert_allclose(a,b,atol=1e-7)
        self.assertLess(err,1e-10)

    def test_fallback_threshold(self):
        c,r = example()
        value = r["scores"]["mask"]["fake"]
        value["residual"] = .00016606987628620118
        with self.assertRaises(ValueError):
            run.validate(r,c,"E11",r["run"])
        value.update(initial_residual=value["residual"],solver="direct_float64",residual=1e-13,
                     fraction_residuals=[1e-13]*9)
        run.validate(r,c,"E11",r["run"])
        value["fraction_residuals"][1] = 2e-6
        with self.assertRaises(ValueError):
            run.validate(r,c,"E11",r["run"])

    def test_mixed_revision_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = run.run_id("E11",run.PREVIOUS_E11)
            c,r = example()
            other,q = example(key="b")
            new = q["run"]
            cases = [c,other]
            r["run"] = old
            source = root/"source"
            d.atomic(source/"records/a.json",r)
            original = (source/"records/a.json").read_bytes()
            backup = root/"backup"
            backup.mkdir()
            run.checkpoint(source,backup,cases,"E11",old,{},True,True)
            nxt = root/"next"
            (nxt/"records").mkdir(parents=True)
            seen = run.recover(backup,root,nxt,cases,"E11",new)
            self.assertEqual(set(seen),{"a"})
            self.assertEqual((nxt/"records/a.json").read_bytes(),original)
            d.atomic(nxt/"records/b.json",q)
            target = root/"target"
            target.mkdir()
            self.assertTrue(run.checkpoint(nxt,target,cases,"E11",new,seen,True))
            third = root/"again"
            (third/"records").mkdir(parents=True)
            self.assertEqual(run.recover(target,root,third,cases,"E11",new),seen)
            self.assertFalse(run.compatible(old,"E12",new))
            self.assertFalse(run.compatible(run.run_id("E11","1"*40),"E11",new))
            r["prob"] = .001
            with self.assertRaises(ValueError):
                run.validate(r,c,"E11",new)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            run.prepare(Path(__file__))


if __name__=="__main__":
    unittest.main(verbosity=2)
