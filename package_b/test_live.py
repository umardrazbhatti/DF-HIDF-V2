"""Exercise the production controller with real child processes and synthetic cases."""
from contextlib import redirect_stdout
from pathlib import Path
import io
import json
import sys
import tempfile
import time
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design import atomic
from test_package import example
import live
import monitor
import run


# A tiny stand-in for the GPU process. Only these tests pass a substitute worker path.
CHILD = r"""
import sys,json,os,time
from pathlib import Path
cfg=json.loads(Path(sys.argv[1]).read_bytes())
sys.path.insert(0,cfg['library'])
from test_package import example
from design import atomic
def event(kind,**kw):
    print('@E11 '+json.dumps(dict(kind=kind,**kw)),flush=True)
folder=Path(cfg['dest'])
if cfg.get('broken') and os.environ['CUDA_VISIBLE_DEVICES']=='0':
    sys.exit(9)
event('ready',device='unit',test={'max_pixel_error':0.0})
for request in sys.stdin:
    key=request.strip()
    event('phase',step='fake ROAD',index=1,order='mask',total=9)
    if key=='always':
        event('error',case=key,error='isolated failure')
        sys.exit(1)
    marker=folder/'first_attempt'
    if key=='once' and not marker.exists():
        marker.touch()
        os._exit(5)
    if key=='fallback':
        event('fallback',label=key,residual=.00016606987628620118)
        event('resolved',label=key,residual=1e-14)
    _,row=example(key=key)
    row.update(run=cfg['run'],seconds=.1,peak_bytes=100)
    atomic(folder/'records'/(key+'.json'),row)
    if key=='after_write':
        os._exit(8)
    event('done',case=key)
"""


class ControllerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = root = Path(tmp.name)
        self.script = root/"child.py"
        self.script.write_text(CHILD,encoding="utf-8")
        self.work = root/"work"
        self.work.mkdir()
        self.dest = self.work/"trace_b_E11_test"
        (self.dest/"records").mkdir(parents=True)
        self.revision = "c"*40
        self.run_id = run.run_id("E11",self.revision)
        self.inputs = root/"inputs"
        self.inputs.mkdir()

    def session(self,keys,devices=("0","1"),broken=False):
        cases = [example(key=key)[0] for key in keys]
        job = dict(run=self.run_id,library=str(run.SRC),deadline=time.time()+60,
                   dest=str(self.dest),broken=broken)
        atomic(self.dest/"run.json",dict(run=self.run_id))
        return live.Controller(cases,{},self.path,self.work,self.dest,job,devices,time.time(),self.script)

    def execute(self,ctl):
        out = io.StringIO()
        with redirect_stdout(out):
            ctl.schedule()
            mode = "COMPLETE" if len(ctl.seen)==len(ctl.cases) else "REVIEW"
            ctl.save(mode)
        with zipfile.ZipFile(self.work/live.ARCHIVE) as z:
            self.assertIsNone(z.testzip())
            state = json.loads(z.read("checkpoint.json"))
            self.assertEqual(state["records"],ctl.seen)
            self.assertEqual("summary.json" in z.namelist(),state["complete"])
            self.assertEqual(json.loads(z.read("incidents.json")),ctl.errors)
        return state,out.getvalue()

    def test_process_exit_and_retry(self):
        ctl = self.session(["once","fallback","good","good2"])
        state,log = self.execute(ctl)
        self.assertTrue(state["complete"])
        self.assertEqual(ctl.attempts["once"],2)
        self.assertEqual(len(ctl.errors),1)
        self.assertEqual(ctl.fallbacks,ctl.resolved)
        self.assertEqual(ctl.resolved,1)
        self.assertIn("one clean retry",log)
        self.assertIn("ZIP updated",log)
        self.assertIn("direct solve verified",log)

    def test_defer_and_resume(self):
        ctl = self.session(["always","ok","ok2","ok3"])
        state,log = self.execute(ctl)
        self.assertFalse(state["complete"])
        self.assertEqual(state["unresolved"],["always"])
        self.assertEqual(ctl.attempts["always"],2)
        self.assertEqual(set(ctl.seen),{"ok","ok2","ok3"})
        self.assertIn("deferred",log)
        new = self.path/"resume"
        (new/"records").mkdir(parents=True)
        _,seen,_ = live.restored(self.work,self.inputs,new,ctl.cases,self.revision,3)
        self.assertEqual(set(seen),set(ctl.seen))
        with self.assertRaisesRegex(ValueError,"Only 3"):
            live.restored(self.work,self.inputs,new,ctl.cases,self.revision,4)

    def test_surviving_worker(self):
        ctl = self.session(["ok","ok2","ok3","ok4","ok5"],broken=True)
        state,_ = self.execute(ctl)
        self.assertTrue(state["complete"])
        self.assertEqual(ctl.devices[1].saved,5)
        self.assertTrue(ctl.errors)

    def test_exit_after_atomic_write(self):
        ctl = self.session(["after_write","ok"],devices=("0",))
        state,_ = self.execute(ctl)
        self.assertTrue(state["complete"])
        self.assertEqual(ctl.attempts["after_write"],1)

    def test_time_limit_keeps_checkpoint(self):
        ctl = self.session(["ok"])
        ctl.limit = time.time()-1
        ctl.schedule()
        ctl.save("PARTIAL")
        self.assertFalse(ctl.attempts)
        self.assertEqual(json.loads((self.work/live.STATUS).read_bytes())["pending"],1)
        self.assertFalse((self.dest/"summary.json").exists())

    def test_progress_and_log_capture(self):
        ctl = self.session(["test"])
        ctl.devices[0].phase = "1/11 mask <fake>"
        state = ctl.state()
        self.assertIn("1/11 mask &lt;fake&gt;",monitor.panel(state))
        script = self.path/"stream.py"
        script.write_text("print('started',flush=True)\nprint('saved',flush=True)",encoding="utf8")
        with redirect_stdout(io.StringIO()) as captured:
            code = monitor.follow([sys.executable,"-I","-B",str(script)],self.work)
        self.assertEqual(code,0)
        self.assertIn("started\nsaved",captured.getvalue())
        self.assertIn("started\nsaved",(self.work/live.HISTORY).read_text(encoding="utf8"))

    def test_stale_worker_isolated(self):
        ctl = self.session(["a","b"])
        w = ctl.devices[0]
        w.key = ctl.todo.popleft()
        ctl.attempts[w.key] += 1
        ctl.fault(w,"Simulated stalled worker")
        self.assertEqual(list(ctl.todo),["a","b"])
        self.assertEqual(len(ctl.errors),1)
        self.assertFalse(w.offline)
        self.assertFalse(ctl.devices[1].offline)

    def test_recovery_revision(self):
        ctl = self.session(["a","b"])
        _,row = example(key="a")
        row["run"] = run.run_id("E11",run.RECOVERY_E11)
        atomic(self.dest/"records/a.json",row)
        run.checkpoint(self.dest,self.inputs,ctl.cases,"E11",row["run"],{},True)
        new = self.path/"new"
        (new/"records").mkdir(parents=True)
        _,seen,counts = live.restored(self.inputs,new,new,ctl.cases,self.revision,1)
        self.assertEqual(len(seen),1)
        self.assertEqual(counts[run.RECOVERY_E11],1)
        self.assertEqual((new/"records/a.json").read_bytes(),(self.dest/"records/a.json").read_bytes())


if __name__=="__main__":
    unittest.main(verbosity=2)
