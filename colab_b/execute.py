"""One evaluation stage per private Colab runtime. No calls into the E11 controller."""
from pathlib import Path
import argparse
import json
import re
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import inputs
from inputs import d, run, require, worker
from journal import Journal, Lease, digest, encode, publish

RESERVE = 12*60


def stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S UTC",time.gmtime())


def duration(seconds):
    seconds = int(max(0,seconds))
    return f"{seconds//3600:02}:{seconds//60%60:02}:{seconds%60:02}"


def identity(stage,revision):
    require(stage in ("E12","E13") and re.fullmatch("[0-9a-f]{40}",revision),"Invalid stage or revision")
    return digest(encode(dict(stage=stage,revision=revision,inputs=inputs.MANIFEST,policy=d.POLICY)))


def plan(cases,pilot,seen,mode):
    allowed = set(pilot)
    if mode=="production":
        require(allowed<=set(seen),"Run the pilot first and check its saved report.")
    return [c for c in cases if c["case"] not in seen and
            (mode=="production" or c["case"] in allowed)]


class Progress:
    def __init__(self,stage,lease,start,hours):
        self.stage,self.lease,self.start = stage,lease,start
        self.end = start+hours*3600
        self.phase = "preparing"
        self.key = "-"
        self.touched = time.monotonic()
        self.last_order = None
        self.done = self.restored = self.retries = self.resolved = 0
        self.stop = threading.Event()
        self.error = None

    def log(self,text):
        print(f"[{stamp()}] {self.stage} | {text}",flush=True)

    def status(self):
        now = time.monotonic()
        elapsed = now-self.start
        new = self.done-self.restored
        rate = 3600*new/max(1,elapsed)
        total = run.COUNTS[self.stage]
        eta = duration(3600*(total-self.done)/rate) if new>=2 else "warming up"
        return (f"{self.done}/{total} saved | +{new} | {rate:.2f} cases/h | "
                f"elapsed {duration(elapsed)} | session left {duration(self.end-now)} | "
                f"stage ETA {eta} | {self.key} | {self.phase}")

    def event(self,kind,**info):
        self.touched = time.monotonic()
        self.guard()
        if kind=="phase":
            self.phase = info["step"]
            if "order" in info:
                label = f"{info['index']}/{19 if self.stage=='E12' else 4} {info['order']}"
                self.phase = label+" "+self.phase
                if self.last_order!=label:
                    self.last_order = label
                    self.log(f"{self.key} | {label}")
        elif kind in ("fallback","resolved"):
            self.retries += int(kind=="fallback")
            self.resolved += int(kind=="resolved")
            self.log(f"{self.key} | {kind} {info['label']} | residual {info['residual']:.6g}")

    def guard(self):
        if self.error:
            raise RuntimeError("Drive session check failed") from self.error

    def beat(self):
        while not self.stop.wait(60):
            try:
                self.lease.check()
                self.log(self.status())
                if time.monotonic()-self.touched>900:
                    self.log("No new phase for 15 min. Check the latest step and Drive status.")
            except Exception as e:
                self.error = e
                self.log("Heartbeat stopped: "+str(e))
                return

    def __enter__(self):
        self.thread = threading.Thread(target=self.beat,daemon=True)
        self.thread.start()
        return self

    def __exit__(self,*args):
        self.stop.set()
        self.thread.join(timeout=10)


def setup(base,tmp,progress):
    import torch
    require(torch.cuda.is_available(),"Choose a GPU runtime. CPU verification uses MODE = 'check'.")
    packages = tmp/"packages"
    progress.log("Installing pinned helper packages in temporary storage")
    run.setup(packages)
    sys.path[:0] = [str(packages),str(base/"engine")]
    import cv2, torchvision, scipy, timm
    from tracedf import audit
    from tracedf.data import FaceCropper
    import direct
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(13031)
    torch.backends.cudnn.benchmark = False
    require(tuple(audit.ROAD_FRACTIONS)==d.FRACTIONS,"Deletion grid changed")
    worker.torch,worker.audit = torch,audit
    worker.get_pair,worker.event = inputs.pair,progress.event
    check = direct.smoke_test(torch,audit)
    info = dict(torch=str(torch.__version__),python=sys.version.split()[0],cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0),gpu_bytes=torch.cuda.get_device_properties(0).total_memory,
                scipy=scipy.__version__,timm=timm.__version__,cv2=cv2.__version__,
                torchvision=str(torchvision.__version__),numpy=inputs.np.__version__,
                fractions=list(d.FRACTIONS),direct_check=check)
    progress.log(f"{info['gpu']} | torch {info['torch']} | CUDA {info['cuda']} | "
                 f"ROAD self-test passed | pixel error {check['max_pixel_error']:.3g}")
    return info


class Engine:
    def __init__(self,base,tmp,stage,progress,weights):
        self.base,self.stage,self.progress,self.weights = base,stage,progress,weights
        self.cache = tmp/"cache"
        self.cache.mkdir()
        self.det = None
        self.current = None
        self.info = setup(base,tmp,progress)
        self.original_remove = worker.remove
        def timed_remove(det,clip,order,seed,label=""):
            progress.phase = label+" ROAD"
            progress.touched = time.monotonic()
            progress.guard()
            return self.original_remove(det,clip,order,seed,label)
        worker.remove = timed_remove

    def score(self,c,pilot):
        import gc
        import torch
        name = c["detector"]
        started = time.monotonic()
        if name!=self.current:
            self.det = None
            gc.collect()
            torch.cuda.empty_cache()
            self.progress.phase = "loading "+name
            self.progress.log("Loading and checking weights for "+name)
            self.det,h = worker.load_detector(name,self.base,self.cache)
            require(h==self.weights[name],"Unexpected weights for "+name)
            self.current = name
        setup_seconds = time.monotonic()-started
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            row = worker.evaluate(self.det,c,self.base,self.cache,self.stage,False)
            if pilot:
                self.progress.log("Repeating the first ordering on both clips")
                x,z,cov,seed,_ = inputs.pair(c,self.base,self.cache)
                name0,order,_ = next(worker.orders_for(self.det,c,x,cov,self.stage))
                first = row["scores"][name0]
                for side,clip in (("fake",x),("original",z)):
                    repeated = worker.remove(self.det,clip,order,seed,c["case"]+" repeat "+side)
                    err = max(abs(a-b) for a,b in zip(repeated["curve"],first[side]["curve"]))
                    require(err<=d.TOL_CURVE, f"Repeat failed on {side} with difference {err}")
                    old = max(abs(a-b) for a,b in zip(first[side]["curve"],c["mask_"+side]))
                    row["check"][side] = dict(repeat_delta=err,historical_delta=old)
                    self.progress.log(f"{side} | repeat difference {err:.6g} | archive difference {old:.6g}")
        torch.cuda.synchronize()
        row.update(environment=self.info,weight=self.weights[name],operator_setup=setup_seconds,
                   seconds=time.monotonic()-started,peak_bytes=torch.cuda.max_memory_allocated(),
                   detector=name,control=c["control"],method=c["method"],group=c["group"])
        return row


def execute(args,folder,tmp,progress,engine=Engine):
    start = progress.start
    stage,mode = args.stage,args.mode
    key = identity(stage,args.revision)
    base = tmp/"private"
    cases,pilot,weights = inputs.prepare(args.archive,base,stage)
    def verify(row,c):
        inputs.validate(row,c,stage,key,weights[c["detector"]])
    journal = Journal(folder,tmp,stage,key,cases,verify)
    progress.phase = "verifying earlier cases"
    progress.done = progress.restored = journal.restore()
    progress.log(f"Restored {progress.done} verified {stage} cases, {len(cases)-progress.done} pending")
    details = dict(revision=args.revision,manifest=inputs.MANIFEST,session=args.session)
    if mode=="check":
        progress.log("CPU checks passed. No scoring requested.")
        return
    todo = plan(cases,pilot,journal.seen,mode)
    progress.log(f"{mode.upper()} | {len(todo)} queued | {len(pilot)} pilot cases | "
                 f"session target {args.hours:g} h | 12 min reserve")
    if len(journal.seen)==len(cases) and (folder/"summary.json").exists():
        progress.log("Stage already complete. No scoring requested.")
        return
    def save_state(result):
        progress.guard()
        progress.lease.check()
        journal.snapshot(result,pilot,**details)
        progress.log(f"{result} | {progress.status()} | checkpoint {journal.latest}")

    try:
        if todo:
            runner = engine(base,tmp,stage,progress,weights)
            for i,c in enumerate(todo):
                if time.monotonic()>=progress.end-RESERVE:
                    break
                progress.guard()
                progress.lease.check()
                progress.key,progress.last_order = c["case"],None
                progress.touched = time.monotonic()
                progress.log(f"START {i+1}/{len(todo)} | {progress.key} | {c['method']}")
                row = runner.score(c,mode=="pilot")
                row.update(stage=stage,run=key,inputs=inputs.MANIFEST,revision=args.revision,
                           session=args.session,mode=mode)
                progress.guard()
                progress.lease.check()
                journal.save(row)
                progress.done = len(journal.seen)
                progress.phase = "saved"
                progress.log(f"SAVED {progress.done}/{len(cases)} | {progress.key} | "
                             f"{row['seconds']:.1f}s | peak {row['peak_bytes']/2**30:.2f} GiB | "
                             f"Drive verified | direct solves {progress.resolved}/{progress.retries}")
                journal.update("RUNNING",pilot,**details)
                if progress.done%10==0:
                    save_state("RUNNING")
        if len(journal.seen)==len(cases):
            progress.phase = "summarizing complete stage"
            report = run.summary(stage,cases,tmp)
            report.update(revision=args.revision,run=key,inputs=inputs.MANIFEST)
            (tmp/"summary.json").write_bytes(encode(report))
            save_state("COMPLETE")
            publish(folder/"summary.json",encode(report))
        elif mode=="pilot" and set(pilot)<=set(journal.seen):
            pilot_rows = [json.loads((journal.records/(k+".json")).read_bytes()) for k in pilot]
            timings = [dict(case=r["case"],seconds=r["seconds"],peak_bytes=r["peak_bytes"],
                            prediction_delta=r["prediction_delta"],coverage_delta=r["max_coverage_error"],
                            checks=r["check"],gpu=r["environment"]["gpu"]) for r in pilot_rows]
            publish(folder/"pilot.json",encode(dict(stage=stage,run=key,revision=args.revision,cases=timings)))
            save_state("PILOT_PASS")
            progress.log("Pilot verified. Review pilot.json, then choose production in the same notebook.")
        else:
            save_state("PARTIAL")
            progress.log("Use the same mode in the next session. Saved cases will be skipped.")
    except BaseException:
        progress.log("STOPPED | "+progress.key+" | "+progress.phase)
        try:
            save_state("STOPPED")
        except Exception as exc:
            progress.log("Snapshot could not be confirmed. Preserve Drive case files. "+str(exc))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--stage",choices=["E12","E13"],required=True)
    parser.add_argument("--mode",choices=["check","pilot","production"],required=True)
    parser.add_argument("--revision",required=True)
    parser.add_argument("--hours",type=float,required=True)
    parser.add_argument("--session",required=True)
    args = parser.parse_args()
    require(.5<=args.hours<=11,"Use 0.5 to 11 hours")
    require(re.fullmatch("[a-zA-Z0-9_-]+",args.session),"Invalid session")
    args.archive = args.root/"inputs"/inputs.BUNDLE
    folder = args.root/"runs"/args.stage
    folder.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    with Lease(folder) as lease, Progress(args.stage,lease,start,args.hours) as progress:
        progress.log(f"Starting {args.mode} | {args.revision} | separate Drive journal {folder}")
        with tempfile.TemporaryDirectory(prefix="trace-eval-") as tmp:
            execute(args,folder,Path(tmp),progress)


if __name__=="__main__":
    main()
