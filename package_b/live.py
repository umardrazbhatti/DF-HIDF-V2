"""E11 progress, case isolation and verified rolling checkpoints for private Kaggle sessions."""
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from queue import Queue, Empty
from threading import Thread
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run
import crop_review
from design import POLICY, atomic, require, selected, sha

ARCHIVE = "trace-b-e11-resume.zip"
STATUS = "e11-status.json"
HISTORY = "e11-progress.log"
DETAILED = "e11-events.jsonl"
STALL = 15*60
RESERVE = 10*60


def clock():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def duration(seconds):
    if seconds is None:
        return "warming up"
    minutes, sec = divmod(max(0,int(seconds)),60)
    return f"{minutes//60:02d}:{minutes%60:02d}:{sec:02d}"


def print_line(text):
    print(f"[{clock()}] {text}",flush=True)


def stop_process(p):
    if p.poll() is None:
        try:
            p.terminate()
            p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    if p.stdin:
        try:
            p.stdin.close()
        except OSError:
            pass


class Worker:
    """One isolated subprocess and one active assignment per visible GPU."""
    def __init__(self,device):
        self.device = device
        self.proc = None
        self.ready = self.offline = False
        self.key = None
        self.failures = self.saved = 0
        self.phase = "waiting"
        self.since = self.last = time.time()
        self.peak = None
        self.generation = 0

    def start(self,controller):
        self.generation += 1
        name = f"device{self.device}-{self.generation}"
        config = controller.scratch/(name+".json")
        # Isolate a restarted worker from a partial model download or crop cache.
        atomic(config,dict(controller.job,cache=str(controller.scratch/name),repeat=[],live=True))
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=self.device,OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",TRACE_ROAD_MAX_ITER="6000")
        self.phase = "starting"
        self.ready = False
        self.since = self.last = time.time()
        self.proc = p = subprocess.Popen(
            [sys.executable,"-I","-B","-u",str(controller.script),str(config)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            env=env,text=True,encoding="utf-8",errors="replace",bufsize=1)
        self.messages = q = Queue()
        def pump():
            with p.stdout:
                for line in p.stdout:
                    q.put(line.rstrip())
            q.put(None)
        Thread(target=pump,daemon=True).start()

    def close(self):
        if self.proc:
            stop_process(self.proc)
        self.proc = None
        self.ready = False

    def view(self,now):
        return dict(gpu=self.device,case=self.key,phase=self.phase,seconds=int(now-self.since),
                    idle=int(now-self.last),saved=self.saved,peak_gib=self.peak)


class Controller:
    def __init__(self,cases,seen,scratch,work,folder,job,devices,start,script=None):
        self.cases,self.seen,self.scratch = cases,seen,scratch
        self.work,self.folder,self.job = work,folder,job
        self.script = script or run.SRC/"worker.py"
        self.lookup = {c["case"]:c for c in cases}
        self.todo = deque(k for k in self.lookup if k not in seen)
        if job.get("review"):
            self.todo = deque(crop_review.prioritize(self.todo,job["review"]["cases"]))
        self.devices = [Worker(str(device)) for device in devices]
        self.restored = len(seen)
        self.started = start
        self.attempts = Counter()
        self.errors = []
        self.fallbacks = self.resolved = 0
        self.blocked = set()
        self.last_zip = None
        self.notices = deque(maxlen=6)
        self.saved_by_model = Counter(self.lookup[k]["detector"] for k in seen)
        self.totals = Counter(c["detector"] for c in cases)
        self.limit = job["deadline"]
        self.last_beat = self.last_view = 0

    def log(self,text):
        self.notices.append(text)
        print_line(text)

    def event(self,w,info):
        with (self.folder/DETAILED).open("a",encoding="utf8") as file:
            file.write(json.dumps(dict(utc=clock(),gpu=w.device,case=w.key,event=info))+"\n")

    def state(self,mode="RUNNING"):
        now = time.time()
        elapsed = now-self.started
        done,total = len(self.seen),len(self.cases)
        new = done-self.restored
        rate = 3600*new/max(1,elapsed) if new>=2 else None
        return dict(utc=clock(),mode=mode,done=done,total=total,restored=self.restored,
                    new=new,pending=total-done,percent=100*done/total,elapsed=int(elapsed),
                    remaining=max(0,int(self.limit+RESERVE-now)),rate=rate,
                    eta=(total-done)*3600/rate if rate else None,checkpoint=self.last_zip,
                    fallbacks=self.fallbacks,resolved=self.resolved,failures=len(self.errors),
                    unresolved=sorted(self.blocked),events=list(self.notices),
                    models={m:[self.saved_by_model[m],v] for m,v in self.totals.items()},
                    devices=[w.view(now) for w in self.devices])

    def show(self,mode="RUNNING",force=False):
        now = time.time()
        if not force and now-self.last_view<4:
            return
        state = self.state(mode)
        atomic(self.work/STATUS,state)
        self.last_view = now
        if force or now-self.last_beat>=60:
            self.last_beat = now
            rate = f"{state['rate']:.1f}/h" if state["rate"] else "warming up"
            places = " | ".join(f"GPU {x['gpu']} {x['case'] or '-'} {x['phase']}"
                                for x in state["devices"])
            print_line(f"{mode} {state['done']}/{state['total']} ({state['percent']:.2f}%)"
                       f" | +{state['new']} | {rate} | session left {duration(state['remaining'])}"
                       f" | deferred {len(self.blocked)} | {places}")

    def save(self,mode="RUNNING"):
        complete = mode=="COMPLETE"
        require(not complete or len(self.seen)==len(self.cases), "Incomplete scientific stage")
        state = dict(stage="E11",run=self.job["run"],input_sha=run.INPUT,records=self.seen,
                     expected=len(self.cases),completed=len(self.seen),complete=complete,
                     failed=mode=="STOPPED" or bool(self.blocked),status=mode,
                     unresolved=sorted(self.blocked),saved_utc=clock())
        if self.job.get("review"):
            state["crop_review"] = crop_review.REVIEW
        atomic(self.folder/"checkpoint.json",state)
        atomic(self.folder/"incidents.json",self.errors)
        if complete:
            atomic(self.folder/"summary.json",run.summary("E11",self.cases,self.folder))
        target = self.work/ARCHIVE
        tmp = self.folder/"rolling.part"
        # The old ZIP stays usable until its replacement has been written and checked.
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
            if self.job.get("review"):
                for name,expected in ((crop_review.MANIFEST,crop_review.REVIEW),
                                      (crop_review.CROP,self.job["review"]["replacement"])):
                    raw = (self.folder/name).read_bytes()
                    require(crop_review.digest(raw)==expected,"Changed review file")
                    archive.writestr(name,raw,compress_type=zipfile.ZIP_STORED)
            for name in ("run.json","checkpoint.json","incidents.json",DETAILED,"summary.json","gpu-check.json"):
                p = self.folder/name
                if p.is_file():
                    archive.write(p,name)
            if (self.work/HISTORY).is_file():
                archive.write(self.work/HISTORY,HISTORY)
            archive.writestr(STATUS,json.dumps(dict(self.state(mode),checkpoint=state["saved_utc"])))
            for key,digest in self.seen.items():
                raw = (self.folder/"records"/(key+".json")).read_bytes()
                require(hashlib.sha256(raw).hexdigest()==digest,"Record changed since validation")
                archive.writestr("records/"+key+".json",raw)
        with zipfile.ZipFile(tmp) as archive:
            require(json.loads(archive.read("checkpoint.json"))==state,"Archive verification failed")
            if mode!="RUNNING":
                require(archive.testzip() is None,"Final archive CRC failed")
        os.replace(tmp,target)
        self.last_zip = state["saved_utc"]
        self.show(mode,force=mode!="RUNNING")

    def accept(self,w):
        key = w.key
        path = self.folder/"records"/(key+".json")
        row = json.loads(path.read_bytes())
        require(row["run"]==self.job["run"], "Unexpected current worker revision")
        if self.job.get("review"):
            require(row.get("crop_review")==crop_review.REVIEW, "Worker omitted crop review provenance")
        run.validate(row,self.lookup[key],"E11",self.job["run"])
        self.seen[key] = sha(path)
        self.saved_by_model[self.lookup[key]["detector"]] += 1
        self.blocked.discard(key)
        w.peak = round(row["peak_bytes"]/2**30,2)
        w.failures = 0
        w.saved += 1
        w.key = None
        w.phase = "ready"
        w.last = w.since = time.time()
        self.save()
        self.log(f"SAVED {len(self.seen)}/{len(self.cases)} | GPU {w.device} {key} | "
                 f"{row['seconds']:.1f}s | peak {w.peak:.2f} GiB | ZIP updated")

    def fault(self,w,reason):
        w.close()
        key = w.key
        if key and (self.folder/"records"/(key+".json")).exists():
            # An atomic write may have completed just before the child exited.
            self.accept(w)
            key = None
        info = dict(utc=clock(),gpu=w.device,case=key,phase=w.phase,error=reason,
                    attempt=self.attempts[key] if key else 0)
        self.event(w,info)
        self.errors.append(info)
        w.failures += 1
        action = "restart worker"
        if key:
            if self.attempts[key] < 2:
                self.todo.appendleft(key)
                action = "one clean retry"
            else:
                self.blocked.add(key)
                action = "deferred, remains pending"
        if w.failures>=3 or (not key and w.failures>=2):
            w.offline = True
            action += ", GPU paused after repeated errors"
        w.key = None
        w.phase = "paused" if w.offline else "restarting"
        self.log(f"ALERT GPU {w.device} {key or 'startup'} | {info['phase']} | "
                 f"{(reason.strip() or 'No diagnostic text').splitlines()[-1][:220]} | {action}")
        self.save()
        self.show(force=True)

    def receive(self,w,line):
        if line is None:
            self.fault(w,f"Worker exited with code {w.proc.poll()}")
            return
        if not line.startswith("@E11 "):
            self.event(w,dict(kind="console",line=line))
            if line.strip():
                print_line(f"GPU {w.device} | {line[:300]}")
            return
        info = json.loads(line[5:])
        kind = info["kind"]
        self.event(w,info)
        w.last = time.time()
        if kind=="ready":
            w.ready = True
            w.phase = "ready"
            self.log(f"GPU {w.device} {info['device']} | ROAD self-test passed | "
                     f"max pixel difference {info['test']['max_pixel_error']:.3g}")
        elif kind=="phase":
            order = (f"{info['index']}/{info['total']} {info['order']} " if "order" in info else "")
            w.phase = order+info["step"]
        elif kind in ("fallback","resolved"):
            self.fallbacks += int(kind=="fallback")
            self.resolved += int(kind=="resolved")
            w.phase = "direct solve" if kind=="fallback" else "direct solve verified"
            self.log(f"GPU {w.device} {info['label']} | {w.phase} | residual {info['residual']:.4g}")
        elif kind=="done":
            require(w.key and info["case"]==w.key,"Unexpected case completion")
            self.accept(w)
        elif kind=="error":
            self.fault(w,info["error"])

    def schedule(self):
        """Only the controller assigns cases. Each worker handles at most one at a time."""
        self.show(force=True)
        try:
            while True:
                for w in self.devices:
                    if w.offline:
                        continue
                    while w.proc:
                        try:
                            line = w.messages.get_nowait()
                        except Empty:
                            break
                        self.receive(w,line)
                    if w.proc and time.time()-w.last>STALL and (w.key or not w.ready):
                        self.fault(w,"No progress event for 15 minutes")
                    if not w.offline and self.todo and time.time()<self.limit and not w.key:
                        if not w.proc:
                            w.start(self)
                        elif w.ready:
                            w.key = self.todo.popleft()
                            self.attempts[w.key] += 1
                            w.phase = "assigned"
                            w.since = w.last = time.time()
                            self.log(f"START GPU {w.device} | {w.key} | attempt {self.attempts[w.key]}")
                            try:
                                w.proc.stdin.write(w.key+"\n")
                                w.proc.stdin.flush()
                            except OSError as exc:
                                self.fault(w,str(exc))
                self.show()
                if not any(w.key for w in self.devices):
                    if not self.todo or time.time()>=self.limit:
                        break
                    if all(w.offline for w in self.devices):
                        raise RuntimeError("All GPUs paused after repeated failures. See incidents.json")
                time.sleep(.5)
        finally:
            for w in self.devices:
                w.close()
                if not w.offline:
                    w.phase = "stopped"


def restored(root,work,dest,cases,revision,minimum):
    key = run.run_id("E11",revision)
    seen = run.recover(root,work,dest,cases,"E11",key)
    require(len(seen)>=minimum, f"Only {len(seen)} valid cases restored, expected at least {minimum}. "
            "Attach the latest private E11 archive. No GPU scoring was started.")
    sources = {run.run_id("E11",rev):rev for rev in (run.PREVIOUS_E11,run.RECOVERY_E11,run.LIVE_E11,revision)}
    counts = Counter()
    for name in seen:
        row = json.loads((dest/"records"/(name+".json")).read_bytes())
        counts[sources[row["run"]]] += 1
    print_line(f"Restored {len(seen)} complete cases, {len(cases)-len(seen)} pending")
    for rev,count in counts.items():
        print_line(f"Verified {count} records from {rev[:12]}")
    return key,seen,counts


def probe_crop(job, scratch, device):
    """Require all affected input pairs to reproduce before the long queue starts."""
    config = scratch/"check-pairs.json"
    keys = job["review"]["cases"]
    atomic(config,dict(job,cache=str(scratch/"probe"),keys=keys,probe=True,repeat=[]))
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(device),OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",TRACE_ROAD_MAX_ITER="6000")
    print_line(f"Checking {len(keys)} corrected pairs on GPU {device} before ROAD")
    subprocess.run([sys.executable,"-I","-B","-u",str(run.SRC/"worker.py"),str(config)],
                   env=env,timeout=600,check=True)
    report = json.loads((Path(job["dest"])/"gpu-check.json").read_bytes())
    require(report["review"]==crop_review.REVIEW and set(report["checks"])==set(keys),
            "Missing GPU checks")
    print_line(f"GPU checks passed for all {len(keys)} corrected pairs")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",type=Path,default=Path("/kaggle/input"))
    parser.add_argument("--work",type=Path,default=Path("/kaggle/working"))
    parser.add_argument("--revision",required=True)
    parser.add_argument("--hours",type=float,default=10)
    parser.add_argument("--min-restored",type=int,required=True)
    parser.add_argument("--preflight",action="store_true")
    parser.add_argument("--reviewed-crop",action="store_true")
    args = parser.parse_args()
    start = time.time()
    root,work = args.input.resolve(),args.work.resolve()
    require(root.is_dir() and .5<=args.hours<=11,"Check the input path and time target")
    require(0<=args.min_restored<=run.COUNTS["E11"],"Invalid minimum restored count")
    work.mkdir(parents=True,exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="e11-engine-"))
    base = scratch/"private"
    for path,space in ((scratch,6),(work,1)):
        free = shutil.disk_usage(path).free/2**30
        print_line(f"Free storage {path} | {free:.1f} GiB")
        require(free>=space,"Insufficient free storage")
    print_line("Checking the private input digest and cohort")
    payload = run.locate(root,scratch)
    cases = selected(run.prepare(payload,None if args.preflight else base),"E11")
    folder = Path(tempfile.mkdtemp(prefix="trace_b_E11_",dir=scratch if args.preflight else work))
    (folder/"records").mkdir()
    review = None
    if args.reviewed_crop:
        review = crop_review.prepare(root,work,payload,None if args.preflight else base,cases,folder)
        print_line("Verified the reviewed crop and affected case list")
    print_line("Checking saved case IDs, digests, eligibility, scores and residuals")
    key,seen,counts = restored(root,work,folder,cases,args.revision,args.min_restored)
    if review:
        crop_review.verify_previous(review,seen,folder,key)
        print_line("All earlier records match the reviewed checkpoint")
    if args.preflight:
        print_line("CPU checks passed. No scoring requested.")
        return
    deadline = start+args.hours*3600-RESERVE
    job = dict(stage="E11",run=key,revision=args.revision,base=str(base),dest=str(folder),
               deadline=deadline,packages=str(scratch/"packages"))
    if review:
        job.update(review=review,crop_review=crop_review.REVIEW)
    atomic(folder/"run.json",dict(run=key,revision=args.revision,stage="E11",input_sha=run.INPUT,
                                  policy=POLICY,started=start,deadline=deadline,restored=len(seen),
                                  source_revisions=counts,crop_review=job.get("crop_review")))
    ctl = Controller(cases,seen,scratch,work,folder,job,[],start)
    try:
        if ctl.todo:
            print_line(f"Next unfinished case {ctl.todo[0]} | preserving restored progress")
            ctl.save("SETUP")
            import torch
            count = min(2,torch.cuda.device_count())
            require(count>0,"Enable GPU T4 x 2 before running E11")
            visible = os.environ.get("CUDA_VISIBLE_DEVICES","").strip()
            ids = [s.strip() for s in visible.split(",")][:count] if visible else list(map(str,range(count)))
            require(len(set(ids))==count, "Check visible GPU assignment")
            ctl.devices = [Worker(i) for i in ids]
            for i,gpu in enumerate(ids):
                total = torch.cuda.get_device_properties(i).total_memory
                print_line(f"GPU {gpu} | {torch.cuda.get_device_name(i)} | {total/2**30:.1f} GiB total")
            print_line("Preparing temporary dependencies")
            run.setup(job["packages"])
            if review:
                probe_crop(job,scratch,ids[0])
                ctl.save("SETUP")
            print_line("Starting GPU checks and the E11 queue")
            ctl.schedule()
        mode = "COMPLETE" if len(seen)==len(cases) else ("REVIEW" if ctl.blocked else "PARTIAL")
        ctl.save(mode)
    except BaseException:
        ctl.save("STOPPED")
        print_line(f"Saved {len(seen)} verified cases before stopping. Check the session log.")
        raise
    print_line(f"{mode} | {len(seen)} verified, {len(cases)-len(seen)} pending | {work/ARCHIVE}")
    if ctl.blocked:
        print_line("Review incidents.json. Deferred cases remain in the next session's queue.")


if __name__=="__main__":
    main()
