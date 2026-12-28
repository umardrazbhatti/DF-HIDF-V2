"""Stage-specific Drive journal. Immutable case files, verified snapshots and run leases."""
from pathlib import Path
import hashlib
import json
import os
import time
import uuid
import zipfile

from inputs import require, sha


def encode(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def publish(path,raw):
    tmp = path.with_name("."+path.name+"-"+uuid.uuid4().hex+".pending")
    with tmp.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    require(sha(tmp)==digest(raw),"Failed to write "+str(path))
    os.replace(tmp,path)
    require(sha(path)==digest(raw),"Failed to verify "+str(path))


class Lease:
    """Detect overlapping launches of the same stage. E12 and E13 have distinct directories."""
    def __init__(self,folder):
        self.path = folder/"active.json"
        self.token = uuid.uuid4().hex
        self.last = 0

    def __enter__(self):
        if self.path.exists():
            old = json.loads(self.path.read_bytes())
            require(not old["active"] or time.time()-old["utc"]>300,
                    "This stage has a recent runtime. Check it before reconnecting. "
                    "After a hard disconnect wait five minutes.")
        self.write(True)
        self.check()
        return self

    def write(self,active):
        self.last = time.time()
        publish(self.path,encode(dict(token=self.token,active=active,utc=self.last)))

    def check(self):
        require(json.loads(self.path.read_bytes())["token"]==self.token,
                "Another runtime has this stage. Preserve both logs.")
        if time.time()-self.last>90:
            self.write(True)

    def __exit__(self,*args):
        if json.loads(self.path.read_bytes())["token"]==self.token:
            self.write(False)


class Journal:
    def __init__(self,folder,local,stage,identity,cases,verify):
        self.folder,self.local,self.stage,self.identity = folder,local,stage,identity
        self.cases = {c["case"]:c for c in cases}
        self.verify = verify
        self.seen = {}
        self.store = folder/"cases"
        self.store.mkdir(parents=True,exist_ok=True)
        self.records = local/"records"
        self.records.mkdir(parents=True,exist_ok=True)
        self.latest = folder/(stage+"-resume.zip")
        self.status = folder/"status.json"

    def accept(self,key,raw,h):
        require(key in self.cases and digest(raw)==h,"Wrong case or digest for "+key)
        if key in self.seen:
            require(h==self.seen[key],"Conflicting records for "+key)
            return
        row = json.loads(raw)
        require(row["case"]==key and row["stage"]==self.stage and row["run"]==self.identity,
                "Wrong case, stage or pinned revision")
        self.verify(row,self.cases[key])
        (self.records/(key+".json")).write_bytes(raw)
        self.seen[key] = h

    def restore(self):
        if self.latest.exists():
            with zipfile.ZipFile(self.latest) as z:
                meta = json.loads(z.read("checkpoint.json"))
                require(meta["run"]==self.identity and meta["stage"]==self.stage and
                        len(meta["records"])==meta["saved"] and meta["total"]==len(self.cases),
                        "Unexpected snapshot. Check the selected notebook version.")
                for key,h in meta["records"].items():
                    self.accept(key,z.read("records/"+key+".json"),h)
        for p in sorted(self.store.glob("*.json")):
            key,h = p.stem.rsplit("-",1)
            if self.seen.get(key)!=h:
                self.accept(key,p.read_bytes(),h)
        if self.status.exists():
            prior = json.loads(self.status.read_bytes())
            require(prior["run"]==self.identity and prior["saved"]<=len(self.seen),
                    "Missing previous progress. Restore the last valid Drive copy before continuing.")
        return len(self.seen)

    def save(self,row):
        key = row["case"]
        require(key not in self.seen,"Case already saved")
        raw = encode(row)
        h = digest(raw)
        self.accept(key,raw,h)
        try:
            publish(self.store/(key+"-"+h+".json"),raw)
        except BaseException:
            self.seen.pop(key)
            raise

    def state(self,mode,pilot,**details):
        return dict(stage=self.stage,run=self.identity,status=mode,saved=len(self.seen),
                    total=len(self.cases),pending=len(self.cases)-len(self.seen),
                    pilot_done=sum(k in self.seen for k in pilot),pilot_total=len(pilot),
                    utc=time.strftime("%Y-%m-%d %H:%M:%S",time.gmtime()),**details)

    def update(self,mode,pilot,**details):
        publish(self.status,encode(self.state(mode,pilot,**details)))

    def snapshot(self,mode,pilot,**details):
        complete = mode=="COMPLETE"
        require(not complete or len(self.cases)==len(self.seen),"Cannot finalize a partial stage")
        meta = self.state(mode,pilot,records=self.seen,**details)
        temp = self.local/"resume.tmp"
        with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            z.writestr("checkpoint.json",encode(meta))
            for key,h in self.seen.items():
                raw = (self.records/(key+".json")).read_bytes()
                require(digest(raw)==h,"Staged record changed")
                z.writestr("records/"+key+".json",raw)
            if complete:
                z.write(self.local/"summary.json","summary.json")
        with zipfile.ZipFile(temp) as z:
            require(z.testzip() is None,"Snapshot verification failed")
        publish(self.latest,temp.read_bytes())
        self.update(mode,pilot,**details)
