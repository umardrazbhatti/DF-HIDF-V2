"""Two isolated T4 lanes, audited checkpoints and automatic pilot gates."""
import sys, os, subprocess, time, shutil, zipfile, traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from protocol import atomic,build,identity,validate,require,read,sha,digest,auc,GATE,ORDERS
import run as setup_b
from backbones import fetch,MODELS
import json

def stage_inputs(plan,inputs,work):
    member=plan['member']
    direct=list(inputs.rglob(member))
    zips=list(inputs.rglob(plan['upload']+'*.zip'))
    require(len(direct)+len(zips)==1,'Attach only the required input '+plan['upload'])
    target=work/'input.bin'
    def copy(f):
        import hashlib
        size=0;h=hashlib.sha256()
        with target.open('xb') as o:
            while True:
                b=f.read(8*1024**2)
                if not b: break
                o.write(b);h.update(b);size+=len(b)
                if size%(256*1024**2)==0: print('Staged',size//1024**2,'MiB',flush=True)
        require(h.hexdigest()==plan['sha'],'Input SHA-256 mismatch')
    if direct:
        with direct[0].open('rb') as f:copy(f)
    else:
        with zipfile.ZipFile(zips[0]) as z:
            require(z.namelist()==[member],'Use original upload')
            with z.open(member) as f:copy(f)
    folder=work/'private'
    with zipfile.ZipFile(target) as z:
        require(len(z.namelist())==len(set(z.namelist())),'Duplicate asset')
        for name,h in plan['assets'].items():
            p=folder/name
            require(p.resolve().is_relative_to(folder.resolve()),'Unsafe path')
            b=z.read(name)
            require(digest(b)==h,'Incorrect asset '+name)
            p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(b)
    print('Verified private bundle and',len(plan['assets']),'selected assets',flush=True)

def restore(inputs,dest,job,items):
    paths=list(inputs.rglob('status.json'))
    zips=list(inputs.rglob('*-resume*.zip'))
    require(not list(inputs.rglob('checkpoint.json')),'Remove old stage checkpoint')
    expected=job['restore_count']
    require(len(paths)+len(zips)==int(expected>0),'Expected one matching private resume only for a positive restore count')
    if not expected:return []
    old=None
    try:
        if zips:
            old=zipfile.ZipFile(zips[0])
            require(old.testzip() is None and len(set(old.namelist()))==len(old.namelist()),'Checkpoint CRC')
            take=old.read
        else:take=lambda n:(paths[0].parent/n).read_bytes()
        s=json.loads(take('status.json'))
        require(s['run']==job['run'] and s['status']=='PARTIAL' and s['part']==job['part'],'Wrong checkpoint')
        saved=s['verified']
        require(len(saved)==expected and set(saved)<=set(items) and set(items)-set(saved)==set(s['pending']),'Restore count or keys')
        for k,h in saved.items():
            raw=take('records/'+k+'.json')
            require(digest(raw)==h,'Resume hash mismatch')
            validate(json.loads(raw),items[k],job['run'],job['cuts'])
            (dest/'records'/(k+'.json')).write_bytes(raw)
        return sorted(saved)
    finally:
        if old:old.close()

def verify_pilot(dest,job,items):
    hashes={}
    for g in (0,1):
        p=dest/f'pilot{g}.json';r=read(p)
        require(r['run']==job['run'] and r['phase']=='pilot' and r['gpu']==g and
                items[r['case']['key']]==r['case'] and r['case']['gpu']==g,'Pilot mismatch')
        require(set(r['detectors'])==set(job['cuts']),'Pilot detectors')
        for v in r['detectors'].values():
            require(len(v['repeats'])==2 and max(v['repeats'])<=.0001,'Repeat error')
            # The engineering pilot always scores an eligible case even below threshold.
            v['detected']=True
        validate(r,r['case'],job['run'],{k:0. for k in job['cuts']})
        hashes[p.name]=sha(p)
    atomic(dest/'passed.json',dict(run=job['run'],pilots=hashes))

def phase(job,mode,items):
    work=Path(job['work']);out=Path(job['out'])
    script=Path(__file__).with_name('evaluate.py')
    procs=[]
    try:
        for g in (0,1):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),OPENBLAS_NUM_THREADS='1',
                     MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',TRACE_ROAD_MAX_ITER='6000',
                     USE_TF='0',USE_FLAX='0',TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1')
            procs.append(subprocess.Popen([sys.executable,'-I','-B','-u',str(script),str(work/'job.json'),mode,str(g)],env=env))
        last=0
        while True:
            status=[p.poll() for p in procs]
            require(not any(x not in (0,None) for x in status),'Worker failure '+str(status))
            if all(x==0 for x in status):break
            now=time.time()
            if now-last>=60:
                last=now
                done=len(list((out/'records').glob('*.json')))
                rate=(done-len(job['restored']))*3600/max(1,now-job['start'])
                print(time.strftime('%H:%M:%S UTC',time.gmtime()),mode,'|',done,'/',len(items),
                      '| pending',len(items)-done,'| rate',round(rate,1),'/h | session left',
                      round((job['end']-now)/3600,2),'h',flush=True)
            require(now<job['end']+300,'Worker exceeded export buffer')
            time.sleep(3)
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=15)
                except subprocess.TimeoutExpired:p.kill();p.wait()

def saved(out,job,items):
    checked={}
    for path in (out/'records').glob('*.json'):
        k=path.stem
        validate(read(path),items[k],job['run'],job['cuts'])
        checked[k]=sha(path)
    return checked

def packages(work,models):
    dest=work/'packages'
    for i in range(3):
        try:
            setup_b.setup(dest)
            if models:
                subprocess.run([sys.executable,'-I','-m','pip','install','--no-deps','-q','--target',str(dest),
                                'transformers==4.56.2','huggingface-hub==0.35.3','tokenizers==0.22.1',
                                'safetensors==0.6.2'],check=True,timeout=360)
            return
        except (subprocess.SubprocessError,OSError):
            if i==2:raise
            time.sleep(6)

def run(path):
    work=path.parent;job=read(path);plan=read(work/'plan.json')
    out=Path(job['out']);inp=Path(job['input'])
    stage=plan['stage']; part=job['part']; model='clip' if part=='A' else 'dino'
    items=build(plan,part)
    require(len(items)==job['expected'] and stage==job['stage'],'Unexpected stage or queue size')
    job.update(cuts=plan['cuts'] if stage=='E14' else {model:plan['cuts'][model]},
               run=identity([plan,part,job['rev']]),work=str(work),restored=[])
    status='STOPPED'
    verified={}
    try:
        (out/'records').mkdir()
        job['restored']=restore(inp,out,job,items)
        atomic(path,job)
        print('READY',stage,part,'restored',len(job['restored']),'pending',len(items)-len(job['restored']),flush=True)
        stage_inputs(plan,inp,work)
        if job['check_only']:
            status='INPUT_CHECK_ONLY'
            return
        packages(work,stage=='E15')
        if stage=='E15':
            fetch(model,work)
            phase(job,'gate',items)
            rows=sum([read(out/f'gate{g}.json') for g in (0,1)],[])
            require({r['name'] for r in rows if r['label']==0}==set(plan['real']) and
                    {r['name'] for r in rows if r['label']==1}=={f['video'] for f in plan['ff']},'Gate cohort')
            score=auc(rows)
            atomic(out/'gate.json',dict(auc=score,rows=rows,minimum=GATE,model=MODELS[model],run=job['run']))
            print('FF++ AUC',score,'required',GATE,flush=True)
            if score<GATE:
                status='INCOMPATIBLE'
                print('Model did not pass. Preserve the gate result. No localization scores.',flush=True)
                return
        phase(job,'pilot',items)
        verify_pilot(out,job,items)
        print('PILOT_PASS | both T4 lanes verified',flush=True)
        if job.get('pilot_only'):
            status='PILOT_ONLY'
            return
        print('Advancing to production',flush=True)
        phase(job,'production',items)
        verified=saved(out,job,items)
        status='COMPLETE_PART' if set(verified)==set(items) else 'PARTIAL'
    finally:
        if status=='STOPPED':
            try:verified=saved(out,job,items)
            except Exception:traceback.print_exc()
        meta=dict(stage=stage,part=part,revision=job['rev'],session=job['session'],run=job['run'],
                  status=status,verified=verified,pending=sorted(set(items)-set(verified)),
                  restored=len(job['restored']),seconds=time.time()-job['start'],
                  evidence={p.name:sha(p) for p in out.glob('*.json') if p.name!='status.json'})
        atomic(out/'status.json',meta)
        print(status,stage,part,len(verified),'/',len(items),'pending',len(meta['pending']),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))
