"""Verified input, two-device readiness gate, live progress and resumable private records."""
import sys,os,json,time,subprocess,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rules import atomic,build,read,sha,validate,identity,digest,require,pilot_tasks
from controller import stage_inputs,packages

def restore(inputs,dest,job,items):
    paths=list(inputs.rglob('status.json'))
    zips=list(inputs.rglob('*-resume*.zip'))
    require(not list(inputs.rglob('checkpoint.json')),'Remove previous-stage inputs')
    expected=job['restore_count']
    require(len(paths)+len(zips)==int(expected>0),'Attach the correct checkpoint only when restoring')
    if not expected:return []
    old=None
    try:
        if zips:
            old=zipfile.ZipFile(zips[0])
            require(old.testzip() is None and len(set(old.namelist()))==len(old.namelist()),'Damaged backup')
            take=old.read
        else:take=lambda n:(paths[0].parent/n).read_bytes()
        s=json.loads(take('status.json'))
        require(s['run']==job['run'] and s['part']==job['part'] and s['stage']==job['stage']
                and s['revision']==job['rev'] and s['status']=='PARTIAL','Mismatched backup')
        saved=s['verified']
        require(len(saved)==expected and set(saved)<set(items) and sorted(set(items)-set(saved))==s['pending'],'Restore count or keys')
        for k,h in saved.items():
            raw=take('records/'+k+'.json')
            require(digest(raw)==h,'Resume hash mismatch')
            validate(json.loads(raw),items[k],job)
            (dest/'records'/(k+'.json')).write_bytes(raw)
        return sorted(saved)
    finally:
        if old:old.close()

def status_record(out,job,items,verified,status):
    return dict(stage=job['stage'],part=job['part'],revision=job['rev'],session=job['session'],
                run=job['run'],status=status,verified=verified,pending=sorted(set(items)-set(verified)),
                restored=len(job['restored']),seconds=time.time()-job['start'],
                evidence={p.name:sha(p) for p in out.glob('*.json') if p.name!='status.json'})

def checkpoint(out,job,items):
    """Publish a consistent subset. Never include a file still being written by a worker."""
    verified=saved(out,job,items)
    if not verified or len(verified)==len(items):
        return len(verified)
    meta=status_record(out,job,items,verified,'PARTIAL')
    dest=out.parent/(out.name+'-resume.zip')
    tmp=dest.with_suffix('.writing')
    hashes={**meta['evidence'],**{f'records/{k}.json':v for k,v in verified.items()}}
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        z.writestr('status.json',json.dumps(meta,allow_nan=False))
        for name in sorted(hashes):
            z.write(out/name,name)
        if (out/'live.log').exists():
            z.writestr('live.log',(out/'live.log').read_bytes())
    with zipfile.ZipFile(tmp) as z:
        require(json.loads(z.read('status.json'))==meta and
                all(digest(z.read(k))==h for k,h in hashes.items()),'Snapshot verification failed')
    os.replace(tmp,dest)
    print('CHECKPOINT',len(verified),'/',len(items),'|',dest.name,flush=True)
    return len(verified)

def phase(job,mode,items):
    work=Path(job['work']);out=Path(job['out'])
    script=Path(__file__).with_name('score.py')
    procs=[]
    try:
        for g in (0,1):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),OPENBLAS_NUM_THREADS='1',
                     MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',TRACE_ROAD_MAX_ITER='6000',
                     USE_TF='0',USE_FLAX='0',TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1')
            procs.append(subprocess.Popen([sys.executable,'-I','-B','-u',str(script),str(work/'job.json'),mode,str(g)],env=env))
        last=0; launched=time.time()
        snapshot_count=len(job['restored'])
        while True:
            status=[p.poll() for p in procs]
            require(not any(x not in (0,None) for x in status),'Worker failure '+str(status))
            if all(x==0 for x in status):break
            now=time.time()
            if now-last>=60:
                last=now
                keys={p.stem for p in (out/'records').glob('*.json')}
                done=len(keys)
                if job['part']=='ALL' and mode=='production' and snapshot_count<done<len(items):
                    try:
                        snapshot_count=checkpoint(out,job,items)
                    except OSError as err:
                        print('Snapshot I/O error. Retaining the last ZIP and retrying next minute.',err,flush=True)
                lanes=[sum(items[k]['gpu']==g for k in keys) for g in (0,1)]
                rate=(done-len(job['restored']))*3600/max(1,now-launched)
                print(time.strftime('%H:%M:%S UTC',time.gmtime()),mode,'|',done,'/',len(items),
                      '| saved by GPU',lanes,'| pending',len(items)-done,'| rate',round(rate,1),'/h | ETA h',
                      round((len(items)-done)/rate,2) if rate else 'pending', '| session left',
                      round((job['end']-now)/3600,2),'h',flush=True)
            if mode=='production' and now>=job['end']-180:
                print('Emergency export reserve. Preserve only completed atomic records.',flush=True)
                return
            require(now<job['end'],'Pilot exceeded session budget')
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
        row=read(path)
        validate(row,items[k],job)
        require(k in job['restored'] or row['session']==job['session'],'Wrong session')
        checked[k]=sha(path)
    return checked

def run(path):
    work=path.parent;job=read(path);plan=read(work/'plan.json')
    out=Path(job['out']);inp=Path(job['input'])
    stage=plan['stage'];part=job['part'];items=build(plan,part)
    require(len(items)==job['expected'] and stage==job['stage'],'Unexpected stage or queue size')
    weights={k:plan['assets']['weights/'+k+'.bin'] for k in plan['cuts']}
    job.update(cuts=plan['cuts'],weights=weights,run=identity([plan,part,job['rev']]),work=str(work),restored=[])
    status='STOPPED';verified={}
    try:
        (out/'records').mkdir()
        job['restored']=restore(inp,out,job,items)
        atomic(path,job)
        print('READY',stage,part,'restored',len(job['restored']),'pending',len(items)-len(job['restored']),flush=True)
        stage_inputs(plan,inp,work)
        if job['check_only']:
            status='INPUT_CHECK_ONLY'
            return
        packages(work,False)
        phase(job,'pilot',items)
        hashes={}
        for g in (0,1):
            for name,c in pilot_tasks(plan,part,g).items():
                f=out/name
                row=read(f)
                require(row['session']==job['session'] and row['environment']['selftest'],'Pilot environment')
                validate(row,c,job,'pilot')
                hashes[name]=sha(f)
        atomic(out/'passed.json',dict(run=job['run'],pilots=hashes))
        print('PILOT_PASS | both T4 lanes verified |',len(hashes),'pilot records',flush=True)
        if job.get('pilot_only'):
            status='PILOT_ONLY'
            return
        print('Advancing to production',flush=True)
        phase(job,'production',items)
        verified=saved(out,job,items)
        complete='COMPLETE' if part=='ALL' else 'COMPLETE_PART'
        status=complete if set(verified)==set(items) else 'PARTIAL'
    finally:
        if status=='STOPPED' and (out/'records').exists():
            # Retain only already validated records on an interrupted worker.
            for f in sorted((out/'records').glob('*.json')):
                try:validate(read(f),items[f.stem],job)
                except Exception as e:print('Rejected',f.name,str(e),flush=True)
                else:verified[f.stem]=sha(f)
        meta=status_record(out,job,items,verified,status)
        atomic(out/'status.json',meta)
        print(status,stage,part,len(verified),'/',len(items),'pending',len(meta['pending']),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))
