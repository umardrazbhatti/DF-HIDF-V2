"""One private GPU lane. Reuse the validated deletion implementation without modifying it."""
import sys, time, platform
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rules as r
from rules import require
import evaluate
from evaluate import batch,clip_hash
import worker as b
import direct

def bind(tensor,engine):
    # The original launcher's module initialization does not run on import.
    b.torch=tensor
    b.audit=engine
    evaluate.torch=tensor

def log(*parts):
    line=' '.join(map(str,parts))
    print(f"{time.strftime('%H:%M:%S',time.gmtime())} UTC {phase} GPU {gpu} | {line}",flush=True)

def normalize(x):
    stack=torch.as_tensor(x,device='cuda').permute(0,3,1,2).float()/255
    return ((stack-mu)/sd)[None].contiguous()

def stress(c,z,row):
    i=c['idx']
    x,mask=audit.local_blend(z,torch.Generator().manual_seed(5000+i))
    cov=audit.mask_coverage(mask)
    row['coverage_error']=float(np.max(abs(cov-c['coverage'])))
    rgb=np.load(base/'hidf'/(Path(c['target']).stem+'_T16.npy'),allow_pickle=False)
    row['reconstruction_error']=float((normalize(rgb)-z).abs().max())
    require(row['reconstruction_error']<=1e-6,'RGB baseline mismatch')
    require(clip_hash(x)==c['fake'] and clip_hash(z)==c['original'],'Archived input mismatch')
    orders=audit.pixel_orders(r.ORDERS,{'mask':cov},i,224,224,seeds=(3000,6000,6500))
    row['mae']={}
    clips={'fake':x,'clean':z}
    for name in r.STRESS:
        arr=r.stress_rgb(rgb,name,cv2)
        row['mae'][name]=float(abs(arr.astype('int16')-rgb).mean())
        clips[name]=normalize(arr)
    return clips,orders

def checker():
    y,x=np.indices((r.SIZE,r.SIZE))
    return (1-2*((y+x)%2)).astype('float32')

def region(x,k):
    y,u=r.SITES[k]
    return x[...,y:y+r.SIZE,u:u+r.SIZE]

class Rule:
    outputs=('deployed',)
    def __call__(self,x):
        patch=region(x,'cue')*sd+mu
        evidence=((patch-.5)*pattern).mean(dim=(1,2,3,4))
        return {'deployed':torch.sigmoid(32*(evidence-.125))}

def crossed(c,z,row):
    edited,_=audit.local_blend(z,torch.Generator().manual_seed(5000+c['idx']),
                                center_range=0.,radius=(.44,.44))
    x=z.clone()
    region(x,'edit').copy_(region(edited,'edit'))
    marked=z.clone()
    region(marked,'cue').copy_(((.5+.25*pattern)-mu)/sd)
    both=x.clone()
    region(both,'cue').copy_(region(marked,'cue'))
    clips={'00':z,'10':x,'01':marked,'11':both}
    row['edit_change']=float((region(x,'edit')-region(z,'edit')).abs().mean())
    row['cue_change']=float((region(marked,'cue')-region(z,'cue')).abs().mean())
    require(torch.equal(x-z,both-marked) and torch.equal(marked-z,both-x),'Crossed changes differ')
    score=lambda t:b.prob(models['rule'],t)
    checks={}
    for a,q,tag in [('00','11','swap_on'),('11','00','swap_off')]:
        t=clips[a].clone()
        region(t,'cue').copy_(region(clips[q],'cue'))
        checks[tag]=score(t)
    for name,clip in clips.items():
        t=clip.roll(37,dims=-1)
        for k in ('edit','cue'):region(t,k).copy_(region(clip,k))
        require(not torch.equal(t,clip),'Background intervention inactive')
        checks['background_'+name]=score(t)
    row['checks']=checks
    return clips,r.cue_orders(c['idx'])

def score(c):
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    key=c['key']
    row=dict(run=job['run'],session=job['session'],phase=phase,case=c,gpu=gpu,environment=env,models={})
    z=b.real_clip(base,c['target'])
    require(tuple(z.shape)==(1,16,3,224,224),'Unexpected crop')
    clips,orders=(stress if is17 else crossed)(c,z,row)
    seed=(3000 if is17 else 18000)+c['idx']
    row.update(seed=seed,inputs={k:clip_hash(t) for k,t in clips.items()},
               orders={k:b.order_digest(o) for k,o in orders.items()})
    if is17 and c['orders']:require(row['orders']==c['orders'],'Clean ordering drift')
    active={}
    for k,m in models.items():
        values={name:b.prob(m,t) for name,t in clips.items()}
        if is17:
            ok=values['fake']>=job['cuts'][k]
            require(ok==(k in c['reference']),'Unexpected eligibility')
        else:
            row['effects']=r.effects(values,row['checks'])
            ok=r.passes(row['effects'])
            log(key,'verified cue reliance',ok,row['effects'])
        row['models'][k]=dict(p=values,eligible=ok,weight=job['weights'].get(k),
                              curves={s:{} for s in clips} if ok else {},repeat={})
        if ok:active[k]=m
    if active:
        for j,(name,clip) in enumerate(clips.items()):
            log(key,f'{j+1}/{len(clips)}',name,'|',','.join(active),'|',len(orders),'orderings')
            for o,order in orders.items():
                vals=batch(active,clip,order,seed,key+'/'+name+'/'+o)
                for k,m in active.items():
                    out=row['models'][k]
                    q=vals[k]
                    r.curve(q)
                    out['curves'][name][o]=q
                    if phase=='pilot' and name in (('fake','clean') if is17 else ('00','11')) and o==('mask' if is17 else 'cue'):
                        chk=b.remove(m,clip,order,seed,'pilot repeat')
                        out['repeat'][name]=float(np.max(abs(np.subtract(q['curve'],chk['curve']))))
    row.update(seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    r.validate(row,c,job,phase)
    return row

def main():
    global job,phase,gpu,is17,torch,cv2,audit,base,models,env,mu,sd,pattern
    job=r.read(sys.argv[1]);phase=sys.argv[2];gpu=int(sys.argv[3])
    work=Path(job['work']);base=work/'private';out=Path(job['out'])
    sys.path[:0]=[str(work/'packages'),str(base/'engine')]
    import torch,cv2,torchvision,timm,scipy
    from tracedf import audit
    torch.set_num_threads(1); cv2.setNumThreads(1)
    torch.manual_seed(17031); torch.backends.cudnn.benchmark=False
    require(torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0),'Require one isolated T4')
    env=dict(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=torch.version.cuda,
        python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,timm=timm.__version__,
        torchvision=torchvision.__version__,cv2=cv2.__version__,revision=job['rev'])
    log('Runtime',env)
    bind(torch,audit)
    require(tuple(audit.ROAD_FRACTIONS)==r.FRACTIONS,'ROAD grid changed')
    plan=r.read(work/'plan.json')
    items=r.build(plan,job['part']);is17=job['stage']=='E17'
    if phase=='pilot':
        env['selftest']=direct.smoke_test(torch,audit)
        log('ROAD self-test passed',env['selftest'])
    mu,sd=[torch.tensor(t,dtype=torch.float32,device='cuda').view(1,3,1,1)
           for t in (audit.IMAGENET_MEAN,audit.IMAGENET_STD)]
    cache=work/f'cache{gpu}';cache.mkdir(exist_ok=True)
    models={}
    if is17:
        for k in job['cuts']:
            model,h=b.load_detector(k,base,cache)
            require(h==job['weights'][k],'Detector digest')
            models[k]=model
            log('Loaded',k,h)
    else:
        pattern=torch.as_tensor(checker(),device='cuda')
        models['rule']=SimpleNamespace(scorer=Rule())
    torch.set_grad_enabled(False)
    tasks=r.pilot_tasks(plan,job['part'],gpu)
    if phase=='pilot':
        for name,c in tasks.items():
            log('Pilot',name,c['key'])
            rec=score(c)
            r.atomic(out/name,rec)
            log('PILOT_OK',name,rec['case']['key'],round(rec['seconds'],1),'s')
        return
    require(phase=='production' and r.read(out/'passed.json')['run']==job['run'],'Requires both pilots')
    todo=[c for k,c in items.items() if c['gpu']==gpu and k not in job['restored']]
    pilot_s=max(r.read(out/name)['seconds'] for name in tasks)
    log('Production queue',len(todo),'sources after restore')
    times=[]
    for i,c in enumerate(todo):
        left=job['end']-time.time()
        if left<900+max(pilot_s,*times[-6:],1):
            log('EXPORT RESERVE',len(todo)-i,'pending')
            break
        log(f'Case {i+1}/{len(todo)}',c['key'])
        rec=score(c)
        path=out/'records'/(c['key']+'.json')
        require(not path.exists(),'Would overwrite saved record')
        r.atomic(path,rec)
        times.append(rec['seconds'])
        remain=len(todo)-i-1
        log('SAVED',c['key'],f"{rec['seconds']:.1f}s",f"{rec['peak']/2**30:.2f} GiB",
            'eligible',[k for k,m in rec['models'].items() if m['eligible']],
            'remaining',remain,'ETA',round(np.mean(times)*remain/3600,2),'h')
    log('Queue finished')

if __name__=='__main__':main()
