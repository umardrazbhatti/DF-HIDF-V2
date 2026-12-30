"""One isolated Kaggle process per T4. All case keys and clips come from the private plan."""
import os, sys, time, platform
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
from protocol import (ORDERS, require, read, atomic, build, validate, masks, describe, digest, sha, np)
from design import TOL_P,TOL_CURVE,TOL_COVERAGE,mass
import worker as b
import direct

def log(*args):
    print(time.strftime('%H:%M:%S',time.gmtime()),'UTC',phase,'GPU',gpu,'|',*args,flush=True)

def clip_hash(x):
    return digest(x.detach().cpu().contiguous().numpy().tobytes())

def landmark_info(arr):
    anchors=[]
    for j in (0,5,10,15):
        boxes,pr,lm=cropper.mtcnn.detect(arr[j],landmarks=True)
        if boxes is None or not len(boxes) or float(pr[0])<.90:continue
        pts=np.asarray(lm[0],float)
        if pts.shape==(5,2) and np.isfinite(pts).all() and pts.min()>=0 and pts.max()<224:
            anchors.append(pts)
    if not anchors:return {}
    xy=np.median(anchors,axis=0)*2/223-1
    return dict(eyes=xy[:2].mean(0).tolist(),mouth=xy[3:5].mean(0).tolist(),frames=len(anchors))

def composite(x,alpha,i):
    # Replay the seven source transformation draws of the original self-blend.
    import torch.nn.functional as F
    gen=torch.Generator().manual_seed(5000+i)
    def u():return float(torch.rand(1,generator=gen))
    mu=x.new_tensor(audit.IMAGENET_MEAN).reshape(1,1,3,1,1)
    sd=x.new_tensor(audit.IMAGENET_STD).reshape(1,1,3,1,1)
    y=(x*sd+mu).clamp(0,1)
    a=(u()-.5)*(12*np.pi/180);s=1+(u()-.5)*.1
    dx,dy=(u()-.5)*.1,(u()-.5)*.1
    c,r=np.cos(a)*s,np.sin(a)*s
    theta=x.new_tensor([[[c,-r,dx],[r,c,dy]]])
    grid=F.affine_grid(theta,(1,3,224,224),align_corners=False).expand(16,224,224,2)
    t=F.grid_sample(y[0],grid,mode='bilinear',padding_mode='border',align_corners=False)[None]
    bright,contrast=1+(u()-.5)*.2,1+(u()-.5)*.2
    m=t.mean(dim=(1,3,4),keepdim=True)
    t=(((t-m)*contrast+m)*bright).clamp(0,1)
    q=int(round(224*(.25+.45*u())))
    def resize(t,n):return F.interpolate(t,size=(n,n),mode='bilinear',align_corners=False)
    t=resize(resize(t[0],q),224)[None]
    w=torch.from_numpy(alpha).to(x.device)[None,:,None]
    return ((w*t+(1-w)*y).clamp(0,1)-mu)/sd

def hidf(case):
    i=case['idx']; shape=case['shape']
    z=b.real_clip(base,case['target'])
    gen=torch.Generator().manual_seed(5000+i)
    if shape=='paste':
        x,ellipse=audit.paste_blend(z,b.real_clip(base,case['donor']),gen)
    else:
        x,ellipse=audit.local_blend(z,gen)
    require(np.max(np.abs(audit.mask_coverage(ellipse)-case['coverage']))<=TOL_COVERAGE,'Ellipse drift')
    if job['stage']=='E15':
        return x,z,audit.mask_coverage(ellipse),{}
    anchors={}
    if shape in ('eyes','mouth'):
        if i not in anchor_cache:
            arr=np.load(base/'hidf'/(Path(case['target']).stem+'_T16.npy'),allow_pickle=False)
            anchor_cache[i]=landmark_info(arr)
        anchors=anchor_cache[i]
        if not anchors:return None,z,None,dict(missing_landmarks=True)
    alpha=masks(i,shape,ellipse.cpu().numpy(),anchors)
    cov,meta=describe(alpha)
    meta['anchors']=anchors
    y=composite(z,alpha,i)
    if shape=='ellipse':
        meta['replay_error']=float((y-x).abs().max())
        require(meta['replay_error']<=1e-6,'Self-blend implementation drift')
    else:x=y
    return x,z,cov,meta

def video(stem,c=None):
    folder=cache/'ff_cache';folder.mkdir(exist_ok=True)
    item=dict(stem=stem,path=str(base/'ff'/(stem+'.mp4')))
    if c:item.update(pristine=str(base/'ff'/(c['target']+'.mp4')),mask=str(base/'ff'/(stem+'.npz')))
    ffpp.crop_item(cropper,item,str(folder),16,with_mask=bool(c),with_pristine=bool(c))
    if c:
        info=ffpp.pristine_info(str(folder),stem)
        require(all(info[f]==c['pristine'][f] for f in ('status','frames_video','frames_pristine')),'FF++ alignment')
        require(list(ffpp.mask_frame_counts(str(folder),stem))==c['counts'],'FF++ frame counts')
    return audit.load_clip(str(folder),stem,'cuda')

def reference_check():
    model=next(iter(detectors.values()))
    out=[]
    for j in range(gpu,140,2):
        c=plan['ff'][j]
        for name,case,label in [(plan['real'][j],None,0),(c['video'],c,1)]:
            f=video(name,case)
            p=b.prob(model,f)
            require(0<=p<=1,'Invalid probability')
            out.append(dict(name=name,label=label,p=p,inputs=clip_hash(f)))
        atomic(dest/f'gate{gpu}.json',out)
        log('FF++ gate',len(out),'/ 140 per GPU |',c['video'])

def batch(detectors,clip,order,seed,label):
    # All models see the same imputed input, with no change to the pinned B solver.
    if len(detectors)==1:
        name=next(iter(detectors))
        return {name:b.remove(detectors[name],clip,order,seed,label)}
    values={k:[] for k in detectors}
    class Joint:
        outputs=('deployed',)
        def __call__(self,images):
            for k,m in detectors.items():values[k].append(m.scorer(images)['deployed'].reshape(-1))
            return {'deployed':next(iter(values.values()))[-1]}
    common=b.remove(SimpleNamespace(scorer=Joint()),clip,order,seed,label)
    result={}
    for key,parts in values.items():
        a=torch.cat(parts).cpu().numpy()
        require(a.size==9,'Unexpected curve size')
        result[key]=dict(common,curve=a.tolist(),score=float(a.mean()))
    return result

def score(case,pilot=False):
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    i,shape=case['idx'],case['shape']
    row=dict(case=case,gpu=gpu,run=job['run'],session=job['session'],phase=phase,detectors={},environment=env)
    if shape=='ff':
        x=video(case['video'],case)
        require(clip_hash(x)==gate[case['video']]['inputs'],'Different FF++ crops')
        z=None; cov=np.asarray(case['coverage'])
        if case['pristine']['status']=='ok':
            x,z,cov,_,_=b.get_pair(dict(case,dataset='FF++'),base,cache)
    else:
        x,z,cov,meta=hidf(case)
        row.update(meta)
        if x is None:
            row['seconds']=time.monotonic()-start
            return row
    row.update(coverage=cov.tolist(),fake_hash=clip_hash(x),original_hash=clip_hash(z) if z is not None else None)
    ok=shape!='ff' or (case['mask']=='ok' and case['pristine']['status']=='ok')
    use={}
    for k,m in detectors.items():
        p=b.prob(m,x);pz=b.prob(m,z) if z is not None else None
        if shape=='ellipse':
            err=max(abs(p-case['expected'][k][0]),abs(pz-case['expected'][k][1]))
            require(err<=TOL_P,f'{k} probability mismatch {err}')
        if shape=='ff':require(abs(p-gate[case['video']]['p'])<=TOL_P,'Gate drift')
        entry=dict(p=p,z=pz,detected=p>=cuts[k],eligible=ok,weight=weights[k],scores={})
        row['detectors'][k]=entry
        if job['stage']=='E14':
            maps=m.maps_fn(x,['gradient','center'])
            entry['maps']={key:dict(cells=np.asarray(v).reshape(49).tolist(),mass=mass(v,cov)) for key,v in maps.items()}
            require(set(entry['maps'])=={'gradient','center'},'Localization maps')
        if ok and (pilot or entry['detected']):use[k]=m
    if use:
        seeds=(4000,8000,8500) if shape=='ff' else (3000,6000,6500)
        seed=seeds[0]+i
        orders=audit.pixel_orders(ORDERS,{'mask':cov},i,224,224,seeds=seeds)
        row['seed']=seed
        for j,order_name in enumerate(ORDERS):
            order=orders[order_name]
            log(case['key'],f'{j+1}/4',order_name,'|',','.join(use))
            left=batch(use,x,order,seed,'fake')
            right=batch(use,z,order,seed,'original')
            for k,model in use.items():
                f,o=left[k],right[k]
                v=dict(fake=f,original=o,order=b.order_digest(order),paired=f['score']-o['score'])
                if pilot and j==0:
                    errs=[]
                    for clip,q in ((x,f),(z,o)):
                        repeated=b.remove(model,clip,order,seed,'repeat')
                        errs.append(float(np.max(np.abs(np.subtract(q['curve'],repeated['curve'])))))
                    require(max(errs)<=TOL_CURVE,'Pilot replay mismatch')
                    row['detectors'][k]['repeats']=errs
                row['detectors'][k]['scores'][order_name]=v
    row.update(seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    return row

def main():
    global torch,audit,ffpp,base,cache,job,phase,plan,env,detectors,weights,gate,anchor_cache,gpu,cropper,cuts,dest
    job=read(sys.argv[1])
    phase=sys.argv[2];gpu=int(sys.argv[3])
    work=Path(job['work']);base=work/'private';dest=Path(job['out'])
    cache=work/f'cache{gpu}';cache.mkdir(exist_ok=True)
    sys.path[:0]=[str(work/'packages'),str(base/'engine')]
    import torch,cv2,timm,torchvision,scipy
    from tracedf import audit,ffpp
    from tracedf.data import FaceCropper
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(14031)
    torch.backends.cudnn.benchmark=False
    require(torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0),'Select T4 x2')
    b.torch=torch;b.audit=audit
    plan=read(work/'plan.json')
    items=build(plan,job['part']);cuts=job['cuts']
    cropper=FaceCropper(.30,224,None)
    b.get_pair.cropper=cropper
    anchor_cache={}
    env=dict(gpu=torch.cuda.get_device_name(0),python=platform.python_version(),torch=str(torch.__version__),
             cuda=torch.version.cuda,cv2=cv2.__version__,numpy=np.__version__,scipy=scipy.__version__,
             timm=timm.__version__,torchvision=torchvision.__version__,revision=job['rev'])
    log('runtime',env)
    require(tuple(audit.ROAD_FRACTIONS)==tuple(b.FRACTIONS),'Fraction grid changed')
    if phase=='pilot':
        env['selftest']=direct.smoke_test(torch,audit)
        log('ROAD self-test passed',env['selftest'])
    weights={};detectors={}
    for k in cuts:
        log('Loading',k)
        if job['stage']=='E14':model,h=b.load_detector(k,base,cache)
        else:
            import backbones
            model,h=backbones.load(k,work/'model.safetensors')
            env['transformers']='4.56.2'
        detectors[k]=model;weights[k]=h
        log('Verified model',k,h)
    if phase=='gate':
        return reference_check()
    gate={r['name']:r for r in read(dest/'gate.json')['rows']} if plan['stage']=='E15' else {}
    todo=[s for s in items.values() if s['gpu']==gpu]
    if phase=='pilot':
        if job['stage']=='E14':
            s=todo[0]
            for item in todo[:len(ORDERS)+2]:
                x,z,cov,meta=hidf(item)
                if x is not None:require(np.isfinite(cov).all() and cov.sum()>0,'Pilot geometry failed')
                log('Geometry check',item['shape'],'ok' if x is not None else 'landmarks unavailable')
        else:
            s=next(v for v in todo if v['shape']=='ff' and v['mask']=='ok' and v['pristine']['status']=='ok')
            for control in ('selfblend','paste'):
                c=next(v for v in todo if v['shape']==control)
                x,z,cov,_=hidf(c)
                p=b.prob(model,x)
                require(0<=p<=1 and cov.sum()>0,'Pilot input')
                log('HiDF check',control,p)
        r=score(s,True)
        for k,v in r['detectors'].items():
            require(len(v['repeats'])==2 and set(v['scores'])==set(ORDERS),'Incomplete pilot')
        atomic(dest/f'pilot{gpu}.json',r)
        log('PILOT_OK',s['key'])
        return
    require(phase=='production' and read(dest/'passed.json')['run']==job['run'],'Pilot not verified')
    todo=[s for s in todo if s['key'] not in job['restored']]
    last=[]
    for j,s in enumerate(todo):
        remaining=job['end']-time.time()
        if remaining<max(900,2*max(last[-8:],default=0)):
            log('EXPORT RESERVE',len(todo)-j,'pending')
            break
        log('Case',j+1,'/',len(todo),s['key'])
        row=score(s)
        validate(row,s,job['run'],cuts)
        target=dest/'records'/(s['key']+'.json')
        require(not target.exists(),'Record exists')
        atomic(target,row)
        last.append(row['seconds'])
        log('SAVED',s['key'],f"{row['seconds']:.1f}s",f"{row.get('peak',0)/2**30:.2f} GiB",
            'detected', [k for k,v in row['detectors'].items() if v['detected']],
            'remaining',len(todo)-j-1,'ETA',round(np.mean(last)*(len(todo)-j-1)/3600,2),'hours')
    log('Queue finished')
if __name__=='__main__':main()
