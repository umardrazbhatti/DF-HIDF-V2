"""Fixed assignment, geometry and integrity rules. Contains no private case data."""
from pathlib import Path
import base64, hashlib, json, sys, zlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'package_b'))
from design import atomic, require, sha, REFS, TOL_RESIDUAL
ORDERS=('mask',*REFS)
SHAPES=('ellipse','mouth','eyes','irregular','disconnected','moving')
GATE=.90

def read(p):
    return json.loads(Path(p).read_bytes())
def digest(b):
    return hashlib.sha256(b).hexdigest()
def identity(v):
    return digest(json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':')).encode())
def build(plan,part):
    ct=plan['stage']
    require(part in ('A','B') and ct in ('E14','E15'),'Unknown part')
    items={}
    def add(g,source,shape):
        key=f"{shape}_{source['idx']:04d}"
        require(key not in items,'Duplicate key')
        items[key]=dict(source,shape=shape,key=key,gpu=g)
    if ct=='E14':
        for j,s in enumerate(plan['cases']):
            if j%2==int(part=='B'):
                for shape in SHAPES:add(j//2%2,s,shape)
    else:
        for j,s in enumerate(plan['ff']):add(j%2,s,'ff')
        for j,s in enumerate(plan['cases']):
            for shape in ('selfblend','paste'):add(j%2,s,shape)
    return items

def masks(idx,shape,ellipse,anchors):
    # Equalize the area at alpha >= 0.1. Rescale the radial coordinate so that this
    # contour has the same discrete rank as the baseline ellipse, even at crop edges.
    if shape=='ellipse':return np.broadcast_to(ellipse,(16,224,224)).copy()
    n=int((ellipse>=.1).sum())
    require(120<n<224*224,'Ellipse area')
    y,x=np.mgrid[0:224,0:224].astype(float)/223*2-1
    cy,cx=[float(z[ellipse>=.1].mean()) for z in (y,x)]
    a=np.sqrt(n/np.pi)*2/223
    phase=np.random.default_rng(14100+idx).uniform(0,2*np.pi)
    def radius(k):
        if shape in ('eyes','mouth'):
            u,v=anchors[shape]
            aspect=2.2 if shape=='eyes' else 1.65
            return ((x-u)/aspect)**2+(y-v)**2
        if shape=='moving':
            t=phase+2*np.pi*k/16
            return (x-cx-.16*np.cos(t))**2+(y-cy-.16*np.sin(t))**2
        if shape=='disconnected':
            u=np.clip(cx,-.23,.23); v=np.clip(cy,-.32,.32)
            return (np.abs(x-u)-.92*a)**2+(y-v)**2
        require(shape=='irregular','Bad shape')
        theta=np.arctan2(y-cy,x-cx)
        r=1+.24*np.cos(3*theta+phase)+.13*np.sin(5*theta-phase)
        return ((x-cx)**2+(y-cy)**2)/(r*r)
    out=[]
    for k in range(16 if shape=='moving' else 1):
        d=radius(k)
        vals=np.partition(d.ravel(),(n-1,n))
        edge=(vals[n-1]+vals[n])/2
        alpha=1/(1+np.exp(np.clip((10+np.log(9))*d/edge-10,-80,80)))
        out.append(alpha.astype('float32'))
    return np.stack(out if len(out)>1 else out*16)

def describe(mask):
    b=mask>=.1
    require(b.shape==(16,224,224) and b.any(axis=(1,2)).all(),'Empty region')
    cov=b.reshape(16,7,32,7,32).mean(axis=(0,2,4)).astype('float32').reshape(49)
    counts=b.sum((1,2))
    x=(b.sum(1)@np.arange(224))/counts/223
    y=(b.sum(2)@np.arange(224))/counts/223
    raw=np.packbits(b).tobytes()
    return cov,dict(mask_bits=base64.b64encode(zlib.compress(raw,1)).decode(),mask_sha=digest(raw),
        area=float(b.mean()),centroid=np.stack([x,y],1).tolist(),alpha_sha=digest(mask.astype('<f4').tobytes()))
def auc(gate):
    x=np.array([r['p'] for r in gate if r['label']==1])
    z=np.array([r['p'] for r in gate if r['label']==0])
    require(len(x)==len(z)==140 and len({r['name'] for r in gate})==280,'Reference gate incomplete')
    require(np.isfinite(x).all() and np.isfinite(z).all() and all(0<=r['p']<=1 for r in gate),'Gate probability')
    return float(((x[:,None]>z)+.5*(x[:,None]==z)).mean())
def validate(row,case,run,cuts):
    require(row['run']==run and row['case']==case and row['gpu']==case['gpu'],'Wrong experiment or case')
    if row.get('missing_landmarks'):
        require(case['shape'] in ('eyes','mouth') and not row['detectors'],'Unexpected missing geometry')
        return
    if 'mask_bits' in row:
        raw=zlib.decompress(base64.b64decode(row['mask_bits']))
        require(len(raw)==16*224*224//8 and digest(raw)==row['mask_sha'],'Mask digest')
        b=np.unpackbits(np.frombuffer(raw,dtype=np.uint8)).reshape(16,7,32,7,32)
        require(np.allclose(b.mean((0,2,4)).reshape(49),row['coverage'],rtol=0,atol=1e-7),'Mask coverage')
    require(set(row['detectors'])==set(cuts),'Detector list')
    for name,m in row['detectors'].items():
        require(0<=m['p']<=1 and (m['z'] is None or 0<=m['z']<=1),'Probability')
        eligible=case['shape']!='ff' or (case['mask']=='ok' and case['pristine']['status']=='ok')
        require(m['eligible']==eligible and (not eligible or m['z'] is not None),'Eligibility')
        scored=m['p']>=cuts[name] and eligible
        require(m['detected']==(m['p']>=cuts[name]),'Detection mismatch')
        require(set(m['scores'])==(set(ORDERS) if scored else set()),'Partial scores')
        for v in m['scores'].values():
            require(len(v['order'])==64,'Ordering')
            for k in ('fake','original'):
                q=v[k]
                require(len(q['curve'])==9 and all(0<=x<=1 for x in q['curve']),'Curve')
                require(abs(np.mean(q['curve'])-q['score'])<3e-7 and 0<=q['residual']<=TOL_RESIDUAL,'Score or solver')
            require(abs(v['paired']-(v['fake']['score']-v['original']['score']))<1e-10,'Pairing')
