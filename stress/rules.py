"""Independent case assignments, matched perturbations and complete-record checks."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'package_c'))
from protocol import ORDERS, require, read, identity, atomic, sha, digest
from design import FRACTIONS, TOL_P, TOL_CURVE, TOL_RESIDUAL, TOL_COVERAGE

STRESS=('jpeg85','jpeg50','right8','lag1','half','brightness')
SIDES=('fake','clean',*STRESS)
STATES=('00','10','01','11')  # edit, decision cue
SITES={'cue':(8,8),'edit':(80,80),'decoy':(8,152)}
RANKS=(*SITES,'random')
SIZE=64
MARGIN=.8

def build(plan,part):
    stage=plan['stage']
    require(stage in ('E17','E18') and part in ('A','B','ALL'),'Invalid study or part')
    cases=plan['cases']
    expected=100 if stage=='E17' else 200
    require(len(cases)==len({c['target'] for c in cases})==len({c['idx'] for c in cases})==expected,'Cohort mismatch')
    if part=='ALL':
        # Keep the original GPU mapping, even on a partially restored queue.
        a,b=build(plan,'A'),build(plan,'B')
        require(not a.keys() & b.keys() and len(a)+len(b)==expected,'Invalid union')
        return {**a,**b}
    return {stage+'_%04d'%c['idx']:dict(c,key=stage+'_%04d'%c['idx'],gpu=j%2)
            for j,c in enumerate(cases[int(part=='B')::2])}

def pilot(items,gpu):
    return next(c for c in items.values() if c['gpu']==gpu and
                ('reference' not in c or len(c['reference'])==2))

def pilot_tasks(plan,part,gpu):
    """One original readiness check per part per GPU, always before production."""
    if part=='ALL':
        return {f'pilot{p}{gpu}.json':pilot(build(plan,p),gpu) for p in ('A','B')}
    return {f'pilot{gpu}.json':pilot(build(plan,part),gpu)}

def stress_rgb(rgb,key,cv2):
    """One perturbation at a time on a pristine uint8 RGB frame stack."""
    require(rgb.shape==(16,224,224,3) and rgb.dtype==np.uint8,'Unexpected input geometry')
    if key=='lag1':return rgb[np.maximum(0,np.arange(16)-1)].copy()
    if key=='right8':return np.pad(rgb,((0,0),(0,0),(8,0),(0,0)),mode='reflect')[:,:,:224].copy()
    if key=='brightness':return np.minimum(rgb.astype(np.uint16)+20,255).astype(np.uint8)
    def convert(x):
        if key=='half':
            small=cv2.resize(x,(112,112),interpolation=cv2.INTER_AREA)
            return cv2.resize(small,(224,224),interpolation=cv2.INTER_LINEAR)
        require(key in ('jpeg85','jpeg50'),'Unknown mismatch')
        ok,buf=cv2.imencode('.jpg',np.ascontiguousarray(x[:,:,::-1]),[cv2.IMWRITE_JPEG_QUALITY,int(key[-2:])])
        require(ok,'JPEG encoding failed')
        image=cv2.imdecode(buf,cv2.IMREAD_COLOR)
        require(image is not None and image.shape==x.shape,'JPEG decoding failed')
        return image[:,:,::-1]
    return np.stack([convert(x) for x in rgb])

def sites():
    masks={}
    for k,(y,x) in SITES.items():
        v=np.zeros((224,224),bool)
        v[y:y+SIZE,x:x+SIZE]=True
        masks[k]=v
    require(all(m.sum()==SIZE**2 for m in masks.values()) and np.max(sum(m.astype(int) for m in masks.values()))==1,'Overlapping sites')
    return masks

def cue_orders(idx):
    # Matched-region maps with the same deterministic tie breaking for every order.
    base=np.random.default_rng(18000+idx).permutation(224*224)
    orders={'random':base}
    for k,mask in sites().items():
        first=mask.ravel()[base]
        orders[k]=np.concatenate((base[first],base[~first]))
    return orders

def effects(values,checks):
    return dict(cue_min=min(values['01']-values['00'],values['11']-values['10']),
        edit_max=max(abs(values['11']-values['01']),abs(values['10']-values['00'])),
        swap_max=max(abs(checks['swap_on']-values['01']),abs(checks['swap_off']-values['10'])),
        background_max=max(abs(checks['background_'+k]-values[k]) for k in STATES))

def passes(e):
    return e['cue_min']>=MARGIN and max(e['edit_max'],e['swap_max'],e['background_max'])<=1e-6

def curve(q):
    require(len(q['curve'])==len(FRACTIONS) and all(0<=x<=1 for x in q['curve']),'Curve grid or probability')
    require(0<=q['residual']<=TOL_RESIDUAL and abs(np.mean(q['curve'])-q['score'])<=3e-7,'Score or residual mismatch')
    if 'solver' in q:
        require(q['solver']=='direct_float64' and q['initial_residual']>TOL_RESIDUAL
                and len(q['fraction_residuals'])==len(FRACTIONS)
                and all(0<=v<=TOL_RESIDUAL for v in q['fraction_residuals']),'Fallback validation')

def validate(r,c,job,phase='production'):
    require(r['case']==c and r['gpu']==c['gpu'] and r['run']==job['run'] and r['phase']==phase,'Wrong assignment')
    require(r['environment']['revision']==job['rev'] and 'T4' in r['environment']['gpu'],'Unexpected runtime')
    stress=job['stage']=='E17'
    sides,orders=(SIDES,ORDERS) if stress else (STATES,RANKS)
    require(set(r['inputs'])==set(sides) and all(len(v)==64 for v in r['inputs'].values()),'Missing input')
    require(set(r['orders'])==set(orders) and len(set(r['orders'].values()))==len(orders)
            and all(len(v)==64 for v in r['orders'].values()),'Incomplete order list')
    require(r['seed']==(3000 if stress else 18000)+c['idx'],'Changed noise schedule')
    require(set(r['models'])==(set(job['cuts']) if stress else {'rule'}),'Wrong model')
    if stress:
        require(r['inputs']['clean']==c['original'] and r['inputs']['fake']==c['fake'],'E14 inputs differ')
        require(r['coverage_error']<=TOL_COVERAGE and r['reconstruction_error']<=1e-6,'Reconstruction error')
        require(set(r['mae'])==set(STRESS) and all(0<=v<=255 for v in r['mae'].values()),'Missing stress measurement')
        require(not c['orders'] or r['orders']==c['orders'],'E14 ordering mismatch')
    else:
        require(len(set(r['inputs'].values()))==4 and r['edit_change']>0 and r['cue_change']>0,'Inactive intervention')
        require(set(r['checks'])=={'swap_on','swap_off',*('background_'+k for k in STATES)}
                and all(0<=q<=1 for q in r['checks'].values()),'Intervention missing')
    for k,m in r['models'].items():
        v=m['p']
        require(set(v)==set(sides) and all(0<=q<=1 for q in v.values()),'Invalid baseline probability')
        if stress:
            require(m['weight']==job['weights'][k],'Unexpected detector')
            require(max(abs(v[x]-c['p'][k][i]) for i,x in enumerate(('fake','clean')))<=TOL_P,'E14 prediction drift')
            eligible=v['fake']>=job['cuts'][k]
            require(eligible==(k in c['reference']),'Eligibility drift')
        else:
            e=effects(v,r['checks'])
            require(e==r['effects'],'Effects mismatch')
            eligible=passes(e)
        require(m['eligible']==eligible and set(m['curves'])==(set(sides) if eligible else set()),'Incomplete coverage')
        for side,q in m['curves'].items():
            require(set(q)==set(orders),'Missing reference')
            for o,item in q.items():
                curve(item)
                if stress and side in ('fake','clean'):
                    old=c['reference'][k][o][int(side=='clean')]
                    require(max(abs(np.subtract(old,item['curve'])))<=TOL_CURVE,'Clean E14 curve mismatch')
        if phase=='pilot':
            require(eligible and set(m['repeat'])==set(('fake','clean') if stress else ('00','11'))
                    and all(0<=x<=TOL_CURVE for x in m['repeat'].values()),'Repeat check failed')
    require(r['seconds']>=0 and r['peak']>0,'Missing performance data')
