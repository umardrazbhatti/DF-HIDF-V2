"""Deterministic CPU checks. GPU pilots run separately in each assigned session."""
import sys, unittest, copy
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rules as r
import score
import session

def fixture(stage,phase='production'):
    k='rule' if stage=='E18' else 'main'
    job=dict(stage=stage,run='r',session='s',rev='test',cuts={} if k=='rule' else {k:.5},weights={k:'w'})
    c=dict(idx=1,key='k',gpu=0)
    sides,orders=(r.STATES,r.RANKS) if k=='rule' else (r.SIDES,r.ORDERS)
    values=dict(zip(sides,(.01,.01,.99,.99))) if k=='rule' else {s:.8 for s in sides}
    q=dict(curve=[.3]*9,score=.3,residual=1e-8)
    m=dict(p=values,eligible=True,weight='w',curves={s:{o:copy.deepcopy(q) for o in orders} for s in sides})
    v=dict(run='r',session='s',phase=phase,gpu=0,case=c,models={k:m},seed=18001 if k=='rule' else 3001,
           orders={o:r.identity(o) for o in orders},inputs={s:r.identity(s) for s in sides},
           environment=dict(revision='test',gpu='Tesla T4',selftest=True),peak=1,seconds=2)
    if k=='rule':
        v['checks']=dict(swap_on=.99,swap_off=.01,**{'background_'+s:values[s] for s in sides})
        v.update(effects=r.effects(values,v['checks']),edit_change=.1,cue_change=.2)
    else:
        c.update(fake=v['inputs']['fake'],original=v['inputs']['clean'],p={k:[.8,.8]},
                 reference={k:{o:[[.3]*9,[.3]*9] for o in orders}},orders=v['orders'].copy())
        v.update(mae=dict.fromkeys(r.STRESS,1),coverage_error=0,reconstruction_error=0)
    if phase=='pilot':m['repeat']=dict.fromkeys(('00','11') if k=='rule' else ('fake','clean'),0.)
    return v,c,job

class Tests(unittest.TestCase):
    def test_assignment(self):
        for stage,n in [('E17',100),('E18',200)]:
            pl=dict(stage=stage,cases=[dict(idx=i,target=str(i)) for i in range(n)])
            a,b=[r.build(pl,x) for x in 'AB']
            self.assertEqual(len(a.keys()|b.keys()),n)
            for part in (a,b):
                self.assertEqual(sum(c['gpu'] for c in part.values()),n//4)
                self.assertNotEqual(r.pilot(part,0),r.pilot(part,1))
            pl['cases'][0]['target']='1'
            with self.assertRaises(ValueError):r.build(pl,'A')

    def test_merged_assignments_and_pilots(self):
        for stage,n in [('E17',100),('E18',200)]:
            cases=[dict(idx=2*i+7,target=str(i)) for i in range(n)]
            if stage=='E17':
                for i,c in enumerate(cases):
                    c['reference']={} if i<4 else {'main':{},'sbi':{}}
            plan=dict(stage=stage,cases=cases)
            a,b,both=[r.build(plan,k) for k in ('A','B','ALL')]
            self.assertEqual(list(both.items()),list(a.items())+list(b.items()))
            self.assertEqual(len(both),n)
            pilots=set()
            for g in (0,1):
                self.assertEqual(sum(v['gpu']==g for v in both.values()), n//2)
                tasks=r.pilot_tasks(plan,'ALL',g)
                self.assertEqual(list(tasks.values()),[r.pilot(a,g),r.pilot(b,g)])
                self.assertEqual(list(r.pilot_tasks(plan,'A',g)),[f'pilot{g}.json'])
                pilots.update(v['key'] for v in tasks.values())
            self.assertEqual(len(pilots),4)
            with self.assertRaises(ValueError):r.build(plan,'AB')

    def test_rolling_checkpoint(self):
        import tempfile,zipfile,json
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as work:
            root=Path(work)
            inp=root/'input'
            folder=inp/'demo'
            restored=root/'restore'
            (restored/'records').mkdir(parents=True)
            v,c,j=fixture('E18')
            j.update(start=0.,restored=[],part='ALL',restore_count=1)
            items={'k':c,'other':dict(c,key='other')}
            r.atomic(folder/'passed.json',dict(run=j['run']))
            r.atomic(folder/'records/k.json',v)
            (folder/'records/other.part').write_bytes(b'unfinished')
            (folder/'live.log').write_text('log')
            self.assertEqual(session.checkpoint(folder,j,items),1)
            path=inp/'demo-resume.zip'
            original=path.read_bytes()
            with zipfile.ZipFile(path) as z:
                self.assertEqual(set(z.namelist()),{'passed.json','status.json','records/k.json','live.log'})
                self.assertEqual(json.loads(z.read('status.json'))['pending'],['other'])
            with patch.object(session.os,'replace',side_effect=OSError('busy')):
                with self.assertRaises(OSError):session.checkpoint(folder,j,items)
            self.assertEqual(path.read_bytes(),original)
            for change in (dict(part='A'),dict(stage='E17'),dict(rev='old'),dict(restore_count=0)):
                with self.assertRaises(ValueError):session.restore(inp,restored,dict(j,**change),items)
            self.assertEqual(session.restore(inp,restored,j,items),['k'])
            self.assertEqual(r.sha(folder/'records/k.json'),r.sha(restored/'records/k.json'))

    def test_controls(self):
        masks=r.sites()
        a=r.cue_orders(123)
        for k,o in a.items():
            np.testing.assert_array_equal(np.sort(o),np.arange(224**2))
            np.testing.assert_array_equal(o,r.cue_orders(123)[k])
            if k!='random':self.assertTrue(masks[k].ravel()[o[:r.SIZE**2]].all())
        self.assertFalse(np.array_equal(a['random'],r.cue_orders(124)['random']))

    def test_transforms(self):
        x=np.arange(16*224*224*3,dtype=np.uint8).reshape(16,224,224,3)
        original=x.copy()
        lag=r.stress_rgb(x,'lag1',None)
        np.testing.assert_array_equal(lag[0],x[0])
        np.testing.assert_array_equal(lag[1:],x[:-1])
        shift=r.stress_rgb(x,'right8',None)
        np.testing.assert_array_equal(shift[:, :,8:],x[:,:,:-8])
        np.testing.assert_array_equal(shift[:,:,0],x[:,:,8])
        np.testing.assert_array_equal(r.stress_rgb(x,'brightness',None),np.clip(x.astype(int)+20,0,255))
        np.testing.assert_array_equal(x,original)

    def test_joint_worker(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        class Vec(np.ndarray):
            def cpu(self):return self
            def numpy(self):return np.asarray(self)
        def mock_remove(det,clip,order,seed,label):
            for i in range(9):det.scorer(i)
            return dict(residual=0.)
        api=SimpleNamespace(cat=lambda z:np.concatenate(z).view(Vec))
        score.bind(api,None)
        models={k:SimpleNamespace(scorer=lambda x,p=i:{'deployed':np.array([p+.01*x])})
                for k,i in [('main',.2),('sbi',.5)]}
        with patch.object(score.b,'remove',mock_remove):
            out=score.batch(models,None,None,0,'test')
        self.assertAlmostEqual(out['main']['score'],.24)
        self.assertAlmostEqual(out['sbi']['score'],.54)
        for q in out.values():r.curve(q)

    def test_crossed_rule(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        class Vec(np.ndarray):
            def mean(self,dim):
                return np.asarray(self).mean(axis=dim)
        t=SimpleNamespace(sigmoid=lambda x:1/(1+np.exp(-x)))
        pat=score.checker()
        mu=np.array([.485,.456,.406]).reshape(1,3,1,1)
        sd=np.array([.229,.224,.225]).reshape(1,3,1,1)
        x=np.zeros((4,2,3,224,224)).view(Vec)
        score.region(x[1::2],'cue')[:]=((.5+.25*pat)-mu)/sd
        score.region(x[2:],'edit')[:]=1
        with patch.multiple(score,create=True,torch=t,pattern=pat,mu=mu,sd=sd):
            vals=score.Rule()(x)['deployed']
        self.assertLess(vals[0],.02)
        self.assertGreater(vals[1],.98)
        np.testing.assert_array_equal(vals[:2],vals[2:])

    def test_effects(self):
        v,c,j=fixture('E18')
        self.assertTrue(r.passes(v['effects']))
        for key in v['effects']:
            self.assertFalse(r.passes(dict(v['effects'],**{key:0 if key=='cue_min' else .01})))
        pat=score.checker()
        self.assertEqual(pat.mean(),0)
        self.assertTrue((pat**2==1).all())

    def test_stages(self):
        for stage in ('E17','E18'):
            for phase in ('production','pilot'):
                v,c,j=fixture(stage,phase)
                r.validate(v,c,j,phase)
                if phase=='pilot':
                    v['models'][next(iter(v['models']))]['repeat']={}
                    with self.assertRaises(ValueError):r.validate(v,c,j,phase)
                else:
                    v['seed']+=1
                    with self.assertRaises(ValueError):r.validate(v,c,j)

    def test_bad_curve(self):
        for bad in [dict(residual=.1),dict(curve=[0]*8),dict(score=float('nan')),dict(score=.32)]:
            v,c,j=fixture('E17')
            v['models']['main']['curves']['lag1']['mask'].update(bad)
            with self.assertRaises(ValueError):r.validate(v,c,j)
        v,c,j=fixture('E17')
        c['reference']['main']['mask'][0][0]=.2
        with self.assertRaises(ValueError):r.validate(v,c,j)
        v,c,j=fixture('E18')
        del v['models']['rule']['curves']['10']
        with self.assertRaises(ValueError):r.validate(v,c,j)

    def test_inconclusive(self):
        v,c,j=fixture('E18')
        m=v['models']['rule'];m['p']['11']=.02
        v['effects']=r.effects(m['p'],v['checks'])
        with self.assertRaises(ValueError):r.validate(v,c,j)
        m.update(eligible=False,curves={})
        r.validate(v,c,j)

    def test_pristine_only(self):
        v,c,j=fixture('E17')
        m=v['models']['main'];m.update(eligible=False,curves={})
        with self.assertRaises(ValueError):r.validate(v,c,j)
        c['reference']={};c['orders']={};c['p']['main'][0]=m['p']['fake']=.1
        r.validate(v,c,j)

if __name__=='__main__':unittest.main()
