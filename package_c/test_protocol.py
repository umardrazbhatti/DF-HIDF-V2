"""Offline tests. These fixtures cannot be used as research measurements."""
from pathlib import Path
import sys,unittest,io,zipfile,tempfile,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from protocol import (masks,describe,build,auc,require,validate,np,ORDERS,SHAPES,atomic,digest,read)
from controller import restore,stage_inputs,verify_pilot
import evaluate,backbones
def dummy(s,g=0):
    q=dict(score=.3,curve=[.3]*9,residual=1e-8)
    orders={o:dict(fake=q,original=q,paired=0.,order='a'*64) for o in ORDERS}
    return dict(case=s,run='run',phase='pilot',gpu=g,
                detectors={'m':dict(p=.51,z=.2,detected=True,eligible=True,scores=orders,repeats=[0.,0.])})
class TestProtocol(unittest.TestCase):
    def test_queues(self):
        h=[dict(idx=i) for i in range(100)]
        ff=[dict(idx=i) for i in range(140)]
        a,b=[build(dict(stage='E14',cases=h),p) for p in 'AB']
        self.assertEqual(len(set(a)|set(b)),600)
        self.assertFalse(set(a)&set(b))
        for p in 'AB':
            d=build(dict(stage='E15',cases=h,ff=ff),p)
            self.assertEqual(len(d),340)
            self.assertEqual(sum(v['gpu'] for v in d.values()),170)
    def test_mask_bits(self):
        y,x=np.mgrid[-1:1:224j,-1:1:224j]
        m=(((x-.05)/.33)**2+((y+.04)/.3)**2<1).astype('float32')
        for shape in SHAPES:
            a=masks(2,shape,m,dict(eyes=[0,-.22],mouth=[.05,.31]))
            cov,meta=describe(a)
            self.assertLess(abs(cov.mean()-m.mean()),.001)
            self.assertEqual(a.shape,(16,224,224))
            self.assertEqual(bool(np.array_equal(a[0],a[8])),shape!='moving')
            c=dict(gpu=0,shape=shape)
            r=dummy(c);r.update(meta,coverage=cov.tolist())
            validate(r,c,'run',{'m':.5})
            r['mask_sha']='bad'
            with self.assertRaises(ValueError):validate(r,c,'run',{'m':.5})
    def test_scores(self):
        c=dict(shape='paste',gpu=0)
        for op in ('wrong part','partial','nan','below','residual'):
            r=dummy(c);m=r['detectors']['m']
            if op=='wrong part':r['run']='other'
            elif op=='partial':m['scores'].pop('random')
            elif op=='nan':m['p']=np.nan
            elif op=='below':m['p']=.4
            else:m['scores']['mask']['fake']['residual']=.002
            with self.assertRaises(ValueError):validate(r,c,'run',{'m':.5})
    def test_auc(self):
        rows=[dict(label=i%2,name=str(i),p=float(i%2)) for i in range(280)]
        self.assertEqual(auc(rows),1.)
        for r in rows:r['p']=.5
        self.assertEqual(auc(rows),.5)
        with self.assertRaises(ValueError):auc(rows[:-1])
    def test_input(self):
        with tempfile.TemporaryDirectory() as t:
            f=Path(t);out=f/'base';out.mkdir()
            with zipfile.ZipFile(f/'tiny.bin','w') as z:z.writestr('model',b'ok')
            plan=dict(member='tiny.bin',upload='tiny-v1',sha=digest((f/'tiny.bin').read_bytes()),assets={'model':digest(b'ok')})
            stage_inputs(plan,f,out)
            self.assertEqual((out/'private/model').read_bytes(),b'ok')
            with zipfile.ZipFile(f/'tiny-v1.zip','w') as z:z.write(f/'tiny.bin','tiny.bin')
            with self.assertRaises(ValueError):stage_inputs(plan,f,out)
    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as t:
            f=Path(t);inp=f/'in';out=f/'out';inp.mkdir();(out/'records').mkdir(parents=True)
            items={str(g):dict(gpu=g,shape='ellipse',key=str(g)) for g in (0,1)}
            j=dict(run='run',cuts={'m':.5},restore_count=1,part='B')
            for g in (0,1):atomic(out/f'pilot{g}.json',dummy(items[str(g)],g))
            verify_pilot(out,j,items)
            buf=json.dumps(dummy(items['0'])).encode()
            s=dict(part='B',run='run',pending=['1'],verified={'0':digest(buf)},status='PARTIAL')
            with zipfile.ZipFile(inp/'b-resume.zip','w') as z:
                z.writestr('status.json',json.dumps(s));z.writestr('records/0.json',buf)
            self.assertEqual(restore(inp,out,j,items),['0'])
            for field,value in [('restore_count',0),('part','A'),('run','other'),('restore_count',2)]:
                with self.assertRaises(ValueError):restore(inp,out,{**j,field:value},items)
            atomic(inp/'status.json',s)
            with self.assertRaises(ValueError):restore(inp,out,j,items)
if __name__=='__main__':unittest.main(verbosity=2)
