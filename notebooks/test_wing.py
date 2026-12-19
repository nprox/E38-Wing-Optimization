import csv,gzip,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from safetensors.torch import load_file,save_file

import train,checkpoint
from TD3 import TD3,inputs,ceiling,catlayer,absSoft
from environment import designs,saved,loads,faces,mask,budget,vertices,validate,project,objective
from replay import result_file

torch.set_num_threads(1)

class Wing(unittest.TestCase):
    def test_archive(self):
        with gzip.open(train.here/'data/trials.csv.gz','rt') as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),8552)
        self.assertEqual(len({r['index'] for r in rows}),len(rows))
        eligible=[r for r in rows if r['event']=='done' and float(r['lift_n'])>=39.24]
        best=min(eligible,key=lambda r:float(r['drag_n']))
        self.assertEqual((len(eligible),best['step']),(2019,'18308'))
        np.testing.assert_allclose([float(best[k]) for k in ('lift_n','drag_n')],loads['TD3_18308'])
        done={int(r['index']):r for r in rows if r['event']=='done'}
        with np.load(train.here/'data/recent.npz') as z:
            ids,g,force=z['index'],z['g'],z['loads']
        self.assertEqual(len(ids),5350)
        self.assertEqual(set(ids),set(done))
        self.assertEqual(g.shape,(len(ids),152))
        np.testing.assert_array_equal(force,[[float(done[i][k]) for k in ('lift_n','drag_n')] for i in ids])
        np.testing.assert_allclose(2*g[:,-1],[float(done[i]['span_m']) for i in ids],atol=1e-6)
        np.testing.assert_array_equal(g[ids==int(best['index'])][0],designs['TD3_18308'])

    def test_names(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(train,'here',Path(tmp)/'repo'),patch.object(train,'check_tools'):
            with self.assertRaisesRegex(SystemExit,'No training checkpoint'):
                train.main(['resume','wing01'])
            with patch.object(train,'evaluate_design',side_effect=RuntimeError('test failure')):
                with self.assertRaises(SystemExit):train.main(['start','wing01','--scratch'])
            with self.assertRaisesRegex(SystemExit,'Name already used'):
                train.main(['start','wing01'])
            with patch.object(train,'attempt') as attempt:
                train.main(['status','wing01'])
                train.main(['resume','wing01'])
                attempt.assert_not_called()
            state=checkpoint.read(Path(tmp)/'runs/wing01')['run']
            self.assertEqual((state['name'],state['count'],state['counts']['failed']),('wing01',1,1))
            with patch.object(train,'evaluate_design',return_value=dict(lift_n=40.,drag_n=5.)):
                train.main(['evaluate','eval01','--design','TD3_18308'])
                train.main(['status','eval01'])
            self.assertTrue((Path(tmp)/'runs/eval01/result.json').is_file())
            self.assertFalse((train.here/'runs').exists())

    def test_recent(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(train,'check_tools'):
            folder=Path(tmp)/'seeded'
            a=train.arguments(['start','seeded','--design','recent'])
            def screen(path,g,**kw):
                path.mkdir(parents=True)
                (path/'forces.csv').write_text('iteration,CD,CL\n')
                return dict(case=str(path),screened=True)
            with patch.object(train,'evaluate_design',screen):
                train.train(folder,a)
            state=checkpoint.read(folder)['run']
            self.assertEqual(state['step'],0)
            self.assertEqual((folder/'recent.npz').read_bytes(),(train.here/'data/recent.npz').read_bytes())
            with patch.object(train,'here',Path(tmp)/'empty'):
                pool=train.replay(folder,state)
            self.assertEqual((len(pool.obs),len(pool.edges)),(5350,0))
            np.testing.assert_array_equal(pool.obs['archive_1797540699190281'],
                                          inputs(designs['TD3_18308'],*loads['TD3_18308']))

    def test_geometry(self):
        for k,g in designs.items():
            v=vertices(torch.tensor(g,dtype=torch.float64))[0].numpy()
            np.testing.assert_allclose(v,saved[k],atol=1e-11,rtol=0)
            self.assertAlmostEqual(v[:,2].max(),g[-1],places=7)
        edges=np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1)
        self.assertTrue((np.unique(edges,axis=0,return_counts=True)[1]==2).all())

    def test_projection(self):
        torch.manual_seed(137)
        x=torch.tensor(designs['TD3_10548']).float().repeat(128,1)
        x[::2,-1]=.2
        x[1::2,-1]=.95
        g,a=project(x,torch.randn_like(x)*3)
        torch.testing.assert_close(g-x,a*budget,atol=2e-7,rtol=1e-5)
        self.assertTrue((a[:,~mask]==0).all())
        self.assertLessEqual(float(torch.rad2deg(g[:,125:150].diff().abs().max())),5.0001)
        for v in g.numpy():validate(v)

    def test_architecture(self):
        torch.manual_seed(14)
        model=TD3()
        actor,q1,q2=model.net
        s=torch.tensor(np.stack([inputs(designs[k],*loads[k]) for k in designs]))
        a=actor(s)
        self.assertEqual(tuple(s.shape),(len(designs),155))
        self.assertEqual(tuple(a.shape),(len(designs),152))
        self.assertEqual([l.layer.out_features for l in actor.body],[250,250,150])
        self.assertTrue(all(isinstance(l,catlayer) for l in actor.body))
        groups=actor.unpack_action(a)
        self.assertEqual(list(groups),['r','l','phi','z_scalar','theta_local','theta_abs','a_2'])
        self.assertEqual([x.shape[-1] for x in groups.values()],[50,25,25,25,25,1,1])
        for name,head in actor.heads.items():
            self.assertIsInstance(head[0],catlayer)
            self.assertIsInstance(head[1],absSoft)
            self.assertTrue((groups[name].abs().sum(1)<=1.000001).all())
        self.assertTrue((a[:,~mask]==0).all())
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue(all(type(l) in (catlayer,absSoft,torch.nn.Linear,torch.nn.Sequential,torch.nn.ModuleDict)
                            for net in model.net for l in list(net.modules())[1:]))
        self.assertIsNot(q1.net[0].layer.weight,q2.net[0].layer.weight)
        for net in (q1,q2):
            self.assertEqual(net.net[0].layer.in_features,307)
            q=net(s,a)
            self.assertEqual(tuple(q.shape),(len(designs),1))
            self.assertTrue(torch.isfinite(q).all() and (q<=ceiling(s)).all())
            b=a.detach().clone()
            b[:,-1]=-.95
            self.assertFalse(torch.equal(net(s,b),q))

    def test_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            original,copy=TD3(),TD3()
            self.assertIsNone(train.arguments(['start','wing01']).weights)
            checkpoint.export(original,folder)
            checkpoint.load_weights(copy,folder)
            for net in (copy.net,copy.target):
                for x,y in zip(original.net.parameters(),net.parameters()):
                    torch.testing.assert_close(x,y,atol=0,rtol=0)
            save_file({'wrong':torch.zeros(1)},str(folder/'actor.safetensors'))
            with self.assertRaisesRegex(ValueError,'incompatible'):
                checkpoint.load_weights(copy,folder)

    def test_old_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            f=folder/'checkpoint.safetensors'
            save_file({'old':torch.zeros(1)},str(f),metadata={'state':json.dumps(dict(version=1))})
            before=f.read_bytes()
            with self.assertRaisesRegex(ValueError,'Incompatible checkpoint'):
                train.train(folder,train.arguments(['resume','old','--trials','1']))
            self.assertEqual(f.read_bytes(),before)

    def test_reward(self):
        self.assertGreater(objective(39.235218,4.214763),objective(*loads['TD3_10548']))
        self.assertLess(39.235218,39.24)
        self.assertEqual(objective(0,1),-.5)

    def test_resume(self):
        # A deterministic stand-in for external CFD isolates checkpoint and replay behavior.
        def solve(path,g,**kw):
            path.mkdir(parents=True)
            (path/'forces.csv').write_text('iteration,CD,CL\n')
            l,d=40.+g[150],4.+g[-1]
            return dict(case=str(path),lift_n=l,drag_n=d,J=objective(l,d))

        with tempfile.TemporaryDirectory() as tmp,patch.object(train,'check_tools'),patch.object(train,'evaluate_design',solve):
            base=Path(tmp)
            def run(name,mode,count):
                a=train.arguments([mode,name,'--trials',str(count)])
                if mode=='start':a.workers=2
                train.train(base/name,a)
            run('whole','start',4)
            run('split','start',2)
            run('split','resume',2)
            x,y=[load_file(str(base/k/'checkpoint.safetensors')) for k in ('whole','split')]
            self.assertEqual(set(x),set(y))
            for key in x:torch.testing.assert_close(x[key],y[key],rtol=0,atol=0)
            for i in range(1,5):
                a,b=[json.loads(result_file(base/k,i).read_text()) for k in ('whole','split')]
                for field in ('g','a','parent','id','reward'):self.assertEqual(a[field],b[field])
            state=checkpoint.read(base/'split')['run']
            self.assertEqual((state['count'],state['step'],state['counts']['done']),(4,8,4))

    def test_interrupted(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(train,'check_tools'):
            folder=Path(tmp)/'restart'
            def interrupt(path,g,**kw):
                path.mkdir(parents=True)
                (path/'forces.csv').write_text('iteration,CD,CL\n')
                return dict(case=str(path),screened=True)
            real_save=checkpoint.save
            def save(p,net,state,rng):
                if state['count']:raise KeyboardInterrupt()
                real_save(p,net,state,rng)
            with patch.object(train,'evaluate_design',interrupt),patch.object(checkpoint,'save',save):
                with self.assertRaises(KeyboardInterrupt):
                    train.train(folder,train.arguments(['start','restart','--scratch']))
            with patch.object(train,'evaluate_design') as solver:
                train.train(folder,train.arguments(['resume','restart']))
                solver.assert_not_called()
            state=checkpoint.read(folder)['run']
            self.assertEqual(state['counts']['screened'],1)
            self.assertEqual(state['step'],0)
            self.assertFalse(state['pending'])

if __name__=='__main__':unittest.main()
