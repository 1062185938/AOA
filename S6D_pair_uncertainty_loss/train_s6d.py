"""Validate fixed pair variance, then run matched D2 training on both Local inputs."""

from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import torch

BASE=Path('../S5B_joint_training').resolve()
sys.path.insert(0,str(BASE))
from train_s5b import Data, FeatureExtractor, Treatment, inference, load_model, read_json, read_npz, write_csv, write_json


def pair_loss(pred, observed, weights, mask):
    item=(pred[...,None]-observed).square()
    ap_loss=(item*weights).sum(dim=-1)
    return (ap_loss*mask).sum(dim=(1,2))/(mask.sum(dim=(1,2))+1e-8)


def verify_loss(floors):
    pred=torch.tensor([[[.25,.8]],[[.1,.9]]],requires_grad=True)
    observed=torch.tensor([[[.5,-.2]],[[.4,.8]]])
    target=observed[...,None].expand(-1,-1,-1,6)
    mask=torch.tensor([[[1.,0.]],[[0.,0.]]])
    expected=((pred-observed).square()*mask).sum(dim=(1,2))/(mask.sum(dim=(1,2))+1e-8)
    weights=torch.full_like(target,1/6)
    alternate=pair_loss(pred,target,weights,mask)
    torch.testing.assert_close(alternate,expected)
    grad=torch.autograd.grad(alternate.sum(),pred,retain_graph=True)[0]
    check=torch.autograd.grad(expected.sum(),pred)[0]
    torch.testing.assert_close(grad,check)
    torch.testing.assert_close(grad[1],torch.zeros_like(grad[1]))
    r=np.array([[[0,.01,.04,.09,.16,.25]]],np.float32)
    for s in floors:
        w=normalized_inverse(r,s*s,1.)
        np.testing.assert_allclose(w.sum(axis=-1),1,atol=1e-7)
        assert np.all(np.diff(w[0,0])<0)
    return dict(repeated_equal_pair_targets_match_D2_loss_and_gradient=True,
                zero_mask_loss_and_gradient_zero=True,weight_sum_one_within_each_ap=True)


def normalized_inverse(residual_variance,beta,gamma):
    inverse=1/(beta+gamma*residual_variance)
    return np.asarray(inverse/inverse.sum(axis=-1,keepdims=True),dtype=np.float32)


def pair_runner(path):
    source=(BASE/'packed_training.py').read_text()
    before="            if not treatment.lambda_v:\n                w[:,:,1]=0"
    assert source.count(before)==1
    source=source.replace(before, "            if treatment.direction=='pairs':\n"
                                  "                pair_mask=fit.w['pair_ap_mask']\n"
                                  "            elif not treatment.lambda_v:\n"
                                  "                w[:,:,1]=0")
    before="            if treatment.direction!='none':\n                observation_weights=w[xi]*valid_sample[:,:,None,None]"
    assert source.count(before)==1
    body=source.replace(before,"            if treatment.direction=='pairs':\n"
                               "                pred=g.project(x.reshape(-1,2)).reshape(len(runs),width,4,2)[...,0]\n"
                               "                horizontal=pair_loss(pred,target[xi],w[xi],pair_mask[xi]*valid_sample[:,:,None])\n"
                               "            elif treatment.direction!='none':\n"
                               "                observation_weights=w[xi]*valid_sample[:,:,None,None]")
    path.write_text(body,encoding='utf-8')
    module=ModuleType('s6d_packed')
    module.pair_loss=pair_loss
    exec(compile(body,str(path),'exec'),module.__dict__)
    return module.PackedFit


def predict(data,path,ids,split):
    out=path/f'{split}_prediction.npz'
    if out.exists():
        pred=read_npz(out)
        np.testing.assert_array_equal(pred['index'],ids)
        xy=pred['xy']
    else:
        xy=inference(data,load_model(data,path),ids)
        assert np.isfinite(xy).all()
        tmp=out.with_suffix('.partial.npz')
        np.savez_compressed(tmp,xy=xy,index=ids)
        tmp.replace(out)
    assert xy.shape==(len(ids),2) and np.isfinite(xy).all()
    return xy


class Experiment:
    def __init__(self, config_path='config.json'):
        self.cfg=cfg=read_json(config_path)
        self.root=root=Path(cfg['output'])
        root.mkdir(exist_ok=True)
        d=Path(cfg['direction_source'])
        c=Path(cfg['input_source'])/'run01'
        self.obs=read_npz(d/'run01/quality_observations.npz')
        self.local=read_npz(c/'inputs/direction_observations.npz')
        self.prep=read_json(c/'preparation.json')
        base=read_json(BASE/'config.json')
        for key in ('legacy_dir','s5a_dir','data_dir'):
            base[key]=str((BASE/base[key]).resolve())
        self.data=data=Data(base,root)
        split=read_npz(root/'split_indices.npz')
        for key in ('file_number','raw_index','timestamp_s','stride5_index','original_train','train','validation','test'):
            np.testing.assert_array_equal(split[key],self.obs[key])
            np.testing.assert_array_equal(split[key],self.local[key])
        w=read_npz('../S6B2_soft_quality/run01/quality_weights.npz')
        self.gates={}
        self.targets={}
        self.variances={}
        self.x={}
        self.floors=cfg['std_floors_q']
        k_d=data.geometry.wavenumber_spacing[:,0].cpu().numpy().astype(np.float64)
        for state in cfg['conditions']:
            i=list(self.obs['conditions']).index(state)
            j=list(self.local['conditions']).index(state)
            k=list(w['conditions']).index(state)
            gate=self.local['u2'][j]
            np.testing.assert_array_equal(gate,w['weights'][list(w['methods']).index('U2'),k])
            np.testing.assert_array_equal(self.local['q_h'][j],self.obs['ap_q_h'][i])
            self.gates[state]=gate
            self.targets[state]=self.obs['pair_q_h'][i]
            rms=np.deg2rad(self.obs['pair_fit_residual_deg'][i].astype(np.float64))
            self.variances[state]=np.square(rms/k_d[None,:,None]).astype(np.float32)
            h=np.load(self.prep['feature_paths'][state])
            assert h.shape==(16681,32,13) and h.dtype==np.complex64
            self.x[state]=FeatureExtractor('abs').feature_extract(torch.from_numpy(h),4)
            assert torch.isfinite(self.x[state]).all()
        self.runner=pair_runner(root/'packed_pair_snapshot.py')
        write_json(root/'loss_verification.json',verify_loss(self.floors))

    def configure(self,state,stage,floor=None):
        data=self.data
        data.x_cpu=self.x[state]
        data.x=data.x_cpu.to(data.device)
        gate=self.gates[state].astype(np.float32)
        i=list(self.local['conditions']).index(state)
        data.targets['cos'][:,:,0]=torch.from_numpy(self.local['q_h'][i]).to(data.device)
        data.targets['pairs']=torch.from_numpy(self.targets[state]).to(data.device)
        weights=np.full_like(self.targets[state],1/6)
        weights_selected=normalized_inverse(self.variances[state],floor**2,self.cfg['gamma']) if floor is not None else weights
        data.weights.update(U2=torch.from_numpy(np.stack((gate,np.zeros_like(gate)),axis=-1)).to(data.device),
                            pair_ap_mask=torch.from_numpy(gate).to(data.device),
                            uniform_pair=torch.from_numpy(weights).to(data.device),
                            variance_pair=torch.from_numpy(weights_selected).to(data.device))
        indices=data.fit_scan if stage=='scan' else data.fit_full
        data.sets[stage]=data.prepare(indices)

    def spend(self,trainer,state,stage,label,indices):
        treatment={'D2-U2':Treatment('B1','cos','U2',self.cfg['lambda_h']),
                   'D2-Pair':Treatment('B1','pairs','uniform_pair',self.cfg['lambda_h'])}.get(
                       label,Treatment('B1','pairs','variance_pair',self.cfg['lambda_h']))
        seeds=self.cfg['seeds']
        paths={seed:self.root/stage/state/label/f'seed{seed}' for seed in seeds}
        statuses=trainer.train(treatment,paths)
        split='validation' if stage=='scan' else 'test'
        for seed,p in paths.items():
            status=statuses[seed]
            assert status['epoch1_triplets_sha256']==trainer.cache[seed].hash
            assert status['epochs_completed']==100 and not status['nonfinite']
            xy=predict(self.data,p,indices,split)
            yield seed,p,xy

    def scan(self):
        assert self.cfg['conditions']==['measured','snr10'] and self.cfg['seeds']==[10,11,12]
        self.configure('measured','scan')
        trainer=self.runner(self.data,'scan',self.cfg['seeds'])
        assert all(z.steps==107 for z in trainer.cache.values())
        records=[]
        for state in self.cfg['conditions']:
            self.configure(state,'scan')
            trainer.fit=self.data.sets['scan']
            choices=[('D2-U2',None),('D2-Pair',None)]+[(f'W{s:g}',s) for s in self.floors]
            for label,floor in choices:
                if floor is not None:
                    self.configure(state,'scan',floor)
                    trainer.fit=self.data.sets['scan']
                val=self.data.val
                for seed,_,xy in self.spend(trainer,state,'scan',label,val):
                    err=np.linalg.norm(xy-self.data.gt[val],axis=1)
                    records.append(dict(condition=state,scheme=label,floor_q=floor,seed=seed,mde_m=float(err.mean()),
                                        p95_m=float(np.percentile(err,95))))
            print(f'{state}: validation grid finished',flush=True)
        write_csv(self.root/'validation_scan.csv',records)
        ranking=[]
        for floor in self.floors:
            rows=[x for x in records if x['floor_q']==floor]
            assert len(rows)==6
            ranking.append(dict(floor_q=floor,beta=floor**2,mde_m=float(np.mean([r['mde_m'] for r in rows])),
                                p95_m=float(np.mean([r['p95_m'] for r in rows]))))
        best=min(ranking,key=lambda r:(r['mde_m'],r['p95_m'],-r['beta']))
        write_csv(self.root/'validation_summary.csv',ranking)
        write_json(self.root/'locked_plan.json',dict(**best,gamma=self.cfg['gamma'],
                                                     direction_loss_weight=self.cfg['lambda_h'],
                                                     selection=self.cfg['selection'],selected_on_validation_only=True))
        print(f'Locked beta={best["beta"]}, gamma={self.cfg["gamma"]}',flush=True)
        return best['floor_q']

    def formal(self,floor):
        self.configure('measured','formal',floor)
        runner=self.runner(self.data,'formal',self.cfg['seeds'])
        rows=[]
        for seed,cache in runner.cache.items():
            old=read_json(Path('../S6B2_soft_quality/run01/formal/measured/U2')/f'seed{seed}'/'train_status.json')
            assert cache.hash==old['epoch1_triplets_sha256'] and cache.steps==old['steps']==134
        for state in self.cfg['conditions']:
            self.configure(state,'formal',floor)
            runner.fit=self.data.sets['formal']
            for method,key in (('D2-U2','D2-U2'),('D2-Pair','D2-Pair'),('D2-Pair-W',f'W{floor:g}')):
                for seed,p,_ in self.spend(runner,state,'formal',key,self.data.test):
                    rows.append(dict(condition=state,method=method,seed=seed,path=str(p)))
            print(f'{state}: formal three-method comparison completed',flush=True)
        assert len(rows)==3*len(self.cfg['conditions'])*len(self.cfg['seeds'])
        np.savez_compressed(self.root/'pair_weights.npz',conditions=self.cfg['conditions'],
                            stride5_index=self.obs['stride5_index'],u2=np.stack([self.gates[s] for s in self.cfg['conditions']]),
                            R_p_q2=np.stack([self.variances[s] for s in self.cfg['conditions']]),
                            weight=np.stack([normalized_inverse(self.variances[s],floor**2,self.cfg['gamma'])
                                             for s in self.cfg['conditions']]),
                            train=self.data.fit_scan,validation=self.data.val,test=self.data.test,
                            file_number=self.obs['file_number'],raw_index=self.obs['raw_index'],timestamp_s=self.obs['timestamp_s'])
        write_json(self.root/'training_complete.json',dict(rows=rows,identical_triplet_schedule=True,training_uses_ue_labels=False,
                                                            validation_candidates=len(self.floors)*6))


if __name__=='__main__':
    exp=Experiment()
    exp.formal(exp.scan())
