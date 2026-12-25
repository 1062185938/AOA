"""Run pilot, matched-SNR and measured-to-noise comparisons with the historical trainer."""

from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import csv

import numpy as np
import torch

BASE=Path('../S5B_joint_training').resolve()
sys.path[:0]=[str(BASE),str(Path('../S6B2_soft_quality').resolve())]
from train_s5b import Data, FeatureExtractor, Treatment, inference, load_model, read_json, read_npz, write_csv, write_json
from packed_training import PackedFit
from train_s6b2 import batch_health


def save_predictions(path, ids, xy):
    assert xy.shape==(len(ids),2) and np.isfinite(xy).all()
    path.parent.mkdir(parents=True,exist_ok=True)
    partial=path.with_suffix('.partial.npz')
    np.savez_compressed(partial,index=ids,xy=xy)
    partial.replace(path)


def csv_rows(path):
    with path.open(newline='',encoding='utf-8') as file:
        return list(csv.DictReader(file))


class Suite:
    def __init__(self):
        self.cfg=cfg=read_json('config.json')
        self.root=root=Path(cfg['output'])
        self.meta=read_json(root/'preparation.json')
        self.obs=read_npz(root/'inputs/direction_observations.npz')
        self.states=self.obs['conditions'].tolist()
        assert self.states==[*cfg['main_conditions'],*cfg['independent_conditions']]
        baseline=read_json(BASE/'config.json')
        for key in ('data_dir','s5a_dir','legacy_dir'):
            baseline[key]=str((BASE/baseline[key]).resolve())
        self.data=data=Data(baseline,root)
        split=read_npz(root/'split_indices.npz')
        for key in ('stride5_index','raw_index','timestamp_s','file_number','original_train','validation','train','test'):
            np.testing.assert_array_equal(split[key],self.obs[key])
        plan=read_json(BASE/'run01/selected_plan.json')
        assert cfg['formal_seeds']==plan['formal_seeds']==list(range(10,20))
        template=Treatment(**plan['methods']['D2'])
        assert (template.base,template.direction,template.lambda_h,template.lambda_v)==('B1','cos',5,0)
        self.treatments={'B1':Treatment(**plan['methods']['B1']),
                         'P2':Treatment(**plan['methods']['P2']),
                         'D2-U0':replace(template,quality='U0'),
                         'D2-U2':replace(template,quality='U2')}
        self.s5d=Path('../S5D_ap_async')
        self.s6b=Path(cfg['quality_source'])
        old=read_npz(self.s6b/'run01/quality_weights.npz')
        for case in ('measured','snr10'):
            ai=list(old['conditions']).index(case)
            bi=self.states.index(case)
            for m in ('U0','U2'):
                np.testing.assert_array_equal(old['weights'][list(old['methods']).index(m),ai],self.obs[m.lower()][bi])
        self.runner=PackedFit(data,'formal',cfg['formal_seeds'])
        for seed,cache in self.runner.cache.items():
            status=read_json(self.archived('measured','D2-U0',seed)/'train_status.json')
            assert cache.hash==status['epoch1_triplets_sha256'] and cache.steps==status['steps']==134
        self.features={}
        self.records=[]
        self.health=[]
        self.model_paths={}
        self.sources={}
        self.coverage_summary()

    def archived(self,state,method,seed):
        if state=='measured' and method in ('P2','D2-U0'):
            tag='P2' if method=='P2' else 'D2'
            return self.s5d/'run01/local/formal'/tag/f'seed{seed}'
        if state in ('measured','snr10') and method in ('D2-U0','D2-U2'):
            return self.s6b/'run01/formal'/state/method.split('-')[1]/f'seed{seed}'
        return None

    def inputs(self,state):
        if state not in self.features:
            h=np.load(self.meta['feature_paths'][state])
            assert h.shape==(16681,32,13) and h.dtype==np.complex64
            x=FeatureExtractor('abs').feature_extract(torch.from_numpy(h),4)
            power=20*np.log10(np.linalg.norm(h.reshape(len(h),4,-1),axis=-1))
            assert torch.isfinite(x).all() and np.isfinite(power).all()
            self.features[state]=(x,power)
        return self.features[state]

    def configure(self,state):
        d=self.data
        i=self.states.index(state)
        d.x_cpu,d.power=self.inputs(state)
        d.x=d.x_cpu.to(d.device)
        d.targets['cos'][:,:,0]=torch.from_numpy(self.obs['q_h'][i]).to(d.device)
        for key in ('U0','U2'):
            w=self.obs[key.lower()][i].astype(np.float32)
            d.weights[key]=torch.from_numpy(np.stack((w,np.zeros_like(w)),axis=-1)).to(d.device)
        d.sets['formal']=d.prepare(d.fit_full)
        self.runner.fit=d.sets['formal']

    def coverage_summary(self):
        counts=[]
        for i,state in enumerate(self.states):
            for scope in ('original_train','validation','test'):
                ids=self.obs[scope]
                for tag in ('U0','U2'):
                    w=self.obs[tag.lower()][i,ids]
                    n=w.sum(axis=1)
                    counts.append(dict(state=state,split=scope,mask=tag,records=len(ids),ap_obs=int(w.sum()),
                                       coverage=float(w.mean()),records_ge_1_ap=int((n>=1).sum()),
                                       records_ge_2_ap=int((n>=2).sum()),mean_aps=float(n.mean()),
                                       zero_ap_records=int((n==0).sum())))
        write_csv(self.root/'direction_coverage.csv',counts)

    def aliases(self,state):
        i=self.states.index(state)
        fit=self.data.fit_full
        u0,u2=(self.obs[k][i,fit] for k in ('u0','u2'))
        alias={}
        if not u0.any():
            alias['D2-U0']='B1'
        if not u2.any():
            alias['D2-U2']='B1'
        elif np.array_equal(u0,u2):
            alias['D2-U2']='D2-U0'
        return alias

    def train_case(self,state,method,seeds,stage):
        archived=self.archived(state,method,seeds[0])
        if archived is not None:
            paths={s:self.archived(state,method,s) for s in seeds}
            label='S5D_Local' if state=='measured' and method in ('P2','D2-U0') else 'S6B2'
            for s,p in paths.items():
                checkpoint=read_json(p/'train_status.json')
                assert checkpoint['epoch1_triplets_sha256']==self.runner.cache[s].hash
                pred=read_npz(p/'prediction.npz')
                np.testing.assert_array_equal(pred['index'],self.data.test)
                np.testing.assert_array_equal(inference(self.data,load_model(self.data,p),self.data.test),pred['xy'])
            return paths,label
        paths={s:self.root/stage/state/method/f'seed{s}' for s in seeds}
        self.runner.train(self.treatments[method],paths)
        for s,p in paths.items():
            status=read_json(p/'train_status.json')
            assert status['epochs_completed']==100 and status['steps']==134 and not status['nonfinite']
            assert status['epoch1_triplets_sha256']==self.runner.cache[s].hash
            pred=p/'prediction.npz'
            if not pred.exists():
                xy=inference(self.data,load_model(self.data,p),self.data.test)
                save_predictions(pred,self.data.test,xy)
        return paths,'new_training'

    def pilot(self):
        seeds=self.cfg['pilot_seeds']
        pilot=[]
        truth=self.data.gt[self.data.test]
        for state in self.cfg['pilot_conditions']:
            self.configure(state)
            paths={}
            for method in self.cfg['methods']:
                paths[method],source=self.train_case(state,method,seeds,'pilot')
                for seed in seeds:
                    p=paths[method][seed]
                    y=read_npz(p/'prediction.npz')['xy']
                    e=np.linalg.norm(y-truth,axis=1)
                    pilot.append(dict(state=state,method=method,seed=seed,source=source,
                                      mde_m=float(e.mean()),p95_m=float(np.percentile(e,95))))
            for tag,ref in self.aliases(state).items():
                for seed in seeds:
                    left=read_npz(paths[tag][seed]/'prediction.npz')['xy']
                    right=read_npz(paths[ref][seed]/'prediction.npz')['xy']
                    np.testing.assert_array_equal(left,right)
                    assert all(float(row['h'])==0 for row in csv_rows(paths[tag][seed]/'loss.csv')) if ref=='B1' else True
        write_csv(self.root/'pilot_scores.csv',pilot)
        write_json(self.root/'pilot_complete.json',dict(seeds=seeds,conditions=self.cfg['pilot_conditions'],
                                                        finite_outputs=True,zero_loss_matches_b1_exactly=True,
                                                        pilot_not_used_to_select_parameters=True))
        print('Pilot complete: finite charts, exact zero-direction equivalence to B1',flush=True)

    def publish(self):
        write_json(self.root/'progress.json',dict(rows=self.records,complete=False))
        if self.health:
            write_csv(self.root/'training_direction_health.csv',self.health)

    def add_matched(self,state,method,paths,source):
        i=self.states.index(state)
        if method.startswith('D2'):
            tag=method.split('-')[1]
            fit=self.data.fit_full
            weights=self.obs[tag.lower()][i,fit].astype(np.float32)
            for seed,p in paths.items():
                l=csv_rows(p/'loss.csv')
                h=[float(x['h']) for x in l]
                assert all(np.isfinite(h))
                if not weights.any():
                    assert max(map(abs,h))==0
                sampled=batch_health(self.runner.cache[seed],weights,.1,state,method,seed)
                self.health.extend({**r,'q1_or_phase_mask':tag,'epochs_with_zero_direction':sum(v==0 for v in h),
                                    'max_epoch_direction_loss':max(h),'source':source} for r in sampled)
        for seed,p in paths.items():
            self.records.append(dict(protocol='matched',train=state,test=state,method=method,seed=seed,source=source,
                                     prediction=str((p/'prediction.npz').resolve())))
        self.model_paths[state,method]=paths
        self.sources[state,method]=source
        self.publish()

    def cross(self):
        train='measured'
        for state in self.states:
            self.data.x_cpu=self.inputs(state)[0]
            seeds=self.cfg['formal_seeds'] if state in self.cfg['main_conditions'] else self.cfg['independent_seeds']
            for method in self.cfg['methods']:
                for seed in seeds:
                    model_path=self.model_paths[train,method][seed]
                    if state=='measured':
                        pred=model_path/'prediction.npz'
                    else:
                        pred=self.root/'cross'/state/method/f'seed{seed}'/'prediction.npz'
                        if not pred.exists():
                            y=inference(self.data,load_model(self.data,model_path),self.data.test)
                            save_predictions(pred,self.data.test,y)
                    self.records.append(dict(protocol='cross',train=train,test=state,method=method,seed=seed,
                                             source=self.sources[train,method],prediction=str(pred.resolve())))
            self.publish()
            print(f'Measured-to-{state}: {len(seeds)} paired seeds evaluated per method',flush=True)

    def formal(self):
        for state in self.states:
            self.configure(state)
            seeds=self.cfg['formal_seeds'] if state in self.cfg['main_conditions'] else self.cfg['independent_seeds']
            for method in self.cfg['methods']:
                match=self.aliases(state).get(method)
                if match:
                    paths=self.model_paths[state,match]
                    label=f'equivalent_to_{match}'
                else:
                    paths,label=self.train_case(state,method,seeds,'formal')
                self.add_matched(state,method,paths,label)
                print(f'Matched {state}/{method}: {label}',flush=True)
            if state=='measured':
                self.cross()
        identifiers={(r['protocol'],r['train'],r['test'],r['method'],r['seed']) for r in self.records}
        assert len(identifiers)==len(self.records)==2*len(self.cfg['methods'])*(7*10+2*3)
        write_json(self.root/'progress.json',dict(rows=self.records,complete=True))
        write_json(self.root/'training_complete.json',dict(prediction_rows=len(self.records),identical_triplet_order=True,
                                                           test_used_for_selection=False,thresholds_locked=True))


def main():
    suite=Suite()
    suite.pilot()
    suite.formal()


if __name__=='__main__':
    main()
