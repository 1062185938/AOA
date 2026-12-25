"""S7-B3. Change only the elementwise horizontal penalty in the archived trainer."""
from pathlib import Path
import sys, hashlib
from dataclasses import replace
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
B2=HERE.parent/'S7B2_snr_blind_direction_screening'
sys.path.insert(0,str(B2))
from prepare_s7b2 import BASE,S6C,S7B1,KEYS,csv_write,read_json,read_npz,write_json
from train_s7b2 import Data,Experiment,Treatment,csv_rows,load_model,inference,save_predictions
from packed_training import PackedFit

ROOT=HERE/'run01'
CFG=read_json(HERE/'config.json')
SEEDS=CFG['seeds']
STATES=CFG['conditions']
MASKS=CFG['screens']
OLD=B2/'run01'
LOSSES=['MSE','Huber','Cauchy']


def penalty(e,kind,scale):
    if kind=='Huber':
        return e.square()-torch.relu(e.abs()-scale).square()
    if kind=='Cauchy':
        return scale**2*torch.log1p(e.square()/scale**2)
    assert kind=='MSE'
    return e.square()


def trainer():
    src=(BASE/'packed_training.py').read_text()
    original='item=(pred-target[xi]).square()'
    assert src.count(original)==1
    src=src.replace(original,'item=penalty(pred-target[xi],self.penalty_name,self.scale)')
    path=ROOT/'packed_snapshot.py'
    path.write_text(src)
    ns={'penalty':penalty}
    exec(compile(src,str(path),'exec'),ns)
    return ns['PackedFit']


class Trial(Experiment):
    def __init__(self):
        self.root=ROOT
        ROOT.mkdir(exist_ok=True)
        self.states=STATES
        cfg=read_json(BASE/'config.json')
        for k in ('legacy_dir','s5a_dir','data_dir'):
            cfg[k]=str((BASE/cfg[k]).resolve())
        self.data=Data(cfg,ROOT)
        self.template=Treatment(**read_json(BASE/'run01/selected_plan.json')['methods']['D2'])
        t=self.template
        assert (t.base,t.direction,t.lambda_h,t.lambda_v)==('B1','cos',5,0)
        self.split=read_npz(ROOT/'split_indices.npz')
        self.masks={}
        self.feature_paths={}
        self.history={}
        self.names=MASKS
        self.obs={'q_h':[]}
        h_paths=read_json(S6C/'preparation.json')['feature_paths']
        for state in STATES:
            r=OLD/'homogeneous' if state in ('measured','snr0') else OLD
            o=read_npz(r/'inputs/direction_observations.npz')
            masks=read_npz(r/'masks.npz')
            plan=read_json(r/'selection.json')
            assert not plan['test_used']
            for k in KEYS:
                np.testing.assert_array_equal(o[k],self.split[k])
            i=list(masks['states']).index(state)
            self.feature_paths[state]=h_paths[state] if r!=OLD else r/'inputs'/f'{state}_H.npy'
            self.obs['q_h'].append(o['q_h'][i])
            self.masks[state]={}
            for method in MASKS:
                candidate=plan['formal'][method]
                self.masks[state][method]=masks['masks'][i,list(masks['candidates']).index(candidate)]
                for stage,table in [('scan','pilot_validation'),('formal','per_seed_metrics')]:
                    for row in csv_rows(r/f'{table}.csv'):
                        if row['state']==state and row['candidate']==candidate and int(row['seed']) in SEEDS:
                            self.history[stage,state,method,int(row['seed'])]=row
        assert len(self.history)==48
        self.obs['q_h']=np.stack(self.obs['q_h'])
        self.packed=trainer()
        self.protocol=read_json(S7B1/'formal_protocol.json')
        assert hashlib.sha256((BASE/'packed_training.py').read_bytes()).hexdigest()==self.protocol['trainer_sha256']

    def run_stage(self,stage,grid):
        self.configure(STATES[0],stage)
        runner=self.packed(self.data,stage,SEEDS)
        ids=self.split['validation' if stage=='scan' else 'test']
        if stage=='formal':
            assert all(runner.cache[s].hash==self.protocol['baseline_triplet_digests'][str(s)] for s in SEEDS)
        results=[]
        for state in STATES:
            self.configure(state,stage)
            runner.fit=self.data.sets[stage]
            for screen in MASKS:
                mask=self.masks[state][screen]
                digest=hashlib.sha256(mask[runner.fit.index].tobytes()).hexdigest()
                for kind,c in grid:
                    runner.penalty_name=kind
                    runner.scale=c
                    if kind=='MSE':
                        paths={}
                        for seed in SEEDS:
                            archive=self.history[stage,state,screen,seed]
                            assert archive['mask_sha256']==digest
                            paths[seed]=Path(archive['prediction']).parent
                    else:
                        paths={s:ROOT/stage/state/screen/f'{kind}_{c}'/f'seed{s}' for s in SEEDS}
                        runner.train(replace(self.template,quality=screen),paths)
                    for seed,p in paths.items():
                        status=read_json(p/'train_status.json')
                        assert status['epochs_completed']==100 and not status['nonfinite']
                        assert status['steps']==runner.cache[seed].steps
                        assert status['epoch1_triplets_sha256']==runner.cache[seed].hash
                        assert status['lambda_h']==5 and status['direction']=='cos'
                        xy=inference(self.data,load_model(self.data,p),ids)
                        pred=p/'prediction.npz'
                        if kind=='MSE':
                            archived=read_npz(pred)
                            np.testing.assert_array_equal(archived['index'],ids)
                            np.testing.assert_array_equal(archived['xy'],xy)
                        else:
                            save_predictions(pred,ids,xy)
                        losses=np.array([[float(r[k]) for k in ('total','h')] for r in csv_rows(p/'loss.csv')])
                        assert losses.shape==(100,2) and np.isfinite(losses).all()
                        row=dict(state=state,screen=screen,kind=kind,scale=c,seed=seed,mask_sha256=digest,
                                 triplets=runner.cache[seed].hash,prediction=str(pred),last_h=float(losses[-1,1]),
                                 zero_epochs=int((losses[:,1]==0).sum()))
                        if stage=='scan':
                            err=np.linalg.norm(xy-self.data.gt[ids],axis=1)
                            row.update(MDE=float(err.mean()),P95=float(np.percentile(err,95)))
                        results.append(row)
                    csv_write(ROOT/f'{stage}_manifest.csv',results)
                    print(stage,state,screen,kind,c,len(results),flush=True)
        return results

    def fit_all(self):
        if not (ROOT/'locked.json').exists():
            grid=[('MSE',0)]+[(k,c) for k in LOSSES[1:] for c in CFG['scales']]
            runs=self.run_stage('scan',grid)
            summary=[]
            for kind,c in grid:
                t=[r for r in runs if r['kind']==kind and r['scale']==c]
                assert len(t)==24
                summary.append(dict(kind=kind,scale=c,MDE=float(np.mean([r['MDE'] for r in t])),
                                    P95=float(np.mean([r['P95'] for r in t]))))
            locked={k:min((r for r in summary if r['kind']==k),key=lambda r:(r['MDE'],r['P95']))['scale'] for k in LOSSES}
            csv_write(ROOT/'validation_summary.csv',summary)
            write_json(ROOT/'locked.json',dict(scales=locked,criterion='equal-weight validation MDE, tie P95',test_used=False))
            print('Locked',locked,flush=True)
        design=read_json(ROOT/'locked.json')
        assert not design['test_used']
        rows=self.run_stage('formal',list(design['scales'].items()))
        assert len(rows)==72
        write_json(ROOT/'training_complete.json',dict(rows=len(rows),reused_mse=24,epochs=100,seeds=SEEDS))


if __name__=='__main__':
    Trial().fit_all()
