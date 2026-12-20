"""Run the four fixed bilateration weights on the original S5-B validation holdout."""

from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


CFG=json.loads(Path('config.json').read_text(encoding='utf-8'))
BASE=Path(CFG['s5b']).resolve()
sys.path.insert(0,str(BASE))
from packed_training import PackedFit
from train_s5b import Data,Treatment,inference,load_model,read_json,read_npz,write_csv,write_json


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def csv_rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def metrics(data, xy, method, seed, weight):
    err=np.linalg.norm(xy-data.gt[data.val],axis=1).astype(np.float64)
    assert np.isfinite(err).all()
    return dict(method=method,seed=seed,lambda_b=weight,records=len(err),MDE=float(err.mean()),
                RMSE=float(np.sqrt(np.mean(err**2))),median_m=float(np.median(err)),P95=float(np.percentile(err,95)))


def main():
    baseline=read_json(BASE/'config.json')
    policy=read_json(BASE/'run01/selected_plan.json')
    old=read_json(Path(CFG['s5c'])/'run01/locked_design.json')
    manifest=read_json(Path(CFG['audit_manifest']))
    for key,item in manifest['s5b_sources'].items():
        assert sha(BASE/key)==item['sha256']
    for key,item in manifest['data_files'].items():
        assert sha(Path(baseline['data_dir'])/key)==item['sha256']
    for file,digest in old['source_sha256'].items():
        assert sha(BASE/file)==digest,file
    assert sha(Path(baseline['s5a_dir'])/'run01/observations.npz')==old['direction_observations_sha256']
    assert old['groups']['D7']==[1,0]
    base=Treatment(**policy['methods']['D2'])
    assert (base.base,base.direction,base.quality,base.lambda_h,base.lambda_v)==('B1','cos','Q1',5,0)
    seeds=CFG['seeds'];weights=CFG['weights']
    assert seeds==[10,11,12] and list(weights.values())==[.01,.05,.1,.3]
    root=Path(CFG['out'])
    data=Data(deepcopy(baseline),root)
    saved=read_npz(BASE/'run01/split_indices.npz')
    np.testing.assert_array_equal(saved['train'],data.fit_scan)
    np.testing.assert_array_equal(saved['validation'],data.val)
    assert not np.intersect1d(data.fit_scan,data.val).size
    assert not np.intersect1d(data.test,data.val).size
    assert len(data.val)==2669 and len(data.fit_scan)==10676
    np.testing.assert_array_equal(data.weights_np['Q1'][:,:,0].astype(bool),data.obs['h_pass'])
    write_json(root/'locked_design.json',dict(source_config=baseline,direction=policy['methods']['D2'],
               balance={'lambda_t':1,'lambda_box':0,'lambda_h':5,'lambda_v':0},lambda_b=weights,seeds=seeds,
               train_n=len(data.fit_scan),validation_n=len(data.val),planned_new_runs=12,
               validation_sha256=hashlib.sha256(data.val.tobytes()).hexdigest(),
               base_direction_data_sha256=old['direction_observations_sha256'],
               packed_shape='one seed per run, matching the S5-B validation backend',
               evaluation_split='validation',baseline_D2_seed10='archived validation',baseline_D7='no matching validation archive'))
    trainer=PackedFit(data,'scan',seeds)
    assert all(v.steps==107 for v in trainer.cache.values())
    archived=BASE/'run01/validation_runs_packed'/base.key()
    ref=read_json(archived/'train_status.json')
    assert (ref['seed'],ref['stage'],ref['steps'],ref['epochs_completed'])==(10,'scan',107,100)
    assert trainer.cache[10].hash==ref['epoch1_triplets_sha256']
    np.testing.assert_array_equal(trainer.cache[10].refs,ref['b2_reference_indices'])
    obs=read_npz(archived/'validation_prediction.npz')
    np.testing.assert_array_equal(obs['index'],data.val)
    np.testing.assert_array_equal(obs['xy'],inference(data,load_model(data,archived),data.val))
    ref_row=metrics(data,obs['xy'],'D2',10,0)
    np.testing.assert_allclose(ref_row['MDE'],read_json(archived/'validation.json')['val_mde_m'],atol=1e-7,rtol=1e-7)
    result=[ref_row];loss_checks=[];curves=[]
    print('Matched archived D2 seed 10 validation predictions and triplet hash.',flush=True)
    treatment=Treatment('P2','cos','Q1',5,0)
    for method,weight in weights.items():
        data.cfg['p2'].update(lambda_b=weight,lambda_box=0)
        for seed in seeds:
            path=root/'formal'/method/f'seed{seed}'
            status=trainer.train(treatment,{seed:path})[seed]
            assert status['epochs_completed']==100 and status['steps']==107 and not status['nonfinite']
            assert status['epoch1_triplets_sha256']==trainer.cache[seed].hash
            log=csv_rows(path/'loss.csv')
            assert len(log)==100
            l=np.array([[float(x[k]) for k in ('total','triplet','bilateration','h')] for x in log])
            residual=l[:,0]-(l[:,1]+weight*l[:,2]+5*l[:,3])
            np.testing.assert_allclose(residual,0,atol=1e-6)
            loss_checks.append(dict(method=method,seed=seed,lambda_b=weight,steps=107,
                                    epochs=100,objective_max_abs_residual=float(np.abs(residual).max()),
                                    first_epoch_triplet_hash=status['epoch1_triplets_sha256']))
            xy=inference(data,load_model(data,path),data.val)
            np.savez_compressed(path/'validation_prediction.npz',index=data.val,xy=xy)
            result.append(metrics(data,xy,method,seed,weight))
            curves.extend(dict(method=method,seed=seed,lambda_b=weight,**x) for x in log)
            write_csv(root/'validation_by_seed.csv',result)
    write_csv(root/'loss_checks.csv',loss_checks)
    write_csv(root/'training_loss.csv',curves)
    assert len(result)==13 and len(loss_checks)==12
    write_json(root/'verified.json',dict(new_runs=12,reused_validation_references=1,validation_rows=len(result),
                                        exact_D2_seed10_replay=True,test_predictions_generated=0))


if __name__=='__main__':
    main()
