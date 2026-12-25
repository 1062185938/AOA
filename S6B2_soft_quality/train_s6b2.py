"""Train the validation-locked D2 quality arms using the existing packed runner."""

from dataclasses import replace
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import torch

BASE = Path('../S5B_joint_training').resolve()
sys.path.insert(0,str(BASE))
from train_s5b import Data, FeatureExtractor, Treatment, inference, load_model, read_json, read_npz, write_csv, write_json


def weighted_direction(weights, squared_residual, floor):
    total = weights.sum(dim=(1,2))
    active = (weights>0).sum(dim=(1,2)).to(weights.dtype)
    den = torch.maximum(total,floor*active)+1e-8
    return (weights*squared_residual).sum(dim=(1,2))/den


def check_scale(floor):
    item = torch.tensor([[[[1.],[4.],[9.]]]],requires_grad=True)
    binary = torch.tensor([[[[1.],[1.],[0.]]]])
    weighted_direction(binary,item,floor).backward()
    torch.testing.assert_close(item.grad, binary/2)
    item.grad = None
    zero = weighted_direction(torch.zeros_like(binary),item,floor)
    zero.backward()
    torch.testing.assert_close(zero,torch.zeros_like(zero))
    torch.testing.assert_close(item.grad,torch.zeros_like(item))
    item.grad = None
    low = binary*(floor/5)
    weighted_direction(low,item,floor).backward()
    torch.testing.assert_close(item.grad, binary/10)
    return dict(binary_matches_original=True, no_observations_loss_and_gradient_zero=True,
                all_low_confidence_fraction_of_normal_scale=.2)


def load_guarded_runner(path):
    source = (BASE/'packed_training.py').read_text()
    expected = 'axis_scores=(observation_weights*item).sum(dim=(1,2))/(observation_weights.sum(dim=(1,2))+1e-8)'
    assert source.count(expected)==1
    body = source.replace(expected,"axis_scores=weighted_direction(observation_weights,item,cfg['min_mean_active_batch_weight'])")
    path.write_text(body,encoding='utf-8')
    module=ModuleType('s6b2_packed')
    module.weighted_direction=weighted_direction
    exec(compile(body,str(path),'exec'),module.__dict__)
    return module.PackedFit


def configure_batch(data,h,q,weights):
    data.x_cpu=FeatureExtractor('abs').feature_extract(torch.from_numpy(h),4)
    assert torch.isfinite(data.x_cpu).all()
    data.x=data.x_cpu.to(data.device)
    target=torch.from_numpy(q).to(data.device)
    data.targets['cos'][:,:,0]=target
    for method,w in weights.items():
        data.weights[method]=torch.from_numpy(np.stack((w,np.zeros_like(w)),axis=-1)).to(data.device)
    data.sets['formal']=data.prepare(data.fit_full)


def batch_health(cache,weights,floor,state,method,seed):
    rows=[]
    for epoch,steps in ((1,slice(0,cache.steps)),(cache.epochs,slice(-cache.steps,None))):
        idx=cache.index[steps]
        mask=np.arange(idx.shape[1])[None,:]<cache.counts[steps,:1]
        values=weights[idx]*mask[...,None]
        total=values.sum(axis=(1,2),dtype=np.float64)
        count=(values>0).sum(axis=(1,2))
        attenuated=(total>0)&(total<floor*count)
        coefficients=np.divide(total,np.maximum(total,floor*count),out=np.zeros_like(total),
                               where=count>0)
        rows.append(dict(state=state,method=method,seed=seed,epoch=epoch,steps=cache.steps,
                         empty_batches=int((count==0).sum()),low_weight_batches=int(attenuated.sum()),
                         mean_direction_scale=float(coefficients.mean()),mean_weight_sum=float(total.mean())))
    return rows


def main():
    cfg=read_json('config.json')
    root=Path(cfg['output'])
    s6a=Path(cfg['source'])
    s5d=Path(read_json(s6a/'config.json')['s5d_dir'])
    order=read_json(root/'locked_quality_plan.json')
    assert order['selection_split']=='validation' and not order['test_used_for_selection']
    quality=read_npz(root/'quality_weights.npz')
    observations=read_npz(s6a/'run01/quality_observations.npz')
    source=read_json(BASE/'config.json')
    archive_plan=read_json(BASE/'run01/selected_plan.json')
    template=Treatment(**archive_plan['methods']['D2'])
    seeds=cfg['train_seeds']
    assert seeds==archive_plan['formal_seeds'] and (template.base,template.direction,template.lambda_h,template.lambda_v)==('B1','cos',5,0)
    for key in ('s5a_dir','legacy_dir','data_dir'):
        source[key]=str((BASE/source[key]).resolve())
    floor=cfg['min_mean_active_batch_weight']
    source['min_mean_active_batch_weight']=floor
    write_json(root/'loss_safeguard.json',check_scale(floor))
    data=Data(source,root)
    for key in ('file_number','raw_index','timestamp_s','stride5_index','original_train','train','validation','test'):
        np.testing.assert_array_equal(quality[key],read_npz(root/'split_indices.npz')[key])
        np.testing.assert_array_equal(quality[key],observations[key])
    np.testing.assert_array_equal(quality['conditions'],observations['conditions'])
    methods=order['training_methods']
    runner=load_guarded_runner(root/'packed_s6b2_snapshot.py')(data,'formal',seeds)
    all_states=order['training_states']
    names=quality['methods'].tolist()
    weights=quality['weights']
    resolved={}
    health=[]
    archived_predictions_checked=0
    for state in all_states:
        ci=list(quality['conditions']).index(state)
        q=observations['ap_q_h'][ci]
        w={m:weights[names.index(m),ci] for m in methods}
        np.testing.assert_array_equal(w['U0'],observations['ap_q1'][ci])
        h_path=s5d/'run01/local/H.npy' if state=='measured' else root/f'{state}_local_H.npy'
        h=np.load(h_path)
        assert h.shape==(16681,32,13) and h.dtype==np.complex64
        configure_batch(data,h,q,w)
        runner.fit=data.sets['formal']
        resolved[state]={}
        for method in methods:
            treatment=replace(template,quality=method)
            paths={seed:root/'formal'/state/method/f'seed{seed}' for seed in seeds}
            archive={seed:s5d/'run01/local/formal/D2'/f'seed{seed}' for seed in seeds}
            fit_indices=data.fit_full
            for seed in seeds:
                lock=read_json(archive[seed]/'train_status.json')
                cache=runner.cache[seed]
                assert cache.hash==lock['epoch1_triplets_sha256'] and cache.steps==lock['steps']==134
                health.extend(batch_health(cache,w[method][fit_indices],floor,state,method,seed))
            case_archive = state=='measured' and method=='U0'
            if case_archive:
                paths=archive
                for seed,path in paths.items():
                    saved=read_npz(path/'prediction.npz')
                    np.testing.assert_array_equal(saved['index'],data.test)
                    replay=inference(data,load_model(data,path),data.test)
                    np.testing.assert_array_equal(replay,saved['xy'])
                    archived_predictions_checked+=1
            else:
                runner.train(treatment,paths)
                for seed,path in paths.items():
                    status=read_json(path/'train_status.json')
                    assert status['seed']==seed and status['epochs_completed']==100 and not status['nonfinite']
                    if not (path/'prediction.npz').exists():
                        xy=inference(data,load_model(data,path),data.test)
                        assert np.isfinite(xy).all()
                        np.savez_compressed(path/'prediction.npz',xy=xy,index=data.test)
            resolved[state][method]={str(s):str(p) for s,p in paths.items()}
            print(f'{state}/{method}: 10 seed predictions saved or verified',flush=True)
    write_csv(root/'batch_quality_diagnostics.csv',health)
    write_json(root/'training_complete.json',dict(paths=resolved,seeds=seeds,archived_predictions_checked=archived_predictions_checked,
                                                   models_trained=len(all_states)*len(methods)*len(seeds)-len(seeds),
                                                   match_archived_triplets=True,training_uses_ue_labels=False))


if __name__=='__main__':
    main()
