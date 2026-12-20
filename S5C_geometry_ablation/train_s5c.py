"""Run the three locked S5-C ablations using the original S5-B optimizer and forward pass."""

from copy import deepcopy
import hashlib
from itertools import combinations
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import torch

BASE = Path('../S5B_joint_training').resolve()
sys.path.insert(0,str(BASE))
from train_s5b import Data,Treatment,inference,load_model,read_json,read_npz,write_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observed_cosines(grads):
    """Cosines of per-seed parameter gradients, without touching the optimizer."""
    result={}
    for a,b in combinations(('triplet','bilateration','box','h'),2):
        x,y=grads[a],grads[b]
        dot=(x*y).sum(dim=-1)
        denom=x.norm(dim=-1)*y.norm(dim=-1)
        result[f'cos_{a}_{b}']=torch.where(denom>0,(dot/denom).clamp(-1,1),float('nan')).cpu().numpy()
    return result


def observed_backend(source):
    # Add read-only diagnostics to the seven existing gradient snapshots, outside graph replay.
    code=source.read_text()
    changes={
        '                    magnitudes=[]\n':
        '                    magnitudes=[]\n                    observed=[]\n',
        '                            norm=torch.stack':
        '                            observed.append(torch.cat([v.detach().reshape(len(seeds),-1) for v in grad],dim=1))\n                            norm=torch.stack',
        '                            norm=torch.zeros(len(seeds),device=device)\n':
        '                            norm=torch.zeros(len(seeds),device=device)\n                            observed.append(None)\n',
        '                    for i in range(len(seeds)):\n':
        '                    cosines=observed_cosines(dict(zip(LOG_TERMS,observed)))\n                    for i in range(len(seeds)):\n',
        "**{f'grad_{k}':v[i] for k,v in zip(LOG_TERMS,magnitudes)}))":
        "**{f'grad_{k}':v[i] for k,v in zip(LOG_TERMS,magnitudes)},\n"
        "                                                 **{k:v[i] for k,v in cosines.items()}))",
    }
    for old,new in changes.items():
        assert code.count(old)==1,old
        code=code.replace(old,new,1)
    module=ModuleType('packed_s5c_observed')
    module.observed_cosines=observed_cosines
    exec(compile(code,str(source),'exec'),module.__dict__)
    return module.PackedFit


def path_for(plan,method,seed):
    return BASE/'run01/formal'/Treatment(**plan['methods'][method]).key()/f'seed{seed}'


def main():
    local=read_json(Path('config.json'))
    root=Path(local['output'])
    baseline=read_json(BASE/'config.json')
    plan=read_json(BASE/'run01/selected_plan.json')
    audit=read_json(Path(local['audit_manifest']))
    for name,item in audit['s5b_sources'].items():
        assert sha(BASE/name)==item['sha256'],name
    for name,item in audit['data_files'].items():
        assert sha(Path(baseline['data_dir'])/name)==item['sha256'],name
    for name,item in audit['s5b_legacy_utils'].items():
        assert sha(BASE/'legacy/utils'/name)==item['sha256'],name
    direction=Treatment(**plan['methods']['D2'])
    assert (direction.base,direction.direction,direction.quality,direction.lambda_h,direction.lambda_v)==('B1','cos','Q1',5,0)
    assert local['paired_seeds']==plan['formal_seeds']==baseline['formal_seeds']==list(range(10,20))
    assert local['groups']=={'D7':[1,0],'D8':[0,1],'D9':[1,1]}
    assert [baseline[k] for k in ('epochs','batch_size','tc_s','triplet_margin')]==[100,100,5,.5]
    assert baseline['p2']==dict(lambda_b=1,lambda_box=1,power_min_db=15,margin_db=3,bilateration_margin=.5)
    data=Data(deepcopy(baseline),root)
    old_split=read_npz(BASE/'run01/split_indices.npz')
    new_split=read_npz(root/'split_indices.npz')
    for key,value in old_split.items():
        np.testing.assert_array_equal(value,new_split[key])
    np.testing.assert_array_equal(data.weights_np['Q1'][:,:,0].astype(bool),data.obs['h_pass'])
    np.testing.assert_array_equal(data.sets['formal'].q['cos'][:,:,0].cpu().numpy(),data.obs['q_h'][data.fit_full])
    write_json(root/'locked_design.json',
               dict(s5b_config=baseline,d2=plan['methods']['D2'],groups=local['groups'],seeds=local['paired_seeds'],
                    train_n=len(data.fit_full),test_n=len(data.test),split_arrays_exact=True,
                    optimizer_backend='S5B PackedFit, cosine logs attached outside graph',test_used_for_weight_selection=False,
                    source_sha256={n:sha(BASE/n) for n in ('packed_training.py','train_s5b.py','direction.py','config.json')},
                    direction_observations_sha256=sha(Path(baseline['s5a_dir'])/'run01/observations.npz')))
    seeds=local['paired_seeds']
    trainer=observed_backend(BASE/'packed_training.py')(data,'formal',seeds)
    for seed in seeds:
        r=trainer.cache[seed]
        for method in ('D2','P2'):
            old=read_json(path_for(plan,method,seed)/'train_status.json')
            assert r.hash==old['epoch1_triplets_sha256'] and r.steps==old['steps']==134
            np.testing.assert_array_equal(r.refs,old['b2_reference_indices'])
    print('Preflight: all 10 seeds match D2/P2 archived sampler hashes and NumPy endpoints',flush=True)
    treatment=Treatment('P2',direction.direction,direction.quality,direction.lambda_h,direction.lambda_v)
    for label,(b,box) in local['groups'].items():
        data.cfg['p2'].update(lambda_b=b,lambda_box=box)
        paths={s:root/'formal'/label/f'seed{s}' for s in seeds}
        trainer.train(treatment,paths)
        for path in paths.values():
            if not (path/'prediction.npz').exists():
                xy=inference(data,load_model(data,path),data.test)
                np.savez_compressed(path/'prediction.partial.npz',xy=xy,index=data.test)
                (path/'prediction.partial.npz').replace(path/'prediction.npz')
        print(f'{label}: all ten checkpoints and raw predictions saved',flush=True)
    write_json(root/'training_complete.json',dict(models=len(seeds)*len(local['groups']),groups=list(local['groups']),seeds=seeds))


if __name__=='__main__':
    main()
