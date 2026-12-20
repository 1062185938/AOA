"""Validate the frozen protocol, matching triplets, test provenance and deliverables."""

import csv
from pathlib import Path
import re

import numpy as np

from train_s5b import Treatment,read_json,read_npz,write_json


def csv_file(p):
    with p.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def main():
    cfg=read_json('config.json')
    root=Path(cfg['output_dir'])
    plan=read_json(root/'selected_plan.json')
    split=read_npz(root/'split_indices.npz')
    seeds=plan['formal_seeds']
    assert len(seeds)==len(set(seeds))==10
    assert set(split['train']).isdisjoint(split['validation'])
    assert set(split['original_train']).isdisjoint(split['test'])
    np.testing.assert_array_equal(np.sort(np.r_[split['train'],split['validation']]),split['original_train'])
    np.testing.assert_array_equal(np.sort(np.r_[split['original_train'],split['test']]),split['stride5_index'])
    assert np.isin(split['validation_triplets'],split['validation']).all()
    keys={Treatment(**setting).key() for setting in plan['methods'].values()}
    assert read_json(root/'formal_complete.json')['unique_models']==len(keys)*10
    sampler={s:set() for s in seeds}
    used=set()
    for method,setting in plan['methods'].items():
        for seed in seeds:
            case=root/'formal'/Treatment(**setting).key()/f'seed{seed}'
            if case not in used:
                train=read_json(case/'train_status.json')
                sampler[seed].add(train['epoch1_triplets_sha256'])
                assert train['seed']==seed and train['steps']==134 and train['epochs_completed']==cfg['epochs']
                assert (case/'model.pth').stat().st_size>0
                assert len(csv_file(case/'loss.csv'))==cfg['epochs']
                assert len(csv_file(case/'gradients.csv'))>=3
                used.add(case)
            score='test_b2' if method=='B2' else 'test_base'
            expected=read_npz(case/f'{score}.npz')
            np.testing.assert_array_equal(expected['stride5_index'],split['test'])
            np.testing.assert_equal(expected['predicted_xy'].shape,(3336,2))
            if method=='B1':
                assert 'position_error_m' not in expected
            elif 'position_error_m' in expected:
                np.testing.assert_allclose(expected['position_error_m'],
                                           np.linalg.norm(expected['predicted_xy']-expected['true_xy'],axis=1),atol=1e-6)
            if method=='B2':
                source=read_npz(case/'prediction.npz')
                assert len(np.unique(source['b2_reference_indices']))==cfg['ref_count_b2']
                assert np.isin(source['b2_reference_indices'],split['original_train']).all()
            else:
                np.testing.assert_array_equal(expected['predicted_xy'],expected['raw_network_xy'])
    assert all(len(a)==1 for a in sampler.values())
    metrics=csv_file(root/'per_seed_scores.csv')
    assert {(m['method'],int(m['seed'])) for m in metrics}=={(m,s) for m in plan['methods'] for s in seeds}
    assert len(metrics)==len(plan['methods'])*len(seeds)
    scan=csv_file(root/'validation_scan.csv')
    for key,criterion in [('val_xy','val_mde_m'),('val_csi','csi_score')]:
        for method,picked in plan['choices'][key].items():
            choices=[r for r in scan if r['method']==method and r[criterion]!='']
            if method in ('D3','D5'):
                choices=[r for r in choices if float(r['lambda_h'])==picked['lambda_h']]
            best=min(choices,key=lambda r:(float(r[criterion]),float(r['lambda_h']),float(r['lambda_v']),r['key']))
            assert best['key']==picked['key']
    report=Path('S5B_REPORT.md')
    links=[Path(v) for v in re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8')) if '://' not in v]
    assert all(p.is_file() and p.stat().st_size>0 for p in links)
    figures=list((root/'figures').glob('*.png'))
    assert len(figures)>=10 and all(f.stat().st_size>1024 for f in figures)
    report_meta=dict(verified_models=len(used),test_metrics_rows=len(metrics),test_seeds=seeds,
                     same_training_triplet_hash_per_seed=True,validation_selection_replayed=True,
                     direct_xy_equality_except_B2=True, report_links=len(links), figures=len(figures))
    write_json(root/'verification.json',report_meta)
    print(report_meta,flush=True)


if __name__=='__main__':
    main()
