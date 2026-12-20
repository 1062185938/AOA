"""Execute the saved historical entry point with observation-only hooks."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import torch

HIST = Path('../../ChannelCharting_RealWorld/results/p1p2-stride5-20261209-172746-GVwjcV')
AUDIT = Path('../P2_baseline_audit/run01')
DATA = Path('/mnt/sda2/mydata/ChannelCharting_RealWorld_processed/rev2-sto-corrected/stride5')
OUT = Path('run01')
TERMS = ('triplet', 'bilateration', 'box')


def json_read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def init_hash(params):
    h = hashlib.sha256()
    for name, value in params:
        h.update(name.encode() + b'\0')
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def csv_write(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify_inputs():
    m = json_read(AUDIT/'input_manifest.json')
    for name, info in m['data_files'].items():
        assert digest(DATA/name) == info['sha256'], name
    for name, info in m['original_utils'].items():
        assert digest(HIST/'source/utils'/name) == info['sha256'], name
        assert digest(Path('../S5B_joint_training/legacy/utils')/name) == info['sha256'], name
    assert digest(HIST/'source/main_p2.py') == m['historical_files']['main']['sha256']


def run(seed):
    dest = OUT/f'legacy_seed{seed}'
    dest.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str((HIST/'source').resolve()))
    from utils import nn_models as nn

    original = {k: getattr(nn,k) for k in ('get_triplet_batch','triplet_pass','triplet_margin_loss','bb_loss')}
    base_train = nn.TripletModel.train
    checksums = [hashlib.sha256() for _ in range(100)]
    state = dict(batch=0, active=False, values=None)
    observed, rates, counts = [], [], []
    stats = dict(seed=seed)

    def sampler(*args, **kwargs):
        t = original['get_triplet_batch'](*args, **kwargs)
        checksums[state['batch']//134].update(t.tobytes())
        return t

    def triplet(*args, **kwargs):
        state['active'] = False
        result = original['triplet_pass'](*args, **kwargs)
        loss = result[-1].detach().clone()  # Original code adds the other terms in place.
        state['values'] = [loss, torch.zeros_like(loss), torch.zeros_like(loss)]
        state['counts'] = [len(result[2]),0,0]
        state['active'] = True
        return result

    def observed_term(name, column):
        def forward(*args, **kwargs):
            value = original[name](*args, **kwargs)
            if state['active']:
                state['values'][column] = value.detach()
                state['counts'][column] = len(args[0])
            return value
        return forward

    def observe_train(model, *args, **kwargs):
        stats['initial_sha256'] = init_hash(model.network.named_parameters())
        params = tuple(model.network.parameters())
        def before(optim, args, kwargs):
            if state['batch'] % 134 == 0:
                rates.append(optim.param_groups[0]['lr'])
            if state['batch'] == 0:
                state['first_params'] = [p.detach().clone() for p in params]
                stats['first_total_grad_l2'] = float(torch.stack([p.grad.detach().square().sum() for p in params]).sum().sqrt())
        def after(optim, args, kwargs):
            observed.append(torch.stack(state['values']))
            counts.append(state['counts'])
            if state['batch'] == 0:
                stats['first_adam_update_l2'] = float(torch.stack([(p.detach()-v).square().sum() for p,v in zip(params,state.pop('first_params'))]).sum().sqrt())
                stats['first_batch_components'] = dict(zip(TERMS, observed[0].tolist()))
            state['active'] = False
            state['batch'] += 1
        handles = [model.optimizer.register_step_pre_hook(before), model.optimizer.register_step_post_hook(after)]
        try:
            result = base_train(model,*args,**kwargs)
        finally:
            for handle in handles:
                handle.remove()
        assert state['batch'] == 13400 and len(result) == len(rates) == 100
        values = torch.stack(observed).cpu().numpy().reshape(100,134,3).mean(axis=1)
        np.testing.assert_allclose(values.sum(axis=1),result,rtol=2e-6,atol=1e-7)
        csv_write(dest/'loss.csv',[dict(epoch=i+1,steps=134,lr=rates[i],total=float(result[i]),
                                          **dict(zip(TERMS,map(float,values[i])))) for i in range(100)])
        csv_write(dest/'batch_counts.csv',[dict(step=i+1,unique_records=u,ap_pairs=b,boxes=c) for i,(u,b,c) in enumerate(counts)])
        stats['epoch_triplet_sha256'] = [h.hexdigest() for h in checksums]
        return result

    nn.TripletModel.train = observe_train
    nn.get_triplet_batch = sampler
    nn.triplet_pass = triplet
    nn.triplet_margin_loss = observed_term('triplet_margin_loss',1)
    nn.bb_loss = observed_term('bb_loss',2)
    entry = HIST/'source/main_p2.py'
    sys.argv = [str(entry),'--data-dir',str(DATA),'--output-dir',str(dest),'--run-id',f'p2-seed{seed}',
                '--seed',str(seed),'--skip-train-eval']
    runpy.run_path(str(entry),run_name='__main__')
    saved, = (dest/'evaluation').glob('*/test_chart.npz')
    with np.load(saved) as new, np.load(AUDIT/'historical_seed10/test_chart.npz') as old:
        np.testing.assert_array_equal(new['sample_indices'],old['sample_indices'])
        np.testing.assert_array_equal(new['ground_truth'],old['ground_truth'])
        assert np.isfinite(new['coordinates']).all()
        if seed == 10:
            stats['historical_prediction_max_abs_delta_m'] = float(np.abs(new['coordinates']-old['coordinates']).max())
            stats['historical_loss_max_abs_delta'] = float(np.abs(new['loss']-old['loss']).max())
    json_write(dest/'trace.json',stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('seed', type=int, choices=[10,11,12])
    args = parser.parse_args()
    verify_inputs()
    run(args.seed)
