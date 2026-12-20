import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

run, data = map(Path, sys.argv[1:])
source = run / 'source'
original = (source / 'baseline_main.py').read_text()
seed = 10
epochs = 100
environ = os.environ | {
    'MPLBACKEND': 'Agg',
    'OPENBLAS_NUM_THREADS': '2',
    'OMP_NUM_THREADS': '2',
    'MKL_NUM_THREADS': '2',
    'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
}
reference = {
    'P1': {'TW': 0.842, 'CT': 0.852, 'KS': 0.441, 'RD': 0.961, 'mean_m': 2.83, 'p95_m': 6.28},
    'P2': {'TW': 0.972, 'CT': 0.980, 'KS': 0.192, 'RD': 0.799, 'mean_m': 1.33, 'p95_m': 3.05},
}
records = {}
expected_indices = np.random.RandomState(10).choice(16681, 3336, replace=False)

for method, triplet_on_epoch in (('P1', epochs), ('P2', 0)):
    label = method.lower()
    config = {'lambda_b': 1, 'lambda_box': 1, 'epoch_Lt_on': triplet_on_epoch}
    variant = original
    for key, value in config.items():
        variant, count = re.subn(rf'^{key}[ \t]*=[^\n]*$', f'{key} = {value}', variant, flags=re.M)
        if count != 1:
            raise RuntimeError(f'Expected one assignment for {key}, found {count}')
    main = source / f'main_{label}.py'
    main.write_text(variant)
    output = run / label
    output.mkdir()
    cmd = [
        sys.executable, '-B', '-u', str(main),
        '--data-dir', str(data), '--output-dir', str(output),
        '--run-id', f'{label}-stride5-seed{seed}', '--seed', str(seed), '--skip-train-eval',
    ]
    print(f'{datetime.now().isoformat(timespec="seconds")} {method} started', flush=True)
    with (output / 'train.log').open('w') as log:
        subprocess.run(cmd, env=environ, stdout=log, stderr=subprocess.STDOUT, check=True)

    (metrics_path,) = (output / 'evaluation').glob('*/metrics.json')
    metrics = json.loads(metrics_path.read_text())
    assert metrics['lambda_b'] == metrics['lambda_box'] == 1 and not metrics['affine_aligned']
    assert (metrics['total_samples'], metrics['train_samples'], metrics['test_samples']) == (16681, 13345, 3336)
    assert (metrics['seed'], metrics['split_seed'], metrics['epochs'], metrics['batch_size']) == (seed, 10, epochs, 100)
    assert metrics['learning_type'] == 'Triplet' and metrics['device'] == 'cuda:0'
    assert Path(metrics['data_dir']).resolve() == data.resolve()
    assert metrics['metrics'].keys() == {'TW', 'CT', 'KS', 'RD'}
    assert all(np.isfinite(value) and 0 <= value <= 1 for value in metrics['metrics'].values())

    with np.load(metrics_path.with_name('test_chart.npz')) as arrays:
        predicted, actual = arrays['coordinates'], arrays['ground_truth']
        assert predicted.shape == actual.shape == (3336, 2)
        assert np.isfinite(predicted).all() and np.ptp(predicted, axis=0).min() > 0
        assert np.array_equal(arrays['sample_indices'], expected_indices)
        assert arrays['loss'].shape == (epochs,) and np.isfinite(arrays['loss']).all()
        assert np.isclose(arrays['loss'][-1], metrics['final_train_loss'])
        error = np.linalg.norm(predicted - actual, axis=1)

    assert metrics_path.with_name('test_chart.png').stat().st_size > 0
    assert next((output / 'network_params').glob('*.pth')).stat().st_size > 0
    assert next((output / 'training_testing_params').glob('*.pckl')).stat().st_size > 0
    record = {
        **metrics, **config,
        'metrics': {
            **metrics['metrics'],
            'mean_m': float(np.mean(error)), 'median_m': float(np.median(error)),
            'p95_m': float(np.percentile(error, 95)), 'max_m': float(np.max(error)),
        },
        'paper_table_iv': reference[method],
        'evaluation_dir': str(metrics_path.parent),
    }
    (output / 'verified_metrics.json').write_text(json.dumps(record, indent=2) + '\n')
    records[method] = record
    print(f'{datetime.now().isoformat(timespec="seconds")} {method} verified {record["metrics"]}', flush=True)

(run / 'comparison.json').write_text(json.dumps(records, indent=2) + '\n')
