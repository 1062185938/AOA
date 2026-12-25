"""Apply the S6-C metrics to final, unaligned S7-B1 predictions."""

from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
S6C = HERE.parent / 'S6C_snr_robustness'
sys.path.insert(0, str(S6C))
from evaluate_s6c import METRICS, calculate, init, read_json, write_json


def csv_rows(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def csv_write(path, entries):
    pending = path.with_suffix('.partial')
    with pending.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    pending.replace(path)


def key(row):
    return row['state'], row['method'], int(row['seed'])


def archive_result(row, history):
    values = history[row['state'], row['seed']]
    assert values['source'] == row['source'] and values['method'] == 'D2-U2'
    return dict(**{m: float(values[m]) if values[m] else None for m in METRICS},
                orientation=values['orientation'], collapsed=int(values['collapsed']),
                long_sd_m=float(values['long_sd_m']))


def summarize(root, rows, cfg):
    lookup = {key(r): r for r in rows}
    methods = list(dict.fromkeys(r['method'] for r in rows))
    assert len(lookup) == len(cfg['conditions'])*len(methods)*len(cfg['formal_seeds'])
    summaries, pairs = [], []
    for state in cfg['conditions']:
        seeds = cfg['formal_seeds']
        for method in methods:
            group = [lookup[state, method, s] for s in seeds]
            summary = dict(state=state, method=method, seeds=len(group))
            for m in METRICS:
                x = np.array([r[m] for r in group if r[m] is not None])
                summary[f'{m}_mean'] = x.mean() if len(x) else None
                summary[f'{m}_sd'] = x.std(ddof=1) if len(x) > 1 else None
                summary[f'{m}_n'] = len(x)
            mirrors = sum(r['orientation'] == 'reflected' for r in group)
            undefined = sum(r['orientation'] == 'undefined' for r in group)
            summary.update(mirrored=mirrors, mirror_rate=mirrors/len(group),
                           undefined_orientation=undefined, collapsed=sum(r['collapsed'] for r in group),
                           seeds_zero_direction=sum(r['epochs_zero_h'] == 100 for r in group))
            summaries.append(summary)
            for row in group:
                ref = lookup[state, 'D2-U2', row['seed']]
                pairs.append(dict(state=state, method=method, seed=row['seed'],
                                  delta_MDE=row['MDE']-ref['MDE'], delta_P95=row['P95']-ref['P95'],
                                  orientation=row['orientation'], baseline_orientation=ref['orientation']))
    csv_write(root/'per_seed_metrics.csv', rows)
    csv_write(root/'summary.csv', summaries)
    csv_write(root/'paired_deltas.csv', pairs)


def main():
    cfg = read_json(HERE / 'config.json')
    root = HERE / cfg['output']
    decision = read_json(root / 'pilot_decision.json')
    assert decision['expand'] and not decision['test_used']
    with np.load(root / 'split_indices.npz', allow_pickle=False) as d:
        ids = d['test']
    base = read_json(HERE.parent / 'S5B_joint_training' / 'config.json')
    truth = np.load(Path(base['data_dir']) / 'UE_pos.npy')[ids, :2].astype(np.float32)
    init(ids, truth)
    # All archived charts are re-inferred and checked by the training loop.
    history = {(r['train'], int(r['seed'])): r for r in csv_rows(S6C / 'run01/per_seed_metrics.csv')
               if r['protocol'] == 'matched' and r['method'] == 'D2-U2'}
    cache_dir = root / 'metric_cache'
    cache_dir.mkdir(exist_ok=True)
    scored = {}
    with ProcessPoolExecutor(max_workers=cfg['metric_workers']) as worker:
        while True:
            path = root / 'progress.json'
            manifest = read_json(path) if path.exists() else dict(rows=[], complete=False)
            new = []
            for row in manifest['rows']:
                state, method, seed = k = key(row)
                if k in scored:
                    continue
                saved = cache_dir / f'{state}_{method}_{seed}.json'
                if method == 'D2-U2':
                    scored[k] = archive_result(row, history)
                elif saved.exists():
                    scored[k] = read_json(saved)
                else:
                    new.append((row, saved))
            values = worker.map(calculate, [r['prediction'] for r, _ in new])
            for (row, saved), result in zip(new, values):
                write_json(saved, result)
                scored[key(row)] = result
            if new:
                print(f'{len(scored)} final seed-condition-method results scored', flush=True)
            if manifest['complete']:
                break
            log = HERE / 'formal.log'
            if log.exists() and 'Traceback' in log.read_text(errors='replace'):
                raise RuntimeError('Formal training stopped before publishing every final prediction.')
            if not new:
                time.sleep(5)
    rows = [{**r, **scored[key(r)]} for r in manifest['rows']]
    summarize(root, rows, cfg)
    write_json(root / 'evaluation_complete.json',
               dict(rows=len(rows), reused_s6c=sum(r['method']=='D2-U2' for r in rows),
                    evaluation='direct model coordinates', test_used_to_select=False))


if __name__=='__main__':
    main()
