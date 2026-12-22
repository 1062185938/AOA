"""Plot the frozen Local and Async P2/D2 test charts for all ten seeds."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

from train_async import BASE
from train_s5b import read_json, read_npz


def chart(ax, xy, rgb, ap, limits):
    ax.scatter(*xy.T, s=4, c=rgb, alpha=.79, linewidths=0)
    ax.scatter(*ap.T, s=21, marker='^', color='#273446', linewidths=.35, edgecolors='white', zorder=3)
    ax.set(xlim=limits[0], ylim=limits[1], aspect='equal')
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(5))
    ax.tick_params(labelsize=8, colors='#475569', length=2.5)
    ax.grid(alpha=.55, color='#e2e8f0', linewidth=.55)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color('#c8d2dc')
        spine.set_linewidth(.6)


def main():
    config = read_json(Path('config.json'))
    root = Path(config['output'])
    assert read_json(root/'verified.json')['new_training_runs'] == 60
    split = read_npz(root/'split_indices.npz')
    source = Path(read_json(BASE/'config.json')['data_dir'])
    truth = np.load(source/'UE_pos.npy')[:, :2]
    ap = np.load(source/'AP_pos.npy')[:, :2]
    rgb = (truth-truth.min(axis=0))/np.maximum(np.ptp(truth, axis=0), 1e-6)
    ids = split['test']
    rgb = np.column_stack((.15+.72*rgb, np.full(len(truth), .34)))[ids]
    seeds = config['seeds']
    states = ('local', 'async')
    methods = ('P2', 'D2')
    output = root/'figures'
    output.mkdir(exist_ok=True)
    with (root/'per_seed_scores.csv').open(newline='', encoding='utf-8') as stream:
        scores = {(r['state'], r['method'], int(r['seed'])): r for r in csv.DictReader(stream)}
    xy = {}
    for state in states:
        for method in methods:
            for seed in seeds:
                data = read_npz(root/state/'formal'/method/f'seed{seed}'/'test_base.npz')
                np.testing.assert_array_equal(data['stride5_index'], ids)
                np.testing.assert_allclose(data['true_xy'], truth[ids], atol=2e-6, rtol=1e-7)
                np.testing.assert_array_equal(data['predicted_xy'], data['raw_network_xy'])
                np.testing.assert_allclose(data['position_error_m'].mean(),
                                           float(scores[state, method, seed]['MDE']), rtol=1e-6)
                xy[state, method, seed] = data['predicted_xy']
    points = np.concatenate([truth[ids], ap, *xy.values()])
    assert len(xy) == 40 and np.isfinite(points).all()
    limits = list(zip(points.min(axis=0)-.55, points.max(axis=0)+.55))
    descriptions = {'local': 'Per-AP calibration, no injected offset',
                    'async': 'Per-AP calibration with independent phase and sample-timing offsets'}

    for state in states:
        for method in methods:
            fig, axes = plt.subplots(2, 5, figsize=(15.7, 8.5), sharex=True, sharey=True)
            fig.subplots_adjust(left=.063, right=.981, bottom=.096, top=.759, wspace=.17, hspace=.25)
            fig.text(.065, .94, f'{method}  /  {state.capitalize()}', fontsize=26, weight='bold', color='#17283a')
            fig.text(.066, .897, descriptions[state], fontsize=12, color='#394b5c')
            fig.text(.066, .862, 'stride5 test set  ·  3,336 records per seed  ·  raw absolute coordinates',
                     fontsize=10, color='#53677b')
            fig.text(.066, .827, 'Point colors follow the true UE position. Triangles mark APs.',
                     fontsize=10, color='#53677b')
            reference = fig.add_axes([.815, .823, .155, .136])
            chart(reference, truth[ids], rgb, ap, limits)
            reference.set_xticks([])
            reference.set_yticks([])
            reference.grid(False)
            reference.set_title('True test positions', fontsize=9, color='#394b5c', pad=4)
            for ax, seed in zip(axes.flat, seeds):
                key = state, method, seed
                chart(ax, xy[key], rgb, ap, limits)
                r = scores[key]
                mirrored = r['orientation'] == 'reflected'
                ax.set_title(f'Seed {seed}' + ('  ·  mirrored' if mirrored else ''),
                             fontsize=11, weight='bold', color='#9b3b24' if mirrored else '#17283a', pad=7)
                ax.text(.975, .96, f"MDE {float(r['MDE']):.2f} m\nP95 {float(r['P95']):.2f} m",
                        ha='right', va='top', transform=ax.transAxes, fontsize=8, color='#273446',
                        bbox=dict(facecolor='white', edgecolor='none', alpha=.86, pad=2.2))
            fig.supxlabel('x (m)', x=.52, y=.046, fontsize=11, color='#394b5c')
            fig.supylabel('y (m)', x=.028, y=.433, fontsize=11, color='#394b5c')
            target = output/f'seed_comparison_{method}_{state}.png'
            fig.savefig(target, dpi=180, facecolor='white')
            plt.close(fig)
            print(f'{target}: {len(seeds)} charts', flush=True)


if __name__ == '__main__':
    main()
