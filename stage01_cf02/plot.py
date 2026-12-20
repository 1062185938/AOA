"""Make the cf02 phase, angle and spatial error figures from saved CSV rows."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


METHODS = {
    'raw_cfr': 'Uncalibrated CFR',
    'reftx_cfr': 'REFTX-calibrated CFR',
    'reftx_peak_tap': 'REFTX + dominant CIR tap',
}


def column(rows, key):
    return np.array([float(row[key]) for row in rows])


def compare(out, data, names, methods, limit, reference, estimate, filename, title):
    fig, axes = plt.subplots(len(methods), len(names), figsize=(13, 3.15 * len(methods)),
                             sharex=True, sharey=True, layout='constrained', squeeze=False)
    for i, method in enumerate(methods):
        for j, name in enumerate(names):
            ax = axes[i, j]
            rows = data[method, name]
            color = column(rows, 'phase_coherence')
            scatter = ax.scatter(column(rows, reference), column(rows, estimate), c=color, vmin=0, vmax=1,
                                 cmap='viridis', s=7, alpha=0.56, linewidths=0, rasterized=True)
            ax.plot([-limit, limit], [-limit, limit], color='#18222c', linewidth=0.75, linestyle='--')
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect='equal')
            ax.grid(alpha=0.16)
            if i == 0:
                ax.set_title(f'AP {name[-1]}', weight='bold')
            if j == 0:
                ax.set_ylabel(f'{METHODS[method]}\nEstimate (deg)')
            if i == len(methods) - 1:
                ax.set_xlabel('Geometry reference (deg)')
    fig.colorbar(scatter, ax=axes, label='Adjacent-pair phase coherence', shrink=0.74)
    fig.suptitle(title, weight='bold')
    fig.savefig(out / filename, dpi=170)
    plt.close(fig)


def spatial(out, data, geometry):
    names = geometry['names']
    methods = ('reftx_cfr', 'reftx_peak_tap')
    fig, axes = plt.subplots(2, len(names), figsize=(13, 6.0), sharex=True, sharey=True, layout='constrained')
    for i, method in enumerate(methods):
        for j, name in enumerate(names):
            ax = axes[i, j]
            rows = data[method, name]
            x, y = column(rows, 'x_m'), column(rows, 'y_m')
            order = np.argsort(np.abs(column(rows, 'aoa_error_deg')))
            scatter = ax.scatter(x[order], y[order], c=np.abs(column(rows, 'aoa_error_deg'))[order],
                                 vmin=0, vmax=60, cmap='magma', s=8, linewidths=0, rasterized=True)
            px, py, _ = geometry['centers'][j]
            fx, fy, _ = geometry['front'][j]
            ax.scatter(px, py, marker='^', color='#087e8b', s=37, zorder=3)
            ax.annotate('', xy=(px + 1.2 * fx, py + 1.2 * fy), xytext=(px, py),
                        arrowprops={'arrowstyle': '->', 'color': '#087e8b', 'linewidth': 1.4})
            ax.set_aspect('equal')
            ax.grid(alpha=0.16)
            if i == 0:
                ax.set_title(f'AP {name[-1]}', weight='bold')
            if j == 0:
                row_label = 'Calibrated CFR' if i == 0 else 'Dominant tap'
                ax.set_ylabel(f'{row_label}\nY (m)')
            if i == 1:
                ax.set_xlabel('X (m)')
    fig.colorbar(scatter, ax=axes, label='Absolute projected-angle error (deg)', shrink=0.74, extend='max')
    fig.suptitle('cf02 projected-angle errors along the measured trajectory', weight='bold')
    fig.savefig(out / 'spatial_error.png', dpi=170, bbox_inches='tight', pad_inches=0.10)
    plt.close(fig)


def summarize_coverage(out, data, names, threshold):
    report = []
    for method in METHODS:
        ap_rows = [data[method, name] for name in names]
        indices = [column(rows, 'raw_index') for rows in ap_rows]
        assert all(np.array_equal(indices[0], index) for index in indices[1:])
        coherence = np.stack([column(rows, 'phase_coherence') for rows in ap_rows], axis=1)
        error = np.stack([column(rows, 'aoa_error_deg') for rows in ap_rows], axis=1)
        selected_count = (coherence >= threshold).sum(axis=1)
        best_ap = coherence.argmax(axis=1)
        has_ap = selected_count > 0
        best_abs_error = np.abs(error[np.arange(len(best_ap)), best_ap][has_ap])
        valid = np.isfinite(best_abs_error)
        row = {
            'method': method, 'coherence_threshold': threshold, 'pilot_samples': len(best_ap),
            **{f'n_with_at_least_{n}_aps': int((selected_count >= n).sum()) for n in range(1, len(names) + 1)},
            'n_best_ap_with_valid_error': int(valid.sum()),
            'best_ap_mae_deg': float(best_abs_error[valid].mean()) if valid.any() else '',
            'best_ap_p95_deg': float(np.percentile(best_abs_error[valid], 95)) if valid.any() else '',
        }
        report.append(row)
    with (out / 'confidence_coverage.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result_dir', type=Path)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    out = args.result_dir
    metadata = json.loads((out / 'metadata.json').read_text(encoding='utf-8'))
    geometry = metadata['geometry']
    names = geometry['names']
    data = {(method, name): [] for method in METHODS for name in names}
    with (out / 'measurements.csv').open(encoding='utf-8', newline='') as file:
        for row in csv.DictReader(file):
            data[row['method'], row['ap']].append(row)
    assert all(len(rows) == metadata['pilot_samples'] for rows in data.values())
    threshold = json.loads(args.config.read_text(encoding='utf-8-sig'))['coherence_threshold']
    summarize_coverage(out, data, names, threshold)
    compare(out, data, names, ('raw_cfr', 'reftx_cfr'), 180, 'ref_phase_deg', 'phase_deg',
            'phase_comparison.png', 'cf02 horizontal adjacent-element phase difference')
    compare(out, data, names, tuple(METHODS), 90, 'ref_projected_deg', 'estimated_projected_deg',
            'angle_comparison.png', 'cf02 CSI-only projected AoA versus geometry')
    spatial(out, data, geometry)


if __name__ == '__main__':
    main()
