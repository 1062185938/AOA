"""Draw the audited front-view mappings and measured cf02–cf04 trajectories."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def draw_mapping(path, geometry):
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.6), layout='constrained')
    for ax, ap in zip(axes.ravel(), geometry['aps']):
        for y in (0, 1):
            ax.plot([0, 3], [y, y], color='#167287', linewidth=2)
        for x in range(4):
            ax.plot([x, x], [0, 1], color='#c96526', linewidth=2)
        for row, channels in enumerate(ap['channels']):
            for col, channel in enumerate(channels):
                ax.scatter(col, 1-row, s=540, color='#ecf2f6', edgecolor='#274053', zorder=3)
                ax.text(col, 1-row, str(channel), ha='center', va='center', weight='bold', zorder=4)
        ax.set_title(f"AP {ap['ap']}  ·  {ap['spacing_m'][0]:.3f} m × {ap['spacing_m'][1]:.3f} m", loc='left')
        ax.set(xlim=(-0.42, 3.42), ylim=(-0.48, 1.42), aspect='equal', xticks=range(4), yticks=[0, 1], yticklabels=['row 1', 'row 0'])
        ax.set_xticklabels([f'col {i}' for i in range(4)])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles = [Line2D([], [], color='#167287', label='Horizontal pairs, left → right'),
               Line2D([], [], color='#c96526', label='Vertical pairs, bottom → top')]
    fig.legend(handles=handles, frameon=False, loc='outside lower center', ncols=2, fontsize=9)
    fig.suptitle('DICHASUS cf0x physical array mapping · front view', weight='bold')
    fig.savefig(path, dpi=170, bbox_inches='tight')
    plt.close(fig)


def draw_trajectories(path, geometry, records):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), sharex=True, sharey=True, layout='constrained')
    for ax, number in zip(axes, (2, 3, 4)):
        subset = records['file_number'] == number
        x, y, _ = records['ue_xyz_m'][subset].T
        stamp = records['timestamp_s'][subset]
        colors = (stamp - stamp[0]) / (stamp[-1] - stamp[0])
        artist = ax.scatter(x, y, c=colors, cmap='viridis', vmin=0, vmax=1, s=2.2, linewidths=0, rasterized=True)
        for ap in geometry['aps']:
            px, py, _ = ap['center_m']
            dx, dy, _ = ap['front']
            ax.scatter(px, py, color='#bd401d', marker='^', s=44, zorder=3)
            ax.annotate('', xy=(px+1.35*dx, py+1.35*dy), xytext=(px, py),
                        arrowprops={'arrowstyle': '->', 'color': '#bd401d', 'linewidth': 1.5})
            ax.annotate(ap['ap'], (px, py), xytext=(4, -10), textcoords='offset points', color='#8d2810', weight='bold')
        ax.set(xlabel='X (m)', aspect='equal', title=f'cf{number:02d}  ·  {len(x):,} records')
        ax.grid(alpha=0.15)
    axes[0].set_ylabel('Y (m)')
    fig.colorbar(artist, ax=axes, label='Fraction of recording time', shrink=0.7)
    fig.suptitle('Measured UE trajectories and AP boresight · original DICHASUS coordinates', weight='bold')
    fig.savefig(path, dpi=175, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    directory = parser.parse_args().out
    metadata = json.loads((directory/'geometry.json').read_text())
    draw_mapping(directory/'array_channel_mapping.png', metadata)
    with np.load(directory/'all_records_metadata.npz', allow_pickle=False) as samples:
        draw_trajectories(directory/'ue_trajectories_ap_orientation.png', metadata, samples)
