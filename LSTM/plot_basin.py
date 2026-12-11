"""Plot saved LSTM basin results without running trajectories again."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np

from runtime import sha256, write_json


def label_colors(count):
    # Same memory ordering as the RNN basin plots; unmatched stays white.
    colors = list(plt.get_cmap('tab20').colors[:count]) if count <= 20 else [
        plt.get_cmap('hsv')(i/count) for i in range(count)]
    return ['white', *colors]


def plot_basin(result_dir, output_dir=None):
    result_dir = Path(result_dir).resolve()
    config_path = result_dir / 'config.json'
    data_path = result_dir / 'results.npz'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    if config.get('mode') != 'basin':
        raise ValueError('Expected a basin evaluation directory')
    with np.load(data_path, allow_pickle=False) as data:
        axis = data['axis'].copy()
        labels = data['labels'].copy()
        scores = data['best_nrmse'].copy()
    reference_labels = config['reference_labels']
    names = [f'mat_{x}' if isinstance(x, int) else str(x) for x in reference_labels]
    count = len(names)
    if count == 0 or axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
        raise ValueError('Invalid reference labels or scan axis')
    if labels.shape != (len(axis), len(axis)) or scores.shape != labels.shape:
        raise ValueError('Grid shapes disagree with saved axis')
    if not np.issubdtype(labels.dtype, np.integer) or np.any((labels < -1) | (labels >= count)):
        raise ValueError('Unknown basin label in saved result')
    output_dir = Path(output_dir).resolve() if output_dir else result_dir / 'figures'
    output_dir.mkdir(parents=True, exist_ok=False)
    layout = {'size': (7.4, 6.4), 'panel': (0.12, 0.25, 0.56, 0.65),
              'colorbar': (0.74, 0.25, 0.035, 0.65), 'note': (0.12, 0.045)}
    fraction = float(np.mean(labels == -1))
    center = config.get('center_diagnostic') or {}
    center_note = f"Center label: {center.get('label', 'unknown')} (requested {center.get('requested_attractor', 'unknown')})"
    figure_paths = []
    for kind in ('labels', 'nrmse'):
        fig = plt.figure(figsize=layout['size'])
        ax = fig.add_axes(layout['panel'])
        cax = fig.add_axes(layout['colorbar'])
        if kind == 'labels':
            cmap = ListedColormap(label_colors(count))
            norm = BoundaryNorm(np.arange(count+2)-1.5, cmap.N)
            mesh = ax.pcolormesh(axis, axis, labels, cmap=cmap, norm=norm, shading='nearest')
            bar = fig.colorbar(mesh, cax=cax, ticks=np.arange(-1, count))
            bar.ax.set_yticklabels(['unmatched', *names])
            title = 'Basin labels'
            note = f'Unmatched: {fraction:.1%}; full tail and both halves must agree.\n{center_note}'
        else:
            cmap = plt.get_cmap('viridis').copy()
            cmap.set_bad('0.75')
            finite = np.isfinite(scores)
            limits = {} if finite.any() else {'vmin': 0, 'vmax': 1}
            mesh = ax.pcolormesh(axis, axis, np.ma.masked_invalid(scores), cmap=cmap,
                                 shading='nearest', **limits)
            bar = fig.colorbar(mesh, cax=cax)
            bar.set_label('Best phase-scanned NRMSE')
            title = 'Best full-tail NRMSE'
            note = f'Nonfinite scores (gray): {np.count_nonzero(~finite)}/{scores.size}.\nA low full-tail score alone does not establish a consistent memory label.'
        ax.set_aspect('equal')
        ax.set_xlim(axis[0], axis[-1])
        ax.set_ylim(axis[0], axis[-1])
        ax.set_xlabel('Direction 1 coordinate')
        ax.set_ylabel('Direction 2 coordinate')
        ax.set_title(f"{title}\n{config['direction_space']}; {len(axis)} x {len(axis)} grid; seed {config['seed']}")
        fig.text(*layout['note'], note, fontsize=8, va='bottom')
        path = output_dir / f'basin_{kind}.png'
        fig.savefig(path, dpi=160)
        plt.close(fig)
        figure_paths.append(path)
    write_json(output_dir / 'plot_metadata.json', {
        'source_results': str(data_path), 'results_sha256': sha256(data_path),
        'source_config': str(config_path), 'config_sha256': sha256(config_path),
        'script_sha256': sha256(__file__), 'matplotlib': matplotlib.__version__,
        'figures': [p.name for p in figure_paths], 'layout': layout,
        'unmatched_fraction': fraction, 'nonfinite_scores': int(np.count_nonzero(~np.isfinite(scores))),
        'row_axis': 'direction 2', 'column_axis': 'direction 1',
        'readout': 'saved labels and full-tail best_nrmse; no trajectory recomputation',
    })
    print(f'basin figures saved to {output_dir}', flush=True)
    return figure_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result_dir', type=Path)
    parser.add_argument('--output', type=Path, help='New figure directory; default result_dir/figures')
    args = parser.parse_args()
    plot_basin(args.result_dir, args.output)


if __name__ == '__main__':
    main()
