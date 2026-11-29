"""Draw the README poster from one checksum-pinned PROTECT-90 example."""

import argparse
import csv
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


EPISODE = 3767
RATE = 6400
WINDOW_MS = 50
STRIDE = 16
GAP_MS = 20


def example(data, repo, episode_id):
    from grid_protection_robustness.run_matrix import LABEL_FILE, PROTOCOL, masked, parameters
    from grid_protection_robustness.waveforms import digest, read_episode
    from sparse_fault_detect.data.create_windows import extract_windows_from_dataframe
    import pandas as pd

    with (repo / 'src/grid_protection_robustness/protocol/episode_folds.csv').open(newline='') as handle:
        record = next(row for row in csv.DictReader(handle) if int(row['episode_id']) == episode_id)
    labels_path = data / LABEL_FILE
    if digest(labels_path, 'md5') != PROTOCOL['labels_md5']:
        raise ValueError(f'{labels_path} must match the pinned PROTECT-90 v1.0.0 labels checksum')
    labels = pd.read_csv(labels_path).set_index('sample_id')
    label = labels.loc[episode_id]
    assert int(label.sc_type) == int(record['sc_type']) and label.fault_target == 'Line_2_3_a'
    fault_type = {0: 'three-phase', 1: 'line-to-line', 2: 'single-line-to-ground',
                  3: 'double-line-to-ground'}[int(label.sc_type)]
    with ZipFile(data / 'hv_double_line_90kv_preprocessed_data.zip') as archive:
        name, = (name for name in archive.namelist()
                 if Path(name).name == f'{episode_id}_sample_hv_double_line_90kv.pkl')
        episode, channels = read_episode(archive.read(name), record['waveform_sha256'], episode_id, None, RATE)
    config = parameters(WINDOW_MS)
    windows, metadata = extract_windows_from_dataframe(episode, label, episode_id, config)
    onset = float(label.t_evnt_start)
    start = metadata.start_time.to_numpy()
    row = int(np.argmin(np.abs(start - (onset - .010))))
    assert metadata.fault.iloc[row] == 1
    baseline = windows[row:row + 1]
    # Use the sending-end phase-A current and voltage on the labeled line.
    relay = 'Bus_2_Line_02_03A'
    current, = (i for i, name in enumerate(channels) if name == f'{relay}_cur_L1_A')
    voltage, = (i for i, name in enumerate(channels) if name == f'{relay}_vol_L1_V')
    n = baseline.shape[1]
    t = (start[row] - onset + np.arange(n) / RATE) * 1000
    raw = baseline[0][:, [current, voltage]]
    scale = np.abs(raw).max(axis=0)
    assert np.all(scale > 0)
    out = []
    for condition, value in [('missing_current', None), ('gap_ms', GAP_MS), ('decimation', STRIDE)]:
        values = masked(baseline.copy(), condition, value, config, {}).reshape(-1, len(channels))
        out.append(values[:, [current, voltage]])
    lost, gap, decimated = out
    g0 = int(n * .1)
    g1 = g0 + GAP_MS * RATE // 1000
    assert np.all(lost[:, 0] == 0) and np.array_equal(lost[:, 1], raw[:, 1])
    assert np.all(gap[g0:g1] == 0) and np.array_equal(gap[:g0], raw[:g0]) and np.array_equal(gap[g1:], raw[g1:])
    assert np.array_equal(decimated, raw[::STRIDE])
    duration_ms = (float(label.t_evnt_end) - onset) * 1000
    assert t[g1] < t[-1] < duration_ms
    print(f'PROTECT-90 episode {episode_id}, {relay}, window start {start[row]:.6f} s, '
          f'inception {onset:.6f} s, fault lasts {duration_ms:.1f} ms')
    return t, raw / scale, lost / scale, gap / scale, decimated / scale, (t[g0], t[g1]), duration_ms, fault_type


def draw(data, episode_id, output, qa):
    t, raw, lost, gap, decimated, edges, duration_ms, fault_type = data
    ink, grid = '#152233', '#b8c7d4'
    colors = ['#00655f', '#214581']
    mask_color = '#a04420'
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial'],
                         'font.size': 13, 'text.color': ink, 'axes.labelcolor': ink,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42, 'path.simplify': False,
                         'svg.hashsalt': 'protect90-readme-poster'})
    fig = plt.figure(figsize=(10, 6.65), facecolor='white')
    fig.text(.065, .95, 'How disruptions change relay signals', fontsize=25, weight='bold', va='top')
    fig.text(.065, .85, 'Current', color=colors[0], weight='bold')
    fig.text(.185, .85, 'Voltage', color=colors[1], weight='bold')
    fig.add_artist(plt.Line2D([.31, .344], [.86, .86], transform=fig.transFigure,
                              lw=1.25, color=ink, ls=(0, (3, 2))))
    fig.text(.355, .85, 'Fault onset')
    fig.add_artist(plt.Line2D([.515, .549], [.86, .86], transform=fig.transFigure,
                              lw=2, color=mask_color))
    fig.text(.56, .85, 'Zeroed', color=mask_color)
    fig.text(.95, .85, f'{duration_ms:.0f} ms {fault_type} fault', ha='right')

    for k, (title, values) in enumerate([
        ('Complete input', raw), ('Current loss', lost),
        ('20 ms gap', gap), ('400 Hz sampling', decimated),
    ]):
        row, col = divmod(k, 2)
        x = [.085, .553][col]
        top = [.755, .398][row]
        fig.text(x - .03, top + .027, 'abcd'[k], fontsize=14, weight='bold')
        fig.text(x + .012, top + .027, title, fontsize=17, weight='bold')
        for i in (0, 1):
            ax = fig.add_axes((x, top - .12 - i * .129, .397, .112))
            ax.set_ylim(-1.13, 1.13)
            ax.set_yticks([-1, 0, 1], ['−1', '0', '+1'])
            ax.set_xticks([-10, 0, 10, 20, 30, 40])
            ax.set_xlim(min(-10, t[0]), max(40, t[0] + WINDOW_MS))
            ax.tick_params(axis='both', length=3, width=.75, colors=ink, labelsize=11)
            ax.tick_params(axis='x', bottom=i == 1, labelbottom=i == 1)
            ax.spines[['top', 'right']].set_visible(False)
            ax.spines[['left', 'bottom']].set_color(grid)
            ax.axhline(0, color=grid, lw=.75)
            ax.axvline(0, color=ink, lw=1.05, ls=(0, (3, 2)), zorder=3)
            if k == 0 or (k == 1 and i == 1):
                ax.plot(t, values[:, i], color=colors[i], lw=1.8)
            elif k == 3:
                ax.plot(t[::STRIDE], values[:, i], 'o', color=colors[i], markersize=4.6, zorder=4)
            elif k == 1:
                ax.plot(t, values[:, i], color=mask_color, lw=2, zorder=4)
            else:
                in_gap = (t >= edges[0]) & (t < edges[1])
                ax.axvspan(*edges, facecolor='#f6e5d8', zorder=0)
                ax.plot(t, np.where(in_gap, np.nan, values[:, i]), color=colors[i], lw=1.8)
                ax.plot(t[in_gap], values[in_gap, i], color=mask_color, lw=2, zorder=4)

    fig.text(.516, .045, 'Time from fault onset (ms)', ha='center', fontsize=13)

    output.parent.mkdir(parents=True, exist_ok=True)
    if qa:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        ids = [f'{letter}{channel}' for letter in 'abcd' for channel in ('I', 'V')]
        require_matplotlib_panel_alignment(fig, json_out=str(output.with_suffix('.alignment.json')),
                                          panel_ids=ids, row_groups=[[ids[j], ids[j + 2]]
                                                                   for j in (0, 1, 4, 5)], strict=True)
    svg = output.with_suffix('.svg')
    fig.savefig(svg, metadata={'Date': None})
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines()) + '\n',
                   encoding='utf-8', newline='\n')
    fig.savefig(output.with_suffix('.pdf'))
    fig.savefig(output.with_suffix('.png'), dpi=600)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--qa', action='store_true')
    args = parser.parse_args()
    draw(example(args.data, args.repo, EPISODE), EPISODE, args.out, args.qa)
