"""Draw the README poster from one checksum-pinned PROTECT-90 example."""

import argparse
import csv
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


EPISODE = 7489
RATE = 6400
WINDOW_MS = 50
STRIDE = 16
GAP_MS = 20


def example(data, repo, episode_id):
    from grid_protection_robustness.run_matrix import masked, parameters
    from grid_protection_robustness.waveforms import read_episode
    from sparse_fault_detect.data.create_windows import extract_windows_from_dataframe
    import pandas as pd

    with (repo / 'src/grid_protection_robustness/protocol/episode_folds.csv').open(newline='') as handle:
        record = next(row for row in csv.DictReader(handle) if int(row['episode_id']) == episode_id)
    labels = pd.read_csv(data / 'hv_double_line_90kv_labels.csv').set_index('sample_id')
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
    ink, muted, border = '#182b40', '#475b71', '#ccd6e0'
    colors = ['#006f6b', '#294b91']
    orange, neutral = '#a14f26', '#adb8c4'
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial'],
                         'font.size': 10, 'text.color': ink,
                         'axes.labelcolor': ink, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
                         'path.simplify': False, 'svg.hashsalt': 'protect90-readme-poster'})
    fig = plt.figure(figsize=(10, 9.8), facecolor='white')
    fig.text(.065, .96, 'What reaches the protection model?', fontsize=25, weight='bold', va='top')
    fig.text(.065, .915, f'PROTECT-90 episode {episode_id} · phase-A traces · {duration_ms:.0f} ms {fault_type} fault',
             fontsize=12, color=muted, va='top')
    fig.add_artist(plt.Line2D([.065, .965], [.884, .884], transform=fig.transFigure, lw=.85, color=border))
    fig.text(.065, .858, 'Current', color=colors[0], weight='bold')
    fig.text(.16, .858, 'Voltage', color=colors[1], weight='bold')
    fig.text(.261, .858, 'Dashed vertical line marks fault inception', color=muted)
    fig.text(.965, .858, 'Each channel scaled to its complete-window peak', ha='right', color=muted)

    for k, (title, note, values) in enumerate([
        ('Complete input', '6.4 kHz · fault continues beyond this window', raw),
        ('Current loss', 'Current zeroed · voltage retained', lost),
        ('20 ms data gap', 'Both channels zeroed inside the shaded interval', gap),
        ('400 Hz sampling', 'Keep every 16th sample · dots are retained values', decimated),
    ]):
        row, col = divmod(k, 2)
        x = [.08, .55][col]
        top = [.772, .524][row]
        fig.text(x - .023, top + .055, 'abcd'[k], fontsize=14, weight='bold')
        fig.text(x + .006, top + .056, title, fontsize=14, weight='bold')
        fig.text(x + .006, top + .027, note, fontsize=10, color=muted)
        for i, label in enumerate(('I', 'V')):
            ax = fig.add_axes((x, top - .072 - i * .081, .407, .067))
            ax.set_xlim(t[0], t[0] + WINDOW_MS)
            ax.set_ylim(-1.1, 1.1)
            ax.set_yticks([-1, 0, 1], ['−1', '0', '+1'])
            ax.set_xticks([0, 10, 20, 30, 40])
            ax.tick_params(axis='both', length=2.5, width=.6, colors=muted, labelsize=9)
            ax.tick_params(axis='x', bottom=i == 1, labelbottom=i == 1)
            ax.spines[['top', 'right']].set_visible(False)
            ax.spines[['left', 'bottom']].set_color(border)
            ax.axhline(0, color=border, lw=.7)
            ax.axvline(0, color=ink, lw=.8, ls=(0, (3, 2)), zorder=3)
            ax.set_ylabel(label, rotation=0, rotation_mode='anchor', labelpad=9,
                          color=colors[i], weight='bold')
            if k == 0 or (k == 1 and i == 1):
                ax.plot(t, values[:, i], color=colors[i], lw=1.5)
            elif k == 3:
                ax.plot(t, raw[:, i], color=neutral, lw=.9)
                ax.plot(t[::STRIDE], values[:, i], 'o', color=colors[i], markersize=3.5, zorder=4)
            else:
                ax.plot(t, raw[:, i], color=neutral, lw=.9)
                sl = slice(None) if k == 1 else (t >= edges[0]) & (t < edges[1])
                if k == 2:
                    ax.axvspan(*edges, facecolor='#f6e5d8', zorder=0)
                    ax.plot(t, np.where(sl, np.nan, values[:, i]), color=colors[i], lw=1.5)
                ax.plot(t[sl], values[:, i][sl], color=orange, lw=2, zorder=4)

    fig.text(.514, .327, 'Time from fault inception (ms)', ha='center', color=muted)

    fig.text(.057, .287, 'e', fontsize=14, weight='bold')
    fig.text(.086, .288, 'Closer look at fault inception', fontsize=14, weight='bold')
    fig.text(.957, .288, 'Phase-A current from panel d', fontsize=10, color=muted, ha='right')
    zoom = fig.add_axes((.08, .146, .877, .109))
    around = (t >= -5) & (t <= 5)
    ymin, ymax = sorted((raw[around, 0].min(), raw[around, 0].max()))
    zoom.set(xlim=(-5, 5), ylim=(ymin - .04, ymax + .06), xlabel='Time from fault inception (ms)')
    zoom.spines[['top', 'right']].set_visible(False)
    zoom.spines[['left', 'bottom']].set_color(border)
    zoom.tick_params(axis='both', length=2.5, width=.6, colors=muted, labelsize=9)
    zoom.set_ylabel('I', rotation=0, rotation_mode='anchor', labelpad=9,
                    color=colors[0], weight='bold')
    zoom.set_xticks([-5, -2.5, 0, 2.5, 5])
    zoom.axvline(0, color=ink, lw=.8, ls=(0, (3, 2)), zorder=2)
    zoom.plot(t[around], raw[around, 0], '.-', color=neutral, lw=1, ms=2.5,
              label='Original samples · 6.4 kHz')
    zoom.plot(t[::STRIDE][around[::STRIDE]], decimated[around[::STRIDE], 0], 'o',
              color=colors[0], ms=5.5, zorder=4,
              label='Retained samples · 2.5 ms apart')
    zoom.legend(loc='upper right', frameon=False, fontsize=9, handlelength=1.4, borderpad=.15,
                facecolor='white')

    fig.add_artist(plt.Line2D([.065, .965], [.104, .104], transform=fig.transFigure, lw=.85, color=border))
    fig.text(.065, .079, 'EUSIPCO 2025', color=colors[0], weight='bold', fontsize=11)
    fig.text(.55, .079, 'DPSP GLOBAL 2026', color=colors[1], weight='bold', fontsize=11)
    fig.text(.065, .054, 'Random forest → fault detection and line identification', fontsize=10)
    fig.text(.55, .054, 'MLP → fault classification and localization', fontsize=10)
    fig.text(.065, .026, 'Illustration uses one 50 ms benchmark window. Faint traces show the complete input.',
             fontsize=9, color=muted)

    output.parent.mkdir(parents=True, exist_ok=True)
    if qa:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        ids = [f'{letter}{channel}' for letter in 'abcd' for channel in ('I', 'V')] + ['e']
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
