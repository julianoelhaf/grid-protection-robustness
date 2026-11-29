"""Regenerate the README's current-loss figure from the audited result tables."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def comparisons(repo):
    eusipco = read_rows(repo / "benchmarks/eusipco/matrix_summary.csv")
    dpsp = read_rows(repo / "src/grid_protection_robustness/dpsp_protocol/reference_scores.csv")

    def rf(condition, task):
        rows = [row for row in eusipco if (row["condition"], row["task"], row["fault_type"])
                == (condition, task, "all")]
        if sorted(int(row["window_ms"]) for row in rows) != [10, 20, 30, 40, 50]:
            raise ValueError(f"Missing or duplicate EUSIPCO rows for {condition}/{task}")
        return mean(float(row["mean_f1"]) for row in rows)

    def mlp(condition, task):
        row, = (row for row in dpsp if (row["condition"], row["task"]) == (condition, task))
        return float(row["mean"])

    return [
        ("Fault detection", rf("complete_input", "fault"), rf("missing_current", "fault"), "F1"),
        ("Faulted-line identification", rf("complete_input", "fault_target"),
         rf("missing_current", "fault_target"), "F1"),
        ("Fault classification", mlp("baseline", "fc"), mlp("current_loss_all", "fc"), "F1"),
        ("Fault localization", mlp("baseline", "fl"), mlp("current_loss_all", "fl"), "MAE"),
    ]


def draw(rows, output, qa_exports=False):
    navy, muted, paper, grid = "#12253d", "#4a5d71", "#f6f8fb", "#dce3eb"
    blue, orange = "#2457ad", "#a84324"
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "text.color": navy,
        "axes.facecolor": paper,
    })
    fig = plt.figure(figsize=(10, 5.05), facecolor=paper)
    fig.text(.045, .908, "PROTECT-90  /  CURRENT LOSS", color=blue, fontsize=10.5, weight="bold")
    fig.text(.045, .813, "When current measurements go missing", fontsize=24, weight="bold")
    fig.text(.045, .741, "Relative performance loss against complete input for each task.",
             fontsize=12, color=muted)
    ax = fig.add_axes((.32, .21, .40, .43))
    ax.patch.set_visible(False)
    ax.set_xlim(-12, 180)
    ax.set_ylim(-.6, 4.65)
    ax.set_xticks([0, 50, 100, 150])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax.tick_params(axis="x", which="both", color=muted, labelcolor=muted, length=0, pad=8, labelsize=10)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="x", color=grid, linewidth=1)
    ax.set_axisbelow(True)
    ax.axvline(0, color="#8697ab", linewidth=1.35, zorder=2)

    ys = [3.48, 2.45, 1.03, 0]
    ax.text(-.64, 4.33, "EUSIPCO 2025", transform=ax.get_yaxis_transform(),
            fontsize=10.5, color=blue, weight="bold", va="center")
    ax.text(-.64, 1.82, "DPSP GLOBAL 2026", transform=ax.get_yaxis_transform(),
            fontsize=10.5, color=orange, weight="bold", va="center")
    ax.text(1.16, 4.33, "COMPLETE  →  NO CURRENT", transform=ax.get_yaxis_transform(),
            fontsize=8.9, color=muted, weight="bold", va="center")

    for index, (y, (label, baseline, missing, metric)) in enumerate(zip(ys, rows, strict=True)):
        color = blue if index < 2 else orange
        loss = (baseline - missing) / baseline * 100
        if metric == "MAE":
            loss *= -1
        ax.barh(y, loss, height=.43, color=color, zorder=3)
        if abs(loss) < 5:
            ax.scatter([loss], [y], s=20, color=color, zorder=4)
        ax.text(loss + (4 if loss >= 0 else -4), y, f"{loss:.1f}%".replace("-", "−"),
                ha="left" if loss >= 0 else "right", va="center", fontsize=10, color=color, weight="bold")
        ax.text(-.64, y, label, transform=ax.get_yaxis_transform(), va="center", fontsize=11.5)
        detail = (f"{baseline:.3f} → {missing:.3f} F1" if metric == "F1"
                  else f"{baseline:.2f}% → {missing:.2f}% MAE")
        ax.text(1.16, y, detail, transform=ax.get_yaxis_transform(), va="center", fontsize=10.5)

    fig.text(.045, .094, "Positive values mean worse performance. Lower F1 and higher MAE both count as losses.",
             fontsize=9.5, color=muted)
    fig.text(.045, .052, "EUSIPCO F1 averages five window sizes. DPSP values are five-fold means; MAE is % of line length.",
             fontsize=9.5, color=muted)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, facecolor=paper)
    if qa_exports:
        fig.savefig(output.with_suffix(".pdf"), facecolor=paper)
        fig.savefig(output.with_suffix(".svg"), facecolor=paper)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path)
    parser.add_argument('--qa-exports', action='store_true')
    args = parser.parse_args()
    draw(comparisons(args.repo), args.out or args.repo / "docs/media/current-loss.png", args.qa_exports)


if __name__ == "__main__":
    main()
