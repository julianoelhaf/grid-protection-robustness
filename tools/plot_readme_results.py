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
    ink, accent, line = "#24292f", "#245e94", "#a4abb2"
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": ink,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(7.2, 2.45), facecolor="white")
    f1 = fig.add_axes((.245, .25, .32, .53))
    mae = fig.add_axes((.655, .25, .32, .53))
    for ax in (f1, mae):
        ax.patch.set_visible(False)
        ax.set_ylim(-.45, 2.65)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_linewidth(.65)
        ax.tick_params(axis="x", length=3, width=.65, color=ink, labelcolor=ink)
        ax.tick_params(axis="y", length=0, pad=7, labelcolor=ink)
        ax.set_axisbelow(True)

    def pair(ax, y, complete, missing):
        ax.hlines(y, *sorted((complete, missing)), color=line, linewidth=1.35)
        ax.plot(complete, y, "o", markersize=6.2, markerfacecolor="white",
                markeredgecolor=ink, markeredgewidth=.9, label="Complete input")
        ax.plot(missing, y, "o", markersize=4.2, color=accent, label="Without current")

    f1.set_title("a   Classification tasks", loc="left", fontsize=9.6, weight="bold", pad=7)
    f1.set_xlim(0, 1.04)
    f1.set_xticks([0, .25, .5, .75, 1])
    f1.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    f1.set_xlabel("Macro F1", labelpad=4)
    f1.set_yticks([2, 1, 0], ["Detection (EUSIPCO)",
                              "Line ID (EUSIPCO)",
                              "Classification (DPSP)"])
    for y, (_, complete, missing, _) in enumerate(reversed(rows[:3])):
        pair(f1, y, complete, missing)

    mae.set_title("b   Fault localization (DPSP)", loc="left", fontsize=9.6, weight="bold", pad=7)
    mae.set_xlim(0, 25.5)
    mae.set_xticks([0, 5, 10, 15, 20, 25])
    mae.set_yticks([])
    mae.set_xlabel("MAE (% of line length)", labelpad=4)
    _, complete, missing, _ = rows[3]
    pair(mae, 1, complete, missing)
    for value, color in ((complete, ink), (missing, accent)):
        mae.annotate(f"{value:.2f}", (value, 1), xytext=(0, 7), textcoords="offset points",
                     ha="center", va="bottom", fontsize=9, color=color)

    handles, labels = f1.get_legend_handles_labels()
    fig.legend(handles[:2], labels[:2], loc="upper right", bbox_to_anchor=(.985, .995),
               ncol=2, frameon=False, columnspacing=1.1, handletextpad=.25, fontsize=8.8)
    output.parent.mkdir(parents=True, exist_ok=True)
    if qa_exports:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(
            fig, json_out=str(output.with_suffix(".alignment.json")),
            panel_ids=["a", "b"], row_groups=[["a", "b"]],
            tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True,
        )
        fig.savefig(output.with_suffix(".pdf"), facecolor="white")
        fig.savefig(output.with_suffix(".svg"), facecolor="white")
    fig.savefig(output, dpi=300, facecolor="white")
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
