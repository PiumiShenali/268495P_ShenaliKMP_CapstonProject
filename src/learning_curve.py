"""Learning curve: would more training data help? (validation only; analysis, nothing is chosen)

E3 (microsoft/deberta-v3-base) and O3 (the NLI checkpoint) were trained on 25%, 50%
and 100% of the training rows, 3 seeds each. The 25% and 50% runs come from
notebooks/06_learning_curve.ipynb (results/learning_curve/); the 100% runs are the
final E3 and O3 runs (results/deberta/e3_seed*, o3_seed*). For one seed, E3 and O3
trained on exactly the same rows, so their difference is taken seed by seed.

How to read it:
  - a score that still rises clearly from 50% to 100% (by more than its seed-to-seed
    std) means more data would still help; a flat one means data is not the limit
  - O3 ahead of E3 at 25% but level at 100% means the NLI start helps when data is
    scarce, and the full training set was enough to catch up

Reads saved results only; it trains and scores nothing. Run from the project root,
after unzipping the Colab download into results/learning_curve/:
    python src/learning_curve.py
Writes results/learning_curve/runs.csv (one row per run), results/learning_curve/summary.csv
(mean and std per model and size) and results/figures/learning_curve.png.
"""
import json

import matplotlib

matplotlib.use("Agg")  # draw to a file only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from common import LABELS, PROCESSED_DIR, ROOT, read_reference  # noqa: E402

RESULTS = ROOT / "results"
LC_DIR, FULL_DIR, FIGURES = RESULTS / "learning_curve", RESULTS / "deberta", RESULTS / "figures"
STARTS = {"e3": "E3: from deberta-v3-base", "o3": "O3: from the NLI checkpoint"}
FRACTIONS = [0.25, 0.5, 1.0]
SEEDS = [13, 42, 2027]
WEAK = "NEGATIVE_OTHER"
PANELS = {"weighted_f1": "Weighted F1", "hard_cons": "HardCons", f"f1_{WEAK}": "NEGATIVE_OTHER F1"}

# Colours: the blue and orange of results/figures/, checked with the colour-blindness
# validator of the dataviz guidance (they pass; orange is below 3:1 on white, so the
# figure has a legend and every number is in summary.csv).
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLOURS = {"e3": "#257de0", "o3": "#f47230"}


def folder(start, fraction, seed):
    if fraction == 1.0:
        return FULL_DIR / f"{start}_seed{seed}"
    return LC_DIR / f"lc_{start}_frac{round(fraction * 100)}_seed{seed}"


def load_runs():
    """One row per run: settings, training size, best epoch, official scores and F1 per label."""
    full = read_reference(PROCESSED_DIR / "train_part.csv")  # the 100% runs predate train_rows
    rows, missing = [], []
    for start in STARTS:
        for fraction in FRACTIONS:
            for seed in SEEDS:
                path = folder(start, fraction, seed)
                if not (path / "summary.json").exists():
                    missing.append(path.relative_to(ROOT).as_posix())
                    continue
                summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
                report = json.loads((path / "scores.json").read_text(encoding="utf-8"))
                labels = summary.get("train_labels") or full.label.value_counts().to_dict()
                rows.append({
                    "start": start, "fraction": fraction, "seed": seed,
                    "train_rows": summary.get("train_rows", len(full)), "train_rows_negative": labels[WEAK],
                    "best_epoch": summary["best_epoch"], "epochs_run": summary["epochs_run"],
                    "max_epochs": summary["config"]["max_epochs"], **summary["scores"],
                    "selection": summary["selection"],
                    **{f"f1_{label}": report["classification"]["per_label"][label]["f1"] for label in LABELS}})
    if missing:
        raise SystemExit("Missing runs (unzip the Colab download into results/learning_curve/):\n  "
                         + "\n  ".join(missing))
    return pd.DataFrame(rows)


def summarise(runs):
    """Mean and sample std over the seeds, per model and training size."""
    metrics = ["weighted_f1", "soft_cons", "hard_cons", "selection"] + [f"f1_{label}" for label in LABELS]
    grouped = runs.groupby(["start", "fraction"])
    table = grouped[["train_rows", "train_rows_negative", "best_epoch"]].mean()
    for metric in metrics:
        table[metric] = grouped[metric].mean()
        table[f"{metric}_std"] = grouped[metric].std()
    return table.reset_index()


def plot(summary):
    plt.rcParams.update({
        "font.size": 9.5, "text.color": INK, "axes.edgecolor": AXIS, "axes.labelcolor": INK_2,
        "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "savefig.dpi": 200, "savefig.facecolor": "white"})
    sizes = summary[summary.start == "e3"].sort_values("fraction")
    ticks = sizes.train_rows.to_numpy()
    tick_labels = [f"{rows:,.0f}\n({fraction:.0%})" for rows, fraction in zip(ticks, sizes.fraction)]
    dodge = {"e3": -0.012, "o3": 0.012}  # a small sideways shift (log scale) so the whiskers do not overlap

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.8, bottom=0.25, wspace=0.25)
    for ax, (metric, title) in zip(axes, PANELS.items()):
        for start in STARTS:
            part = summary[summary.start == start].sort_values("fraction")
            x = part.train_rows.to_numpy() * 10 ** dodge[start]
            ax.errorbar(x, part[metric], yerr=part[f"{metric}_std"], color=COLOURS[start], linewidth=2,
                        marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                        elinewidth=1, capsize=3, zorder=3)
        ax.set_xscale("log")  # each step doubles the data, so the three sizes are evenly spaced
        ax.set_xticks(ticks, tick_labels)
        ax.minorticks_off()
        ax.set_xlim(ticks[0] / 1.35, ticks[-1] * 1.35)
        ax.set_title(title)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], color=COLOURS[start], linewidth=2, marker="o", markersize=8,
                      markeredgecolor="white", markeredgewidth=1.5, label=label)
               for start, label in STARTS.items()]
    axes[1].set_xlabel("Training rows (share of the training data)")  # once, for all three panels
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.995), ncol=2, frameon=False)
    fig.text(0.01, 0.01, "Validation set (436 rows, 68 NEGATIVE_OTHER). Dots: mean over 3 seeds; whiskers: "
                         "±1 standard deviation. Every size had the same number of training steps available.",
             ha="left", va="bottom", fontsize=8.5, color=INK_2)
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / "learning_curve.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path.relative_to(ROOT).as_posix()}")


def show(mean, std):
    return f"{mean:.3f} ± {std:.3f}"


if __name__ == "__main__":
    runs = load_runs()
    summary = summarise(runs)
    LC_DIR.mkdir(exist_ok=True)
    runs.to_csv(LC_DIR / "runs.csv", index=False, float_format="%.4f", lineterminator="\n")
    summary.to_csv(LC_DIR / "summary.csv", index=False, float_format="%.4f", lineterminator="\n")
    print("Saved results/learning_curve/runs.csv and results/learning_curve/summary.csv\n")

    print("Validation scores, mean ± std over 3 seeds:")
    print(f"{'model':5s} {'share':>5s} {'rows':>6s} {'N rows':>6s} {'best ep':>7s}   "
          f"{'weighted F1':>13s}   {'HardCons':>13s}   {'N F1':>13s}")
    for row in summary.itertuples():
        print(f"{row.start.upper():5s} {row.fraction:>5.0%} {row.train_rows:>6.0f} {row.train_rows_negative:>6.0f} "
              f"{row.best_epoch:>7.1f}   {show(row.weighted_f1, row.weighted_f1_std):>13s}   "
              f"{show(row.hard_cons, row.hard_cons_std):>13s}   {show(row.f1_NEGATIVE_OTHER, row.f1_NEGATIVE_OTHER_std):>13s}")

    print("\nF1 per gold label (mean over 3 seeds):")
    print(f"{'model':5s} {'share':>5s}" + "".join(f"{label:>21s}" for label in LABELS))
    for row in summary.itertuples():
        print(f"{row.start.upper():5s} {row.fraction:>5.0%}"
              + "".join(f"{getattr(row, f'f1_{label}'):>21.3f}" for label in LABELS))

    print("\nGain from each doubling of the data (mean over seeds; compare with the seed std above):")
    print(f"{'':5s} {'score':24s} {'25% -> 50%':>11s} {'50% -> 100%':>12s}")
    for start in STARTS:
        part = summary[summary.start == start].set_index("fraction")
        for metric in ["weighted_f1", "hard_cons"] + [f"f1_{label}" for label in LABELS]:
            print(f"{start.upper():5s} {metric:24s} {part.loc[0.5, metric] - part.loc[0.25, metric]:>+11.3f} "
                  f"{part.loc[1.0, metric] - part.loc[0.5, metric]:>+12.3f}")

    print("\nO3 minus E3 on the same training rows (seed by seed, then mean ± std over the 3 seeds):")
    paired = runs.pivot_table(index=["fraction", "seed"], columns="start",
                              values=["weighted_f1", "hard_cons", f"f1_{WEAK}"])
    print(f"{'share':>5s}   {'weighted F1':>14s}   {'HardCons':>14s}   {'N F1':>14s}")
    for fraction in FRACTIONS:
        cells = []
        for metric in ["weighted_f1", "hard_cons", f"f1_{WEAK}"]:
            difference = (paired[(metric, "o3")] - paired[(metric, "e3")]).loc[fraction]
            cells.append(f"{difference.mean():+.3f} ± {difference.std():.3f}")
        print(f"{fraction:>5.0%}   " + "   ".join(f"{cell:>14s}" for cell in cells))
    print()
    plot(summary)
