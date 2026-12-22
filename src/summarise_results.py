"""Step 11: the validation results as tables and figures, for results/README.md.

It reads saved results only; it trains and scores nothing:
  results/validation_scores.csv        official scores of every system (mean and std over seeds)
  results/<folder>/<run>/scores.json   the scorer's per-label F1 and confusion matrix for each run
  results/deberta/<run>/history.csv    validation scores after every epoch
  results/deberta/lr_grid.csv and lambda_grid.csv

Writes:
  results/summary/per_label_f1.csv         F1 per gold label, mean and std over seeds
  results/summary/confusion_matrices.csv   gold x predicted counts, summed over seeds
  results/figures/validation_scores.png    every system on the three official metrics
  results/figures/confusion_matrices.png   Baseline 1 (symmetric, all features) and DeBERTa (E3)
  results/figures/lambda_curves.png        E4's trade-off chart: validation curves per λ

Run from the project folder:
    python src/summarise_results.py
"""
import json

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from common import LABELS, ROOT  # noqa: E402

RESULTS = ROOT / "results"
SUMMARY, FIGURES = RESULTS / "summary", RESULTS / "figures"
SEEDS = [13, 42, 2027]
METRICS = {"weighted_f1": "Weighted F1", "soft_cons": "SoftCons", "hard_cons": "HardCons"}
SHORT = {"EQUIVALENCE": "Equivalence", "FORWARD_ENTAILMENT": "Forward",
         "BACKWARD_ENTAILMENT": "Backward", "NEGATIVE_OTHER": "Neg./other"}

# Colours, checked with the colour-blindness validator of the dataviz guidance:
# blue and orange pass as categories; the λ ramp passes as an ordered one-hue scale.
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BASELINE, ARGMAX, JOINT = "#b3b3b3", "#257de0", "#f47230"       # grey, blue, orange
BLUES = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
         "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]  # light to dark
LAMBDA_ZERO, LAMBDA_RAMP = "#9c9c9c", ["#84b9f3", "#2370cd", "#0e3d7e"]   # λ = 0, then λ > 0

# Each system with per-label scores, and its run folders (one per seed).
# The names are the ones in results/validation_scores.csv.
RUNS = {
    "Baseline 1: symmetric features": [RESULTS / "baseline1" / "symmetric_features"],
    "Baseline 1: all features": [RESULTS / "baseline1" / "all_features"],
    "DeBERTa-v3-base (E3)": [RESULTS / "deberta" / f"e3_seed{s}" for s in SEEDS],
    "DeBERTa-v3-base (E3) + joint decoding": [RESULTS / "joint_decoding" / f"e3_seed{s}" for s in SEEDS],
    "DeBERTa-v3-base + consistency loss (E4)": [RESULTS / "deberta" / f"e4_seed{s}" for s in SEEDS],
    "DeBERTa-v3-base + consistency loss (E4) + joint decoding":
        [RESULTS / "joint_decoding" / f"e4_seed{s}" for s in SEEDS],
}

# The main chart, top to bottom: (name in validation_scores.csv, label, colour).
# "Check: always EQUIVALENCE" is left out: it is a check of the scorer, not a system.
CHART = [
    ("Baseline 0: majority", "Majority (E1)", BASELINE),
    ("Baseline 0: random", "Random (E1)", BASELINE),
    ("Baseline 1: symmetric features", "Baseline 1, symmetric features (E2)", BASELINE),
    ("Baseline 1: all features", "Baseline 1, all 13 features (E2)", BASELINE),
    ("DeBERTa-v3-base (E3)", "DeBERTa (E3)", ARGMAX),
    ("DeBERTa-v3-base (E3) + joint decoding", "DeBERTa (E3) + joint decoding", JOINT),
    ("DeBERTa-v3-base + consistency loss (E4)", "DeBERTa + consistency loss (E4)", ARGMAX),
    ("DeBERTa-v3-base + consistency loss (E4) + joint decoding", "DeBERTa (E4) + joint decoding", JOINT),
]
CONFUSION_PANELS = [("Baseline 1: symmetric features", "Baseline 1, symmetric features"),
                    ("Baseline 1: all features", "Baseline 1, all 13 features"),
                    ("DeBERTa-v3-base (E3)", "DeBERTa (E3), 3 seeds pooled")]


def style():
    plt.rcParams.update({
        "font.size": 9.5, "text.color": INK, "axes.edgecolor": AXIS, "axes.labelcolor": INK_2,
        "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "savefig.dpi": 200, "savefig.facecolor": "white",
    })


def footnote(fig, text):
    fig.text(0.01, 0.01, text, ha="left", va="bottom", fontsize=8.5, color=INK_2)


def save(fig, name):
    path = FIGURES / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path.relative_to(ROOT).as_posix()}")


# ----------------------------------------------------------------- tables

def classification(run_dir):
    return json.loads((run_dir / "scores.json").read_text(encoding="utf-8"))["classification"]


def per_label_f1():
    """F1 for each gold label: the mean over the system's runs, and the sample std if there are several."""
    rows = []
    for system, runs in RUNS.items():
        scores = [classification(run) for run in runs]
        for label in LABELS:
            f1 = [s["per_label"][label]["f1"] for s in scores]
            rows.append({"system": system, "label": label, "runs": len(f1), "f1": np.mean(f1),
                         "f1_std": np.std(f1, ddof=1) if len(f1) > 1 else np.nan})
    return pd.DataFrame(rows)


def confusion(system):
    """Gold label (rows) x predicted label (columns), counts summed over the system's runs."""
    total = pd.DataFrame(0, index=LABELS, columns=LABELS)
    for run in RUNS[system]:
        # The scorer stores matrix[gold][predicted]; as a DataFrame that is columns = gold, so transpose.
        matrix = pd.DataFrame(classification(run)["confusion_matrix"]).T
        total += matrix.reindex(index=LABELS, columns=LABELS).fillna(0).astype(int)
    return total


# ----------------------------------------------------------------- figures

def plot_validation_scores(scores):
    """Every system on the three official metrics: bars = mean, whiskers = ±1 std over seeds."""
    table = scores.set_index("system")
    y = np.arange(len(CHART))
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4), sharey=True)
    fig.subplots_adjust(left=0.24, right=0.99, top=0.83, bottom=0.15, wspace=0.08)
    for ax, (metric, title) in zip(axes, METRICS.items()):
        means = np.array([table.loc[name, metric] for name, _, _ in CHART], dtype=float)
        stds = np.array([table.loc[name, f"{metric}_std"] for name, _, _ in CHART], dtype=float)
        ax.barh(y, means, height=0.6, color=[colour for _, _, colour in CHART], zorder=2)
        has_std = ~np.isnan(stds)
        ax.errorbar(means[has_std], y[has_std], xerr=stds[has_std], fmt="none", ecolor=INK,
                    elinewidth=0.8, capsize=2.5, zorder=3)
        for row, mean, std in zip(y, means, np.nan_to_num(stds)):
            ax.text(mean + std + 0.02, row, f"{mean:.3f}", ha="left", va="center", fontsize=8.5)
        ax.set_title(title)
        ax.set_xlim(0, 1.2)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1"])
        ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
        ax.axhline(3.5, color=AXIS, linewidth=0.8, zorder=1)  # baselines above the line, DeBERTa below
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [label for _, label, _ in CHART])
    axes[0].tick_params(axis="y", labelcolor=INK)
    axes[0].invert_yaxis()
    fig.legend(handles=[Patch(color=BASELINE, label="Baselines"),
                        Patch(color=ARGMAX, label="DeBERTa, argmax in each reading order"),
                        Patch(color=JOINT, label="DeBERTa + joint decoding")],
               loc="upper left", bbox_to_anchor=(0.24, 0.995), ncol=3, frameon=False, handlelength=1.2)
    footnote(fig, "Validation set: 436 rows, 184 reversible pairs. Bars: mean over 3 seeds (random: 5 seeds); "
                  "whiskers: ±1 standard deviation. Single runs have no whisker.")
    save(fig, "validation_scores.png")


def plot_confusions(confusions):
    """Row-normalised confusion matrices: where each gold label's rows went."""
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.88, bottom=0.17, wspace=0.12)
    for ax, (system, title) in zip(axes, CONFUSION_PANELS):
        counts = confusions[system]
        shares = counts.div(counts.sum(axis=1), axis=0)
        for i, gold in enumerate(LABELS):
            for j, predicted in enumerate(LABELS):
                share = shares.loc[gold, predicted]
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=cmap(share), edgecolor="white", linewidth=2))
                ax.text(j + 0.5, i + 0.5, f"{share:.0%}", ha="center", va="center",
                        color="white" if share >= 0.6 else INK)
        ax.set_xlim(0, 4)
        ax.set_ylim(4, 0)  # the first gold label at the top
        ax.set_aspect("equal")
        ax.set_xticks(np.arange(4) + 0.5, [SHORT[label] for label in LABELS], fontsize=8.5)
        ax.set_yticks(np.arange(4) + 0.5, [SHORT[label] for label in LABELS] if ax is axes[0] else [],
                      fontsize=8.5)
        ax.set_xlabel("Predicted label")
        ax.set_title(title)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Gold label")
    footnote(fig, "Each row is one gold label; the cells show where its rows went (each row sums to 100%). "
                  "Baseline 1: the 436 validation rows. DeBERTa (E3): its 3 seeds pooled, 1,308 rows.")
    save(fig, "confusion_matrices.png")


def choose(grid, value):
    """The grid row with the best selection score; a tie goes to the smaller value (as in training)."""
    return grid.sort_values(["selection", value], ascending=[False, True]).iloc[0]


def plot_lambda_curves():
    """E4's trade-off chart: the validation scores after every epoch, one line per λ (seed 42)."""
    lr_grid = pd.read_csv(RESULTS / "deberta" / "lr_grid.csv")
    lambda_grid = pd.read_csv(RESULTS / "deberta" / "lambda_grid.csv").sort_values("lambda_cons")
    zero = choose(lr_grid, "lr")  # the lr-grid run at the chosen lr is the same setup with λ = 0 (E3)
    chosen = choose(lambda_grid, "lambda_cons")["lambda_cons"]
    lines = [(zero["run"], zero["best_epoch"], "λ = 0 (E3)", LAMBDA_ZERO)]
    for (_, row), colour in zip(lambda_grid.iterrows(), LAMBDA_RAMP, strict=True):
        label = f"λ = {row['lambda_cons']:.1f}" + (" (chosen)" if row["lambda_cons"] == chosen else "")
        lines.append((row["run"], row["best_epoch"], label, colour))
    histories = {run: pd.read_csv(RESULTS / "deberta" / run / "history.csv") for run, *_ in lines}

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.8, bottom=0.21, wspace=0.22)
    for ax, (metric, title) in zip(axes, METRICS.items()):
        for run, best_epoch, _, colour in lines:
            history = histories[run]
            ax.plot(history["epoch"], history[metric], color=colour, linewidth=1.5,
                    solid_capstyle="round", solid_joinstyle="round", zorder=2)
            kept = history[history["epoch"] == best_epoch]
            ax.plot(kept["epoch"], kept[metric], linestyle="none", marker="o", markersize=8.5, color=colour,
                    markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_xticks(range(1, max(len(h) for h in histories.values()) + 1))
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], color=colour, linewidth=1.5, label=label) for _, _, label, colour in lines]
    handles.append(Line2D([], [], linestyle="none", marker="o", markersize=8.5, color=INK_2,
                          markeredgecolor="white", markeredgewidth=1.5, label="epoch kept"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.995), ncol=5, frameon=False)
    footnote(fig, f"Validation set; seed 42, lr {float(zero['lr']):g}, one run per λ. Training stops 2 epochs "
                  "after the best selection score (mean of weighted F1 and HardCons); the dot marks the epoch kept.")
    save(fig, "lambda_curves.png")


# ----------------------------------------------------------------- main

if __name__ == "__main__":
    style()
    SUMMARY.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    per_label = per_label_f1()
    per_label.to_csv(SUMMARY / "per_label_f1.csv", index=False, float_format="%.4f")
    confusions = {system: confusion(system) for system in RUNS}
    pd.concat([matrix.rename_axis("gold").reset_index().assign(system=system, runs=len(RUNS[system]))
               for system, matrix in confusions.items()])[["system", "runs", "gold", *LABELS]].to_csv(
        SUMMARY / "confusion_matrices.csv", index=False)
    print("Saved results/summary/per_label_f1.csv and results/summary/confusion_matrices.csv")

    print("\nF1 per gold label (mean ± std over seeds):")
    text = [f"{f1:.3f}" + ("" if np.isnan(std) else f" ± {std:.3f}")
            for f1, std in zip(per_label["f1"], per_label["f1_std"])]
    table = per_label.assign(text=text).pivot(index="system", columns="label", values="text")
    print(table.reindex(index=list(RUNS), columns=LABELS).rename(columns=SHORT).to_string())

    print("\nFORWARD and BACKWARD mixed up (gold FORWARD predicted BACKWARD, or the other way round):")
    for system, matrix in confusions.items():
        mixed = (matrix.loc["FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"]
                 + matrix.loc["BACKWARD_ENTAILMENT", "FORWARD_ENTAILMENT"])
        rows = matrix.loc[["FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"]].to_numpy().sum()
        print(f"  {system}: {mixed} of {rows} rows")

    print()
    plot_validation_scores(pd.read_csv(RESULTS / "validation_scores.csv"))
    plot_confusions(confusions)
    plot_lambda_curves()
