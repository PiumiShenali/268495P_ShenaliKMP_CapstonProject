"""E6, part 3: what the test results show (laptop; reads saved results, scores no system again).

It reads what src/score_test.py saved (results/test/predictions/, results/test/scores.csv and the
main system's scorer output) and the test probabilities from src/predict_test.py. It changes no system
and chooses nothing: this is step 5 of docs/test_protocol.md, a description only.

  1. The main system's test errors (E3 ensemble + joint decoding):
       - what kind of error each one is;
       - how sure the model was;
       - whether the other models make the same mistake;
       - the automatic error type (suggested_type, the same rule as on validation);
       - the most similar training pairs.
     The main system's validation errors get the same types, so the two sets can be compared.
  2. Contradiction examples: reversible test pairs where a model reading each order on its own
     (argmax) gives two labels that contradict each other, and what joint decoding made of them.
  3. Figures for the report:
       results/figures/test_accuracy_vs_consistency.png   weighted F1 against HardCons, all 16 systems
       results/figures/test_confusion.png                 the main system on validation and on test
       results/figures/val_vs_test.png                    the DeBERTa systems, validation against test

Run from the project root, after src/score_test.py:
    python src/test_analysis.py
Writes results/test_analysis/: main_errors.csv, error_types.csv, contradictions.csv and report.txt.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from common import LABELS, PROCESSED_DIR, REVERSE_LABEL, ROOT, read_reference  # noqa: E402
from error_analysis import nearest_neighbours, suggest_type  # noqa: E402
from evalutil import load_all_rows, read_probs  # noqa: E402
from features import ALL, fit_tfidf, make_features  # noqa: E402
from scoring import VAL_REFERENCE  # noqa: E402
from summarise_results import (ARGMAX, AXIS, BASELINE, BLUES, GRID, INK, INK_2, JOINT, SHORT,  # noqa: E402
                               footnote, style)

TEST = ROOT / "results" / "test"
PREDICTIONS = TEST / "predictions"
MAIN_FILE = "e3_ensemble_joint"  # the main system, fixed in docs/test_protocol.md
VAL_MAIN = ROOT / "results" / "ensemble" / "e3_joint"  # the same system on validation
NEG = "NEGATIVE_OTHER"
EXPERIMENTS, SEEDS = ("e3", "e4", "o3"), (13, 42, 2027)
SINGLE_FILES = [f"{e}_seed{s}_argmax" for e in EXPERIMENTS for s in SEEDS]
KIND_TEXT = {"MISSED_NEG": "gold NEGATIVE_OTHER, predicted E/F/B",
             "FALSE_NEG": "predicted NEGATIVE_OTHER, gold E/F/B",
             "EQUIV_VS_ENTAIL": "EQUIVALENCE confused with an entailment",
             "DIRECTION": "FORWARD and BACKWARD swapped"}

LINES = []  # everything printed, saved as report.txt


def say(text=""):
    print(text)
    LINES.append(text)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "results" / "test_analysis"))
    parser.add_argument("--figures", default=str(ROOT / "results" / "figures"))
    return parser.parse_args()


def labels_of(file, rows):
    """A saved prediction file's labels, in the order of `rows`."""
    table = pd.read_csv(PREDICTIONS / f"{file}.csv", keep_default_na=False).set_index("instance_id")
    return table.loc[rows.instance_id, "label"].to_numpy()


def kind_of(gold, pred):
    if gold == NEG:
        return "MISSED_NEG"
    if pred == NEG:
        return "FALSE_NEG"
    if {gold, pred} == {"FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"}:
        return "DIRECTION"
    return "EQUIV_VS_ENTAIL"


def with_types(rows, tfidf):
    """rows plus the 13 features and the automatic type of the validation error analysis."""
    features = make_features(rows, tfidf)
    table = pd.concat([rows.reset_index(drop=True), features[ALL].reset_index(drop=True)], axis=1)
    table["suggested_type"] = [suggest_type(r) for r in table.itertuples()]
    return table


# ---------------------------------------------------------------- 1. the main system's errors

def main_errors(test, val, tfidf, out):
    test = with_types(test, tfidf)
    test["pred"] = labels_of(MAIN_FILE, test)
    single = np.array([labels_of(f, test) for f in SINGLE_FILES])
    test["n_single_wrong"] = (single != test.label.to_numpy()).sum(axis=0)
    test["o3_ensemble_joint_right"] = labels_of("o3_ensemble_joint", test) == test.label.to_numpy()

    # The E3 ensemble's probabilities for (A, B): how sure the model was (joint decoding starts from these).
    probs = []
    for seed in SEEDS:
        ids, p_ab, _ = read_probs(TEST / "deberta" / f"e3_seed{seed}" / "test_probabilities.csv")
        probs.append(pd.DataFrame(p_ab, index=ids, columns=LABELS).loc[test.instance_id].to_numpy())
    mean = np.mean(probs, axis=0)
    gold_index = test.label.map(LABELS.index).to_numpy()
    test["p_gold"] = mean[np.arange(len(test)), gold_index].round(3)
    test["p_pred"] = mean[np.arange(len(test)), test.pred.map(LABELS.index).to_numpy()].round(3)

    errors = test[test.pred != test.label].copy()
    errors["kind"] = [kind_of(g, p) for g, p in zip(errors.label, errors.pred)]
    errors = errors.join(nearest_neighbours(errors, load_all_rows()))
    columns = (["instance_id", "text1", "text2", "label", "pred", "kind", "suggested_type", "p_gold", "p_pred",
                "n_single_wrong", "o3_ensemble_joint_right", "in_train"]
               + [c for c in errors.columns if c.startswith("nn")])
    errors = errors.sort_values(["kind", "p_gold"])[columns].rename(columns={"label": "gold"})
    errors.to_csv(out / "main_errors.csv", index=False, lineterminator="\n")

    n = len(test)
    say(f"=== 1. The main system's test errors (E3 3-seed ensemble + joint decoding) ===")
    say(f"{len(errors)} of {n} rows wrong (accuracy {1 - len(errors) / n:.3f})")
    for kind, text in KIND_TEXT.items():
        say(f"   {kind:16s} {int((errors.kind == kind).sum()):3d}   {text}")
    say("\ngold (rows) x predicted (columns):")
    matrix = pd.crosstab(test.label, test.pred).reindex(index=LABELS, columns=LABELS, fill_value=0)
    say(matrix.rename(index=SHORT, columns=SHORT).to_string())
    sure = errors[errors.p_gold < 0.1]
    say(f"\nconfident errors (the model gave the gold label under 10%): {len(sure)} of {len(errors)}")
    say(f"wrong in all 9 single models as well: {int((errors.n_single_wrong == 9).sum())}; "
        f"wrong in at most 3 of them: {int((errors.n_single_wrong <= 3).sum())}")
    say(f"right in the O3 ensemble + joint decoding: {int(errors.o3_ensemble_joint_right.sum())} of {len(errors)}")
    in_train = test.in_train == "True"
    say(f"rows whose phrase pair is also in train: {int((errors.in_train == 'True').sum())} errors "
        f"of {int(in_train.sum())} rows")

    # The same automatic types for the main system on validation.
    val = with_types(val, tfidf)
    val["pred"] = pd.read_csv(VAL_MAIN / "predictions.csv", keep_default_na=False).set_index(
        "instance_id").loc[val.instance_id, "label"].to_numpy()
    rows = []
    for split, table in (("validation", val), ("test", test)):
        wrong = table.pred != table.label
        for kind in KIND_TEXT:
            share = (np.array([kind_of(g, p) for g, p in zip(table.label, table.pred)]) == kind) & wrong
            rows.append({"split": split, "group": "kind", "value": kind, "rows": "", "errors": int(share.sum()),
                         "share_of_errors": share.sum() / wrong.sum()})
        for value, part in table.groupby("suggested_type"):
            bad = int((part.pred != part.label).sum())
            rows.append({"split": split, "group": "suggested_type", "value": value, "rows": len(part),
                         "errors": bad, "share_of_errors": bad / wrong.sum(), "error_rate": bad / len(part)})
    types = pd.DataFrame(rows)
    types.to_csv(out / "error_types.csv", index=False, float_format="%.3f", lineterminator="\n")
    say("\nby automatic type (suggested_type: a rule on word overlap, not a judgement), validation -> test:")
    say(f"   {'type':34s} {'rows':>11s} {'errors':>11s} {'error rate':>15s}")
    sub = types[types.group == "suggested_type"].set_index(["value", "split"])
    for value in sorted(set(v for v, _ in sub.index)):
        cells = []
        for column, fmt in (("rows", "{:.0f}"), ("errors", "{:.0f}"), ("error_rate", "{:.0%}")):
            pair = [sub.loc[(value, s), column] if (value, s) in sub.index else np.nan
                    for s in ("validation", "test")]
            cells.append(" -> ".join("-" if pd.isna(x) else fmt.format(float(x)) for x in pair))
        say(f"   {value:34s} {cells[0]:>11s} {cells[1]:>11s} {cells[2]:>15s}")
    say(f"   {'all rows':34s} {f'{len(val)} -> {n}':>11s} "
        f"{f'{int((val.pred != val.label).sum())} -> {len(errors)}':>11s} "
        f"{f'{(val.pred != val.label).mean():.0%} -> {len(errors) / n:.0%}':>15s}")
    return test, val


# ---------------------------------------------------------------- 2. contradictions

def contradictions(test, out):
    """Reversible pairs whose two argmax labels contradict each other, and what joint decoding did."""
    partner = test.set_index("instance_id").reverse_pair_id.dropna()
    pairs = [(a, b) for a, b in partner.items() if a < b]
    text = test.set_index("instance_id")[["text1", "text2", "label"]]
    rows, counts = [], []
    for experiment in EXPERIMENTS:
        for system in [f"{experiment}_seed{s}" for s in SEEDS] + [f"{experiment}_ensemble"]:
            argmax = pd.read_csv(PREDICTIONS / f"{system}_argmax.csv").set_index("instance_id").label
            joint = pd.read_csv(PREDICTIONS / f"{system}_joint.csv").set_index("instance_id").label
            found = {"both right after joint decoding": 0, "consistent but wrong": 0, "NEGATIVE_OTHER both ways": 0}
            for a, b in pairs:
                if argmax[b] == REVERSE_LABEL[argmax[a]]:
                    continue
                gold_a, gold_b = text.label[a], text.label[b]
                if joint[a] == gold_a and joint[b] == gold_b:
                    outcome = "both right after joint decoding"
                elif joint[a] == joint[b] == NEG:
                    outcome = "NEGATIVE_OTHER both ways"
                else:
                    outcome = "consistent but wrong"
                found[outcome] += 1
                rows.append({"system": system, "text1": text.text1[a], "text2": text.text2[a],
                             "gold_ab": gold_a, "gold_ba": gold_b, "argmax_ab": argmax[a], "argmax_ba": argmax[b],
                             "joint_ab": joint[a], "joint_ba": joint[b],
                             "argmax_right_orders": int(argmax[a] == gold_a) + int(argmax[b] == gold_b),
                             "outcome": outcome})
            counts.append({"system": system, "contradicting": sum(found.values()), **found})
    table = pd.DataFrame(rows)
    table.to_csv(out / "contradictions.csv", index=False, lineterminator="\n")
    counts = pd.DataFrame(counts)

    say(f"\n=== 2. Contradictions: reversible pairs ({len(pairs)}) whose two argmax labels contradict ===")
    say("joint decoding leaves 0 contradictions in every system; what it made of each contradicting pair:")
    say(counts.to_string(index=False))
    say("\nexamples (E3 seeds and the E3 ensemble; gold, argmax and joint decoding for (A, B) / (B, A)):")
    short = {"EQUIVALENCE": "E", "FORWARD_ENTAILMENT": "F", "BACKWARD_ENTAILMENT": "B", NEG: "N"}
    e3 = table[table.system.str.startswith("e3")].drop_duplicates(["text1", "text2"])
    for r in e3.head(12).itertuples():
        say(f"   {r.text1!r} / {r.text2!r}: gold {short[r.gold_ab]}/{short[r.gold_ba]}, argmax "
            f"{short[r.argmax_ab]}/{short[r.argmax_ba]}, joint {short[r.joint_ab]}/{short[r.joint_ba]} "
            f"({r.outcome}; {r.system})")
    return counts


# ---------------------------------------------------------------- 3. figures

def save(fig, folder, name):
    path = Path(folder) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    say(f"saved {path}")


# Short names for the figures; (name in results/test/scores.csv, label).
POINTS = {"B0 majority": ("Majority", (7, 3), "left"), "B0 random (5 seeds)": ("Random", (7, -3), "left"),
          "B1 symmetric": ("Baseline 1, symmetric", (7, -3), "left"),
          "B1 all": ("Baseline 1, all features", (-7, 6), "right")}
PANELS = [  # one small panel per experiment: (title, [(argmax system, joint system, label, offset, alignment, marker)])
    ("E3", [("E3 (3 seeds)", "E3 + joint (3 seeds)", "single", (-7, 0), "right", "o"),
            ("E3 ensemble", "E3 ensemble + joint", "ensemble (main)", (7, -2), "left", "s")]),
    ("E4 (consistency loss)", [("E4 (3 seeds)", "E4 + joint (3 seeds)", "single", (-7, 0), "right", "o"),
                               ("E4 ensemble", "E4 ensemble + joint", "ensemble", (7, -2), "left", "s")]),
    ("O3 (NLI start)", [("O3 (3 seeds)", "O3 + joint (3 seeds)", "single", (-7, 0), "right", "o"),
                        ("O3 ensemble", "O3 ensemble + joint", "ensemble", (7, -2), "left", "s")]),
]


def plot_accuracy_vs_consistency(scores, folder):
    full = scores[scores.view.str.startswith("full")].pivot(index="system", columns="metric", values="mean")
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.4, 1, 1, 1]})
    fig.subplots_adjust(left=0.06, right=0.99, top=0.8, bottom=0.22, wspace=0.12)
    left, zoomed = axes[0], axes[1:]
    zoom = (0.81, 0.86, 0.835, 0.89)  # x0, x1, y0, y1 of the three small panels

    for name, (label, offset, align) in POINTS.items():
        x, y = full.loc[name, "weighted_f1"], full.loc[name, "hard_cons"]
        left.plot(x, y, "o", color=BASELINE, markersize=8, markeredgecolor="white", zorder=3)
        left.annotate(label, (x, y), xytext=offset, textcoords="offset points", ha=align, fontsize=8.5, color=INK_2)
    for _, arrows in PANELS:
        for a, j, *_ in arrows:
            left.plot(full.loc[a, "weighted_f1"], full.loc[a, "hard_cons"], "o", color=ARGMAX, markersize=6, zorder=3)
            left.plot(full.loc[j, "weighted_f1"], full.loc[j, "hard_cons"], "o", color=JOINT, markersize=6, zorder=3)
    left.add_patch(Rectangle((zoom[0], zoom[2]), zoom[1] - zoom[0], zoom[3] - zoom[2], fill=False,
                             edgecolor=INK_2, linewidth=0.8, linestyle="--", zorder=2))
    left.annotate("DeBERTa systems\n(enlarged on the right)", (zoom[0], zoom[3]), xytext=(-8, 6),
                  textcoords="offset points", ha="right", va="bottom", fontsize=8.5, color=INK_2)
    left.set_xlim(0, 1)
    left.set_ylim(-0.02, 1)
    left.set_title("All 16 systems")
    left.set_ylabel("HardCons (both orders right)")

    for ax, (title, arrows) in zip(zoomed, PANELS):
        for a, j, label, offset, align, marker in arrows:
            x0, y0 = full.loc[a, "weighted_f1"], full.loc[a, "hard_cons"]
            x1, y1 = full.loc[j, "weighted_f1"], full.loc[j, "hard_cons"]
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=2,
                        arrowprops={"arrowstyle": "-|>", "color": INK_2, "linewidth": 1, "shrinkA": 5, "shrinkB": 5})
            ax.plot(x0, y0, marker, color=ARGMAX, markersize=8, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            ax.plot(x1, y1, marker, color=JOINT, markersize=8, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            ax.annotate(label, (x0, y0), xytext=offset, textcoords="offset points", ha=align, va="center",
                        fontsize=8.5, color=INK, fontweight="bold" if "main" in label else "normal")
        ax.set_xlim(zoom[0], zoom[1])
        ax.set_ylim(zoom[2], zoom[3])
        ax.set_xticks([0.82, 0.84, 0.86])
        ax.set_title(title)
        if ax is not zoomed[0]:
            ax.tick_params(axis="y", labelleft=False)

    for ax in axes:
        ax.set_xlabel("Weighted F1 (accuracy)")
        ax.grid(color=GRID, linewidth=0.8, zorder=0)
    fig.legend(handles=[Line2D([], [], linestyle="none", marker="o", color=BASELINE, markersize=8, label="Baselines"),
                        Line2D([], [], linestyle="none", marker="o", color=ARGMAX, markersize=8,
                               label="DeBERTa, argmax in each reading order"),
                        Line2D([], [], linestyle="none", marker="o", color=JOINT, markersize=8,
                               label="DeBERTa + joint decoding"),
                        Line2D([], [], linestyle="none", marker="o", color=INK_2, markerfacecolor="none",
                               markersize=8, label="single models (mean of 3 seeds)"),
                        Line2D([], [], linestyle="none", marker="s", color=INK_2, markerfacecolor="none",
                               markersize=8, label="3-seed ensemble")],
               loc="upper left", bbox_to_anchor=(0.06, 0.995), ncol=5, frameon=False, handlelength=1.2)
    footnote(fig, "Test set: 660 rows, 277 reversible pairs. Each arrow is one system before (blue) and after "
                  "(orange) joint decoding: the same models, no retraining.\nThe 95% intervals are about ±0.035 "
                  "on both axes (results/test/scores.csv), so the DeBERTa systems overlap; the arrows are paired "
                  "comparisons.")
    save(fig, folder, "test_accuracy_vs_consistency.png")


def scorer_confusion(path):
    matrix = json.loads(Path(path).read_text(encoding="utf-8"))["classification"]["confusion_matrix"]
    return pd.DataFrame(matrix).T.reindex(index=LABELS, columns=LABELS).fillna(0).astype(int)  # gold x predicted


def plot_confusion(folder):
    panels = [(scorer_confusion(VAL_MAIN / "scores.json"), "Validation (436 rows)"),
              (scorer_confusion(TEST / "main_system" / "full" / "scores.json"), "Test (660 rows)")]
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.6))
    fig.subplots_adjust(left=0.14, right=0.99, top=0.86, bottom=0.2, wspace=0.12)
    for ax, (counts, title) in zip(axes, panels):
        shares = counts.div(counts.sum(axis=1), axis=0)
        for i, gold in enumerate(LABELS):
            for j, predicted in enumerate(LABELS):
                share = shares.loc[gold, predicted]
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=cmap(share), edgecolor="white", linewidth=2))
                ax.text(j + 0.5, i + 0.5, f"{share:.0%}\n({counts.loc[gold, predicted]})", ha="center", va="center",
                        fontsize=8.5, color="white" if share >= 0.6 else INK)
        ax.set_xlim(0, 4)
        ax.set_ylim(4, 0)
        ax.set_aspect("equal")
        ax.set_xticks(np.arange(4) + 0.5, [SHORT[label] for label in LABELS], fontsize=8.5)
        ax.set_yticks(np.arange(4) + 0.5, [SHORT[label] for label in LABELS] if ax is axes[0] else [], fontsize=8.5)
        ax.set_xlabel("Predicted label")
        ax.set_title(title)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Gold label")
    fig.suptitle("Main system (E3 3-seed ensemble + joint decoding)", x=0.14, ha="left", fontweight="bold",
                 fontsize=10.5)
    footnote(fig, "Each row is one gold label; the cells show where its rows went (share of the row, count).")
    save(fig, folder, "test_confusion.png")


DUMBBELL = ["E3 (3 seeds)", "E3 + joint (3 seeds)", "E4 (3 seeds)", "E4 + joint (3 seeds)", "O3 (3 seeds)",
            "O3 + joint (3 seeds)", "E3 ensemble", "E3 ensemble + joint", "E4 ensemble", "E4 ensemble + joint",
            "O3 ensemble", "O3 ensemble + joint"]
VAL_DOT, TEST_DOT = "#9c9c9c", BLUES[-1]


def plot_val_vs_test(folder):
    table = pd.read_csv(TEST / "val_vs_test.csv").set_index("system").loc[DUMBBELL]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.84, bottom=0.16, wspace=0.08)
    y = np.arange(len(DUMBBELL))
    for ax, (metric, title) in zip(axes, (("weighted_f1", "Weighted F1"), ("hard_cons", "HardCons"))):
        val, test = table[f"val_{metric}"].to_numpy(), table[f"test_{metric}"].to_numpy()
        ax.hlines(y, np.minimum(val, test), np.maximum(val, test), color=AXIS, linewidth=2, zorder=1)
        ax.plot(val, y, "o", color=VAL_DOT, markerfacecolor="white", markeredgewidth=1.8, markersize=7, zorder=2)
        ax.plot(test, y, "o", color=TEST_DOT, markersize=7, zorder=3)
        for row, value in zip(y, test):
            ax.text(0.905, row, f"{value:.3f}", ha="right", va="center", fontsize=8, color=INK_2)
        ax.set_xlim(0.8, 0.91)
        ax.set_title(title)
        ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
        ax.axhline(5.5, color=AXIS, linewidth=0.8)  # single models above, ensembles below
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    labels = [name.replace(" (3 seeds)", ", single") for name in DUMBBELL]
    labels = [label + " (main)" if label == "E3 ensemble + joint" else label for label in labels]
    axes[0].set_yticks(y, labels)
    axes[0].tick_params(axis="y", labelcolor=INK)
    for tick in axes[0].get_yticklabels():
        if tick.get_text().endswith("(main)"):
            tick.set_fontweight("bold")
    axes[0].invert_yaxis()
    fig.legend(handles=[Line2D([], [], linestyle="none", marker="o", color=VAL_DOT, markerfacecolor="white",
                               markeredgewidth=1.8, markersize=7, label="Validation (436 rows)"),
                        Line2D([], [], linestyle="none", marker="o", color=TEST_DOT, markersize=7,
                               label="Test (660 rows), value at right")],
               loc="upper left", bbox_to_anchor=(0.2, 0.995), ncol=2, frameon=False, handlelength=1.2)
    footnote(fig, "Single models: mean of 3 seeds. The validation scores chose the main system; "
                  "the test scores were computed once, afterwards.")
    save(fig, folder, "val_vs_test.png")


# ---------------------------------------------------------------- main

def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not (TEST / "SCORED.json").exists():
        raise SystemExit("Run src/score_test.py first: this script only describes the saved test results.")
    style()
    test = read_reference(PROCESSED_DIR / "test.csv").reset_index(drop=True)
    val = read_reference(VAL_REFERENCE).reset_index(drop=True)
    train_part = read_reference(PROCESSED_DIR / "train_part.csv")
    tfidf = fit_tfidf(pd.concat([train_part.text1, train_part.text2]))  # as in src/error_analysis.py

    main_errors(test, val, tfidf, out)
    contradictions(test, out)
    say("\n=== 3. Figures ===")
    plot_accuracy_vs_consistency(pd.read_csv(TEST / "scores.csv"), args.figures)
    plot_confusion(args.figures)
    plot_val_vs_test(args.figures)
    (out / "report.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    say(f"saved {out / 'main_errors.csv'}, error_types.csv, contradictions.csv and report.txt")
    say("Description only (protocol, section 6): nothing is changed because of it.")


if __name__ == "__main__":
    main()
