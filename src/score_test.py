"""E6, part 2: score the test set ONCE, exactly as fixed in docs/test_protocol.md (laptop, no GPU).

Run it after src/predict_test.py (notebooks/07_predict_test.ipynb) and after unzipping
test_predictions.zip into results/test/, so that results/test/deberta/<run>/ holds
test_probabilities.csv and run_info.json for all 9 models. From the project root:
    python src/score_test.py

What it does, in order:
  1. Checks before anything is scored:
     - the protocol is committed with no uncommitted changes, and the test has not been scored yet
       (results/test/SCORED.json);
     - the test file holds the official reference rows unchanged;
     - every model passed its validation check and was run from code that already contained the
       protocol, and every test row has exactly one set of probabilities.
  2. Rebuilds the baselines exactly as for validation (train_part only, C from validation). Before
     predicting the test set, it checks that the same code gives the saved validation predictions.
  3. Decodes the 12 DeBERTa systems from the saved test probabilities: argmax and joint decoding,
     single seeds and 3-seed ensembles (plain mean). The baselines see only text1 and text2; the
     DeBERTa systems only their own probabilities. Labels are used for scoring only.
  4. Scores all 16 systems with the official scorer, on the full test set (660 rows) and on the clean
     view (644 rows). Paired bootstrap intervals (5,000 resamples, seed 0), and the comparisons of
     section 4 of the protocol, each with the verdict of its claim rule (section 5).
  5. Writes everything to results/test/, then SCORED.json. With SCORED.json present it refuses to run
     again. The protocol's only exception is a bug, meaning code that does not do what the protocol
     says. Then: python src/score_test.py --rescore-reason "what the bug was"
     The reason is kept in SCORED.json. Write it in the protocol's log too.

Outputs in results/test/:
  predictions/<file>.csv      every system's predictions in the official format (instance_id, label)
  scores.csv                  every system and metric: mean, std over seeds, 95% interval, both views
  per_file_scores.csv         every prediction file: all metrics, contradicting and N/N pairs
  comparisons.csv             every comparison and metric: difference, interval, seeds, verdict
  val_vs_test.csv             validation and test scores side by side
  main_system/full/, clean/   the official scorer's own output for the main system
  report.txt                  everything printed
  SCORED.json                 the marker that the test was scored, with the time and commit
"""
import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bootstrap_ci import NEG, REVERSE_INDEX, Structure, draw_counts, interval, system_metrics
from common import LABELS, PROCESSED_DIR, RAW_DIR, REFERENCE_COLUMNS, ROOT, read_reference
from evalutil import NAMES, decode, official_report, read_probs, report_metrics
from features import ALL, SYMMETRIC, fit_tfidf, make_features
from scoring import RESULTS_TABLE, VAL_REFERENCE, score

TEST_DIR = ROOT / "results" / "test"
PROTOCOL = ROOT / "docs" / "test_protocol.md"
RAW_TEST = RAW_DIR / "dico_nli_dev_track1_reference.csv"
TEXT_COLUMNS = ["instance_id", "text1", "text2"]  # all a system may see

# Section 2 of the protocol: the frozen systems.
EXPERIMENTS = ("e3", "e4", "o3")
SEEDS = (13, 42, 2027)
RUNS = [f"{experiment}_seed{seed}" for experiment in EXPERIMENTS for seed in SEEDS]
B0_SEEDS = [0, 1, 2, 3, 4]
B1 = {"symmetric": (SYMMETRIC, 0.01), "all": (ALL, 1.0)}  # features and the C chosen on validation
MAIN = "E3 ensemble + joint"
ORDER = ["B0 majority", "B0 random (5 seeds)", "B1 symmetric", "B1 all",
         "E3 (3 seeds)", "E3 + joint (3 seeds)", "E4 (3 seeds)", "E4 + joint (3 seeds)",
         "O3 (3 seeds)", "O3 + joint (3 seeds)", "E3 ensemble", "E3 ensemble + joint",
         "E4 ensemble", "E4 ensemble + joint", "O3 ensemble", "O3 ensemble + joint"]
# The same systems in results/validation_scores.csv
VAL_NAMES = dict(zip(ORDER, [
    "Baseline 0: majority", "Baseline 0: random", "Baseline 1: symmetric features", "Baseline 1: all features",
    "DeBERTa-v3-base (E3)", "DeBERTa-v3-base (E3) + joint decoding",
    "DeBERTa-v3-base + consistency loss (E4)", "DeBERTa-v3-base + consistency loss (E4) + joint decoding",
    "NLI-pretrained DeBERTa-v3-base (O3)", "NLI-pretrained DeBERTa-v3-base (O3) + joint decoding",
    "DeBERTa-v3-base (E3), 3-seed ensemble", "DeBERTa-v3-base (E3), 3-seed ensemble + joint decoding",
    "DeBERTa-v3-base + consistency loss (E4), 3-seed ensemble",
    "DeBERTa-v3-base + consistency loss (E4), 3-seed ensemble + joint decoding",
    "NLI-pretrained DeBERTa-v3-base (O3), 3-seed ensemble",
    "NLI-pretrained DeBERTa-v3-base (O3), 3-seed ensemble + joint decoding"]))

# Section 4 of the protocol: (question, A, B, metrics read first). Each is A minus B.
WF1, SOFT, HARD, NF1 = "weighted_f1", "soft_cons", "hard_cons", "f1_NEGATIVE_OTHER"
COMPARISONS = [
    ("RQ1: directional features", "B1 all", "B1 symmetric", [WF1, HARD]),
    ("RQ1: cross-encoder vs features", "E3 (3 seeds)", "B1 all", [WF1, SOFT, HARD]),
    ("RQ2: consistency loss", "E4 (3 seeds)", "E3 (3 seeds)", [HARD, SOFT, WF1]),
    ("RQ3: joint decoding", "E3 + joint (3 seeds)", "E3 (3 seeds)", [HARD, WF1]),
    ("RQ3 on E4", "E4 + joint (3 seeds)", "E4 (3 seeds)", [HARD, WF1]),
    ("Extra: averaging the seeds", "E3 ensemble", "E3 (3 seeds)", [WF1, HARD, NF1]),
    ("Extra: main system vs single model", "E3 ensemble + joint", "E3 (3 seeds)", [WF1, HARD, NF1]),
    ("Extra: joint decoding on the ensemble", "E3 ensemble + joint", "E3 ensemble", [HARD]),
    ("Extra: NLI start", "O3 (3 seeds)", "E3 (3 seeds)", [WF1, HARD, NF1]),
    ("Extra: E4 recipe", "E4 ensemble + joint", "E3 ensemble + joint", [WF1, HARD]),
    ("Extra: O3 recipe", "O3 ensemble + joint", "E3 ensemble + joint", [WF1, HARD]),
]
SHOWN = [WF1, SOFT, HARD, NF1]
SHORT = {WF1: "wF1", SOFT: "SoftCons", HARD: "HardCons", NF1: "N F1"}

LINES = []  # everything printed, saved as report.txt at the end


def say(text=""):
    print(text)
    LINES.append(text)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred-dir", default=str(TEST_DIR / "deberta"),
                        help="the folder with one sub-folder per model, from src/predict_test.py")
    parser.add_argument("--test-file", default=str(PROCESSED_DIR / "test.csv"))
    parser.add_argument("--out", default=str(TEST_DIR))
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rescore-reason", default="",
                        help="only to score again after fixing a bug (protocol, section 8): what the bug was")
    return parser.parse_args()


def git(*args):
    """Run a git command in the project; None if git cannot be run."""
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    except OSError:
        return None


def protocol_committed():
    """True if docs/test_protocol.md is in git with no uncommitted changes; None if git cannot be run."""
    tracked, changed = git("ls-files", "--error-unmatch", str(PROTOCOL)), git("status", "--porcelain", "--", str(PROTOCOL))
    if tracked is None or changed is None:
        return None
    return tracked.returncode == 0 and not changed.stdout.strip()


def head_commit():
    result = git("rev-parse", "HEAD")
    return result.stdout.strip() if result is not None and result.returncode == 0 else "unknown"


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- 1. checks and inputs

def check_reference(test, test_file):
    missing = [c for c in REFERENCE_COLUMNS + ["in_train"] if c not in test.columns]
    if missing:
        raise SystemExit(f"{test_file} lacks the columns {missing}")
    if test.label.isna().any() or not test.label.isin(LABELS).all():
        raise SystemExit(f"{test_file} has a missing or unknown label")
    if not test.in_train.isin(["True", "False"]).all():
        raise SystemExit(f"{test_file}: in_train must be True or False")
    seen = set(read_reference(PROCESSED_DIR / "train_part.csv").instance_id) | \
        set(read_reference(VAL_REFERENCE).instance_id)
    if seen & set(test.instance_id):
        raise SystemExit("a test instance_id is also a training or validation instance_id: stop and check the files")
    if Path(test_file).resolve() == (PROCESSED_DIR / "test.csv").resolve():
        official = read_reference(RAW_TEST)[REFERENCE_COLUMNS].reset_index(drop=True)
        if not official.equals(test[REFERENCE_COLUMNS].reset_index(drop=True)):
            raise SystemExit(f"{test_file} differs from the official {RAW_TEST.name}")
        say(f"the test file holds the {len(test)} official reference rows, unchanged")


def load_probabilities(pred_dir, test_ids, test_file):
    """p(A, B) and p(B, A) of every model, in the order of the test rows, after the checks of step 1."""
    probs, local_hash, other_bytes = {}, file_sha256(test_file), []
    for run in RUNS:
        folder = Path(pred_dir) / run
        if not (folder / "run_info.json").exists():
            raise SystemExit(f"{folder / 'run_info.json'} is missing. Unzip test_predictions.zip into results/test/ "
                             "(all 9 models are needed: nothing is substituted).")
        info = json.loads((folder / "run_info.json").read_text(encoding="utf-8"))
        if not info["validation_check"]["passed"]:
            raise SystemExit(f"{run} failed its validation check: per the protocol it is not used")
        found = git("cat-file", "-e", f"{info['code_commit']}:docs/test_protocol.md")
        if found is not None and found.returncode != 0:
            raise SystemExit(f"{run} was predicted by commit {info['code_commit'][:7]}, which does not contain "
                             "docs/test_protocol.md (or is unknown here: run git pull first)")
        if info["test_file_sha256"] != local_hash:
            other_bytes.append(run)
        ids, p_ab, p_ba = read_probs(folder / "test_probabilities.csv")
        if len(ids) != len(test_ids) or set(ids) != set(test_ids):
            raise SystemExit(f"{run}: the probabilities do not cover exactly the {len(test_ids)} test rows")
        for p in (p_ab, p_ba):
            if not np.isfinite(p).all() or np.abs(p.sum(axis=1) - 1).max() > 1e-4:
                raise SystemExit(f"{run}: the probabilities of a row do not sum to 1")
        order = pd.Index(ids).get_indexer(test_ids)
        probs[run] = (p_ab[order], p_ba[order])
    if other_bytes:
        say(f"note: {len(other_bytes)} model(s) were predicted from a test.csv whose bytes differ from this one "
            "(e.g. another pandas version). Both come from the same pinned official data, and the rows are "
            "matched by instance_id.")
    say(f"all {len(RUNS)} models: validation check passed, predicted by code that contains the protocol, "
        f"one set of probabilities per test row")
    return probs


# ---------------------------------------------------------------- 2. baselines

def same_as_saved(name, val, labels, saved_path):
    saved = pd.read_csv(saved_path, keep_default_na=False)
    mine = dict(zip(val.instance_id, labels))
    if len(saved) != len(val) or any(mine.get(i) != label for i, label in zip(saved.instance_id, saved.label)):
        raise SystemExit(f"{name}: this code does not reproduce the saved validation predictions in "
                         f"{saved_path}. Stop and check before scoring the test set.")


def new_model(c):
    """The same model as src/baseline1.py."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=5000))


def baseline_predictions(texts):
    """Baselines 0 and 1, trained exactly as for validation. texts: instance_id, text1, text2 only."""
    train = read_reference(PROCESSED_DIR / "train_part.csv")
    val = read_reference(VAL_REFERENCE)
    counts = train.label.value_counts().reindex(LABELS, fill_value=0)
    rates = (counts / counts.sum()).to_numpy()
    majority = max(LABELS, key=lambda label: counts[label])  # the tie FORWARD/BACKWARD goes to FORWARD
    results = ROOT / "results"
    systems = {}

    same_as_saved("B0 majority", val, [majority] * len(val), results / "baseline0" / "majority" / "predictions.csv")
    systems["B0 majority"] = {"b0_majority": [majority] * len(texts)}
    files = {}
    for seed in B0_SEEDS:
        same_as_saved(f"B0 random seed {seed}", val, np.random.default_rng(seed).choice(LABELS, size=len(val), p=rates),
                      results / "baseline0" / f"random_seed{seed}" / "predictions.csv")
        files[f"b0_random_seed{seed}"] = np.random.default_rng(seed).choice(LABELS, size=len(texts), p=rates)
    systems["B0 random (5 seeds)"] = files

    grid = pd.read_csv(results / "baseline1" / "c_grid.csv")
    tfidf = fit_tfidf(pd.concat([train.text1, train.text2]).unique())  # train_part text only
    x_train, x_val, x_test = make_features(train, tfidf), make_features(val, tfidf), make_features(texts, tfidf)
    for name, (columns, c) in B1.items():
        chosen = float(grid.loc[grid[grid.features == name].selection.idxmax(), "C"])
        if chosen != c:
            raise SystemExit(f"B1 {name}: c_grid.csv chooses C={chosen:g}, the protocol says C={c:g}")
        model = new_model(c).fit(x_train[columns], train.label)
        same_as_saved(f"B1 {name}", val, model.predict(x_val[columns]),
                      results / "baseline1" / f"{name}_features" / "predictions.csv")
        systems[f"B1 {name}"] = {f"b1_{name}": model.predict(x_test[columns])}
    say("baselines refit on train_part: each reproduces its saved validation predictions exactly")
    return systems


# ---------------------------------------------------------------- 3. DeBERTa systems

def deberta_predictions(probs):
    systems = {}
    for experiment in EXPERIMENTS:
        name, runs = experiment.upper(), [f"{experiment}_seed{seed}" for seed in SEEDS]
        for mode, suffix in (("argmax", ""), ("joint", " + joint")):
            systems[f"{name}{suffix} (3 seeds)"] = {
                f"{run}_{mode}": NAMES[decode(*probs[run], mode)] for run in runs}
        p_ab = np.mean([probs[run][0] for run in runs], axis=0)  # the plain mean: no weights
        p_ba = np.mean([probs[run][1] for run in runs], axis=0)
        systems[f"{name} ensemble"] = {f"{experiment}_ensemble_argmax": NAMES[decode(p_ab, p_ba, "argmax")]}
        systems[f"{name} ensemble + joint"] = {f"{experiment}_ensemble_joint": NAMES[decode(p_ab, p_ba, "joint")]}
    return systems


# ---------------------------------------------------------------- 4. scoring

def verdict(low, high, seed_diffs, both_multi):
    """The claim rule of section 5 of the protocol."""
    if low <= 0 <= high:
        return "no measurable difference"
    better = low > 0
    if both_multi and not all((d > 0) if better else (d < 0) for d in seed_diffs):
        return "difference not stable across seeds"
    return "A better" if better else "A worse"


def cell(mean, std, low, high):
    spread = f" ± {std:.3f}" if not np.isnan(std) else "        "
    return f"{mean:.3f}{spread} [{low:.3f}, {high:.3f}]"


def score_view(view, reference, systems, args, out):
    structure = Structure(reference)
    counts = draw_counts(structure, args.n_boot, args.seed)  # the same resamples for every system: paired
    ones = np.ones((1, structure.n_units))
    n_pairs = len(structure.pair_first)
    say(f"\n=== {view}: {len(reference)} rows = {n_pairs} reversible pairs + {len(reference) - 2 * n_pairs} "
        f"rows without a partner; {args.n_boot} resamples ===")

    per_file, summary, boot, by_file = [], [], {}, {}
    for name, files in systems.items():
        preds, metrics = [], []
        for file, table in files.items():
            subset = table.set_index("instance_id").loc[reference.instance_id].reset_index()
            pred = structure.array(subset)
            official = report_metrics(official_report(reference, subset))
            mine = structure.metrics(pred, ones)
            for metric, value in mine.items():
                if abs(official[metric] - value[0]) > 1e-9:
                    raise SystemExit(f"{file}: {metric} differs from the official scorer. Stopping.")
            first, second = pred[structure.pair_first], pred[structure.pair_second]
            per_file.append({"view": view, "system": name, "file": file, **official, "pairs": n_pairs,
                             "pairs_contradicting": int((second != REVERSE_INDEX[first]).sum()),
                             "pairs_both_negative": int(((first == NEG) & (second == NEG)).sum())})
            preds.append(pred)
            metrics.append(official)
        by_file[name] = metrics
        boot[name] = system_metrics(structure, preds, counts)
        for metric in boot[name]:
            values = [m[metric] for m in metrics]
            low, high = interval(boot[name][metric])
            summary.append({"view": view, "system": name, "files": len(values), "metric": metric,
                            "mean": float(np.mean(values)),
                            "std": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
                            "low": low, "high": high})
    summary = pd.DataFrame(summary)

    say("mean over the prediction files (± std over seeds), [95% interval]; the official scorer's numbers")
    width = max(len(name) for name in systems)
    say(f"{'system':{width}s} files  " + "".join(f"{SHORT[m]:^32s}" for m in SHOWN))
    for name in systems:
        sub = summary[summary.system == name].set_index("metric")
        cells = [cell(sub["mean"][m], sub["std"][m], sub.low[m], sub.high[m]) for m in SHOWN]
        marker = "   <- main system" if name == MAIN else ""
        say(f"{name:{width}s} {len(systems[name]):5d}  " + "".join(f"{c:^32s}" for c in cells) + marker)

    rows = []
    say("\nComparisons fixed in advance (A - B): difference [95% interval], difference per seed, verdict")
    for question, a, b, read_first in COMPARISONS:
        multi_a, multi_b = len(by_file[a]) > 1, len(by_file[b]) > 1
        say(f"\n{question}:  {a}  -  {b}")
        for metric in boot[a]:
            diff = float(np.mean([m[metric] for m in by_file[a]]) - np.mean([m[metric] for m in by_file[b]]))
            low, high = interval(boot[a][metric] - boot[b][metric])
            if multi_a and multi_b:  # seed s of A against seed s of B
                seed_diffs = [ma[metric] - mb[metric] for ma, mb in zip(by_file[a], by_file[b])]
            elif multi_a or multi_b:  # one system against each seed of the other: shown, not used by the rule
                seed_diffs = [ma[metric] - mb[metric] for ma in by_file[a] for mb in by_file[b]]
            else:
                seed_diffs = []
            result = verdict(low, high, seed_diffs, multi_a and multi_b)
            rows.append({"view": view, "question": question, "a": a, "b": b, "metric": metric,
                         "read_first": metric in read_first, "diff": diff, "low": low, "high": high,
                         "share_a_better": float((boot[a][metric] > boot[b][metric]).mean()),
                         "seed_diffs": " ".join(f"{d:+.3f}" for d in seed_diffs), "verdict": result})
            if metric in read_first:
                seeds = f"  per seed {' '.join(f'{d:+.3f}' for d in seed_diffs)}" if seed_diffs else ""
                say(f"   {SHORT.get(metric, metric):9s} {diff:+.3f} [{low:+.3f}, {high:+.3f}]{seeds}  -> {result}")

    # The official scorer's own output for the main system (with the confusion matrix).
    with tempfile.TemporaryDirectory() as tmp:
        reference_path = Path(tmp) / "reference.csv"
        reference[REFERENCE_COLUMNS].to_csv(reference_path, index=False, lineterminator="\n")
        table = next(iter(systems[MAIN].values()))
        subset = table.set_index("instance_id").loc[reference.instance_id].reset_index()
        score(subset, out / "main_system" / ("full" if view.startswith("full") else "clean"), reference=reference_path)
    return summary, pd.DataFrame(per_file), pd.DataFrame(rows)


def validation_table(test_summary):
    """Validation (results/validation_scores.csv) and test (full view) side by side."""
    val = pd.read_csv(RESULTS_TABLE).set_index("system")
    full = test_summary[test_summary.view.str.startswith("full")]
    rows = []
    for name in ORDER:
        sub = full[full.system == name].set_index("metric")["mean"]
        row = {"system": name}
        for metric in (WF1, SOFT, HARD):
            row[f"val_{metric}"] = float(val.loc[VAL_NAMES[name], metric])
            row[f"test_{metric}"] = float(sub[metric])
        rows.append(row)
    table = pd.DataFrame(rows)
    say("\nValidation (436 rows) against test (660 rows), mean over seeds:")
    say(f"{'system':22s}  {'wF1 val -> test':>17s}  {'SoftCons val -> test':>21s}  {'HardCons val -> test':>21s}")
    for row in rows:
        say(f"{row['system']:22s}  " + "  ".join(
            f"{row[f'val_{m}']:.3f} -> {row[f'test_{m}']:.3f}".rjust(w) for m, w in ((WF1, 17), (SOFT, 21), (HARD, 21))))
    return table


# ---------------------------------------------------------------- main

def main():
    args = parse_args()
    out = Path(args.out)
    marker = out / "SCORED.json"
    history = []
    if marker.exists():
        history = json.loads(marker.read_text(encoding="utf-8"))["history"]
        if not args.rescore_reason:
            raise SystemExit(f"The test set was already scored ({history[-1]['time']}). The results are in {out} "
                             "(report.txt). Scoring again is only for a bug fix (protocol, section 8): "
                             'python src/score_test.py --rescore-reason "what the bug was"')
    if not PROTOCOL.exists() or protocol_committed() is False:
        raise SystemExit("Commit docs/test_protocol.md first (with no uncommitted changes).")

    say(f"Scoring the test set once, as fixed in docs/test_protocol.md (code commit {head_commit()[:7]})")
    if args.rescore_reason:
        say(f"RESCORING after a bug fix: {args.rescore_reason}")
    test = read_reference(args.test_file).reset_index(drop=True)
    check_reference(test, args.test_file)
    probs = load_probabilities(args.pred_dir, list(test.instance_id), args.test_file)

    texts = test[TEXT_COLUMNS]  # the systems are built from these columns only
    systems = {**baseline_predictions(texts), **deberta_predictions(probs)}
    systems = {name: {file: pd.DataFrame({"instance_id": texts.instance_id, "label": labels})
                      for file, labels in systems[name].items()} for name in ORDER}
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    for files in systems.values():
        for file, table in files.items():
            table.to_csv(out / "predictions" / f"{file}.csv", index=False, lineterminator="\n")
    say(f"{sum(len(f) for f in systems.values())} prediction files for {len(systems)} systems written to "
        f"{out / 'predictions'}")

    views = {"full test set": test,
             "clean view (phrase pairs also in train removed)": test[test.in_train == "False"]}
    results = [score_view(view, frame[REFERENCE_COLUMNS].reset_index(drop=True), systems, args, out)
               for view, frame in views.items()]
    summary, per_file, comparisons = (pd.concat(parts, ignore_index=True) for parts in zip(*results))
    table = validation_table(summary)

    summary.to_csv(out / "scores.csv", index=False, float_format="%.4f", lineterminator="\n")
    per_file.to_csv(out / "per_file_scores.csv", index=False, float_format="%.4f", lineterminator="\n")
    comparisons.to_csv(out / "comparisons.csv", index=False, float_format="%.4f", lineterminator="\n")
    table.to_csv(out / "val_vs_test.csv", index=False, float_format="%.4f", lineterminator="\n")
    say(f"\nsaved scores.csv, per_file_scores.csv, comparisons.csv, val_vs_test.csv and main_system/ in {out}")
    say("The intervals cover test-set sampling; the ± and the per-seed differences show the seed variation.")
    say("Report these numbers as they are (protocol, sections 5 and 9). Nothing is changed because of them.")
    (out / "report.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")

    history.append({"time": time.strftime("%Y-%m-%d %H:%M"), "code_commit": head_commit(),
                    "n_boot": args.n_boot, "seed": args.seed, "reason": args.rescore_reason or "first scoring"})
    marker.write_text(json.dumps({"history": history}, indent=2) + "\n", encoding="utf-8")  # last: marks it done


if __name__ == "__main__":
    main()
