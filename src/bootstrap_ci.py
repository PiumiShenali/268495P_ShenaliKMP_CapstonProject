"""Step 2a: bootstrap confidence intervals and paired differences (no GPU, no training).

Which differences between systems are real, and which are noise? The validation set has only
184 reversible pairs, so one HardCons pair is 0.005 and most gaps in results/README.md are
smaller than the noise. This script resamples the validation set many times and reports:
  - a 95% interval for every score of every system;
  - for each comparison A - B, the mean difference, its 95% interval, and the share of
    resamples in which A beats B. If the interval contains 0, the gap is not established.

How the resampling works
  - The unit of resampling is a reversible PAIR (both directions together) or a single
    NEGATIVE_OTHER row, never a lone row. Resampling rows would split (A, B) from (B, A) and
    make HardCons look more certain than it is.
  - Every system is scored on the same resamples, so differences are paired.
  - A "system" can be several prediction files (e.g. the 3 seeds): each metric is the mean
    over the files, computed on each resample. The interval then covers test-set sampling
    only. It does not include seed-to-seed variation; that stays in the ± of the results table.
  - The metrics are computed in memory with the same formulas as the official scorer. The
    script checks this on every system's real predictions before it bootstraps.

Run from the project root, after src/ensemble.py:
    python src/bootstrap_ci.py                       # the validation systems of results/README.md
    python src/bootstrap_ci.py --n-boot 10000

Any other predictions (for example the cross-validation predictions of src/summarise_cv.py):
    python src/bootstrap_ci.py --reference results/cv/e3_cv/reference.csv \
        --system "E3=results/cv/e3_cv/oof_predictions.csv" \
        --system "B1=results/cv/b1_cv/oof_predictions.csv" --compare "B1,E3" --out results/bootstrap_cv
(--system takes NAME=path[,path...] and each path may contain * wildcards; --compare A,B means A minus B.)
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from common import LABEL2ID, LABELS, REVERSE_LABEL, ROOT, read_reference
from evalutil import official_report, report_metrics
from scoring import VAL_REFERENCE

RESULTS = ROOT / "results"
NEG = LABEL2ID["NEGATIVE_OTHER"]
REVERSE_INDEX = np.array([LABEL2ID[REVERSE_LABEL[label]] for label in LABELS])
SHOWN = ["weighted_f1", "soft_cons", "hard_cons", "selection", "f1_NEGATIVE_OTHER", "macro_f1"]

# The validation systems of results/README.md: name -> files relative to results/.
SYSTEMS = {
    "E3 (3 seeds)": "deberta/e3_seed*/predictions.csv",
    "E3 + joint (3 seeds)": "joint_decoding/e3_seed*/predictions.csv",
    "E3 ensemble": "ensemble/e3_argmax/predictions.csv",
    "E3 ensemble + joint": "ensemble/e3_joint/predictions.csv",
    "E4 (3 seeds)": "deberta/e4_seed*/predictions.csv",
    "E4 + joint (3 seeds)": "joint_decoding/e4_seed*/predictions.csv",
    "E4 ensemble + joint": "ensemble/e4_joint/predictions.csv",
    "O3 (3 seeds)": "deberta/o3_seed*/predictions.csv",
    "O3 + joint (3 seeds)": "joint_decoding/o3_seed*/predictions.csv",
    "O3 ensemble + joint": "ensemble/o3_joint/predictions.csv",
}
# (A, B): the difference A - B is estimated.
COMPARISONS = [
    ("E3 + joint (3 seeds)", "E3 (3 seeds)"),       # RQ3: does joint decoding help?
    ("E4 (3 seeds)", "E3 (3 seeds)"),               # RQ2: does the consistency loss help?
    ("O3 (3 seeds)", "E3 (3 seeds)"),               # does the NLI start help?
    ("E3 ensemble", "E3 (3 seeds)"),                # does averaging the seeds help?
    ("E3 ensemble + joint", "E3 (3 seeds)"),        # the best simple recipe against a single E3 model
    ("E3 ensemble + joint", "E3 ensemble"),
    ("E4 ensemble + joint", "E3 ensemble + joint"),
    ("O3 ensemble + joint", "E3 ensemble + joint"),
]


class Structure:
    """What the bootstrap needs from a reference file: gold labels, resampling units, pairs."""

    def __init__(self, reference):
        self.ids = reference.instance_id.tolist()
        self.n = len(self.ids)
        position = {instance_id: k for k, instance_id in enumerate(self.ids)}
        self.gold = reference.label.map(LABEL2ID).to_numpy()
        unit = np.full(self.n, -1)
        pairs, n_units = [], 0
        for i, partner in enumerate(reference.reverse_pair_id):
            if unit[i] >= 0:
                continue
            j = position.get(partner) if isinstance(partner, str) else None
            if j is None:  # a NEGATIVE_OTHER row on its own
                unit[i] = n_units
            else:  # a reversible pair: both rows are one unit
                unit[i] = unit[j] = n_units
                pairs.append((i, j, n_units))
            n_units += 1
        self.unit_of_row, self.n_units = unit, n_units
        self.pair_first = np.array([p[0] for p in pairs])
        self.pair_second = np.array([p[1] for p in pairs])
        self.unit_of_pair = np.array([p[2] for p in pairs])

    def array(self, predictions):
        """Predicted label indices, in the order of the reference rows."""
        table = predictions if isinstance(predictions, pd.DataFrame) else pd.read_csv(predictions, keep_default_na=False)
        by_id = dict(zip(table.instance_id, table.label))
        missing = [i for i in self.ids if i not in by_id]
        if missing or len(by_id) != self.n:
            raise SystemExit(f"predictions and reference list different rows (e.g. missing {missing[:3]})")
        return np.array([LABEL2ID[by_id[i]] for i in self.ids])

    def metrics(self, pred, counts):
        """All metrics for one prediction vector on many resamples at once.

        counts: (B, n_units), how often each unit is drawn in each resample (all ones = the data
        as it is). Returns {name: array of B values}. Same formulas as the official scorer.
        """
        counts = np.asarray(counts, dtype=float)
        weights = counts[:, self.unit_of_row]  # (B, rows)
        onehot = np.zeros((self.n, 16))
        onehot[np.arange(self.n), self.gold * 4 + pred] = 1
        confusion = (weights @ onehot).reshape(-1, 4, 4)  # gold x predicted
        tp = np.einsum("bii->bi", confusion)
        support, predicted = confusion.sum(axis=2), confusion.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            precision = np.where(predicted > 0, tp / predicted, 0.0)
            recall = np.where(support > 0, tp / support, 0.0)
            f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
        total = support.sum(axis=1)
        present = support > 0
        out = {"weighted_f1": (support / total[:, None] * f1).sum(axis=1),
               "macro_f1": (f1 * present).sum(axis=1) / present.sum(axis=1),
               "accuracy": tp.sum(axis=1) / total}

        first, second = pred[self.pair_first], pred[self.pair_second]
        soft_ok = (first != NEG) & (second == REVERSE_INDEX[first])
        hard_ok = (first == self.gold[self.pair_first]) & (second == self.gold[self.pair_second])
        pair_weights = counts[:, self.unit_of_pair]
        pairs = pair_weights.sum(axis=1)
        out["soft_cons"] = pair_weights @ soft_ok / pairs
        out["hard_cons"] = pair_weights @ hard_ok / pairs
        out["selection"] = (out["weighted_f1"] + out["hard_cons"]) / 2
        for k, label in enumerate(LABELS):
            out[f"f1_{label}"] = f1[:, k]
        return out


def draw_counts(structure, n_boot, seed):
    """(n_boot, n_units): each row is one bootstrap resample of the units."""
    rng = np.random.default_rng(seed)
    n = structure.n_units
    return rng.multinomial(n, np.full(n, 1 / n), size=n_boot)


def system_metrics(structure, preds, counts):
    """The mean over a system's prediction vectors (its seeds) of every metric."""
    runs = [structure.metrics(p, counts) for p in preds]
    return {name: np.mean([run[name] for run in runs], axis=0) for name in runs[0]}


def interval(values, level=0.95):
    low, high = np.percentile(values, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(low), float(high)


def system_ci(structure, preds, n_boot=5000, seed=0, counts=None):
    """{metric: (point, low, high)} for one system. Used by src/final_run.py as well."""
    counts = draw_counts(structure, n_boot, seed) if counts is None else counts
    point = system_metrics(structure, preds, np.ones((1, structure.n_units)))
    boot = system_metrics(structure, preds, counts)
    return {name: (float(point[name][0]), *interval(boot[name])) for name in point}


def selfcheck(structure, reference, name, prediction_tables, preds):
    """The in-memory metrics must equal the official scorer's on the real predictions."""
    official = report_metrics(official_report(reference, prediction_tables[0]))
    mine = structure.metrics(preds[0], np.ones((1, structure.n_units)))
    for metric, value in mine.items():
        if abs(official[metric] - value[0]) > 1e-9:
            raise SystemExit(f"{name}: {metric} differs from the official scorer "
                             f"({value[0]:.6f} against {official[metric]:.6f}). Stopping.")


def expand(patterns):
    paths = []
    for pattern in patterns:
        found = sorted(glob.glob(pattern))
        paths += found
    return paths


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", default=str(VAL_REFERENCE), help="official-format reference CSV")
    parser.add_argument("--system", action="append", default=[], metavar="NAME=PATH[,PATH]",
                        help="a system to evaluate (repeatable); default: the validation systems")
    parser.add_argument("--compare", action="append", default=[], metavar="A,B",
                        help="estimate A minus B (repeatable); default: the standard comparisons")
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(RESULTS / "bootstrap"))
    return parser.parse_args()


def main():
    args = parse_args()
    reference = read_reference(args.reference)
    structure = Structure(reference)
    print(f"{structure.n} rows = {len(structure.pair_first)} reversible pairs + "
          f"{structure.n - 2 * len(structure.pair_first)} single rows; {args.n_boot} resamples\n")

    if args.system:
        systems = {}
        for spec in args.system:
            name, _, paths = spec.partition("=")
            systems[name] = expand(paths.split(","))
        comparisons = [tuple(c.split(",", 1)) for c in args.compare]
    else:
        systems = {name: expand([str(RESULTS / pattern)]) for name, pattern in SYSTEMS.items()}
        comparisons = [tuple(c.split(",", 1)) for c in args.compare] or COMPARISONS
    systems = {name: files for name, files in systems.items() if files}
    if not systems:
        raise SystemExit("No prediction files found. Run the earlier steps first (see the header of this file).")

    tables = {name: [pd.read_csv(f, keep_default_na=False) for f in files] for name, files in systems.items()}
    preds = {name: [structure.array(t) for t in ts] for name, ts in tables.items()}
    for name in systems:
        selfcheck(structure, reference, name, tables[name], preds[name])
    print("bootstrap metrics agree with the official scorer on every system\n")

    counts = draw_counts(structure, args.n_boot, args.seed)
    rows, boot = [], {}
    for name in systems:
        boot[name] = system_metrics(structure, preds[name], counts)
        point = system_metrics(structure, preds[name], np.ones((1, structure.n_units)))
        for metric in point:
            low, high = interval(boot[name][metric])
            rows.append({"system": name, "files": len(systems[name]), "metric": metric,
                         "point": float(point[metric][0]), "low": low, "high": high})
    ci = pd.DataFrame(rows)

    print("95% intervals (point estimate, [low, high]); several files = mean over the files")
    width = max(len(name) for name in systems)
    print(f"{'system':{width}s}  " + "  ".join(f"{m:>26s}" for m in SHOWN))
    for name in systems:
        sub = ci[ci.system == name].set_index("metric")
        cells = [f"{sub.point[m]:.3f} [{sub.low[m]:.3f}, {sub.high[m]:.3f}]" for m in SHOWN]
        print(f"{name:{width}s}  " + "  ".join(f"{c:>26s}" for c in cells))

    diffs = []
    for a, b in comparisons:
        if a not in boot or b not in boot:
            print(f"\n(comparison {a} - {b} skipped: a system is missing)")
            continue
        for metric in boot[a]:
            d = boot[a][metric] - boot[b][metric]
            low, high = interval(d)
            diffs.append({"a": a, "b": b, "metric": metric, "mean_diff": float(d.mean()),
                          "low": low, "high": high, "share_a_better": float((d > 0).mean())})
    diff = pd.DataFrame(diffs)
    if not diff.empty:
        print("\nPaired differences A - B (95% interval; share = resamples in which A is ahead)")
        print("An interval that contains 0 means the gap is not established on this data.")
        for (a, b), sub in diff.groupby(["a", "b"], sort=False):
            sub = sub.set_index("metric")
            cells = [f"{m} {sub.mean_diff[m]:+.3f} [{sub.low[m]:+.3f}, {sub.high[m]:+.3f}] "
                     f"{'(real?)' if sub.low[m] > 0 or sub.high[m] < 0 else '(noise)'}"
                     for m in ["weighted_f1", "hard_cons", "f1_NEGATIVE_OTHER"]]
            print(f"\n{a}  -  {b}")
            for cell in cells:
                print("   " + cell)

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    ci.to_csv(out / "ci.csv", index=False, float_format="%.4f", lineterminator="\n")
    diff.to_csv(out / "diff.csv", index=False, float_format="%.4f", lineterminator="\n")
    print(f"\nsaved {out / 'ci.csv'} and {out / 'diff.csv'}")


if __name__ == "__main__":
    main()
