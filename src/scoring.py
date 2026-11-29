"""Score predictions with the official DiCo-NLI scorer.

The scorer is the organizers' code, unchanged, which src/download_data.py fetches
into third_party/evaluation_functions/ at the pinned commit. This file only
connects it to our files: it saves predictions in the official format, runs the
scorer, and keeps one table of all validation results.

Check the wrapper once, from the project root:
    python src/scoring.py
The true validation labels must score 1.0 on all three official metrics, and
the scorer must reject a file with a missing prediction.
"""
import sys
import tempfile
from pathlib import Path

import pandas as pd

from common import PROCESSED_DIR, ROOT, read_reference

sys.path.insert(0, str(ROOT / "third_party"))
try:
    from evaluation_functions import ScoringError, score_files
except ModuleNotFoundError:
    sys.exit("The official scorer is missing. Run `python src/download_data.py` first.")

VAL_REFERENCE = PROCESSED_DIR / "val_reference.csv"
RESULTS_TABLE = ROOT / "results" / "validation_scores.csv"
OFFICIAL = ["weighted_f1", "soft_cons", "hard_cons"]
METRICS = OFFICIAL + ["macro_f1", "accuracy"]  # the last two are the scorer's diagnostics
COLUMNS = (["system", "runs"] + [col for m in METRICS for col in (m, f"{m}_std")] + ["note"])


def score(predictions, out_dir, reference=VAL_REFERENCE):
    """Score one set of predictions and save everything in out_dir.

    predictions: a DataFrame with the columns instance_id and label, one row for
    every row of the reference file. Writes out_dir/predictions.csv in the
    official format and the scorer's own scores.json (full report) and
    scores.txt. Returns the three official scores and two diagnostics.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "predictions.csv"
    predictions[["instance_id", "label"]].to_csv(path, index=False, lineterminator="\n")
    report = score_files(reference, path, output_dir=out_dir)
    return {"weighted_f1": report.weighted_f1,
            "soft_cons": report.soft_cons,
            "hard_cons": report.hard_cons,
            "macro_f1": report.classification.macro_f1,
            "accuracy": report.classification.accuracy}


def record(system, runs, note=""):
    """Add one system to results/validation_scores.csv.

    runs: a list of score dicts, one per seed. Several runs are reported as the
    mean and the (sample) standard deviation across seeds; a single run has no
    std. A system that is already in the table has its row replaced in place,
    so re-running a script never duplicates or reorders rows. Returns the table.
    """
    runs = pd.DataFrame(runs)
    row = {"system": system, "runs": len(runs), "note": note}
    for metric in METRICS:
        row[metric] = runs[metric].mean()
        row[f"{metric}_std"] = runs[metric].std() if len(runs) > 1 else float("nan")

    rows = []
    if RESULTS_TABLE.exists():
        rows = pd.read_csv(RESULTS_TABLE, keep_default_na=False, na_values=[""]).to_dict("records")
    if any(old["system"] == system for old in rows):
        rows = [row if old["system"] == system else old for old in rows]
    else:
        rows.append(row)
    table = pd.DataFrame(rows, columns=COLUMNS)
    RESULTS_TABLE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_TABLE, index=False, float_format="%.4f", lineterminator="\n")
    return table


if __name__ == "__main__":
    gold = read_reference(VAL_REFERENCE)
    with tempfile.TemporaryDirectory() as tmp:
        perfect = score(gold, tmp)
        print("true validation labels scored against themselves:",
              ", ".join(f"{m} {perfect[m]:.3f}" for m in METRICS))
        # A tiny tolerance: weighted F1 is a sum of fractions, so it can be 0.9999999999999999.
        assert all(abs(perfect[m] - 1.0) < 1e-9 for m in METRICS), "the true labels must score 1.0"

        try:
            score(gold.iloc[1:], tmp)  # one prediction missing
        except ScoringError as error:
            print(f"one missing prediction is rejected: {error}")
        else:
            raise AssertionError("the scorer accepted a file with a missing prediction")
    print("wrapper check passed")
