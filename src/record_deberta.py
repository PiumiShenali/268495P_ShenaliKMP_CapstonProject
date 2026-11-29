"""Add the DeBERTa runs trained on Colab to the project's results.

The Colab notebooks (03_train_deberta.ipynb for E3, 04_train_consistency.ipynb
for E4) end by downloading deberta_results.zip. Unzip it into results/deberta/
(so that there is a folder per run, e.g. results/deberta/e3_seed13/summary.json),
then run from the project root:
    python src/record_deberta.py
For each experiment that has runs, it saves the grid (lr_grid.csv for E3,
lambda_grid.csv for E4) and adds the 3-seed result (mean ± std) to
results/validation_scores.csv.
"""
import json

import pandas as pd

from common import ROOT
from scoring import METRICS, OFFICIAL, record

RUNS_DIR = ROOT / "results" / "deberta"
EXPERIMENTS = [
    # (system name, grid run prefix, grid file, setting chosen by the grid, final run prefix)
    ("DeBERTa-v3-base (E3)", "grid_", "lr_grid.csv", "lr", "e3_seed"),
    ("DeBERTa-v3-base + consistency loss (E4)", "e4_grid_", "lambda_grid.csv", "lambda_cons", "e4_seed"),
]


def load(prefix):
    summaries = [json.loads(path.read_text(encoding="utf-8"))
                 for path in sorted(RUNS_DIR.glob(f"{prefix}*/summary.json"))]
    return pd.DataFrame([{"run": s["config"]["run_name"], "lr": s["config"]["lr"],
                          "lambda_cons": s["config"]["lambda_cons"], "seed": s["config"]["seed"],
                          "best_epoch": s["best_epoch"], "epochs_run": s["epochs_run"],
                          "minutes": s["train_minutes"], **s["scores"], "selection": s["selection"]}
                         for s in summaries])


table = None
for system, grid_prefix, grid_file, setting, final_prefix in EXPERIMENTS:
    grid, final = load(grid_prefix), load(final_prefix)
    if grid.empty and final.empty:
        print(f"{system}: no runs in {RUNS_DIR} yet, skipped\n")
        continue
    if grid.empty or final.empty:
        raise SystemExit(f"{system}: found only some of its runs. Unzip the full Colab download into {RUNS_DIR}.")

    lr, lam = final.lr.iloc[0], final.lambda_cons.iloc[0]
    assert (final.lr == lr).all() and (final.lambda_cons == lam).all(), \
        "the final runs should all use the chosen settings"
    grid, final = grid.sort_values(setting), final.sort_values("seed")
    # Learning rates as text ("3e-05"): the 4-decimal number format would turn them into 0.0000.
    for df in (grid, final):
        df["lr"] = df.lr.map(lambda value: f"{value:g}")
    shown = ["run", "lr", "lambda_cons", "seed", "best_epoch", "epochs_run", "minutes"] + OFFICIAL + ["selection"]

    grid.to_csv(RUNS_DIR / grid_file, index=False, float_format="%.4f", lineterminator="\n")
    print(f"=== {system} ===\ngrid (seed 42), saved as results/deberta/{grid_file}:")
    print(grid[shown].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"final runs (lr {lr:g}, lambda {lam:g}):")
    print(final[shown].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print()
    table = record(system, final[METRICS].to_dict("records"),
                   note=f"lr={lr:g}; lambda={lam:g}; seeds {final.seed.tolist()}; "
                        f"best epochs {final.best_epoch.tolist()}")

if table is None:
    raise SystemExit(f"No DeBERTa runs found in {RUNS_DIR}. Unzip the Colab download there first.")
print("results/validation_scores.csv (official scores; std is across seeds):")
columns = ["system", "runs"] + [col for m in OFFICIAL for col in (m, f"{m}_std")]
print(table[columns].to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep="-"))
