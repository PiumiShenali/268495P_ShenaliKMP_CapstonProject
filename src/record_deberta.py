"""Add the DeBERTa runs trained on Colab to the project's results.

The Colab notebook (notebooks/03_train_deberta.ipynb) ends by downloading
deberta_results.zip. Unzip it into results/deberta/ (so that there is a folder
per run, e.g. results/deberta/e3_seed13/summary.json), then run from the
project root:
    python src/record_deberta.py
It writes results/deberta/lr_grid.csv and adds the 3-seed result (mean ± std)
to results/validation_scores.csv.
"""
import json

import pandas as pd

from common import ROOT
from scoring import METRICS, OFFICIAL, record

RUNS_DIR = ROOT / "results" / "deberta"


def load(prefix):
    summaries = [json.loads(path.read_text(encoding="utf-8"))
                 for path in sorted(RUNS_DIR.glob(f"{prefix}*/summary.json"))]
    return [{"run": s["config"]["run_name"], "lr": s["config"]["lr"], "seed": s["config"]["seed"],
             "best_epoch": s["best_epoch"], "epochs_run": s["epochs_run"],
             "minutes": s["train_minutes"], **s["scores"], "selection": s["selection"]}
            for s in summaries]


grid, final = pd.DataFrame(load("grid_")), pd.DataFrame(load("e3_seed"))
if grid.empty or final.empty:
    raise SystemExit(f"No grid_* or e3_seed* runs found in {RUNS_DIR}. Unzip the Colab download there first.")
shown = ["run", "lr", "seed", "best_epoch", "epochs_run", "minutes"] + OFFICIAL + ["selection"]

lr = final.lr.iloc[0]
assert (final.lr == lr).all(), "the final runs should all use the chosen learning rate"
grid, final = grid.sort_values("lr"), final.sort_values("seed")
# Learning rates as text ("3e-05"): the 4-decimal number format would turn them into 0.0000.
for df in (grid, final):
    df["lr"] = df.lr.map(lambda value: f"{value:g}")

grid.to_csv(RUNS_DIR / "lr_grid.csv", index=False, float_format="%.4f", lineterminator="\n")
print("learning-rate grid (seed 42), saved as results/deberta/lr_grid.csv:")
print(grid[shown].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

print(f"\nfinal runs (lr {lr:g}):")
print(final[shown].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
table = record("DeBERTa-v3-base (E3)", final[METRICS].to_dict("records"),
               note=f"lr={lr:g}; seeds {final.seed.tolist()}; best epochs {final.best_epoch.tolist()}")

print("\nresults/validation_scores.csv (official scores; std is across seeds):")
columns = ["system", "runs"] + [col for m in OFFICIAL for col in (m, f"{m}_std")]
print(table[columns].to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep="-"))
