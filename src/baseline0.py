"""Step 3: Baseline 0, the lowest possible score (notes, experiment E1).

Systems that never look at the phrases, scored on validation with the official
scorer. Every later model must beat them to show it learned something real.
  - majority:            always the most common train_part label
  - random:              labels drawn at train_part's label rates, 5 seeds
  - always EQUIVALENCE:  not a baseline but a check that shows why the three
                         official scores must be read together

Run from the project root, after prepare_data.py:
    python src/baseline0.py
Saves predictions and full score reports in results/baseline0/, and adds the
systems to results/validation_scores.csv.
"""
import numpy as np
import pandas as pd

from common import LABELS, PROCESSED_DIR, ROOT, read_reference
from scoring import OFFICIAL, VAL_REFERENCE, record, score

SEEDS = [0, 1, 2, 3, 4]
OUT_DIR = ROOT / "results" / "baseline0"

train = read_reference(PROCESSED_DIR / "train_part.csv")
val = read_reference(VAL_REFERENCE)
counts = train.label.value_counts().reindex(LABELS, fill_value=0)
rates = counts / counts.sum()
print("train_part labels:", ", ".join(f"{label} {n} ({r:.1%})"
                                      for label, n, r in zip(LABELS, counts, rates)))


def predictions(labels):
    return pd.DataFrame({"instance_id": val.instance_id, "label": labels})


def show(name, scores):
    print(f"  {name:22s}" + "  ".join(f"{m} {scores[m]:.3f}" for m in OFFICIAL))


# %% Majority
# FORWARD and BACKWARD tie (754 rows each). max() keeps the first of the tied
# labels in the fixed label order, so the majority label is FORWARD_ENTAILMENT.
majority = max(LABELS, key=lambda label: counts[label])
print(f"\nmajority: always {majority}")
majority_scores = score(predictions(majority), OUT_DIR / "majority")
record("Baseline 0: majority", [majority_scores], note=f"always {majority}")
show("majority", majority_scores)

# %% Random by train_part label rates, one run per seed
print(f"\nrandom: labels drawn at the train_part rates, seeds {SEEDS}")
runs = []
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    labels = rng.choice(LABELS, size=len(val), p=rates.to_numpy())
    runs.append(score(predictions(labels), OUT_DIR / f"random_seed{seed}"))
    show(f"seed {seed}", runs[-1])
record("Baseline 0: random", runs, note=f"train_part label rates; seeds {SEEDS}")
mean, std = pd.DataFrame(runs).mean(), pd.DataFrame(runs).std()
print("  " + f"{'mean ± std':22s}" + "  ".join(f"{m} {mean[m]:.3f} ± {std[m]:.3f}" for m in OFFICIAL))

# %% Check: always EQUIVALENCE
# EQUIVALENCE reversed is EQUIVALENCE, so the official SoftCons counts every
# reversible pair as consistent, although most labels are wrong.
print("\ncheck: always EQUIVALENCE")
equivalence_scores = score(predictions("EQUIVALENCE"), OUT_DIR / "always_equivalence")
table = record("Check: always EQUIVALENCE", [equivalence_scores],
               note="consistent by construction but mostly wrong; not a baseline")
show("always EQUIVALENCE", equivalence_scores)

print("\nresults/validation_scores.csv (official scores; std is across seeds):")
shown = ["system", "runs"] + [col for m in OFFICIAL for col in (m, f"{m}_std")]
print(table[shown].to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep="-"))
