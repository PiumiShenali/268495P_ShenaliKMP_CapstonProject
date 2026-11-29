"""Step 4: Baseline 1, hand-made features + Logistic Regression (notes, experiment E2, RQ1).

The first model that learns from the phrases. Logistic Regression is trained on
train_part and scored on validation with the official scorer.
  - Ablation: one model sees only the 8 SYMMETRIC features, one sees all 13.
    A symmetric-only model gets identical numbers for (A, B) and (B, A), so it
    cannot tell FORWARD from BACKWARD; the 5 DIRECTIONAL features can.
  - C (how strongly the model is kept simple) is chosen from C_GRID on
    validation, separately for each feature set, by the mean of weighted F1 and
    HardCons. This rule is fixed in advance and is the same one later used to
    choose DeBERTa's epoch. On a tie the smaller C (the simpler model) wins.

Run from the project root, after prepare_data.py and download_data.py:
    python src/baseline1.py
Saves the C grid, predictions, full score reports and feature weights in
results/baseline1/, and adds both models to results/validation_scores.csv.
"""
import json
import tempfile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import LABELS, PROCESSED_DIR, ROOT, read_reference
from features import ALL, DIRECTIONAL, SYMMETRIC, fit_tfidf, make_features
from scoring import OFFICIAL, VAL_REFERENCE, record, score

C_GRID = [0.01, 0.1, 1, 10]
FEATURE_SETS = {"symmetric": SYMMETRIC, "all": ALL}
OUT_DIR = ROOT / "results" / "baseline1"
SHORT = {"EQUIVALENCE": "EQUIV", "FORWARD_ENTAILMENT": "FORWARD",
         "BACKWARD_ENTAILMENT": "BACKWARD", "NEGATIVE_OTHER": "NEG_OTHER"}


def selection_score(scores):
    """The rule for choosing C: mean of weighted F1 and HardCons on validation."""
    return (scores["weighted_f1"] + scores["hard_cons"]) / 2


def new_model(c):
    # Features have very different ranges (counts vs 0-1 similarities), so they
    # are standardised first; then the weights can be compared with each other.
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=c, class_weight="balanced", max_iter=5000))


def predictions(labels):
    return pd.DataFrame({"instance_id": val.instance_id, "label": labels})


# %% Part 1: features
print("=== Part 1: features ===")
train = read_reference(PROCESSED_DIR / "train_part.csv")
val = read_reference(VAL_REFERENCE)
tfidf = fit_tfidf(pd.concat([train.text1, train.text2]).unique())  # train_part text only
X_train, X_val = make_features(train, tfidf), make_features(val, tfidf)
print(f"train_part {X_train.shape[0]:,} rows, val {X_val.shape[0]:,} rows; "
      f"{len(DIRECTIONAL)} directional + {len(SYMMETRIC)} symmetric = {len(ALL)} features")
print(X_train.describe().T[["mean", "min", "max"]].round(2).to_string())

# Check the two groups really behave as named: swap A and B on validation.
swapped = make_features(val.rename(columns={"text1": "text2", "text2": "text1"}), tfidf)
assert np.allclose(X_val[SYMMETRIC], swapped[SYMMETRIC]), "a symmetric feature changed on swapping"
assert (X_val.length_diff == -swapped.length_diff).all()
assert (X_val.words_only_in_a == swapped.words_only_in_b).all()
assert (X_val.b_inside_a == swapped.a_inside_b).all()
print("swap check passed: symmetric features unchanged, directional features flip")

# %% Part 2: choose C on validation, for each feature set
print("\n=== Part 2: choose C on validation ===")
grid = []
for name, columns in FEATURE_SETS.items():
    for c in C_GRID:
        model = new_model(c).fit(X_train[columns], train.label)
        with tempfile.TemporaryDirectory() as tmp:
            scores = score(predictions(model.predict(X_val[columns])), tmp)
        grid.append({"features": name, "C": c, **scores, "selection": selection_score(scores)})
grid = pd.DataFrame(grid)
OUT_DIR.mkdir(parents=True, exist_ok=True)
grid.to_csv(OUT_DIR / "c_grid.csv", index=False, float_format="%.4f", lineterminator="\n")
print(grid[["features", "C"] + OFFICIAL + ["selection"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# idxmax() returns the first maximum, and C_GRID is in increasing order, so a tie
# goes to the smaller C.
best_c = {name: float(grid.loc[grid[grid.features == name].selection.idxmax(), "C"])
          for name in FEATURE_SETS}
print("chosen C:", ", ".join(f"{name} {c:g}" for name, c in best_c.items()))

# %% Part 3: the two chosen models, in full
for name, columns in FEATURE_SETS.items():
    c = best_c[name]
    print(f"\n=== Part 3: {name} features ({len(columns)}), C = {c:g} ===")
    model = new_model(c).fit(X_train[columns], train.label)
    out = OUT_DIR / f"{name}_features"
    scores = score(predictions(model.predict(X_val[columns])), out)
    table = record(f"Baseline 1: {name} features", [scores],
                   note=f"Logistic Regression, {len(columns)} features, C={c:g}")
    print("  " + "  ".join(f"{m} {scores[m]:.3f}" for m in OFFICIAL))

    report = json.loads((out / "scores.json").read_text(encoding="utf-8"))["classification"]
    print("  F1 per label: " + ", ".join(f"{SHORT[label]} {report['per_label'][label]['f1']:.3f}"
                                         for label in LABELS))
    confusion = pd.DataFrame(report["confusion_matrix"]).T.loc[LABELS, LABELS]
    confusion.index = [f"gold {SHORT[label]}" for label in LABELS]
    confusion.columns = [f"pred {SHORT[label]}" for label in LABELS]
    print("  confusion matrix (rows = gold, columns = predicted):")
    print(confusion.to_string())

    # One weight per feature and label, on standardised features: a positive
    # weight means a higher value of that feature makes the label more likely.
    logreg = model[-1]
    weights = pd.DataFrame(logreg.coef_.T, index=columns, columns=logreg.classes_)[LABELS]
    weights.index.name = "feature"
    weights.to_csv(out / "feature_weights.csv", float_format="%.4f", lineterminator="\n")
    weights.columns = [SHORT[label] for label in LABELS]
    print("  feature weights:")
    print(weights.round(2).to_string())

# %% Part 4: summary
print("\n=== Part 4: results/validation_scores.csv (official scores) ===")
shown = ["system", "runs"] + [col for m in OFFICIAL for col in (m, f"{m}_std")]
print(table[shown].to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep="-"))
