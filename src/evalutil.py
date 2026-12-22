"""Small helpers shared by the analysis scripts. No torch: they run on the laptop.

  - official_report / report_metrics: score predictions in memory with the organisers' scorer
  - four_from_entail: turn two entailment probabilities into the 4 label probabilities
  - decode: argmax or joint decoding of saved probabilities (same function as joint_decoding.py)
  - read_probs / write_probs: the val_probabilities.csv layout that src/train.py writes
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from common import LABELS, PROCESSED_DIR, REFERENCE_COLUMNS, read_reference
from joint_decoding import joint_decode
from scoring import score_files  # importing scoring also puts third_party/ on the path

PROB_AB = [f"p_ab_{label}" for label in LABELS]
PROB_BA = [f"p_ba_{label}" for label in LABELS]
NAMES = np.array(LABELS)


def load_all_rows():
    """Every labelled training row: train_part and val together (3,039 rows). The test set is not in it."""
    return pd.concat([read_reference(PROCESSED_DIR / name) for name in ("train_part.csv", "val.csv")],
                     ignore_index=True)


def official_report(reference, predictions):
    """Score predictions with the official scorer, without writing any result files.

    reference: a path to an official reference CSV, or a DataFrame with the 8 official columns.
    predictions: a DataFrame with the columns instance_id and label (one row per reference row).
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if isinstance(reference, pd.DataFrame):
            reference_path = tmp / "reference.csv"
            reference[REFERENCE_COLUMNS].to_csv(reference_path, index=False, lineterminator="\n")
        else:
            reference_path = reference
        predictions_path = tmp / "predictions.csv"
        predictions[["instance_id", "label"]].to_csv(predictions_path, index=False, lineterminator="\n")
        return score_files(reference_path, predictions_path, write_outputs=False)


def report_metrics(report):
    """The official scores, the diagnostics, the project's selection score and F1 per label."""
    classification = report.classification
    metrics = {"weighted_f1": report.weighted_f1, "soft_cons": report.soft_cons,
               "hard_cons": report.hard_cons, "macro_f1": classification.macro_f1,
               "accuracy": classification.accuracy}
    metrics["selection"] = (metrics["weighted_f1"] + metrics["hard_cons"]) / 2  # the project's rule
    for label in LABELS:
        metrics[f"f1_{label}"] = classification.per_label[label].f1
    return metrics


def four_from_entail(p_first_second, p_second_first):
    """The 4 label probabilities of a pair (first, second) from two entailment probabilities.

    p_first_second = P(first entails second), p_second_first = P(second entails first),
    taken as independent. Columns are in the order of LABELS:
      EQUIVALENCE         both directions hold      p * q
      FORWARD_ENTAILMENT  only first => second      p * (1 - q)
      BACKWARD_ENTAILMENT only second => first      (1 - p) * q
      NEGATIVE_OTHER      neither holds             (1 - p) * (1 - q)
    Swapping the two arguments gives the probabilities of the reversed pair, so the two
    reading directions can never contradict each other.
    """
    p = np.asarray(p_first_second, dtype=float)
    q = np.asarray(p_second_first, dtype=float)
    return np.stack([p * q, p * (1 - q), (1 - p) * q, (1 - p) * (1 - q)], axis=1)


def decode(p_ab, p_ba, mode):
    """Label indices for (A, B): "argmax" (p_ab only) or "joint" (both directions, as in step 7)."""
    if mode == "argmax":
        return np.asarray(p_ab).argmax(axis=1)
    if mode == "joint":
        return joint_decode(np.asarray(p_ab), np.asarray(p_ba))
    raise ValueError(f"unknown decoding {mode!r}")


def read_probs(path):
    """ids, p(A, B) and p(B, A) from a val_probabilities.csv-style file."""
    table = pd.read_csv(path, keep_default_na=False)
    return table.instance_id.to_numpy(), table[PROB_AB].to_numpy(), table[PROB_BA].to_numpy()


def write_probs(path, ids, p_ab, p_ba, gold=None):
    columns = {"instance_id": ids}
    if gold is not None:
        columns["label"] = gold
    columns.update({name: p_ab[:, k] for k, name in enumerate(PROB_AB)})
    columns.update({name: p_ba[:, k] for k, name in enumerate(PROB_BA)})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns).to_csv(path, index=False, float_format="%.6f", lineterminator="\n")
