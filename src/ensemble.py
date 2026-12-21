"""Optional extra: average the 3 seed models of each DeBERTa experiment (a 3-seed ensemble).

Each DeBERTa experiment was trained with 3 seeds. Here the 3 models decide together:
their label probabilities are averaged, separately for (A, B) and for the reversed
(B, A), and the averaged probabilities are decoded in the two usual ways:
  - argmax: the most likely label of (A, B) on its own
  - joint decoding: the same function as step 7 (src/joint_decoding.py)
The target is the weak label, NEGATIVE_OTHER. Its F1 changes most from seed to seed
(±0.06, against ±0.01 or less for the other labels), and averaging removes part of
that seed-to-seed noise.

The rule was fixed before this script was first run, so nothing here is tuned on validation:
  - all final runs of the experiment: no seed is chosen or left out
  - the plain mean of the probabilities: no weights
  - no new threshold or setting of any kind
  - one ensemble per experiment: models of different experiments are not mixed
The ensemble is one system, so it has one score and no std across seeds.

No GPU and no retraining: it reads the val_probabilities.csv that src/train.py saved
for each run. Run from the project root, after src/joint_decoding.py:
    python src/ensemble.py
It writes, for each experiment (e3, e4, and o3 once its runs exist):
  results/ensemble/<experiment>_val_probabilities.csv   the averaged probabilities
  results/ensemble/<experiment>_argmax/ and _joint/     official predictions and scores
and adds two rows per experiment to results/validation_scores.csv.
"""
import json

import numpy as np
import pandas as pd

from common import LABELS, REVERSE_LABEL, ROOT, read_reference
from joint_decoding import DEBERTA_DIR, EXPERIMENTS, final_runs, joint_decode
from scoring import METRICS, VAL_REFERENCE, record, score

OUT_DIR = ROOT / "results" / "ensemble"
JOINT_DIR = ROOT / "results" / "joint_decoding"
WEAK = "NEGATIVE_OTHER"
# Printed columns: score key -> short heading
SHOWN = {"weighted_f1": "wF1", "soft_cons": "SoftCons", "hard_cons": "HardCons",
         "selection": "selection", f"f1_{WEAK}": "N F1"}


def load_probabilities(run):
    """Instance ids, p(A, B) and p(B, A) that src/train.py saved for one run."""
    probs = pd.read_csv(DEBERTA_DIR / run / "val_probabilities.csv", keep_default_na=False)
    return (probs.instance_id.to_numpy(),
            probs[[f"p_ab_{label}" for label in LABELS]].to_numpy(),
            probs[[f"p_ba_{label}" for label in LABELS]].to_numpy())


def read_scores(run_dir):
    """The official scores, the selection score and F1 per label from a folder the scorer wrote."""
    path = run_dir / "scores.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run `python src/joint_decoding.py` first.")
    report = json.loads(path.read_text(encoding="utf-8"))
    classification = report["classification"]
    scores = {"weighted_f1": classification["weighted_f1"],
              "soft_cons": report["consistency"]["soft_cons"],
              "hard_cons": report["consistency"]["hard_cons"],
              "macro_f1": classification["macro_f1"],
              "accuracy": classification["accuracy"]}
    scores["selection"] = (scores["weighted_f1"] + scores["hard_cons"]) / 2
    for label in LABELS:
        scores[f"f1_{label}"] = classification["per_label"][label]["f1"]
    return scores


def line(name, scores):
    """One printed line: a dict of scores (one system), or a list of dicts (mean ± std over seeds)."""
    if isinstance(scores, dict):
        cells = [f"{scores[m]:9.3f}        " for m in SHOWN]
    else:
        table = pd.DataFrame(scores)
        cells = [f"{table[m].mean():9.3f} ± {table[m].std():.3f}" for m in SHOWN]
    return f"{name:34s}" + "".join(cells)


def evaluate(system, prefix, val):
    """Build, score, print and record the ensemble of one experiment. Returns the results table."""
    runs = final_runs(prefix)
    if not runs:
        print(f"=== {system} === no final runs in {DEBERTA_DIR} yet, skipped\n")
        return None
    short = prefix.split("_")[0]  # "e3_seed" -> "e3"

    loaded = [load_probabilities(run) for run in runs]
    ids = loaded[0][0]
    assert all((other == ids).all() for other, _, _ in loaded), \
        "the runs list the validation rows in different orders"
    p_ab = np.mean([ab for _, ab, _ in loaded], axis=0)
    p_ba = np.mean([ba for _, _, ba in loaded], axis=0)

    columns = {"instance_id": ids}
    columns.update({f"p_ab_{label}": p_ab[:, k] for k, label in enumerate(LABELS)})
    columns.update({f"p_ba_{label}": p_ba[:, k] for k, label in enumerate(LABELS)})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns).to_csv(OUT_DIR / f"{short}_val_probabilities.csv", index=False,
                                 float_format="%.6f", lineterminator="\n")

    names = np.array(LABELS)
    decoded = {"argmax": names[p_ab.argmax(axis=1)], "joint": names[joint_decode(p_ab, p_ba)]}
    ensemble = {}
    for decoding, labels in decoded.items():
        out = OUT_DIR / f"{short}_{decoding}"
        score(pd.DataFrame({"instance_id": ids, "label": labels}), out)
        ensemble[decoding] = read_scores(out)

    # The same runs one by one, as scored before: argmax by src/train.py, joint by src/joint_decoding.py.
    single = {"argmax": [read_scores(DEBERTA_DIR / run) for run in runs],
              "joint": [read_scores(JOINT_DIR / run) for run in runs]}

    # Averaging can only change rows on which the seeds do not all give the same label.
    seed_labels = np.array([names[ab.argmax(axis=1)] for _, ab, _ in loaded])
    disagree = (seed_labels != seed_labels[0]).any(axis=0)
    gold = val.loc[ids, "label"].to_numpy()

    # Every reversible pair once: after joint decoding, do the two directions agree?
    by_id = dict(zip(ids, decoded["joint"]))
    pairs = [(a, b) for a, b in val.reverse_pair_id.dropna().items() if a < b]
    contradictions = sum(by_id[b] != REVERSE_LABEL[by_id[a]] for a, b in pairs)
    both_negative = sum(by_id[a] == by_id[b] == WEAK for a, b in pairs)

    print(f"=== {system}: {len(runs)}-seed ensemble ({', '.join(runs)}) ===")
    print(f"{'':34s}" + "".join(f"{heading:>9s}        " for heading in SHOWN.values()))
    print(line("single seeds, argmax (mean ± std)", single["argmax"]))
    print(line("ensemble, argmax", ensemble["argmax"]))
    print(line("single seeds, joint (mean ± std)", single["joint"]))
    print(line("ensemble, joint decoding", ensemble["joint"]))
    print(f"rows on which the {len(runs)} seeds do not all agree (argmax): {int(disagree.sum())} of "
          f"{len(ids)}; of these, gold {WEAK}: {int((disagree & (gold == WEAK)).sum())}")
    print(f"ensemble + joint decoding: {contradictions} contradicting pairs of {len(pairs)}; "
          f"{both_negative} decoded {WEAK} in both directions (agree, but not counted by SoftCons)")
    print("F1 per gold label, single seeds (mean) -> ensemble:")
    for label in LABELS:
        before = {d: np.mean([s[f"f1_{label}"] for s in single[d]]) for d in single}
        print(f"   {label:20s} argmax {before['argmax']:.3f} -> {ensemble['argmax'][f'f1_{label}']:.3f}"
              f"    joint {before['joint']:.3f} -> {ensemble['joint'][f'f1_{label}']:.3f}")
    print()

    note = f"mean of the probabilities of {', '.join(runs)}; no weights, no retraining"
    record(f"{system}, {len(runs)}-seed ensemble", [{m: ensemble["argmax"][m] for m in METRICS}], note=note)
    return record(f"{system}, {len(runs)}-seed ensemble + joint decoding",
                  [{m: ensemble["joint"][m] for m in METRICS}], note=note)


if __name__ == "__main__":
    val = read_reference(VAL_REFERENCE).set_index("instance_id")
    print("Validation scores. selection = mean of weighted F1 and HardCons (the project's rule)\n")
    table = None
    for system, prefix in EXPERIMENTS.items():
        result = evaluate(system, prefix, val)
        if result is not None:
            table = result
    if table is None:
        raise SystemExit(f"No final DeBERTa runs found in {DEBERTA_DIR}.")

    # All DeBERTa systems so far, best selection score first. This is for reading only:
    # the final choice is made once, after every optional run is in, by this same rule.
    deberta = table[table.system.str.contains("DeBERTa")].copy()
    deberta["selection"] = (deberta.weighted_f1 + deberta.hard_cons) / 2
    print("All DeBERTa systems on validation, by selection score (std is across seeds; "
          "an ensemble is one system, so it has none):")
    print(deberta.sort_values("selection", ascending=False)[
        ["system", "runs", "weighted_f1", "weighted_f1_std", "hard_cons", "hard_cons_std", "soft_cons",
         "selection"]].to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep="-"))
