"""Step 7: joint decoding (notes, E5, RQ3): make the two directions agree at prediction time.

The trained model is run on a pair (A, B) and also on its reverse (B, A). Instead
of taking the most likely label of (A, B) on its own (argmax), joint decoding
chooses the label l for (A, B) with the highest combined score
    log p(A, B)[l] + log p(B, A)[reverse(l)]
where reverse swaps FORWARD and BACKWARD and keeps EQUIVALENCE, and keeps
NEGATIVE_OTHER (NEGATIVE_OTHER -> NEGATIVE_OTHER is our own design assumption).
The answer for (B, A) is then reverse(l), so the two directions can never
contradict each other. No retraining: it uses the probabilities that
src/train.py saved for both directions.

One catch with the official SoftCons: it counts a pair as consistent only if the
label is EQUIVALENCE, FORWARD or BACKWARD. A reversible pair decoded as
NEGATIVE_OTHER in both directions agrees with itself, but still counts as
inconsistent. So SoftCons is 1.0 except for those pairs, which are counted below.

It is applied to every experiment whose 3 final runs exist: E3 (plain DeBERTa,
step 6) and E4 (with the consistency loss, step 8), as the notes ask:
{E3, E4} x {argmax, joint decoding}; and the optional O3 (DeBERTa started from an
NLI checkpoint, notebooks/05_train_nli_start.ipynb) once its runs exist.

Run from the project root (no GPU needed), after record_deberta.py:
    python src/joint_decoding.py
"""
import json

import numpy as np
import pandas as pd

from common import LABEL2ID, LABELS, REVERSE_LABEL, ROOT, read_reference
from scoring import METRICS, OFFICIAL, VAL_REFERENCE, record, score

EXPERIMENTS = {  # system name -> prefix of its final runs in results/deberta/
    "DeBERTa-v3-base (E3)": "e3_seed",
    "DeBERTa-v3-base + consistency loss (E4)": "e4_seed",
    "NLI-pretrained DeBERTa-v3-base (O3)": "o3_seed",  # optional extra; skipped until its runs exist
}
DEBERTA_DIR = ROOT / "results" / "deberta"
OUT_DIR = ROOT / "results" / "joint_decoding"
REVERSE = [LABEL2ID[REVERSE_LABEL[label]] for label in LABELS]  # [0, 2, 1, 3]


def joint_decode(p_ab, p_ba):
    """For each row, the label index for (A, B) that maximises log p_ab[l] + log p_ba[reverse(l)].

    p_ab, p_ba: arrays of shape (rows, 4), columns in the order of LABELS.
    p_ba[:, REVERSE] puts p_ba[reverse(l)] in column l.
    """
    tiny = 1e-12  # avoids log(0)
    combined = np.log(p_ab + tiny) + np.log(p_ba[:, REVERSE] + tiny)
    return combined.argmax(axis=1)


def show(scores):
    return " / ".join(f"{scores[m]:.3f}" for m in OFFICIAL)


def final_runs(prefix):
    """Names of an experiment's final runs, in seed order."""
    summaries = [json.loads(path.read_text(encoding="utf-8"))
                 for path in DEBERTA_DIR.glob(f"{prefix}*/summary.json")]
    return [s["config"]["run_name"] for s in sorted(summaries, key=lambda s: s["config"]["seed"])]


def evaluate(system, runs, val, comparison):
    """Joint decoding for one experiment's runs; prints and records the results. Returns the table."""
    names = np.array(LABELS)
    argmax_runs, joint_runs = [], []
    print(f"=== {system} ===")
    for run in runs:
        probs = pd.read_csv(DEBERTA_DIR / run / "val_probabilities.csv", keep_default_na=False)
        p_ab = probs[[f"p_ab_{label}" for label in LABELS]].to_numpy()
        p_ba = probs[[f"p_ba_{label}" for label in LABELS]].to_numpy()
        gold = val.loc[probs.instance_id, "label"].to_numpy()
        argmax = names[p_ab.argmax(axis=1)]
        joint = names[joint_decode(p_ab, p_ba)]

        # Check: argmax of the saved probabilities gives the predictions train.py scored.
        saved = pd.read_csv(DEBERTA_DIR / run / "predictions.csv", keep_default_na=False)
        same = int((saved.label.to_numpy() == argmax).sum())
        argmax_scores = json.loads((DEBERTA_DIR / run / "summary.json").read_text(encoding="utf-8"))["scores"]
        joint_scores = score(pd.DataFrame({"instance_id": probs.instance_id, "label": joint}), OUT_DIR / run)
        argmax_runs.append(argmax_scores)
        joint_runs.append(joint_scores)

        # Which labels did joint decoding change, and were the changes right?
        changed = argmax != joint
        fixed = int((changed & (joint == gold)).sum())
        broken = int((changed & (argmax == gold)).sum())

        # Every reversible pair, once: do its two decoded labels agree?
        decoded = dict(zip(probs.instance_id, joint))
        partners = val.reverse_pair_id.dropna()
        pairs = [(a, b) for a, b in partners.items() if a < b]
        both_negative = sum(decoded[a] == decoded[b] == "NEGATIVE_OTHER" for a, b in pairs)
        contradictions = sum(decoded[b] != REVERSE_LABEL[decoded[a]] for a, b in pairs)

        print(f"{run}: argmax {show(argmax_scores)}  ->  joint {show(joint_scores)}")
        print(f"   argmax of saved probabilities matches the scored predictions: {same} of {len(probs)}")
        print(f"   labels changed: {int(changed.sum())} (fixed {fixed}, broken {broken}, "
              f"wrong either way {int(changed.sum()) - fixed - broken})")
        print(f"   reversible pairs: {len(pairs)}; contradicting after joint decoding: {contradictions}; "
              f"decoded NEGATIVE_OTHER both ways (agree, but not counted by SoftCons): {both_negative}\n")
        comparison.append({"system": system, "run": run, "changed": int(changed.sum()),
                           "fixed": fixed, "broken": broken,
                           "pairs_negative_both_ways": both_negative, "contradictions": contradictions,
                           **{f"argmax_{m}": argmax_scores[m] for m in METRICS},
                           **{f"joint_{m}": joint_scores[m] for m in METRICS}})

    table = record(f"{system} + joint decoding", joint_runs,
                   note=f"no retraining; same models as {system}: {', '.join(runs)}")
    before, after = pd.DataFrame(argmax_runs), pd.DataFrame(joint_runs)
    difference = after - before  # same model, so compare seed by seed
    print(f"mean ± std over the {len(runs)} seeds:")
    print(f"{'':12s} {'argmax':>15s} {'joint decoding':>17s} {'change':>17s}")
    for m in OFFICIAL:
        print(f"{m:12s} {before[m].mean():.3f} ± {before[m].std():.3f}   {after[m].mean():.3f} ± "
              f"{after[m].std():.3f}   {difference[m].mean():+.3f} ± {difference[m].std():.3f}")
    print()
    return table


if __name__ == "__main__":
    val = read_reference(VAL_REFERENCE).set_index("instance_id")
    print("scores are weighted_f1 / soft_cons / hard_cons on validation\n")
    comparison, table = [], None
    for system, prefix in EXPERIMENTS.items():
        runs = final_runs(prefix)
        if not runs:
            print(f"=== {system} === no final runs in {DEBERTA_DIR} yet, skipped\n")
            continue
        table = evaluate(system, runs, val, comparison)
    if table is None:
        raise SystemExit(f"No final DeBERTa runs found in {DEBERTA_DIR}.")
    pd.DataFrame(comparison).to_csv(OUT_DIR / "comparison.csv", index=False, float_format="%.4f",
                                    lineterminator="\n")

    print("results/validation_scores.csv (official scores; std is across seeds):")
    columns = ["system", "runs"] + [col for m in OFFICIAL for col in (m, f"{m}_std")]
    print(table[columns].to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep="-"))
