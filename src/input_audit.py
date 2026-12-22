"""Step 3: what structure do the input files reveal? (no GPU, no training)

In the training data every NEGATIVE_OTHER row has no reverse partner and every other row has
one. If a model (or a rule) can see that at prediction time, NEGATIVE_OTHER becomes almost free
and the score no longer measures what the paper claims. This script checks, on the real files:

  A. which columns the participant files contain (what the organisers hand out);
  B. for each possible cue, how well it separates NEGATIVE_OTHER from the other three labels:
       - reverse_pair_id present / absent
       - pair_id shared by two rows / by one row
       - the instance_id pattern (the saved ids end in __original or __flipped)
       - the reversed phrase pair exists in the same file (visible from the TEXT alone)
       - partner rows sitting next to each other in the file
  C. whether the instance_id suffix says anything about the direction label;
  D. where our own code reads reverse_pair_id or pair_id (training only, or also at prediction?);
  E. an "upper bound" on validation: the saved ensemble probabilities with the cue applied. It is
     NOT a legitimate system unless the task rules allow the cue. It only shows how much is at stake.

It only reads files. Run from the project root:
    python src/input_audit.py
and send the printed checklist at the end to the organisers if the rules are not clear.
Everything is also saved to results/input_audit/report.txt.
"""
import ast
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from common import LABELS, PROCESSED_DIR, RAW_DIR, ROOT, normalise, read_reference
from evalutil import NAMES, official_report, read_probs, report_metrics

WEAK = "NEGATIVE_OTHER"
OUT = ROOT / "results" / "input_audit"
lines = []


def say(text=""):
    print(text)
    lines.append(str(text))


def cue_report(name, says_reversible, gold):
    """How well 'the cue says: this row has a partner' separates the labels from NEGATIVE_OTHER."""
    gold_neg = gold == WEAK
    flagged = says_reversible
    say(f"  {name}")
    say(f"      cue says 'has a partner': {int(flagged.sum())} rows, of which gold NEGATIVE_OTHER: "
        f"{int((flagged & gold_neg).sum())}")
    say(f"      cue says 'no partner':    {int((~flagged).sum())} rows, of which gold not NEGATIVE_OTHER: "
        f"{int((~flagged & ~gold_neg).sum())}")
    accuracy = ((flagged & ~gold_neg) | (~flagged & gold_neg)).mean()
    say(f"      => 'no partner means NEGATIVE_OTHER' is right on {accuracy:.1%} of rows")
    return accuracy


def id_pattern(instance_id):
    return re.sub(r"\d+", "#", instance_id)


def id_suffix(instance_id):
    return instance_id.split("__")[-1]


def audit_split(split):
    participant_path = RAW_DIR / f"dico_nli_{split}_track1_participant_labeled.csv"
    reference_path = RAW_DIR / f"dico_nli_{split}_track1_reference.csv"
    if not participant_path.exists() or not reference_path.exists():
        say(f"{split}: raw files missing, run `python src/download_data.py` first")
        return None
    part, ref = read_reference(participant_path), read_reference(reference_path)
    say(f"\n################ {split} ({len(part)} rows) ################")
    say("A. columns of the participant file (what the organisers give to participants):")
    say("   " + ", ".join(part.columns))
    say("   columns only in the reference file: " + (", ".join(c for c in ref.columns if c not in part.columns) or "none"))
    for column in ("pair_id", "reverse_pair_id", "instance_id"):
        say(f"   {column} is given to participants: {column in part.columns}")
    say("   (the hidden test file normally has the same columns minus the label: confirm on the task page)")

    gold = part.merge(ref[["instance_id", "label"]], on="instance_id", how="left", suffixes=("_p", "")).label \
        if "label" not in part.columns else part.label
    gold = pd.Series(gold.to_numpy(), index=part.index)

    say("\nB. cues that separate NEGATIVE_OTHER from the other labels")
    if "reverse_pair_id" in part.columns:
        has_partner = part.reverse_pair_id.notna()
        cue_report("reverse_pair_id is filled in", has_partner, gold)
    else:
        say("  reverse_pair_id is not in the participant file: cue not available")
    if "pair_id" in part.columns:
        size = part.groupby("pair_id").pair_id.transform("size")
        cue_report("pair_id is shared by two rows", size > 1, gold)
    key = [(normalise(a), normalise(b)) for a, b in zip(part.text1, part.text2)]
    seen = set(key)
    swapped_exists = pd.Series([(b, a) in seen and a != b for a, b in key], index=part.index)
    cue_report("the reversed phrase pair is in the same file (text only; needs no id column)", swapped_exists, gold)

    pattern = part.instance_id.map(id_pattern)
    say("  instance_id patterns (digits replaced by #) against the label:")
    say("      " + pd.crosstab(pattern, gold).to_string().replace("\n", "\n      "))

    position = {instance_id: i for i, instance_id in enumerate(part.instance_id)}
    if "reverse_pair_id" in part.columns:
        partners = part[part.reverse_pair_id.notna()]
        adjacent = np.mean([abs(position[i] - position[p]) == 1
                            for i, p in zip(partners.instance_id, partners.reverse_pair_id) if p in position])
        say(f"  partner rows sitting directly next to each other in the file: {adjacent:.1%}")

    say("\nC. does the id suffix say something about the DIRECTION label?")
    suffix = part.instance_id.map(id_suffix)
    say("      " + pd.crosstab(suffix, gold).to_string().replace("\n", "\n      "))
    return part, gold, swapped_exists


def scan_code():
    """Which functions of our own code mention reverse_pair_id or pair_id?"""
    say("\n################ D. where our code reads the pair columns ################")
    names = {"reverse_pair_id", "pair_id"}
    for path in sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "app").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            used = {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute) and n.attr in names}
            used |= {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and n.value in names}
            if used:
                say(f"  {path.name}::{node.name}  uses {', '.join(sorted(used))}")
    say("  Read the list: functions that run at PREDICTION time (predict_probs, as_predictions, anything")
    say("  in the demo app) must not appear. Training helpers (make_units) and scoring code are fine.")


def upper_bound(split_name="val"):
    """Validation scores of the ensemble probabilities with the structure cue forced on."""
    say("\n################ E. what the cue would be worth on validation (NOT a legitimate system) ################")
    prob_path = ROOT / "results" / "ensemble" / "e3_val_probabilities.csv"
    if not prob_path.exists() or not (PROCESSED_DIR / "val.csv").exists():
        say("  skipped: needs results/ensemble/e3_val_probabilities.csv and data/processed/val.csv")
        return
    val = read_reference(PROCESSED_DIR / "val.csv")
    ids, p_ab, _ = read_probs(prob_path)
    val = val.set_index("instance_id").loc[ids].reset_index()
    neg = LABELS.index(WEAK)
    key = [(normalise(a), normalise(b)) for a, b in zip(val.text1, val.text2)]
    seen = set(key)
    cues = {"reverse_pair_id cue": val.reverse_pair_id.notna().to_numpy(),
            "text-only cue (reversed pair is in the file)": np.array([(b, a) in seen and a != b for a, b in key])}

    rows = []
    plain = official_report(val, pd.DataFrame({"instance_id": ids, "label": NAMES[p_ab.argmax(axis=1)]}))
    rows.append({"system": "E3 ensemble, argmax (what the model decides alone)", **report_metrics(plain)})
    for name, has_partner in cues.items():
        masked = p_ab.copy()
        masked[has_partner, neg] = -1          # a row with a partner can never be NEGATIVE_OTHER
        pred = masked.argmax(axis=1)
        pred[~has_partner] = neg               # a row without a partner is always NEGATIVE_OTHER
        report = official_report(val, pd.DataFrame({"instance_id": ids, "label": NAMES[pred]}))
        rows.append({"system": f"E3 ensemble + {name}", **report_metrics(report)})
    table = pd.DataFrame(rows)
    shown = ["system", "weighted_f1", "soft_cons", "hard_cons", f"f1_{WEAK}"]
    say(table[shown].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "structure_shortcut.csv", index=False, float_format="%.4f", lineterminator="\n")


CHECKLIST = """
################ checklist for the task rules / organisers ################
  1. Is the structure of the data (pair_id, reverse_pair_id, the order and suffix of instance_id, the
     fact that both directions of a pair appear in the same file) allowed as model input at test time?
  2. Does the hidden test file contain the same id columns and the same instance_id pattern as the dev file?
  3. May systems use the whole test file at once (transductive use: e.g. noticing that (B, A) is also there)?
  4. May we train on the dev/test labels in the final run? (src/final_run.py trains on all TRAIN rows only.)

What to do with the answers
  - cue NOT available or NOT allowed: keep the current model; write in the report that it uses only the two
    texts (true for train.py and joint_decoding.py as long as section D shows nothing at prediction time).
  - cue available AND allowed: report it as a separate, clearly labelled system next to the text-only model.
    Never mix it into the headline numbers.
"""


def main():
    say("INPUT AUDIT: what structure can a system see in the data it is given?")
    results = [audit_split(split) for split in ("train", "dev")]
    scan_code()
    upper_bound()
    say(CHECKLIST)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved {OUT / 'report.txt'}")
    if all(r is None for r in results):
        raise SystemExit("No raw data found: run python src/download_data.py first.")


if __name__ == "__main__":
    main()
