"""Step 1: error and label-noise analysis of NEGATIVE_OTHER (no GPU, no training).

Questions it answers, from predictions you already saved:
  1. Which validation rows are wrong in MOST models (consistent errors), and which only in one
     seed (noise)? Only the consistent ones are worth reading.
  2. For each consistent error: what kind of pair is it, how confident was the model, and which
     training pairs look most like it, with which labels? (A confident error whose nearest
     training neighbour has the opposite label is a sign of label noise, not model weakness.)
  3. Does the data contradict itself? The same phrase pair, in either order, with different
     labels, inside train and dev. This also tests our assumption that NEGATIVE_OTHER stays
     NEGATIVE_OTHER when the phrases are swapped.

Run from the project root:
    python src/error_analysis.py                          # validation, E3 + E4 + O3 runs
    python src/error_analysis.py --experiments e3         # only E3's three seeds

Then open results/error_analysis/errors.csv, fill in the two empty columns for the rows with
consistent = True (my_type: your own error type; label_looks_wrong: yes / no / unsure), save it as
results/error_analysis/errors_annotated.csv and run:
    python src/error_analysis.py --tally results/error_analysis/errors_annotated.csv
That prints the table that decides what to do next (see the printed guide).

Blind check of the labels (recommended instead of the two columns above):
    python src/error_analysis.py --control 30
This also writes results/error_analysis/blind_sheet.csv: the consistent errors and 30 rows that every
model got right (with the same mix of gold labels), shuffled, showing ONLY the two phrases. Fill in
my_label for every row (leave it empty or write ? if you cannot decide; sure and my_type are optional),
save it (CSV UTF-8, same name), then:
    python src/error_analysis.py --tally results/error_analysis/blind_sheet.csv
The rows the models got right show how often you disagree with the gold label anyway, so your
disagreement on the errors can be read against that baseline. The answers are kept in
blind_key_DO_NOT_OPEN.csv; the script refuses to overwrite a sheet that already holds your labels.

Error analysis on cross-validation predictions (7x more rows, after src/summarise_cv.py):
    python src/error_analysis.py --rows results/cv/e3_cv/rows.csv \
        --prob-files results/cv/e3_cv/oof_probabilities.csv --out results/error_analysis_cv
"""
import argparse
import glob
import io
from pathlib import Path

import numpy as np
import pandas as pd

from common import (LABELS, PROCESSED_DIR, RAW_DIR, REVERSE_LABEL, ROOT, group_key, normalise,
                    read_reference)
from evalutil import read_probs
from features import ALL, fit_tfidf, jaccard, make_features, trigrams

WEAK = "NEGATIVE_OTHER"
NEIGHBOURS = 3

# The blind sheet (--control): file names, the answers accepted, and the error types fixed in advance.
BLIND_SHEET = "blind_sheet.csv"
BLIND_KEY = "blind_key_DO_NOT_OPEN.csv"
SHORT = {"E": "EQUIVALENCE", "F": "FORWARD_ENTAILMENT", "B": "BACKWARD_ENTAILMENT", "N": "NEGATIVE_OTHER"}
MY_TYPES = ["synonym_or_paraphrase", "number_or_entity", "more_specific", "related_not_entailed",
            "needs_context", "other"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", default=str(PROCESSED_DIR / "val.csv"),
                        help="CSV with the texts and gold labels of the rows to analyse")
    parser.add_argument("--prob-files", nargs="*", help="probability files (one per model); "
                        "default: the final runs of --experiments in results/deberta/")
    parser.add_argument("--experiments", nargs="*", default=["e3", "e4", "o3"],
                        help="which final runs to pool when --prob-files is not given")
    parser.add_argument("--consistent-share", type=float, default=0.5,
                        help="a row is a consistent error if at least this share of models is wrong")
    parser.add_argument("--out", default=str(ROOT / "results" / "error_analysis"))
    parser.add_argument("--tally", metavar="CSV", help="summarise a hand-annotated errors file or blind sheet and stop")
    parser.add_argument("--control", type=int, default=0, metavar="N",
                        help="also write a blind sheet: the consistent errors plus N rows every model got right")
    parser.add_argument("--control-seed", type=int, default=0, help="which control rows, and the shuffle")
    return parser.parse_args()


# ---------------------------------------------------------------- the hand-annotation tally

GUIDE = """
How to read this table
  - label_looks_wrong high (say 25% or more of the consistent errors): you are near a ceiling set by
    the data. Say so in the report and do not over-engineer NEGATIVE_OTHER.
  - one or two my_type values hold most of the errors: build hard-negative training examples for
    exactly those types (step 5), instead of generic augmentation.
  - errors spread evenly and the labels look right: the model is genuinely weak here, so a larger
    change (stronger model, external NLI data, binary-entailment head) is justified.
"""


def read_sheet(path):
    """A CSV that Excel may have saved: with or without the UTF-8 mark, comma or semicolon separated."""
    raw = Path(path).read_bytes()
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):  # latin-1 accepts any bytes, so the loop always ends
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    header = text.split("\n", 1)[0]
    separator = ";" if header.count(";") > header.count(",") else ","  # the header holds no phrases
    table = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, sep=separator)
    table.columns = [c.strip() for c in table.columns]
    return table


def tally(path):
    """--tally: a blind sheet (it has a my_label column) or the older errors_annotated.csv."""
    if "my_label" in read_sheet(path).columns:
        tally_blind(path)
    else:
        tally_annotated(path)


def tally_annotated(path):
    table = read_sheet(path)
    table = table[table.consistent.astype(str).str.lower() == "true"]
    filled = table[table.my_type.str.strip() != ""]
    print(f"{len(table)} consistent errors, {len(filled)} annotated")
    if filled.empty:
        raise SystemExit("Fill the my_type and label_looks_wrong columns first.")
    print("\nby type and kind (kind: MISSED_NEG = gold NEGATIVE_OTHER predicted as something else,")
    print("                  FALSE_NEG = predicted NEGATIVE_OTHER but gold is something else)")
    print(pd.crosstab(filled.my_type, filled.kind, margins=True).to_string())
    wrong = filled.label_looks_wrong.str.strip().str.lower()
    print("\nlabel_looks_wrong:", dict(wrong.value_counts()))
    share = (wrong == "yes").mean()
    print(f"share 'yes': {share:.0%}  (counting 'unsure' as not wrong; with unsure: "
          f"{wrong.isin(['yes', 'unsure']).mean():.0%})")
    print(GUIDE)


# ---------------------------------------------------------------- the blind sheet (--control)

BLIND_HOWTO = """
BLIND SHEET written: {sheet}
  {n} rows: the {errors} consistent errors and {controls} rows that every model got right, shuffled.
  Only the two phrases are shown, so you cannot tell which rows are which.
  For every row, read text1 and text2 and fill three columns (do not look anything up):
    my_label  E = same meaning
              F = text1 implies text2   (e.g. 'Japanese PM Shinzo Abe' -> 'Abe')
              B = text2 implies text1   (e.g. 'Abe' -> 'Japanese PM Shinzo Abe')
              N = none of these (related, different or unrelated)
    sure      yes / no   (are you confident in your label?)
    my_type   synonym_or_paraphrase | number_or_entity | more_specific |
              related_not_entailed | needs_context | other
  Do not open {key} until you have finished.
  Save it in Excel as 'CSV UTF-8 (Comma delimited)' under the same name, then run:
    python src/error_analysis.py --tally {sheet}
"""

BLIND_GUIDE = """
How to read this
  - The controls (rows every model got right) show how often you disagree with the gold label anyway:
    your own disagreement with the annotators. Compare the errors with that baseline.
  - Errors clearly higher than controls: many of the model's errors sit on debatable labels, so part of
    the error rate is a ceiling set by the data. Say so in the report.
  - Errors about the same as controls: the labels on the errors are as reliable as anywhere else, so
    these are real model mistakes.
  - 'Could not decide' counts too: if it is much higher on the errors than on the controls, the pairs the
    model gets wrong are the ones a person also finds ambiguous.
  - Your types say what kind of pairs the model fails on: they are the categories of the error analysis (E6).
  With about 30 controls the intervals are wide: report counts and intervals, not only percentages.
"""


def wilson(k, n, z=1.96):
    """95% Wilson interval for k successes out of n (better than +- for small n and shares near 0 or 1)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = p + z * z / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


def shown_path(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def check_sheet_free(out):
    """Never overwrite a blind sheet that already holds the user's labels."""
    sheet_path = out / BLIND_SHEET
    if sheet_path.exists():
        old = read_sheet(sheet_path)
        if "my_label" in old.columns and (old.my_label.str.strip() != "").any():
            raise SystemExit(f"{sheet_path} already holds your labels, so nothing was run. Rename it "
                             "(e.g. blind_sheet_filled.csv) if you really want a new sheet.")


def pick_controls(table, consistent, n, seed):
    """n rows that every model got right, with the same mix of gold labels as the consistent errors."""
    correct = table[table.kind == "CORRECT"]
    share = consistent.gold.value_counts(normalize=True)
    quota = {label: int(round(n * share.get(label, 0.0))) for label in LABELS}
    quota[share.idxmax()] += n - sum(quota.values())  # rounding can miss n by one or two
    picked = [correct[correct.gold == label].sample(n=min(k, int((correct.gold == label).sum())), random_state=seed)
              for label, k in quota.items() if k > 0]
    return pd.concat(picked)


def write_blind_sheet(table, consistent, args, out):
    controls = pick_controls(table, consistent, args.control, args.control_seed)
    items = pd.concat([consistent.assign(group="error", model_said=consistent.most_common_wrong_pred),
                       controls.assign(group="control", model_said=controls.gold)], ignore_index=True)
    items = items.sample(frac=1, random_state=args.control_seed).reset_index(drop=True)
    items.insert(0, "item", range(1, len(items) + 1))
    sheet = items[["item", "text1", "text2"]].assign(my_label="", sure="", my_type="")
    sheet.to_csv(out / BLIND_SHEET, index=False, encoding="utf-8-sig", lineterminator="\n")  # the mark helps Excel
    key = items[["item", "instance_id", "group", "gold", "model_said", "kind", "p_gold", "suggested_type"]]
    key.to_csv(out / BLIND_KEY, index=False, lineterminator="\n")
    print(BLIND_HOWTO.format(sheet=shown_path(out / BLIND_SHEET), key=BLIND_KEY, n=len(items),
                             errors=len(consistent), controls=len(controls)))


def tally_blind(path):
    sheet = read_sheet(path)
    first = sheet.columns[0]
    if "item" not in sheet.columns and sheet[first].tolist() == [str(i) for i in range(1, len(sheet) + 1)]:
        print(f"note: the first column is headed {first!r}, not 'item' (edited by accident?); using it as 'item'\n")
        sheet = sheet.rename(columns={first: "item"})
    key_path = Path(path).parent / BLIND_KEY
    if not key_path.exists():
        raise SystemExit(f"{key_path} is missing: keep the sheet in the folder where the script wrote it.")
    needed = ["item", "my_label", "sure", "my_type"]
    missing = [c for c in needed if c not in sheet.columns]
    if missing:
        raise SystemExit(f"the sheet has no column(s) {missing}; found {list(sheet.columns)}")
    key = pd.read_csv(key_path, dtype=str, keep_default_na=False)
    data = key.merge(sheet[needed], on="item", how="left").fillna("")

    # my_label: E, F, B, N (or the full names); empty or "?" = could not decide. sure and my_type are optional.
    data["mine"] = [SHORT.get(v.strip().upper(), v.strip().upper()) for v in data.my_label]
    data.loc[data.mine.isin(["", "?"]), "mine"] = "?"
    sure = data.sure.str.strip().str.lower()
    bad = data[~data.mine.isin(LABELS + ["?"]) | ~sure.isin(["yes", "y", "no", "n", ""])]
    if len(bad):
        raise SystemExit(f"{len(bad)} row(s) are not understood, e.g. items {bad.item.head(10).tolist()}. my_label must "
                         "be E, F, B, N, or empty / ? if you could not decide; sure must be yes, no or empty.")
    data["my_type"] = data.my_type.str.strip().str.lower()
    unknown = sorted(set(data.my_type) - set(MY_TYPES) - {""})
    if unknown:
        print(f"note: my_type values outside the fixed list are kept as written: {unknown}\n")
    decided = data.mine != "?"
    has_sure = (sure != "").any()
    data["agree_gold"] = decided & (data.mine == data.gold)
    data["label_looks_wrong"] = np.select(
        [~decided, data.agree_gold, sure.isin(["yes", "y"]), sure.isin(["no", "n"])],
        ["undecided", "no", "yes", "unsure"], default="differ")

    errors, controls = data[data.group == "error"], data[data.group == "control"]
    print(f"{len(data)} rows in the blind sheet: {len(errors)} consistent errors and {len(controls)} rows every "
          f"model got right; you gave a label to {int(decided.sum())} and could not decide {int((~decided).sum())}\n")
    print("Your blind labels against the gold labels (95% interval in brackets):")
    for name, part in (("errors (models wrong)", errors), ("controls (models right)", controls)):
        if part.empty:
            continue
        n = len(part)
        undecided = int((part.mine == "?").sum())
        labelled = part[part.mine != "?"]
        differ = int((~labelled.agree_gold).sum())
        low, high = wilson(undecided, n)
        line = f"  {name:24s} {n:3d} rows | could not decide: {undecided:3d} ({undecided / n:.0%}) [{low:.0%}, {high:.0%}]"
        if len(labelled):
            low, high = wilson(differ, len(labelled))
            line += (f" | of the {len(labelled)} you labelled, you differ from gold: {differ:3d} "
                     f"({differ / len(labelled):.0%}) [{low:.0%}, {high:.0%}]")
        if has_sure:
            sure_differ = int((part.label_looks_wrong == "yes").sum())
            line += f" | differ and sure: {sure_differ}"
        print(line)
    differ = errors[decided[errors.index] & ~errors.agree_gold]
    if len(differ):
        print(f"\nOn the {len(differ)} errors where you differ from gold, your label is the models' answer "
              f"in {int((differ.mine == differ.model_said).sum())}.")

    # Did YOU label the two orders of a pair consistently? (the project's SoftCons, for a human)
    val = read_reference(PROCESSED_DIR / "val.csv").set_index("instance_id")
    label_of = dict(zip(data.instance_id, data.mine))
    item_of = dict(zip(data.instance_id, data.item))
    pairs = [(a, b) for a, b in zip(data.instance_id, data.instance_id.map(val.reverse_pair_id))
             if isinstance(b, str) and b in label_of and a < b]
    both = [(a, b) for a, b in pairs if label_of[a] != "?" and label_of[b] != "?"]
    mixed = [(a, b) for a, b in both if label_of[b] != REVERSE_LABEL[label_of[a]]]
    print(f"\nPairs that appear in both orders: {len(pairs)}; you labelled both orders in {len(both)}, "
          f"consistently under swapping in {len(both) - len(mixed)}")
    for a, b in mixed:
        print(f"   items {item_of[a]} and {item_of[b]}: {label_of[a]} and {label_of[b]} "
              f"(the swap of {label_of[a]} is {REVERSE_LABEL[label_of[a]]})")
    one_side = [(a, b) for a, b in pairs if (label_of[a] == "?") != (label_of[b] == "?")]
    if one_side:
        print(f"   labelled in one order only: items " + ", ".join(f"{item_of[a]}/{item_of[b]}" for a, b in one_side))

    if (data.my_type != "").any():
        print("\nerrors by your type and kind (MISSED_NEG: gold N, predicted otherwise; FALSE_NEG: predicted N, "
              "gold otherwise)")
        print(pd.crosstab(errors.my_type, errors.kind, margins=True).to_string())
        print("\nerrors by your type and label_looks_wrong")
        print(pd.crosstab(errors.my_type, errors.label_looks_wrong, margins=True).to_string())
        if len(controls):
            print("\ncontrols by your type:", {k: int(v) for k, v in controls.my_type.value_counts().items()})
    else:
        print("\nmy_type is empty here: do the error types for the 67 errors in errors.csv (now that the blind "
              "labels are done, seeing the answers there is fine), then run --tally on errors_annotated.csv.")
    print(BLIND_GUIDE)
    out = Path(path).parent / "annotation_results.csv"
    data.rename(columns={"mine": "my_label_full"}).to_csv(out, index=False, lineterminator="\n")
    print(f"saved {out} (the sheet joined with the answers: use it for the report's examples)")


# ---------------------------------------------------------------- features and neighbours

def suggest_type(row):
    """A first guess at the error type from the hand-made features. Only a starting point."""
    if row.same_numbers == 0:
        return "number/entity differs"
    if row.a_inside_b or row.b_inside_a:
        return "one phrase contains the other"
    if row.plural_only:
        return "singular/plural only"
    if row.shared_words == 0:
        return "no shared words (semantic)"
    if row.jaccard >= 0.5:
        return "high overlap, different meaning"
    return "partial overlap"


def pair_similarity(a, b, c, d):
    """Similarity of the unordered pair (a, b) to (c, d), by character trigrams; also says if swapped."""
    straight = (jaccard(a, c) + jaccard(b, d)) / 2
    swapped = (jaccard(a, d) + jaccard(b, c)) / 2
    return (swapped, True) if swapped > straight else (straight, False)


def nearest_neighbours(targets, pool):
    """For each target row, the most similar pool pairs, with the pool label seen in the target's direction."""
    pool_a = [trigrams(normalise(t)) for t in pool.text1]
    pool_b = [trigrams(normalise(t)) for t in pool.text2]
    pool_group = pool.group.tolist()
    found = []
    for a_text, b_text, group in zip(targets.text1, targets.text2, targets.group):
        a, b = trigrams(normalise(a_text)), trigrams(normalise(b_text))
        scored = []
        for k in range(len(pool)):
            if pool_group[k] == group:  # the same phrase pair, or its reverse, is not a neighbour
                continue
            similarity, swapped = pair_similarity(a, b, pool_a[k], pool_b[k])
            scored.append((similarity, k, swapped))
        scored.sort(reverse=True)
        cells = {}
        for rank, (similarity, k, swapped) in enumerate(scored[:NEIGHBOURS], start=1):
            label = pool.label.iloc[k]
            cells[f"nn{rank}_text1"] = pool.text2.iloc[k] if swapped else pool.text1.iloc[k]
            cells[f"nn{rank}_text2"] = pool.text1.iloc[k] if swapped else pool.text2.iloc[k]
            cells[f"nn{rank}_label"] = REVERSE_LABEL[label] if swapped else label
            cells[f"nn{rank}_sim"] = round(similarity, 2)
        found.append(cells)
    return pd.DataFrame(found, index=targets.index)


# ---------------------------------------------------------------- label conflicts in the raw data

def label_conflicts():
    """Phrase pairs that appear with different labels in train and dev, in either order."""
    frames = []
    for split in ("train", "dev"):
        path = RAW_DIR / f"dico_nli_{split}_track1_reference.csv"
        if not path.exists():
            print(f"(label audit skipped: {path.name} is missing; run src/download_data.py)")
            return None
        frame = read_reference(path)
        frame["split"] = split
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["group"] = [group_key(a, b) for a, b in zip(data.text1, data.text2)]
    data["in_key_order"] = [normalise(a) <= normalise(b) for a, b in zip(data.text1, data.text2)]
    # Each label as if the pair were written in its key's order, so (A, B) FORWARD and (B, A) BACKWARD agree.
    data["label_in_key_order"] = data.label.where(data.in_key_order, data.label.map(REVERSE_LABEL))
    answers = data.groupby("group").label_in_key_order.nunique()
    conflicting = data[data.group.isin(answers[answers > 1].index)].sort_values(["group", "split"])
    return conflicting


def swap_evidence(rows):
    """True only if the order of a NEGATIVE_OTHER row carries no other label while the swapped order does.

    If the SAME order also carries another label, the rows simply disagree (label noise). That says
    nothing about what swapping does, because the other label's reverse always shows up in the swapped
    order as well.
    """
    others = rows[rows.label != WEAK]
    for order in set(rows.loc[rows.label == WEAK, "in_key_order"]):
        if not (others.in_key_order == order).any() and (others.in_key_order != order).any():
            return True
    return False


def report_conflicts(conflicting, out):
    if conflicting is None:
        return
    groups = conflicting.group.nunique()
    print("\n=== label conflicts in the raw data (train + dev) ===")
    print(f"{groups} phrase pair(s) have more than one label, {len(conflicting)} rows")
    mixed = conflicting.groupby("group").filter(lambda g: (g.label == WEAK).any() and (g.label != WEAK).any())
    print(f"  of these, {mixed.group.nunique()} mix NEGATIVE_OTHER with another label:")
    swapped = [g for g, rows in mixed.groupby("group") if swap_evidence(rows)]
    print(f"    {mixed.group.nunique() - len(swapped)} disagree in the SAME order (one ordered pair, two labels: "
          "label noise, no evidence about swapping)")
    print(f"    {len(swapped)} label only the SWAPPED order differently (only these would contradict our "
          "NEGATIVE_OTHER -> NEGATIVE_OTHER assumption)")
    for group, rows in conflicting.groupby("group"):
        print(f"  {group}")
        for _, r in rows.iterrows():
            print(f"      [{r.split}] {r.text1!r} -> {r.text2!r}: {r.label}")
    conflicting.drop(columns=["in_key_order", "label_in_key_order"]).to_csv(
        out / "label_conflicts.csv", index=False, lineterminator="\n")


# ---------------------------------------------------------------- main

def main():
    args = parse_args()
    if args.tally:
        tally(args.tally)
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.control:
        check_sheet_free(out)

    rows = read_reference(args.rows).reset_index(drop=True)
    if args.prob_files:
        files = args.prob_files
    else:
        files = sorted(f for e in args.experiments
                       for f in glob.glob(str(ROOT / "results" / "deberta" / f"{e}_seed*" / "val_probabilities.csv")))
    if not files:
        raise SystemExit("No probability files found. Unzip the Colab results into results/deberta/ first.")
    print(f"{len(rows)} rows, {len(files)} models: " + ", ".join(Path(f).parent.name for f in files))

    gold = rows.label.map({label: k for k, label in enumerate(LABELS)}).to_numpy()
    position = {instance_id: i for i, instance_id in enumerate(rows.instance_id)}
    predictions, probs_ab = [], []
    for file in files:
        ids, p_ab, _ = read_probs(file)
        order = np.array([position[i] for i in ids])  # put the file's rows in the order of `rows`
        aligned = np.empty_like(p_ab)
        aligned[order] = p_ab
        probs_ab.append(aligned)
        predictions.append(aligned.argmax(axis=1))
    predictions, probs_ab = np.array(predictions), np.array(probs_ab)  # (models, rows), (models, rows, 4)
    n_models = len(files)

    wrong = predictions != gold
    n_wrong = wrong.sum(axis=0)
    mean_probs = probs_ab.mean(axis=0)
    neg = LABELS.index(WEAK)

    table = rows[["instance_id", "pair_id", "text1", "text2", "label", "group"]].copy()
    table = table.rename(columns={"label": "gold"})
    table["n_models"], table["n_wrong"] = n_models, n_wrong
    table["wrong_share"] = (n_wrong / n_models).round(2)
    table["consistent"] = table.wrong_share >= args.consistent_share
    wrong_votes = [np.bincount(predictions[wrong[:, i], i], minlength=4) for i in range(len(rows))]
    table["most_common_wrong_pred"] = [LABELS[v.argmax()] if v.sum() else "" for v in wrong_votes]
    table["ensemble_pred"] = [LABELS[k] for k in mean_probs.argmax(axis=1)]
    table["p_gold"] = mean_probs[np.arange(len(rows)), gold].round(3)
    table["p_neg"] = mean_probs[:, neg].round(3)
    table["confidence"] = mean_probs.max(axis=1).round(3)
    table["kind"] = np.select(
        [n_wrong == 0, gold == neg, table.most_common_wrong_pred == WEAK],
        ["CORRECT", "MISSED_NEG", "FALSE_NEG"], default="OTHER_CONFUSION")

    # Hand-made features and a first guess at the type (the tf-idf weights come from training phrases only).
    train_part = read_reference(PROCESSED_DIR / "train_part.csv")
    features = make_features(rows, fit_tfidf(pd.concat([train_part.text1, train_part.text2])))
    table = pd.concat([table, features[ALL]], axis=1)
    table["suggested_type"] = [suggest_type(r) for r in table.itertuples()]

    # The nearest training pairs, for every consistent error.
    errors = table[(table.kind != "CORRECT")].copy()
    pool = pd.concat([train_part, read_reference(PROCESSED_DIR / "val.csv")], ignore_index=True)
    neighbours = nearest_neighbours(errors[errors.consistent], pool)
    errors = errors.join(neighbours)
    errors["my_type"], errors["label_looks_wrong"] = "", ""
    errors = errors.sort_values(["consistent", "kind", "wrong_share"], ascending=[False, True, False])
    errors.drop(columns=["group"]).to_csv(out / "errors.csv", index=False, lineterminator="\n")

    # ------------------------------------------------------------ what to read first
    neg_gold = int((gold == neg).sum())
    print(f"\n=== errors on {len(rows)} rows ===")
    print(f"rows wrong in at least one model: {len(errors)}; consistent (wrong in >= "
          f"{args.consistent_share:.0%} of the {n_models} models): {int(errors.consistent.sum())}; "
          f"seed noise only: {int((~errors.consistent).sum())}")
    print(f"\nrows by kind and consistency (gold {WEAK} rows: {neg_gold}):")
    print(pd.crosstab(errors.kind, errors.consistent, margins=True).to_string())
    consistent = errors[errors.consistent]
    print("\nconsistent errors by the suggested type (a first guess from word overlap, not a judgement):")
    print(pd.crosstab(consistent.suggested_type, consistent.kind, margins=True).to_string())
    confident = consistent[consistent.p_gold < 0.1]
    print(f"\nconsistent errors where the models gave the gold label under 10%: {len(confident)} "
          f"of {len(consistent)} (sure and wrong: the first place to look for label problems)")
    close_mask = np.array([any(r.get(f"nn{k}_sim", 0) >= 0.7 and r.get(f"nn{k}_label") != r["gold"]
                               for k in (1, 2, 3)) for _, r in consistent.iterrows()], dtype=bool)
    close = consistent[close_mask]
    print(f"consistent errors with a very similar training pair (similarity >= 0.7) carrying a "
          f"different label than the gold label: {len(close)}")

    report_conflicts(label_conflicts(), out)

    print(f"\nsaved {out / 'errors.csv'}")
    if args.control:
        write_blind_sheet(table, consistent, args, out)
        return
    print("NEXT: open it, and for the rows with consistent = True fill in my_type and label_looks_wrong.")
    print("Look first at the rows sorted to the top (consistent errors). Columns nn1..nn3 are the most")
    print("similar training pairs with their labels. Save as errors_annotated.csv, then run with --tally.")


if __name__ == "__main__":
    main()
