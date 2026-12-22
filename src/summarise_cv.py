"""Steps 2 and 5 (laptop, no GPU): turn the saved fold probabilities into out-of-fold results.

Reads results/cv/<tag>/seed*/<fold>/epoch_probs.npz (made by src/run_cv.py), puts the held-out
predictions of all folds together (each labelled row is predicted once by a model that never
saw it), and scores them with the official scorer, epoch by epoch, with argmax and with joint decoding.

What it gives you
  - a table per epoch: weighted F1, SoftCons, HardCons, the selection score and NEGATIVE_OTHER F1,
    averaged over seeds. The epoch is chosen ONCE, from all 3,039 rows, by the project's rule
    (mean of weighted F1 and HardCons; ties go to the earlier epoch).
  - at that epoch: F1 per label, the spread across folds (how noisy a single 436-row split was),
    and the predictions/probabilities that the other scripts use:
        results/cv/<tag>/oof_predictions.csv     official format, for src/bootstrap_ci.py
        results/cv/<tag>/oof_probabilities.csv   for src/error_analysis.py (--prob-files)
        results/cv/<tag>/reference.csv, rows.csv the rows these predictions belong to
        results/cv/<tag>/summary.csv, best.json  the numbers
  - with several --tag, a side-by-side table at each tag's chosen epoch.

Run from the project root, after unzipping the Colab results into results/cv/:
    python src/summarise_cv.py --tag e3_cv
    python src/summarise_cv.py --tag e3_cv --tag b1_cv --tag b2_cv
    python src/summarise_cv.py --tag b1_cv --decode argmax      # the binary head needs no joint decoding

Comparing two settings with a confidence interval (the OOF files above are the input):
    python src/bootstrap_ci.py --reference results/cv/e3_cv/reference.csv \
        --system "E3=results/cv/e3_cv/oof_predictions.csv" \
        --system "B1=results/cv/b1_cv/oof_predictions.csv" --compare "B1,E3" --out results/bootstrap_cv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import LABELS, REFERENCE_COLUMNS, ROOT
from evalutil import NAMES, decode, load_all_rows, official_report, report_metrics, write_probs

WEAK = "NEGATIVE_OTHER"
SCORES = ["weighted_f1", "soft_cons", "hard_cons", "selection", f"f1_{WEAK}"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", action="append", required=True)
    parser.add_argument("--cv-root", default=str(ROOT / "results" / "cv"))
    parser.add_argument("--decode", choices=["argmax", "joint"], default="joint",
                        help="the decoding used to choose the epoch and to write the OOF files")
    parser.add_argument("--epoch", type=int, help="use this epoch instead of the best one")
    parser.add_argument("--min-epoch", type=int, default=1, help="epoch 0 (before training) is never chosen")
    parser.add_argument("--allow-partial", action="store_true", help="accept tags with unfinished folds")
    return parser.parse_args()


def load_tag(tag_dir, allow_partial):
    """{seed: (ids, epochs, probs)} with probs of shape (epochs, rows, 2, 4), rows sorted by instance_id."""
    expected = json.loads((tag_dir / "run_args.json").read_text(encoding="utf-8"))
    n_folds = expected["folds"] if expected["split"] == "cv" else 1
    data, fold_ids = {}, {}
    for seed_dir in sorted(tag_dir.glob("seed*")):
        parts, names = [], []
        for fold_dir in sorted(p for p in seed_dir.iterdir() if p.is_dir()):
            if (fold_dir / "summary.json").exists():
                parts.append(np.load(fold_dir / "epoch_probs.npz"))
                names.append(fold_dir.name)
        if len(parts) < n_folds and not allow_partial:
            raise SystemExit(f"{seed_dir}: only {len(parts)} of {n_folds} folds finished "
                             "(use --allow-partial to look at what there is)")
        if not parts:
            continue
        ids = np.concatenate([p["instance_id"] for p in parts])
        epochs = parts[0]["epochs"]
        assert all((p["epochs"] == epochs).all() for p in parts), "folds saved different epochs"
        probs = np.concatenate([p["probs"] for p in parts], axis=1)
        order = np.argsort(ids)
        data[seed_dir.name] = (ids[order], epochs, probs[:, order])
        if not fold_ids:
            fold_ids = {name: set(map(str, p["instance_id"])) for name, p in zip(names, parts)}
    if not data:
        raise SystemExit(f"no finished runs under {tag_dir}")
    first_ids = next(iter(data.values()))[0]
    assert all((v[0] == first_ids).all() for v in data.values()), "seeds cover different rows"
    return data, fold_ids


def predictions(ids, probs_epoch, mode):
    """probs_epoch: (rows, 2, 4) -> official prediction table."""
    index = decode(probs_epoch[:, 0], probs_epoch[:, 1], mode)
    return pd.DataFrame({"instance_id": ids, "label": NAMES[index]})


def summarise_tag(tag, args):
    tag_dir = Path(args.cv_root) / tag
    data, fold_ids = load_tag(tag_dir, args.allow_partial)
    seeds = sorted(data)
    ids, epochs, _ = data[seeds[0]]

    rows = load_all_rows().set_index("instance_id").loc[ids].reset_index()
    reference = rows[REFERENCE_COLUMNS]
    reference.to_csv(tag_dir / "reference.csv", index=False, lineterminator="\n")
    rows.to_csv(tag_dir / "rows.csv", index=False, lineterminator="\n")
    pairs = int(rows.reverse_pair_id.notna().sum() // 2)
    print(f"\n==================== {tag} ====================")
    print(f"{len(rows)} out-of-fold rows ({pairs} reversible pairs), {len(seeds)} seed(s), "
          f"{len(fold_ids)} fold(s), epochs {epochs.tolist()}")

    records = []
    for e, epoch in enumerate(epochs):
        for mode in ("argmax", "joint"):
            per_seed = [report_metrics(official_report(reference, predictions(ids, data[s][2][e], mode)))
                        for s in seeds]
            mean = pd.DataFrame(per_seed).mean()
            record = {"epoch": int(epoch), "decode": mode, "kind": "seed mean", **mean.to_dict()}
            record["selection_std_seeds"] = pd.DataFrame(per_seed).selection.std() if len(seeds) > 1 else np.nan
            records.append(record)
        if len(seeds) > 1:  # the seeds' probabilities averaged, then decoded
            mean_probs = np.mean([data[s][2][e] for s in seeds], axis=0)
            for mode in ("argmax", "joint"):
                report = report_metrics(official_report(reference, predictions(ids, mean_probs, mode)))
                records.append({"epoch": int(epoch), "decode": mode, "kind": "seed ensemble", **report})
    table = pd.DataFrame(records)
    table.to_csv(tag_dir / "summary.csv", index=False, float_format="%.4f", lineterminator="\n")

    chosen = table[(table.decode == args.decode) & (table.kind == "seed mean") & (table.epoch >= args.min_epoch)]
    if args.epoch is not None:
        best = chosen[chosen.epoch == args.epoch]
        if best.empty:
            raise SystemExit(f"epoch {args.epoch} was not saved: {epochs.tolist()}")
        best_epoch = args.epoch
    else:
        best_epoch = int(chosen.loc[chosen.selection.idxmax(), "epoch"])  # idxmax takes the first: the earlier epoch
    print(f"\nscores per epoch, mean over seeds, {args.decode} decoding (selection = mean of weighted F1 and HardCons)")
    show = chosen[["epoch"] + SCORES].copy()
    show[""] = np.where(show.epoch == best_epoch, "<- chosen", "")
    print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    e = list(epochs).index(best_epoch)
    mean_probs = np.mean([data[s][2][e] for s in seeds], axis=0)
    final = predictions(ids, mean_probs, args.decode)
    final.to_csv(tag_dir / "oof_predictions.csv", index=False, lineterminator="\n")
    write_probs(tag_dir / "oof_probabilities.csv", ids, mean_probs[:, 0], mean_probs[:, 1], gold=rows.label.to_numpy())

    full = report_metrics(official_report(reference, final))
    print(f"\nat epoch {best_epoch} ({'seed-averaged probabilities' if len(seeds) > 1 else 'one seed'}, "
          f"{args.decode}): " + "  ".join(f"{m} {full[m]:.3f}" for m in SCORES))
    print("F1 per gold label: " + "  ".join(f"{label} {full[f'f1_{label}']:.3f}" for label in LABELS))

    spread = []
    for name, members in sorted(fold_ids.items()):
        mask = rows.instance_id.isin(members).to_numpy()
        sub = reference[mask].reset_index(drop=True)
        metrics = report_metrics(official_report(sub, final[mask].reset_index(drop=True)))
        spread.append({"fold": name, "rows": int(mask.sum()), **{m: metrics[m] for m in SCORES}})
    spread = pd.DataFrame(spread)
    if len(spread) > 1:
        print("\nspread across folds at that epoch (one fold is about the size of the old validation split):")
        print(spread.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print("std across folds: " + "  ".join(f"{m} {spread[m].std():.3f}" for m in SCORES))
    (tag_dir / "best.json").write_text(json.dumps(
        {"tag": tag, "epoch": best_epoch, "decode": args.decode, "seeds": seeds,
         "scores": {m: float(full[m]) for m in full}}, indent=2) + "\n", encoding="utf-8")
    return {"tag": tag, "epoch": best_epoch, **{m: full[m] for m in SCORES}}


def main():
    args = parse_args()
    results = [summarise_tag(tag, args) for tag in args.tag]
    if len(results) > 1:
        print("\n==================== settings side by side, each at its own chosen epoch ====================")
        print(pd.DataFrame(results).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print("\nA gap of about 0.01 here is 15 pairs of 1,280: far less noisy than the old split, but still run "
              "src/bootstrap_ci.py (command in the header of this file) before calling a winner.")


if __name__ == "__main__":
    main()
