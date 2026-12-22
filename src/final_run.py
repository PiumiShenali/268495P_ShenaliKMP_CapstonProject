"""Step 4: the final run. Train on all labelled rows with a recipe fixed in advance, test ONCE.

Two sub-commands, so that training (GPU) and scoring (laptop) stay apart:

  train  trains on all 3,039 labelled training rows (train_part + val), for a FIXED number of epochs
         that you take from the cross-validation (src/summarise_cv.py), once per seed, and saves the
         test probabilities of the last epoch only. It computes no test score and keeps no per-epoch
         test predictions, so there is nothing to choose on the test set.

  score  averages the seeds, decodes with the decoding you name, writes the official predictions file and
         scores it on the full test set (660 rows) and on the clean view (644 rows, without the phrase
         pairs that also occur in train), with 95% bootstrap intervals. It refuses to run a second time
         for the same tag, because a second look with another epoch or decoding is tuning on the test set.

`score` runs on Colab (same --out-root as `train`) or on the laptop after copying results/final/<tag>
from Drive: run_args.json stores the test file relative to the project root, so either works.

Decide these BEFORE `train` and write them down: head, init, epochs, seeds, decoding.
    # example: the 4-way model, 3 seeds, the epoch the cross-validation chose
    python src/final_run.py train --tag final_e3 --head four --init deberta --epochs 4 --seeds 13 42 2027
    python src/final_run.py score --tag final_e3 --decode joint
    # example: binary head from the NLI checkpoint (consistent by construction: use argmax)
    python src/final_run.py train --tag final_b2 --head binary --init nli --epochs 3 --seeds 13 42 2027
    python src/final_run.py score --tag final_b2 --decode argmax

Predictions for a hidden test file that has no labels: pass --test-file PATH to `train` (a CSV with
instance_id, text1, text2 and the other official columns). `score` then only writes predictions.csv.
The "test set" of this project is the official dev set, data/processed/test.csv.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import LABELS, PROCESSED_DIR, REFERENCE_COLUMNS, ROOT, read_reference
from evalutil import NAMES, decode, load_all_rows, official_report, report_metrics, write_probs

STARTS = ("deberta", "nli")
SHOWN = ["weighted_f1", "soft_cons", "hard_cons", "f1_NEGATIVE_OTHER", "macro_f1"]


def portable(path):
    """The path relative to the project root when it lies inside it, so that run_args.json written on
    Colab (/content/...) still works when `score` runs on the laptop."""
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def resolve(path):
    """Undo portable(): a relative path is relative to the project root on this machine."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train on all labelled rows and save the test probabilities")
    train.add_argument("--tag", required=True)
    train.add_argument("--head", choices=["four", "binary"], required=True)
    train.add_argument("--init", choices=STARTS, required=True)
    train.add_argument("--epochs", type=int, required=True, help="from the cross-validation, not from the test set")
    train.add_argument("--seeds", type=int, nargs="+", default=[13, 42, 2027])
    train.add_argument("--lr", type=float, default=3e-5)
    train.add_argument("--lambda-cons", type=float, default=0.0)
    train.add_argument("--neg-reverse", action="store_true")
    train.add_argument("--external", default="")
    train.add_argument("--external-rows", type=int, default=20000)
    train.add_argument("--external-epochs", type=int, default=1)
    train.add_argument("--test-file", default=str(PROCESSED_DIR / "test.csv"))
    train.add_argument("--save-models", metavar="DIR", help="also save each final model here (for the demo)")
    train.add_argument("--out-root", default=str(ROOT / "results" / "final"))

    score = sub.add_parser("score", help="average the seeds, decode, write predictions, score once")
    score.add_argument("--tag", required=True)
    score.add_argument("--decode", choices=["argmax", "joint"], required=True,
                       help="fixed in advance (binary head: argmax)")
    score.add_argument("--n-boot", type=int, default=5000)
    score.add_argument("--force", action="store_true", help="score again although this tag was already scored")
    score.add_argument("--out-root", default=str(ROOT / "results" / "final"))
    return parser.parse_args()


def run_train(args):
    import fitlib  # imports torch: only the training command needs it
    from train import MODEL_NAME, MODEL_REVISION, NLI_MODEL_NAME, NLI_MODEL_REVISION

    if args.head == "four" and (args.external or args.neg_reverse):
        raise SystemExit("--external and --neg-reverse are for --head binary")
    if args.head == "binary" and args.lambda_cons:
        raise SystemExit("--lambda-cons is for --head four")
    rows = load_all_rows()
    test = read_reference(args.test_file)
    if set(rows.instance_id) & set(test.instance_id):
        raise SystemExit("a test instance_id is also a training instance_id: stop and check the files")
    if args.head == "binary":
        fitlib.check_direction(rows)

    tag_dir = Path(args.out_root) / args.tag
    tag_dir.mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in vars(args).items() if k not in ("out_root", "seeds", "command", "save_models")}
    settings["test_file"] = portable(args.test_file)
    settings_file = tag_dir / "run_args.json"
    if settings_file.exists() and json.loads(settings_file.read_text(encoding="utf-8")) != settings:
        raise SystemExit(f"{tag_dir} already holds a different recipe. Choose a new --tag.")
    settings_file.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    model_name, revision = ((MODEL_NAME, MODEL_REVISION) if args.init == "deberta"
                            else (NLI_MODEL_NAME, NLI_MODEL_REVISION))
    print(f"final training on {len(rows)} labelled rows, predicting {len(test)} test rows; "
          f"no test score is computed here")
    for seed in args.seeds:
        cfg = fitlib.FitConfig(
            run_name=f"{args.tag}_seed{seed}", head=args.head, model_name=model_name, model_revision=revision,
            lr=args.lr, seed=seed, epochs=args.epochs, lambda_cons=args.lambda_cons,
            neg_reverse=args.neg_reverse, external=args.external, external_rows=args.external_rows,
            external_epochs=args.external_epochs)
        model_dir = Path(args.save_models) / cfg.run_name if args.save_models else None
        fitlib.fit(cfg, rows, test, tag_dir / f"seed{seed}", eval_reference=None, save_epochs=[args.epochs],
                   model_dir=model_dir)
        saved = np.load(tag_dir / f"seed{seed}" / "epoch_probs.npz")
        probs = saved["probs"][-1]
        write_probs(tag_dir / f"seed{seed}" / "test_probabilities.csv", saved["instance_id"], probs[:, 0], probs[:, 1])
    print(f"done. Next: python src/final_run.py score --tag {args.tag} --decode <argmax|joint>")


def run_score(args):
    from bootstrap_ci import Structure, system_ci  # numpy only

    tag_dir = Path(args.out_root) / args.tag
    marker = tag_dir / "SCORED.json"
    if marker.exists() and not args.force:
        raise SystemExit(f"{args.tag} was already scored ({marker.read_text(encoding='utf-8').strip()}). "
                         "Scoring it again with another choice is tuning on the test set. Use a new recipe and a "
                         "new --tag, or pass --force if you only want to print the same numbers again.")
    settings = json.loads((tag_dir / "run_args.json").read_text(encoding="utf-8"))
    test = read_reference(resolve(settings["test_file"]))

    files = sorted(tag_dir.glob("seed*/epoch_probs.npz"))
    if not files:
        raise SystemExit(f"no finished seeds in {tag_dir}")
    loaded = [np.load(f) for f in files]
    ids = loaded[0]["instance_id"]
    assert all((l["instance_id"] == ids).all() for l in loaded), "seeds list the test rows in different orders"
    probs = np.mean([l["probs"][-1] for l in loaded], axis=0)  # (rows, 2, 4): the last (only) saved epoch
    index = decode(probs[:, 0], probs[:, 1], args.decode)
    predictions = pd.DataFrame({"instance_id": ids, "label": NAMES[index]})
    predictions.to_csv(tag_dir / "predictions.csv", index=False, lineterminator="\n")
    print(f"{len(files)} seed(s) averaged, {args.decode} decoding, {len(predictions)} predictions written to "
          f"{tag_dir / 'predictions.csv'}")

    if "label" not in test.columns or test.label.isna().any():
        print("the test file has no labels: nothing to score. predictions.csv is the submission file.")
        return
    views = {"full test set": test}
    if "in_train" in test.columns:
        views["clean view (phrase pairs also in train removed)"] = test[test.in_train == "False"]
    rows = []
    for name, view in views.items():
        reference = view[REFERENCE_COLUMNS].reset_index(drop=True)
        subset = predictions.set_index("instance_id").loc[reference.instance_id].reset_index()
        metrics = report_metrics(official_report(reference, subset))
        structure = Structure(reference)
        ci = system_ci(structure, [structure.array(subset)], n_boot=args.n_boot)
        print(f"\n=== {name}: {len(reference)} rows, {len(structure.pair_first)} reversible pairs ===")
        for metric in SHOWN:
            point, low, high = ci[metric]
            print(f"  {metric:20s} {metrics[metric]:.3f}   95% interval [{low:.3f}, {high:.3f}]")
            rows.append({"view": name, "metric": metric, "score": metrics[metric], "low": low, "high": high})
        print("  F1 per label: " + "  ".join(f"{label} {metrics[f'f1_{label}']:.3f}" for label in LABELS))
    pd.DataFrame(rows).to_csv(tag_dir / "test_scores.csv", index=False, float_format="%.4f", lineterminator="\n")
    marker.write_text(json.dumps({"decode": args.decode, "time": time.strftime("%Y-%m-%d %H:%M")}), encoding="utf-8")
    print(f"\nsaved {tag_dir / 'test_scores.csv'}. The intervals cover test-set sampling, not seed variation.")
    print("Do not change the recipe after reading these numbers: report them as they are.")


def main():
    args = parse_args()
    run_train(args) if args.command == "train" else run_score(args)


if __name__ == "__main__":
    main()
