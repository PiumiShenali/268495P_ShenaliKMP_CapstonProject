"""Steps 2 and 5 (GPU, Colab): train on the folds of a grouped cross-validation, or on the old split.

One call trains one SETTING (a "tag") on every fold, for one or more seeds, and saves the
probabilities of every epoch for the held-out rows. Nothing is chosen here: the epoch and the
comparison between settings are made afterwards, on all folds together, by src/summarise_cv.py.

Folds: grouped and stratified over all 3,039 labelled training rows (train_part + val), 5 folds,
the same rule as the train/validation split (a phrase pair, its reverse and its copies never
straddle two folds). The official dev set (the test set) is never touched.

Settings to run (each takes roughly 15-25 minutes on a Colab T4 with 5 folds, 1 seed):
    # the current model, as a reference: 4-way DeBERTa (E3)
    python src/run_cv.py --tag e3_cv --head four --init deberta
    # step 5, plain DeBERTa with the binary-entailment head
    python src/run_cv.py --tag b1_cv --head binary --init deberta
    # binary head starting from the NLI checkpoint (its own entailment output is reused)
    python src/run_cv.py --tag b2_cv --head binary --init nli
    # binary head + extra entailment data first (check the task rules on external data!)
    python src/run_cv.py --tag b3_cv --head binary --init nli --external mnli,snli,anli

Useful options:
    --seeds 13 42 2027      more seeds (the cross-validation is repeated for each)
    --epochs 8              fixed number of epochs (no early stopping)
    --neg-reverse           binary head: also train (B, A) as "not entailed" for every NEGATIVE_OTHER row
                            (only after the error analysis shows NEGATIVE_OTHER really is swap-symmetric)
    --split val             the old train_part -> val split instead of the folds (to compare with
                            results/validation_scores.csv)
    --out-root PATH         where to save (on Colab: a folder on Google Drive)

A finished fold is skipped, so after a Colab disconnect just run the same command again.
"""
import argparse
import json
from pathlib import Path

from common import PROCESSED_DIR, REFERENCE_COLUMNS, ROOT, read_reference
import fitlib
from train import MODEL_NAME, MODEL_REVISION, NLI_MODEL_NAME, NLI_MODEL_REVISION

STARTS = {"deberta": (MODEL_NAME, MODEL_REVISION), "nli": (NLI_MODEL_NAME, NLI_MODEL_REVISION)}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", required=True, help="name of this setting, e.g. e3_cv")
    parser.add_argument("--head", choices=["four", "binary"], default="four")
    parser.add_argument("--init", choices=sorted(STARTS), default="deberta")
    parser.add_argument("--split", choices=["cv", "val"], default="cv")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fold-seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lambda-cons", type=float, default=0.0)
    parser.add_argument("--neg-reverse", action="store_true")
    parser.add_argument("--external", default="", help="comma list of mnli,snli,anli (binary head only)")
    parser.add_argument("--external-rows", type=int, default=20000)
    parser.add_argument("--external-epochs", type=int, default=1)
    parser.add_argument("--out-root", default=str(ROOT / "results" / "cv"))
    return parser.parse_args()


def main():
    args = parse_args()
    if args.head == "four" and (args.external or args.neg_reverse):
        raise SystemExit("--external and --neg-reverse are for --head binary")
    if args.head == "binary" and args.lambda_cons:
        raise SystemExit("--lambda-cons is for --head four (the binary head is consistent by construction)")
    if args.external:
        print("REMINDER: extra training data must be allowed by the task rules (see the organisers' FAQ on "
              "external data). Check before you report a result that uses it.\n")

    rows = fitlib.load_all_rows()
    if args.head == "binary":
        fitlib.check_direction(rows)

    if args.split == "cv":
        fold = fitlib.get_folds(rows, args.folds, args.fold_seed)
        jobs = [(f"fold{f}", rows[fold != f], rows[fold == f]) for f in range(args.folds)]
    else:
        jobs = [("val", read_reference(PROCESSED_DIR / "train_part.csv"), read_reference(PROCESSED_DIR / "val.csv"))]

    tag_dir = Path(args.out_root) / args.tag
    tag_dir.mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in vars(args).items() if k not in ("out_root", "seeds")}
    settings_file = tag_dir / "run_args.json"
    if settings_file.exists():
        if json.loads(settings_file.read_text(encoding="utf-8")) != settings:
            raise SystemExit(f"{tag_dir} already holds a different setting. Choose a new --tag.")
    else:
        settings_file.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    model_name, revision = STARTS[args.init]
    for seed in args.seeds:
        for name, train_df, eval_df in jobs:
            cfg = fitlib.FitConfig(
                run_name=f"{args.tag}_seed{seed}_{name}", head=args.head, model_name=model_name,
                model_revision=revision, lr=args.lr, seed=seed, epochs=args.epochs,
                lambda_cons=args.lambda_cons, neg_reverse=args.neg_reverse, external=args.external,
                external_rows=args.external_rows, external_epochs=args.external_epochs)
            fitlib.fit(cfg, train_df, eval_df, tag_dir / f"seed{seed}" / name,
                       eval_reference=eval_df[REFERENCE_COLUMNS],
                       eval_at_start=args.head == "binary" and args.init == "nli")
    print(f"all folds done. On the laptop: python src/summarise_cv.py --tag {args.tag}")


if __name__ == "__main__":
    main()
