"""E6, part 1: predict the test set with the 9 saved DeBERTa models. No training and no scores.

The test set is the official dev set (data/processed/test.csv, 660 rows). This script only predicts it.
From the test file it reads three columns: instance_id (the row key), text1 and text2. It never reads
the label, pair_id or reverse_pair_id. It computes no score, so running it again (for example after
Colab disconnects) is not a second look at the test set. Scoring is a separate step on the laptop,
done once (src/score_test.py), as fixed in docs/test_protocol.md.

For each saved model (E3, E4 and O3; seeds 13, 42 and 2027):
  1. Load it from the models folder on Drive. src/train.py saved it at its best validation epoch.
  2. Validation check: predict the validation rows in both orders and compare the probabilities with
     the val_probabilities.csv saved when the model was trained (results/deberta/<run>/). Every
     probability must agree to within 0.001. This shows that the file on Drive is the model the
     validation numbers came from. If a model fails the check, the script stops before it predicts
     any test row with that model. No other model is put in its place.
  3. Predict the test rows in both orders: (text1, text2) and (text2, text1). The reversed order is
     made by swapping the row's own two phrases. The partner row in the file is never looked up.
  4. Save results/test/deberta/<run>/test_probabilities.csv (instance_id and the 8 probabilities, no
     label) and run_info.json (model, versions, device, validation check, code commit, test file hash).

A model whose run_info.json already exists is skipped, so the notebook can simply be run again.

On Colab (notebooks/07_predict_test.ipynb), from the project root:
    python src/predict_test.py --models /content/drive/MyDrive/dico-nli-capstone/models \
        --out /content/drive/MyDrive/dico-nli-capstone/results/test
It also runs on the laptop (CPU, slower) once the 9 model folders have been copied there.
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import LABELS, PROCESSED_DIR, ROOT
from evalutil import read_probs, write_probs
from final_run import portable
from scoring import VAL_REFERENCE
from train import predict_probs

# The 9 models fixed in docs/test_protocol.md: no model is added, dropped or replaced.
EXPERIMENTS = ("e3", "e4", "o3")
SEEDS = (13, 42, 2027)
RUNS = [f"{experiment}_seed{seed}" for experiment in EXPERIMENTS for seed in SEEDS]
TOLERANCE = 1e-3  # largest allowed difference from the saved validation probabilities
TEXT_COLUMNS = ["instance_id", "text1", "text2"]  # all the script reads from a data file
PROTOCOL = ROOT / "docs" / "test_protocol.md"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", required=True,
                        help="the folder with one sub-folder per saved model (e3_seed13, ...)")
    parser.add_argument("--out", default=str(ROOT / "results" / "test"),
                        help="the predictions go to OUT/deberta/<run>/")
    parser.add_argument("--runs", nargs="+", default=RUNS,
                        help="default: all 9 models of the protocol (a subset only for a trial)")
    parser.add_argument("--test-file", default=str(PROCESSED_DIR / "test.csv"))
    parser.add_argument("--val-dir", default=str(ROOT / "results" / "deberta"),
                        help="where each run's summary.json and val_probabilities.csv were saved")
    parser.add_argument("--batch-size", type=int, default=64, help="the same as in src/train.py")
    return parser.parse_args()


def read_texts(path):
    """Only the columns a model may see: the row key and the two phrases. Labels are not loaded."""
    table = pd.read_csv(path, usecols=TEXT_COLUMNS, dtype=str, keep_default_na=False, na_values=[""])
    if table.isna().any().any():
        raise SystemExit(f"{path} has an empty instance_id or phrase")
    return table[TEXT_COLUMNS]


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_commit():
    """The git commit of the code that made the predictions; it shows the protocol was committed first."""
    try:
        result = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def protocol_committed():
    """True if docs/test_protocol.md is in git with no uncommitted changes; None if git cannot be run."""
    try:
        tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", str(PROTOCOL)],
                                 capture_output=True)
        changed = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", str(PROTOCOL)],
                                 capture_output=True, text=True)
    except OSError:
        return None
    return tracked.returncode == 0 and not changed.stdout.strip()


def load_model(model_dir, device):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=torch.float32).to(device)
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    labels = [id2label[i] for i in range(len(id2label))]
    if labels != LABELS:
        raise SystemExit(f"{model_dir}: label order {labels} is not the project's {LABELS}")
    return tokenizer, model


def both_orders(model, tokenizer, table, max_length, device, batch_size):
    """p(A, B) and p(B, A) for every row; (B, A) swaps the row's own two phrases."""
    first, second = list(table.text1), list(table.text2)
    p_ab = predict_probs(model, tokenizer, first, second, max_length, device, batch_size)
    p_ba = predict_probs(model, tokenizer, second, first, max_length, device, batch_size)
    return p_ab, p_ba


def validation_check(model, tokenizer, val, saved_path, max_length, device, batch_size):
    """Does the loaded model give the validation probabilities that were saved when it was trained?"""
    ids, saved_ab, saved_ba = read_probs(saved_path)
    if list(ids) != list(val.instance_id):
        raise SystemExit(f"{saved_path} lists the validation rows in another order than {VAL_REFERENCE.name}")
    p_ab, p_ba = both_orders(model, tokenizer, val, max_length, device, batch_size)
    largest = float(max(np.abs(p_ab - saved_ab).max(), np.abs(p_ba - saved_ba).max()))
    return {"rows": len(val), "max_abs_diff": largest,
            "same_argmax": int((p_ab.argmax(axis=1) == saved_ab.argmax(axis=1)).sum()),
            "passed": largest < TOLERANCE}


def longest_pair(tokenizer, table):
    """Tokens in the longest (text1, text2) input, to check that nothing is cut off at max_length."""
    return max(len(ids) for ids in tokenizer(list(table.text1), list(table.text2))["input_ids"])


def main():
    args = parse_args()
    if not PROTOCOL.exists() or protocol_committed() is False:
        raise SystemExit("Commit docs/test_protocol.md first (with no uncommitted changes): the protocol is "
                         "fixed before any test prediction is made.")
    not_fixed =[run for run in args.runs if run not in RUNS]
    if not_fixed:
        raise SystemExit(f"not in the protocol's list of models: {not_fixed}")
    models_root, out_root, val_dir = Path(args.models), Path(args.out), Path(args.val_dir)
    missing = [run for run in args.runs if not (models_root / run / "config.json").exists()]
    if missing:
        raise SystemExit(f"no saved model for {missing} in {models_root}. The protocol fixes these models: "
                         "stop and check the folder, do not train or substitute another model.")

    test = read_texts(args.test_file)
    val = read_texts(VAL_REFERENCE)
    seen = set(read_texts(PROCESSED_DIR / "train_part.csv").instance_id) | set(val.instance_id)
    if seen & set(test.instance_id):
        raise SystemExit("a test instance_id is also a training or validation instance_id: stop and check the files")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shared = {"test_file": portable(args.test_file), "test_file_sha256": file_sha256(args.test_file),
              "test_rows": len(test), "code_commit": code_commit(),
              "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
              "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
    print(f"{len(args.runs)} model(s) from {models_root}; {len(test)} test rows, {len(val)} validation rows; "
          f"device {shared['device']}; code commit {shared['code_commit'][:7]}")
    print("Reads only instance_id, text1 and text2. No labels are loaded and no score is computed.\n")

    done = []
    for run in args.runs:
        out_dir = out_root / "deberta" / run
        info_path = out_dir / "run_info.json"
        if info_path.exists():
            print(f"{run}: already predicted, skipped (delete {out_dir} to predict it again)")
            done.append(json.loads(info_path.read_text(encoding="utf-8")))
            continue
        start = time.time()
        summary = json.loads((val_dir / run / "summary.json").read_text(encoding="utf-8"))
        max_length = summary["config"]["max_length"]
        tokenizer, model = load_model(models_root / run, device)

        check = validation_check(model, tokenizer, val, val_dir / run / "val_probabilities.csv",
                                 max_length, device, args.batch_size)
        print(f"{run}: validation check: largest difference {check['max_abs_diff']:.1e}, same label on "
              f"{check['same_argmax']} of {check['rows']} rows -> {'passed' if check['passed'] else 'FAILED'}")
        if not check["passed"]:
            raise SystemExit(f"{run} does not reproduce its saved validation probabilities (limit {TOLERANCE}). "
                             "Stop here: per docs/test_protocol.md this model is not used on the test set and "
                             "nothing is put in its place. Nothing was written for it.")

        longest = longest_pair(tokenizer, test)
        if longest > max_length:
            print(f"   NOTE: the longest test pair has {longest} tokens, more than max_length {max_length}; "
                  "it is cut off exactly as in training")
        p_ab, p_ba = both_orders(model, tokenizer, test, max_length, device, args.batch_size)
        write_probs(out_dir / "test_probabilities.csv", test.instance_id, p_ab, p_ba)
        info = {"run": run, "model_dir": str(models_root / run), "best_epoch": summary["best_epoch"],
                "trained_from": summary["model"], "max_length": max_length,
                "longest_test_pair_tokens": longest, "validation_check": check, **shared,
                "seconds": round(time.time() - start)}
        info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")  # last: marks the run done
        done.append(info)
        print(f"   test: {len(test)} rows predicted in both orders -> {out_dir / 'test_probabilities.csv'} "
              f"({info['seconds']}s)")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n{len(done)} of {len(args.runs)} model(s) predicted; validation checks all passed:",
          all(info["validation_check"]["passed"] for info in done))
    print("Next (laptop): copy results/test/ from Drive, then score ONCE with src/score_test.py "
          "(see docs/test_protocol.md).")


if __name__ == "__main__":
    main()
