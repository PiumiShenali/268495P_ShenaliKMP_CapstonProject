"""Shared training code for the cross-validation, binary-entailment and final runs (needs a GPU).

src/train.py is left exactly as it was, so every earlier result stays reproducible. This module
re-uses its helpers (units, batches, warm-up, consistency term) and adds what the new experiments
need:

  - fixed number of epochs and NO early stopping: the probabilities of every epoch are saved
    (epoch_probs.npz), so the epoch can be chosen afterwards from many folds, not from one run;
  - any train rows and any evaluation rows, so the same loop serves cross-validation, the old
    train/validation split, and the final run that trains on all labelled rows;
  - two heads:
      head="four"    the 4-way classifier of E3/E4 (cross-entropy, optional consistency term)
      head="binary"  ONE entailment question "does the first phrase entail the second?".
                     The 4 labels follow from asking it in both orders:
                       EQUIVALENCE = yes/yes, FORWARD = yes/no, BACKWARD = no/yes, NEGATIVE_OTHER = no/no
                     (see evalutil.four_from_entail). Reading (B, A) is the same model on swapped text, so
                     the two directions are consistent by construction, and any NLI data
                     (entailment vs not) can be used as extra training data.
  - optional extra entailment data (MNLI, SNLI, ANLI) before the DiCo-NLI training.

Nothing here is run by importing it.
"""
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import transformers
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import LABEL2ID, LABELS, PROCESSED_DIR, SPLITS_DIR, read_reference
from evalutil import four_from_entail, load_all_rows, official_report, report_metrics  # noqa: F401
from train import (MODEL_NAME, MODEL_REVISION, consistency_term, encode, make_batches, make_units,
                   set_seed, warmup_then_decay)

WEAK = "NEGATIVE_OTHER"
ENTAILING = ("EQUIVALENCE", "FORWARD_ENTAILMENT")  # labels in which the FIRST phrase entails the second
EXTERNAL_SETS = {  # name -> (Hugging Face dataset, splits). Labels: 0 entailment, 1 neutral, 2 contradiction
    "mnli": ("nyu-mll/multi_nli", ["train"]),
    "snli": ("stanfordnlp/snli", ["train"]),
    "anli": ("facebook/anli", ["train_r1", "train_r2", "train_r3"]),
}


@dataclass
class FitConfig:
    run_name: str
    head: str = "four"               # "four" or "binary"
    model_name: str = MODEL_NAME
    model_revision: str = MODEL_REVISION
    lr: float = 3e-5                 # E3's choice
    seed: int = 42
    epochs: int = 8                  # fixed: there is no early stopping
    lambda_cons: float = 0.0         # four head only (E4)
    batch_size: int = 16
    warmup: float = 0.1
    weight_decay: float = 0.01
    max_length: int = 64
    neg_reverse: bool = False        # binary head: also teach "(B, A) is not entailed" for each NEGATIVE_OTHER row
    external: str = ""               # binary head: comma list of mnli, snli, anli ("" = none)
    external_rows: int = 20000       # in total, half entailment and half not
    external_epochs: int = 1
    external_max_length: int = 128   # sentences are longer than phrases


# ---------------------------------------------------------------- data and folds

def make_folds(rows, k, seed):
    """Fold number per row (array in the order of `rows`): grouped by phrase pair, stratified by label.

    Grouped: a pair, its reverse and every copy of it land in the same fold, so a held-out fold never
    holds a phrase pair the model trained on (the same rule as the train/validation split).
    """
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    fold = np.full(len(rows), -1)
    for number, (_, held_out) in enumerate(splitter.split(rows, rows.label, groups=rows.group)):
        fold[held_out] = number
    by_id = dict(zip(rows.instance_id, fold))
    for instance_id, partner in zip(rows.instance_id, rows.reverse_pair_id):
        if isinstance(partner, str):
            assert by_id[instance_id] == by_id[partner], "a pair and its reverse are in different folds"
    return fold


def get_folds(rows, k, seed):
    """make_folds, checked against the saved file (data/splits/cv_folds_*.csv) so every run uses the same folds."""
    fold = make_folds(rows, k, seed)
    table = pd.DataFrame({"instance_id": rows.instance_id, "fold": fold}).sort_values("instance_id")
    path = SPLITS_DIR / f"cv_folds_k{k}_seed{seed}.csv"
    if path.exists():
        saved = pd.read_csv(path, dtype=str)
        if saved.values.tolist() != table.astype(str).values.tolist():
            raise SystemExit(f"These folds differ from the saved {path.name}. Check the scikit-learn version "
                             "(requirements pin 1.9.1). Nothing was run.")
    else:
        SPLITS_DIR.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False, lineterminator="\n")
        print(f"saved {path} (IDs only: commit it)")
    return fold


def check_direction(rows):
    """The binary head assumes FORWARD_ENTAILMENT means 'text1 entails text2'. Check it on the data.

    An entailing phrase is usually the more specific, longer one ("Japanese PM Shinzo Abe" entails "Abe"),
    so text1 should be longer than text2 more often for FORWARD than for BACKWARD rows.
    """
    difference = rows.text1.str.split().map(len) - rows.text2.str.split().map(len)
    forward = difference[rows.label == "FORWARD_ENTAILMENT"].mean()
    backward = difference[rows.label == "BACKWARD_ENTAILMENT"].mean()
    print(f"direction check: mean words(text1) - words(text2) is {forward:+.2f} for FORWARD, "
          f"{backward:+.2f} for BACKWARD")
    if not forward > backward:
        raise SystemExit("FORWARD rows do not have the longer text1. The meaning of FORWARD/BACKWARD may be "
                         "the other way round: stop and check the task description before using head=binary.")


# ---------------------------------------------------------------- model heads

def entail_index(model_config):
    """Index of the 'entailment' output: our own 2-label head, or an NLI checkpoint's 3-label head."""
    found = [int(k) for k, name in model_config.id2label.items() if str(name).lower().startswith("entail")]
    if len(found) != 1:
        raise SystemExit(f"cannot find the entailment class in {model_config.id2label}")
    return found[0]


def entail_logit(logits, index):
    """log P(entailment) - log P(everything else): its sigmoid is the probability of entailment."""
    others = [k for k in range(logits.shape[-1]) if k != index]
    return logits[:, index] - torch.logsumexp(logits[:, others], dim=-1)


def load_model(cfg):
    kwargs = dict(revision=cfg.model_revision, dtype=torch.float32)
    if cfg.head == "binary":
        if cfg.model_name == MODEL_NAME:  # plain DeBERTa: a fresh 2-label head
            return AutoModelForSequenceClassification.from_pretrained(
                cfg.model_name, num_labels=2, id2label={0: "not_entailment", 1: "entailment"},
                label2id={"not_entailment": 0, "entailment": 1}, **kwargs)
        return AutoModelForSequenceClassification.from_pretrained(cfg.model_name, **kwargs)  # keeps its NLI head
    return AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID,
        ignore_mismatched_sizes=cfg.model_name != MODEL_NAME, **kwargs)


@torch.no_grad()
def _logits(model, tokenizer, first, second, max_length, device, batch_size=64):
    model.eval()
    out = []
    for start in range(0, len(first), batch_size):
        inputs = encode(tokenizer, first[start:start + batch_size], second[start:start + batch_size],
                        max_length, device)
        out.append(model(**inputs).logits.float().cpu())
    return torch.cat(out)


def predict_both(model, tokenizer, df, cfg, device, entail_idx):
    """The 4 label probabilities of every row read as (A, B) and as (B, A): two arrays (rows, 4)."""
    first, second = list(df.text1), list(df.text2)
    logits_ab = _logits(model, tokenizer, first, second, cfg.max_length, device)
    logits_ba = _logits(model, tokenizer, second, first, cfg.max_length, device)
    if cfg.head == "four":
        return F.softmax(logits_ab, dim=-1).numpy(), F.softmax(logits_ba, dim=-1).numpy()
    p_ab = torch.sigmoid(entail_logit(logits_ab, entail_idx)).numpy()  # P(A entails B)
    p_ba = torch.sigmoid(entail_logit(logits_ba, entail_idx)).numpy()  # P(B entails A)
    return four_from_entail(p_ab, p_ba), four_from_entail(p_ba, p_ab)


# ---------------------------------------------------------------- extra entailment data

def load_external(names, rows, seed):
    """Sentence pairs from MNLI / SNLI / ANLI as (premise, hypothesis, 1 = entailment else 0), balanced."""
    from datasets import concatenate_datasets, load_dataset  # only needed when --external is used

    names = [n for n in names.split(",") if n]
    unknown = [n for n in names if n not in EXTERNAL_SETS]
    if unknown:
        raise SystemExit(f"unknown external set(s) {unknown}; choose from {sorted(EXTERNAL_SETS)}")
    rng = random.Random(seed)
    per_set = rows // len(names)
    first, second, target = [], [], []
    for name in names:
        path, splits = EXTERNAL_SETS[name]
        data = concatenate_datasets([load_dataset(path, split=s) for s in splits])
        data = data.filter(lambda example: example["label"] in (0, 1, 2))  # SNLI has -1 for "no gold label"
        entail = [i for i, label in enumerate(data["label"]) if label == 0]
        other = [i for i, label in enumerate(data["label"]) if label != 0]
        rng.shuffle(entail)
        rng.shuffle(other)
        chosen = data.select(sorted(entail[:per_set // 2] + other[:per_set // 2]))
        first += chosen["premise"]
        second += chosen["hypothesis"]
        target += [1.0 if label == 0 else 0.0 for label in chosen["label"]]
        print(f"external {name}: {len(chosen)} pairs ({sum(t == 1.0 for t in target[-len(chosen):])} entailment)")
    return first, second, target


# ---------------------------------------------------------------- the training loop

def run_training(model, tokenizer, device, cfg, text1, text2, units, n_epochs, loss_fn, rng,
                 max_length, after_epoch=None, label=""):
    """n_epochs of AdamW with warm-up and linear decay over a list of training units."""
    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=cfg.lr)
    steps_per_epoch = len(make_batches(units, cfg.batch_size, random.Random(cfg.seed)))
    total = n_epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_then_decay(int(cfg.warmup * total), total))
    for epoch in range(1, n_epochs + 1):
        started = time.time()
        model.train()
        loss_sum, row_count = 0.0, 0
        for batch in make_batches(units, cfg.batch_size, rng):
            rows = [i for unit in batch for i in unit]
            inputs = encode(tokenizer, [text1[i] for i in rows], [text2[i] for i in rows], max_length, device)
            loss = loss_fn(model(**inputs).logits, batch, rows)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(rows)
            row_count += len(rows)
        seconds = time.time() - started
        if after_epoch is not None:
            after_epoch(epoch, loss_sum / row_count, seconds)
        else:
            print(f"{label} epoch {epoch:2d}  loss {loss_sum / row_count:.4f}  ({seconds:.0f}s)")


def fit(cfg, train_df, eval_df, out_dir, *, eval_reference=None, save_epochs=None, eval_at_start=False,
        model_dir=None):
    """Train on train_df for cfg.epochs epochs; after each epoch, predict eval_df in both directions.

    eval_reference: the official reference rows of eval_df. With it, every epoch is also scored
        (progress output only; no epoch is chosen here). Leave it None for the final test run, so
        that no test score is computed during training.
    save_epochs: which epochs' probabilities to keep (None = all of them).
    eval_at_start: also predict before any DiCo-NLI training (epoch 0). With an NLI checkpoint this is
        its zero-shot reading of the pairs.
    Saves epoch_probs.npz (instance_id, epochs, probs of shape (epochs, rows, 2, 4): [:, :, 0] is
    (A, B), [:, :, 1] is (B, A)), history.csv and, last, summary.json. A run with a summary.json is skipped.
    """
    out_dir = Path(out_dir)
    if (out_dir / "summary.json").exists():
        print(f"{cfg.run_name}: already finished (delete {out_dir} to run it again)")
        return json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.head not in ("four", "binary"):
        raise SystemExit(f"head must be 'four' or 'binary', not {cfg.head!r}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg.seed)  # before the model is created: a new classifier head is random
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, revision=cfg.model_revision)
    model = load_model(cfg).to(device)
    entail_idx = entail_index(model.config) if cfg.head == "binary" else None
    rng = random.Random(cfg.seed)
    started = time.time()
    print(f"== {cfg.run_name}: {cfg.head} head, start {cfg.model_name}, lr {cfg.lr:g}, seed {cfg.seed}, "
          f"{cfg.epochs} epochs, {len(train_df):,} train rows, {len(eval_df):,} evaluation rows on {device}")

    if cfg.head == "binary" and cfg.external:
        first, second, target = load_external(cfg.external, cfg.external_rows, cfg.seed)
        external_target = torch.tensor(target, dtype=torch.float32)

        def external_loss(logits, batch, rows):
            return F.binary_cross_entropy_with_logits(entail_logit(logits, entail_idx),
                                                      external_target[rows].to(device))

        run_training(model, tokenizer, device, cfg, first, second, [[i] for i in range(len(first))],
                     cfg.external_epochs, external_loss, rng, cfg.external_max_length, label="external")

    train_df, eval_df = train_df.reset_index(drop=True), eval_df.reset_index(drop=True)
    text1, text2 = list(train_df.text1), list(train_df.text2)
    units = make_units(train_df)
    if cfg.head == "four":
        labels = torch.tensor(train_df.label.map(LABEL2ID).to_numpy())

        def loss_fn(logits, batch, rows):
            loss = F.cross_entropy(logits, labels[rows].to(device))
            if cfg.lambda_cons > 0:
                first_pos, second_pos, offset = [], [], 0  # position of each (A, B) row and its (B, A) row
                for unit in batch:
                    if len(unit) == 2:
                        first_pos.append(offset)
                        second_pos.append(offset + 1)
                    offset += len(unit)
                if first_pos:
                    loss = loss + cfg.lambda_cons * consistency_term(logits[first_pos], logits[second_pos])
            return loss
    else:
        target = list(train_df.label.isin(ENTAILING).astype(float))
        if cfg.neg_reverse:  # a NEGATIVE_OTHER pair is not entailed in either order
            for i in np.flatnonzero(train_df.label.to_numpy() == WEAK):
                text1.append(train_df.text2.iloc[i])
                text2.append(train_df.text1.iloc[i])
                target.append(0.0)
                units.append([len(text1) - 1])
        target = torch.tensor(target, dtype=torch.float32)

        def loss_fn(logits, batch, rows):
            return F.binary_cross_entropy_with_logits(entail_logit(logits, entail_idx), target[rows].to(device))

    history, kept_epochs, kept_probs = [], [], []

    def evaluate(epoch, loss, seconds):
        p_ab, p_ba = predict_both(model, tokenizer, eval_df, cfg, device, entail_idx)
        row = {"epoch": epoch, "train_loss": loss, "seconds": round(seconds)}
        text = f"epoch {epoch:2d}  loss {loss:.4f}"
        if eval_reference is not None:
            predictions = pd.DataFrame({"instance_id": eval_df.instance_id, "label": np.array(LABELS)[p_ab.argmax(axis=1)]})
            row.update(report_metrics(official_report(eval_reference, predictions)))
            text += (f"  |  eval weighted_f1 {row['weighted_f1']:.3f}  soft_cons {row['soft_cons']:.3f}  "
                     f"hard_cons {row['hard_cons']:.3f}  NEG F1 {row[f'f1_{WEAK}']:.3f}")
        history.append(row)
        if save_epochs is None or epoch in save_epochs:
            kept_epochs.append(epoch)
            kept_probs.append(np.stack([p_ab, p_ba], axis=1).astype(np.float32))  # (rows, 2, 4)
        print(f"{text}  ({seconds:.0f}s)")

    if eval_at_start:
        evaluate(0, float("nan"), 0.0)
    run_training(model, tokenizer, device, cfg, text1, text2, units, cfg.epochs, loss_fn, rng,
                 cfg.max_length, after_epoch=evaluate)

    np.savez_compressed(out_dir / "epoch_probs.npz", instance_id=np.array(eval_df.instance_id),
                        epochs=np.array(kept_epochs), probs=np.stack(kept_probs))
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False, float_format="%.4f", lineterminator="\n")
    if model_dir:
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
    summary = {"config": asdict(cfg), "train_rows": len(train_df), "eval_rows": len(eval_df),
               "train_minutes": round((time.time() - started) / 60, 1), "saved_epochs": kept_epochs,
               "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
               "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")  # last: marks it done
    print(f"{cfg.run_name}: done in {summary['train_minutes']} min\n")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary
