"""Step 6: fine-tune DeBERTa-v3-base with our own PyTorch training loop (notes, E3; E4 later).

One function, train(config), serves two experiments:
  - config.lambda_cons = 0:  plain cross-entropy, experiment E3 (this step)
  - config.lambda_cons > 0:  adds the consistency term, experiment E4 (step 8)
so the consistency term is the only difference between them. The optional O3 uses
it a third way: E3's settings, but starting from a DeBERTa-v3-base that was already
fine-tuned for NLI (config.model_name = NLI_MODEL_NAME; notebooks/05_train_nli_start.ipynb).
For the learning curve, config.train_fraction < 1 trains on a stratified part of the
training rows (notebooks/06_learning_curve.ipynb); the default 1.0 changes nothing.

The model reads a phrase pair as "[CLS] A [SEP] B [SEP]" and predicts one of the
4 labels. A pair and its reverse always go into the same batch, so step 8 can
compare the two predictions. After every epoch the model is scored on
validation with the official scorer; the best epoch is chosen by the mean of
weighted F1 and HardCons (the same rule as Baseline 1), and training stops
early after `patience` epochs without improvement.

Needs a GPU: run it on Colab with notebooks/03_train_deberta.ipynb.
"""
import json
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as hf_logging

from common import LABEL2ID, LABELS, PROCESSED_DIR, REVERSE_LABEL, ROOT, read_reference
from scoring import VAL_REFERENCE, score

MODEL_NAME = "microsoft/deberta-v3-base"
MODEL_REVISION = "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"  # pinned, like the data commit
# Optional O3: the same DeBERTa-v3-base, already fine-tuned on MNLI, FEVER-NLI and ANLI
# (labels entailment / neutral / contradiction). None of these contains DiCo-NLI data.
NLI_MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
NLI_MODEL_REVISION = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"  # pinned
# For a (B, A) probability vector q, q[SWAP] reads it as labels for (A, B):
# FORWARD and BACKWARD trade places, EQUIVALENCE and NEGATIVE_OTHER stay.
SWAP = [LABEL2ID[REVERSE_LABEL[label]] for label in LABELS]  # [0, 2, 1, 3]

hf_logging.set_verbosity_error()  # hide the expected "classifier weights newly initialised" report


@dataclass
class Config:
    run_name: str
    lr: float = 2e-5
    seed: int = 42
    lambda_cons: float = 0.0   # 0 = plain cross-entropy (E3); > 0 adds the consistency term (E4)
    batch_size: int = 16       # rows; pairs are never split, so about 8 pairs x 2 directions
    max_epochs: int = 10
    patience: int = 2          # stop after this many epochs without a better validation score
    warmup: float = 0.1        # share of all steps in which the learning rate rises from 0
    weight_decay: float = 0.01
    max_length: int = 64       # the longest pair needs 26 tokens (Colab setup, cell 6)
    out_root: str = str(ROOT / "results" / "deberta")
    model_root: str = ""       # folder to save the best model in; "" = do not save it
    model_name: str = MODEL_NAME          # the checkpoint to start from (O3: NLI_MODEL_NAME)
    model_revision: str = MODEL_REVISION  # its pinned commit (O3: NLI_MODEL_REVISION)
    train_fraction: float = 1.0  # share of train_part to train on; < 1 only for the learning curve


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_units(df):
    """Training units: a reversible pair is [row, its reverse]; a NEGATIVE_OTHER row is alone."""
    position = {instance_id: i for i, instance_id in enumerate(df.instance_id)}
    units, used = [], set()
    for i, partner in enumerate(df.reverse_pair_id):
        if i in used:
            continue
        j = position.get(partner)  # None for NEGATIVE_OTHER rows, which have no partner
        unit = [i] if j is None else [i, j]
        used.update(unit)
        units.append(unit)
    return units


# For the learning curve: the kind of unit a row starts, so each kind keeps its share.
UNIT_KIND = {"EQUIVALENCE": "EQUIVALENCE pair", "FORWARD_ENTAILMENT": "FORWARD/BACKWARD pair",
             "BACKWARD_ENTAILMENT": "FORWARD/BACKWARD pair", "NEGATIVE_OTHER": "NEGATIVE_OTHER row"}


def subsample(df, fraction, seed):
    """A part of the training rows, for the learning curve (notebooks/06_learning_curve.ipynb).

    Whole units are sampled (a reversible pair, or a NEGATIVE_OTHER row on its own), so
    a pair and its reverse stay together. Each kind of unit keeps the same share
    (stratified): EQUIVALENCE pairs, FORWARD/BACKWARD pairs and NEGATIVE_OTHER rows.
    The units of each kind are shuffled once with the seed and the first `fraction` of
    them are kept, so for one seed the 25% part lies inside the 50% part, and E3 and O3
    with the same seed train on the same rows. Rows keep their original order.
    """
    assert 0 < fraction < 1, "subsample is only for a part of the data"
    rng = random.Random(seed)  # its own generator: the global seeds are not touched
    units = make_units(df)
    keep = []
    for kind in dict.fromkeys(UNIT_KIND.values()):  # the three kinds, always in the same order
        group = [unit for unit in units if UNIT_KIND[df.label.iloc[unit[0]]] == kind]
        rng.shuffle(group)
        keep += [i for unit in group[:round(fraction * len(group))] for i in unit]
    return df.iloc[sorted(keep)].reset_index(drop=True)


def make_batches(units, batch_size, rng):
    """Shuffle the units and pack them into batches of at most batch_size rows."""
    units = units[:]
    rng.shuffle(units)
    batches, current, rows = [], [], 0
    for unit in units:
        if current and rows + len(unit) > batch_size:
            batches.append(current)
            current, rows = [], 0
        current.append(unit)
        rows += len(unit)
    if current:
        batches.append(current)
    return batches


def consistency_term(logits_ab, logits_ba):
    """Symmetric KL between p = p(A, B) and q = p(B, A) read as labels for (A, B).

    0 when the two directions agree exactly; grows as they contradict each other.
    Used only when lambda_cons > 0 (step 8, which adds its unit test).
    """
    log_p = F.log_softmax(logits_ab, dim=-1)
    log_q = F.log_softmax(logits_ba, dim=-1)[:, SWAP]
    kl_pq = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
    kl_qp = (log_q.exp() * (log_q - log_p)).sum(dim=-1)
    return 0.5 * (kl_pq + kl_qp).mean()


def encode(tokenizer, first, second, max_length, device):
    inputs = tokenizer(first, second, padding=True, truncation=True,
                       max_length=max_length, return_tensors="pt")
    return {name: tensor.to(device) for name, tensor in inputs.items()}


@torch.no_grad()
def predict_probs(model, tokenizer, first, second, max_length, device, batch_size=64):
    """Label probabilities for the pairs (first[i], second[i]), as a NumPy array."""
    model.eval()
    probs = []
    for start in range(0, len(first), batch_size):
        inputs = encode(tokenizer, first[start:start + batch_size], second[start:start + batch_size],
                        max_length, device)
        probs.append(F.softmax(model(**inputs).logits, dim=-1).cpu())
    return torch.cat(probs).numpy()


def as_predictions(probs, df):
    return pd.DataFrame({"instance_id": df.instance_id,
                         "label": [LABELS[k] for k in probs.argmax(axis=1)]})


def warmup_then_decay(warmup_steps, total_steps):
    """Learning-rate factor: rises linearly from 0 to 1, then falls linearly to 0."""
    def factor(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
    return factor


def train(config):
    """Train one model and return its summary (also saved as summary.json).

    A run whose summary.json already exists is not trained again, so a notebook
    can simply be re-run after Colab disconnects.
    """
    out_dir = Path(config.out_root) / config.run_name
    if (out_dir / "summary.json").exists():
        print(f"{config.run_name}: already finished, summary loaded (delete {out_dir} to train it again)")
        return json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(config.seed)  # before the model is created: the new classifier head is random

    train_df = read_reference(PROCESSED_DIR / "train_part.csv")
    if config.train_fraction < 1:  # learning curve only; at 1.0 the data is exactly as before
        train_df = subsample(train_df, config.train_fraction, config.seed)
    val_df = read_reference(VAL_REFERENCE)
    text1, text2 = list(train_df.text1), list(train_df.text2)
    labels = torch.tensor(train_df.label.map(LABEL2ID).to_numpy())
    units = make_units(train_df)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, revision=config.model_revision)
    # The NLI checkpoint already has a 3-label classifier, which cannot hold our 4 labels:
    # ignore_mismatched_sizes gives it a new, randomly initialised 4-label classifier and
    # keeps everything else. microsoft/deberta-v3-base has no classifier, so for E3 and E4
    # the call is exactly as before.
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name, revision=config.model_revision, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id=LABEL2ID, dtype=torch.float32,
        ignore_mismatched_sizes=config.model_name != MODEL_NAME).to(device)

    # Weight decay for the weights, not for biases and LayerNorm (the usual practice).
    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": config.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=config.lr)
    # Pairs are never split, so a batch can hold 15 rows: count the batches, don't divide.
    steps_per_epoch = len(make_batches(units, config.batch_size, random.Random(config.seed)))
    total_steps = config.max_epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_then_decay(int(config.warmup * total_steps), total_steps))

    n_pairs = sum(len(unit) == 2 for unit in units)
    print(f"== {config.run_name}: start {config.model_name} | "
          f"lr {config.lr:g}, seed {config.seed}, lambda {config.lambda_cons:g} | "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters on {device} | "
          f"{len(train_df):,} rows = {n_pairs:,} pairs + {len(units) - n_pairs:,} single rows")

    rng = random.Random(config.seed)
    history, best, best_state, bad_epochs = [], None, None, 0
    start = time.time()
    for epoch in range(1, config.max_epochs + 1):
        epoch_start = time.time()
        model.train()
        loss_sum, row_count = 0.0, 0
        for batch in make_batches(units, config.batch_size, rng):
            rows = [i for unit in batch for i in unit]
            inputs = encode(tokenizer, [text1[i] for i in rows], [text2[i] for i in rows],
                            config.max_length, device)
            logits = model(**inputs).logits
            loss = F.cross_entropy(logits, labels[rows].to(device))
            if config.lambda_cons > 0:
                # Positions of each (A, B) row and its (B, A) row inside this batch.
                first, second, offset = [], [], 0
                for unit in batch:
                    if len(unit) == 2:
                        first.append(offset)
                        second.append(offset + 1)
                    offset += len(unit)
                if first:
                    loss = loss + config.lambda_cons * consistency_term(logits[first], logits[second])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(rows)
            row_count += len(rows)

        probs = predict_probs(model, tokenizer, list(val_df.text1), list(val_df.text2),
                              config.max_length, device)
        with tempfile.TemporaryDirectory() as tmp:
            scores = score(as_predictions(probs, val_df), tmp)
        selection = (scores["weighted_f1"] + scores["hard_cons"]) / 2
        improved = best is None or selection > best["selection"]
        history.append({"epoch": epoch, "train_loss": loss_sum / row_count, **scores,
                        "selection": selection, "seconds": round(time.time() - epoch_start)})
        print(f"epoch {epoch:2d}  loss {loss_sum / row_count:.4f}  |  val weighted_f1 "
              f"{scores['weighted_f1']:.3f}  soft_cons {scores['soft_cons']:.3f}  hard_cons "
              f"{scores['hard_cons']:.3f}  selection {selection:.3f}"
              f"{'  <- best so far' if improved else ''}  ({time.time() - epoch_start:.0f}s)")
        if improved:
            best = {"epoch": epoch, "selection": selection}
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= config.patience:
                print(f"early stop: no better validation score for {config.patience} epochs")
                break
    train_seconds = time.time() - start

    # Back to the best epoch. Predict validation in both directions: (A, B) gives the
    # official predictions; (B, A) is the reversed pair, which step 7 (joint decoding) needs.
    model.load_state_dict(best_state)
    probs_ab = predict_probs(model, tokenizer, list(val_df.text1), list(val_df.text2), config.max_length, device)
    probs_ba = predict_probs(model, tokenizer, list(val_df.text2), list(val_df.text1), config.max_length, device)
    final = score(as_predictions(probs_ab, val_df), out_dir)  # predictions.csv, scores.json, scores.txt

    columns = {"instance_id": val_df.instance_id, "label": val_df.label}
    columns.update({f"p_ab_{label}": probs_ab[:, k] for k, label in enumerate(LABELS)})
    columns.update({f"p_ba_{label}": probs_ba[:, k] for k, label in enumerate(LABELS)})
    pd.DataFrame(columns).to_csv(out_dir / "val_probabilities.csv", index=False,
                                 float_format="%.6f", lineterminator="\n")
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False, float_format="%.4f",
                                 lineterminator="\n")

    summary = {"config": asdict(config), "train_rows": len(train_df),
               "train_labels": {label: int((train_df.label == label).sum()) for label in LABELS},
               "best_epoch": best["epoch"], "epochs_run": len(history),
               "train_minutes": round(train_seconds / 60, 1), "scores": final,
               "selection": (final["weighted_f1"] + final["hard_cons"]) / 2,
               "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
               "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
               "model": {"name": config.model_name, "revision": config.model_revision}}
    if config.model_root:
        model_dir = Path(config.model_root) / config.run_name
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
        summary["model_dir"] = str(model_dir)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")  # last: marks the run done
    print(f"best epoch {best['epoch']} of {len(history)}: weighted_f1 {final['weighted_f1']:.3f}  "
          f"soft_cons {final['soft_cons']:.3f}  hard_cons {final['hard_cons']:.3f}  "
          f"({summary['train_minutes']} min)\n")

    del model, optimizer, best_state
    if device.type == "cuda":
        torch.cuda.empty_cache()  # free the GPU for the next run
    return summary
