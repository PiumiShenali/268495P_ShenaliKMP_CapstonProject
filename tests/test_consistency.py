"""Unit tests for the consistency term and the pair batching in src/train.py (step 8, RQ2).

They need torch, so they run on Colab (notebooks/04_train_consistency.ipynb):
    python tests/test_consistency.py
pytest finds the same tests as well:  python -m pytest tests
"""
import random
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import LABEL2ID, LABELS, REVERSE_LABEL  # noqa: E402
from train import SWAP, consistency_term, make_batches, make_units  # noqa: E402


def test_swap_is_the_label_reversal():
    assert SWAP == [0, 2, 1, 3]
    for label in LABELS:
        assert LABELS[SWAP[LABEL2ID[label]]] == REVERSE_LABEL[label]
    assert [SWAP[k] for k in SWAP] == list(range(len(LABELS)))  # swapping twice changes nothing


def test_zero_when_the_two_directions_agree():
    torch.manual_seed(0)
    logits_ab = torch.randn(32, 4)
    logits_ba = logits_ab[:, SWAP]  # (B, A) says exactly the reverse of what (A, B) says
    assert consistency_term(logits_ab, logits_ba).abs().item() < 1e-6


def test_positive_when_the_two_directions_contradict():
    forward = torch.tensor([[0.0, 5.0, 0.0, 0.0]])  # confidently FORWARD_ENTAILMENT
    contradiction = consistency_term(forward, forward).item()        # (B, A) also FORWARD
    agreement = consistency_term(forward, forward[:, SWAP]).item()   # (B, A) BACKWARD
    assert contradiction > 1.0
    assert agreement < 1e-6


def test_symmetric_and_never_negative():
    torch.manual_seed(1)
    a, b = torch.randn(64, 4), torch.randn(64, 4)
    assert torch.isclose(consistency_term(a, b), consistency_term(b, a), atol=1e-6)
    assert min(consistency_term(a[i:i + 1], b[i:i + 1]).item() for i in range(64)) >= -1e-7


def test_gradient_reaches_both_directions():
    a = torch.randn(8, 4, requires_grad=True)
    b = torch.randn(8, 4, requires_grad=True)
    consistency_term(a, b).backward()
    assert a.grad.abs().sum() > 0 and b.grad.abs().sum() > 0


def test_batches_keep_each_pair_together():
    # 5 reversible pairs and 3 NEGATIVE_OTHER rows (no partner), in shuffled order
    rows = []
    for k in range(5):
        rows.append({"instance_id": f"p{k}_original", "reverse_pair_id": f"p{k}_flipped"})
        rows.append({"instance_id": f"p{k}_flipped", "reverse_pair_id": f"p{k}_original"})
    rows += [{"instance_id": f"n{k}", "reverse_pair_id": float("nan")} for k in range(3)]
    df = pd.DataFrame(rows).sample(frac=1, random_state=0).reset_index(drop=True)

    units = make_units(df)
    assert sorted(len(unit) for unit in units) == [1, 1, 1, 2, 2, 2, 2, 2]
    for unit in units:
        if len(unit) == 2:
            i, j = unit
            assert df.reverse_pair_id[i] == df.instance_id[j]
            assert df.reverse_pair_id[j] == df.instance_id[i]

    batches = make_batches(units, batch_size=4, rng=random.Random(0))
    rows_seen = [i for batch in batches for unit in batch for i in unit]
    assert sorted(rows_seen) == list(range(len(df)))  # every row exactly once per epoch
    assert all(sum(len(unit) for unit in batch) <= 4 for batch in batches)


if __name__ == "__main__":
    tests = [test for name, test in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"passed  {test.__name__}")
    print(f"all {len(tests)} tests passed")
