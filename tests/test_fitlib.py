"""Unit tests for the binary head and the cross-validation folds in src/fitlib.py.

They need torch, so they run on Colab next to tests/test_consistency.py:
    python tests/test_fitlib.py
pytest finds the same tests as well:  python -m pytest tests
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fitlib import ENTAILING, check_direction, entail_index, entail_logit, make_folds  # noqa: E402


def test_entail_logit_is_the_probability_of_the_entailment_class():
    torch.manual_seed(0)
    two = torch.randn(16, 2)
    assert torch.allclose(torch.sigmoid(entail_logit(two, 1)), torch.softmax(two, dim=-1)[:, 1], atol=1e-6)
    three = torch.randn(16, 3)  # an NLI head: entailment, neutral, contradiction
    assert torch.allclose(torch.sigmoid(entail_logit(three, 0)), torch.softmax(three, dim=-1)[:, 0], atol=1e-6)


def test_entail_index_finds_the_right_output():
    ours = SimpleNamespace(id2label={0: "not_entailment", 1: "entailment"})
    nli = SimpleNamespace(id2label={0: "entailment", 1: "neutral", 2: "contradiction"})
    assert entail_index(ours) == 1
    assert entail_index(nli) == 0


def test_entailing_labels_are_the_ones_where_the_first_phrase_entails_the_second():
    assert set(ENTAILING) == {"EQUIVALENCE", "FORWARD_ENTAILMENT"}


def synthetic_rows(groups=90, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(groups):
        kind = rng.choice(["EQUIVALENCE", "FORWARD_ENTAILMENT", "NEGATIVE_OTHER"])
        if kind == "NEGATIVE_OTHER":
            rows.append({"instance_id": f"g{g}", "reverse_pair_id": np.nan, "label": kind, "group": f"grp{g}"})
        else:
            other = "EQUIVALENCE" if kind == "EQUIVALENCE" else "BACKWARD_ENTAILMENT"
            rows.append({"instance_id": f"g{g}a", "reverse_pair_id": f"g{g}b", "label": kind, "group": f"grp{g}"})
            rows.append({"instance_id": f"g{g}b", "reverse_pair_id": f"g{g}a", "label": other, "group": f"grp{g}"})
    return pd.DataFrame(rows)


def test_folds_are_grouped_and_cover_every_row_once():
    rows = synthetic_rows()
    fold = make_folds(rows, k=5, seed=42)  # asserts internally that a pair and its reverse share a fold
    assert set(fold.tolist()) == {0, 1, 2, 3, 4}
    frame = rows.assign(fold=fold)
    assert (frame.groupby("group").fold.nunique() == 1).all()
    assert make_folds(rows, k=5, seed=42).tolist() == fold.tolist()  # reproducible


def test_direction_check_accepts_the_expected_direction():
    rows = pd.DataFrame({"text1": ["a b c", "a", "a b", "a b c d"], "text2": ["a", "a b c", "a", "a"],
                         "label": ["FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "FORWARD_ENTAILMENT",
                                   "FORWARD_ENTAILMENT"]})
    check_direction(rows)
    flipped = rows.assign(label=rows.label.map({"FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
                                                "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT"}))
    try:
        check_direction(flipped)
    except SystemExit:
        return
    raise AssertionError("the direction check should stop when FORWARD/BACKWARD look swapped")


if __name__ == "__main__":
    tests = [test for name, test in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"passed  {test.__name__}")
    print(f"all {len(tests)} tests passed")
