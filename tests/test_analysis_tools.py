"""Unit tests for the laptop-side tools: bootstrap metrics, four_from_entail, decoding (no torch needed).

    python tests/test_analysis_tools.py
pytest finds the same tests as well:  python -m pytest tests

The most important one: the bootstrap code must give EXACTLY the official scorer's numbers, because
every interval in the report depends on it.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bootstrap_ci import Structure, draw_counts, system_ci  # noqa: E402
from common import LABELS, REFERENCE_COLUMNS, REVERSE_LABEL  # noqa: E402
from evalutil import decode, four_from_entail, official_report, report_metrics  # noqa: E402

SWAP = [0, 2, 1, 3]


def make_reference(seed=0, pairs=40, singles=15):
    """A valid official reference file: reversible pairs (both rows) and NEGATIVE_OTHER rows alone."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(pairs):
        label = rng.choice(["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"])
        for suffix, own, other in (("a", f"p{k}a", f"p{k}b"), ("b", f"p{k}b", f"p{k}a")):
            mine = label if suffix == "a" else REVERSE_LABEL[label]
            rows.append({"instance_id": own, "pair_id": f"pair{k}", "text1_lang": "en", "text2_lang": "en",
                         "text1": f"x{k}", "text2": f"y{k}", "reverse_pair_id": other, "label": mine})
    for k in range(singles):
        rows.append({"instance_id": f"n{k}", "pair_id": f"neg{k}", "text1_lang": "en", "text2_lang": "en",
                     "text1": f"u{k}", "text2": f"v{k}", "reverse_pair_id": np.nan, "label": "NEGATIVE_OTHER"})
    frame = pd.DataFrame(rows)[REFERENCE_COLUMNS]
    return frame.sample(frac=1, random_state=seed).reset_index(drop=True)


def random_predictions(reference, seed):
    rng = np.random.default_rng(seed)
    labels = list(LABELS)
    # mostly right, sometimes wrong, so every metric takes interesting values
    noisy = [label if rng.random() < 0.7 else labels[rng.integers(4)] for label in reference.label]
    return pd.DataFrame({"instance_id": reference.instance_id, "label": noisy})


def test_bootstrap_metrics_equal_the_official_scorer():
    reference = make_reference()
    structure = Structure(reference)
    assert len(structure.pair_first) == 40 and structure.n_units == 55
    for seed in range(8):
        predictions = random_predictions(reference, seed)
        official = report_metrics(official_report(reference, predictions))
        mine = structure.metrics(structure.array(predictions), np.ones((1, structure.n_units)))
        for name, value in mine.items():
            assert abs(value[0] - official[name]) < 1e-9, (seed, name, value[0], official[name])


def test_resampling_keeps_pairs_together():
    reference = make_reference()
    structure = Structure(reference)
    counts = draw_counts(structure, n_boot=50, seed=1)
    assert counts.shape == (50, structure.n_units)
    assert (counts.sum(axis=1) == structure.n_units).all()
    weights = counts[:, structure.unit_of_row]
    assert (weights[:, structure.pair_first] == weights[:, structure.pair_second]).all()


def test_interval_contains_the_point_estimate_and_perfect_system_is_exact():
    reference = make_reference()
    structure = Structure(reference)
    perfect = reference[["instance_id", "label"]]
    ci = system_ci(structure, [structure.array(perfect)], n_boot=200, seed=0)
    for name in ("weighted_f1", "soft_cons", "hard_cons"):
        point, low, high = ci[name]
        assert min(point, low, high) > 1 - 1e-9 and max(point, low, high) < 1 + 1e-9
    noisy = random_predictions(reference, 3)
    point, low, high = system_ci(structure, [structure.array(noisy)], n_boot=500, seed=0)["hard_cons"]
    assert low <= point <= high and high - low > 0


def test_four_from_entail_is_a_distribution_and_swaps_with_the_pair():
    rng = np.random.default_rng(0)
    p, q = rng.random(100), rng.random(100)
    forward, backward = four_from_entail(p, q), four_from_entail(q, p)
    assert np.allclose(forward.sum(axis=1), 1.0)
    assert np.allclose(backward, forward[:, SWAP])  # reading (B, A) is the reverse reading of (A, B)
    certain = four_from_entail(np.array([1.0, 1.0, 0.0, 0.0]), np.array([1.0, 0.0, 1.0, 0.0]))
    assert certain.argmax(axis=1).tolist() == [0, 1, 2, 3]  # EQUIVALENCE, FORWARD, BACKWARD, NEGATIVE_OTHER


def test_binary_reading_is_consistent_in_both_decodings():
    rng = np.random.default_rng(1)
    p, q = rng.random(500), rng.random(500)
    p_ab, p_ba = four_from_entail(p, q), four_from_entail(q, p)
    for mode in ("argmax", "joint"):
        ab = decode(p_ab, p_ba, mode)
        ba = decode(p_ba, p_ab, mode)
        assert (ba == np.array(SWAP)[ab]).all(), mode


def test_joint_decoding_removes_contradictions_of_a_four_way_model():
    rng = np.random.default_rng(2)
    p_ab = rng.dirichlet(np.ones(4), size=300)
    p_ba = rng.dirichlet(np.ones(4), size=300)
    ab, ba = decode(p_ab, p_ba, "joint"), decode(p_ba, p_ab, "joint")
    assert (ba == np.array(SWAP)[ab]).all()


if __name__ == "__main__":
    tests = [test for name, test in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"passed  {test.__name__}")
    print(f"all {len(tests)} tests passed")
