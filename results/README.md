# Validation results (Milestone 2)

These are the results on the **validation split only**. The test set, which is the official dev set (660 rows), stays unused until the single final run in week 10 (E6).

- **Validation:** 436 rows taken from the official training data by the grouped split. That is 184 reversible pairs (368 rows) plus 68 NEGATIVE_OTHER rows with no reverse.
- **Scoring:** every system is scored by the organisers' scorer, unchanged (`src/scoring.py`). The three official metrics are weighted F1, SoftCons and HardCons.
- **Seeds:** DeBERTa results are the mean ± sample standard deviation over 3 seeds (13, 42, 2027).
- **Selection rule:** every choice (C, learning rate, λ, epoch) used the rule fixed in advance: the mean of weighted F1 and HardCons on validation, with ties going to the simpler or smaller setting.
- **Scale:** one HardCons pair is 1/184 = 0.005, and one row of weighted F1 is about 0.002. Differences of 0.01 are therefore 2 pairs or about 4 rows.

The tables and figures are made by `python src/summarise_results.py`, from the files in this folder.

## 1. All systems

![Validation scores of every system](figures/validation_scores.png)

| System | Experiment | Weighted F1 | SoftCons | HardCons |
|---|---|---|---|---|
| Majority (always FORWARD) | E1 | 0.130 | 0.000 | 0.000 |
| Random (training label rates, 5 seeds) | E1 | 0.259 ± 0.027 | 0.246 ± 0.042 | 0.072 ± 0.024 |
| *Check: always EQUIVALENCE (not a baseline)* | – | 0.112 | 1.000 | 0.315 |
| Baseline 1: Logistic Regression, 8 symmetric features | E2 | 0.401 | 0.315 | 0.179 |
| Baseline 1: Logistic Regression, all 13 features | E2 | 0.583 | 0.777 | 0.560 |
| DeBERTa-v3-base | E3 | 0.818 ± 0.014 | 0.922 ± 0.011 | 0.844 ± 0.008 |
| DeBERTa-v3-base + joint decoding | E3 + E5 | 0.821 ± 0.018 | **0.953 ± 0.003** | **0.866 ± 0.003** |
| DeBERTa-v3-base + consistency loss (λ = 0.5) | E4 | **0.828 ± 0.008** | 0.913 ± 0.014 | 0.855 ± 0.022 |
| DeBERTa-v3-base + consistency loss + joint decoding | E4 + E5 | 0.824 ± 0.006 | 0.935 ± 0.014 | **0.866 ± 0.027** |

The full table, with macro F1 and accuracy, is [validation_scores.csv](validation_scores.csv).

The "always EQUIVALENCE" row shows why SoftCons cannot be read alone. A system that gives every pair the same symmetric label is perfectly consistent (SoftCons 1.0) but almost always wrong. HardCons, which needs both directions to be correct, is the metric that combines the two.

## 2. RQ1: direction needs directional information

**Symmetric features cannot tell FORWARD from BACKWARD.** A model that sees only symmetric features gets the same input for (A, B) and (B, A), so it must give both the same label.

- Its FORWARD and BACKWARD confusion rows are identical (left panel below).
- It mixes up the two directions in 84 of 252 rows.
- Adding the 5 directional features raises weighted F1 by 0.182 and HardCons by 0.380.

**DeBERTa-v3-base beats the best baseline on every metric** (E3 against Baseline 1 with all features):

| Metric | Gain |
|---|---|
| Weighted F1 | +0.234 |
| SoftCons | +0.145 |
| HardCons | +0.284 |

![Confusion matrices](figures/confusion_matrices.png)

F1 per gold label (mean ± std over seeds; from [summary/per_label_f1.csv](summary/per_label_f1.csv)):

| System | Equivalence | Forward | Backward | Neg./other |
|---|---|---|---|---|
| Baseline 1, symmetric features | 0.532 | 0.137 | 0.500 | 0.484 |
| Baseline 1, all 13 features | 0.418 | 0.689 | 0.685 | 0.480 |
| DeBERTa (E3) | 0.817 ± 0.011 | 0.861 ± 0.002 | 0.870 ± 0.008 | 0.642 ± 0.059 |
| DeBERTa (E3) + joint decoding | 0.828 ± 0.018 | 0.867 ± 0.007 | 0.867 ± 0.009 | 0.640 ± 0.061 |
| DeBERTa + consistency loss (E4) | 0.842 ± 0.018 | 0.872 ± 0.004 | 0.882 ± 0.010 | 0.620 ± 0.054 |
| DeBERTa (E4) + joint decoding | 0.836 ± 0.021 | 0.869 ± 0.007 | 0.881 ± 0.012 | 0.617 ± 0.055 |

What the per-label scores show:

- **The largest gain is on EQUIVALENCE** (0.418 → 0.817). Equivalent phrases are often synonyms or paraphrases with few shared words, which word-overlap features cannot see. This was Baseline 1's weakest label.
- **DeBERTa has learned direction.** Pooled over its 3 seeds, it mixes up FORWARD and BACKWARD in only 4 of 756 rows.
- **Its remaining errors are on the boundary with NEGATIVE_OTHER**, its weakest label (F1 0.642 ± 0.059, the largest spread across seeds). Of its 236 pooled errors:
  - 58% involve NEGATIVE_OTHER, as the gold or the predicted label. For example, 81 of the 204 NEGATIVE_OTHER rows (40%) are predicted as EQUIVALENCE, FORWARD or BACKWARD.
  - 41% confuse EQUIVALENCE with an entailment.
  - Under 2% confuse FORWARD with BACKWARD.

  The error analysis in week 10 (E6) starts here.

## 3. Choosing the settings (seed 42)

**Learning rate** (λ = 0), from [deberta/lr_grid.csv](deberta/lr_grid.csv):

| lr | Kept epoch | Weighted F1 | SoftCons | HardCons | Selection |
|---|---|---|---|---|---|
| 1e-5 | 4 | 0.790 | 0.880 | 0.804 | 0.797 |
| 2e-5 | 3 | 0.815 | 0.886 | 0.821 | 0.818 |
| **3e-5** | 3 | 0.804 | 0.935 | 0.853 | **0.828** |

**Consistency weight λ** (lr 3e-5), from [deberta/lambda_grid.csv](deberta/lambda_grid.csv). The λ = 0 row is the 3e-5 run above.

| λ | Kept epoch | Weighted F1 | SoftCons | HardCons | Selection |
|---|---|---|---|---|---|
| 0 | 3 | 0.804 | 0.935 | 0.853 | 0.828 |
| 0.1 | 3 | 0.815 | 0.886 | 0.832 | 0.823 |
| **0.5** | 3 | 0.819 | 0.902 | 0.842 | **0.831** |
| 1.0 | 6 | 0.809 | 0.913 | 0.826 | 0.817 |

The trade-off chart below shows the validation curves for each λ:

![Validation curves per λ](figures/lambda_curves.png)

- All four settings reach similar scores at their kept epoch. With one run per λ, none is clearly better: the λ = 0.5 and λ = 0 selection scores differ by 0.002.
- **λ = 1.0 changes the shape of training.** It holds SoftCons between 0.908 and 0.929 from epoch 3 to epoch 8, while the other settings drift down after their peak (λ = 0: 0.935 → 0.897 by epoch 5). But it learns more slowly and reaches a lower weighted F1 (best 0.809).

So a strong consistency term trades accuracy for steadier consistency, and λ = 0.5 was chosen by the fixed selection rule.

## 4. RQ2: consistency loss (E4), a preliminary null result

E4 against E3, both with argmax:

| Metric | Change |
|---|---|
| Weighted F1 | +0.010 |
| SoftCons | −0.009 |
| HardCons | +0.011 |

Every change is within about one standard deviation of the seed-to-seed variation, so **the consistency loss did not make the model measurably more consistent on validation.**

- **The likely reason:** both orders of every reversible training pair are labelled, and they are trained in the same batch. Cross-entropy alone therefore already teaches the model the reverse label, and the KL term has little left to add.
- **A future test:** apply the term where no label exists, for example to reversed pairs that are not in the training data.
- **Something to check in E6:** E4 predicts NEGATIVE_OTHER more often for gold reversible rows (68 against 55 pooled over seeds). Most of the increase comes from gold EQUIVALENCE rows (15 against 5). NEGATIVE_OTHER is its own reverse, so predicting it in both orders is a cheap way to satisfy the KL term. The evidence is mixed, though: the count rose for seeds 13 and 42 and fell for seed 2027.

## 5. RQ3: joint decoding (E5), preliminary

Joint decoding makes the model read each pair in both orders. It then picks the label pair with the highest log p(A, B)[label] + log p(B, A)[reverse of label], from the saved probabilities, with no retraining.

| Run | Labels changed | Fixed | Broken | HardCons before → after | Pairs decoded NEGATIVE_OTHER both ways |
|---|---|---|---|---|---|
| E3, seed 13 | 10 | 7 | 3 | 0.837 → 0.870 | 9 |
| E3, seed 42 | 8 | 4 | 3 | 0.853 → 0.864 | 8 |
| E3, seed 2027 | 14 | 5 | 5 | 0.842 → 0.864 | 9 |
| E4, seed 13 | 10 | 3 | 6 | 0.842 → 0.848 | 13 |
| E4, seed 42 | 11 | 4 | 5 | 0.842 → 0.853 | 14 |
| E4, seed 2027 | 15 | 6 | 7 | 0.880 → 0.897 | 9 |

The per-run details are in [joint_decoding/comparison.csv](joint_decoding/comparison.csv).

- **No contradictions remain on any run.**
- **On E3, HardCons rises on all 3 seeds** (+0.022 on average), SoftCons rises by 0.031, and weighted F1 is unchanged (+0.003).
- **SoftCons stays below 1.0**, although the notes expected 1.0 by construction. The official SoftCons counts a pair as consistent only when the first prediction is EQUIVALENCE, FORWARD or BACKWARD, so a pair decoded NEGATIVE_OTHER in both orders counts as inconsistent. These pairs (26 of 552 for E3) explain the whole gap. They are always wrong anyway: no gold reversible pair is NEGATIVE_OTHER.
- **Training-time and test-time consistency do not add up.** E4 + joint decoding reaches the same HardCons as E3 + joint decoding (0.866), with a larger spread.

## 6. What is still open

- These are validation results on 184 pairs. The week-10 test run (E6) scores every system once, on the full and the clean test set, with bootstrap confidence intervals for the differences.
- The grids used one seed (42). Only the final settings were run with three seeds.
- NEGATIVE_OTHER is the weakest label (F1 about 0.64). Its misses are mostly pairs that are similar but not equivalent ("toward the camera" / "at the camera"), or related but not entailed ("in Lal Masjid case" / "in Pakistan"). The model is usually confident on these, so a threshold cannot fix them. Planned for Milestone 3, after agreeing it with the supervisor and before the test run:
  - start from an NLI-trained DeBERTa-v3-base (optional experiment O3);
  - average the probabilities of the three seeds.
- The demo (`app/app.py`) uses E3 seed 13. It has the best E3 selection score, 0.835.

## Files

| Path | Contents |
|---|---|
| `validation_scores.csv` | One row per system: mean and std of the official metrics |
| `baseline0/`, `baseline1/` | Predictions and scorer output of the baselines; `baseline1/c_grid.csv`, feature weights |
| `deberta/<run>/` | Training history, predictions, scorer output, probabilities for both orders, and the run's settings (`summary.json`) |
| `deberta/lr_grid.csv`, `deberta/lambda_grid.csv` | The two grids |
| `joint_decoding/` | Joint-decoding predictions and scores per run; `comparison.csv` |
| `summary/` | Per-label F1 and confusion matrices (made by `src/summarise_results.py`) |
| `figures/` | The three figures above (made by `src/summarise_results.py`) |
| `eda/` | The four EDA figures (`notebooks/02_eda.ipynb`) |
