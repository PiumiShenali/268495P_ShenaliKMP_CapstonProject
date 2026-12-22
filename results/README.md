# Results

This folder holds every result of the project. Part A is the **test set**: the final result, scored once. Part B is **validation**, where every system was built and chosen.

- **Test set:** the official dev set, 660 rows (277 reversible pairs + 106 rows without a partner). It was used once, on 22 December 2026, under the rules written beforehand in [docs/test_protocol.md](../docs/test_protocol.md). A clean view of 644 rows leaves out the 16 rows whose phrase pair also occurs in train.
- **Validation:** 436 rows taken from the official training data by a grouped split: 184 reversible pairs (368 rows) plus 68 NEGATIVE_OTHER rows with no reverse.
- **Scoring:** every system is scored by the organisers' scorer, unchanged (`src/scoring.py`). The three official metrics are weighted F1, SoftCons and HardCons.
- **Seeds:** DeBERTa results are the mean ± sample standard deviation over 3 seeds (13, 42, 2027). A 3-seed ensemble is one system, so it has no ±.
- **Selection rule:** every choice used the rule fixed in advance: the mean of weighted F1 and HardCons on validation, with ties going to the simpler or smaller setting.
- **Intervals:** paired bootstrap, 5,000 resamples of whole pairs (`src/bootstrap_ci.py`). "Real" below means the 95% interval of a difference excludes 0. For two 3-seed systems it also means all 3 seeds agree in sign (the protocol's claim rule).
- **Scale:** on test, one HardCons pair is 0.004 and one row of weighted F1 about 0.0015. On validation they are 0.005 and 0.002.

---

# Part A: the test set (E6)

The main system was fixed on validation before the test: **the E3 3-seed ensemble with joint decoding.** The scoring script is `src/score_test.py`, and its full output is in [test/report.txt](test/report.txt).

## A1. All systems

| System | Weighted F1 | SoftCons | HardCons | NEGATIVE_OTHER F1 |
|---|---|---|---|---|
| Majority (always FORWARD) | 0.129 | 0.000 | 0.000 | 0.000 |
| Random (training label rates, 5 seeds) | 0.262 ± 0.013 | 0.251 ± 0.019 | 0.090 ± 0.014 | 0.139 ± 0.050 |
| Baseline 1, 8 symmetric features | 0.338 | 0.303 | 0.155 | 0.394 |
| Baseline 1, all 13 features | 0.532 | 0.722 | 0.513 | 0.394 |
| E3: DeBERTa-v3-base | 0.822 ± 0.014 | 0.903 ± 0.004 | 0.842 ± 0.011 | 0.630 ± 0.040 |
| E3 + joint decoding | 0.820 ± 0.011 | 0.930 ± 0.012 | 0.856 ± 0.004 | 0.630 ± 0.030 |
| E4: + consistency loss | 0.827 ± 0.007 | 0.909 ± 0.009 | 0.851 ± 0.002 | 0.633 ± 0.024 |
| E4 + joint decoding | 0.829 ± 0.005 | 0.934 ± 0.021 | 0.868 ± 0.011 | 0.636 ± 0.017 |
| O3: NLI-pretrained start | 0.827 ± 0.020 | 0.887 ± 0.017 | 0.840 ± 0.017 | 0.640 ± 0.040 |
| O3 + joint decoding | 0.828 ± 0.019 | 0.933 ± 0.014 | 0.864 ± 0.012 | 0.644 ± 0.038 |
| E3 ensemble | 0.822 | 0.910 | 0.845 | 0.636 |
| **E3 ensemble + joint decoding (main system)** | **0.821** [0.783, 0.857] | **0.928** [0.896, 0.957] | **0.856** [0.812, 0.895] | **0.629** |
| E4 ensemble | 0.837 | 0.892 | 0.845 | 0.655 |
| E4 ensemble + joint decoding | 0.832 | 0.924 | 0.859 | 0.655 |
| O3 ensemble | 0.848 | 0.892 | 0.852 | 0.682 |
| O3 ensemble + joint decoding | 0.854 | 0.931 | 0.884 | 0.673 |

Every system's mean, standard deviation and 95% interval, for both views, is in [test/scores.csv](test/scores.csv).

**The clean view (644 rows) gives the same verdict on every comparison below** (26 of 26). The 16 rows that overlap with train change no conclusion.

## A2. The research questions

The comparisons were fixed in advance (protocol, section 4). The full list, for every metric and both views, is in [test/comparisons.csv](test/comparisons.csv).

| Question | Comparison (A − B) | Test result [95% interval] | Verdict |
|---|---|---|---|
| RQ1: does direction need directional features? | Baseline 1 all − symmetric | weighted F1 +0.194 [+0.141, +0.247]; HardCons +0.357 [+0.287, +0.428] | **Yes** |
| RQ1: fine-tuned cross-encoder against features | E3 − Baseline 1 all | weighted F1 +0.290 [+0.234, +0.345]; SoftCons +0.181 [+0.127, +0.238]; HardCons +0.330 [+0.265, +0.393]; all 3 seeds | **Yes, by a wide margin** |
| RQ2: does the consistency loss help? | E4 − E3 | weighted F1 +0.005 [−0.007, +0.019]; SoftCons +0.006 [−0.007, +0.020]; HardCons +0.008 [−0.006, +0.023] | **No measurable difference** |
| RQ3: does joint decoding help? | E3 + joint − E3 | HardCons **+0.013 [+0.005, +0.022]**, seeds +0.007 / +0.025 / +0.007; weighted F1 −0.002 [−0.010, +0.005] | **Yes, for consistency;** accuracy unchanged |
| RQ3 on E4 | E4 + joint − E4 | HardCons **+0.017 [+0.008, +0.027]**, seeds +0.007 / +0.018 / +0.025; weighted F1 +0.002 [−0.005, +0.009] | **Yes, for consistency** |

- **RQ1.** Both results replicate validation, and the gap to the features is even wider on test (+0.29 weighted F1, against +0.23 on validation).
- **RQ2.** The null result replicates as well. The consistency loss did not make the model measurably more consistent, on validation or on test. The likely reason is in section B5: both orders of every training pair are labelled and trained in the same batch, so cross-entropy already teaches the reverse.
- **RQ3.** Joint decoding raised HardCons on both test views, for E3 and E4, and on every seed. It removes every contradiction and leaves weighted F1 unchanged. Validation showed the same (+0.022 for E3), so the result holds on two independent sets.

## A3. The extra comparisons: two surprises

| Comparison (A − B) | Validation | Test | Verdict on test |
|---|---|---|---|
| E3 ensemble − E3 (averaging the seeds) | wF1 +0.020, HardCons +0.020, both real | wF1 +0.000 [−0.012, +0.012], HardCons +0.002 [−0.013, +0.018] | No measurable difference |
| Main system − E3 | wF1 +0.025, HardCons +0.036, both real | wF1 −0.001 [−0.016, +0.013], HardCons +0.013 [−0.004, +0.031] | No measurable difference |
| Main system − E3 ensemble (joint decoding on the ensemble) | HardCons +0.016 [+0.000, +0.037] | HardCons +0.011 [+0.000, +0.025] | No measurable difference (borderline both times) |
| O3 − E3 (NLI start, single models) | no measurable difference | wF1 +0.005 [−0.013, +0.023], HardCons −0.002 [−0.023, +0.018] | No measurable difference |
| E4 ensemble + joint − main system | no measurable difference | wF1 +0.011 [−0.010, +0.032], HardCons +0.004 [−0.019, +0.028] | No measurable difference |
| O3 ensemble + joint − main system | wF1 −0.011, HardCons +0.000, no measurable difference | wF1 **+0.033 [+0.009, +0.059]**, HardCons **+0.029 [+0.004, +0.056]** | A better |

1. **Averaging the seeds did not help E3 on test,** although it did on validation. The validation gain of the ensemble was partly chance. One likely contributor: the main system was the top choice of 12 DeBERTa systems on validation, and a top choice tends to look better on the data it was chosen on than on new data.
2. **The O3 ensemble with joint decoding is the best system on test** (0.854 / 0.931 / 0.884). It beats the main system with intervals above 0. Read this with care:
   - On validation it was slightly behind the main system.
   - Single O3 models are no better than single E3 models (seeds −0.029 / +0.029 / +0.014 in weighted F1), so the gain appears only after averaging.
   - It is one of 11 comparisons, so one result of this size by chance is not unlikely.

   It is therefore reported as a finding to confirm, not as evidence that the NLI start helps. The main system stays as fixed (protocol, section 9). A possible reason, not tested: the O3 seeds differ more from each other (best epochs 2, 10 and 5), and averaging gains most when the models disagree. Averaging raised O3's weighted F1 from 0.827 to 0.848, but E3's not at all.

## A4. Validation against test

![Validation against test](figures/val_vs_test.png)

- **The single models kept their validation scores** (E3 weighted F1 0.818 → 0.822, E4 0.828 → 0.827). The models generalise to new phrase pairs.
- **The ensembles lost most** (E3 ensemble + joint 0.843 → 0.821). This is the same selection effect as in A3.
- **SoftCons fell for every DeBERTa system** (by 0.001 to 0.059). HardCons fell for all but two, by up to 0.028. The exceptions, E4 + joint decoding and the O3 ensemble + joint decoding, rose by 0.002 and 0.004.
- **The main system's test scores lie inside its validation intervals:** weighted F1 0.821 within [0.798, 0.886], and HardCons 0.856 within [0.832, 0.924]. That is the range the protocol expected.
- **Baseline 1 dropped more** (all features: 0.583 → 0.532). The hand-made features generalise less well than the fine-tuned model.

## A5. Accuracy against consistency

![Weighted F1 against HardCons on the test set](figures/test_accuracy_vs_consistency.png)

- **The left panel is RQ1:** all DeBERTa systems sit far above and to the right of the baselines.
- **The three small panels are RQ3:** joint decoding (blue → orange) moves every DeBERTa system up, to higher HardCons, while barely moving it sideways.
- **RQ2 is the gap between the E3 and E4 panels,** and it is within the noise. The 95% intervals are about ±0.035 on each axis, so the DeBERTa points themselves overlap. The arrows are paired comparisons and are measured much more precisely.

## A6. Errors of the main system

Made by `src/test_analysis.py`. This is a description only: nothing was changed because of it. Every error row, with its most similar training pairs, is in [test_analysis/main_errors.csv](test_analysis/main_errors.csv).

![Confusion matrices of the main system](figures/test_confusion.png)

**119 of 660 test rows are wrong** (accuracy 0.820).

| Kind of error | Test | Validation |
|---|---|---|
| Gold NEGATIVE_OTHER, predicted E/F/B (missed N) | 39 | 24 |
| Predicted NEGATIVE_OTHER, gold E/F/B (false N) | 40 | 18 |
| EQUIVALENCE confused with an entailment | 36 | 24 |
| FORWARD and BACKWARD swapped | 4 (2 pairs) | 2 (1 pair) |
| **All** | **119 (18%)** | **68 (16%)** |

- **The boundary with NEGATIVE_OTHER causes two thirds of the errors** (79 of 119). EQUIVALENCE against entailment causes most of the rest. Direction itself is almost solved: 4 of 380 gold FORWARD or BACKWARD rows were swapped.
- **The errors are mostly confident:** in 57 of 119 the model gave the gold label under 10%.
- **Many errors are shared:** 40 of the 119 are also wrong in all 9 single models.
- **The O3 ensemble + joint decoding gets 33 of the 119 right** and makes 11 errors of its own (97 in all).
- **The phrase pairs that also occur in train caused 1 error in 16 rows.**

**By automatic type** (`suggested_type`, a rule on word overlap, the same as for validation; [test_analysis/error_types.csv](test_analysis/error_types.csv)). The error rate is the share of all rows of that type that are wrong.

| Type | Rows (val → test) | Error rate (val → test) |
|---|---|---|
| No shared words (semantic) | 70 → 109 | 29% → 27% |
| Partial overlap | 186 → 253 | 19% → 22% |
| High overlap, different meaning | 88 → 159 | 7% → 18% |
| Number or entity differs | 22 → 24 | 27% → 8% |
| One phrase contains the other | 68 → 103 | 0% → 5% |
| Singular/plural only | 2 → 12 | 0% → 0% |

- **Pairs with no shared words are the hardest on both sets:** synonyms and paraphrases that need world knowledge.
- **The clearest change is "high overlap, different meaning"** (7% → 18%), and test has more such pairs. Half of its 28 test errors confuse EQUIVALENCE with an entailment, as in "at the train station" / "at the station".

**Examples**, all wrong in at least 8 of the 9 single models, with the main system confident:

| Text 1 | Text 2 | Gold | Model |
|---|---|---|---|
| over child | over daughter | NEGATIVE_OTHER | BACKWARD |
| Nigeria lawmaker | Nigerian MP | NEGATIVE_OTHER | EQUIVALENCE |
| two people | 2 | NEGATIVE_OTHER | EQUIVALENCE |
| Muslim Brotherhood Supreme Guide | Muslim Brotherhood group | NEGATIVE_OTHER | FORWARD |
| A ginger and white cat | A orange and white cat | EQUIVALENCE | NEGATIVE_OTHER (both orders) |
| over police crackdown | over police violence | EQUIVALENCE | NEGATIVE_OTHER |
| at the train station | at the station | FORWARD | EQUIVALENCE |
| a candy bar | a chocolate bar | BACKWARD | EQUIVALENCE |
| Saudis | Saudi Women | FORWARD | BACKWARD |

- **Many errors sit on a debatable boundary.** "Daughter" implies "child", and "Nigerian MP" is a "Nigeria lawmaker", yet gold says NEGATIVE_OTHER. The blind check on validation (B9) found the same: a person without the annotators' guidelines also disagrees with gold most often at the NEGATIVE_OTHER boundary.
- **The last row looks like a direction error in the gold label.** "Saudi Women" are "Saudis", so (Saudis, Saudi Women) should be BACKWARD. All 9 models say BACKWARD with probability near 1. This is a single case: it is reported as a possible label error, not corrected.

## A7. Contradictions and what joint decoding does with them

A contradiction is a reversible pair whose two labels, each read on its own (argmax), do not fit together, for example FORWARD for (A, B) and EQUIVALENCE for (B, A). The details are in [test_analysis/contradictions.csv](test_analysis/contradictions.csv).

| Argmax system | Contradicting pairs of 277 |
|---|---|
| E3 seeds 13 / 42 / 2027 | 5 / 16 / 10 |
| E3 ensemble | 6 |
| E4 seeds / ensemble | 5 / 11 / 14 / 12 |
| O3 seeds / ensemble | 18 / 15 / 15 / 13 |

**Joint decoding leaves 0 contradictions in every system.** Of the 140 contradicting pairs over the 12 argmax systems:
- 61 (44%) end with both orders right;
- 46 end consistent but wrong;
- 33 end as NEGATIVE_OTHER in both orders. These are always wrong, because no gold reversible pair is NEGATIVE_OTHER, and they are why SoftCons stays below 1.0.

| Pair | Gold (A,B) / (B,A) | Argmax | Joint decoding |
|---|---|---|---|
| after Zimmerman / George Zimmerman | F / B | N / B | **F / B** (both right) |
| Mubarak 's release request / Mubarak release | F / B | E / B | **F / B** (both right) |
| fall sick / ill | E / E | E / B | **E / E** (both right) |
| to deliver statement / to speak | F / B | F / E | E / E (consistent, wrong) |
| Bangladesh building collapse / Bangladesh building disaster | E / E | E / B | F / B (consistent, wrong) |
| A small orange and white dog / A brownish and white dog | F / B | N / B | N / N (NEGATIVE_OTHER both ways) |

---

# Part B: validation (how the systems were built and chosen)

## B1. The Milestone 2 systems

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

## B2. RQ1 on validation: direction needs directional information

**Symmetric features cannot tell FORWARD from BACKWARD.** A model that sees only symmetric features gets the same input for (A, B) and (B, A), so it must give both the same label.

- Its FORWARD and BACKWARD confusion rows are identical (left panel below).
- It mixes up the two directions in 84 of 252 rows.
- Adding the 5 directional features raises weighted F1 by 0.182 and HardCons by 0.380.

**DeBERTa-v3-base beats the best baseline on every metric** (E3 against Baseline 1 with all features): weighted F1 +0.234, SoftCons +0.145, HardCons +0.284.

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

- **The largest gain is on EQUIVALENCE** (0.418 → 0.817). Equivalent phrases are often synonyms or paraphrases with few shared words, which word-overlap features cannot see.
- **DeBERTa has learned direction.** Pooled over its 3 seeds, it mixes up FORWARD and BACKWARD in only 4 of 756 rows.
- **Its remaining errors are on the boundary with NEGATIVE_OTHER,** its weakest label (F1 0.642 ± 0.059, the largest spread across seeds). 58% of its 236 pooled errors involve NEGATIVE_OTHER, 41% confuse EQUIVALENCE with an entailment, and under 2% confuse FORWARD with BACKWARD.

## B3. Choosing the settings (seed 42)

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

![Validation curves per λ](figures/lambda_curves.png)

- All four settings reach similar scores at their kept epoch. With one run per λ, none is clearly better: the λ = 0.5 and λ = 0 selection scores differ by 0.002.
- **λ = 1.0 changes the shape of training.** It holds SoftCons between 0.908 and 0.929 from epoch 3 to epoch 8, while the other settings drift down after their peak. But it learns more slowly and reaches a lower weighted F1 (best 0.809).

## B4. RQ3 on validation: joint decoding

| Run | Labels changed | Fixed | Broken | HardCons before → after | Pairs decoded NEGATIVE_OTHER both ways |
|---|---|---|---|---|---|
| E3, seed 13 | 10 | 7 | 3 | 0.837 → 0.870 | 9 |
| E3, seed 42 | 8 | 4 | 3 | 0.853 → 0.864 | 8 |
| E3, seed 2027 | 14 | 5 | 5 | 0.842 → 0.864 | 9 |
| E4, seed 13 | 10 | 3 | 6 | 0.842 → 0.848 | 13 |
| E4, seed 42 | 11 | 4 | 5 | 0.842 → 0.853 | 14 |
| E4, seed 2027 | 15 | 6 | 7 | 0.880 → 0.897 | 9 |

The per-run details are in [joint_decoding/comparison.csv](joint_decoding/comparison.csv). No contradictions remain on any run. SoftCons stays below 1.0 only because of pairs decoded NEGATIVE_OTHER in both orders, which the official SoftCons counts as inconsistent.

## B5. RQ2 on validation: the consistency loss (E4)

E4 against E3, both with argmax: weighted F1 +0.010 [−0.007, +0.027], SoftCons −0.009, HardCons +0.011 [−0.009, +0.031]. No change is measurable.

- **The likely reason:** both orders of every reversible training pair are labelled, and they are trained in the same batch. Cross-entropy alone therefore already teaches the model the reverse label, and the KL term has little left to add.
- **A future test:** apply the term where no label exists, for example to reversed pairs that are not in the training data, or to swapped NEGATIVE_OTHER rows. In training, NEGATIVE_OTHER rows appear in one order only; the consistency term covers the reversible pairs alone.

## B6. Milestone 3 additions: seed ensembles and the NLI start (O3)

Both were planned before the test run (Milestone 2, "what is still open").
- **The ensemble** is the plain mean of the three seeds' probabilities (`src/ensemble.py`).
- **O3** is E3's recipe started from `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, a DeBERTa-v3-base already trained on MNLI, FEVER-NLI and ANLI (`notebooks/05_train_nli_start.ipynb`).

| System | Weighted F1 | SoftCons | HardCons | Selection |
|---|---|---|---|---|
| O3 | 0.824 ± 0.014 | 0.928 ± 0.003 | 0.855 ± 0.006 | 0.840 |
| O3 + joint decoding | 0.822 ± 0.022 | 0.960 ± 0.016 | 0.877 ± 0.003 | 0.850 |
| E3 ensemble | 0.838 | 0.929 | 0.864 | 0.851 |
| **E3 ensemble + joint decoding** | **0.843** | 0.951 | **0.880** | **0.862** |
| E4 ensemble | 0.842 | 0.924 | 0.870 | 0.856 |
| E4 ensemble + joint decoding | 0.836 | 0.940 | 0.875 | 0.856 |
| O3 ensemble | 0.839 | 0.951 | 0.880 | 0.860 |
| O3 ensemble + joint decoding | 0.831 | 0.962 | 0.880 | 0.856 |

- **The selection rule chose the E3 ensemble + joint decoding as the main system** (0.862). The next were within validation noise.
- **The NLI start did not help** (O3 − E3: weighted F1 +0.007 [−0.019, +0.033]). It did not help NEGATIVE_OTHER either (F1 0.636 against 0.642). This is a negative result.

## B7. Learning curve: is the training data enough?

E3 and O3 trained on 25% and 50% of the training rows, 3 seeds each, with the same number of training steps at every size (`notebooks/06_learning_curve.ipynb`, `src/learning_curve.py`).

![Learning curve](figures/learning_curve.png)

| Share of training rows | E3 weighted F1 | E3 HardCons | E3 N F1 | O3 N F1 |
|---|---|---|---|---|
| 25% (650 rows) | 0.752 | 0.784 | 0.515 | 0.539 |
| 50% (1,302 rows) | 0.808 | 0.819 | 0.637 | 0.605 |
| 100% (2,603 rows) | 0.818 | 0.844 | 0.642 | 0.636 |

- **Accuracy is close to its limit:** weighted F1 gained only +0.010 from the last doubling of the data.
- **HardCons was still rising** (+0.025), so more data would help consistency most.
- **NEGATIVE_OTHER is not limited by how many examples it has:** doubling its rows from 204 to 409 gave +0.005.
- **The NLI start did not help even with little data.** At 25%, O3 − E3 was weighted F1 +0.008 and HardCons −0.024, paired by seed. Its failure is not about data size.

## B8. Which validation differences are real (bootstrap)

From [bootstrap/diff.csv](bootstrap/diff.csv) (184 pairs + 68 single rows, 5,000 paired resamples):

| Comparison (A − B) | Weighted F1 | HardCons | NEGATIVE_OTHER F1 |
|---|---|---|---|
| E3 + joint − E3 (RQ3) | +0.003 [−0.005, +0.012] | **+0.022 [+0.011, +0.034]** | −0.002 [−0.031, +0.027] |
| E4 − E3 (RQ2) | +0.010 [−0.007, +0.027] | +0.011 [−0.009, +0.031] | −0.022 [−0.073, +0.030] |
| O3 − E3 | +0.007 [−0.019, +0.033] | +0.011 [−0.018, +0.041] | −0.006 [−0.067, +0.056] |
| E3 ensemble − E3 | **+0.020 [+0.008, +0.034]** | **+0.020 [+0.004, +0.036]** | **+0.040 [+0.007, +0.074]** |
| E3 ensemble + joint − E3 | **+0.025 [+0.011, +0.040]** | **+0.036 [+0.018, +0.055]** | **+0.035 [+0.002, +0.070]** |
| E4 / O3 ensemble + joint − E3 ensemble + joint | within ±0.03, intervals contain 0 | within ±0.03, intervals contain 0 | – |

The ensemble gains (bold) were real on validation but did not replicate on test (A3).

## B9. Two checks on the data

**Input audit** (`src/input_audit.py`, [input_audit/report.txt](input_audit/report.txt)). The file structure alone gives NEGATIVE_OTHER away. A row whose pair has no swapped partner in the file is NEGATIVE_OTHER:
- for 100% of dev rows and 99.9% of train rows, from the text alone;
- for 100% of both, using pair_id.

On validation, using this cue would raise the E3 ensemble's weighted F1 from 0.838 to 0.911 and its NEGATIVE_OTHER F1 from 0.682 to 1.000. **No system here uses it:** every model sees only the two phrases, and the code scan found no use at prediction time. It is reported as a property of the data, and the organisers are asked privately whether such structure may be used.

**Blind check of the labels** (`src/error_analysis.py --control 30`, [error_analysis/annotation_results.csv](error_analysis/annotation_results.csv)). The project author labelled 97 validation rows without seeing the gold labels: the 67 rows most models got wrong, plus 30 rows all models got right as controls.

| Rows | Could not decide | Differ from gold, of those labelled [95% interval] |
|---|---|---|
| Model errors (67) | 22 (33%) | 32 of 45 (71%) [57%, 82%] |
| Controls (30) | 7 (23%) | 14 of 23 (61%) [41%, 78%] |

- **The two intervals overlap,** so the check cannot show that the labels on the errors are worse than elsewhere. No "the labels are wrong" claim is made.
- **The disagreement is concentrated at NEGATIVE_OTHER.** The annotator used it 8 times, where gold has 39, and said E, F or B on 22 rows where gold says NEGATIVE_OTHER.
- **On the errors where the annotator differs from gold, they gave the model's answer 23 of 32 times.**

The reading: NEGATIVE_OTHER follows a strict convention of the dataset, and the model errs much like a person who has not seen the annotation guidelines. This is a limitation of the check (one annotator, not an expert), not an established cause.

---

## Files

| Path | Contents |
|---|---|
| `test/` | The test run: `scores.csv`, `per_file_scores.csv`, `comparisons.csv`, `val_vs_test.csv`, `report.txt`, `SCORED.json`; `predictions/` (every system, official format); `main_system/` (scorer output); `deberta/<run>/` (test probabilities and run info from Colab) |
| `test_analysis/` | The main system's test errors, error types, contradictions and `report.txt` (`src/test_analysis.py`) |
| `validation_scores.csv` | One row per system: mean and std of the official metrics on validation |
| `baseline0/`, `baseline1/` | Predictions and scorer output of the baselines; `baseline1/c_grid.csv`, feature weights |
| `deberta/<run>/` | Training history, predictions, scorer output, probabilities for both orders, and the run's settings (`summary.json`) |
| `deberta/lr_grid.csv`, `deberta/lambda_grid.csv` | The two grids |
| `joint_decoding/` | Joint-decoding predictions and scores per run; `comparison.csv` |
| `ensemble/` | The 3-seed ensembles: averaged probabilities, predictions and scores |
| `learning_curve/` | The 25% and 50% runs, `runs.csv`, `summary.csv` |
| `bootstrap/` | Validation intervals (`ci.csv`) and paired differences (`diff.csv`) |
| `input_audit/` | `report.txt`, `structure_shortcut.csv` |
| `error_analysis/` | Validation errors (`errors.csv`), label conflicts, and the blind check (`blind_sheet.csv`, `blind_key_DO_NOT_OPEN.csv`, `annotation_results.csv`) |
| `summary/` | Per-label F1 and confusion matrices on validation (`src/summarise_results.py`) |
| `figures/` | Every figure above |
| `eda/` | The four EDA figures (`notebooks/02_eda.ipynb`) |

The demo (`app/app.py`) uses E3 seed 13, the E3 model with the best validation selection score (0.835).
