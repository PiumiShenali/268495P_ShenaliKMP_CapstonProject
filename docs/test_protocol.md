# Test protocol (E6): how the test set is used, fixed before it is used

**Written:** 22 December 2026, before any model was scored on the test set.
**Frozen:** the commit that adds this file to the repository (`git log --follow docs/test_protocol.md` shows it). Every `run_info.json` that `src/predict_test.py` writes records the code commit it ran from. That commit must be the freeze commit or a later one.

The test set is used once. Every choice is written down here before the test scores exist, so no test number can influence a choice. Anything decided after the test scores are seen is reported as post-hoc.

## 1. The test set

| View | Rows | Reversible pairs | Rows without a reversed partner |
|---|---|---|---|
| Full (official) | 660 | 277 (554 rows) | 106 |
| Clean | 644 | 270 (540 rows) | 104 |

- **Full view:** the official dev set of English Track 1, `data/processed/test.csv`. `src/prepare_data.py` makes it from `data/raw/dico_nli_dev_track1_reference.csv` and never changes its rows or labels.
- **Clean view:** the full view without the 16 rows (8 phrase pairs) whose phrase pair also occurs in the training data (`in_train` flag, `docs/data_audit.md`). A pair and its reverse are always removed together. The project notes say 645 / 15; the extra row is "A close-up view" → "Close up", which train has as "A close up view" → "Close up".
- **What has been seen of it so far:** no model has been scored on it. It appears only in descriptive checks:
  - row counts and label counts (`docs/data_audit.md`, `notebooks/02_eda.ipynb`);
  - overlap with train;
  - the input audit (`src/input_audit.py`), which checked whether the id structure reveals the label (section 7).

  None of these chose a model, a setting or a decoding.

## 2. The systems (frozen)

Nothing is trained, retrained or tuned for the test run.

**DeBERTa models.** These are the 9 models saved at their best validation epoch, stored on Google Drive at `MyDrive/dico-nli-capstone/models/<run>/`. Their settings are in `results/deberta/<run>/summary.json`.

| Experiment | Runs | Starting checkpoint (pinned revision) | Settings | Best epoch per seed |
|---|---|---|---|---|
| E3 | `e3_seed13`, `e3_seed42`, `e3_seed2027` | `microsoft/deberta-v3-base` (`8ccc9b6`) | lr 3e-5, λ = 0 | 6, 3, 4 |
| E4 | `e4_seed13`, `e4_seed42`, `e4_seed2027` | `microsoft/deberta-v3-base` (`8ccc9b6`) | lr 3e-5, λ = 0.5 | 9, 3, 3 |
| O3 | `o3_seed13`, `o3_seed42`, `o3_seed2027` | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (`6f5cf0a`) | lr 3e-5, λ = 0 | 2, 10, 5 |

**Baselines.** They are refit exactly as for validation: trained on `train_part` only, with every setting taken from validation. They are deterministic and run on the laptop.

- Baseline 0, majority: always FORWARD_ENTAILMENT.
- Baseline 0, random: labels drawn at the `train_part` label rates, seeds 0 to 4.
- Baseline 1: Logistic Regression on the 8 symmetric features (C = 0.01), and on all 13 features (C = 1). C was chosen on validation (`results/baseline1/c_grid.csv`).

**Decoding and combining** (the same as on validation):

- **argmax:** the most likely label of (text1, text2).
- **Joint decoding:** the label l with the highest log p(A, B)[l] + log p(B, A)[rev(l)]. Here (B, A) is the same row with its two phrases swapped. rev swaps FORWARD and BACKWARD and keeps EQUIVALENCE and NEGATIVE_OTHER (N → N is our design assumption).
- **3-seed ensemble:** the plain mean of the three seeds' probabilities, taken separately for each order. No weights and no seed left out.

**Systems scored on the test set**, each scored once:

| # | System | Prediction files |
|---|---|---|
| 1 | Baseline 0, majority | 1 |
| 2 | Baseline 0, random | 5 seeds |
| 3 | Baseline 1, symmetric features | 1 |
| 4 | Baseline 1, all features | 1 |
| 5 | E3 | 3 seeds |
| 6 | E3 + joint decoding | 3 seeds |
| 7 | E4 | 3 seeds |
| 8 | E4 + joint decoding | 3 seeds |
| 9 | O3 | 3 seeds |
| 10 | O3 + joint decoding | 3 seeds |
| 11 | E3 ensemble | 1 |
| 12 | **E3 ensemble + joint decoding (main system)** | 1 |
| 13 | E4 ensemble | 1 |
| 14 | E4 ensemble + joint decoding | 1 |
| 15 | O3 ensemble | 1 |
| 16 | O3 ensemble + joint decoding | 1 |

**The main system is the E3 3-seed ensemble with joint decoding.**
- **How it was chosen:** the project's fixed selection rule (the mean of weighted F1 and HardCons) gave it the highest validation score, 0.862. The next best were the O3 ensemble (0.860), then the E4 ensemble, E4 ensemble + joint decoding and O3 ensemble + joint decoding (0.856 each).
- **What this does not show:** these gaps are within validation noise (`results/bootstrap/diff.csv`). It is the main system because the rule picked it, not because it was shown to be better. It is also the simplest of the top systems: a standard starting checkpoint and no extra loss.
- **It stays the main system** whatever the test ranking turns out to be.

## 3. Metrics

- **Official metrics:** weighted F1, SoftCons and HardCons, from the organisers' scorer, unchanged (`src/scoring.py`, pinned commit).
- **Diagnostics:** macro F1, accuracy, F1 per label and the confusion matrix.
- **Selection score:** reported, but it chooses nothing on the test set.
- **Systems with 3 seeds:** reported as the mean ± sample standard deviation over the seeds, as on validation. An ensemble is one system, so it has no standard deviation.
- **SoftCons and joint decoding:** joint decoding cannot reach SoftCons 1.0. The official SoftCons counts a pair decoded NEGATIVE_OTHER in both orders as inconsistent. RQ3 is therefore judged by HardCons and weighted F1.

## 4. Comparisons, fixed in advance

Each comparison is A minus B.

| Question | A − B | Metrics read first |
|---|---|---|
| RQ1: does direction need directional features? | Baseline 1 all − Baseline 1 symmetric | weighted F1, HardCons |
| RQ1: fine-tuned cross-encoder against features | E3 − Baseline 1 all | weighted F1, SoftCons, HardCons |
| RQ2: does the consistency loss help? | E4 − E3 | HardCons, SoftCons, weighted F1 |
| RQ3: does joint decoding help? | E3 + joint − E3 | HardCons, weighted F1 |
| RQ3 on E4 | E4 + joint − E4 | HardCons, weighted F1 |
| Extra: averaging the seeds | E3 ensemble − E3 | weighted F1, HardCons, NEGATIVE_OTHER F1 |
| Extra: main system against a single model | E3 ensemble + joint − E3 | weighted F1, HardCons, NEGATIVE_OTHER F1 |
| Extra: joint decoding on the ensemble | E3 ensemble + joint − E3 ensemble | HardCons |
| Extra: starting from an NLI checkpoint | O3 − E3 | weighted F1, HardCons, NEGATIVE_OTHER F1 |
| Extra: the two alternative recipes | E4 ensemble + joint − E3 ensemble + joint; O3 ensemble + joint − E3 ensemble + joint | weighted F1, HardCons |

Baseline 0 shows the floor and is not compared. No comparison is added after the test scores are seen. A comparison found useful later is reported as exploratory.

## 5. Uncertainty and the wording of claims

**The bootstrap:**
- paired, 5,000 resamples, seed 0 (`src/bootstrap_ci.py`);
- the unit of resampling is a reversible pair (both rows together) or a row without a partner;
- every system is scored on the same resamples;
- intervals are 95% percentile intervals.

**What the intervals cover.** For a system with 3 seeds, each metric is the mean over the seeds on each resample. The interval therefore covers test-set sampling only. Seed-to-seed variation is shown separately, as the ± and as the difference seed by seed.

**Scale.** With 277 pairs, one HardCons pair is 0.004, and one row of weighted F1 is about 0.0015.

**Claim rules:**
- **"A improves on B"** (or "A is worse") needs both of these:
  - the 95% interval of A − B excludes 0;
  - if both are systems with 3 seeds, the difference has the same sign on all 3 seeds (seed s of A against seed s of B).
- **If the interval contains 0:** "no measurable difference on this test set". Never "no effect", "equal" or "worse".
- **If the interval excludes 0 but the seeds disagree:** "a difference on this test set that is not stable across seeds".
- **Full and clean views:** the full view is the headline and the clean view is a robustness check. If they disagree on a claim, both are reported and the weaker of the two decides the wording.
- **Validation and test:** both are reported. Where they disagree, the test result is the finding and the validation result shows how the system was chosen. Neither is hidden.
- **The organisers' pilot:** never write "better than the organisers' pilot". The pilot used different labels and no NEGATIVE_OTHER, so it is a plausibility check only.

## 6. Order of work

1. **Freeze.** Commit and push this file, `src/predict_test.py` and `notebooks/07_predict_test.ipynb`.
2. **Predict** (Colab, `notebooks/07_predict_test.ipynb`, which runs `src/predict_test.py`). For each of the 9 models:
   - **Validation check:** reload the model, predict validation in both orders, and compare with the probabilities saved when it was trained (`results/deberta/<run>/val_probabilities.csv`). Every probability must agree to within 0.001.
   - **Predict** the 660 test rows in both orders.
   - **Save** `results/test/deberta/<run>/test_probabilities.csv` and `run_info.json`. The run info records the code commit, the test file's SHA-256, the package versions, the device and the validation check.

   This step loads no labels and computes no score, so running it again is harmless.
3. **Score once** (laptop, `src/score_test.py`). The script is written, reviewed and committed before it is run. It:
   - refits the baselines (section 2);
   - decodes every DeBERTa system from the saved test probabilities;
   - checks that every system has exactly one prediction per test row;
   - scores every system with the official scorer, on the full and the clean view;
   - computes the bootstrap intervals and the comparisons of section 4;
   - writes everything to `results/test/`, together with a `SCORED` marker. If the marker exists, the script refuses to run again.
4. **Report.** The test tables, the accuracy-against-consistency chart and examples of contradictions.
5. **Error analysis of the main system's test errors.** This is a description only:
   - the same automatic error types as on validation (`suggested_type` in `src/error_analysis.py`);
   - 10 to 15 hand-picked examples.

   Nothing is changed because of it.

## 7. What a system may and may not use

At prediction time, every system sees only the two phrases of the row: text1 and text2.

**Never used as input or for decoding:**
- pair_id;
- instance_id, except as the key that joins a prediction to its row;
- reverse_pair_id;
- the `__original` / `__flipped` suffix;
- whether the swapped partner row is in the file;
- the labels;
- any other test row.

Joint decoding builds (B, A) by swapping the row's own two phrases. It never looks up the partner row. `src/predict_test.py` loads only the columns instance_id, text1 and text2 (`usecols`). The labels and reverse_pair_id are read only in step 3, by the scoring, as the official scorer does.

**Why this matters.** The input audit (`results/input_audit/report.txt`) found that the file structure alone reveals NEGATIVE_OTHER:
- A row whose pair has no swapped partner in the file is NEGATIVE_OTHER for 100% of dev rows and 99.9% of train rows.
- Used on validation, this would raise weighted F1 from 0.838 to 0.911 and NEGATIVE_OTHER F1 from 0.682 to 1.000 (E3 ensemble, argmax).
- Our systems do not use it. The code scan found no use on the prediction path.

The report describes this shortcut as a finding, and no system that uses it is part of the test run.

**Question to the organisers** (sent privately, not as a public issue): may this structure be used as input?
Status: *(fill in: not sent / sent on DATE / answer received on DATE: ...)*

## 8. If something goes wrong

- **A model fails the validation check.** Stop. That model is not used on the test set, and no other model takes its place. Find the cause (for example a wrong folder or a changed package version) and write it in the log. A model is used only once it passes the check without retraining.
- **Colab disconnects during step 2.** Run the notebook again. Finished models are skipped.
- **A bug is found in step 3 after scoring.** A bug means the code does not do what this document says. Fix it, score once more, and write the bug, the fix and both results in the log. A score lower than expected is not a bug.
- **A system cannot be scored** (for example, a file is missing). Report it as missing. Nothing is substituted.

## 9. After the test

- **Nothing changes because of the test numbers:** no retraining, and no change of settings, decoding or main system.
- **Future work** is not part of this evaluation. That covers:
  - adding swapped NEGATIVE_OTHER rows to training;
  - the binary-entailment head;
  - cross-validation to settle E4 against E3;
  - retraining on all labelled rows (`src/final_run.py`);
  - a larger backbone.

  If any of it is run, it is reported separately, marked "after the test", and not presented as if it had been planned.

## 10. Validation results the choices were based on

From `results/validation_scores.csv` (436 rows, 184 pairs). Systems with 3 seeds are the mean over the seeds.

| System | Weighted F1 | SoftCons | HardCons | Selection |
|---|---|---|---|---|
| Baseline 1, symmetric features | 0.401 | 0.315 | 0.179 | 0.290 |
| Baseline 1, all features | 0.583 | 0.777 | 0.560 | 0.572 |
| E3 | 0.818 | 0.922 | 0.844 | 0.831 |
| E3 + joint decoding | 0.821 | 0.953 | 0.866 | 0.843 |
| E4 | 0.828 | 0.913 | 0.855 | 0.841 |
| E4 + joint decoding | 0.824 | 0.935 | 0.866 | 0.845 |
| O3 | 0.824 | 0.928 | 0.855 | 0.840 |
| O3 + joint decoding | 0.822 | 0.960 | 0.877 | 0.850 |
| E3 ensemble | 0.838 | 0.929 | 0.864 | 0.851 |
| **E3 ensemble + joint decoding** | **0.843** | 0.951 | **0.880** | **0.862** |
| E4 ensemble | 0.842 | 0.924 | 0.870 | 0.856 |
| E4 ensemble + joint decoding | 0.836 | 0.940 | 0.875 | 0.856 |
| O3 ensemble | 0.839 | 0.951 | 0.880 | 0.860 |
| O3 ensemble + joint decoding | 0.831 | 0.962 | 0.880 | 0.856 |

**Main system on validation** (`results/bootstrap/ci.csv`):
- weighted F1 0.843 [0.798, 0.886];
- HardCons 0.880 [0.832, 0.924].

The test scores are expected to fall in roughly this range. A large gap would be reported and discussed, not corrected.

## 11. Log

| Date | Event |
|---|---|
| 2026-12-22 | Protocol written. |
| 2026-12-22 | Protocol committed and pushed (commit `544ae8f`). |
| | Organisers asked about the id structure (status: ____). |
| 2026-12-22 | Step 2 on Colab (Tesla T4, code commit `544ae8f`): validation checks passed for 9 of 9 models (largest difference 5.0e-07, the rounding of the saved files); 660 test rows predicted in both orders. |
| 2026-12-22 | `src/score_test.py` written and tested on validation posing as the test set (it reproduced every validation score and interval); committed before it is run. |
| 2026-12-22 | Step 3: test scored once (code commit `b92546c`; `results/test/SCORED.json`, `results/test/report.txt`). The full and clean views agree on all 26 verdicts. |
