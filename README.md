# 268495P_ShenaliKMP_CapstonProject
Capstone project repository - NLP Project

**Improving Natural Language Inference by Understanding Directional Relationships in Phrase Pairs**

Capstone Project, based on SemEval-2027 Task 2 (DiCo-NLI), English track only.

Data: the official DiCo-NLI English Track 1 files, pinned to the organisers' commit `2c3e909` (12 Nov 2026) of [ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI). See [data/README.md](data/README.md).

## Pipeline

![The DiCo-NLI pipeline: two paths, one scorer](docs/architecture.png)

Both paths read the same split files and end at the same official scorer, so every comparison is fair. `python src/architecture_diagram.py` draws this figure, as `docs/architecture.png` and as a PDF copy for the report.

## Results

All results are in [results/README.md](results/README.md): the final test results (scored once, under the rules fixed beforehand in [docs/test_protocol.md](docs/test_protocol.md)) and the validation results that chose the systems.

On the test set (660 rows), the main system (DeBERTa-v3-base, 3-seed ensemble + joint decoding) reaches weighted F1 0.821, SoftCons 0.928 and HardCons 0.856:
- **RQ1:** the fine-tuned model beats the feature baseline by +0.29 weighted F1 and +0.33 HardCons.
- **RQ2:** the consistency loss shows no measurable effect.
- **RQ3:** joint decoding raises HardCons on every seed (+0.013 for E3, +0.017 for E4), removes every contradiction, and leaves accuracy unchanged.

## Setup

Python 3.14 on Windows (PowerShell), from the project folder:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/download_data.py
python src/prepare_data.py
python src/scoring.py
python src/baseline0.py
python src/baseline1.py
```

- `download_data.py` downloads the English data into `data/raw/` and the official scorer into `third_party/evaluation_functions/`, both from the pinned commit, and checks each file's SHA-256 checksum (see [data/README.md](data/README.md)).
- `prepare_data.py` audits the data, removes the one conflicting phrase pair, and makes the train/validation/test files in `data/processed/` (see [docs/data_audit.md](docs/data_audit.md)).
- `scoring.py` checks the scorer wrapper: the true validation labels must score 1.0.
- `baseline0.py` scores the majority and random baselines on validation. Every system's validation scores are collected in `results/validation_scores.csv`.
- `baseline1.py` trains Logistic Regression on 13 hand-made features (`src/features.py`): once with the 8 symmetric features only and once with all 13, which adds the 5 directional ones.

### On Google Colab (GPU, for DeBERTa)

Open [notebooks/00_colab_setup.ipynb](https://colab.research.google.com/github/PiumiShenali/268495P_ShenaliKMP_CapstonProject/blob/main/notebooks/00_colab_setup.ipynb) in Colab, choose *Runtime → Change runtime type → T4 GPU*, and run all cells. It does four things:

- clones this repository;
- downloads the data and the scorer;
- rebuilds the processed files, checking that the split matches `data/splits/`;
- checks the DeBERTa tokenizer.

Trained models are saved to Google Drive, not to the repository.

To train DeBERTa-v3-base, open [notebooks/03_train_deberta.ipynb](https://colab.research.google.com/github/PiumiShenali/268495P_ShenaliKMP_CapstonProject/blob/main/notebooks/03_train_deberta.ipynb) in Colab and run all cells. It uses the training loop in `src/train.py` and the packages pinned in `requirements-colab.txt`.

1. Colab trains the models and downloads `deberta_results.zip` to the laptop.
2. Unzip it into `results/deberta/`.
3. Run `python src/record_deberta.py`, which adds the results to `results/validation_scores.csv`.
4. Run `python src/joint_decoding.py` (no GPU needed). It makes the predictions for (A, B) and (B, A) consistent, using the saved probabilities, and adds "DeBERTa-v3-base (E3) + joint decoding" to the same table.
5. Run `python src/summarise_results.py` (no GPU needed). It redraws the per-label table, the confusion matrices and the figures in `results/summary/` and `results/figures/`.

The consistency loss (experiment E4) uses the same loop with `lambda_cons > 0`. It is trained with [notebooks/04_train_consistency.ipynb](https://colab.research.google.com/github/PiumiShenali/268495P_ShenaliKMP_CapstonProject/blob/main/notebooks/04_train_consistency.ipynb), which first runs the unit tests in `tests/test_consistency.py`. Steps 2 to 4 above then record E4 as well.

### Demo

A Streamlit app (`app/app.py`) runs one trained model on the laptop's CPU. For two phrases it predicts both directions, shows whether they contradict each other, and gives the consistent answer chosen by joint decoding.

1. Install the demo packages:

   ```powershell
   pip install -r requirements-demo.txt
   ```

2. From Google Drive, download the folder `MyDrive/dico-nli-capstone/models/e3_seed13`. Seed 13 is the E3 model with the best validation selection score. Unzip it so that `models/e3_seed13/config.json` exists. `models/` is not committed.
3. Start the app:

   ```powershell
   streamlit run app/app.py
   ```

## Folders

| Folder | Contents |
|---|---|
| `data/raw/` | Official data, downloaded by `src/download_data.py` (not committed) |
| `data/processed/` | Training, validation and test files made by `src/prepare_data.py` (not committed) |
| `data/splits/` | Which training row went to training or validation (IDs only, committed) |
| `third_party/` | The official DiCo-NLI scorer, downloaded by `src/download_data.py`, used unchanged (not committed) |
| `src/` | Python code |
| `notebooks/` | EDA and analysis notebooks |
| `configs/` | Experiment settings |
| `results/` | Scores, figures and predictions |
| `docs/` | Data audit and other write-ups |
| `app/` | Streamlit demo |
| `tests/` | Unit tests |
