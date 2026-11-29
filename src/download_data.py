"""Download the English (Track 1) DiCo-NLI data and the official scorer at a fixed version.

The organizers' repository is still being updated, so we pin one commit and
check every file against its SHA-256 checksum. The script stops with an error
if any file differs, so every run of the project uses exactly the same data
and the same scorer.

Usage (from the project root):
    python src/download_data.py                    # download from GitHub
    python src/download_data.py --from-local DIR   # copy from a local copy of the
                                                   # organizers' repo (DIR contains
                                                   # final_data/ and evaluation_functions/)
"""
import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

REPO = "ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI"
# 12 Nov 2026: "Clarify PhrasIS training policy and contamination in FAQ"
COMMIT = "2c3e909bfa263a583976d30e2f3fcfc43fedff20"
BASE_URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
THIRD_PARTY_DIR = PROJECT_ROOT / "third_party"

# The data: path in the organizers' repo -> expected SHA-256. Saved flat in data/raw/.
DATA_FILES = {
    "final_data/train/dico_nli_train_track1_participant_labeled.csv": "5e8dd9f3a7e000933fec3c9e64d064f9a25586f141f58d6e6afb47c4fc797211",
    "final_data/train/dico_nli_train_track1_reference.csv": "c8f4d8587711e0beaefc115606e5c29c3e78dc6660e074967428af0fed069ee4",
    "final_data/dev/dico_nli_dev_track1_participant_labeled.csv": "80b7152f7ccf0d349d42ad2f098988106689b918b36337e5756b121d17513511",
    "final_data/dev/dico_nli_dev_track1_reference.csv": "8d5cd11c1c60df3c9b59254d12a60fb2cf43e91dde01b46c8a8f296b806134bc",
}

# The official scorer, used unchanged. Saved in third_party/evaluation_functions/,
# which is not committed: it is the organizers' code (GPL-3.0), fetched like the data.
SCORER_FILES = {
    "evaluation_functions/__init__.py": "5e5ff6d6fd58b01638a8fd7ee7f482431bff837d134a0e79e5bfe0a5705baa15",
    "evaluation_functions/__main__.py": "f27cadcf05f172d2b853cb371ab3f99b098287f0ddbe0e19179df8a1143962fa",
    "evaluation_functions/aggregation.py": "a8ab594ca319c5c1eeeaa7307e427d028614cb65e37d5e95f2efaf60dfac4fc0",
    "evaluation_functions/cli.py": "00062311915e28170b71b4a524cf270381c6b8256660c45f3d182d603cb95540",
    "evaluation_functions/errors.py": "00173f95a00c80e8190a8e73f2b452856c11a8eaaee72608a03cffb47f2cb128",
    "evaluation_functions/io.py": "a87e368e154c4cd7350142d1af5a4c83041a81f68d18dbbc9b5f5bc2297c4cd1",
    "evaluation_functions/labels.py": "d500de7a8ef68460322516e4cbf431e19387e7555e9a4c2b2673dd727b17a98f",
    "evaluation_functions/metrics.py": "448c0fd72b149b091216b9a65bfbf88b3744aa124f20e5c241c51ff33f7efd7e",
    "evaluation_functions/schemas.py": "3a8cbca1ae93ba547d23bcf9c8eec0de2cf803f5fdc63166e7ad3fbb243c3193",
    "evaluation_functions/scorer.py": "076c5956e82fffe6234f1cecb3351f555c92f3d61798eab30f68e0116a7c038f",
    "evaluation_functions/templates.py": "ded61fc53ddbdebd25f27ed01730012693f742dd210654d61392603ce4892c27",
    "evaluation_functions/validation.py": "bb6258b41b1312fc88e5851bf9bb8615694c3600b0ef73643bc1cdff7720b9ea",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(rel, target, local_root):
    target.parent.mkdir(parents=True, exist_ok=True)
    if local_root is not None:
        shutil.copyfile(local_root / rel, target)
    else:
        with urllib.request.urlopen(f"{BASE_URL}/{rel}", timeout=60) as resp, open(target, "wb") as out:
            shutil.copyfileobj(resp, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from-local", type=Path, metavar="DIR",
                        help="root of a local copy of the organizers' repo "
                             "(contains final_data/ and evaluation_functions/)")
    args = parser.parse_args()

    targets = {rel: RAW_DIR / Path(rel).name for rel in DATA_FILES}
    targets.update({rel: THIRD_PARTY_DIR / rel for rel in SCORER_FILES})
    expected = {**DATA_FILES, **SCORER_FILES}

    bad = []
    for rel, target in targets.items():
        fetch(rel, target, args.from_local)
        shown = target.relative_to(PROJECT_ROOT).as_posix()
        if sha256(target) == expected[rel]:
            print(f"OK   {shown}")
        else:
            print(f"BAD  {shown}")
            target.unlink()  # never leave a wrong file where scripts could read it
            bad.append(shown)

    if bad:
        sys.exit(f"Checksum mismatch for {bad}: these files differ from commit {COMMIT[:7]}.")
    print(f"All {len(targets)} files match commit {COMMIT[:7]} "
          f"({len(DATA_FILES)} data files, {len(SCORER_FILES)} scorer files).")


if __name__ == "__main__":
    main()
