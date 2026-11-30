"""Streamlit demo (step 9): which way does the meaning go between two phrases?

Runs one fine-tuned DeBERTa-v3-base model (E3, step 6) on the laptop. For two
phrases it predicts both directions, (A, B) and (B, A), shows whether the two
answers contradict each other, and gives the consistent answer chosen by joint
decoding (step 7).

Setup, once:
  1. pip install -r requirements-demo.txt
  2. From Google Drive, download the folder MyDrive/dico-nli-capstone/models/e3_seed13
     and unzip it so that models/e3_seed13/config.json exists in the project.
Run from the project root:
    streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import LABELS, REVERSE_LABEL  # noqa: E402
from joint_decoding import REVERSE, joint_decode  # noqa: E402
from train import predict_probs  # noqa: E402

# Seed 13 has the best validation selection score of the three E3 models (step 6).
DEFAULT_MODEL = ROOT / "models" / "e3_seed13"
MAX_LENGTH = 64


def meaning(label, first, second):
    """What a label says about a pair (first, second), in words."""
    return {"EQUIVALENCE": f"{first} and {second} mean the same ({first} ⇔ {second})",
            "FORWARD_ENTAILMENT": f"{first} entails {second} ({first} ⇒ {second})",
            "BACKWARD_ENTAILMENT": f"{second} entails {first} ({second} ⇒ {first})",
            "NEGATIVE_OTHER": "neither entails the other"}[label]


# Validation pairs: the model never trained on them. The first two are contradictions
# that joint decoding resolves correctly.
EXAMPLES = {
    "Type your own phrases": ("", ""),
    "to hold / holds": ("to hold", "holds"),
    "along the beach / along the ocean 's shore": ("along the beach", "along the ocean 's shore"),
    "A woman / A mother": ("A woman", "A mother"),
    "Driver of crashed Spanish train / Spanish train driver": ("Driver of crashed Spanish train",
                                                              "Spanish train driver"),
    "election for 7 September / Sept. 7 poll": ("election for 7 September", "Sept. 7 poll"),
    "court ruling / top court": ("court ruling", "top court"),
}

st.set_page_config(page_title="DiCo-NLI demo", page_icon="↔️", layout="centered")


@st.cache_resource
def load_model(model_dir):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    # The output order must be ours: label i of the model = LABELS[i].
    assert [model.config.id2label[i] for i in range(len(LABELS))] == LABELS, "unexpected label order"
    return tokenizer, model


def validation_scores(run):
    """The model's validation scores, if the results files are in the project."""
    files = {"on its own": ROOT / "results" / "deberta" / run / "scores.json",
             "with joint decoding": ROOT / "results" / "joint_decoding" / run / "scores.json"}
    return {name: json.loads(path.read_text(encoding="utf-8")) for name, path in files.items() if path.exists()}


# Sidebar: which model, and how well it did on validation
with st.sidebar:
    st.header("Model")
    model_dir = Path(st.text_input("Model folder", str(DEFAULT_MODEL)))
    st.caption("DeBERTa-v3-base fine-tuned on DiCo-NLI English Track 1 (experiment E3).")
    for name, scores in validation_scores(model_dir.name).items():
        st.markdown(f"**Validation, {name}:**  \nweighted F1 {scores['weighted_f1']:.3f} · "
                    f"SoftCons {scores['soft_cons']:.3f} · HardCons {scores['hard_cons']:.3f}")
    st.caption("Reversing a pair swaps FORWARD and BACKWARD; EQUIVALENCE stays. "
               "NEGATIVE_OTHER also stays: that is our own design assumption.")

if not (model_dir / "config.json").exists():
    st.error(f"No model found in {model_dir}. Download the folder MyDrive/dico-nli-capstone/models/"
             f"{model_dir.name} from Google Drive and unzip it there (see the README).")
    st.stop()
tokenizer, model = load_model(str(model_dir))
device = torch.device("cpu")

st.title("Which way does the meaning go?")
st.write("Directional inference between two short phrases (SemEval-2027 Task 2, DiCo-NLI, English). "
         "The model reads the pair in both orders. A consistent model must give answers that fit "
         "together: if A entails B, then the reversed pair (B, A) must say that B is entailed by A.")

choice = st.selectbox("Try a validation example (the model never trained on it), or type your own",
                      list(EXAMPLES))
left, right = st.columns(2)
a = left.text_input("Phrase A", EXAMPLES[choice][0], key=f"a-{choice}").strip()
b = right.text_input("Phrase B", EXAMPLES[choice][1], key=f"b-{choice}").strip()
if not a or not b:
    st.info("Type two phrases to compare.")
    st.stop()

p_ab = predict_probs(model, tokenizer, [a], [b], MAX_LENGTH, device)[0]
p_ba = predict_probs(model, tokenizer, [b], [a], MAX_LENGTH, device)[0]
own_ab, own_ba = LABELS[p_ab.argmax()], LABELS[p_ba.argmax()]
joint = LABELS[joint_decode(p_ab[None], p_ba[None])[0]]

# 1. Each direction on its own
st.subheader("1. The model on its own")
left, right = st.columns(2)
left.markdown(f"**(A, B)** = “{a}” → “{b}”  \n**{own_ab}**, {p_ab.max():.0%}  \n"
              f"{meaning(own_ab, 'A', 'B')}")
right.markdown(f"**(B, A)** = “{b}” → “{a}”  \n**{own_ba}**, {p_ba.max():.0%}  \n"
               f"{meaning(own_ba, 'B', 'A')}")
if own_ba == REVERSE_LABEL[own_ab]:
    st.success("Consistent: the two answers fit together.")
else:
    st.error(f"Contradiction: if (A, B) is {own_ab}, then (B, A) should be {REVERSE_LABEL[own_ab]}, "
             f"but the model says {own_ba}.")

# 2. Joint decoding
st.subheader("2. Joint decoding: one consistent answer")
st.markdown(f"**{joint}**: {meaning(joint, 'A', 'B')}.  \nSo (B, A) is **{REVERSE_LABEL[joint]}**.")
if joint != own_ab:
    st.info(f"Joint decoding changed the answer for (A, B) from {own_ab} to {joint}, because "
            f"this label fits both directions best.")

# 3. The numbers behind it
st.subheader("3. The probabilities")
combined = p_ab * p_ba[REVERSE]
st.dataframe(
    pd.DataFrame({"label for (A, B)": LABELS,
                  "p(A, B)": p_ab,
                  "p(B, A) of the reversed label": p_ba[REVERSE],
                  "combined (normalised)": combined / combined.sum()}),
    hide_index=True,
    column_config={column: st.column_config.ProgressColumn(column, format="%.3f", min_value=0.0,
                                                           max_value=1.0)
                   for column in ["p(A, B)", "p(B, A) of the reversed label", "combined (normalised)"]},
)
st.caption("Joint decoding picks the row with the highest combined score, p(A, B) × p(B, A) of the "
           "reversed label. That is the same as the highest log p(A, B) + log p(B, A), as in "
           "src/joint_decoding.py.")
