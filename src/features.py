"""Hand-made features for Baseline 1 (notes, experiment E2).

13 numbers per phrase pair, with A = text1 and B = text2, in two groups:
  - DIRECTIONAL (5): they change when A and B are swapped (a sign flips, or two
    features trade places), so they can tell FORWARD from BACKWARD.
  - SYMMETRIC (8): they stay exactly the same when A and B are swapped, so a
    model that sees only these must give (A, B) and (B, A) the same label.

The saved text is never changed. Lowercasing and splitting happen only in here,
with the same normalise() as the group key (capitals and punctuation ignored).

Change from the notes: they list "identical" as a symmetric feature, but no
train_part pair is identical after normalising (EDA, section 6), so it would
always be 0. "abs_length_diff" replaces it: the EDA (Figure 3) shows that
"same length" is common for EQUIVALENCE and NEGATIVE_OTHER, rare for the
entailment labels.
"""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from common import normalise

DIRECTIONAL = [
    "length_diff",       # words in A minus words in B
    "words_only_in_a",   # different words that appear in A but not in B
    "words_only_in_b",   # different words that appear in B but not in A
    "b_inside_a",        # 1 if B appears inside A as whole words ("Japanese PM Shinzo Abe" / "Abe")
    "a_inside_b",        # 1 if A appears inside B as whole words
]
SYMMETRIC = [
    "shared_words",          # different words that appear in both
    "jaccard",               # shared words / all different words
    "abs_length_diff",       # |words in A - words in B|
    "tfidf_cosine",          # word similarity, rare words counting more (weights from train_part)
    "char_trigram_jaccard",  # similarity of 3-letter pieces: catches "bomber" / "bombers"
    "plural_only",           # 1 if the phrases differ only in singular vs plural of one word
    "same_numbers",          # 1 if both contain the same numbers (or both contain none)
    "same_head_word",        # 1 if the last word, usually the main noun, is the same
]
ALL = DIRECTIONAL + SYMMETRIC

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def inside(short, long):
    """True if phrase `short` appears inside phrase `long` as whole words, and they differ."""
    return short != long and f" {short} " in f" {long} "


def singular_plural(x, y):
    """True if word lists x and y differ in one word only, which is the other plus "s" or "es"."""
    different = [(p, q) for p, q in zip(x, y) if p != q]
    if len(x) != len(y) or len(different) != 1:
        return False
    p, q = different[0]
    return any(longer == shorter + end for longer, shorter in [(p, q), (q, p)] for end in ("s", "es"))


def trigrams(text):
    """The 3-character pieces of a phrase, with spaces marking where words start and end."""
    padded = f" {text} "
    return {padded[i:i + 3] for i in range(len(padded) - 2)}


def jaccard(x, y):
    return len(x & y) / len(x | y) if x | y else 0.0


def fit_tfidf(phrases):
    """Learn TF-IDF word weights from training phrases only (no validation or test text)."""
    return TfidfVectorizer(preprocessor=normalise, token_pattern=r"(?u)\b\w+\b").fit(phrases)


def make_features(df, tfidf):
    """The 13 features for every row of df (columns text1, text2), in the order of ALL."""
    rows = []
    for text_a, text_b in zip(df.text1, df.text2):
        a, b = normalise(text_a), normalise(text_b)
        words_a, words_b = a.split(), b.split()
        set_a, set_b = set(words_a), set(words_b)
        rows.append({
            "length_diff": len(words_a) - len(words_b),
            "words_only_in_a": len(set_a - set_b),
            "words_only_in_b": len(set_b - set_a),
            "b_inside_a": int(inside(b, a)),
            "a_inside_b": int(inside(a, b)),
            "shared_words": len(set_a & set_b),
            "jaccard": jaccard(set_a, set_b),
            "abs_length_diff": abs(len(words_a) - len(words_b)),
            "char_trigram_jaccard": jaccard(trigrams(a), trigrams(b)),
            "plural_only": int(singular_plural(words_a, words_b)),
            "same_numbers": int(sorted(NUMBER.findall(text_a)) == sorted(NUMBER.findall(text_b))),
            "same_head_word": int(words_a[-1:] == words_b[-1:]),
        })
    features = pd.DataFrame(rows, index=df.index)
    # TF-IDF rows have length 1, so the dot product of two rows is their cosine.
    vectors_a, vectors_b = tfidf.transform(df.text1), tfidf.transform(df.text2)
    features["tfidf_cosine"] = np.asarray(vectors_a.multiply(vectors_b).sum(axis=1)).ravel()
    return features[ALL]
