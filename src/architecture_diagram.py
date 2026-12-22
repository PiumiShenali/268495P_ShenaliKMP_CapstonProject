"""The system architecture diagram (Milestone 2, step 10; updated for the final report).

The pipeline as built has two paths: hand-made features with Logistic Regression,
and DeBERTa-v3-base. Both read the same split files and end at the same official
scorer, so every comparison is fair. The drawing follows the figure "DiCo-NLI
pipeline: two paths, one scorer" in the project notes. It adds what was actually
built: the script behind each box, the two reading orders, and how validation and
test are used. The Milestone 3 additions are the NLI start (O3), the 3-seed ensembles
and the one-time test run under the frozen protocol (docs/test_protocol.md).

Writes docs/architecture.png (README, slides) and docs/architecture.pdf (report).
Run from the project folder:
    python src/architecture_diagram.py
"""
import matplotlib

matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from common import ROOT  # noqa: E402

OUT = ROOT / "docs" / "architecture"

# All sizes are in inches. The axes fill the whole figure, so one data unit is one inch.
WIDTH = 10.0
LEFT_X, CENTRE_X, RIGHT_X = 2.45, 5.0, 7.55          # column centres
SIDE_W, CENTRE_W, SCORER_W = 4.3, 4.6, 5.8           # box widths; the scorer spans both paths
GAP, BRANCH_GAP, MARGIN = 0.32, 0.6, 0.15            # between rows, below the split, around the edge
PAD, TITLE_H, LINE_H, SCRIPT_H = 0.11, 0.25, 0.19, 0.2   # inside a box
INSET = 0.1                                          # text must stay this far inside a box

INK, DETAIL, MUTED, EDGE, LINE = "#1a1a1a", "#3d3d3d", "#6b6b6b", "#a6a6a6", "#8c8c8c"
SCORER_FACE, SCORER_EDGE = "#e8f1fc", "#1f6fd1"


def box(x, width, title, lines, script, highlight=False):
    return {"x": x, "w": width, "title": title, "lines": lines, "script": script,
            "highlight": highlight}


# Each row maps a box name to its box. The rows are drawn from top to bottom.
ROWS = [
    {"ingest": box(CENTRE_X, CENTRE_W, "Ingest",
                   ["data + scorer pinned to commit 2c3e909, SHA-256 checked"],
                   "src/download_data.py")},
    {"split": box(CENTRE_X, CENTRE_W, "Audit and grouped split",
                  ["1 conflicting pair removed",
                   "both orders and near-copies of a pair kept together",
                   "train 2,603 · validation 436 · test 660 (official dev)"],
                  "src/prepare_data.py")},
    {"features": box(LEFT_X, SIDE_W, "Hand-made features",
                     ["5 directional + 8 symmetric = 13 features",
                      "TF-IDF fitted on train only"],
                     "src/features.py"),
     "input": box(RIGHT_X, SIDE_W, "Cross-encoder input",
                  ["[CLS] A [SEP] B [SEP], max 64 tokens",
                   "every pair read in both orders: (A, B) and (B, A)"],
                  "src/train.py")},
    {"baselines": box(LEFT_X, SIDE_W, "Baselines 0 and 1",
                      ["E1: majority · random (5 seeds), no features",
                       "E2: Logistic Regression, symmetric vs all features"],
                      "src/baseline0.py · src/baseline1.py"),
     "deberta": box(RIGHT_X, SIDE_W, "DeBERTa-v3-base",
                    ["E3: 4-class head, cross-entropy, lr 3e-5, 3 seeds",
                     "E4: + λ × symmetric KL between orders, λ = 0.5",
                     "O3: E3's recipe from an NLI-trained checkpoint"],
                    "src/train.py, on Google Colab (T4 GPU)")},
    {"inference": box(RIGHT_X, SIDE_W, "Inference",
                      ["p(A, B) and p(B, A) from the same model",
                       "one seed, or the 3-seed mean of the probabilities",
                       "argmax per order, or joint decoding (E5)"],
                      "src/joint_decoding.py · src/ensemble.py")},
    {"scorer": box(CENTRE_X, SCORER_W, "Official scorer (organisers' code, unchanged)",
                   ["weighted F1 · SoftCons · HardCons",
                    "validation: chooses C, lr, λ and the epoch by mean(weighted F1, HardCons)",
                    "test (660): scored once, under a protocol frozen beforehand (E6)"],
                   "third_party/evaluation_functions · src/scoring.py · src/score_test.py",
                   highlight=True)},
    {"outputs": box(CENTRE_X, CENTRE_W, "Outputs",
                    ["results/ (validation and test) · error analysis (E6)",
                     "Streamlit demo: both orders and joint decoding"],
                    "src/test_analysis.py · app/app.py")},
]
BOXES = {name: b for row in ROWS for name, b in row.items()}


def content_height(b):
    return 2 * PAD + TITLE_H + LINE_H * len(b["lines"]) + SCRIPT_H


def place_rows():
    """Give every box a top and a bottom (boxes in a row share its height); return the figure height."""
    y = -MARGIN
    for row in ROWS:
        height = max(content_height(b) for b in row.values())
        for b in row.values():
            b["top"], b["bottom"] = y, y - height
        y -= height + (BRANCH_GAP if "split" in row else GAP)
    return MARGIN - min(b["bottom"] for b in BOXES.values())


def draw_box(ax, b):
    """The box and its text: a bold title, the detail lines, and the script in grey."""
    face, edge, width = (SCORER_FACE, SCORER_EDGE, 2.0) if b["highlight"] else ("white", EDGE, 1.0)
    ax.add_patch(FancyBboxPatch((b["x"] - b["w"] / 2, b["bottom"]), b["w"], b["top"] - b["bottom"],
                                boxstyle="round,pad=0,rounding_size=0.09",
                                facecolor=face, edgecolor=edge, linewidth=width, zorder=2))
    # Centre the text vertically when the box is taller than its own text needs.
    y = b["top"] - PAD - ((b["top"] - b["bottom"]) - content_height(b)) / 2
    b["texts"] = [ax.text(b["x"], y, b["title"], ha="center", va="top", fontsize=11.5,
                          fontweight="bold", color=INK, zorder=3)]
    y -= TITLE_H
    for line in b["lines"]:
        b["texts"].append(ax.text(b["x"], y, line, ha="center", va="top", fontsize=9.5,
                                  color=DETAIL, zorder=3))
        y -= LINE_H
    b["texts"].append(ax.text(b["x"], y - 0.03, b["script"], ha="center", va="top", fontsize=8.5,
                              family="monospace", color=MUTED, zorder=3))


def connect(ax, *points, head=True):
    """A grey line through the points, with an arrowhead at the last point."""
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=LINE, linewidth=1.2, solid_capstyle="round", solid_joinstyle="round",
            zorder=1)
    if head:
        ax.annotate("", xy=points[-1], xytext=points[-2], zorder=1,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.3", color=LINE,
                                    linewidth=1.2, shrinkA=0, shrinkB=0))


def draw(height):
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(-height, 0)
    ax.axis("off")
    for b in BOXES.values():
        draw_box(ax, b)
    B = BOXES

    # Ingest → split → the two paths
    connect(ax, (CENTRE_X, B["ingest"]["bottom"]), (CENTRE_X, B["split"]["top"]))
    y_branch = B["split"]["bottom"] - BRANCH_GAP / 2
    connect(ax, (CENTRE_X, B["split"]["bottom"]), (CENTRE_X, y_branch), head=False)
    connect(ax, (LEFT_X, y_branch), (RIGHT_X, y_branch), head=False)
    for x, label, first in [(LEFT_X, "baseline path", "features"), (RIGHT_X, "transformer path", "input")]:
        connect(ax, (x, y_branch), (x, B[first]["top"]))
        ax.text(x, y_branch + 0.05, label, ha="center", va="bottom", fontsize=9.5, style="italic",
                color=MUTED)

    # Down each path, then straight into the one scorer, then the outputs
    connect(ax, (LEFT_X, B["features"]["bottom"]), (LEFT_X, B["baselines"]["top"]))
    connect(ax, (RIGHT_X, B["input"]["bottom"]), (RIGHT_X, B["deberta"]["top"]))
    connect(ax, (RIGHT_X, B["deberta"]["bottom"]), (RIGHT_X, B["inference"]["top"]))
    connect(ax, (LEFT_X, B["baselines"]["bottom"]), (LEFT_X, B["scorer"]["top"]))
    connect(ax, (RIGHT_X, B["inference"]["bottom"]), (RIGHT_X, B["scorer"]["top"]))
    connect(ax, (CENTRE_X, B["scorer"]["bottom"]), (CENTRE_X, B["outputs"]["top"]))

    # The shared interface, in the empty space beside the inference box
    y_note = (B["inference"]["top"] + B["inference"]["bottom"]) / 2
    ax.text(LEFT_X + 0.2, y_note + 0.03, "every system writes the same file:", ha="left", va="bottom",
            fontsize=9, color=DETAIL)
    ax.text(LEFT_X + 0.2, y_note - 0.03, "instance_id,label", ha="left", va="top", fontsize=8.5,
            family="monospace", color=MUTED)
    return fig, ax


def text_outside_boxes(fig, ax):
    """The texts that do not fit inside their box, so a long line is caught before it is used."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()
    problems = []
    for b in BOXES.values():
        left, right = b["x"] - b["w"] / 2 + INSET, b["x"] + b["w"] / 2 - INSET
        for text in b["texts"]:
            extent = text.get_window_extent(renderer).transformed(to_data)
            if extent.x0 < left or extent.x1 > right or extent.y0 < b["bottom"]:
                problems.append(text.get_text())
    return problems


if __name__ == "__main__":
    plt.rcParams["pdf.fonttype"] = 42  # embed TrueType fonts, so the text in the PDF stays text
    height = place_rows()
    fig, ax = draw(height)

    problems = text_outside_boxes(fig, ax)
    if problems:
        print("WARNING: these texts do not fit inside their box:", *problems, sep="\n  ")
    else:
        print(f"Check: all text fits inside its box ({len(BOXES)} boxes).")

    for suffix, dpi in [(".png", 200), (".pdf", None)]:
        path = OUT.with_suffix(suffix)
        fig.savefig(path, dpi=dpi, facecolor="white")
        print(f"Saved {path.relative_to(ROOT).as_posix()}")
    print(f"Size: {WIDTH:.1f} x {height:.1f} inches")
