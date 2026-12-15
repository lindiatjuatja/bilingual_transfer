"""Fact-recall split construction: PropN group x Adj group grid, one panel per L1 word-order case."""

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon, Rectangle

from theme import add_mpl_strip, c1, c2, navy, rust, save_fig, style_mpl_axes, text_color

# Mirrors scripts/evaluate_transfer/fact_recall/construct_facts.py: each cell is one split of
# 100 facts, zipping the i-th PropN of one group with the i-th Adj of another.
L0_COLOR, L1_COLOR = navy, rust
GROUPS = ["a", "b", "c", "d"]
SPLIT_STYLE = {  # label, train color(s), test color
    "parallel": ("Parallel", (L0_COLOR, L1_COLOR), None),
    "train_0_only": ("L0 only", (L0_COLOR,), None),
    "train_1_only": ("L1 only", (L1_COLOR,), None),
    "train_1_test_0": ("Train L1\n$\\rightarrow$ Test L0", (L1_COLOR,), L0_COLOR),
    "train_0_test_1": ("Train L0\n$\\rightarrow$ Test L1", (L0_COLOR,), L1_COLOR),
}
CASES = [
    (
        "L1 Subject before Predicate\n(SVO, VSO, VSO$_{NAdj}$, SOV, SOV$_{Postp}$)",
        "Recall target: Adj (L0), Adj (L1)",
        {
            "parallel": [("a", "c"), ("b", "d")],
            "train_0_only": [("a", "a")],
            "train_1_only": [("b", "b")],
            "train_1_test_0": [("c", "c")],
            "train_0_test_1": [("d", "d")],
        },
    ),
    (
        "L1 Predicate First\n(VOS, VOS$_{AdjN}$, OVS)",
        "Recall target: Adj (L0), PropN (L1)",
        {
            "parallel": [("d", "a"), ("a", "c")],
            "train_0_only": [("a", "b")],
            "train_1_only": [("b", "a")],
            "train_1_test_0": [("c", "c")],
            "train_0_test_1": [("d", "d")],
        },
    ),
]
PAD = 0.06  # gap between cells (data units; cells are 1 x 1)
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]  # plotnine's default


def draw_cell(ax, x, y, split):
    label, train, test = SPLIT_STYLE[split]
    x0, y0, s = x + PAD, y + PAD, 1 - 2 * PAD
    if len(train) == 2:  # diagonal split: L0 upper-left, L1 lower-right
        ax.add_patch(Polygon([(x0, y0), (x0, y0 + s), (x0 + s, y0 + s)], closed=True, facecolor=train[0], edgecolor="none", zorder=2))
        ax.add_patch(Polygon([(x0, y0), (x0 + s, y0), (x0 + s, y0 + s)], closed=True, facecolor=train[1], edgecolor="none", zorder=2))
        fg = "white"
    elif test is None:
        ax.add_patch(Rectangle((x0, y0), s, s, facecolor=train[0], edgecolor="none", zorder=2))
        fg = "white"
    else:  # hatched in the training language, thick border in the tested language
        ax.add_patch(Rectangle((x0, y0), s, s, facecolor=c2, edgecolor="none", zorder=2))
        ax.add_patch(Rectangle((x0 + 0.05, y0 + 0.05), s - 0.1, s - 0.1, facecolor="none", edgecolor=train[0], hatch="////", linewidth=0, zorder=2))
        ax.add_patch(Rectangle((x0 + 0.03, y0 + 0.03), s - 0.06, s - 0.06, facecolor="none", edgecolor=test, linewidth=3.2, zorder=3))
        ax.text(x + 0.5, y + 0.5, label, ha="center", va="center", fontsize=8, color=text_color, zorder=4,
                bbox=dict(boxstyle="round,pad=0.25", facecolor=c2, edgecolor="none", alpha=0.95))
        return
    ax.text(x + 0.5, y + 0.5, label, ha="center", va="center", fontsize=8.5, color=fg, zorder=4)


fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.6))
fig.patch.set_facecolor("white")
for ax, (title, target_note, cells) in zip(axes, CASES):
    style_mpl_axes(ax, labelsize=9)
    ax.grid(False)
    for i in range(5):  # light guide lines between cells
        ax.axhline(i, color=c1, alpha=0.1, linestyle="dashdot", linewidth=0.8, zorder=1)
        ax.axvline(i, color=c1, alpha=0.1, linestyle="dashdot", linewidth=0.8, zorder=1)
    for split, pairs in cells.items():
        for propn, adj in pairs:
            draw_cell(ax, GROUPS.index(adj), 3 - GROUPS.index(propn), split)
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4)
    ax.set_aspect("equal")
    ax.set_xticks([i + 0.5 for i in range(4)], [f"Adj$_{g}$" for g in GROUPS])
    ax.set_yticks([3.5 - i for i in range(4)], [f"PropN$_{g}$" for g in GROUPS])
    ax.tick_params(length=0)
    ax.set_xlabel(target_note, color=text_color, fontsize=9, labelpad=8)
    add_mpl_strip(ax, title, fontsize=8.5)
    # add_mpl_strip's bar is sized for one line; heighten it a little for the two-line titles.
    ax.patches[-1].set_height(0.15)
    ax.texts[-1].set_position((0.5, 1.075))
    ax.texts[-1].set_linespacing(1.3)

handles = [
    Patch(facecolor=L0_COLOR, edgecolor=L0_COLOR, label="Trained in L0 (SVO)"),
    Patch(facecolor=L1_COLOR, edgecolor=L1_COLOR, label="Trained in L1"),
    Patch(facecolor=c2, edgecolor=c1, hatch="////", label="Hatch: training language"),
    Patch(facecolor=c2, edgecolor=text_color, linewidth=2.4, label="Border: tested language"),
]
fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.5, frameon=True, facecolor=c2, edgecolor=c1,
           bbox_to_anchor=(0.5, -0.02), handlelength=1.6)
fig.suptitle("Fact Recall Split Construction (100 facts per cell)", color=text_color, fontsize=12, y=0.97)
fig.subplots_adjust(wspace=0.32, bottom=0.2, top=0.82)

save_fig(fig, "fact_recall/fact_split_construction")
