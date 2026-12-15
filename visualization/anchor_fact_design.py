"""Anchor-fact design schematic: which language each fact appears in at train / test.

A non-parallel fact (q -> t) is trained in L0 only and tested in L1; its anchor
fact (q' -> t, same target) is trained in both languages and never tested, so t
is a known answer in L1. Styled like fact_split_construction.py, sized for one
column of a two-column paper (~3 in wide; font sizes are final print sizes).
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyBboxPatch

from theme import c1, c2, lang_color_map, rust, save_fig, strip_fill, text_color, use_plotnine_fonts

use_plotnine_fonts()

UNITS_PER_IN = 6.3 / 3.3  # data units per inch; figure size follows from XLIM / YLIM
TRAIN_COLOR = lang_color_map["sov"]  # teal
TEST_COLOR = rust
ARROW = r"$\,\rightarrow\,$"  # mathtext arrow (Helvetica lacks arrow glyphs)

# Font sizes (pt).
FS_HEADER, FS_ROW, FS_BOX, FS_BOX_SUB = 8, 7.5, 8.5, 7
plt.rcParams["hatch.linewidth"] = 0.5


def tint(color, alpha):
    """Opaque mix of `color` over the cream panel color."""
    r, g, b, _ = to_rgba(color)
    br, bg, bb, _ = to_rgba(c2)
    return (br + (r - br) * alpha, bg + (g - bg) * alpha, bb + (b - bb) * alpha)


STYLES = {
    "train": dict(facecolor=tint(TRAIN_COLOR, 0.22), edgecolor=TRAIN_COLOR, linewidth=0.9, linestyle="-"),
    "test": dict(facecolor=tint(TEST_COLOR, 0.18), edgecolor=TEST_COLOR, linewidth=0.9, linestyle="-"),
    "absent": dict(facecolor="white", edgecolor=c1, linewidth=0.7, linestyle=(0, (3, 2)), hatch="//////", alpha=0.5),
}

# Layout in data units (equal aspect; figure height follows from the limits).
XLIM, YLIM = (0, 5.75), (0.7, 2.95)
LABEL_GAP = 0.12  # space between the row labels and the first column of boxes
COLUMNS = ["L0 Train", "L1 Train", "L1 Test"]
COL_X = [2.075, 3.545, 5.015]  # column centers
BOX_W, BOX_H = 1.35, 0.64
ROWS = [  # (title, y, [(style, main text, sub text) per column]); absent cells are hatched, no text
    ("Non-Parallel", 2.1, [
        ("train", f"q{ARROW}t", None),
        ("absent", None, None),
        ("test", f"q{ARROW}?", "expect t"),
    ]),
    ("Anchor", 1.1, [
        ("train", f"q$'${ARROW}t", None),
        ("train", f"q$'${ARROW}t", None),
        ("absent", None, None),
    ]),
]


def box(ax, xc, yc, w, h, style):
    s = dict(STYLES[style])
    alpha = s.pop("alpha", 1.0)
    patch = FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08", **s)
    patch.set_edgecolor(to_rgba(s["edgecolor"], alpha))
    ax.add_patch(patch)


fig = plt.figure(figsize=((XLIM[1] - XLIM[0]) / UNITS_PER_IN, (YLIM[1] - YLIM[0]) / UNITS_PER_IN))
fig.patch.set_facecolor("white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(*XLIM)
ax.set_ylim(*YLIM)
ax.set_aspect("equal")
ax.axis("off")

# Column headers as gray bars, like the facet strips in the plots.
for x, label in zip(COL_X, COLUMNS):
    ax.add_patch(FancyBboxPatch((x - BOX_W / 2, 2.6), BOX_W, 0.32, boxstyle="square,pad=0",
                                facecolor=strip_fill, edgecolor=strip_fill))
    ax.text(x, 2.76, label, ha="center", va="center", fontsize=FS_HEADER, color=text_color)

# Row labels share one center line, placed just left of the first column.
labels = [ax.text(0, y, title, ha="center", va="center", fontsize=FS_ROW, color=text_color) for title, y, _ in ROWS]
fig.canvas.draw()
to_data = ax.transData.inverted()
label_w = max(np.ptp(to_data.transform(t.get_window_extent()), axis=0)[0] for t in labels)
label_x = COL_X[0] - BOX_W / 2 - LABEL_GAP - label_w / 2
for t in labels:
    t.set_x(label_x)
# Trim the empty space left of the labels.
left = label_x - label_w / 2 - 0.05
ax.set_xlim(left, XLIM[1])
fig.set_size_inches((XLIM[1] - left) / UNITS_PER_IN, (YLIM[1] - YLIM[0]) / UNITS_PER_IN)

for title, y, cells in ROWS:
    for x, (style, main, sub) in zip(COL_X, cells):
        box(ax, x, y, BOX_W, BOX_H, style)
        if main is None:
            continue
        if sub is None:
            ax.text(x, y, main, ha="center", va="center", fontsize=FS_BOX, color=text_color)
        else:
            ax.text(x, y + 0.11, main, ha="center", va="center", fontsize=FS_BOX, color=TEST_COLOR)
            ax.text(x, y - 0.17, sub, ha="center", va="center", fontsize=FS_BOX_SUB, color=TEST_COLOR)

save_fig(fig, "fact_recall/anchor_fact_design")
