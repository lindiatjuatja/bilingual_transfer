"""Structural priming effect (bits) split by both primed structure and direction
(into L0 vs. into L1), per L1 and prime type.

One row per (prime type, structure), lines colored by direction. Ribbons are
+/- 1 SD across the 3 pretraining seeds (data.priming_seed_summary).

Writes figures/<grammar>/priming_effects/priming_effects_by_structure_and_direction_rows_structure.
"""

import numpy as np
import pandas as pd
from plotnine import *
from plotnine._mpl.text import StripText

from data import priming_seed_summary
from theme import (
    bling_theme,
    c1,
    color_lang_strips,
    inset_legend,
    lang_label_cats,
    line_handle,
    navy,
    prime_lang_labels,
    prime_row_order,
    red,
    rust,
    save_fig,
    use_plotnine_fonts,
)

# Helvetica, like the figures saved through plotnine (this one is saved via matplotlib).
use_plotnine_fonts()

directions = ("L0", "L1")
structure_display = {"active": "Active", "passive": "Passive", "adj": "Adj", "relclause": "Rel. Clause"}
direction_display = {"L0": "Into L0 (SVO)", "L1": "Into L1 (Partner)"}

# Long format: one row per (prime, lang, prop_shared, structure, direction), in bits.
long = priming_seed_summary(by=["structure", "direction"])
long["lang_label"] = pd.Categorical(long["lang_1"].map(prime_lang_labels), categories=lang_label_cats, ordered=False)
long["structure"] = long["structure"].map(structure_display)
long["direction"] = long["direction"].str.replace("into_", "", regex=False).map(direction_display)

# Structure colors match priming_effects_by_structure.py (first = navy, second = red);
# direction colors match priming_effects_by_direction.py (L0 = navy, L1 = rust).
structure_colors = {"Active": navy, "Adj": navy, "Passive": red, "Rel. Clause": red}
direction_colors = {direction_display["L0"]: navy, direction_display["L1"]: rust}

# Structure pairs per prime type, in (first, second) order.
prime_structs = {
    "active_passive": ("Active", "Passive"),
    "adj_relclause": ("Adj", "Rel. Clause"),
}

theme_kwargs = dict(
    axis_text=element_text(size=7),
    axis_text_y=element_text(size=10),
    axis_title_x=element_text(size=17),
    axis_title_y=element_text(size=17),
    strip_text=element_text(color="black", size=13),
    strip_text_y=element_text(color="black", size=12),
    legend_position="none",
)


def make_figure(row_key, row_values, color_key, colors, legend_order, name, primes=prime_row_order, show_headers=True):
    """row_key/row_values: the column (besides prime) that splits rows, and a function
    giving its level order for a prime. color_key: the column mapped to color.
    primes: which prime types to include (each gets a block of rows).
    show_headers: whether to draw the prime-type title above each block."""
    data = long[long["prime"].isin(primes)].copy()
    row_cats = [
        f"{prime_short_label(p)}\n{v}" for p in primes for v in row_values(p)
    ]
    data["row_label"] = pd.Categorical(
        data["prime"].map(prime_short_label) + "\n" + data[row_key], categories=row_cats, ordered=False
    )
    data["color_label"] = data[color_key]

    # Gray line: mean of the two colored lines in each panel.
    grand_mean = data.groupby(["row_label", "lang_label", "prop_shared"], observed=True, as_index=False)["value"].mean()

    plot = (
        ggplot(data, aes(x="prop_shared", y="value"))
        + geom_hline(yintercept=0, linetype="dashed", color=c1, size=0.5, alpha=0.6)
        + geom_line(data=grand_mean, mapping=aes(x="prop_shared", y="value"), color="gray", size=0.6, alpha=0.7)
        + geom_ribbon(aes(ymin="sd_lo", ymax="sd_hi", fill="color_label", color="color_label"), alpha=0.4, size=0.3)
        + geom_line(aes(color="color_label"), size=0.8)
        + geom_point(aes(color="color_label"), size=1.5)
        # Row strips show only the direction/structure; the prime type goes in a
        # header above each block of rows (added below).
        + facet_grid("row_label ~ lang_label", scales="free_y", labeller=labeller(rows=lambda s: s.split("\n", 1)[1]))
        + scale_color_manual(values=colors)
        + scale_fill_manual(values=colors)
        + scale_x_continuous(breaks=[0, 0.5, 1.0])
        + labs(x="Proportion Shared Vocabulary", y="Priming Effect (bits)")
        + bling_theme(figure_size=(16, 11 * len(primes) / len(prime_row_order)), **theme_kwargs)
    )

    fig = plot.draw()
    fig.canvas.draw()
    color_lang_strips(fig, "top")

    # Freeze plotnine's layout (it would otherwise reapply its own panel positions
    # at save time), then re-lay out the rows by hand.
    fig.set_layout_engine("none")

    # Axes are row-major (8 columns). Re-lay out the rows so there's an extra gap
    # between prime-type blocks, keeping the grid's overall top and bottom fixed.
    n_cols = len(lang_label_cats)
    block_sizes = [len(row_values(p)) for p in primes]
    n_rows = sum(block_sizes)
    panels = fig.axes[: n_rows * n_cols]
    pos = [ax.get_position() for ax in panels]
    top, bottom = pos[0].y1, pos[-1].y0
    row_space = pos[0].y0 - pos[n_cols].y1 if n_rows > 1 else 0
    block_gap = BLOCK_GAP_IN / fig.get_figheight()
    header_space = HEADER_SPACE_IN / fig.get_figheight()  # room for each lower block's header
    n_gaps = len(primes) - 1
    height = (top - bottom - (n_rows - 1) * row_space - n_gaps * (block_gap + header_space)) / n_rows

    y1 = top
    row_idx = 0
    block_tops = []
    for b, size in enumerate(block_sizes):
        if b > 0:
            y1 -= block_gap + header_space
        block_tops.append(y1)
        for _ in range(size):
            for col in range(n_cols):
                ax = panels[row_idx * n_cols + col]
                p0 = ax.get_position()
                ax.set_position([p0.x0, y1 - height, p0.width, height])
            y1 -= height + row_space
            row_idx += 1

    strip_height = equalize_top_strips(fig)

    # Block headers, centered over the panel columns. The first block's header sits
    # above the language strips; later ones sit in the gap above their block.
    x_mid = (pos[0].x0 + pos[n_cols - 1].x1) / 2
    for b, (p, y) in enumerate(zip(primes, block_tops)):
        if not show_headers:
            break
        y_text = y + (strip_height if b == 0 else 0) + 0.3 * header_space
        fig.text(x_mid, y_text, prime_block_titles[p], ha="center", va="bottom", fontsize=15, color="black")

    # Legend in the leftmost panel of the first row of each block.
    row_idx = 0
    for p, size in zip(primes, block_sizes):
        handles = [
            line_handle(colors[label], label, marker="o", markersize=4) for label in legend_order(p)
        ]
        inset_legend(panels[row_idx * n_cols], handles, fontsize=9)
        row_idx += size

    save_fig(fig, f"priming_effects/{name}")


def equalize_top_strips(fig):
    """Give every top facet strip the height of the tallest one.

    plotnine sizes each strip to its own label (so subscripted labels like VSO_NAdj
    come out taller) and normally evens them out in its layout engine, which we turn
    off to re-lay out the rows. Each strip patch scales its height by `expand`, so set
    that to tallest / own height. Returns the strip height as a fraction of figure height.
    """
    renderer = fig.canvas.get_renderer()
    strips = [t for t in fig.findobj(StripText) if t.draw_info.position == "top"]
    for t in strips:
        t.patch.expand = 1
    heights = [t.patch.get_window_extent(renderer).height for t in strips]
    h = max(heights)
    for t, height in zip(strips, heights):
        t.patch.expand = h / height
    return h / fig.bbox.height


BLOCK_GAP_IN = 0.25  # extra vertical space (inches) between prime-type blocks
HEADER_SPACE_IN = 0.45  # space (inches) reserved for each block header

prime_block_titles = {"active_passive": "Active – Passive", "adj_relclause": "Adjective – Relative Clause"}


def prime_short_label(p):
    return {"active_passive": "Act / Pass", "adj_relclause": "Adj / RC"}[p]


# Rows = prime type x structure, colored by direction.
make_figure(
    row_key="structure",
    row_values=lambda p: list(prime_structs[p]),
    color_key="direction",
    colors=direction_colors,
    legend_order=lambda p: [direction_display[d] for d in directions],
    name="priming_effects_by_structure_and_direction_rows_structure",
)
