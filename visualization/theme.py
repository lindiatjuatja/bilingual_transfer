"""Shared colors, labels, and plot styling for the paper figures.

Every plot script in this directory imports from here so the figures stay
visually consistent. Figures are written to figures/<grammar_name>/<category>/<name>.<format>;
the grammar is GRAMMAR_NAME (env var, default "base") and the format FIG_FORMAT ("pdf",
the default, or "svg"), e.g.
    GRAMMAR_NAME=base FIG_FORMAT=svg uv run python visualization/lm_loss_by_prop_shared.py
"""

import logging
import os
from pathlib import Path

import matplotlib

# Scripts only write files; Agg also avoids the macOS backend doubling the DPI on retina displays.
matplotlib.use("Agg")
# Embed fonts in PDFs as TrueType (Type 42) rather than Type 3, as publishers require.
matplotlib.rcParams["pdf.fonttype"] = 42
# fontTools warns about harmless quirks of the macOS system fonts while embedding them.
logging.getLogger("fontTools").setLevel(logging.ERROR)

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from plotnine import element_blank, element_line, element_rect, element_text, theme, theme_gray
from plotnine._mpl.text import StripText

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRAMMAR_NAME = os.environ.get("GRAMMAR_NAME", "base")
FIG_DIR = PROJECT_ROOT / "figures" / GRAMMAR_NAME
FIG_FORMAT = os.environ.get("FIG_FORMAT", "pdf")
assert FIG_FORMAT in ("pdf", "svg"), f"FIG_FORMAT must be pdf or svg, got {FIG_FORMAT!r}"

# ---------------------------------------------------------------------------
# Base colors
# ---------------------------------------------------------------------------

c1, c2 = "#5B4F41", "#FCF9F4"  # brown lines/border, cream panel background
strip_fill = "#E3E3E3"  # light gray facet strips (black text)
text_color = "black"

# ---------------------------------------------------------------------------
# Languages: order, display labels, colors
# ---------------------------------------------------------------------------


# Display labels: V/S/O uppercase, and any modifier after "_" as a subscript
# (also capitalized), e.g. sov_postp -> "SOV$_{Postp}$", vos_AdjN -> "VOS$_{AdjN}$".
def format_lang(code):
    base, _, suffix = code.partition("_")
    label = base.upper()
    if suffix:
        label += "$_{" + suffix[0].upper() + suffix[1:] + "}$"
    return label


lang_order = ["svo", "vso", "vso_NAdj", "vos", "vos_AdjN", "ovs", "sov", "sov_postp"]
lang_labels = {code: format_lang(code) for code in lang_order}
lang_cats = [lang_labels[code] for code in lang_order]

# One base hue per group (OVS / {SOV, SOV_Postp} / SVO / {VOS, VOS_AdjN} / {VSO, VSO_NAdj}),
# with the two members of a group as darker/lighter shades of that hue.
lang_color_map = {
    "ovs": "#1B2A4A",        # dark navy
    "sov": "#2A91A2",        # teal (dark)
    "sov_postp": "#7EC8D1",  # teal (light)
    "svo": "#7D4068",        # plum
    "vos": "#5B7F3F",        # olive (dark)
    "vos_AdjN": "#A8C686",   # olive (light)
    "vso": "#C1541A",        # orange (dark)
    "vso_NAdj": "#F0A868",   # orange (light)
}
lang_colors = [lang_color_map[code] for code in lang_order]


def lang_categorical(codes, ordered=False):
    # Unordered categorical (just to fix legend order) -- an *ordered* categorical
    # would make plotnine switch to a viridis color scale instead of the default hues.
    return pd.Categorical(pd.Series(codes).map(lang_labels).to_numpy(), categories=lang_cats, ordered=ordered)


# Column order used by the priming / layer-wise facet grids (SVO last).
prime_lang_order = ["vso", "vso_NAdj", "vos", "vos_AdjN", "sov", "sov_postp", "ovs", "svo"]
prime_lang_labels = {code: format_lang(code) for code in prime_lang_order}
lang_label_cats = [prime_lang_labels[code] for code in prime_lang_order]

prime_row_order = ["active_passive", "adj_relclause"]
prime_row_labels = {
    "active_passive": "Active / Passive",
    "adj_relclause": "Adj / Rel. Clause",
}
prime_label_cats = [prime_row_labels[code] for code in prime_row_order]

# Two-series colors (direction / structure) reuse the language palette.
navy = lang_color_map["ovs"]
rust = lang_color_map["vso"]
red = "#A83232"

comparison_labels = {"L1": "Comparison target: L1", "L0": "Comparison target: L0 (SVO)"}

# ---------------------------------------------------------------------------
# plotnine theme
# ---------------------------------------------------------------------------


def bling_theme(**overrides):
    """theme_gray() plus the shared cream/brown styling; `overrides` are passed to theme()."""
    return (
        theme_gray()
        + theme(
            text=element_text(color=text_color),
            panel_background=element_rect(fill=c2),
            panel_grid_major=element_line(color=c1, linetype="dashdot", alpha=0.1),
            panel_grid_minor=element_blank(),
            panel_border=element_rect(color=c1, fill=None),
            strip_text=element_text(color=text_color),
            strip_background=element_rect(fill=strip_fill, color=strip_fill),
            legend_key=element_rect(fill=c2, color=c2),
        )
        + theme(**overrides)
    )


# Shared theme for the 10 x 3.5 two-panel "mean eval diff by prop shared" figures.
def eval_diff_theme():
    return bling_theme(
        figure_size=(10, 3.5),
        axis_text=element_text(size=8),
        axis_text_y=element_text(margin={"r": 2, "units": "pt"}),
        axis_title_y=element_text(linespacing=1.8, ha="center", margin={"r": 2, "units": "pt"}),
        plot_margin_left=0.045,
    )


# ---------------------------------------------------------------------------
# matplotlib post-processing helpers
# ---------------------------------------------------------------------------


def luminance(hex_color):
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    return 0.299 * r + 0.587 * g + 0.114 * b


def color_lang_strips(fig, position):
    """Color each facet strip at `position` ("top" or "right") by its language's color,
    with black/white strip text for contrast against the background."""
    strip_colors = {prime_lang_labels[code]: lang_color_map[code] for code in prime_lang_order}
    for t in fig.findobj(StripText):
        if t.draw_info.position == position:
            color = strip_colors.get(t.get_text())
            if color is not None:
                t.patch.set_facecolor(color)
                t.patch.set_edgecolor(color)
                t.set_color("black" if luminance(color) > 140 else "white")


def add_spanning_col_headers(fig, sep="|", gap=4):
    """Group facet columns under shared headers.

    Column strip labels of the form "<header><sep><label>" are relabeled to just
    <label>, and a plain-text <header> is centered above each run of columns
    sharing that header. Call after fig.canvas.draw(); save with bbox_inches="tight"
    (save_fig) so the new headers aren't cropped.
    """
    renderer = fig.canvas.get_renderer()
    groups = {}
    for t in fig.findobj(StripText):
        if t.draw_info.position != "top" or sep not in t.get_text():
            continue
        header, label = t.get_text().split(sep, 1)
        t.set_text(label)
        groups.setdefault(header, []).append(t)

    fig.canvas.draw()
    to_fig = fig.transFigure.inverted()
    gap_fig = gap / 72 * fig.dpi / fig.bbox.height
    for header, strips in groups.items():
        boxes = [s.patch.get_window_extent(renderer).transformed(to_fig) for s in strips]
        # Only the top row's strips matter; they all share the highest y.
        top = max(b.y1 for b in boxes)
        boxes = [b for b in boxes if abs(b.y1 - top) < 1e-6]
        x0, x1 = min(b.x0 for b in boxes), max(b.x1 for b in boxes)
        fig.text(
            (x0 + x1) / 2, top + gap_fig, header, ha="center", va="bottom",
            color=text_color, fontsize=strips[0].get_fontsize() * 1.25,
        )


def line_handle(color, label, **kwargs):
    return Line2D([0], [0], color=color, label=label, **kwargs)


def inset_legend(ax, handles, loc="upper left", fontsize=10, handlelength=1.6):
    """Hand-built legend inset into a panel, styled to match the panels."""
    return ax.legend(
        handles=handles,
        loc=loc,
        fontsize=fontsize,
        frameon=True,
        framealpha=0.9,
        facecolor=c2,
        edgecolor=c1,
        handlelength=handlelength,
    )


# Styling for raw-matplotlib panels, mimicking the plotnine theme above.
def style_mpl_axes(ax, labelsize=8):
    ax.set_facecolor(c2)
    ax.grid(True, linestyle="dashdot", color=c1, alpha=0.1, zorder=0)
    for spine in ax.spines.values():
        spine.set_edgecolor(c1)
    ax.tick_params(colors=text_color, labelsize=labelsize)


def add_mpl_strip(ax, label, fontsize=10):
    """Facet strip like plotnine's strip_background/strip_text (light gray bar, black centered text)."""
    ax.add_patch(
        plt.Rectangle((0, 1.0), 1, 0.14, transform=ax.transAxes, facecolor=strip_fill, edgecolor=strip_fill, clip_on=False, zorder=5)
    )
    ax.text(
        0.5, 1.07, label, transform=ax.transAxes, ha="center", va="center",
        color=text_color, fontsize=fontsize, zorder=6,
    )


def add_mpl_colorbar(fig, mappable, rect=(0.92, 0.15, 0.015, 0.6)):
    cbar = fig.colorbar(mappable, cax=fig.add_axes(list(rect)))
    cbar.outline.set_edgecolor(c1)
    cbar.ax.tick_params(colors=text_color)
    return cbar


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------


def fig_path(name):
    """figures/<GRAMMAR_NAME>/<name> (name may include a category subdir, e.g. "probing/...")."""
    path = FIG_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_plot(plot, name):
    """Save a plotnine ggplot as a FIG_FORMAT file at fig_path(name)."""
    plot.save(f"{fig_path(name)}.{FIG_FORMAT}", verbose=False)


def use_plotnine_fonts():
    """Make figures saved via plot.draw() + save_fig use the same font (Helvetica)
    as those saved via save_plot.

    plot.save applies the theme's font rcParams only while saving; draw() followed by
    fig.savefig doesn't, so text falls back to matplotlib's default (DejaVu Sans).
    Call once at the top of a script, before drawing.
    """
    from plotnine import theme_gray

    plt.rcParams.update({k: v for k, v in theme_gray().rcParams.items() if k.startswith("font.")})


def save_fig(fig, name):
    """Save a matplotlib figure as a FIG_FORMAT file at fig_path(name)."""
    fig.savefig(f"{fig_path(name)}.{FIG_FORMAT}", bbox_inches="tight")
