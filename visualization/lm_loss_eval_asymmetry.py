"""L0 vs. L1 gains of the bilingual models, by token class, at given prop_shared values.

Delta = mono_nll - bi_nll per token class, for the bilingual SVO + L1 model evaluated
on L0 (vs. the SVO monolingual model) and on L1 (vs. the L1 monolingual model). Note
that the two deltas have different monolingual baselines. Classes: all eval tokens,
V[-] (no selectional restriction), V[+] (any restriction; V[subj], V[obj] and
V[subj+obj] pooled), N[-] (no feature), N[+] (has a feature). Same
no_first_no_first_singleton eval as lm_loss_by_prop_shared.py. Writes
figures/<grammar>/lm_loss/
    mean_eval_diff_L0_vs_L1_prop0.8_nofirst            (PROP)
    mean_eval_diff_L0_vs_L1_by_prop_shared_nofirst     one row per DUMBBELL_PROPS value
        (The PROP figure has its own x-range, fit to its data.)
    mean_eval_diff_L0_vs_L1_verb_by_sel_class_nofirst  V[-], V[subj], V[obj], V[subj+obj]
    mean_eval_diff_L0_vs_L1_noun_by_sel_class_nofirst  N[-], N[+]
        (One row per prop_shared value, 0 to 1.)
        In each panel, one row per L1: hollow point = gain on L0, filled = gain on L1, joined by a line.
    mean_eval_diff_L1_minus_L0_prop0.8_nofirst  (PROP only, as is the next one)
        Delta on L1 minus delta on L0, per pretraining seed (the same bilingual model is
        evaluated on both), then the mean over seeds with its 95% t-interval (3 seeds:
        mean +/- 2.48 SD).
    mean_eval_diff_L1_minus_L0_vs_baseline_gap_prop0.8_nofirst
        Check on the baselines. The difference splits exactly as
            delta_L1 - delta_L0 = (mono_L1 - mono_L0) - (bi_L1 - bi_L0),
        where mono_L0 is the SVO monolingual model (the same for every L1) and mono_L1
        the L1's own. x = the baseline gap mono_L1 - mono_L0 (how much harder the class
        is for the L1's monolingual model than for SVO's), y = delta_L1 - delta_L0, one
        point per L1, both with 95% t-intervals over seeds. If the asymmetries came from
        baseline difficulty (more room to improve), points would rise to the right.
"""
import pandas as pd
from mizani.breaks import breaks_extended
from plotnine import *
from scipy import stats

from data import lm_loss_per_seed_by_sel_class, lm_subset_losses
from plotnine._mpl.text import StripText

from theme import (c1, eval_diff_theme, lang_cats, lang_categorical, lang_colors, save_fig, save_plot,
                   use_plotnine_fonts)

# Helvetica for the figures saved via matplotlib (the dumbbells), like the plotnine ones.
use_plotnine_fonts()

PROP = 0.8
DUMBBELL_PROPS = [0.0, 0.1, 0.5, 0.8, 1.0]
classes = ["All tokens", "V[-]", "V[+]", "N[-]", "N[+]"]
verb_classes = ["All tokens", "V[-]", "V[subj]", "V[obj]", "V[subj+obj]"]
noun_classes = ["All tokens", "N[-]", "N[+]"]
# Panel titles.
class_labels = {"All tokens": "All tokens", "V[-]": "V: no restriction", "V[+]": "V: with restriction",
                "V[subj]": "V: subj restriction", "V[obj]": "V: obj restriction",
                "V[subj+obj]": "V: subj+obj restriction", "N[-]": "N: no feature", "N[+]": "N: with feature"}
rename = {"all": "All tokens", "N[-feat]": "N[-]", "N[+feat]": "N[+]"}
merge = {**rename, "V[subj]": "V[+]", "V[obj]": "V[+]", "V[subj+obj]": "V[+]"}
eval_labels = {"L0": "L0 (SVO)", "L1": "L1"}
keys = ["lang_1", "target", "sel_class", "seed"]


def class_deltas(class_map, keep):
    """Per-seed delta per class, after renaming / pooling classes with `class_map`.
    `delta` is the mean over a class's tokens, so pooled classes (V[+]) are weighted by
    token count n within each seed."""
    df = lm_loss_per_seed_by_sel_class()
    df = df.assign(sel_class=df["sel_class"].replace(class_map), contrib=df["n"] * df["delta"])
    df = df[df["sel_class"].isin(keep)].groupby(["prop_shared"] + keys, as_index=False)[["n", "contrib"]].sum()
    df["delta"] = df["contrib"] / df["n"]
    return df


all_props = class_deltas(merge, classes)
fine_props = class_deltas(rename, verb_classes + noun_classes)

# Eval tokens per class. The eval sets are parallel, so this is the same for every L1,
# prop_shared, seed and eval language.
_n = pd.concat([all_props, fine_props]).groupby("sel_class")["n"]
assert (_n.nunique() == 1).all(), "token counts differ across runs"
n_tokens = _n.first().to_dict()


def label(frame, panel_classes=classes):
    frame["lang"] = lang_categorical(frame["lang_1"])
    frame["panel"] = pd.Categorical(frame["sel_class"].map(class_labels),
                                    categories=[class_labels[c] for c in panel_classes])
    return frame


def mean_ci(x):
    """Mean and 95% t-interval half-width over seeds."""
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std() / len(x) ** 0.5


def x_range(deltas, props):
    """x-range covering every class mean +/- 1 SD at these prop_shared values (and 0), padded."""
    g = deltas[deltas["prop_shared"].isin(props)].groupby(["prop_shared", "lang_1", "target", "sel_class"])["delta"]
    means, sds = g.mean(), g.std()
    lo, hi = min((means - sds).min(), 0), max((means + sds).max(), 0)
    pad = 0.03 * (hi - lo)
    return lo - pad, hi + pad


def asymmetry(prop, deltas=all_props, panel_classes=classes):
    """Paired L1 - L0 differences at one prop_shared, and the dumbbell points / segments."""
    df = deltas[(deltas["prop_shared"] == prop) & deltas["sel_class"].isin(panel_classes)]
    label_ = lambda frame: label(frame, panel_classes)

    # ---- Paired difference: delta on L1 - delta on L0 within each seed ----
    wide = df.pivot_table(index=["lang_1", "sel_class", "seed"], columns="target", values="delta").reset_index()
    wide["diff"] = wide["L1"] - wide["L0"]
    diff = label_(wide.groupby(["lang_1", "sel_class"], as_index=False)
                 .agg(diff=("diff", "mean"), diff_sd=("diff", "std"), n_seeds=("diff", "count")))
    half = stats.t.ppf(0.975, diff["n_seeds"] - 1) * diff["diff_sd"] / diff["n_seeds"] ** 0.5
    diff["ci_lo"] = diff["diff"] - half
    diff["ci_hi"] = diff["diff"] + half

    # ---- Dumbbell: seed mean of each eval language's delta, joined per L1 ----
    means = df.groupby(["lang_1", "target", "sel_class"], as_index=False)["delta"].mean()
    sds = df.groupby(["lang_1", "target", "sel_class"], as_index=False)["delta"].std().rename(columns={"delta": "delta_sd"})
    points = label_(means.merge(sds, on=["lang_1", "target", "sel_class"]))
    points["sd_lo"] = points["delta"] - points["delta_sd"]
    points["sd_hi"] = points["delta"] + points["delta_sd"]
    points["eval"] = pd.Categorical(points["target"].map(eval_labels), categories=list(eval_labels.values()))
    # SVO at the top, as in the legends of the other figures.
    points["lang_y"] = pd.Categorical(points["lang"].astype(str), categories=lang_cats[::-1])
    segments = label_(means.pivot_table(index=["lang_1", "sel_class"], columns="target", values="delta").reset_index())
    segments["lang_y"] = pd.Categorical(segments["lang"].astype(str), categories=lang_cats[::-1])
    points["prop_shared"] = prop
    segments["prop_shared"] = prop
    return diff, points, segments


# Vertical offset of the L0 (up) and L1 (down) points from their row, in row units.
ROW_OFFSET = 0.15


def inner_breaks(limits):
    """Default breaks, minus any within 8% of a panel edge (their labels would run into
    the neighboring panel's)."""
    margin = 0.08 * (limits[1] - limits[0])
    return [b for b in breaks_extended(n=5)(limits) if limits[0] + margin <= b <= limits[1] - margin]


def dumbbell_plot(points, segments, title, x_limits, panel_classes=classes, by_prop=False, figure_size=(13, 4.0)):
    """Dumbbell figure; with by_prop, one row per prop_shared (points["prop_label"]).
    Column titles get the class's eval token count n underneath."""
    with_n = {class_labels[c]: f"{class_labels[c]}\nn = {n_tokens[c]:,}" for c in panel_classes}
    points, segments = points.copy(), segments.copy()
    for frame in (points, segments):
        frame["panel"] = pd.Categorical(frame["panel"].astype(str).map(with_n), categories=list(with_n.values()))
    # Numeric rows (SVO at the top), with the L0 point just above its row's line and the
    # L1 point just below, so the two don't sit on top of each other when they're close.
    offset = {"L0": ROW_OFFSET, "L1": -ROW_OFFSET}
    row = lambda frame: frame["lang_y"].cat.codes.astype(float) + 1
    points["y"] = row(points) + points["target"].map(offset)
    segments["y0"] = row(segments) + offset["L0"]
    segments["y1"] = row(segments) + offset["L1"]
    l0, l1 = points[points["target"] == "L0"], points[points["target"] == "L1"]
    return (
        ggplot()
        + geom_vline(xintercept=0, color=c1, size=0.5)
        + geom_segment(segments, aes(x="L0", xend="L1", y="y0", yend="y1", color="lang"), size=1.6, alpha=0.6)
        # +/- 1 SD over seeds: faint whiskers through each point.
        + geom_segment(points, aes(x="sd_lo", xend="sd_hi", y="y", yend="y", color="lang"), size=0.9, alpha=0.55)
        # Hollow = gain on L0, filled = gain on L1.
        + geom_point(l0, aes(x="delta", y="y", color="lang"), fill="white", size=2.8, stroke=1.1)
        + geom_point(l1, aes(x="delta", y="y", color="lang", fill="lang"), size=2.8, stroke=1.1, show_legend=False)
        # Invisible layer that only supplies the hollow / filled legend.
        + geom_point(points, aes(x="delta", y="y", alpha="eval"), size=0, color="none")
        + scale_y_continuous(breaks=list(range(1, len(lang_cats) + 1)), labels=lang_cats[::-1],
                             limits=(0.5, len(lang_cats) + 0.5), expand=(0, 0))
        + (facet_grid("prop_label ~ panel") if by_prop else facet_wrap("~panel", nrow=1))
        + scale_x_continuous(limits=x_limits, breaks=inner_breaks)
        + scale_color_manual(values=lang_colors, guide=None)
        + scale_fill_manual(values=lang_colors, guide=None)
        + scale_alpha_manual(values=[1, 1], name="Eval lang")
        + guides(alpha=guide_legend(override_aes={"size": 2.8, "shape": "o", "fill": ["white", c1], "color": c1, "stroke": 1.1}))
        + labs(x="$\\Delta$ Mean Cross Entropy Loss (Monolingual - Bilingual)", y="",
               title=title)
        + eval_diff_theme()
        + theme(
            figure_size=figure_size,
            strip_text=element_text(color="black", size=13.5, margin={"t": 7, "b": 7, "l": 7, "r": 7, "units": "pt"}),
            axis_text_y=element_text(size=10),
            axis_text_x=element_text(size=10),
            # 11 pt (Fig. 6) scaled by the width ratio 13 / 10, so both print at the same size.
            axis_title_x=element_text(size=14),
            panel_grid_major_y=element_blank(),
            plot_title=element_text(size=18, ha="center"),
            legend_position="right",
            legend_box_spacing=0.005,
            legend_title=element_text(size=13, ha="center"),
            legend_text=element_text(size=12),
            plot_margin_left=0.01,
        )
    )

def save_dumbbell(plot, name):
    """Save with the "All tokens" column header a slightly darker gray than the others,
    marking it as the reference column, and the "n = ..." line of each column header
    in a smaller font than the class name."""
    fig = plot.draw()
    fig.canvas.draw()  # lay out the strips so their extents are final
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    for t in fig.findobj(StripText):
        text = t.get_text()
        if text.startswith("All tokens"):
            t.patch.set_facecolor("#C8C8C8")
            t.patch.set_edgecolor("#C8C8C8")
        if "\nn = " not in text:
            continue
        # A text object has one font size, so hide the two-line title (it still sizes the
        # box) and draw its lines separately, top and bottom aligned with it.
        title, n_line = text.split("\n")
        (x0, y0), (x1, y1) = to_fig.transform(t.get_window_extent(renderer).get_points())
        t.set_color("none")
        size = t.get_fontsize()
        fig.text((x0 + x1) / 2, y1, title, ha="center", va="top", fontsize=size, color="black", zorder=10)
        fig.text((x0 + x1) / 2, y0, n_line, ha="center", va="bottom", fontsize=size * 0.8, color="black", zorder=10)
    save_fig(fig, name)


def by_prop_frames(props, deltas=all_props, panel_classes=classes):
    """Dumbbell points / segments for several prop_shared values, labeled by row."""
    results = [asymmetry(p, deltas, panel_classes) for p in props]
    prop_labels = [f"{p:.1f} Shared" for p in props]
    frames = []
    for i in (1, 2):
        frame = pd.concat([r[i] for r in results], ignore_index=True)
        frame["prop_label"] = pd.Categorical(frame["prop_shared"].map(lambda p: f"{p:.1f} Shared"), categories=prop_labels)
        frames.append(frame)
    return frames


# V / N overview: PROP alone, and DUMBBELL_PROPS as rows.
x_limits = x_range(all_props, DUMBBELL_PROPS)
diff, points, segments = asymmetry(PROP)
# The single-prop_shared figure gets its own x-range, fit to its data.
save_dumbbell(dumbbell_plot(points, segments, f"Gain on L0 vs. L1, {PROP:g} Shared Vocabulary", x_range(all_props, [PROP])),
              f"lm_loss/mean_eval_diff_L0_vs_L1_prop{PROP:g}_nofirst")
all_points, all_segments = by_prop_frames(DUMBBELL_PROPS)
save_dumbbell(dumbbell_plot(all_points, all_segments, "Gain on L0 vs. L1 by Proportion Shared Vocabulary", x_limits,
                            by_prop=True, figure_size=(13, 3.0 * len(DUMBBELL_PROPS) + 0.7)),
              "lm_loss/mean_eval_diff_L0_vs_L1_by_prop_shared_nofirst")

# Verb and noun classes, every prop_shared value as a row.
ALL_PROPS = sorted(fine_props["prop_shared"].unique())
for pos, pos_classes, pos_name in [("verb", verb_classes, "Verb Classes"), ("noun", noun_classes, "Noun Classes")]:
    pos_points, pos_segments = by_prop_frames(ALL_PROPS, fine_props, pos_classes)
    save_dumbbell(
        dumbbell_plot(pos_points, pos_segments, f"Gain on L0 vs. L1 by Proportion Shared Vocabulary: {pos_name}",
                      x_range(fine_props[fine_props["sel_class"].isin(pos_classes)], ALL_PROPS), pos_classes,
                      by_prop=True, figure_size=(2.6 * len(pos_classes) + 1.8, 2.6 * len(ALL_PROPS) + 0.7)),
        f"lm_loss/mean_eval_diff_L0_vs_L1_{pos}_by_sel_class_nofirst")

diff_plot = (
    ggplot(diff, aes(x="lang", y="diff", fill="lang"))
    + geom_hline(yintercept=0, color=c1, size=0.5)
    + geom_col(width=0.9, color=c1, size=0.2)
    + geom_errorbar(aes(ymin="ci_lo", ymax="ci_hi"), width=0.4, size=0.4, color=c1)
    + facet_wrap("~panel", nrow=1)
    + scale_fill_manual(values=lang_colors)
    + labs(x="", y="", fill="L1",
           title=f"$\\Delta$ on L1 $-$ $\\Delta$ on L0, {PROP:g} Shared Vocabulary  (> 0: larger gain on L1)")
    + eval_diff_theme()
    + theme(
        figure_size=(12, 3.2),
        strip_text=element_text(color="black", size=13.5, margin={"t": 7, "b": 7, "l": 7, "r": 7, "units": "pt"}),
        axis_title_x=element_blank(),
        axis_text_x=element_blank(),
        axis_ticks_major_x=element_blank(),
        panel_grid_major_x=element_blank(),
        axis_text_y=element_text(size=10),
        plot_title=element_text(size=12, ha="center"),
        plot_margin_left=0.01,
    )
)
save_plot(diff_plot, f"lm_loss/mean_eval_diff_L1_minus_L0_prop{PROP:g}_nofirst")


# ---- Baseline check: asymmetry vs. the monolingual baselines' gap ----
losses = lm_subset_losses()
losses = losses[(losses["prop_shared"] == PROP) & ((losses["subset"] == "all") | losses["subset"].str.startswith("sel_class="))]
losses = losses.assign(sel_class=losses["subset"].str.removeprefix("sel_class=").replace(merge))
losses = losses[losses["sel_class"].isin(classes)]
# Token-weighted mean NLL per class, pooling V[+] within each seed.
losses = losses.assign(bi=losses["n"] * losses["bi_nll"], mono=losses["n"] * losses["mono_nll"])
losses = losses.groupby(keys, as_index=False)[["n", "bi", "mono"]].sum()
losses["bi"] /= losses["n"]
losses["mono"] /= losses["n"]
nll = losses.pivot_table(index=["lang_1", "sel_class", "seed"], columns="target", values=["bi", "mono"])
nll.columns = [f"{m}_{t}" for m, t in nll.columns]
nll = nll.reset_index()
nll["base_gap"] = nll["mono_L1"] - nll["mono_L0"]
nll["asym"] = nll["base_gap"] - (nll["bi_L1"] - nll["bi_L0"])

rows = []
for (lang_1, sel_class), g in nll.groupby(["lang_1", "sel_class"]):
    (x, x_half), (y, y_half) = mean_ci(g["base_gap"]), mean_ci(g["asym"])
    rows.append({"lang_1": lang_1, "sel_class": sel_class, "x": x, "x_lo": x - x_half, "x_hi": x + x_half,
                 "y": y, "y_lo": y - y_half, "y_hi": y + y_half})
check = label(pd.DataFrame(rows))

baseline_plot = (
    ggplot(check, aes(x="x", y="y", color="lang"))
    + geom_hline(yintercept=0, color=c1, size=0.5)
    + geom_vline(xintercept=0, color=c1, size=0.3, linetype="dashed")
    + geom_segment(aes(x="x_lo", xend="x_hi", y="y", yend="y"), size=0.5)
    + geom_segment(aes(x="x", xend="x", y="y_lo", yend="y_hi"), size=0.5)
    + geom_point(size=2.4)
    + facet_wrap("~panel", nrow=1, scales="free_x")
    + scale_color_manual(values=lang_colors)
    + labs(
        x="Baseline gap: mono L1 NLL $-$ mono L0 (SVO) NLL  (> 0: class harder for the L1's monolingual model)",
        y="$\\Delta$ on L1 $-$ $\\Delta$ on L0",
        color="L1",
        title=f"Eval-language asymmetry vs. monolingual baseline gap, {PROP:g} Shared Vocabulary",
    )
    + eval_diff_theme()
    + theme(
        figure_size=(13, 3.4),
        strip_text=element_text(color="black", size=13.5, margin={"t": 7, "b": 7, "l": 7, "r": 7, "units": "pt"}),
        axis_text=element_text(size=8),
        axis_text_x=element_text(size=10),
        axis_title_x=element_text(size=12),
        axis_title_y=element_text(size=10),
        plot_title=element_text(size=12, ha="center"),
        panel_spacing_x=0.02,
    )
)
save_plot(baseline_plot, f"lm_loss/mean_eval_diff_L1_minus_L0_vs_baseline_gap_prop{PROP:g}_nofirst")
