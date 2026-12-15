"""Cross-lingual fact recall accuracy vs. anchor-query frequency ratio, pooled over
both transfer directions (L0 -> L1 and L1 -> L0).

Query and anchor tokens both shared; prop_shared > 0; pooled over L1, seeds, and
swap_fact_splits. Within each condition (column = target sharing x whether the target
POS differs between L0 and L1), eval rows from both directions are pooled and then
binned into sextiles of log10(anchor count / query count), so each bin's accuracy is
the count-weighted average over directions. 95% Wilson binomial CIs.

Writes figures/<grammar>/fact_recall/fact_eval_acc_vs_anchor_query_freq_ratio_pooled.
"""

import numpy as np
import pandas as pd
from plotnine import *

from data import fact_anchor_query_freq
from theme import bling_theme, c1, lang_color_map, navy, rust, save_fig, use_plotnine_fonts

use_plotnine_fonts()

N_BINS = 6
Z = 1.96

df = fact_anchor_query_freq()
df = df[df["query_shared"] & df["anchor_shared"] & (df["prop_shared"] > 0)].copy()
df["log_ratio"] = np.log10(df["anchor_freq"] / df["query_freq"])

conditions = {
    # (target_shared, pos_differs): column label
    (False, False): "Unshared Target, Same POS",
    (False, True): "Unshared Target, POS Differs",
    (True, True): "Shared Target, POS Differs",
}
condition_colors = {
    "Unshared Target, Same POS": navy,
    "Unshared Target, POS Differs": rust,
    "Shared Target, POS Differs": lang_color_map["sov"],
}

df["condition"] = [conditions.get(k) for k in zip(df["target_shared"], df["pos_differs"])]
df = df[df["condition"].notna()]


def wilson(k, n, z=Z):
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half


bins, panels = [], []
for cond, g in df.groupby("condition"):
    g = g.assign(bin=pd.qcut(g["log_ratio"], N_BINS, labels=False, duplicates="drop"))
    b = g.groupby("bin").agg(x=("log_ratio", "median"), k=("gen_correct", "sum"), n=("gen_correct", "size")).reset_index()
    b["acc"] = b["k"] / b["n"]
    b["ci_low"], b["ci_high"] = wilson(b["k"], b["n"])
    bins.append(b.assign(condition=cond))

    panels.append({"condition": cond})

bins = pd.concat(bins, ignore_index=True)
panels = pd.DataFrame(panels)

panels["y_top"] = panels["condition"].map(bins.groupby("condition")["ci_high"].max() * 1.05)
for frame in (bins, panels):
    frame["condition"] = pd.Categorical(frame["condition"], categories=list(conditions.values()))

blank = pd.concat([panels.assign(y=0.0), panels.assign(y=panels["y_top"])])
x_min = bins["x"].min()  # x for the geom_blank y-range points

plot = (
    ggplot(bins, aes(x="x", y="acc", color="condition", fill="condition"))
    + geom_blank(data=blank, mapping=aes(x=x_min, y="y"), inherit_aes=False)
    + geom_vline(xintercept=0, linetype="dashed", color=c1, size=0.5, alpha=0.7)
    + geom_ribbon(aes(ymin="ci_low", ymax="ci_high"), alpha=0.2, color="none")
    + geom_line(size=0.8)
    + geom_point(size=1.8)
    + facet_wrap("~condition", ncol=3, scales="free_y")
    + scale_color_manual(values=condition_colors, aesthetics=("color", "fill"))
    + scale_y_continuous(expand=(0, 0))
    + labs(
        x="log$_{10}$(anchor count / query count)\n$\\leftarrow$ query more frequent · anchor more frequent $\\rightarrow$",
        y="Fact Recall Accuracy",
    )
    + bling_theme(
        figure_size=(12, 3.75),
        axis_text=element_text(size=11),
        axis_title_x=element_text(size=15, linespacing=1.6),
        axis_title_y=element_text(size=15, linespacing=1.4, ha="center"),
        strip_text=element_text(color="black", size=13),
        legend_position="none",
    )
)

fig = plot.draw()
fig.canvas.draw()

# Center the x-axis title under the middle column rather than the whole figure.
mid_box = fig.axes[1].get_position()
(x_title,) = [t for t in fig.texts if t.get_text().startswith("log$_{10}$")]
x_title.set_x((mid_box.x0 + mid_box.x1) / 2)
x_title.set_horizontalalignment("center")
x_title.set_multialignment("center")

save_fig(fig, "fact_recall/fact_eval_acc_vs_anchor_query_freq_ratio_pooled")
