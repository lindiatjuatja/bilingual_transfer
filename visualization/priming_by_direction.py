"""Structural priming effect (bits) vs. proportion shared vocabulary: two side-by-side
panels (into L0 vs. out of L0), one line per L1, adjective / relative clause primes.

Each point is the mean over the 3 pretraining seeds of that seed's priming effect,
averaged over the prime type's two structures (and over test items and prime
subsample draws). Error bars are +/- 1 SD across the 3 seeds, matching the probing
figures. The seed means equal calculate_priming_effect.py's mixed-model estimates.

Writes figures/<grammar>/priming_effects/priming_effects_adj_relclause_into_vs_out_of_svo_by_prop_shared.
"""

import numpy as np
import pandas as pd
from plotnine import *

from data import priming_per_seed
from theme import (
    bling_theme,
    c1,
    lang_categorical,
    lang_colors,
    prime_label_cats,
    prime_row_labels,
    save_plot,
)

per_seed = priming_per_seed()
keys = ["prime", "lang_1", "prop_shared", "direction"]
# Average the two structures within each seed, then mean / SD across seeds.
per_seed = per_seed.groupby(keys + ["seed"], as_index=False)["pe"].mean()
lines = per_seed.groupby(keys)["pe"].agg(value="mean", sd="std").reset_index()
# nats -> bits: bits = nats / ln(2).
lines[["value", "sd"]] = lines[["value", "sd"]] / np.log(2)
lines["sd_lo"] = lines["value"] - lines["sd"]
lines["sd_hi"] = lines["value"] + lines["sd"]

# Panels: L0 (SVO) left, L1 right -- matching the within-language probing figures.
direction_labels = {"into_L0": "L0 Target, L1 Prime", "into_L1": "L1 Target, L0 Prime"}
lines["panel"] = pd.Categorical(lines["direction"].map(direction_labels), categories=list(direction_labels.values()), ordered=False)
lines["lang"] = lang_categorical(lines["lang_1"])
lines["prime_label"] = pd.Categorical(lines["prime"].map(prime_row_labels), categories=prime_label_cats, ordered=False)

x_breaks = sorted(lines["prop_shared"].unique())


def base_plot(data, facet, figure_size, **theme_kw):
    return (
        ggplot(data, aes(x="prop_shared", y="value", color="lang"))
        + geom_hline(yintercept=0, linetype="dashed", color=c1, size=0.5, alpha=0.6)
        + geom_errorbar(aes(ymin="sd_lo", ymax="sd_hi"), width=0.02, alpha=0.6)
        + geom_line(size=0.8)
        + geom_point(size=1.5)
        + facet
        + scale_color_manual(values=lang_colors)
        + scale_x_continuous(breaks=x_breaks)
        + labs(x="Proportion Shared Vocabulary", y="Priming Effect (bits)", color="L1")
        + bling_theme(figure_size=figure_size, **theme_kw)
    )


plot = base_plot(
    lines[lines["prime"] == "adj_relclause"],
    facet_wrap("~panel"),  # shared y-axis so the two directions are directly comparable
    (8.5, 3.3),
    axis_text=element_text(size=9),
    axis_title=element_text(size=13),
    strip_text=element_text(color="black", size=11),
    legend_text=element_text(size=11),
    legend_title=element_text(size=12),
)
save_plot(plot, "priming_effects/priming_effects_adj_relclause_into_vs_out_of_svo_by_prop_shared")
