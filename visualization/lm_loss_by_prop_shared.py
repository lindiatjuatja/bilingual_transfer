"""Delta mean cross-entropy loss (monolingual - bilingual) vs. proportion shared vocabulary,
as grouped bars (one group per prop_shared, one bar per L1), one panel per eval language.

Excludes first tokens and first-token singletons (the "no_first_no_first_singleton" eval).
Error bars are +/- 1 SD across the 3 pretraining seeds. Writes
figures/<grammar>/lm_loss/mean_eval_diff_by_prop_shared_nofirst.
"""

import pandas as pd
from plotnine import *

from data import lm_loss_summary
from theme import c1, eval_diff_theme, lang_categorical, lang_colors, save_plot

df = lm_loss_summary()

# `delta` is mono_nll - bi_nll on the `target` language's eval set, for the
# bilingual SVO + `lang_1` model -- so `lang_1` is the bar (L1) in both panels.
df["lang"] = lang_categorical(df["lang_1"])
df["comparison_target"] = df["target"].map({"L0": "Eval Language: L0 (SVO)", "L1": "Eval Language: L1"})

# +/- 1 SD across the 3 pretraining seeds (matching the POS probe figures).
df["sd_lo"] = df["delta"] - df["delta_sd"]
df["sd_hi"] = df["delta"] + df["delta_sd"]


# Grouped bars: one group per prop_shared, one bar per L1.
def eval_diff_bar_plot(data, figure_size=None):
    data = data.copy()
    data["prop_label"] = pd.Categorical(
        data["prop_shared"].map("{:g}".format), categories=[f"{p:g}" for p in sorted(data["prop_shared"].unique())]
    )
    dodge = position_dodge(width=0.85)
    plot = (
        ggplot(data, aes(x="prop_label", y="delta", fill="lang"))
        + geom_hline(yintercept=0, color=c1, size=0.5)
        + geom_col(position=dodge, width=0.85)
        + geom_errorbar(aes(ymin="sd_lo", ymax="sd_hi"), position=dodge, width=0.3, size=0.4, color=c1)
        + facet_wrap("~comparison_target")
        + scale_fill_manual(values=lang_colors)
        + labs(
            x="Proportion Shared Vocabulary",
            y="",
            fill="L1",
            # The y quantity goes in the title instead of on the axis.
            title="$\\Delta$ Mean Cross Entropy Loss (Monolingual - Bilingual)",
        )
        + eval_diff_theme()
        + theme(
            strip_text=element_text(color="black", size=12),
            axis_title_y=element_blank(),
            plot_title=element_text(size=13, ha="center"),
            plot_margin_left=0.01,
        )
    )
    if figure_size is not None:
        plot += theme(figure_size=figure_size)
    return plot


save_plot(eval_diff_bar_plot(df), "lm_loss/mean_eval_diff_by_prop_shared_nofirst")
