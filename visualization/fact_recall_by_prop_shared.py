"""Cross-lingual fact recall accuracy (query token shared, averaged over both transfer directions) vs. proportion shared vocabulary.

Target shared (top) vs. exclusive (bottom). Writes
figures/<grammar>/fact_recall/fact_eval_accuracy_by_prop_shared_vertical.
"""

import numpy as np
import pandas as pd
from plotnine import *

from data import cross_lingual_fact_recall
from theme import bling_theme, lang_categorical, lang_colors, save_plot

# Query token shared across languages; tested-language rows only.
qs = cross_lingual_fact_recall().rename(columns={"lang_1": "l1", "target_shared": "shared"})

# Average the two transfer directions (train L1 -> test L0 and train L0 -> test L1)
# within each run (seed x swap_fact_splits), then aggregate over runs: seeds AND
# swap_fact_splits are pooled into one mean +/- 95% CI (normal approx, n = 6 per group).
run_keys = ["l1", "prop_shared", "shared", "seed", "swap_fact_splits"]
per_run = qs.groupby(run_keys).agg(gen_acc=("gen_acc", "mean"), n_dirs=("split", "nunique")).reset_index()
# Exception: for shared targets at prop_shared = 0.1, each run evaluates only one
# direction (train L1 -> test L0 only with swap_fact_splits=False, train L0 -> test L1
# only with True). There the two directions are paired by seed instead, giving n = 3.
one_dir = per_run.loc[per_run["n_dirs"] == 1, run_keys]
seed_keys = ["l1", "prop_shared", "shared", "seed"]
per_seed = (
    qs.merge(one_dir, on=run_keys)
    .groupby(seed_keys)
    .agg(gen_acc=("gen_acc", "mean"), n_dirs=("split", "nunique"))
    .reset_index()
)
assert (per_seed["n_dirs"] == 2).all(), "every seed should cover both transfer directions"
per_run = pd.concat([per_run[per_run["n_dirs"] == 2], per_seed])
fact_agg = (
    per_run.groupby(["l1", "prop_shared", "shared"])["gen_acc"]
    .agg(mean="mean", std="std", n="count")
    .reset_index()
)
fact_agg["sem"] = fact_agg["std"] / np.sqrt(fact_agg["n"])
fact_agg["ci_lo"] = (fact_agg["mean"] - 1.96 * fact_agg["sem"]).clip(lower=0)
fact_agg["ci_hi"] = (fact_agg["mean"] + 1.96 * fact_agg["sem"]).clip(upper=1)

# Columns: left = target token shared, right = target token exclusive.
fact_agg["target_label"] = pd.Categorical(
    fact_agg["shared"].map({True: "Target Shared", False: "Target Exclusive"}),
    categories=["Target Shared", "Target Exclusive"],
    ordered=False,
)

fact_agg["lang"] = lang_categorical(fact_agg["l1"])

# Gray out sub-regions of a facet where no prop_shared value shown anywhere in this
# figure has any data at all -- prop_shared == 0.0 has no query_shared eval (no
# token is shared), and there are no "target exclusive" tokens left once
# prop_shared == 1.0.
all_props = sorted(set(qs["prop_shared"].unique()) | {0.0})  # [0.0, 0.1, 0.5, 0.8, 1.0]
missing_regions = []
for target_label in fact_agg["target_label"].cat.categories:
    present = set(fact_agg.loc[fact_agg["target_label"] == target_label, "prop_shared"])
    for i, p in enumerate(all_props):
        if p in present:
            continue
        xmin = -np.inf if i == 0 else (all_props[i - 1] + p) / 2
        xmax = np.inf if i == len(all_props) - 1 else (p + all_props[i + 1]) / 2
        missing_regions.append({"target_label": target_label, "xmin": xmin, "xmax": xmax})
missing_regions = pd.DataFrame(missing_regions)
missing_regions["target_label"] = pd.Categorical(
    missing_regions["target_label"], categories=fact_agg["target_label"].cat.categories
)

plot = (
    ggplot(fact_agg, aes(x="prop_shared", y="mean", color="lang", fill="lang"))
    + geom_rect(
        data=missing_regions,
        mapping=aes(xmin="xmin", xmax="xmax"),
        ymin=-np.inf,
        ymax=np.inf,
        fill="darkgray",
        alpha=0.4,
        inherit_aes=False,
    )
    + geom_ribbon(aes(ymin="ci_lo", ymax="ci_hi"), alpha=0.15, color="none")
    + geom_line(size=0.8)
    + geom_point(size=1.5)
    + facet_wrap("~target_label")
    + scale_color_manual(values=lang_colors, aesthetics=("fill", "color"))
    + scale_x_continuous(breaks=[0, 0.25, 0.5, 0.75, 1.0], limits=(0, 1.02))
    + labs(
        x="Proportion Shared Vocabulary",
        y="Fact Recall Accuracy",
        color="L1",
        fill="L1",
    )
    + bling_theme(
        figure_size=(10, 3.5),
        axis_text=element_text(size=8),
        axis_text_y=element_text(margin={"r": 2, "units": "pt"}),
        legend_text=element_text(size=11),
        legend_title=element_text(size=12),
        legend_key_size=18,
    )
)

# Vertically stacked: Target Shared on top, Target Exclusive below.
plot_vertical = plot + facet_wrap("~target_label", ncol=1) + theme(
    figure_size=(6, 4.75),
    strip_text=element_text(size=12),
    axis_text=element_text(size=10),
    axis_title=element_text(size=13),
    legend_text=element_text(size=10),
    legend_title=element_text(size=11),
)
save_plot(plot_vertical, "fact_recall/fact_eval_accuracy_by_prop_shared_vertical")
