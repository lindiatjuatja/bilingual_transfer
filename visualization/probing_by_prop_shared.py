"""Best-layer cross-lingual POS probe macro-F1, averaged over the two directions (into and out of L0).

Writes figures/<grammar>/probing/
    pos_probe_f1_value_avg_direction_by_prop_shared_nofirst       value-vector probes
    pos_probe_f1_all_inputs_avg_direction_by_prop_shared_nofirst  token embedding, hidden state, value vector
"""

import pandas as pd
from plotnine import *

from data import probe_results
from theme import bling_theme, c1, lang_categorical, lang_colors, save_plot

# Final checkpoint, share_singleton_pos=False.
pos_df = probe_results()

# Chance: expected macro F1 of a guesser sampling from the test-set label
# distribution is 1/K, K = number of POS classes with test support (see
# pos_probe_by_prop_shared.py).
per_class_recall_cols = [c for c in pos_df.columns if c.startswith("acc_")]
pos_df["chance_f1"] = 1 / pos_df[per_class_recall_cols].notna().sum(axis=1)


def best_layer_avg_direction(df):
    # Average the two directions within each seed, then pick the single best layer
    # per (L1, prop_shared) by mean F1 across seeds. Error bars are +/- 1 SD across
    # the 3 pretraining seeds at that layer.
    keys = ["lang_1", "prop_shared"]
    per_seed = df.groupby(keys + ["layer", "seed"])["macro_f1"].mean().reset_index()
    by_layer = per_seed.groupby(keys + ["layer"])["macro_f1"].agg(mean_f1="mean", sd_f1="std").reset_index()
    best = by_layer.loc[by_layer.groupby(keys)["mean_f1"].idxmax()].copy()
    best["sd_lo"] = (best["mean_f1"] - best["sd_f1"]).clip(lower=0)
    best["sd_hi"] = (best["mean_f1"] + best["sd_f1"]).clip(upper=1)
    best["lang"] = lang_categorical(best["lang_1"])
    return best


def avg_direction_data(input_type):
    """Best-layer probe lines plus flat chance and random-control values (None if no controls)."""
    type_df = pos_df[pos_df["input_type"] == input_type]
    # Cross-lingual probes only: train L1 -> test L0 (into L0) and train L0 -> test L1 (out of L0).
    sub = type_df[(type_df["control_type"] == "none") & (type_df["probe_train_lang"] != type_df["test_lang"])]
    # Random baseline: within-language control probes on shuffled POS labels
    # (control_type == "random", only in some settings, e.g. pretrain), taken at the
    # same best layer as the real probes for each (L1, prop_shared), averaged over the
    # two test languages and seeds, then over every (L1, prop_shared) into one flat line.
    ctrl = type_df[type_df["control_type"] == "random"]
    best = best_layer_avg_direction(sub)

    random_f1 = None
    if len(ctrl):
        keys = ["lang_1", "prop_shared", "layer"]
        per_seed = ctrl.groupby(keys + ["seed"])["macro_f1"].mean().reset_index()
        at_best = per_seed.groupby(keys)["macro_f1"].mean().reset_index().merge(best[keys], on=keys)
        random_f1 = at_best["macro_f1"].mean()
    return best, sub["chance_f1"].mean(), random_f1


# Single-panel styling: compact, larger text, no title.
compact_style = dict(
    figure_size=(6, 4),
    axis_text=element_text(size=11),
    axis_title=element_text(size=15),
    legend_text=element_text(size=13),
    legend_title=element_text(size=14),
)


def avg_direction_plot(input_type, title, out_name, style=compact_style):
    f1_best, chance_f1, random_f1 = avg_direction_data(input_type)

    plot = (
        ggplot(f1_best, aes(x="prop_shared", y="mean_f1", color="lang"))
        + geom_hline(yintercept=chance_f1, linetype="dotted", color=c1, size=0.7, alpha=0.8)
        + geom_errorbar(aes(ymin="sd_lo", ymax="sd_hi"), width=0.02, alpha=0.6)
        + geom_line(size=0.8)
        + geom_point(size=1.5)
        + scale_color_manual(values=lang_colors)
        + scale_x_continuous(breaks=sorted(f1_best["prop_shared"].unique()))
        + coord_cartesian(ylim=(0, 1))
        + labs(
            x="Proportion Shared Vocabulary",
            y="Probe Macro-F1",
            color="L1",
            title=title,
        )
        + bling_theme(**style)
    )

    if random_f1 is not None:
        plot += geom_hline(yintercept=random_f1, linetype="dashed", color=c1, size=0.7, alpha=0.8)

    save_plot(plot, out_name)


avg_direction_plot("value", None, "probing/pos_probe_f1_value_avg_direction_by_prop_shared_nofirst", compact_style)


# Input types side by side, one panel each. Value vectors go last so the
# legend (drawn to the right of the figure) sits next to the value panel.
panel_titles = {"token_emb": "Token Embedding", "hidden": "Best Hidden State", "value": "Best Value Vector"}


def multi_panel_plot(input_types, out_name):
    panel_types = [t for t in panel_titles if t in input_types and t in set(pos_df["input_type"])]
    panel_cats = [panel_titles[t] for t in panel_types]
    lines, chance, control = [], [], []
    for input_type in panel_types:
        f1_best, chance_f1, random_f1 = avg_direction_data(input_type)
        lines.append(f1_best.assign(panel=panel_titles[input_type]))
        chance.append({"panel": panel_titles[input_type], "yintercept": chance_f1})
        if random_f1 is not None:
            control.append({"panel": panel_titles[input_type], "yintercept": random_f1})
    lines, chance, control = pd.concat(lines), pd.DataFrame(chance), pd.DataFrame(control)
    for df in (lines, chance, control):
        if len(df):
            df["panel"] = pd.Categorical(df["panel"], categories=panel_cats, ordered=False)

    plot = (
        ggplot(lines, aes(x="prop_shared", y="mean_f1", color="lang"))
        + geom_hline(data=chance, mapping=aes(yintercept="yintercept"), linetype="dotted", color=c1, size=0.7, alpha=0.8, inherit_aes=False)
        + geom_errorbar(aes(ymin="sd_lo", ymax="sd_hi"), width=0.02, alpha=0.6)
        + geom_line(size=0.8)
        + geom_point(size=1.5)
        + facet_wrap("~panel")
        + scale_color_manual(values=lang_colors)
        + scale_x_continuous(breaks=sorted(lines["prop_shared"].unique()))
        + coord_cartesian(ylim=(0, 1))
        + labs(x="Proportion Shared Vocabulary", y="Probe Macro-F1", color="L1")
        + bling_theme(
            figure_size=(4.5 * len(panel_cats) + 1.5, 4),
            axis_text=element_text(size=9),
            axis_title=element_text(size=16),
            strip_text=element_text(color="black", size=14),
            legend_text=element_text(size=11),
            legend_title=element_text(size=12),
            legend_box_spacing=0.005,  # fraction of figure width (default 0.03)
        )
    )
    if len(control):
        plot += geom_hline(data=control, mapping=aes(yintercept="yintercept"), linetype="dashed", color=c1, size=0.7, alpha=0.8, inherit_aes=False)

    save_plot(plot, out_name)


# token_emb has a single layer (0), so the best-layer selection is a no-op there.
multi_panel_plot(["token_emb", "hidden", "value"], "probing/pos_probe_f1_all_inputs_avg_direction_by_prop_shared_nofirst")
