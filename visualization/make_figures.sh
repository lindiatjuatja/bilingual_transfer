#!/usr/bin/env bash
# Make every paper figure from results/ (GRAMMAR_NAME, default base).
# Usage: [GRAMMAR_NAME=base] [FIG_FORMAT=pdf|svg] bash visualization/make_figures.sh
set -euo pipefail
cd "$(dirname "$0")"
for script in \
    probing_by_prop_shared.py \
    priming_by_direction.py \
    priming_by_structure_and_direction.py \
    anchor_fact_design.py \
    fact_split_construction.py \
    fact_recall_by_prop_shared.py \
    fact_recall_vs_anchor_query_freq.py \
    lm_loss_by_prop_shared.py \
    lm_loss_eval_asymmetry.py; do
    echo "$script"
    uv run python "$script"
done
