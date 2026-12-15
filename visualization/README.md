# Visualization

Scripts for the paper figures. They read the analysis outputs in `results/` for one grammar (`GRAMMAR_NAME`, default `base`) and write each figure as a PDF (or SVG with `FIG_FORMAT=svg`) to `figures/<grammar_name>/<category>/`.

```
bash visualization/make_figures.sh                    # every figure, as PDF
FIG_FORMAT=svg bash visualization/make_figures.sh     # every figure, as SVG
GRAMMAR_NAME=base uv run python visualization/priming_by_direction.py   # one script
```

`theme.py` contains settings for colors and styling; `data.py` loads everything from `results/` (L0 = SVO, `xsmall` bilingual models, `share_singleton_pos=False`).

## Inputs
- Probing: `results/probing/<grammar_name>/lang_0=svo/pos_probe_results_nofirst.csv` (`scripts/evaluate_transfer/probing/collect_pos_probe_results.py`)
- Priming: `results/priming/<grammar_name>/pe_per_seed/lang_0=svo/share_singleton_pos=False/xsmall_checkpoint-<step>.csv` (`scripts/evaluate_transfer/priming/priming_effect_per_seed.py`)
- Fact recall: `results/fact_recall/<grammar_name>/lang_0=svo/fact_recall_results.csv` and `fact_recall_anchor_query_freq.csv` (`scripts/evaluate_transfer/fact_recall/collect_fact_recall_results.py`; the latter needs `pretrain_concept_freq.csv`)
- LM loss: `results/language_modeling/<grammar_name>/packed_eval_losses/lang_0=svo/subset_losses/no_first_no_first_singleton/` (`scripts/evaluate_transfer/language_modeling/aggregate_losses.py`)
