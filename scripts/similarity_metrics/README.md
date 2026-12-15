# Similarity metrics

Scripts to calculate syntactic similarity between an L0 and each L1 it was paired with:
- `pcfg_rule_overlap.py`: overlap between the two languages' PCFG rules
- `bigram_mapping.py` → `bis.py`: bigram interchangeability similarity (BIS), computed from the LM training data

All results are saved under `results/similarity_metrics/` in the project root.

## PCFG rule overlap
Requires the `grammar_<label>.json` files from `scripts/pcfg_generation/generate_language_samples.py`.
```
uv run --env-file .env scripts/similarity_metrics/pcfg_rule_overlap.py \
    --grammar_name base \
    --lang_0 svo
```
Compares the structural rules of L0's grammar with every other `grammar_<label>.json` in `DATA_DIR/grammars/<grammar_name>/` (rule probabilities and purely lexical rules are ignored; verbs are collapsed into their valency classes). Two comparisons are reported per language: `all` (every structural rule) and `common_lhs` (only rules whose LHS exists in both grammars).

Saves `results/similarity_metrics/<grammar_name>/pcfg_rule_overlap/lang_0=<lang_0>/pcfg_rule_overlap.csv` (override with `--out_csv`), with columns for the number of rules in each grammar, number of shared rules, proportion of L0 rules shared and Jaccard similarity.

## Bigram interchangeability similarity (BIS)
Requires the LM datasets from `scripts/pretrain/build_dataset.py`.

First compute a bigram matrix for every dataset with the given L0:
```
uv run --env-file .env scripts/similarity_metrics/bigram_mapping.py \
    --grammar_name base \
    --lang_0 svo
```
Saves `bigram.npz` and `vocab.json` to `results/similarity_metrics/bigram_mapping/<grammar_name>/lang_0=<lang_0>/<dataset_dir_name>/`.

Optional args:
- `--lang_1s`, `--prop_shared`: only process datasets with these L1s / proportions of shared vocab (default: all)
- `--share_singleton_pos`: only process datasets with (`True`) or without (`False`) the `share_singleton_pos` suffix (default: both)
- `--max_sequences`: only use the first n training sequences of each language
- `--overwrite`: recompute existing matrices (skipped by default)

Then calculate BIS from the bigram matrices:
```
uv run --env-file .env scripts/similarity_metrics/bis.py \
    --grammar_name base \
    --lang_0 svo
```
For each dataset, BIS compares the L0 and L1 POS-by-POS interchangeability matrices (how similar the preceding-token distributions of two POS categories are). Saves `results/similarity_metrics/<grammar_name>/bis/lang_0=<lang_0>/share_singleton_pos=<b>/bis_L0xL0_vs_L1xL1.csv` (override with `--output_csv`), with one row per (L1, prop_shared) and columns `pearson_r`, `weighted_pearson_r` (weighted by POS frequency), `mean_abs_diff` and `n_pairs`.

Set `--share_singleton_pos True` to use datasets built with `share_singleton_pos=True` (default `False`).
