# PCFG generation

Scripts to generate parallel corpora in artificial languages. Generation happens in two steps:
1) `sample_trees.py`: sample *unordered* latent trees from a grammar config (`pcfg_configs/grammars/`)
2) `generate_language_samples.py`: linearize those trees into sentences for one language, using a language config (`pcfg_configs/languages/`)

Since every language is linearized from the same latent trees, the samples for any two languages are parallel (line `i` in one language is a translation of line `i` in the other).

All outputs are saved to `DATA_DIR/grammars/<grammar_name>/`, where `grammar_name` is set in the `[grammar]` section of the grammar config.

## Sampling trees
```
uv run --env-file .env scripts/pcfg_generation/sample_trees.py --config_file pcfg_configs/grammars/base.cfg
```
Saves `DATA_DIR/grammars/<grammar_name>/trees.jsonl`. The first line is a metadata header with the grammar parameters; every following line is one tree.

Optional args:
- `--rng_seed`: one seed (`0`), a list (`0,1,2`) or an inclusive range (`0-47`). Default is `0-47`, the 48 seeds used for the corpus in the paper.
- `--min_depth` / `--max_depth`: range of tree depths to sample (default 2 to 8)
- `--n_samples_per_depth`: trees sampled per depth per seed (default 50000)
- `--n_workers`: number of processes (default 1)
- `--output_dir`: default `DATA_DIR/grammars`

Several jobs with the same config and **disjoint** sets of seeds can write to the same `trees.jsonl` at once, e.g. to split sampling across machines:
```
uv run --env-file .env scripts/pcfg_generation/sample_trees.py --config_file <grammar_config> --rng_seed 0-23
uv run --env-file .env scripts/pcfg_generation/sample_trees.py --config_file <grammar_config> --rng_seed 24-47
```
New trees are appended to an existing file only if its metadata header matches the config. To regenerate a grammar from scratch, delete its `trees.jsonl` first.

## Linearizing trees into a language
```
uv run --env-file .env scripts/pcfg_generation/generate_language_samples.py \
    --grammar_name base \
    --language_config pcfg_configs/languages/svo.cfg
```
Saves two files to `DATA_DIR/grammars/<grammar_name>/` (`label` is set in the language config):
- `samples_<label>.jsonl`: one linearized sentence per tree, along with the tree, its depth and its seed
- `grammar_<label>.json`: the language's PCFG as a string, plus its word-order parameters. This is used by `scripts/similarity_metrics/pcfg_rule_overlap.py` and the priming stimuli construction.

Run once per language you want to train on.

## Language configs
A language config has a single `[language]` section with a `label` and boolean word-order parameters, e.g. `pcfg_configs/languages/vos.cfg`:
```
[language]
label = vos
sv_order = False
vo_order = True
prep_initial = True
adj_before_noun = False
dem_before_noun = True
```
Available parameters (default in parentheses): `sv_order` (True), `vo_order` (True), `prep_initial` (True), `adj_before_noun` (True), `dem_before_noun` (True), `rel_before_noun` (True), `v_to_t` (False), `pro_drop` and `proper_with_det` (both default to the grammar config's values).

Tokens in the samples are POS-indexed concepts (e.g. `N12`, `V3`, `ADJ7`) and are shared across all languages at this stage. Language-specific vocabularies (and the proportion of shared vocab) are assigned later in `scripts/pretrain/build_dataset.py`.
