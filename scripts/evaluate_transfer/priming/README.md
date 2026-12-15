# Structural priming

Scripts to run cross-lingual structural priming experiments with two pairs of structures, active/passive (`active_passive`) and adjective/relative clause (`adj_relclause`):
1) `construct_stimuli_sentences.py`: construct priming stimuli in both languages of a pair
2) `priming.py`: prime a bilingual model in one language and measure the effect on the other
3) `calculate_priming_effect.py`: fit mixed-effects models of the priming effect across pretraining seeds
4) `priming_effect_per_seed.py`: average the priming effect per pretraining seed (used by the figures)

`calculate_priming_effect.py` requires R with the `lme4` and `lmerTest` packages (called via `src/tasks/priming/run_r.sh`).

## Constructing stimuli
```
uv run --env-file .env scripts/evaluate_transfer/priming/construct_stimuli_sentences.py all \
    --grammar_name base \
    --language_0 svo \
    --language_1 vos \
    --proportion_shared [0.0,0.1,0.5,0.8,1.0]
```
Requires the grammar's `trees.jsonl` and both languages' `grammar_<label>.json` (from `scripts/pcfg_generation/`), plus each dataset's `vocab.json` (from `scripts/pretrain/build_dataset.py`).

This first samples latent stimuli trees for the grammar, which are shared across all language pairs (`DATA_DIR/priming/<grammar_name>/active_passive_trees.jsonl` and `adj_relclause_trees.jsonl`). It then linearizes them into both languages and maps them through each dataset's vocab, saving `active_passive.csv` and `adj_relclause.csv` to `DATA_DIR/priming/<grammar_name>/<dataset_dir_name>/`.

Each step can also be run separately with the subcommands `sample_active_passive`, `sample_adj_relclause` (once per grammar), `active_passive` and `adj_relclause` (once per language pair). For example, to add a new language pair once trees have already been sampled:
```
uv run --env-file .env scripts/evaluate_transfer/priming/construct_stimuli_sentences.py active_passive \
    --grammar_name base --language_0 svo --language_1 sov
uv run --env-file .env scripts/evaluate_transfer/priming/construct_stimuli_sentences.py adj_relclause \
    --grammar_name base --language_0 svo --language_1 sov
```

Optional args: `--share_singleton_pos` (use datasets built with `share_singleton_pos=True`), `--train_frac` (fraction of stimuli used as primes, default 0.5), `--n` (max stimuli per split), `--include_agent` (include the agent in passives, default True).

## Running priming
```
uv run --env-file .env scripts/evaluate_transfer/priming/priming.py \
    --model_dir MODELS_DIR/<grammar_name>/<dataset_dir_name>/<model_size>/bilingual_<seed>
```
Only bilingual models are supported. For each direction (prime in L0 → test in L1, and vice versa), the model is finetuned on `--n_finetune_samples` (default 20) primes of one structure, and the log probabilities of test sentences of both structures in the other language are recorded before and after finetuning. This is repeated for `--n_subsample_groups` (default 50) random draws of primes, restoring the model each time.

Saves `results/priming/logprobs/<grammar_name>/<model_size>/lang_0=<lang_0>/<dataset_dir_name>/seed=<seed>/checkpoint-<step>/<prime>.json`.

Optional args:
- `--prime`: `active_passive` or `adj_relclause` (default: both)
- `--checkpoint`: checkpoint step (default `-1`, the latest; `None` runs every checkpoint)
- `--lr`: finetuning learning rate (default 5e-5)

## Calculating priming effects
The priming effect for each test item is the surprisal after mismatched primes minus the surprisal after matched primes. It is modeled as
```
priming_effect ~ structure_c * target_lang_c + seed_c1 + seed_c2 + (1 | subsample_seed) + (1 | item_id)
```
where the intercept is the overall priming effect.
```
uv run --env-file .env scripts/evaluate_transfer/priming/calculate_priming_effect.py \
    --grammar_name base \
    --model_size xsmall \
    --prime active_passive \
    --lang_0 svo
```
Fits one model per (L1, prop_shared) cell found under `results/priming/logprobs/` and prints the priming effect of each. Saves the fixed effects to `results/priming/<grammar_name>/pe_model_stats/lang_0=<lang_0>/share_singleton_pos=<b>/<model_size>_<prime>_checkpoint-<step>.csv`. It then writes a summary with the priming effect per structure × direction (into L0 / into L1), built from every prime's CSV in that folder, to `results/priming/<grammar_name>/pe_summary/lang_0=<lang_0>/share_singleton_pos=<b>/<model_size>_checkpoint-<step>.csv`. Run once per prime.

Notes:
- Pretraining seed is coded as a 3-level factor, so each cell needs results from exactly 3 pretraining seeds.
- `--grammar_name`, `--model_size`, `--prime` and a single `--lang_0` are needed to save to the default paths (otherwise pass `--output_csv`).
- Filter cells with `--lang_1` and `--prop_shared`. To add a new language pair without refitting everything, filter with `--lang_1 <L1>` and pass `--append True`.
- Other optional args: `--share_singleton_pos` (default False), `--checkpoint` (default `-1`), `--min_seeds`

## Priming effects per seed
```
uv run --env-file .env scripts/evaluate_transfer/priming/priming_effect_per_seed.py \
    --grammar_name base \
    --model_size xsmall \
    --lang_0 svo
```
Averages the priming effect (surprisal after a mismatched prime − after a matched prime, in nats) over test items and prime draws, for each prime × L1 × prop_shared × pretraining seed × direction (`into_L0` / `into_L1`) × structure, at each run's latest checkpoint (or `--checkpoint`). Saves `results/priming/<grammar_name>/pe_per_seed/lang_0=<lang_0>/share_singleton_pos=<b>/<model_size>_checkpoint-<step>.csv`. The design is balanced, so averaging a cell over seeds gives the same priming effect as the mixed-model estimate in `pe_summary`.

Optional args: `--share_singleton_pos` (default False), `--checkpoint` (default `-1`)
